"""Find, check and score Cortex-M vector tables, and cross-check the load address against them.

A vector table starts with the initial stack pointer, followed by the Reset
handler and the other exception handlers (Thumb addresses, so odd), then the
external interrupts.  VTOR requires 128-byte alignment, so every 128-byte
aligned address is a candidate; the start of the image (the reset position)
may also hold a shorter table.  Rules: ARMv6-M, ARMv7-M and ARMv8-M
Architecture Reference Manuals, "The vector table".

Only the entries the architecture assigns to every profile (Reset, NMI,
HardFault, SVCall, PendSV, SysTick) must be 0 or a handler address.  The
reserved entries (7 to 10 and 13) and, unless the profile is known to have
the Main Extension, MemManage, BusFault, UsageFault and DebugMonitor are not
checked: vendors keep boot data there (an NXP LPC checksum in entry 7, NXP
image length and type words in entries 8 and 9, a Silicon Labs application
properties pointer in entry 13).  Such entries lower the score and never
become handler names.

The load address is judged by layout, not by containment alone: a handler
target inside the table's own entries rules a load address out, a target on
zero or erased bytes counts against it, and the load addresses 0x80 apart
are compared by how many handler targets look like function starts.
"""

from __future__ import annotations

import bisect
import dataclasses
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .arch import MAINLINE_SLOTS, RESERVED_SLOTS, align_up, irq_cap, region_name
from .errors import LimitError
from .model import APPLY, BASE_MISMATCH, CANDIDATE, REJECT, BaseCheck, Image, Profile, VectorTable

__all__ = ["APPLY_RATIO", "MAX_CANDIDATES", "MAX_SURVIVORS", "MAX_TABLES", "TABLE_ALIGN", "TableSearch",
           "classify_slot7", "clamp_irqs", "entry_like", "find_tables", "handler_word", "lpc_checksum", "odd_handler",
           "table_at", "targets", "valid_sp", "vendor_word"]

TABLE_ALIGN = 128
SYSTEM_WORDS = 16
ERASED = 0xFFFFFFFF
#: Share of handler entries that must point into the image for a table to fit a load address.
APPLY_RATIO = 0.75
#: Distinct handler targets a table away from the reset position needs before it may suggest a load address.
STRONG_TARGETS = 4
#: Positions of one region that may pass the quick check before the rest of that region is skipped.
MAX_SURVIVORS = 65536
#: Positions of the whole image that may pass the full table checks before the rest of the image is skipped.
MAX_CANDIDATES = 4096
MAX_TABLES = 64
#: Positions of the quick check between two cancellation polls (the per-table loops poll on every table).
TICK_EVERY = 4096
#: A handler target inside a table followed by this many more table-like entries rules the load address out.
CONTINUE_WORDS = 4
#: Load addresses compared for one table, and the steps of 0x80 below the one that puts the lowest handler
#: right after the system entries (the external interrupts make the table longer).
MAX_BASES = 40
GAP_STEPS = 16
#: Score a table found only by the scan needs before it is applied (else it is listed as a candidate).
MIN_SCAN_SCORE = 80
#: Entries that must be 0 or a handler address on every profile.
STRICT_SLOTS = (1, 2, 3, 11, 14, 15)
#: Entries whose content is never checked (reserved, or vendor data).
DONT_CARE_SLOTS = (7,) + RESERVED_SLOTS
_SPACE = 1 << 32
#: Halfwords that end a Thumb function or pad between functions: BX LR, NOP (T1 and T2), MOV R8, R8, zero.
_ENDS = (0x4770, 0xBF00, 0x46C0, 0x0000)

Tick = Optional[Callable[[], None]]


class _Spans:
    """The system entries of every plausible table, for a fast "does a handler land in another table" test."""

    __slots__ = ("spans", "starts")

    def __init__(self, spans: Sequence[Tuple[int, int]] = ()) -> None:
        self.spans = tuple(sorted(spans))
        self.starts = tuple(start for start, _end in self.spans)

    def other_holds(self, address: int, own: int) -> bool:
        """Whether ``address`` lies in the span of a table other than the one at ``own``."""
        index = bisect.bisect_right(self.starts, address) - 1
        return index >= 0 and self.spans[index][0] != own and address < self.spans[index][1]


_NO_SPANS = _Spans()


@dataclass(frozen=True, slots=True)
class TableSearch:
    tables: Tuple[VectorTable, ...]
    rejected: int
    warnings: Tuple[str, ...]
    #: True when a scan or judging cap left positions unscanned or unjudged: the counts are then lower bounds.
    truncated: bool = False

    @property
    def primary(self) -> Optional[VectorTable]:
        return next((t for t in self.tables if t.primary), None)


@dataclass(frozen=True, slots=True)
class _Candidate:
    address: int
    words: Tuple[int, ...]
    at_reset: bool


@dataclass(frozen=True, slots=True)
class _Fit:
    """A table judged at one load address (``delta`` below its link address)."""

    delta: int
    entries: Tuple[int, ...]
    reason: str
    inside: int
    total: int
    problem: str
    implausible: int
    evidence: int
    gap: int

    @property
    def ok(self) -> bool:
        return not self.problem

    @property
    def ratio(self) -> float:
        return self.inside / self.total if self.total else 0.0

    def rank(self) -> Tuple[int, int]:
        return self.implausible, -self.evidence


def valid_sp(word: int) -> bool:
    """An initial stack pointer: word aligned, not 0, in Code/SRAM or external RAM space."""
    return word != 0 and word & 3 == 0 and (word < 0x40000000 or 0x60000000 <= word < 0xA0000000)


def odd_handler(word: int) -> bool:
    """A Thumb handler address (bit 0 set; erased flash never is one)."""
    return word & 1 == 1 and word != ERASED


def handler_word(word: int) -> bool:
    """An exception entry: unused (0) or a Thumb handler address."""
    return word == 0 or odd_handler(word)


def lpc_checksum(words: Sequence[int]) -> bool:
    """NXP LPC boot ROM check: the first eight words sum to 0 (mod 2^32), with the checksum in word 7."""
    return len(words) >= 8 and words[7] != 0 and sum(words[:8]) & 0xFFFFFFFF == 0


def classify_slot7(words: Sequence[int]) -> str:
    if len(words) < 8:
        return "absent"
    if words[7] == 0:
        return "zero"
    if lpc_checksum(words):
        return "checksum"
    return "handler" if odd_handler(words[7]) else "other"


def targets(entries: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """``(slot, target)`` of every odd entry (Thumb bit cleared); slot 7 only when it holds a handler."""
    slot7 = classify_slot7(entries)
    return tuple((slot, word & ~1) for slot, word in enumerate(entries)
                 if slot >= 1 and odd_handler(word) and (slot != 7 or slot7 == "handler"))


def _handler_targets(entries: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """:func:`targets` without the reserved entries 8 to 10 and 13 (vendor data, never handlers)."""
    return tuple((slot, target) for slot, target in targets(entries) if slot not in RESERVED_SLOTS)


def _strict(slot: int, profile: Optional[Profile]) -> bool:
    """Whether entry ``slot`` must be 0 or a handler address (see the module doc)."""
    if slot in DONT_CARE_SLOTS:
        return False
    if slot in MAINLINE_SLOTS:
        return profile is not None and profile.mainline
    return True


def vendor_word(slot: int, word: int, image: Image, address: int, delta: int = 0) -> bool:
    """Whether a reserved entry holds boot data a vendor documents (the tolerance for tables away from the reset
    position): 0, an NXP image length (8), image type (9) or header offset (10), or a word-aligned pointer into
    the image such as a Silicon Labs application properties pointer or an NXP image load address (13)."""
    if word == 0:
        return True
    region = image.region_of(address)
    size = region.end - address if region is not None else 0
    if slot == 8:
        return word <= size
    if slot == 9:
        return word < 0x10000
    if slot == 10:
        return word < size
    if slot == 13:
        return word % 4 == 0 and image.in_file(word - delta, 4)
    return False


def entry_like(image: Image, view: int, table_end: int, delta: int = 0) -> bool:
    """Whether a handler target at ``view`` looks like the start of a function.

    True right after the table, after an instruction that ends a function
    (BX, POP {..., PC}, B, B.W, POP.W {..., PC}) or alignment padding, after a
    literal pool word (an address in the image, RAM, peripheral or system
    space), or at a PUSH {..., LR} or an endless loop.
    """
    if view == table_end:
        return True
    first = image.read_u16(view)
    if first is not None and (first & 0xFF00 == 0xB500 or first == 0xE7FE or
                              (first == 0xE92D and (image.read_u16(view + 2) or 0) & 0x4000)):
        return True
    previous = image.read_u16(view - 2)
    if previous is None:
        return False
    if previous in _ENDS or previous & 0xFF00 == 0xBD00 or previous & 0xF800 == 0xE000 or \
            previous & 0xFF87 == 0x4700:
        return True
    before = image.read_u16(view - 4)
    if before is None:
        return False
    if (before == 0xE8BD and previous & 0x8000) or (before & 0xF800 == 0xF000 and previous & 0xD000 == 0x9000):
        return True
    if view % 4:
        return False
    word = before | previous << 16
    return image.in_file((word & ~1) - delta) or 0x20000000 <= word < 0x60000000 or word >= 0xE0000000


def _region_bounds(image: Image, address: int) -> Tuple[int, int]:
    region = image.region_of(address)
    return (region.start, region.end) if region is not None else (address, address)


def _best_base(lo: int, hi: int, origin: int) -> Optional[int]:
    """The base in ``lo`` to ``hi`` congruent to ``origin`` mod 128 with the most trailing zero bits, nearest ``origin``."""
    first = lo + (origin - lo) % TABLE_ALIGN
    if first > hi:
        return None
    if origin % TABLE_ALIGN:  # every candidate shares origin's low bits: take the nearest one
        last = first + (hi - first) // TABLE_ALIGN * TABLE_ALIGN
        nearest = first + max(0, min(last - first, (origin - first) // TABLE_ALIGN * TABLE_ALIGN))
        return nearest
    for bits in range(32, 6, -1):
        step = 1 << bits
        low = -(-lo // step) * step
        if low > hi:
            continue
        high = hi // step * step
        below = max(low, min(high, origin // step * step))
        above = min(high, max(low, below + step))
        return min((below, above), key=lambda base: (abs(base - origin), base))
    return None  # pragma: no cover - bits 7 always matches once first <= hi


def _alignment(base: int) -> int:
    return 32 if base % _SPACE == 0 else ((base & -base).bit_length() - 1)


def _trim(entries: Tuple[int, ...], address: int, delta: int) -> Tuple[int, ...]:
    """Drop entries at or past the first handler target above the table (link addresses)."""
    link = address + delta
    while len(entries) > 2:
        above = [target for _slot, target in _handler_targets(entries) if target >= link]
        if not above:
            return entries
        keep = max(2, (min(above) - link + 3) // 4)
        if keep >= len(entries):
            return entries
        entries = entries[:keep]
    return entries


def _full_rules(words: Sequence[int], profile: Optional[Profile] = None) -> bool:
    """The checks for a table away from the reset position: 16 words, HardFault set, strict entries 0 or handlers."""
    if len(words) < SYSTEM_WORDS or not odd_handler(words[3]):
        return False
    return all(handler_word(words[slot]) for slot in range(2, SYSTEM_WORDS) if _strict(slot, profile))


def _system_run(words: Sequence[int], profile: Optional[Profile]) -> Tuple[int, ...]:
    """SP and Reset, then each system entry up to the first strict one that is neither 0 nor a handler."""
    entries = list(words[:2])
    for slot in range(2, min(len(words), SYSTEM_WORDS)):
        if _strict(slot, profile) and not handler_word(words[slot]):
            break
        entries.append(words[slot])
    return tuple(entries)


def _table_like(image: Image, word: int, delta: int) -> bool:
    return word == 0 or (odd_handler(word) and image.in_file((word & ~1) - delta, 2))


def _irq_run(image: Image, address: int, delta: int, limit: int, hinted: bool, cap: int
             ) -> Tuple[Tuple[int, ...], str]:
    """The external interrupt entries after the 16 system words (0, or a handler in the image), and why they end."""
    irqs: List[int] = []
    for number in range(limit):
        entry = address + 4 * (SYSTEM_WORDS + number)
        word = image.read_u32(entry)
        if word is None:
            return tuple(irqs), "end of the image"
        if not _table_like(image, word, delta):
            return tuple(irqs), f"word {word:#010x} at {entry:#x} is not a handler address"
        irqs.append(word)
    reason = f"SVD interrupt count ({limit})" if hinted and limit < cap else f"profile limit ({limit} interrupts)"
    return tuple(irqs), reason


def _continues(image: Image, entries: Sequence[int], cut: int, delta: int, profile: Optional[Profile]) -> bool:
    """Whether the entries from ``cut`` on still read as a vector table (so they are not code)."""
    rest = [(slot, word) for slot, word in enumerate(entries) if slot >= cut and
            (slot >= SYSTEM_WORDS or _strict(slot, profile))]
    if len(entries) - cut < CONTINUE_WORDS or not rest:
        return False
    return all(_table_like(image, word, delta) for _slot, word in rest) and \
        sum(1 for _slot, word in rest if word) >= 2


def _fit(image: Image, address: int, system: Tuple[int, ...], delta: int, limit: int, hinted: bool, cap: int,
         profile: Optional[Profile], spans: _Spans = _NO_SPANS) -> _Fit:
    """``system`` (and its external interrupts) judged with the image ``delta`` below its link address."""
    entries = system
    reason = ""
    if len(system) >= SYSTEM_WORDS:
        irqs, reason = _irq_run(image, address, delta, limit, hinted, cap)
        entries = system[:SYSTEM_WORDS] + irqs
    problem = ""
    end = address + 4 * len(entries)
    views = sorted({target - delta for _slot, target in _handler_targets(entries)})
    inside_table = [view for view in views if address <= view < end]
    if inside_table:
        low = inside_table[0]
        cut = max(2, (low - address) // 4)
        if cut < SYSTEM_WORDS and len(system) >= SYSTEM_WORDS and not _continues(image, entries, cut, delta, profile):
            # handler code inside the 16 system words of a full table: not a table at this load address
            problem = "handler targets point into the vector table's own system entries"
        elif _continues(image, entries, cut, delta, profile):
            problem = "handler targets point into the vector table's own entries"
        else:  # code follows a short table, and its first words happen to look like entries
            entries = _trim(entries, address, delta)
            reason = f"reached handler code at {low:#x}" if len(entries) >= SYSTEM_WORDS else ""
            end = address + 4 * len(entries)
            views = sorted({target - delta for _slot, target in _handler_targets(entries)})
    after = [view for view in views if view >= end]
    if len(entries) >= SYSTEM_WORDS and after and after[0] == end and reason.startswith("word "):
        reason = f"reached handler code at {end:#x}"
    if len(entries) > SYSTEM_WORDS and not hinted and entries[-1] == 0:
        irqs = list(entries[SYSTEM_WORDS:])
        while irqs and irqs[-1] == 0:
            irqs.pop()
        entries = entries[:SYSTEM_WORDS] + tuple(irqs)
        reason = f"trailing zero entries dropped ({reason})"
    if len(entries) < SYSTEM_WORDS:
        reason = "short table at the reset position"
    found = _handler_targets(entries)
    inside = sum(1 for _slot, target in found if image.in_file(target - delta, 2))
    reset = len(entries) > 1 and odd_handler(entries[1]) and image.in_file((entries[1] & ~1) - delta, 2)
    total = len(found)
    if not problem:
        if not total or inside / total < APPLY_RATIO:
            problem = f"only {inside} of {total} handler entries point into the image"
        elif not reset:
            problem = f"the Reset entry {entries[1]:#010x} points outside the image"
    implausible = evidence = 0
    table_end = address + 4 * len(entries)
    for view in sorted({target - delta for _slot, target in found}):
        if not image.in_file(view, 2):
            continue
        if image.read_u16(view) in (0, 0xFFFF) or spans.other_holds(view, address) or \
                address <= view < table_end:
            implausible += 1
        elif entry_like(image, view, table_end, delta):
            evidence += 1
    following = [target - delta for _slot, target in found
                 if target - delta >= table_end and image.in_file(target - delta, 2)]
    gap = min(following) - table_end if following else _SPACE
    return _Fit(delta, entries, reason, inside, total, problem, implausible, evidence, gap)


def _deltas(image: Image, address: int, system: Tuple[int, ...]) -> Tuple[List[int], Optional[Tuple[int, int]]]:
    """Deltas (multiples of 0x80) worth comparing for ``system``, and the delta range that keeps it in its region."""
    start, end = _region_bounds(image, address)
    found = sorted({target for _slot, target in _handler_targets(system)})
    if not found:  # pragma: no cover - every candidate has an odd Reset entry
        return [], None
    lo = found[-1] + 2 - end
    hi = found[0] - start
    first = -(-lo // TABLE_ALIGN) * TABLE_ALIGN
    last = hi // TABLE_ALIGN * TABLE_ALIGN
    first = max(first, -(start // TABLE_ALIGN) * TABLE_ALIGN)  # never a load address below 0
    if first > last:
        return [], None
    wanted = [0, -TABLE_ALIGN, TABLE_ALIGN, -2 * TABLE_ALIGN, 2 * TABLE_ALIGN]
    gap = (found[0] - (address + 4 * len(system))) // TABLE_ALIGN * TABLE_ALIGN
    wanted += [gap - TABLE_ALIGN * step for step in range(GAP_STEPS + 1)]
    for bits in range(32, 6, -1):
        step = 1 << bits
        low = -(-(start + first) // step) * step
        if low <= start + last:
            wanted += [low - start, min(start + last, low + step) // step * step - start]
    seen: Set[int] = set()
    chosen = []
    for delta in wanted:
        if first <= delta <= last and delta % TABLE_ALIGN == 0 and delta not in seen and start + delta < _SPACE:
            seen.add(delta)
            chosen.append(delta)
    return chosen[:MAX_BASES], (start + first, start + last)


def _current_counts(image: Image, fit: _Fit) -> Tuple[int, int, float]:
    """The handler entries of ``fit`` that lie in the image at the current load address, all of them, and the ratio.

    A fit judged at another load address counts its targets there; a
    :class:`BaseCheck` reports them at the current one.
    """
    if not fit.delta:
        return fit.inside, fit.total, fit.ratio
    found = _handler_targets(fit.entries)
    inside = sum(1 for _slot, target in found if image.in_file(target, 2))
    return inside, len(found), inside / len(found) if found else 0.0


def _alternatives(fits: Sequence[_Fit], chosen: _Fit, start: int) -> Tuple[int, ...]:
    return tuple(sorted(start + f.delta for f in fits if f is not chosen and f.rank() == chosen.rank()))[:8]


def _judge(image: Image, address: int, system: Tuple[int, ...], limit: int, hinted: bool, cap: int,
           profile: Optional[Profile], spans: _Spans) -> Tuple[_Fit, BaseCheck, str]:
    """The table at ``address`` judged at the current load address and at the others it could fit."""
    start, _end = _region_bounds(image, address)
    current = _fit(image, address, system, 0, limit, hinted, cap, profile, spans)
    deltas, feasible = _deltas(image, address, system)
    fits = [current] + [_fit(image, address, system, d, limit, hinted, cap, profile, spans) for d in deltas if d]
    good = sorted((f for f in fits if f.ok),
                  key=lambda f: (f.rank(), f.gap, -_alignment(start + f.delta), abs(f.delta)))
    lo, hi = feasible if feasible is not None else (None, None)
    if current.ok and current.rank() <= good[0].rank():
        also = _alternatives(good, current, start)
        check = BaseCheck(start, current.inside, current.total, current.ratio, 0, lo, hi, None, True, also,
                          "", current.evidence)
        return current, check, APPLY
    if good:
        best = good[0]
        if current.ok:
            reason = (f"at the load address {start + best.delta:#x}, {best.evidence} handler targets look like "
                      f"function starts and {best.implausible} land on zero, erased or table bytes; at the current "
                      f"one {current.evidence} and {current.implausible}")
        else:
            reason = current.problem
        check = BaseCheck(start, current.inside, current.total, current.ratio, best.delta, lo, hi,
                          start + best.delta, False, _alternatives(good, best, start), reason, best.evidence)
        return best, check, BASE_MISMATCH
    return current, BaseCheck(start, current.inside, current.total, current.ratio, reason=current.problem), REJECT


def _reserved_clean(image: Image, address: int, words: Sequence[int], delta: int) -> bool:
    if classify_slot7(words) == "other":
        return False
    return all(vendor_word(slot, words[slot], image, address, delta) for slot in RESERVED_SLOTS if slot < len(words))


def _score(entries: Sequence[int], address: int, delta: int, ratio: float) -> int:
    reserved_zero = all(entries[slot] == 0 for slot in RESERVED_SLOTS if slot < len(entries))
    found = [target for _slot, target in _handler_targets(entries)]
    after = bool(found) and min(found) >= address + delta + 4 * len(entries)
    return 50 + round(20 * ratio) + 10 * (entries[0] % 8 == 0) + 10 * reserved_zero + 10 * after


def _strong(image: Image, address: int, fit: _Fit, primary_sp: Optional[int]) -> bool:
    """A table found only by the scan is applied when its own handlers follow it, its reserved entries are 0 or
    vendor data, its stack is in the primary table's RAM region and its score is high enough."""
    entries = fit.entries
    end = address + 4 * len(entries)
    usable = [target - fit.delta for _slot, target in _handler_targets(entries)
              if image.in_file(target - fit.delta, 2)]
    reset = (entries[1] & ~1) - fit.delta
    if reset < end or sum(1 for view in usable if view >= end) * 2 < len(usable):
        return False
    if primary_sp is not None and region_name((primary_sp - 1) & 0xFFFFFFFF) != \
            region_name((entries[0] - 1) & 0xFFFFFFFF):
        return False
    return _score(entries, address, fit.delta, fit.ratio) >= MIN_SCAN_SCORE


def _build(address: int, fit: _Fit, check: BaseCheck, status: str, evidence: Tuple[str, ...]) -> VectorTable:
    entries = fit.entries
    return VectorTable(address, tuple(entries), max(0, len(entries) - SYSTEM_WORDS), fit.reason,
                       _score(entries, address, check.delta, fit.ratio), check, evidence,
                       classify_slot7(entries) == "checksum", False, status, classify_slot7(entries))


def _read_words(image: Image, address: int) -> Tuple[int, ...]:
    reader = image.reader_at(address)
    if reader is None:
        return ()
    count = min(SYSTEM_WORDS, (reader.end - address) // 4)
    return tuple(reader.u32(address + 4 * index) for index in range(count))


def _candidates(image: Image, profile: Optional[Profile], tick: Tick) -> Tuple[List[_Candidate], List[str]]:
    """Positions that pass the table checks.

    The quick check is the stack pointer and the Reset entry.  The reset
    position is kept after it; any other position must also pass the full
    16-word check, so only plausible tables are held in memory.  After
    :data:`MAX_SURVIVORS` quick-check survivors in one region, the rest of
    that region is skipped (the other regions are still scanned); after
    :data:`MAX_CANDIDATES` positions that pass the full check in the whole
    image, the rest of the image is skipped.  Candidates come in address order.
    """
    found: List[_Candidate] = []
    warnings: List[str] = []
    reset_position = image.first_start
    checked = 0
    for region in image.regions:
        reader = image.reader_at(region.start)
        if reader is None:  # pragma: no cover - every region has a reader
            continue
        first = [region.start] if region.start == reset_position and region.start % TABLE_ALIGN and \
            len(region.data) >= 8 else []
        survivors = 0
        try:
            for address in (*first, *range(align_up(region.start, TABLE_ALIGN), region.end - 7, TABLE_ALIGN)):
                checked += 1
                if tick is not None and checked % TICK_EVERY == 0:
                    tick()
                if not valid_sp(reader.u32(address)) or not odd_handler(reader.u32(address + 4)):
                    continue
                survivors += 1
                if survivors > MAX_SURVIVORS:
                    raise LimitError(f"more than {MAX_SURVIVORS} positions pass the quick vector table check in "
                                     f"the region at {region.start:#x}", address)
                words = _read_words(image, address)
                at_reset = address == reset_position
                if at_reset or _full_rules(words, profile):
                    if len(found) >= MAX_CANDIDATES:
                        warnings.append(f"more than {MAX_CANDIDATES} positions pass the vector table checks; the "
                                        f"image from {address:#x} on was not scanned for vector tables.")
                        return found, warnings
                    found.append(_Candidate(address, words, at_reset))
        except LimitError as exc:
            warnings.append(f"{exc}; the rest of that region was not scanned for vector tables.")
    return found, warnings


def _spans(candidates: Sequence[_Candidate], profile: Optional[Profile]) -> _Spans:
    """The system entries of every plausible table (handler targets inside them are implausible)."""
    spans = [(c.address, c.address + 4 * len(c.words)) for c in candidates
             if _full_rules(c.words, profile) or c.at_reset]
    return _Spans(spans)


def _limits(irq_hint: Optional[int], profile: Optional[Profile]) -> Tuple[int, bool, int]:
    cap = irq_cap(profile)
    hinted = irq_hint is not None
    return (max(0, min(irq_hint, cap)) if irq_hint is not None else cap), hinted, cap


def _reference(image: Image, others: Sequence[_Candidate], limit: int, hinted: bool, cap: int,
               profile: Optional[Profile], spans: _Spans, tick: Tick
               ) -> Tuple[int, Optional[int], Optional[BaseCheck]]:
    """Without a usable table at the reset position: the strongest table elsewhere decides the load address.

    Returns the delta, the address of the deciding table and its base check.
    """
    best: Optional[Tuple[int, int]] = None  # (-distinct targets, address)
    chosen: Optional[_Candidate] = None
    for candidate in others:
        if tick is not None:
            tick()
        distinct = len({target for _slot, target in _handler_targets(candidate.words)})
        if distinct < STRONG_TARGETS:
            continue
        key = (-distinct, candidate.address)
        if best is None or key < best:
            best, chosen = key, candidate
    if chosen is None:
        return 0, None, None
    fit, check, status = _judge(image, chosen.address, chosen.words, limit, hinted, cap, profile, spans)
    if status == REJECT:
        return 0, None, None
    return fit.delta, chosen.address, check


def find_tables(image: Image, irq_hint: Optional[int] = None, profile: Optional[Profile] = None,
                tick: Tick = None) -> TableSearch:
    """Every vector table of ``image`` with its status (see the module doc).

    The table at the reset position decides the load address; tables
    elsewhere are judged against the same load address.  Without one, the
    strongest table elsewhere decides.  A table found only by the scan is
    applied when it is strong (see :func:`_strong`), else listed as a
    candidate.  Candidates are judged in address order; once
    :data:`MAX_TABLES` tables are kept, judging stops at the next acceptable
    one (which only raises the warning), so at most that many tables are built.
    """
    candidates, warnings = _candidates(image, profile, tick)
    truncated = bool(warnings)  # every warning of the scan says that part of the image was not scanned
    spans = _spans(candidates, profile)
    limit, hinted, cap = _limits(irq_hint, profile)
    reset = next((c for c in candidates if c.at_reset), None)
    reset_table: Optional[VectorTable] = None
    delta = 0
    judged: Dict[int, BaseCheck] = {}
    if reset is not None:
        system = _system_run(reset.words, profile)
        fit, check, status = _judge(image, reset.address, system, limit, hinted, cap, profile, spans)
        reset_table = _build(reset.address, fit, check, status, ("at the reset position",))
        if status != REJECT:
            delta = check.delta
    others = [c for c in candidates if not c.at_reset and _full_rules(c.words, profile)]
    if reset_table is None or reset_table.status == REJECT:
        delta, deciding, check_or_none = _reference(image, others, limit, hinted, cap, profile, spans, tick)
        if deciding is not None and check_or_none is not None:
            judged[deciding] = check_or_none
    primary_sp = reset_table.sp if reset_table is not None and reset_table.status == APPLY else None
    # The reset position is the start of the first region, so its table comes first in address order.
    kept: List[VectorTable] = [reset_table] if reset_table is not None and reset_table.status != REJECT else []
    rejected = 0
    for candidate in others:
        if tick is not None:
            tick()
        # Only the reset position can be unaligned, so only a scan table can start inside an earlier table.
        if kept and candidate.address < kept[-1].end:
            rejected += 1
            continue
        fit = _fit(image, candidate.address, candidate.words, delta, limit, hinted, cap, profile, spans)
        if not fit.ok or not _reserved_clean(image, candidate.address, candidate.words, delta):
            rejected += 1
            continue
        if len(kept) >= MAX_TABLES:
            warnings.append(f"more than {MAX_TABLES} vector tables were found; only the first {MAX_TABLES} are used.")
            truncated = True
            break
        start, _end = _region_bounds(image, candidate.address)
        inside, total, ratio = _current_counts(image, fit)
        check = judged.get(candidate.address) or BaseCheck(start, inside, total, ratio, delta, None, None,
                                                           start + delta if delta else None, delta == 0, (), "",
                                                           fit.evidence)
        if delta:
            status = BASE_MISMATCH
        else:
            status = APPLY if _strong(image, candidate.address, fit, primary_sp) else CANDIDATE
        kept.append(_build(candidate.address, fit, check, status, ("128-byte aligned scan",)))
    usable = [t for t in kept if t.status != CANDIDATE]
    if usable:
        primary = next((t for t in usable if reset is not None and t.address == reset.address), usable[0])
        kept = [dataclasses.replace(t, primary=True) if t is primary else t for t in kept]
    if reset_table is not None and reset_table.status == REJECT:
        kept.insert(0, reset_table)  # reported (why the start of the image is not a table), never applied
    return TableSearch(tuple(kept), rejected, tuple(warnings), truncated)


def table_at(image: Image, address: int, irq_hint: Optional[int] = None, profile: Optional[Profile] = None,
             delta: int = 0, evidence: Tuple[str, ...] = ()) -> Tuple[Optional[VectorTable], str]:
    """The table at ``address`` (for example where a VTOR write points), or ``None`` and the reason.

    A table found this way needs only the architectural checks: the write
    itself is the evidence, so its reserved entries are not checked.
    """
    words = _read_words(image, address)
    if len(words) < SYSTEM_WORDS:
        return None, "fewer than 16 words of the image are there"
    if not valid_sp(words[0]):
        return None, f"the first word {words[0]:#010x} is not an initial stack pointer"
    if not odd_handler(words[1]):
        return None, f"the Reset entry {words[1]:#010x} is not a Thumb handler address"
    if not _full_rules(words, profile):
        return None, "a system entry is neither 0 nor a Thumb handler address"
    limit, hinted, cap = _limits(irq_hint, profile)
    fit = _fit(image, address, words, delta, limit, hinted, cap, profile)
    if not fit.ok:
        return None, fit.problem
    start, _end = _region_bounds(image, address)
    inside, total, ratio = _current_counts(image, fit)
    check = BaseCheck(start, inside, total, ratio, delta, None, None, start + delta if delta else None,
                      delta == 0, (), "", fit.evidence)
    return _build(address, fit, check, APPLY if delta == 0 else BASE_MISMATCH, evidence), ""


def clamp_irqs(table: VectorTable, cap: int) -> VectorTable:
    """``table`` with at most ``cap`` external interrupts (when the final profile allows fewer)."""
    if table.irq_count <= cap:
        return table
    return dataclasses.replace(table, entries=table.entries[:SYSTEM_WORDS + cap], irq_count=cap,
                               stop_reason=f"profile limit ({cap} interrupts)")
