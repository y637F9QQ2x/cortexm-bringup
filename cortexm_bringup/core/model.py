"""Immutable records shared by the core modules (no Binary Ninja types, no mutable defaults)."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .reader import ByteReader

__all__ = [
    "APPLY", "BASE_MISMATCH", "CANDIDATE", "PROFILE_NAMES", "REJECT", "STATUSES", "BaseCheck", "BitbandAccess", "ControlWrite", "DataNote",
    "Decoded", "Evidence", "Existing", "Field", "FunctionLabel", "HandlerName", "Image", "MairWrite", "MemoryPage",
    "MpuRegion", "Plan", "Profile", "Region", "SauRegion", "ScsBlock", "Segment", "SiteNote", "SramGuess", "StoreEvent",
    "SvdInfo", "TableLayout", "Unresolved", "Veneer", "VectorTable", "VtorWrite", "cap_lines",
]

#: Vector table outcomes: applied, found but the load address disagrees with it, found by the scan alone without
#: enough evidence to apply it (reported only), or not a table.
APPLY = "APPLY"
BASE_MISMATCH = "BASE_MISMATCH"
CANDIDATE = "CANDIDATE"
REJECT = "REJECT"
STATUSES = (APPLY, BASE_MISMATCH, CANDIDATE, REJECT)

#: ``(version, mainline, name)`` of the four profiles.
PROFILE_NAMES = ((6, False, "armv6-m"), (7, True, "armv7-m"), (8, False, "armv8-m.base"), (8, True, "armv8-m.main"))


def cap_lines(lines: Sequence[str], limit: int, what: str = "warnings") -> Tuple[str, ...]:
    """At most ``limit`` of ``lines`` (duplicates dropped), then one line that counts the rest."""
    unique = tuple(dict.fromkeys(lines))
    if len(unique) <= limit:
        return unique
    return unique[:limit] + (f"... and {len(unique) - limit} more {what}",)


def _profile_name(version: int, mainline: bool) -> Optional[str]:
    return next((name for v, m, name in PROFILE_NAMES if v == version and m == mainline), None)


@dataclass(frozen=True, slots=True)
class Segment:
    """A segment of the view: ``file_backed`` when the file supplies its bytes."""

    start: int
    end: int
    file_backed: bool = True
    executable: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.start <= self.end:
            raise ValueError("a segment needs 0 <= start <= end")


@dataclass(frozen=True, slots=True)
class Region:
    """File-backed bytes mapped at ``start``."""

    start: int
    data: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.data, (bytes, bytearray)):
            raise TypeError("region data must be bytes")
        if self.start < 0:
            raise ValueError("a region cannot start below 0")

    @property
    def end(self) -> int:
        return self.start + len(self.data)


class Image:
    """The file-backed bytes of a view (sorted, non-overlapping regions) and all of its segments."""

    __slots__ = ("regions", "segments", "_starts", "_readers")

    def __init__(self, regions: Sequence[Region], segments: Sequence[Segment] = ()) -> None:
        ordered = tuple(sorted((r for r in regions if len(r.data)), key=lambda r: r.start))
        for left, right in zip(ordered, ordered[1:]):
            if right.start < left.end:
                raise ValueError("image regions overlap")
        self.regions: Tuple[Region, ...] = ordered
        derived = tuple(Segment(r.start, r.end, True, True) for r in ordered)
        self.segments: Tuple[Segment, ...] = tuple(sorted(segments, key=lambda s: (s.start, s.end))) or derived
        self._starts = tuple(r.start for r in ordered)
        self._readers = tuple(ByteReader(r.data, r.start) for r in ordered)

    @property
    def first_start(self) -> Optional[int]:
        """Where the first file-backed region starts: the reset position of a raw image."""
        return self.regions[0].start if self.regions else None

    @property
    def size(self) -> int:
        return sum(len(r.data) for r in self.regions)

    def reader_at(self, addr: int) -> Optional[ByteReader]:
        index = bisect.bisect_right(self._starts, addr) - 1
        if index < 0:
            return None
        reader = self._readers[index]
        return reader if reader.contains(addr) else None

    def region_of(self, addr: int) -> Optional[Region]:
        index = bisect.bisect_right(self._starts, addr) - 1
        if index < 0 or not self._readers[index].contains(addr):
            return None
        return self.regions[index]

    def in_file(self, addr: int, n: int = 1) -> bool:
        """Whether the ``n`` bytes at ``addr`` are file-backed (inside one region)."""
        reader = self.reader_at(addr)
        return reader is not None and reader.contains(addr, n)

    def read_u32(self, addr: int) -> Optional[int]:
        reader = self.reader_at(addr)
        return reader.u32(addr) if reader is not None and reader.contains(addr, 4) else None

    def read_u16(self, addr: int) -> Optional[int]:
        reader = self.reader_at(addr)
        return reader.u16(addr) if reader is not None and reader.contains(addr, 2) else None

    def segments_overlapping(self, start: int, end: int) -> Tuple[Segment, ...]:
        return tuple(s for s in self.segments if s.start < end and start < s.end)

    def segment_at(self, addr: int) -> Optional[Segment]:
        return next((s for s in self.segments if s.start <= addr < s.end), None)


@dataclass(frozen=True, slots=True)
class Profile:
    """An architecture profile and where it came from (setting, SVD, evidence or default)."""

    version: int
    mainline: bool
    source: str = "default"

    def __post_init__(self) -> None:
        if _profile_name(self.version, self.mainline) is None:
            raise ValueError(f"no Cortex-M profile v{self.version} (mainline={self.mainline})")

    @property
    def name(self) -> str:
        return str(_profile_name(self.version, self.mainline))


@dataclass(frozen=True, slots=True)
class Evidence:
    """Observations that point at ARMv8-M or at a mainline profile."""

    v8: Tuple[str, ...] = ()
    mainline: Tuple[str, ...] = ()

    def merged(self, other: "Evidence") -> "Evidence":
        return Evidence(_unique(self.v8 + other.v8), _unique(self.mainline + other.mainline))


def _unique(items: Tuple[str, ...]) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True, slots=True)
class BaseCheck:
    """How well the handler entries of a table fit the current load address.

    ``also`` are other load addresses at which the table fits exactly as
    well (the check cannot tell them apart), ``reason`` says why the current
    load address does not fit, and ``evidence`` counts the handler targets
    that look like function starts at the chosen load address.
    """

    current_base: int
    in_image: int
    total: int
    ratio: float
    delta: int = 0
    feasible_lo: Optional[int] = None
    feasible_hi: Optional[int] = None
    suggested_base: Optional[int] = None
    ok: bool = False
    also: Tuple[int, ...] = ()
    reason: str = ""
    evidence: int = 0


@dataclass(frozen=True, slots=True)
class VectorTable:
    """A vector table candidate: its words, how it was judged and why."""

    address: int
    entries: Tuple[int, ...]
    irq_count: int
    stop_reason: str
    score: int
    base_check: BaseCheck
    evidence: Tuple[str, ...] = ()
    lpc_checksum: bool = False
    primary: bool = False
    status: str = REJECT
    slot7: str = "absent"

    @property
    def end(self) -> int:
        return self.address + 4 * len(self.entries)

    @property
    def sp(self) -> int:
        return self.entries[0]

    @property
    def reset(self) -> int:
        return self.entries[1]


@dataclass(frozen=True, slots=True)
class HandlerName:
    """The name planned for one handler target and the table slots that point at it."""

    target: int
    name: str
    slots: Tuple[int, ...]
    table: int


@dataclass(frozen=True, slots=True)
class FunctionLabel:
    """A Thumb function to create (``address`` has the Thumb bit cleared) and its name.

    ``create`` is false for a label only (an SG veneer, whose first
    instruction Binary Ninja 6.0's Thumb-2 decoder shows as an LDRD).
    """

    address: int
    name: str
    create: bool = True


@dataclass(frozen=True, slots=True)
class Field:
    """One member of a register block or table structure (``count`` > 1 makes it an array)."""

    name: str
    offset: int
    width: int = 4
    count: int = 1

    @property
    def size(self) -> int:
        return self.width * self.count

    @property
    def end(self) -> int:
        return self.offset + self.size


@dataclass(frozen=True, slots=True)
class TableLayout:
    """The structure type, symbol and handler references of an applied vector table."""

    address: int
    type_name: str
    symbol: str
    fields: Tuple[Field, ...]
    refs: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ScsBlock:
    """A core register block: its symbol, structure type, address and members."""

    symbol: str
    type_name: str
    base: int
    size: int
    fields: Tuple[Field, ...]
    note: str = ""

    @property
    def end(self) -> int:
        return self.base + self.size


@dataclass(frozen=True, slots=True)
class MemoryPage:
    """An unbacked, writable, non-executable segment the plugin adds (with its section name)."""

    section: str
    start: int
    length: int
    reason: str = ""

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True, slots=True)
class SramGuess:
    start: int
    end: int
    reason: str


@dataclass(frozen=True, slots=True)
class Veneer:
    """An SG instruction: ``veneer`` when a B.W to code in the image follows it, else ``inline``."""

    address: int
    target: Optional[int]
    kind: str


@dataclass(frozen=True, slots=True)
class StoreEvent:
    """A store found in a function's MLIL: constant destination, value ``None`` when not constant.

    ``path_break`` is true when the stores listed before this one in the
    same function do not reach it on every path (a branch target, a join of
    several paths or a block that is not the only successor of the one
    before): register state carried from them is then not trusted.
    """

    function: int
    site: int
    address: int
    width: int
    value: Optional[int]
    path_break: bool = False


@dataclass(frozen=True, slots=True)
class VtorWrite:
    site: int
    function: int
    bank: str
    value: Optional[int]
    outcome: str
    table: Optional[int] = None
    note: str = ""


@dataclass(frozen=True, slots=True)
class ControlWrite:
    """A write to MPU_CTRL or SAU_CTRL and its decoded bits."""

    block: str
    bank: str
    site: int
    function: int
    value: Optional[int]
    text: str


@dataclass(frozen=True, slots=True)
class MairWrite:
    bank: str
    index: int
    site: int
    function: int
    value: Optional[int]
    attrs: Tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MpuRegion:
    """One MPU region as a function programs it; ``None`` marks what the stores did not determine."""

    bank: str
    number: Optional[int]
    base: Optional[int]
    limit: Optional[int]
    enabled: Optional[bool]
    ap: str
    xn: Optional[bool]
    attrs: str
    srd: Optional[int]
    site: int
    function: int
    issues: Tuple[str, ...] = ()
    layout: str = "PMSAv7"


@dataclass(frozen=True, slots=True)
class SauRegion:
    number: Optional[int]
    base: Optional[int]
    limit: Optional[int]
    nsc: Optional[bool]
    enabled: Optional[bool]
    site: int
    function: int
    issues: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BitbandAccess:
    site: int
    function: int
    alias: int
    word: int
    bit: int
    window: str
    note: str = ""


@dataclass(frozen=True, slots=True)
class Unresolved:
    """A register write whose effect could not be determined (reported, never guessed)."""

    site: int
    function: int
    register: str
    reason: str


@dataclass(frozen=True, slots=True)
class DataNote:
    """A comment line for a data address (tables, handlers, veneers, register blocks)."""

    address: int
    line: str


@dataclass(frozen=True, slots=True)
class SiteNote:
    """A comment line for a code address inside a function (decoded register writes, bit-band accesses)."""

    function: int
    site: int
    line: str


@dataclass(frozen=True, slots=True)
class Existing:
    """What the view already holds at core register addresses (from the adapter).

    ``symbols`` are ``(address, name)`` of every symbol found there and
    ``data_types`` are ``(address, type text)`` of the user data variables at
    those addresses, so the plugin's own earlier work can be told apart from
    an SVD import or the user's names.
    """

    symbols: Tuple[Tuple[int, str], ...] = ()
    data_types: Tuple[Tuple[int, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SvdInfo:
    """What the plugin reads from a CMSIS-SVD file: ``<cpu>`` and the ``<interrupt>`` elements."""

    device_name: str = ""
    cpu_name: str = ""
    profile_hint: Optional[str] = None
    num_interrupts: Optional[int] = None
    nvic_prio_bits: Optional[int] = None
    vtor_present: Optional[bool] = None
    mpu_present: Optional[bool] = None
    fpu_present: Optional[bool] = None
    sau_regions: Optional[int] = None
    interrupts: Tuple[Tuple[int, str, str, str], ...] = ()
    warnings: Tuple[str, ...] = ()

    @property
    def irq_count(self) -> Optional[int]:
        """``deviceNumInterrupts`` when given, else the highest interrupt value plus one."""
        if self.num_interrupts is not None:
            return self.num_interrupts
        if self.interrupts:
            return max(value for value, _name, _description, _peripheral in self.interrupts) + 1
        return None

    def interrupt_names(self) -> Tuple[Tuple[int, str], ...]:
        return tuple((value, name) for value, name, _description, _peripheral in self.interrupts)


@dataclass(frozen=True, slots=True)
class Plan:
    """Pass 1: everything found from the bytes alone and what applying it changes."""

    profile: Profile
    profile_notes: Tuple[str, ...] = ()
    tables: Tuple[VectorTable, ...] = ()
    rejected: int = 0
    apply: bool = True
    names: Tuple[HandlerName, ...] = ()
    layouts: Tuple[TableLayout, ...] = ()
    functions: Tuple[FunctionLabel, ...] = ()
    outside: Tuple[Tuple[int, int, int], ...] = ()
    sram: Optional[SramGuess] = None
    sram_note: str = ""
    blocks: Tuple[ScsBlock, ...] = ()
    skipped_blocks: Tuple[Tuple[str, str], ...] = ()
    pages: Tuple[MemoryPage, ...] = ()
    skipped_pages: Tuple[Tuple[str, str], ...] = ()
    veneers: Tuple[Veneer, ...] = ()
    nsc: Optional[Tuple[int, int]] = None
    refs: Tuple[Tuple[int, int], ...] = ()
    svd: Optional[SvdInfo] = None
    notes: Tuple[DataNote, ...] = ()
    warnings: Tuple[str, ...] = ()
    evidence: Evidence = Evidence()
    setting: str = "auto"
    existing: Existing = Existing()
    image_base: Optional[int] = None
    map_core: bool = True
    #: True when a cap of the table search (or of the SG search) dropped positions: those counts are lower bounds.
    tables_truncated: bool = False
    veneers_truncated: bool = False

    @property
    def primary(self) -> Optional[VectorTable]:
        return next((t for t in self.tables if t.primary), None)


@dataclass(frozen=True, slots=True)
class Decoded:
    """Pass 2: what the register writes in the analyzed code say."""

    profile: Profile
    profile_notes: Tuple[str, ...] = ()
    events: int = 0
    vtor: Tuple[VtorWrite, ...] = ()
    tables: Tuple[VectorTable, ...] = ()
    names: Tuple[HandlerName, ...] = ()
    layouts: Tuple[TableLayout, ...] = ()
    functions: Tuple[FunctionLabel, ...] = ()
    mpu: Tuple[MpuRegion, ...] = ()
    mpu_ctrl: Tuple[ControlWrite, ...] = ()
    mair: Tuple[MairWrite, ...] = ()
    sau: Tuple[SauRegion, ...] = ()
    sau_ctrl: Tuple[ControlWrite, ...] = ()
    unresolved: Tuple[Unresolved, ...] = ()
    other_writes: int = 0
    bitband: Tuple[BitbandAccess, ...] = ()
    bitband_skipped: int = 0
    veneer_checks: Tuple[Tuple[int, Optional[bool]], ...] = ()
    blocks: Tuple[ScsBlock, ...] = ()
    pages: Tuple[MemoryPage, ...] = ()
    site_notes: Tuple[SiteNote, ...] = ()
    data_notes: Tuple[DataNote, ...] = ()
    warnings: Tuple[str, ...] = ()
    ran: bool = True
    #: True when the region cap dropped MPU (or SAU) region records: those counts are lower bounds.
    mpu_truncated: bool = False
    sau_truncated: bool = False
    #: ``(function, site)`` of every bit-band access found (annotated or not), so a ``[cortexm] bit-band alias``
    #: line an earlier run left at a site this run gives no note is removed.
    bitband_sites: Tuple[Tuple[int, int], ...] = ()
