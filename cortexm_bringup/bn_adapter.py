"""Binary Ninja glue: read the view for the core, apply its plans, collect the analyzed register writes."""

from __future__ import annotations

import itertools
import pathlib
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core import scs
from .core.errors import POLL_INTERVAL, AnalysisCancelled
from .core.bringup import BITBAND_PREFIX, MAX_BITBAND_REFS
from .core.memmap import ALIAS_WINDOWS
from .core.naming import generated_name
from .core.model import (DataNote, Decoded, Existing, Field, FunctionLabel, Image, MemoryPage, Plan, Region,
                         ScsBlock, Segment, SiteNote, StoreEvent, TableLayout)
from .core.programming import MAX_EVENTS, bank_of
from .core.report import MAX_HANDLERS, METADATA_FORMAT, METADATA_VERSION, merge_comment, plain

__all__ = [
    "ARCHITECTURES", "LOGGER_NAME", "MAX_IMAGE_BYTES", "MAX_SVD_BYTES", "METADATA_KEY", "Accesses", "ApplySummary",
    "apply_pass1", "apply_pass2", "collect_accesses", "collect_bitband_refs", "collect_store_events",
    "existing_state", "image_from_view", "keep_earlier_names", "log", "previous_names", "read_svd", "show_message",
    "show_report", "store_state", "stored_state", "ui_enabled", "view_problem", "wait_for_analysis",
]

LOGGER_NAME = "Cortex-M Bring-up"
#: Where the versioned summary of the last run is stored (``bv.query_metadata``).
METADATA_KEY = "cortexm_bringup.state"
ARCHITECTURES = ("armv7", "thumb2")
BIG_ENDIAN_ARCHITECTURES = ("armv7eb", "thumb2eb")
#: Most file-backed bytes read from a view; segments past it are not searched.
MAX_IMAGE_BYTES = 256 << 20
MAX_SVD_BYTES = 64 << 20
MAX_LOGGED_ERRORS = 20
#: Edits between two cancellation polls at most (an edit also polls once :data:`POLL_INTERVAL` seconds passed since
#: the last poll), and functions walked between two.
EDIT_POLL = 1024
FUNCTION_POLL = 256
#: Entry functions of the view looked at when deciding what on a vector table is analysis code.
MAX_ENTRY_FUNCTIONS = 4096
#: Functions whose MLIL is walked at most, expression nodes looked at per instruction, and their nesting depth.
MAX_FUNCTIONS = 1 << 18
MAX_NODES = 4096
MAX_DEPTH = 64
#: Seconds between two looks at the analysis state, and how long an idle state right after the update request is
#: trusted to mean "nothing to do" (the update may not have started yet).
ANALYSIS_POLL = 0.1
IDLE_GRACE = 0.5
#: Addresses named as examples in one aggregated warning.
MAX_EXAMPLES = 3

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


# --------------------------------------------------------------------------- view -> core inputs


def view_problem(bv) -> Optional[str]:
    """Why ``bv`` cannot be brought up (``None`` when it can): it must be a little-endian ARM/Thumb view."""
    arch = getattr(bv, "arch", None)
    name = str(getattr(arch, "name", "") or "")
    if name not in ARCHITECTURES and name not in BIG_ENDIAN_ARCHITECTURES:
        what = f"its architecture is {name}" if name else "it has no architecture (a Raw view)"
        return (f"This view cannot be brought up: {what}. Open the image as a Mapped view (Open with Options), "
                "choose the platform thumb2 (or armv7) and set the load address.")
    try:
        little = name in ARCHITECTURES and bv.endianness == bn.Endianness.LittleEndian
    except Exception:  # an unexpected view: treat as not little-endian
        little = False
    if not little:
        return ("This view is big-endian; Cortex-M images are little-endian. Open the image as a Mapped view with "
                "the platform thumb2 (or armv7) and set the load address.")
    return None


def image_from_view(bv, max_bytes: int = MAX_IMAGE_BYTES) -> Tuple[Image, Tuple[str, ...]]:
    """The file-backed bytes and all segments of ``bv`` as a core :class:`Image` (at most ``max_bytes`` read)."""
    overlapping: List[int] = []
    too_much: List[int] = []
    segments: List[Segment] = []
    regions: List[Region] = []
    total = 0
    for segment in sorted(getattr(bv, "segments", None) or [], key=lambda s: s.start):
        start, end = int(segment.start), int(segment.end)
        if end <= start:
            continue
        backed = max(0, min(end - start, int(getattr(segment, "data_length", end - start))))
        segments.append(Segment(start, end, backed > 0, bool(getattr(segment, "executable", False))))
        if not backed or not getattr(segment, "readable", True):
            continue
        if regions and start < regions[-1].end:
            overlapping.append(start)
            continue
        if total + backed > max_bytes:
            too_much.append(start)
            continue
        data = bytes(bv.read(start, backed) or b"")
        total += len(data)
        if data:
            regions.append(Region(start, data))
    warnings = []
    if overlapping:
        warnings.append(_counted(overlapping, "the segment at {} overlaps the one before it; it is not searched",
                                 "{} segments overlap the ones before them ({}); they are not searched"))
    if too_much:
        limit = f"the view has more than {max_bytes >> 20} MiB of file-backed bytes; "
        warnings.append(_counted(too_much, limit + "the segment at {} is not searched",
                                 limit + "{} segments ({}) are not searched"))
    return Image(regions, segments), tuple(warnings)


def _counted(addresses: Sequence[int], one: str, many: str) -> str:
    """One warning for ``addresses``: ``one`` names the only one, ``many`` counts them and names a few."""
    if len(addresses) == 1:
        return one.format(f"{addresses[0]:#x}")
    shown = ", ".join(f"{address:#x}" for address in addresses[:MAX_EXAMPLES])
    return many.format(len(addresses), shown + (", ..." if len(addresses) > MAX_EXAMPLES else ""))


def existing_state(bv, cancelled: Cancelled = None) -> Existing:
    """The symbols and user data variables the view already has where core register blocks go."""
    symbols: List[Tuple[int, str]] = []
    types: List[Tuple[int, str]] = []
    for start, length in scs.probe_ranges():
        for address in range(start, start + length, 4):
            if address % 0x1000 == 0 and cancelled is not None and cancelled():
                raise AnalysisCancelled("cancelled while reading the view")
            try:
                symbol = bv.get_symbol_at(address)
                if symbol is not None:
                    symbols.append((address, str(symbol.name)))
                variable = bv.get_data_var_at(address)
                if variable is not None and not getattr(variable, "auto_discovered", True):
                    types.append((address, str(variable.type)))
            except Exception as exc:  # one odd address must not stop the run
                log("debug", f"could not inspect {address:#x}: {exc}")
    return Existing(tuple(symbols), tuple(types))


def read_svd(path: str) -> Tuple[Optional[bytes], Optional[str]]:
    """The bytes of the SVD file at ``path`` (at most :data:`MAX_SVD_BYTES`), or ``None`` and why not."""
    try:
        size = pathlib.Path(path).stat().st_size
    except OSError as exc:
        return None, f"the SVD file {path} could not be read ({exc}); the run continues without it"
    if size > MAX_SVD_BYTES:
        return None, f"the SVD file {path} is larger than {MAX_SVD_BYTES >> 20} MiB; the run continues without it"
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_SVD_BYTES + 1)
    except OSError as exc:
        return None, f"the SVD file {path} could not be read ({exc}); the run continues without it"
    if len(data) > MAX_SVD_BYTES:
        return None, f"the SVD file {path} is larger than {MAX_SVD_BYTES >> 20} MiB; the run continues without it"
    return data, None


def _analysis_progress(bv) -> Optional[Any]:
    """One snapshot of the analysis progress (``state``, and a text for the status bar), or ``None``."""
    try:
        progress = bv.analysis_progress
        int(progress.state)
        return progress
    except Exception:  # no progress API: the caller stops waiting
        return None


def wait_for_analysis(bv, cancelled: Cancelled = None, progress: Progress = None) -> bool:
    """Start Binary Ninja's analysis of what pass 1 created and wait until it is idle (background task only).

    Polls the analysis state and ``cancelled`` every :data:`ANALYSIS_POLL`
    seconds, so Cancel works while Binary Ninja analyzes.  Returns False when
    cancelled first; the analysis itself goes on.
    """
    bv.update_analysis()
    idle = (int(bn.AnalysisState.IdleState), int(bn.AnalysisState.HoldState))
    started = time.monotonic()
    busy = False
    while True:
        if cancelled is not None and cancelled():
            return False
        current = _analysis_progress(bv)
        if current is None:
            return True
        if int(current.state) in idle:
            if busy or time.monotonic() - started >= IDLE_GRACE:
                return True
        else:
            busy = True
            if progress is not None:
                progress(f"Waiting for analysis ({current})")
        time.sleep(ANALYSIS_POLL)


def _constant(expr) -> Optional[int]:
    """The constant an MLIL expression evaluates to, or ``None``."""
    try:
        value = expr.value
        if value.type in (bn.RegisterValueType.ConstantValue, bn.RegisterValueType.ConstantPointerValue):
            return int(value.value) & 0xFFFFFFFF
    except Exception:  # an expression without a value
        return None
    return None


_STORES = (bn.MediumLevelILOperation.MLIL_STORE, bn.MediumLevelILOperation.MLIL_STORE_STRUCT)
_LOADS = (bn.MediumLevelILOperation.MLIL_LOAD, bn.MediumLevelILOperation.MLIL_LOAD_STRUCT)
_STRUCTS = (bn.MediumLevelILOperation.MLIL_STORE_STRUCT, bn.MediumLevelILOperation.MLIL_LOAD_STRUCT)


def _address(expr, operand) -> Optional[int]:
    """The constant address an MLIL load or store accesses (``None`` when it is not a constant)."""
    address = _constant(operand)
    if address is not None and expr.operation in _STRUCTS:
        address = (address + int(expr.offset)) & 0xFFFFFFFF
    return address


def _in_alias_window(address: int) -> bool:
    return any(start <= address < end for _window, start, end, _base in ALIAS_WINDOWS)


def _accesses(instruction) -> List[Tuple[str, int, int, int, Optional[int]]]:
    """``(kind, address, site, width, value)`` of the constant-address stores and loads in one MLIL instruction.

    The expression tree is walked iteratively, at most :data:`MAX_NODES`
    nodes and :data:`MAX_DEPTH` levels deep, so a load nested in a condition
    or a call argument is found too.
    """
    found: List[Tuple[str, int, int, int, Optional[int]]] = []
    stack = [(instruction, 0)]
    visited = 0
    while stack and visited < MAX_NODES:
        expr, depth = stack.pop()
        visited += 1
        operation = expr.operation
        if operation in _STORES:
            address = _address(expr, expr.dest)
            if address is not None:
                found.append(("store", address, int(expr.address), int(expr.size), _constant(expr.src)))
        elif operation in _LOADS:
            address = _address(expr, expr.src)
            if address is not None:
                found.append(("load", address, int(expr.address), int(expr.size), None))
        if depth >= MAX_DEPTH:
            continue
        for operand in expr.operands:
            if isinstance(operand, bn.MediumLevelILInstruction):
                stack.append((operand, depth + 1))
            elif isinstance(operand, list):
                stack.extend((item, depth + 1) for item in operand if isinstance(item, bn.MediumLevelILInstruction))
    return found


def _edges(blocks: Sequence[Any]) -> Optional[Tuple[Dict[int, List[int]], Dict[int, List[int]]]]:
    """Successors and predecessors of each block (by its first instruction index), or ``None``."""
    try:
        successors = {int(b.start): [int(e.target.start) for e in b.outgoing_edges] for b in blocks}
        predecessors = {int(b.start): [int(e.source.start) for e in b.incoming_edges] for b in blocks}
    except Exception:  # edges unavailable: trust nothing across blocks
        return None
    return successors, predecessors


def _straight(edges: Optional[Tuple[Dict[int, List[int]], Dict[int, List[int]]]], with_events: FrozenSet[int],
              source: int, target: int) -> bool:
    """Whether every path to block ``target`` runs through block ``source`` with no other store between them:
    a chain of blocks each of which is the only successor of the one before and has no other predecessor."""
    if edges is None:
        return False
    successors, predecessors = edges
    cursor = source
    for _step in range(len(successors)):
        following = successors.get(cursor, [])
        if len(following) != 1 or len(predecessors.get(following[0], [])) != 1:
            return False
        cursor = following[0]
        if cursor == target:
            return True
        if cursor in with_events:
            return False
    return False


def _function_accesses(start: int, blocks: Sequence[Any]
                       ) -> Tuple[List[StoreEvent], List[Tuple[int, int, int]]]:
    """The register writes (with their path breaks) and the bit-band accesses of one function."""
    pending: List[Tuple[int, StoreEvent]] = []
    refs: List[Tuple[int, int, int]] = []
    for block in blocks:
        block_id = int(block.start)
        for instruction in block:
            for kind, address, site, width, value in _accesses(instruction):
                if _in_alias_window(address):
                    refs.append((start, site, address))
                elif kind == "store" and bank_of(address) is not None:
                    if value is not None and 0 < width < 4:
                        value &= (1 << (8 * width)) - 1
                    pending.append((block_id, StoreEvent(start, site, address, width, value)))
    events: List[StoreEvent] = []
    with_events = frozenset(block_id for block_id, _event in pending)
    edges = _edges(blocks) if len(with_events) > 1 else None
    for index, (block_id, event) in enumerate(pending):
        previous = pending[index - 1][0] if index else block_id
        if previous != block_id and not _straight(edges, with_events, previous, block_id):
            event = StoreEvent(event.function, event.site, event.address, event.width, event.value, True)
        events.append(event)
    return events, list(dict.fromkeys(refs))


@dataclass(frozen=True)
class Accesses:
    """What pass 2 reads from the analysis: register writes, bit-band accesses, their functions, warnings."""

    events: Tuple[StoreEvent, ...]
    bitband: Tuple[Tuple[int, int, int], ...]
    functions: Dict[int, Any]
    warnings: Tuple[str, ...]


def collect_accesses(bv, cancelled: Cancelled = None, progress: Progress = None) -> Accesses:
    """Constant-address stores into the System Control Space and constant-address loads and stores into the
    bit-band alias windows, from the MLIL of every function.

    The MLIL is walked instead of asking for code references: Binary Ninja
    6.0 records no code reference to an address that no segment maps (a
    probe found none to 0xE000ED08 or 0x42000084 in a view without those
    segments, although the MLIL stores to them), and the alias windows are
    never mapped.  Collection stops after :data:`~.core.programming.MAX_EVENTS`
    register writes and :data:`~.core.bringup.MAX_BITBAND_REFS` bit-band
    accesses (one more of each is kept so the core reports the cap).
    """
    warnings: List[str] = []
    try:
        functions = list(bv.functions)
    except Exception as exc:
        return Accesses((), (), {}, (f"could not list the functions: {exc}",))
    if len(functions) > MAX_FUNCTIONS:
        warnings.append(f"the view has more than {MAX_FUNCTIONS} functions; only the first {MAX_FUNCTIONS} are "
                        "read for register writes")
        functions = functions[:MAX_FUNCTIONS]
    events: List[StoreEvent] = []
    refs: List[Tuple[int, int, int]] = []
    used: Dict[int, Any] = {}
    failed: List[Tuple[int, str]] = []
    for index, function in enumerate(functions):
        if index % FUNCTION_POLL == 0:
            if cancelled is not None and cancelled():
                raise AnalysisCancelled("cancelled while reading register writes")
            if progress is not None and index:
                progress(f"Reading register writes ({index}/{len(functions)} functions)")
        try:
            start = int(function.start)
            mlil = function.mlil
            blocks = list(mlil.basic_blocks) if mlil is not None else []
            found, accesses = _function_accesses(start, blocks)
        except Exception as exc:
            failed.append((int(getattr(function, "start", 0) or 0), str(exc)))
            continue
        if found and len(events) <= MAX_EVENTS:
            events += found[:MAX_EVENTS + 1 - len(events)]
            used.setdefault(start, function)
        if accesses and len(refs) <= MAX_BITBAND_REFS:
            refs += accesses[:MAX_BITBAND_REFS + 1 - len(refs)]
            used.setdefault(start, function)
        if len(events) > MAX_EVENTS and len(refs) > MAX_BITBAND_REFS:
            break
    if len(events) > MAX_EVENTS:
        warnings.append(f"more than {MAX_EVENTS} register writes; the rest are not read")
    if failed:
        first, reason = failed[0]
        if len(failed) == 1:
            warnings.append(f"no MLIL for the function at {first:#x}: {reason}")
        else:
            others = ", ".join(f"{address:#x}" for address, _reason in failed[1:1 + MAX_EXAMPLES])
            warnings.append(f"no MLIL for {len(failed)} functions, for example the function at {first:#x}: {reason} "
                            f"(also {others}{', ...' if len(failed) > MAX_EXAMPLES + 1 else ''}); their register "
                            "writes are not decoded")
    return Accesses(tuple(events), tuple(refs), used, tuple(warnings))


def collect_store_events(bv, cancelled: Cancelled = None, progress: Progress = None
                         ) -> Tuple[Tuple[StoreEvent, ...], Dict[int, Any], Tuple[str, ...]]:
    """The register writes of :func:`collect_accesses`, their functions and the warnings."""
    found = collect_accesses(bv, cancelled, progress)
    return found.events, found.functions, found.warnings


def collect_bitband_refs(bv, cancelled: Cancelled = None) -> Tuple[Tuple[Tuple[int, int, int], ...], Dict[int, Any]]:
    """``(function, site, alias address)`` of every constant-address access to the two bit-band alias windows."""
    found = collect_accesses(bv, cancelled)
    return found.bitband, found.functions


# --------------------------------------------------------------------------- results -> view


@dataclass
class ApplySummary:
    segments: int = 0
    sections: int = 0
    functions: int = 0
    functions_removed: int = 0
    names: int = 0
    names_kept: int = 0
    types: int = 0
    data_vars: int = 0
    data_refs: int = 0
    comments: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False

    def rows(self) -> List[Tuple[str, str]]:
        return [("Segments added", str(self.segments)), ("Sections added", str(self.sections)),
                ("Functions created", str(self.functions)),
                ("Functions removed (code found on a vector table, or in the wrong instruction set)",
                 str(self.functions_removed)),
                ("Symbols defined", str(self.names)),
                ("Existing names kept", str(self.names_kept)), ("Types defined", str(self.types)),
                ("Data variables typed", str(self.data_vars)), ("Data references added", str(self.data_refs)),
                ("Comments added or updated", str(self.comments)),
                (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", str(self.errors))]

    def add(self, other: "ApplySummary") -> "ApplySummary":
        merged = ApplySummary()
        for name in ("segments", "sections", "functions", "functions_removed", "names", "names_kept", "types",
                     "data_vars", "data_refs", "comments", "errors"):
            setattr(merged, name, getattr(self, name) + getattr(other, name))
        merged.cancelled = self.cancelled or other.cancelled
        merged.reverted = self.reverted or other.reverted
        return merged


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


def _function_key(function: Any) -> Tuple[int, str]:
    """``(start, platform name)`` of a function; the architecture name stands in when it has no platform name."""
    name = str(getattr(getattr(function, "platform", None), "name", "") or "")
    if not name:
        name = str(getattr(getattr(function, "arch", None), "name", "") or "")
    return int(function.start), name


class _Writer:
    """Applies one plan and counts what happened; one failing edit never stops the others."""

    def __init__(self, bv, summary: ApplySummary, cancelled: Cancelled, ours: Dict[int, str]) -> None:
        self.bv = bv
        self.summary = summary
        self.cancelled = cancelled
        self.ours = ours
        self.edits = 0
        self.platform: Optional[Any] = None
        self._entries: Optional[FrozenSet[Tuple[int, str]]] = None
        self._due = time.monotonic() + POLL_INTERVAL
        self._comments: Dict[int, List[str]] = {}
        self._site_comments: Dict[Tuple[int, int], List[str]] = {}
        self._stale: Dict[Tuple[int, int], None] = {}

    def check(self) -> None:
        """Count one edit and ask ``cancelled`` every :data:`EDIT_POLL` edits or :data:`POLL_INTERVAL` seconds."""
        self.edits += 1
        if self.cancelled is None:
            return
        now = time.monotonic()
        if self.edits % EDIT_POLL == 0 or now >= self._due:
            self._due = now + POLL_INTERVAL
            if self.cancelled():
                raise AnalysisCancelled("cancelled while applying")

    def error(self, text: str) -> None:
        self.summary.errors += 1
        if self.summary.errors <= MAX_LOGGED_ERRORS:
            log("warn", text)
        elif self.summary.errors == MAX_LOGGED_ERRORS + 1:
            log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")

    # -- memory
    def page(self, page: MemoryPage) -> None:
        self.check()
        try:
            if self.bv.get_segment_at(page.start) is not None:
                return
            flags = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
            self.bv.add_user_segment(page.start, page.length, 0, 0, flags)
            self.summary.segments += 1
            if not self.bv.get_sections_at(page.start):
                self.bv.add_user_section(page.section, page.start, page.length,
                                         bn.SectionSemantics.ReadWriteDataSectionSemantics)
                self.summary.sections += 1
        except Exception as exc:
            self.error(f"could not add the segment {page.section} at {page.start:#x}: {exc}")

    # -- names
    def replaceable(self, address: int, existing: Any) -> bool:
        """Whether the plugin may rename the symbol ``existing`` at ``address``.

        It may rename a name it gave itself and an analysis placeholder
        (``sub_<hex>``, see :func:`~.core.naming.generated_name`); a user's name
        and a loader's auto name (an ELF's ``Reset_Handler``) are kept.  The
        plugin only defines user symbols, so an auto symbol is never its own,
        even when an earlier run planned (and stored) the same name for it.
        ``_start`` is a placeholder only where Binary Ninja synthesizes it: at
        the entry point of a Mapped or Raw view; an ELF's ``_start`` is kept.
        """
        if not getattr(existing, "auto", False):
            return self.ours.get(address) == existing.name
        if existing.name == "_start":
            return self.synthesized_start(address)
        return generated_name(existing.name)

    def synthesized_start(self, address: int) -> bool:
        """Whether a ``_start`` symbol at ``address`` is the one Binary Ninja gives a Mapped or Raw view's entry."""
        if str(getattr(self.bv, "view_type", "") or "") not in ("Mapped", "Raw"):
            return False
        try:
            if int(getattr(self.bv, "entry_point")) == address:
                return True
        except Exception as exc:  # no entry point API: the entry functions decide
            log("debug", f"no entry point: {exc}")
        return any(start == address for start, _platform in self.entry_keys())

    def symbol(self, address: int, name: str, kind) -> None:
        name = plain(name, 128)
        try:
            existing = self.bv.get_symbol_at(address)
            if existing is not None and existing.name == name:
                return  # already shows the name (an auto loader symbol stays the loader's)
            if existing is not None and not self.replaceable(address, existing):
                self.summary.names_kept += 1
                return
            self.bv.define_user_symbol(bn.Symbol(kind, address, name))
            self.summary.names += 1
        except Exception as exc:
            self.error(f"could not name {address:#x} {name!r}: {exc}")

    def thumb_platform(self, address: int) -> Optional[Any]:
        if self.platform is not None:
            return self.platform
        platform = getattr(self.bv, "platform", None)
        getter = getattr(platform, "get_associated_platform_by_address", None)
        if callable(getter):
            try:
                candidate, _start = getter(address | 1)
                if candidate is not None and getattr(getattr(candidate, "arch", None), "name", "") == "thumb2":
                    self.platform = candidate
                    return candidate
            except Exception as exc:
                log("debug", f"no associated platform for {address:#x}: {exc}")
        try:
            self.platform = bn.Architecture["thumb2"].standalone_platform
        except Exception as exc:
            self.error(f"no thumb2 platform: {exc}")
        return self.platform

    def entry_keys(self) -> FrozenSet[Tuple[int, str]]:
        """The view's entry functions (``entry_function`` and ``entry_functions``) as :func:`_function_key` keys.

        A key holds the platform as well as the start, so another function
        at the entry point (one the user made in the other instruction set)
        is not taken for the entry function.
        """
        if self._entries is not None:
            return self._entries
        keys: Set[Tuple[int, str]] = set()
        try:
            entry = getattr(self.bv, "entry_function", None)
            if entry is not None:
                keys.add(_function_key(entry))
        except Exception as exc:  # no entry function API: rely on the other signs
            log("debug", f"no entry function: {exc}")
        try:
            for function in itertools.islice(getattr(self.bv, "entry_functions", None) or (), MAX_ENTRY_FUNCTIONS):
                keys.add(_function_key(function))
        except Exception as exc:
            log("debug", f"no entry functions: {exc}")
        self._entries = frozenset(keys)
        return self._entries

    def is_entry(self, function: Any) -> bool:
        """Whether ``function`` is one of the view's entry functions (same start and platform)."""
        try:
            key = _function_key(function)
        except Exception as exc:
            log("debug", f"could not read a function's start or platform: {exc}")
            return False
        return key in self.entry_keys()

    def users_work(self, function: Any, address: int, entry: bool, own: str) -> bool:
        """Whether ``function`` at ``address`` on a vector table carries the user's own work.

        That is a user symbol that names code (not a data name, not ``own``
        and not a handler name an earlier run gave), or user annotations.
        ``entry`` says ``function`` itself is the view's entry function,
        which is not judged by its annotations (Binary Ninja creates it as a
        user function); any other function at the entry point is.
        """
        try:
            symbol = self.bv.get_symbol_at(address)
        except Exception as exc:
            log("debug", f"could not read the symbol at {address:#x}: {exc}")
            symbol = None
        if symbol is not None and not getattr(symbol, "auto", True) and \
                getattr(symbol, "type", None) != bn.SymbolType.DataSymbol and \
                str(symbol.name) not in (own, self.ours.get(address)):
            return True
        return not entry and bool(getattr(function, "has_user_annotations", False))

    def remove_analysis_functions(self, address: int, keep_thumb: bool, own: str = "") -> None:
        """Remove the functions analysis created at ``address`` (all of them, or those not decoded as Thumb).

        A Mapped view's entry point is the load address, so analysis
        disassembles the vector table there as code; an armv7 view may also
        hold ARM-mode functions at Thumb handler addresses.  At a handler
        address (``keep_thumb``) only auto functions that are not Thumb are
        removed: functions the user created are left alone.  On a vector
        table (``own`` is its symbol) ``auto`` does not tell analysis code
        apart, because Binary Ninja reports the entry function as created by
        the user, so every function is removed unless it carries the user's
        own work (see :meth:`users_work`).  Whether a function is the entry
        function is decided per function (start and platform), not per
        address, so a function the user changed beside it is kept.
        """
        try:
            found = list(self.bv.get_functions_at(address))
        except Exception as exc:
            self.error(f"could not list the functions at {address:#x}: {exc}")
            return
        for existing in found:
            arch = str(getattr(getattr(existing, "arch", None), "name", "") or "")
            if keep_thumb:
                if not getattr(existing, "auto", False) or arch in ("thumb2", ""):
                    continue
            elif self.users_work(existing, address, self.is_entry(existing), own):
                continue
            try:
                self.bv.remove_user_function(existing)
                self.summary.functions_removed += 1
            except Exception as exc:
                self.error(f"could not remove the function at {address:#x}: {exc}")

    def function(self, label: FunctionLabel) -> None:
        self.check()
        address = label.address & ~1
        if label.create:
            self.remove_analysis_functions(address, keep_thumb=True)
            try:
                platform = self.thumb_platform(address)
                if self.bv.get_function_at(address, platform) is None:
                    self.bv.create_user_function(address, platform)
                    self.summary.functions += 1
            except Exception as exc:
                self.error(f"could not create a function at {address:#x}: {exc}")
        self.symbol(address, label.name, bn.SymbolType.FunctionSymbol)

    # -- types
    def struct_type(self, name: str, fields: Sequence[Field], size: int):
        try:
            builder = bn.StructureBuilder.create(width=size)
            for field in fields:
                member = bn.Type.int(field.width, False)
                if field.count > 1:
                    member = bn.Type.array(member, field.count)
                builder.insert(field.offset, member, field.name)
            struct = bn.Type.structure_type(builder)
            self.bv.define_user_type(name, struct)
            self.summary.types += 1
            return bn.Type.named_type_from_registered_type(self.bv, name)
        except Exception as exc:
            self.error(f"could not define the type {name}: {exc}")
            return None

    def data_var(self, address: int, type_obj, symbol: str) -> None:
        self.check()
        if type_obj is None:
            return
        try:
            existing = self.bv.get_data_var_at(address)
            if existing is not None and not getattr(existing, "auto_discovered", True):
                text = str(existing.type)
                if text != str(type_obj) and scs.TYPE_PREFIX not in text:
                    self.summary.names_kept += 1
                    return  # the user typed this data differently
            named = self.bv.get_symbol_at(address)
            keep = named is not None and named.name != symbol and not self.replaceable(address, named)
            self.bv.define_user_data_var(address, type_obj, None if keep else symbol)
            self.summary.data_vars += 1
            if keep:
                self.summary.names_kept += 1
            elif named is None or named.name != symbol:
                self.summary.names += 1
        except Exception as exc:
            self.error(f"could not type {symbol} at {address:#x}: {exc}")

    def data_ref(self, source: int, target: int) -> None:
        self.check()
        try:
            self.bv.add_user_data_ref(source, target)
            self.summary.data_refs += 1
        except Exception as exc:
            self.error(f"could not add the reference {source:#x} -> {target:#x}: {exc}")

    # -- comments
    def comment(self, note: DataNote) -> None:
        self._comments.setdefault(note.address, []).append(note.line)

    def site_comment(self, note: SiteNote) -> None:
        self._site_comments.setdefault((note.function, note.site), []).append(note.line)

    def stale_bitband(self, sites: Sequence[Tuple[int, int]]) -> None:
        """Bit-band access sites this run gives no note: their ``[cortexm] bit-band alias`` lines are removed."""
        for key in sites:
            self._stale.setdefault(key, None)

    def flush(self, functions: Dict[int, Any]) -> None:
        for address, lines in self._comments.items():
            self.check()
            try:
                existing = self.bv.get_comment_at(address) or ""
                merged = merge_comment(existing, lines)
                if merged != existing:
                    self.bv.set_comment_at(address, merged)
                    self.summary.comments += 1
            except Exception as exc:
                self.error(f"could not comment {address:#x}: {exc}")
        for (start, site), lines in self._site_comments.items():
            self.check()
            function = functions.get(start)
            try:
                if function is None:
                    function = self.bv.get_function_at(start)
                if function is None:
                    self.error(f"no function at {start:#x} for the comment at {site:#x}")
                    continue
                existing = function.get_comment_at(site) or ""
                merged = merge_comment(existing, lines)
                if merged != existing:
                    function.set_comment_at(site, merged)
                    self.summary.comments += 1
            except Exception as exc:
                self.error(f"could not comment {site:#x}: {exc}")
        for start, site in self._stale:
            if (start, site) in self._site_comments:
                continue  # merged above: every earlier [cortexm] line there is already replaced
            self.check()
            function = functions.get(start)
            try:
                if function is None:
                    function = self.bv.get_function_at(start)
                if function is None:
                    continue  # nothing to clean without the function
                existing = function.get_comment_at(site) or ""
                kept = "\n".join(line for line in existing.split("\n") if not line.startswith(BITBAND_PREFIX))
                if kept != existing:
                    function.set_comment_at(site, kept)
                    self.summary.comments += 1
            except Exception as exc:
                self.error(f"could not update the comment at {site:#x}: {exc}")
        self._comments = {}
        self._site_comments = {}
        self._stale = {}

    # -- plans
    def blocks(self, blocks: Sequence[ScsBlock]) -> None:
        for block in blocks:
            type_obj = self.struct_type(block.type_name, block.fields, block.size)
            self.data_var(block.base, type_obj, block.symbol)

    def tables(self, layouts: Sequence[TableLayout]) -> None:
        for layout in layouts:
            self.remove_analysis_functions(layout.address, keep_thumb=False, own=layout.symbol)
            size = max((f.end for f in layout.fields), default=4)
            type_obj = self.struct_type(layout.type_name, layout.fields, size)
            self.data_var(layout.address, type_obj, layout.symbol)
            for source, target in layout.refs:
                self.data_ref(source, target)


def _run(bv, cancelled: Cancelled, ours: Dict[int, str], body: Callable[[_Writer], None]) -> ApplySummary:
    summary = ApplySummary()
    writer = _Writer(bv, summary, cancelled, ours)
    state = _UndoState()
    try:
        with _undo_group(bv) as state:
            try:
                body(writer)
                if cancelled is not None and cancelled():  # Cancel pressed after the last poll undoes the step too
                    raise AnalysisCancelled("cancelled while applying")
            except AnalysisCancelled:
                summary.cancelled = True
                raise
    except AnalysisCancelled:
        summary.reverted = state.reverted
        log("warn", "cancelled while applying; every change of this step was undone" if summary.reverted else
            "cancelled while applying; the changes made so far are kept (use Undo to revert them)")
    return summary


def apply_pass1(bv, plan: Plan, *, progress: Progress = None, cancelled: Cancelled = None,
                ours: Optional[Dict[int, str]] = None) -> ApplySummary:
    """Segments, register blocks, vector tables, functions and comments of ``plan``, in one undo step."""
    def body(writer: _Writer) -> None:
        if progress is not None:
            progress("Mapping memory")
        for page in plan.pages:
            writer.page(page)
        if plan.sram is not None:
            writer.page(MemoryPage("cortexm.sram", plan.sram.start, plan.sram.end - plan.sram.start, plan.sram.reason))
        if progress is not None:
            progress("Typing core registers and vector tables")
        writer.blocks(plan.blocks)
        writer.tables(plan.layouts)
        if progress is not None:
            progress(f"Creating {len(plan.functions)} functions")
        for label in plan.functions:
            writer.function(label)
        for source, target in plan.refs:
            writer.data_ref(source, target)
        for note in plan.notes:
            writer.comment(note)
        writer.flush({})

    return _run(bv, cancelled, ours or {}, body)


def apply_pass2(bv, decoded: Decoded, functions: Dict[int, Any], *, cancelled: Cancelled = None,
                ours: Optional[Dict[int, str]] = None) -> ApplySummary:
    """What the register writes added: VTOR tables, register blocks of a changed profile, site comments."""
    def body(writer: _Writer) -> None:
        for page in decoded.pages:
            writer.page(page)
        writer.blocks(decoded.blocks)
        writer.tables(decoded.layouts)
        for label in decoded.functions:
            writer.function(label)
        for note in decoded.data_notes:
            writer.comment(note)
        for site_note in decoded.site_notes:
            writer.site_comment(site_note)
        writer.stale_bitband(decoded.bitband_sites)
        writer.flush(functions)

    return _run(bv, cancelled, ours or {}, body)


# --------------------------------------------------------------------------- stored summary (view metadata)


def stored_state(bv) -> Optional[Dict[str, Any]]:
    """The summary the last run stored, or ``None`` (nothing stored, unreadable, or another format)."""
    getter = getattr(bv, "query_metadata", None)
    if not callable(getter):
        return None
    try:
        value = getter(METADATA_KEY)
    except Exception:  # KeyError when absent; any other failure counts as absent too
        return None
    if not isinstance(value, dict) or value.get("format") != METADATA_FORMAT:
        return None
    version = value.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= METADATA_VERSION:
        return None
    return value


def previous_names(bv) -> Dict[int, str]:
    """``address -> name`` of the handler names the last run gave (so a new run may update its own names)."""
    state = stored_state(bv)
    names: Dict[int, str] = {}
    handlers = state.get("handlers") if state is not None else None
    for entry in handlers if isinstance(handlers, list) else []:
        if isinstance(entry, dict) and isinstance(entry.get("address"), int) and isinstance(entry.get("name"), str):
            names[entry["address"]] = entry["name"]
    return names


def keep_earlier_names(bv, summary: Dict[str, Any], earlier: Dict[int, str],
                       notes: Optional[List[str]] = None) -> Dict[str, Any]:
    """``summary`` with the handler names of ``earlier`` (an earlier run's) that it does not list and that the view
    still shows, so a run that stops early does not make the next one take them for the user's names.

    The stored list holds at most :data:`MAX_HANDLERS` names, every name one
    run can give, so this run's names always fit.  Earlier names past it
    (only reached when runs with different settings named more handlers than
    that in all) are dropped with a warning, which is logged and added to
    ``notes`` (the report's notes) when given.
    """
    handlers = list(summary.get("handlers") or [])
    listed = {entry.get("address") for entry in handlers if isinstance(entry, dict)}
    dropped = 0
    for address, name in earlier.items():
        if address in listed:
            continue
        try:
            symbol = bv.get_symbol_at(address)
        except Exception as exc:
            log("debug", f"could not read the symbol at {address:#x}: {exc}")
            continue
        if symbol is None or str(symbol.name) != name:
            continue
        if len(handlers) < MAX_HANDLERS:
            handlers.append({"address": address, "name": name})
        else:
            dropped += 1
    if dropped:
        text = (f"{dropped} handler names an earlier run gave were not remembered (the view keeps at most "
                f"{MAX_HANDLERS}); the next run keeps them as the user's names.")
        log("warn", text)
        if notes is not None and text not in notes:
            notes.append(text)
    return dict(summary, handlers=handlers)


def store_state(bv, summary: Dict[str, Any]) -> bool:
    try:
        bv.store_metadata(METADATA_KEY, summary)
        return True
    except Exception as exc:
        log("debug", f"could not store the summary in the view metadata: {exc}")
        return False
