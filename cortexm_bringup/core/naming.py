"""Names for handler functions and the structure types of applied vector tables.

Per table, the slots that point at the same target are grouped: the Reset
target is ``Reset_Handler``; a target of one slot gets that slot's name; of
the targets several slots share, the one with the most slots is
``Default_Handler`` and the others are named after their lowest slot.
External interrupts take ``<NAME>_IRQHandler`` from an SVD, else
``IRQ<n>_Handler``.  Tables other than the primary one add ``_<address>``.
The first table that names a target wins.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .arch import (COMMENT_PREFIX, RESERVED_SLOTS, handler_name, irq_field, irq_handler_name, sanitize_name,
                   slot_field, slot_valid)
from .model import APPLY, DataNote, Field, FunctionLabel, HandlerName, Image, Profile, TableLayout, VectorTable
from .vectors import classify_slot7, odd_handler

__all__ = ["NamePlan", "Spans", "format_slots", "plan_names", "slot_label", "table_symbol", "table_type_name"]

#: Slots listed in one comment before the rest are counted.
MAX_LISTED_SLOTS = 24
#: Tables named between two cancellation polls.
TABLE_POLL = 4

Tick = Optional[Callable[[], None]]


class Spans:
    """The address ranges of tables, for a fast "is this address inside one of them" test."""

    __slots__ = ("_spans", "_starts")

    def __init__(self, tables: Iterable[VectorTable]) -> None:
        merged: List[Tuple[int, int]] = []
        for start, end in sorted((t.address, t.end) for t in tables):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        self._spans = tuple(merged)
        self._starts = tuple(start for start, _end in merged)

    def __contains__(self, address: object) -> bool:
        if not isinstance(address, int):
            return False
        index = bisect.bisect_right(self._starts, address) - 1
        return index >= 0 and address < self._spans[index][1]


@dataclass(frozen=True, slots=True)
class NamePlan:
    names: Tuple[HandlerName, ...] = ()
    functions: Tuple[FunctionLabel, ...] = ()
    layouts: Tuple[TableLayout, ...] = ()
    outside: Tuple[Tuple[int, int, int], ...] = ()
    notes: Tuple[DataNote, ...] = ()


def table_type_name(address: int) -> str:
    return f"cortexm_vectors_{address:08x}"


def table_symbol(table: VectorTable) -> str:
    return "__vector_table" if table.primary else f"__vector_table_{table.address:08x}"


def slot_label(slot: int, svd_names: Dict[int, str], profile: Optional[Profile] = None,
               lpc_checksum: bool = False) -> str:
    """A readable name of a slot for comments and reports (``HardFault``, ``USART1``, ``IRQ5``)."""
    if slot >= 16:
        return irq_field(slot - 16, svd_names.get(slot - 16))
    return slot_field(slot, profile, lpc_checksum)


def format_slots(slots: Sequence[int], svd_names: Dict[int, str], profile: Optional[Profile] = None) -> str:
    """``HardFault (3), MemManage (4), ...`` with at most :data:`MAX_LISTED_SLOTS` entries listed."""
    shown = [f"{slot_label(slot, svd_names, profile)} ({slot})" for slot in list(slots)[:MAX_LISTED_SLOTS]]
    more = len(slots) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def _slot_name(slot: int, svd_names: Dict[int, str]) -> str:
    if slot >= 16:
        return irq_handler_name(slot - 16, svd_names.get(slot - 16))
    return str(handler_name(slot))


def _named_slots(table: VectorTable, profile: Profile) -> Iterable[Tuple[int, int]]:
    """``(slot, word)`` of the entries that name a handler on ``profile``."""
    slot7 = classify_slot7(table.entries)
    for slot, word in enumerate(table.entries):
        if slot == 0 or not odd_handler(word):
            continue
        if slot < 16 and not slot_valid(slot, profile):
            continue
        if slot == 7 and slot7 != "handler":
            continue
        yield slot, word


def _unique(name: str, used: Set[str]) -> str:
    if name not in used:
        used.add(name)
        return name
    index = 2
    while f"{name}_{index}" in used:
        index += 1
    used.add(f"{name}_{index}")
    return f"{name}_{index}"


def _layout(table: VectorTable, profile: Profile, svd_names: Dict[int, str], image: Image) -> TableLayout:
    used: Set[str] = set()
    fields = []
    for slot in range(len(table.entries)):
        name = _unique(sanitize_name(slot_label(slot, svd_names, profile, table.lpc_checksum)) or f"slot{slot}", used)
        fields.append(Field(name, 4 * slot))
    refs = []
    slot7 = classify_slot7(table.entries)
    for slot, word in enumerate(table.entries):
        if slot and odd_handler(word) and (slot != 7 or slot7 == "handler") and slot not in RESERVED_SLOTS and                 image.in_file(word & ~1, 2):
            refs.append((table.address + 4 * slot, word & ~1))
    return TableLayout(table.address, table_type_name(table.address), table_symbol(table), tuple(fields), tuple(refs))


def _table_note(table: VectorTable, profile: Profile) -> str:
    kind = "primary vector table" if table.primary else "vector table"
    text = (f"{COMMENT_PREFIX} {kind}: initial SP {table.sp:#010x}, {min(len(table.entries), 16)} system entries, "
            f"{table.irq_count} interrupts ({table.stop_reason or 'all system entries'}), score {table.score}, "
            f"profile {profile.name}")
    if table.lpc_checksum:
        text += f", NXP LPC checksum {table.entries[7]:#010x} in slot 7"
    return text


def plan_names(tables: Sequence[VectorTable], svd_names: Dict[int, str], profile: Profile, image: Image,
               taken: Iterable[int] = (), used_names: Iterable[str] = (), tick: Tick = None,
               others: Sequence[VectorTable] = ()) -> NamePlan:
    """Names, functions, structure layouts and comments for every applied table of ``tables``.

    ``taken`` are targets an earlier pass already named and ``used_names``
    the names it gave out; they are kept.  ``others`` are tables applied
    earlier: handler targets inside them get no function either.
    """
    applied = sorted((t for t in tables if t.status == APPLY), key=lambda t: (not t.primary, t.address))
    spans = Spans(t for t in tuple(tables) + tuple(others) if t.status == APPLY)
    named: Set[int] = set(taken)
    used: Set[str] = set(used_names)
    names: List[HandlerName] = []
    functions: List[FunctionLabel] = []
    outside: List[Tuple[int, int, int]] = []
    notes: List[DataNote] = []
    layouts: List[TableLayout] = []
    for index, table in enumerate(applied):
        if tick is not None and index % TABLE_POLL == 0:
            tick()
        layouts.append(_layout(table, profile, svd_names, image))
        notes.append(DataNote(table.address, _table_note(table, profile)))
        groups: Dict[int, List[int]] = {}
        for slot, word in _named_slots(table, profile):
            target = word & ~1
            if not image.in_file(target, 2) or target in spans:
                outside.append((table.address, slot, target))
                continue
            groups.setdefault(target, []).append(slot)
        suffix = "" if table.primary else f"_{table.address:08x}"
        shared = sorted((t for t, slots in groups.items() if len(slots) > 1 and 1 not in slots),
                        key=lambda t: (-len(groups[t]), t))
        default = shared[0] if shared else None
        for target in sorted(groups):
            slots = groups[target]
            if target in named:
                continue
            if 1 in slots:
                base = "Reset_Handler"
            elif target == default:
                base = "Default_Handler"
            else:
                base = _slot_name(slots[0], svd_names)
            name = _unique(sanitize_name(base + suffix) or f"handler_{target:08x}", used)
            named.add(target)
            names.append(HandlerName(target, name, tuple(slots), table.address))
            functions.append(FunctionLabel(target, name))
            notes.append(DataNote(target, f"{COMMENT_PREFIX} {name}: handler of vector table {table.address:#x} "
                                          f"slots {format_slots(slots, svd_names, profile)}"))
    return NamePlan(tuple(names), tuple(functions), tuple(layouts), tuple(outside), tuple(notes))
