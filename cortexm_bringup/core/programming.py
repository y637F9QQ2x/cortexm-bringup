"""Decode constant register writes into the System Control Space.

The adapter collects, from the MLIL of every function, the constant-address
stores into the System Control Space (0xE000E000) and its ARMv8-M
non-secure alias (0xE002E000).  This module replays them per function, in the order the
function performs them, against the register model of the ARMv7-M PMSAv7
MPU, the ARMv8-M PMSAv8 MPU and the ARMv8-M SAU, and reports what each
function programs.  Register state is carried from one store to the next
only along a straight path: a store marked ``path_break`` (a branch target
or a join of several paths) starts from unknown state, so a region number
written on one path is never applied to a store another path reaches.  A
value or region number the stores do not determine is reported as
unresolved, never guessed.  Register layouts and field
encodings follow the ARMv7-M and ARMv8-M Architecture Reference Manuals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .arch import COMMENT_PREFIX, pmsa
from .model import (ControlWrite, Evidence, MairWrite, MpuRegion, Profile, SauRegion, SiteNote, StoreEvent,
                    Unresolved, VtorWrite)
from .scs import SCS_BASE, SCS_NS_BASE, RegisterMap

__all__ = ["MAX_EVENTS", "MAX_REGIONS", "Programming", "bank_of", "decode", "mair_attribute", "size_text",
           "store_evidence", "v7_attributes"]

MAX_EVENTS = 200000
MAX_REGIONS = 256
TICK_EVERY = 1024

# Offsets inside the System Control Space page.
VTOR = 0xD08
MPU_TYPE, MPU_CTRL, MPU_RNR, MPU_RBAR, MPU_RASR = 0xD90, 0xD94, 0xD98, 0xD9C, 0xDA0
#: ``(n, MPU_RBAR_An, MPU_RASR_An or MPU_RLAR_An)``.
MPU_ALIASES = ((1, 0xDA4, 0xDA8), (2, 0xDAC, 0xDB0), (3, 0xDB4, 0xDB8))
MAIR_OFFSETS = (0xDC0, 0xDC4)
MPU_END = 0xDC8
#: ``(alias number, offset)`` of MPU_RBAR and its aliases, and of MPU_RASR/MPU_RLAR and theirs.
_RBAR_OFFSETS = ((0, MPU_RBAR),) + tuple((n, rbar) for n, rbar, _attr in MPU_ALIASES)
_RATTR_OFFSETS = ((0, MPU_RASR),) + tuple((n, attr) for n, _rbar, attr in MPU_ALIASES)
SAU_CTRL, SAU_TYPE, SAU_RNR, SAU_RBAR, SAU_RLAR = 0xDD0, 0xDD4, 0xDD8, 0xDDC, 0xDE0
SAU_END = 0xDE4

#: PMSAv7 MPU_RASR.AP access permissions.
AP_V7 = ("no access", "privileged read/write, unprivileged no access", "privileged read/write, unprivileged read-only",
         "full access (read/write)", "reserved", "privileged read-only, unprivileged no access",
         "read-only (privileged and unprivileged)", "read-only (privileged and unprivileged)")
#: PMSAv8 MPU_RBAR.AP access permissions.
AP_V8 = ("read/write, privileged only", "read/write, any privilege", "read-only, privileged only",
         "read-only, any privilege")
SH_V8 = ("non-shareable", "reserved shareability", "outer shareable", "inner shareable")
#: PMSAv7 memory types for TEX[2] == 0: ``((TEX, C, B), description)``.
TYPES_V7 = (((0, 0, 0), "Strongly-ordered"), ((0, 0, 1), "Device, shareable"),
            ((0, 1, 0), "Normal, write-through, no write allocate"),
            ((0, 1, 1), "Normal, write-back, no write allocate"), ((1, 0, 0), "Normal, non-cacheable"),
            ((1, 1, 0), "implementation defined"), ((1, 1, 1), "Normal, write-back, write and read allocate"),
            ((2, 0, 0), "Device, non-shareable"))
#: Cache policy of a PMSAv7 TEX[1:0] or C:B pair when TEX[2] is set.
POLICY_V7 = ("non-cacheable", "write-back, write and read allocate", "write-through, no write allocate",
             "write-back, no write allocate")
_DEVICE_V8 = ("Device-nGnRnE", "Device-nGnRE", "Device-nGRE", "Device-GRE")
_ALLOCATE = ("no allocate", "write allocate", "read allocate", "read and write allocate")

Tick = Optional[Callable[[], None]]


@dataclass(frozen=True, slots=True)
class Programming:
    """What the register writes of all functions program."""

    vtor: Tuple[VtorWrite, ...] = ()
    mpu: Tuple[MpuRegion, ...] = ()
    mpu_ctrl: Tuple[ControlWrite, ...] = ()
    mair: Tuple[MairWrite, ...] = ()
    sau: Tuple[SauRegion, ...] = ()
    sau_ctrl: Tuple[ControlWrite, ...] = ()
    unresolved: Tuple[Unresolved, ...] = ()
    other_writes: int = 0
    notes: Tuple[SiteNote, ...] = ()
    warnings: Tuple[str, ...] = ()
    events: int = 0
    #: True when :data:`MAX_REGIONS` dropped MPU (or SAU) region records: the counts are then lower bounds.
    mpu_truncated: bool = False
    sau_truncated: bool = False


def bank_of(address: int) -> Optional[Tuple[str, int]]:
    """``("S", offset)`` inside the System Control Space, ``("NS", offset)`` in its alias, else ``None``."""
    if SCS_BASE <= address < SCS_BASE + 0x1000:
        return "S", address - SCS_BASE
    if SCS_NS_BASE <= address < SCS_NS_BASE + 0x1000:
        return "NS", address - SCS_NS_BASE
    return None


def store_evidence(events: Sequence[StoreEvent]) -> Evidence:
    """Writes that exist on ARMv8-M only: the SAU, MPU_MAIR0/1 and the non-secure alias."""
    reasons: List[str] = []
    for event in events:
        where = bank_of(event.address)
        if where is None:
            continue
        bank, offset = where
        if bank == "NS":
            reasons.append("stores to the non-secure alias of the System Control Space")
        elif SAU_CTRL <= offset < SAU_END:
            reasons.append("stores to the SAU")
        elif offset in MAIR_OFFSETS:
            reasons.append("stores to MPU_MAIR0/MAIR1")
    return Evidence(tuple(dict.fromkeys(reasons)), ())


def size_text(size: int) -> str:
    for unit, shift in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
        if size >= 1 << shift and size % (1 << shift) == 0:
            return f"{size >> shift} {unit}"
    return f"{size} bytes"


def v7_attributes(tex: int, c: int, b: int, s: int) -> str:
    """The PMSAv7 memory type of TEX, C, B and S (ARMv7-M ARM, MPU_RASR attribute encodings)."""
    shareable = ", shareable" if s else ""
    if tex & 4:
        return f"Normal, outer {POLICY_V7[tex & 3]}, inner {POLICY_V7[(c << 1) | b]}{shareable}"
    text = next((name for key, name in TYPES_V7 if key == (tex, c, b)), None)
    if text is None:
        return f"reserved (TEX {tex:03b}, C {c}, B {b})"
    return text + shareable if text.startswith("Normal") else text


def _policy(nibble: int) -> str:
    if nibble == 0b0100:
        return "non-cacheable"
    kind = ("write-through transient", "write-back transient", "write-through", "write-back")[nibble >> 2]
    return f"{kind}, {_ALLOCATE[nibble & 3]}"


def mair_attribute(attr: int) -> str:
    """One PMSAv8 MAIR attribute byte (ARMv8-M ARM, MPU_MAIR0/1 Attr<n>)."""
    outer, inner = attr >> 4, attr & 0xF
    if outer == 0:
        if inner & 3:
            return f"Device, UNPREDICTABLE encoding {attr:#04x}"
        return _DEVICE_V8[inner >> 2]
    if inner == 0:
        return f"UNPREDICTABLE encoding {attr:#04x}"
    if outer == inner:
        return f"Normal, {_policy(outer)}"
    return f"Normal, outer {_policy(outer)}, inner {_policy(inner)}"


class _Unit:
    """MPU or SAU register state of one bank inside one function."""

    __slots__ = ("rnr", "values", "dirty", "last", "broken")

    def __init__(self) -> None:
        self.rnr: Optional[int] = None
        self.values: Dict[int, Dict[str, Tuple[Optional[int], int]]] = {}
        self.dirty: Dict[int, Set[str]] = {}
        self.last: Dict[int, int] = {}
        self.broken = False

    def forget(self) -> None:
        """Drop all state (the next store is reached on more than one path)."""
        self.rnr = None
        self.values = {}
        self.dirty = {}
        self.last = {}
        self.broken = True

    def missing(self, register: str) -> str:
        where = "on the path to this write" if self.broken else "in this function"
        return f"{register} is not written {where}"


class _Decoder:
    def __init__(self, profile: Profile, global_mair: Dict[Tuple[str, int], int], assumed: bool = False) -> None:
        self.layout = pmsa(profile)
        self.profile = profile
        self.assumed = assumed
        self.names = RegisterMap(profile)
        self.global_mair = global_mair
        self.vtor: List[VtorWrite] = []
        self.mpu: List[MpuRegion] = []
        self.mpu_ctrl: List[ControlWrite] = []
        self.mair: List[MairWrite] = []
        self.sau: List[SauRegion] = []
        self.sau_ctrl: List[ControlWrite] = []
        self.unresolved: List[Unresolved] = []
        self.notes: List[SiteNote] = []
        self.warnings: List[str] = []
        self.other = 0
        self.counts: Dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    def note(self, event: StoreEvent, text: str) -> None:
        self.notes.append(SiteNote(event.function, event.site, f"{COMMENT_PREFIX} {text}"))

    def register(self, event: StoreEvent) -> str:
        return self.names.name(event.address) or f"{event.address:#x}"

    def unresolved_write(self, event: StoreEvent, reason: str) -> None:
        register = self.register(event)
        self.unresolved.append(Unresolved(event.site, event.function, register, reason))
        self.note(event, f"{register}: {reason} (unresolved)")

    def _room(self, kind: str, bank: str) -> bool:
        key = f"{kind} {bank}"
        self.counts[key] = self.counts.get(key, 0) + 1
        if self.counts[key] == MAX_REGIONS + 1:
            self.warnings.append(f"more than {MAX_REGIONS} {kind} region records in the {bank} bank; "
                                 "the rest are not listed")
        return self.counts[key] <= MAX_REGIONS

    # ------------------------------------------------------------------ per function
    def flush(self, mpu: Dict[str, _Unit], sau: _Unit, mair: Dict[Tuple[str, int], Optional[int]],
              function: int) -> None:
        """Emit every region record still being written."""
        for bank, unit in mpu.items():
            for region in list(unit.dirty):
                self.emit_mpu(bank, region, unit, mair, function)
        for region in list(sau.dirty):
            self.emit_sau(region, sau, function)

    def function(self, events: Sequence[StoreEvent]) -> None:
        mpu = {"S": _Unit(), "NS": _Unit()}
        sau = _Unit()
        mair: Dict[Tuple[str, int], Optional[int]] = {}
        for event in events:
            if event.path_break:
                self.flush(mpu, sau, mair, event.function)
                for unit in (mpu["S"], mpu["NS"], sau):
                    unit.forget()
                mair.clear()
            where = bank_of(event.address)
            if where is None:
                continue
            bank, offset = where
            if offset == VTOR:
                self.vtor_write(event, bank)
            elif MPU_TYPE <= offset < MPU_END:
                self.mpu_write(event, bank, offset, mpu[bank], mair)
            elif SAU_CTRL <= offset < SAU_END:
                if bank == "NS":
                    self.unresolved_write(event, "the SAU has no non-secure alias (writes are ignored)")
                else:
                    self.sau_write(event, offset, sau)
            else:
                self.other += 1
                if event.value is not None and event.width in (1, 2, 4):
                    self.note(event, f"{self.register(event)} = {event.value:#x}")
        self.flush(mpu, sau, mair, events[-1].function)

    def vtor_write(self, event: StoreEvent, bank: str) -> None:
        note = ""
        if event.width != 4:
            note = f"{event.width}-byte store"
        elif event.value is not None and event.value & 0x7F:
            note = f"reserved low bits {event.value & 0x7F:#x} are ignored"
        self.vtor.append(VtorWrite(event.site, event.function, bank, event.value, "", None, note))

    # ------------------------------------------------------------------ MPU
    def mpu_write(self, event: StoreEvent, bank: str, offset: int, unit: _Unit,
                  mair: Dict[Tuple[str, int], Optional[int]]) -> None:
        rbar = next((n for n, at in _RBAR_OFFSETS if at == offset), None)
        rattr = next((n for n, at in _RATTR_OFFSETS if at == offset), None)
        if not self.profile.mainline:  # the MPU_RBAR/MPU_RASR (MPU_RLAR) aliases need the Main Extension
            if rbar:
                rbar = None
            if rattr:
                rattr = None
        v8 = self.layout == "v8"
        if offset in (MPU_CTRL, MPU_RNR) or rbar is not None or rattr is not None or (v8 and offset in MAIR_OFFSETS):
            if event.width != 4 and not (offset == MPU_RNR and event.width in (1, 2)):
                self.unresolved_write(event, f"a {event.width}-byte store is not decoded")
                return
        if offset == MPU_CTRL:
            self.control(event, "MPU", bank, self.mpu_ctrl, (("ENABLE", 1), ("HFNMIENA", 2), ("PRIVDEFENA", 4)))
        elif offset == MPU_RNR:
            self.rnr(event, unit)
        elif rbar is not None:
            self.mpu_rbar(event, bank, unit, rbar, mair)
        elif rattr is not None:
            region = self.region_of(event, unit, rattr)
            if region is not None:
                if event.value is None:
                    self.unresolved_write(event, f"region {region} attributes are not a constant")
                self.set_field(unit, region, "attr", event, lambda r: self.emit_mpu(bank, r, unit, mair, event.function))
                if event.value is not None:
                    self.note(event, f"{self.register(event)} = {event.value:#x}: region {region} "
                                     + (self.rasr_text(event.value) if not v8 else self.rlar_text(event.value)))
        elif v8 and offset in MAIR_OFFSETS:
            self.mair_write(event, bank, MAIR_OFFSETS.index(offset), mair)
        elif offset == MPU_TYPE:
            self.other += 1
            self.note(event, f"{self.register(event)} is read-only; the write has no effect")
        elif offset % 4 == 0:
            if offset in MAIR_OFFSETS:
                why = "MPU_MAIR0/1 exist on ARMv8-M only"
            elif any(offset in (rbar_at, attr_at) for _n, rbar_at, attr_at in MPU_ALIASES):
                why = "the MPU region alias registers need the Main Extension"
            else:
                why = "a reserved address"
            self.unresolved_write(event, f"no {self.profile.name} MPU register is at this address ({why}); "
                                         "the write is not decoded")
        else:
            self.unresolved_write(event, f"a {event.width}-byte store into the middle of a register is not decoded")

    def control(self, event: StoreEvent, block: str, bank: str, out: List[ControlWrite],
                bits: Tuple[Tuple[str, int], ...]) -> None:
        if event.value is None:
            text = "unresolved (not a constant)"
            self.unresolved_write(event, "the value is not a constant")
        else:
            text = ", ".join(name for name, mask in bits if event.value & mask) or "all off"
            self.note(event, f"{self.register(event)} = {event.value:#x}: {text}")
        out.append(ControlWrite(block, bank, event.site, event.function, event.value, text))

    def rnr(self, event: StoreEvent, unit: _Unit) -> None:
        if event.value is None:
            unit.rnr = None
            self.unresolved_write(event, "the region number is not a constant")
            return
        unit.rnr = event.value & 0xFF
        self.note(event, f"{self.register(event)} = {event.value:#x}: selects region {unit.rnr}")

    def region_of(self, event: StoreEvent, unit: _Unit, alias: int) -> Optional[int]:
        if unit.rnr is None:
            self.unresolved_write(event, "the region number (RNR) is not known here")
            return None
        if alias and self.layout == "v8":
            return (unit.rnr & ~3) + alias
        return unit.rnr

    def set_field(self, unit: _Unit, region: int, key: str, event: StoreEvent,
                  emit: Callable[[int], None]) -> None:
        if key in unit.dirty.get(region, ()):
            emit(region)
        unit.values.setdefault(region, {})[key] = (event.value, event.site)
        unit.dirty.setdefault(region, set()).add(key)
        unit.last[region] = event.site

    def mpu_rbar(self, event: StoreEvent, bank: str, unit: _Unit, alias: int,
                 mair: Dict[Tuple[str, int], Optional[int]]) -> None:
        value = event.value
        if self.layout == "v7":
            if value is None:
                unit.rnr = None  # the VALID bit may have changed RNR
                self.unresolved_write(event, "the base address (and VALID/REGION) is not a constant")
                return
            if value & 0x10:
                unit.rnr = value & 0xF
        region = self.region_of(event, unit, alias)
        if region is None:
            return
        if value is None:
            self.unresolved_write(event, f"region {region} base address is not a constant")
        self.set_field(unit, region, "base", event, lambda r: self.emit_mpu(bank, r, unit, mair, event.function))
        if value is not None:
            text = f"region {region}{' (VALID)' if self.layout == 'v7' and value & 0x10 else ''}, base {value & ~0x1F:#x}"
            if self.layout == "v8":
                text += f", {AP_V8[(value >> 1) & 3]}, {SH_V8[(value >> 3) & 3]}, XN {'on' if value & 1 else 'off'}"
            self.note(event, f"{self.register(event)} = {value:#x}: {text}")

    def rasr_text(self, value: int) -> str:
        size_field = (value >> 1) & 0x1F
        size = size_text(1 << (size_field + 1)) if size_field >= 4 else f"SIZE {size_field} (UNPREDICTABLE)"
        return (f"{size}, {AP_V7[(value >> 24) & 7]}, XN {'on' if value >> 28 & 1 else 'off'}, "
                f"{'enabled' if value & 1 else 'disabled'}")

    def rlar_text(self, value: int) -> str:
        return (f"limit {(value & ~0x1F) | 0x1F:#x}, AttrIndx {(value >> 1) & 7}"
                f"{', PXN' if value & 0x10 else ''}, {'enabled' if value & 1 else 'disabled'}")

    def mair_write(self, event: StoreEvent, bank: str, index: int, mair: Dict[Tuple[str, int], Optional[int]]) -> None:
        mair[(bank, index)] = event.value
        if event.value is None:
            self.unresolved_write(event, "the attributes are not a constant")
            attrs: Tuple[str, ...] = ()
        else:
            attrs = tuple(f"Attr{4 * index + n} {mair_attribute((event.value >> (8 * n)) & 0xFF)}" for n in range(4))
            self.note(event, f"{self.register(event)} = {event.value:#x}: " + "; ".join(attrs))
        self.mair.append(MairWrite(bank, index, event.site, event.function, event.value, attrs))

    def emit_mpu(self, bank: str, region: int, unit: _Unit, mair: Dict[Tuple[str, int], Optional[int]],
                 function: int) -> None:
        values = unit.values.get(region, {})
        unit.dirty.pop(region, None)
        if not self._room("MPU", bank):
            return
        base, _base_site = values.get("base", (None, 0))
        attr, _attr_site = values.get("attr", (None, 0))
        site = unit.last.get(region, 0)
        issues = []
        if "base" not in values:
            issues.append(unit.missing("the base address"))
        if "attr" not in values:
            issues.append(unit.missing("MPU_RLAR" if self.layout == "v8" else "MPU_RASR"))
        if self.assumed and self.layout == "v7":
            issues.append("decoded with the PMSAv7 layout of the assumed ARMv7-M profile; set the profile for an "
                          "ARMv8-M image")
        if self.layout == "v8":
            record = self._v8_region(bank, region, base, attr, site, function, issues, mair)
        else:
            record = self._v7_region(bank, region, base, attr, site, function, issues)
        self.mpu.append(record)
        self.notes.append(SiteNote(function, site, f"{COMMENT_PREFIX} {_region_line(record)}"))

    def _v7_region(self, bank: str, region: int, rbar: Optional[int], rasr: Optional[int], site: int, function: int,
                   issues: List[str]) -> MpuRegion:
        base = rbar & ~0x1F if rbar is not None else None
        if rasr is None:
            return MpuRegion(bank, region, base, None, None, "unresolved", None, "unresolved", None, site, function,
                             tuple(issues), "PMSAv7")
        size_field = (rasr >> 1) & 0x1F
        limit = None
        if size_field < 4:
            issues.append(f"SIZE {size_field} is below 4 (UNPREDICTABLE)")
        elif base is not None:
            size = 1 << (size_field + 1)
            if base & (size - 1):
                issues.append(f"base {base:#x} is not aligned to the {size_text(size)} size; the MPU uses "
                              f"{base & ~(size - 1) & 0xFFFFFFFF:#x}")
                base = base & ~(size - 1) & 0xFFFFFFFF
            limit = base + size - 1
        tex, s, c, b = (rasr >> 19) & 7, (rasr >> 18) & 1, (rasr >> 17) & 1, (rasr >> 16) & 1
        return MpuRegion(bank, region, base, limit, bool(rasr & 1), AP_V7[(rasr >> 24) & 7], bool(rasr >> 28 & 1),
                         v7_attributes(tex, c, b, s), (rasr >> 8) & 0xFF, site, function, tuple(issues), "PMSAv7")

    def _v8_region(self, bank: str, region: int, rbar: Optional[int], rlar: Optional[int], site: int, function: int,
                   issues: List[str], mair: Dict[Tuple[str, int], Optional[int]]) -> MpuRegion:
        base = rbar & ~0x1F if rbar is not None else None
        ap = f"{AP_V8[(rbar >> 1) & 3]}, {SH_V8[(rbar >> 3) & 3]}" if rbar is not None else "unresolved"
        xn = bool(rbar & 1) if rbar is not None else None
        if rlar is None:
            return MpuRegion(bank, region, base, None, None, ap, xn, "unresolved", None, site, function,
                             tuple(issues), "PMSAv8")
        limit = (rlar & ~0x1F) | 0x1F
        if base is not None and limit < base:
            issues.append(f"limit {limit:#x} is below base {base:#x} (the region matches nothing)")
        index = (rlar >> 1) & 7
        key = (bank, index // 4)
        value = mair[key] if key in mair else self.global_mair.get(key)
        if value is None:
            attrs = f"AttrIndx {index} (MAIR{index // 4} not resolved)"
        else:
            attrs = f"AttrIndx {index}: {mair_attribute((value >> (8 * (index % 4))) & 0xFF)}"
        if rlar & 0x10:
            attrs += ", PXN"
        return MpuRegion(bank, region, base, limit, bool(rlar & 1), ap, xn, attrs, None, site, function,
                         tuple(issues), "PMSAv8")

    # ------------------------------------------------------------------ SAU
    def sau_write(self, event: StoreEvent, offset: int, unit: _Unit) -> None:
        if event.width != 4 and not (offset == SAU_RNR and event.width in (1, 2)):
            self.unresolved_write(event, f"a {event.width}-byte store is not decoded")
            return
        if offset == SAU_CTRL:
            self.control(event, "SAU", "S", self.sau_ctrl, (("ENABLE", 1), ("ALLNS", 2)))
        elif offset == SAU_RNR:
            self.rnr(event, unit)
        elif offset in (SAU_RBAR, SAU_RLAR):
            region = self.region_of(event, unit, 0)
            if region is None:
                return
            key = "base" if offset == SAU_RBAR else "attr"
            if event.value is None:
                self.unresolved_write(event, f"SAU region {region} {'base' if key == 'base' else 'limit'} "
                                             "is not a constant")
            self.set_field(unit, region, key, event, lambda r: self.emit_sau(r, unit, event.function))
            if event.value is not None:
                text = (f"base {event.value & ~0x1F:#x}" if key == "base" else
                        f"limit {(event.value & ~0x1F) | 0x1F:#x}{', NSC' if event.value & 2 else ''}, "
                        f"{'enabled' if event.value & 1 else 'disabled'}")
                self.note(event, f"{self.register(event)} = {event.value:#x}: SAU region {region} {text}")
        else:
            self.other += 1
            self.note(event, f"{self.register(event)} is read-only; the write has no effect")

    def emit_sau(self, region: int, unit: _Unit, function: int) -> None:
        values = unit.values.get(region, {})
        unit.dirty.pop(region, None)
        if not self._room("SAU", "S"):
            return
        rbar, _site = values.get("base", (None, 0))
        rlar, _site = values.get("attr", (None, 0))
        site = unit.last.get(region, 0)
        issues = []
        base = rbar & ~0x1F if rbar is not None else None
        limit = (rlar & ~0x1F) | 0x1F if rlar is not None else None
        if "base" not in values:
            issues.append(unit.missing("SAU_RBAR"))
        if "attr" not in values:
            issues.append(unit.missing("SAU_RLAR"))
        if base is not None and limit is not None and limit < base:
            issues.append(f"limit {limit:#x} is below base {base:#x} (the region matches nothing)")
        record = SauRegion(region, base, limit, bool(rlar & 2) if rlar is not None else None,
                           bool(rlar & 1) if rlar is not None else None, site, function, tuple(issues))
        self.sau.append(record)
        self.notes.append(SiteNote(function, site, f"{COMMENT_PREFIX} {_sau_line(record)}"))


def _span(base: Optional[int], limit: Optional[int]) -> str:
    if base is None and limit is None:
        return "address range unresolved"
    low = f"{base:#010x}" if base is not None else "?"
    high = f"{limit:#010x}" if limit is not None else "?"
    size = f" ({size_text(limit - base + 1)})" if base is not None and limit is not None and limit >= base else ""
    return f"{low} to {high}{size}"


def _region_line(region: MpuRegion) -> str:
    state = "unresolved" if region.enabled is None else ("enabled" if region.enabled else "disabled")
    xn = "XN unresolved" if region.xn is None else f"XN {'on' if region.xn else 'off'}"
    bank = f" ({region.bank})" if region.bank == "NS" else ""
    return (f"MPU{bank} region {region.number}: {_span(region.base, region.limit)}, {region.ap}, {xn}, "
            f"{region.attrs}, {state}")


def _sau_line(region: SauRegion) -> str:
    kind = "unresolved" if region.nsc is None else ("non-secure callable" if region.nsc else "non-secure")
    state = "unresolved" if region.enabled is None else ("enabled" if region.enabled else "disabled")
    return f"SAU region {region.number}: {_span(region.base, region.limit)}, {kind}, {state}"


def _global_mair(events: Sequence[StoreEvent]) -> Dict[Tuple[str, int], int]:
    """MAIR values written with one constant across the whole image (used where a function writes none)."""
    seen: Dict[Tuple[str, int], Set[Optional[int]]] = {}
    for event in events:
        where = bank_of(event.address)
        if where is not None and where[1] in MAIR_OFFSETS and event.width == 4:
            seen.setdefault((where[0], MAIR_OFFSETS.index(where[1])), set()).add(event.value)
    return {key: next(iter(values)) for key, values in seen.items() if len(values) == 1 and None not in values}


def decode(events: Sequence[StoreEvent], profile: Profile, tick: Tick = None, assumed: bool = False) -> Programming:
    """Replay ``events`` function by function (state resets per function and at path breaks) and decode them.

    ``assumed`` marks a profile that only comes from the default: PMSAv7
    region records then say that their layout is an assumption.
    """
    warnings: List[str] = []
    if len(events) > MAX_EVENTS:
        warnings.append(f"more than {MAX_EVENTS} register writes were collected; only the first {MAX_EVENTS} "
                        "are decoded.")
        events = events[:MAX_EVENTS]
    per_function: Dict[int, List[StoreEvent]] = {}
    for event in events:
        per_function.setdefault(event.function, []).append(event)
    decoder = _Decoder(profile, _global_mair(events), assumed)
    for index, function_events in enumerate(per_function.values()):
        if tick is not None and index % TICK_EVERY == 0:
            tick()
        decoder.function(function_events)
    return Programming(tuple(decoder.vtor), tuple(decoder.mpu), tuple(decoder.mpu_ctrl), tuple(decoder.mair),
                       tuple(decoder.sau), tuple(decoder.sau_ctrl), tuple(decoder.unresolved), decoder.other,
                       tuple(decoder.notes), tuple(warnings + decoder.warnings), len(events),
                       decoder.counts.get("MPU S", 0) > MAX_REGIONS or decoder.counts.get("MPU NS", 0) > MAX_REGIONS,
                       decoder.counts.get("SAU S", 0) > MAX_REGIONS)
