"""TrustZone-M secure gateway veneers: SG instructions and the B.W that usually follows them.

An SG instruction is the halfword pair 0xE97F 0xE97F (ARMv8-M ARM, "SG").
A secure gateway veneer in Non-secure Callable memory is an SG followed by a
B.W (encoding T4) to the secure entry function.  The B.W decode follows the
ARMv8-M ARM: I1 = NOT(J1 XOR S), I2 = NOT(J2 XOR S),
imm32 = SignExtend(S:I1:I2:imm10:imm11:'0', 25).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from .arch import align_up
from .model import Image, SauRegion, Veneer

__all__ = ["MAX_HITS", "SG_BYTES", "VeneerSearch", "cross_check", "decode_bw", "find_sg", "nsc_estimate"]

SG_BYTES = b"\x7f\xe9\x7f\xe9"
MAX_HITS = 65536
NSC_ALIGN = 32

Tick = Optional[Callable[[], None]]


@dataclass(frozen=True, slots=True)
class VeneerSearch:
    veneers: Tuple[Veneer, ...]
    warnings: Tuple[str, ...]
    #: True when :data:`MAX_HITS` stopped the search: the counts are then lower bounds.
    truncated: bool = False


def decode_bw(hw1: int, hw2: int) -> Optional[int]:
    """The signed branch offset of a B.W (T4) instruction ``hw1 hw2``, or ``None`` when it is not one."""
    if hw1 & 0xF800 != 0xF000 or hw2 & 0xD000 != 0x9000:
        return None
    s = (hw1 >> 10) & 1
    j1 = (hw2 >> 13) & 1
    j2 = (hw2 >> 11) & 1
    i1 = 1 - (j1 ^ s)
    i2 = 1 - (j2 ^ s)
    imm = (s << 24) | (i1 << 23) | (i2 << 22) | ((hw1 & 0x3FF) << 12) | ((hw2 & 0x7FF) << 1)
    return imm - (1 << 25) if s else imm


def find_sg(image: Image, tick: Tick = None) -> VeneerSearch:
    """Every SG instruction at an even address of the file-backed regions, classified as veneer or inline."""
    found: List[Veneer] = []
    warnings: List[str] = []
    for region in image.regions:
        reader = image.reader_at(region.start)
        if reader is None:  # pragma: no cover - every region has a reader
            continue
        for address in reader.find_all(SG_BYTES, step_align=2, tick=tick):
            if len(found) >= MAX_HITS:
                warnings.append(f"more than {MAX_HITS} SG instructions were found; the search stopped at "
                                f"{address:#x}.")
                return VeneerSearch(tuple(found), tuple(warnings), True)
            hw1 = image.read_u16(address + 4)
            hw2 = image.read_u16(address + 6)
            offset = decode_bw(hw1, hw2) if hw1 is not None and hw2 is not None else None
            target = (address + 8 + offset) & 0xFFFFFFFF if offset is not None else None
            if target is not None and target != address and image.in_file(target, 2):
                found.append(Veneer(address, target, "veneer"))
            else:
                found.append(Veneer(address, target, "inline"))
    return VeneerSearch(tuple(found), tuple(warnings))


def nsc_estimate(veneers: Sequence[Veneer]) -> Optional[Tuple[int, int]]:
    """The 32-byte aligned range that holds every veneer (the Non-secure Callable region, at least)."""
    addresses = [v.address for v in veneers if v.kind == "veneer"]
    if not addresses:
        return None
    return min(addresses) & ~(NSC_ALIGN - 1), align_up(max(addresses) + 8, NSC_ALIGN)


def cross_check(veneers: Sequence[Veneer], sau_regions: Sequence[SauRegion]) -> Tuple[Tuple[int, Optional[bool]], ...]:
    """``(veneer address, inside an enabled NSC region of the SAU)``; ``None`` when no NSC region was decoded."""
    regions = [(r.base, r.limit) for r in sau_regions
               if r.nsc and r.enabled and r.base is not None and r.limit is not None]
    result = []
    for veneer in veneers:
        if veneer.kind != "veneer":
            continue
        if not regions:
            result.append((veneer.address, None))
        else:
            result.append((veneer.address, any(lo <= veneer.address and veneer.address + 8 <= hi + 1
                                               for lo, hi in regions)))
    return tuple(result)
