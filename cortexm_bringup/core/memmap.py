"""The SRAM region implied by the initial stack pointer, and the ARMv7-M bit-band alias decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .arch import MEMORY_MAP, align_up, region_name
from .model import Image, SramGuess

__all__ = ["ALIAS_WINDOWS", "STACK_ALIGN", "BitbandTarget", "bitband_decode", "infer_sram"]

#: ``(window, alias start, alias end, bit-band region start)`` of the two ARMv7-M bit-band regions.
ALIAS_WINDOWS = (("SRAM", 0x22000000, 0x24000000, 0x20000000),
                 ("Peripheral", 0x42000000, 0x44000000, 0x40000000))
#: The inferred SRAM ends at the initial stack pointer rounded up to this.
STACK_ALIGN = 0x400
_CODE_GRANULE = 0x100000


@dataclass(frozen=True, slots=True)
class BitbandTarget:
    """What a bit-band alias address selects: ``bit`` of the 32-bit ``word`` (``bit_in_byte`` of ``byte``)."""

    window: str
    byte: int
    bit_in_byte: int
    word: int
    bit: int
    aligned: bool


def bitband_decode(alias: int) -> Optional[BitbandTarget]:
    """Decode an alias address: byte = base + (offset >> 5), bit = (offset >> 2) & 7 (ARMv7-M ARM, "Bit-banding")."""
    for window, start, end, base in ALIAS_WINDOWS:
        if start <= alias < end:
            offset = alias - start
            byte = base + (offset >> 5)
            bit_in_byte = (offset >> 2) & 7
            return BitbandTarget(window, byte, bit_in_byte, byte & ~3, (byte & 3) * 8 + bit_in_byte, alias & 3 == 0)
    return None


def _floor(stack_byte: int) -> Optional[Tuple[int, int, str]]:
    """``(lowest start, region end, region name)`` for SRAM inferred below ``stack_byte``."""
    for start, end, name in MEMORY_MAP:
        if start <= stack_byte < end:
            if name in ("SRAM", "RAM"):
                return start, end, name
            if name == "Code":
                return stack_byte & ~(_CODE_GRANULE - 1), end, name
    return None


def infer_sram(sp: int, image: Image, max_size: int) -> Tuple[Optional[SramGuess], str]:
    """The SRAM segment to add below the initial stack pointer ``sp``, or ``None`` and why there is none.

    The segment ends at ``sp`` rounded up to 1 KiB and starts at the start
    of its architectural region (SRAM 0x20000000, RAM 0x60000000 or
    0x80000000, or the 1 MiB block of ``sp`` in the Code region), at most
    ``max_size`` below the end, and above any segment the view already has.
    """
    if max_size <= 0:
        return None, "SRAM inference is off (the largest inferred SRAM size is 0)"
    if sp <= 0:
        return None, "no initial stack pointer"
    stack_byte = sp - 1
    if image.in_file(stack_byte):
        return None, f"the initial SP {sp:#x} points into the image itself (an image that runs from RAM)"
    existing = image.segment_at(stack_byte)
    if existing is not None:
        return None, (f"the initial SP {sp:#x} is inside the existing segment "
                      f"{existing.start:#x}-{existing.end:#x}")
    floor = _floor(stack_byte)
    if floor is None:
        return None, f"the initial SP {sp:#x} is in {region_name(stack_byte)} space, not RAM"
    lowest, region_end, name = floor
    top = min(align_up(sp, STACK_ALIGN), region_end)
    base = max(lowest, top - max_size)
    # No segment holds stack_byte (checked above), so each overlapping one lies wholly below or above it and
    # the clipped range still contains stack_byte.
    for segment in image.segments_overlapping(base, top):
        if segment.end <= stack_byte:
            base = max(base, segment.end)
        else:
            top = min(top, segment.start)
    reason = f"initial SP {sp:#x} in the {name} region"
    if base == lowest:
        reason += f", from the region start {lowest:#x}"
    elif base == top - max_size:
        reason += f", limited to the largest inferred size ({max_size:#x} bytes)"
    else:
        reason += ", above an existing segment"
    return SramGuess(base, top, reason), reason
