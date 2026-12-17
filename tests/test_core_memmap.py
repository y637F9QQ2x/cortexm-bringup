from __future__ import annotations

import pytest

from cortexm_bringup.core.memmap import ALIAS_WINDOWS, bitband_decode, infer_sram
from cortexm_bringup.core.model import Image, Region, Segment

FLASH = Image([Region(0x08000000, bytes(0x100))])


def test_sram_starts_at_the_region_start():
    guess, reason = infer_sram(0x20020000, FLASH, 1 << 20)
    assert (guess.start, guess.end) == (0x20000000, 0x20020000) and "region start" in reason


def test_sram_is_limited_by_the_largest_size_and_rounded_up():
    guess, reason = infer_sram(0x24080000 - 8, FLASH, 0x10000)
    assert (guess.start, guess.end) == (0x24070000, 0x24080000) and "largest inferred size" in reason


@pytest.mark.parametrize("sp, start, end", [
    (0x10002000, 0x10000000, 0x10002000),  # LPC17xx local SRAM in the Code region
    (0x10010000, 0x10000000, 0x10010000),  # STM32 CCM
    (0x60010000, 0x60000000, 0x60010000),
    (0x80001000, 0x80000000, 0x80001000),
])
def test_region_floors(sp, start, end):
    guess, _reason = infer_sram(sp, FLASH, 1 << 20)
    assert (guess.start, guess.end) == (start, end)


def test_cases_without_sram():
    assert infer_sram(0x20020000, FLASH, 0) == (None, "SRAM inference is off (the largest inferred SRAM size is 0)")
    assert infer_sram(0, FLASH, 1 << 20)[0] is None
    in_image = Image([Region(0x20000000, bytes(0x1000))])
    assert "points into the image" in infer_sram(0x20000800, in_image, 1 << 20)[1]
    mapped = Image([Region(0x08000000, b"\x00" * 4)], [Segment(0x20000000, 0x20040000, False, False)])
    assert "existing segment 0x20000000-0x20040000" in infer_sram(0x20020000, mapped, 1 << 20)[1]
    assert "Peripheral space" in infer_sram(0x40001000, FLASH, 1 << 20)[1]
    assert "System space" in infer_sram(0xE0001000, FLASH, 1 << 20)[1]


def test_sram_is_clipped_above_and_below_existing_segments():
    image = Image([Region(0x08000000, b"\x00" * 4)],
                  [Segment(0x20000000, 0x20004000, False, False), Segment(0x20020000, 0x20030000, False, False)])
    guess, reason = infer_sram(0x2001FF00 + 0x80, image, 1 << 20)
    assert (guess.start, guess.end) == (0x20004000, 0x20020000) and "above an existing segment" in reason
    tight = Image([Region(0x08000000, b"\x00" * 4)],
                  [Segment(0x20000000, 0x2001F000, False, False), Segment(0x2001F010, 0x20030000, False, False)])
    guess, _reason = infer_sram(0x2001F008, tight, 1 << 20)
    assert (guess.start, guess.end) == (0x2001F000, 0x2001F010)  # always room for the stack itself


def test_bitband_decode_windows_and_edges():
    assert [w[0] for w in ALIAS_WINDOWS] == ["SRAM", "Peripheral"]
    target = bitband_decode(0x22000084)
    assert (target.window, target.byte, target.bit_in_byte, target.word, target.bit, target.aligned) == \
        ("SRAM", 0x20000004, 1, 0x20000004, 1, True)
    first = bitband_decode(0x22000000)
    assert (first.byte, first.bit) == (0x20000000, 0)
    last = bitband_decode(0x23FFFFFC)
    assert (last.byte, last.bit_in_byte, last.word, last.bit) == (0x200FFFFF, 7, 0x200FFFFC, 31)
    peripheral = bitband_decode(0x42000000 + 0x20000 * 32 + 5 * 4 + 3 * 32 * 0)
    assert (peripheral.window, peripheral.byte, peripheral.bit) == ("Peripheral", 0x40020000, 5)
    upper = bitband_decode(0x42000000 + 0x21 * 32 + 2 * 4)
    assert (upper.byte, upper.word, upper.bit) == (0x40000021, 0x40000020, 10)
    unaligned = bitband_decode(0x22000086)
    assert not unaligned.aligned and unaligned.bit == 1
    assert bitband_decode(0x21FFFFFC) is None and bitband_decode(0x24000000) is None
    assert bitband_decode(0x44000000) is None
