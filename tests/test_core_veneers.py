from __future__ import annotations

import random

import pytest

from cortexm_bringup.core import reader, veneers
from cortexm_bringup.core.model import Image, Region, SauRegion, Veneer
from cortexm_bringup.core.veneers import cross_check, decode_bw, find_sg, nsc_estimate

from fwgen import SG, Firmware, encode_bw


@pytest.mark.parametrize("offset", [0, 2, 4, -4, 0x7FE, -0x800, 0x3FFFFE, -0x400000, 0xFFFFFE, -0x1000000,
                                    0x400000, 0x800000, -0x800000, 0x123456, -0x654322])
def test_bw_encoder_round_trip(offset):
    raw = encode_bw(0x1000, 0x1004 + offset)
    hw1, hw2 = int.from_bytes(raw[:2], "little"), int.from_bytes(raw[2:], "little")
    assert decode_bw(hw1, hw2) == offset


def test_bw_round_trip_over_random_offsets():
    rng = random.Random(5)
    for _ in range(2000):
        offset = rng.randrange(-(1 << 24), 1 << 24) & ~1
        raw = encode_bw(0x10000000, 0x10000004 + offset)
        assert decode_bw(int.from_bytes(raw[:2], "little"), int.from_bytes(raw[2:], "little")) == offset
    with pytest.raises(ValueError):
        encode_bw(0, 1 << 26)


def test_other_instructions_are_not_bw():
    assert decode_bw(0xE97F, 0xE97F) is None and decode_bw(0xF000, 0xD000) is None and decode_bw(0xF000, 0x8000) is None
    assert decode_bw(0xF000, 0xB800) == 0  # B.W with J1 = J2 = 1 and S = 0: offset 0


def test_find_veneers_and_inline_sg():
    fw = Firmware(0x10000000, 0x2000)
    entry = fw.stub(0x400)
    veneer = fw.veneer(0x1F00, entry)
    fw.put(0x1F21, SG + b"\x00\x00\x00\x00")  # odd address: not an instruction start
    fw.put(0x1F40, SG + b"\x70\x47\x00\xbf")  # SG followed by BX LR: an inline secure entry
    fw.put(0x1F60, SG + encode_bw(0x10001F64, 0x10800000))  # B.W out of the image
    fw.put(0x1FFC, SG)  # no room for a B.W
    found = find_sg(fw.image())
    assert found.veneers == (Veneer(veneer, entry, "veneer"), Veneer(0x10001F40, None, "inline"),
                             Veneer(0x10001F60, 0x10800000, "inline"), Veneer(0x10001FFC, None, "inline"))
    assert found.warnings == ()


def test_sg_split_across_search_windows(monkeypatch):
    monkeypatch.setattr(reader, "WINDOW", 64)
    fw = Firmware(0x10000000, 0x200)
    entry = fw.stub(0x100)
    fw.veneer(62, entry)  # the pattern straddles the first window edge
    fw.veneer(128 - 2, entry)
    assert [v.address for v in find_sg(fw.image()).veneers] == [0x1000003E, 0x1000007E]


def test_hit_cap(monkeypatch):
    monkeypatch.setattr(veneers, "MAX_HITS", 2)
    image = Image([Region(0, SG * 8)])
    found = find_sg(image)
    assert len(found.veneers) == 2 and "more than 2 SG instructions" in found.warnings[0]


def test_nsc_estimate_and_cross_check():
    items = (Veneer(0x10007E08, 0x10000400, "veneer"), Veneer(0x10007E40, 0x10000500, "veneer"),
             Veneer(0x10001000, None, "inline"))
    assert nsc_estimate(items) == (0x10007E00, 0x10007E60) and nsc_estimate(items[2:]) is None
    assert cross_check(items, ()) == ((0x10007E08, None), (0x10007E40, None))
    regions = (SauRegion(0, 0x10007E00, 0x10007E3F, True, True, 0, 0), SauRegion(1, 0, 0xFFFFFFFF, True, False, 0, 0),
               SauRegion(2, None, None, True, True, 0, 0), SauRegion(3, 0x20000000, 0x2000001F, False, True, 0, 0))
    assert cross_check(items, regions) == ((0x10007E08, True), (0x10007E40, False))


def test_the_hit_cap_is_flagged(monkeypatch):
    image = Image([Region(0, (SG + bytes(4)) * 3)])  # three SG instructions that do not overlap
    assert not find_sg(image).truncated
    monkeypatch.setattr(veneers, "MAX_HITS", 3)
    assert not find_sg(image).truncated
    monkeypatch.setattr(veneers, "MAX_HITS", 2)
    capped = find_sg(image)
    assert capped.truncated and len(capped.veneers) == 2
