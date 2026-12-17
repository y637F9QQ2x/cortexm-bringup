from __future__ import annotations

import array

import pytest

from cortexm_bringup.core import reader
from cortexm_bringup.core.errors import ParseError
from cortexm_bringup.core.reader import ByteReader


def test_construction_checks_its_arguments():
    with pytest.raises(TypeError):
        ByteReader("text")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ByteReader(b"x", -1)
    with pytest.raises(ValueError):
        ByteReader(b"x", True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ByteReader(memoryview(array.array("I", [1, 2])))
    data = bytearray(b"\x01\x02")
    view = ByteReader(memoryview(data), 0x100)
    assert len(view) == 2 and view.base == 0x100 and view.end == 0x102
    with pytest.raises(TypeError):
        view._view[0] = 5  # read-only view of the caller's buffer


def test_bounds_checked_reads():
    view = ByteReader(bytes(range(8)), 0x1000)
    assert view.u16(0x1000) == 0x0100 and view.u32(0x1004) == 0x07060504
    assert view.read(0x1002, 3) == b"\x02\x03\x04" and view.read(0x1008, 0) == b""
    assert view.contains(0x1000, 8) and not view.contains(0x1000, 9) and not view.contains(0xFFF)
    assert not view.contains(0x1000, -1)
    for addr, call in ((0x1005, view.u32), (0x1007, view.u16), (0xFFE, view.u32)):
        with pytest.raises(ParseError):
            call(addr)
    with pytest.raises(ParseError, match="outside"):
        view.read(0x1004, 5)


def test_windows_cover_the_range_with_overlap():
    view = ByteReader(bytes(100), 0)
    windows = list(view.windows(size=30, overlap=3))
    assert windows == [(0, 33, 30), (30, 63, 60), (60, 93, 90), (90, 100, 100)]
    assert list(view.windows(10, 50, size=100)) == [(10, 50, 50)]
    assert list(view.windows(-5, 1000, size=200)) == [(0, 100, 100)]
    assert list(view.windows(60, 50)) == []
    for size, overlap in ((0, 0), (10, -1)):
        with pytest.raises(ValueError):
            list(view.windows(size=size, overlap=overlap))


def test_find_all_finds_matches_across_window_edges_once(monkeypatch):
    monkeypatch.setattr(reader, "WINDOW", 16)
    data = bytearray(64)
    for position in (0, 14, 15, 30, 47, 60):
        data[position:position + 4] = b"ABCD"
    view = ByteReader(bytes(data), 0x200)
    ticks = []
    hits = list(view.find_all(b"ABCD", tick=lambda: ticks.append(1)))
    # the copy at 15 overwrote most of the one at 14; 15 and 47 straddle window edges
    assert hits == [0x200, 0x20F, 0x21E, 0x22F, 0x23C] and len(ticks) == 4
    assert list(view.find_all(b"ABCD", step_align=2)) == [0x200, 0x21E, 0x23C]
    assert list(view.find_all(b"ABCD", start=0x210, end=0x230)) == [0x21E]
    assert list(ByteReader(b"aaaaaa").find_all(b"aaaa")) == [0, 1, 2]
    with pytest.raises(ValueError):
        list(view.find_all(b""))
    with pytest.raises(ValueError):
        list(view.find_all(b"A", step_align=0))
