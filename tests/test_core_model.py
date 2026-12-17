from __future__ import annotations

import dataclasses

import pytest

from cortexm_bringup.core.model import (APPLY, CANDIDATE, STATUSES, BaseCheck, Evidence, Field, Image, MemoryPage,
                                        Plan, Profile, Region, ScsBlock, Segment, StoreEvent, SvdInfo, VectorTable,
                                        cap_lines)


def test_segments_and_regions_validate():
    with pytest.raises(ValueError):
        Segment(10, 5)
    with pytest.raises(TypeError):
        Region(0, "text")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Region(-1, b"x")
    assert Region(0x100, b"abcd").end == 0x104
    with pytest.raises(dataclasses.FrozenInstanceError):
        Region(0, b"").start = 1  # type: ignore[misc]


def test_image_lookups():
    image = Image([Region(0x2000, b"\x01\x00\x00\x00\x02\x00"), Region(0x1000, b"\xaa" * 8), Region(0x5000, b"")])
    assert [r.start for r in image.regions] == [0x1000, 0x2000] and image.first_start == 0x1000
    assert image.size == 14
    assert [(s.start, s.end) for s in image.segments] == [(0x1000, 0x1008), (0x2000, 0x2006)]
    assert image.read_u32(0x2000) == 1 and image.read_u32(0x2004) is None and image.read_u16(0x2004) == 2
    assert image.read_u16(0x2005) is None and image.read_u32(0x0) is None and image.read_u16(0xFFF) is None
    assert image.in_file(0x1007) and not image.in_file(0x1007, 2) and not image.in_file(0x1008)
    assert image.region_of(0x2003).start == 0x2000 and image.region_of(0x1500) is None
    assert image.region_of(0x10) is None and image.reader_at(0x10) is None
    assert image.segment_at(0x1004).start == 0x1000 and image.segment_at(0x3000) is None
    assert [s.start for s in image.segments_overlapping(0x1004, 0x2001)] == [0x1000, 0x2000]
    with pytest.raises(ValueError):
        Image([Region(0, b"1234"), Region(2, b"56")])
    empty = Image([])
    assert empty.first_start is None and empty.segments == () and empty.size == 0
    custom = Image([Region(0, b"12")], [Segment(0x100, 0x200, False, False), Segment(0, 2)])
    assert [s.start for s in custom.segments] == [0, 0x100]


def test_profiles_and_evidence():
    assert [Profile(*p).name for p in ((6, False), (7, True), (8, False), (8, True))] == \
        ["armv6-m", "armv7-m", "armv8-m.base", "armv8-m.main"]
    for version, mainline in ((6, True), (7, False), (9, True)):
        with pytest.raises(ValueError):
            Profile(version, mainline)
    merged = Evidence(("a",), ("m",)).merged(Evidence(("a", "b"), ("m",)))
    assert merged == Evidence(("a", "b"), ("m",))


def test_records_and_properties():
    check = BaseCheck(0, 1, 1, 1.0)
    table = VectorTable(0x100, (0x20001000, 0x101), 0, "", 80, check, status=APPLY, primary=True)
    assert table.end == 0x108 and table.sp == 0x20001000 and table.reset == 0x101
    field = Field("IPR", 0x300, 1, 496)
    assert field.size == 496 and field.end == 0x4F0 and Field("A", 4).size == 4
    assert ScsBlock("SCB", "cortexm_SCB", 0x10, 0x20, ()).end == 0x30
    assert MemoryPage("s", 0x10, 0x20).end == 0x30
    plan = Plan(Profile(7, True), tables=(dataclasses.replace(table, primary=False), table))
    assert plan.primary is table and Plan(Profile(7, True)).primary is None


def test_svd_info_interrupt_count():
    assert SvdInfo().irq_count is None
    info = SvdInfo(interrupts=((3, "A", "", ""), (40, "B", "", "")))
    assert info.irq_count == 41 and info.interrupt_names() == ((3, "A"), (40, "B"))
    assert SvdInfo(num_interrupts=90, interrupts=((3, "A", "", ""),)).irq_count == 90


def test_cap_lines_and_statuses():
    assert cap_lines(["a", "b", "a", "c"], 2) == ("a", "b", "... and 1 more warnings")
    assert cap_lines(["a", "a"], 2, "lines") == ("a",)
    assert CANDIDATE in STATUSES and APPLY in STATUSES
    assert StoreEvent(1, 2, 3, 4, None).path_break is False
