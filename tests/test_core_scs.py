from __future__ import annotations

import pytest

from cortexm_bringup.core import scs
from cortexm_bringup.core.model import Existing, Field, Image, MemoryPage, Profile, Region, ScsBlock, Segment
from cortexm_bringup.core.scs import SCS_BASE, blocks_for, cover_blocks

PROFILES = (Profile(6, False), Profile(7, True), Profile(8, False), Profile(8, True))
V7, V8M = Profile(7, True), Profile(8, True)


def blocks(profile):
    return {b.symbol: b for b in scs.blocks_for(profile)}


def offset(block, name):
    return next(f.offset for f in block.fields if f.name == name)


@pytest.mark.parametrize("profile", PROFILES, ids=lambda p: p.name)
def test_every_layout_is_sorted_non_overlapping_and_inside_its_page(profile):
    assert scs.validate_layout(scs.blocks_for(profile)) == ()


def test_golden_offsets():
    v7, v8 = blocks(V7), blocks(V8M)
    assert v7["SCB"].base == 0xE000ED00 and offset(v7["SCB"], "VTOR") == 0x08
    assert offset(v7["SCB"], "CFSR") == 0x28 and offset(v7["SCB"], "CPACR") == 0x88
    assert offset(v8["SCB"], "NSACR") == 0x8C and "NSACR" not in {f.name for f in v7["SCB"].fields}
    assert v7["NVIC"].base == 0xE000E100 and offset(v7["NVIC"], "IPR") == 0x300 and v7["NVIC"].size == 0x4F0
    assert offset(v8["NVIC"], "ITNS") == 0x280 and "ITNS" not in {f.name for f in v7["NVIC"].fields}
    assert v7["MPU"].base == 0xE000ED90 and offset(v7["MPU"], "RASR_A3") == 0x28 and v7["MPU"].note == "PMSAv7"
    assert offset(v8["MPU"], "RLAR") == 0x10 and offset(v8["MPU"], "MAIR0") == 0x30 and v8["MPU"].note == "PMSAv8"
    assert v8["SAU"].base == 0xE000EDD0 and offset(v8["SAU"], "RLAR") == 0x10 and offset(v8["SAU"], "SFAR") == 0x18
    assert v7["FPU"].base == 0xE000EF34 and offset(v7["FPU"], "FPCCR") == 0 and offset(v7["FPU"], "MVFR2") == 0x14
    assert v7["SysTick"].base == 0xE000E010 and v7["CoreDebug"].base == 0xE000EDF0 and v7["STIR"].base == 0xE000EF00
    assert offset(v8["CoreDebug"], "DSCSR") == 0x18 and v7["CacheMaint"].base == 0xE000EF50
    assert offset(v7["CacheMaint"], "BPIALL") == 0x28 and v7["ITM"].base == 0xE0000000 and v7["DWT"].base == 0xE0001000
    assert offset(v7["DWT"], "MASK1") == 0x34 and offset(v7["DWT"], "LAR") == 0xFB0 and v7["FPB"].base == 0xE0002000
    assert v8["SCB_NS"].base == 0xE002ED00 and v8["SCB_NS"].type_name == "cortexm_SCB"


def test_blocks_per_profile():
    v6, v7, v8b, v8m = (set(blocks(p)) for p in PROFILES)
    assert "SAU" not in v7 and "SAU" in v8b and "SAU" in v8m and "SCB_NS" in v8b and "SCB_NS" not in v7
    assert {"ITM", "STIR", "FPU", "CacheMaint"} <= v7 and not {"ITM", "STIR", "FPU", "CacheMaint"} & v6
    assert "FPU_NS" in v8m and "FPU_NS" not in v8b and "SAU_NS" not in v8m
    v6_blocks = blocks(PROFILES[0])
    assert [f.name for f in v6_blocks["FPB"].fields] == ["BP_CTRL", "BP_COMP"] and v6_blocks["FPB"].note == "BPU"
    assert "MASK0" in {f.name for f in v6_blocks["DWT"].fields}
    assert "MASK0" not in {f.name for f in blocks(V8M)["DWT"].fields}
    assert "ICTR" not in {f.name for f in v6_blocks["SCnSCB"].fields}
    assert [f.name for f in blocks(PROFILES[2])["MPU"].fields] == ["TYPE", "CTRL", "RNR", "RBAR", "RLAR", "MAIR0", "MAIR1"]
    assert [f.name for f in blocks(PROFILES[2])["SAU"].fields] == ["CTRL", "TYPE", "RNR", "RBAR", "RLAR"]


def test_pages():
    assert [p.section for p in scs.pages_for(V7)] == ["cortexm.ppb", "cortexm.scs"]
    assert [(p.start, p.length) for p in scs.pages_for(V8M)][-1] == (0xE002E000, 0x1000)
    assert scs.probe_ranges() == ((0xE0000000, 0x3000), (0xE000E000, 0x1000), (0xE002E000, 0x1000))


@pytest.mark.parametrize("address, profile, name", [
    (0xE000ED08, V7, "SCB.VTOR"), (0xE000E405, V7, "NVIC.IPR[5]"), (0xE000E10C, V7, "NVIC.ISER[3]"),
    (0xE002EDAC, V8M, "MPU_NS.RBAR_A2"), (0xE000ED01, V7, "SCB.CPUID+1"), (0xE000ED18, Profile(6, False), "SCB+0x18"),
    (0xE000E020, V7, None), (0xE0003000, V7, None), (0x08000000, V7, None), (0xE000EDC0, V8M, "MPU.MAIR0"),
    (0xE000EDC0, V7, None), (0xE0000010, V7, "ITM.STIM[4]"),
])
def test_register_names(address, profile, name):
    assert scs.register_name(address, profile) == name


def test_validate_layout_finds_problems():
    bad = ScsBlock("X", "cortexm_X", 0xE000E000, 8, (Field("A", 0), Field("A", 2), Field("C", 6), Field("D", 6, 3)))
    problems = scs.validate_layout([bad, ScsBlock("Y", "cortexm_Y", 0xE000E004, 4, ()),
                                    ScsBlock("Z", "cortexm_Z", 0x1000, 4, ())])
    assert any("A is defined twice" in p for p in problems) and any("overlaps the member" in p for p in problems)
    assert any("ends past the block" in p for p in problems) and any("invalid width" in p for p in problems)
    assert any("X and Y overlap" in p for p in problems) and any("Z is outside" in p for p in problems)


def test_select_blocks_keeps_the_plugins_own_work_and_skips_other_names():
    all_blocks = scs.blocks_for(V7)
    kept, skipped = scs.select_blocks(all_blocks, Existing())
    assert kept == all_blocks and skipped == ()
    ours = Existing(((0xE000ED00, "SCB"),), ((0xE000ED00, "struct cortexm_SCB"),))
    assert len(scs.select_blocks(all_blocks, ours)[0]) == len(all_blocks)
    svd = Existing(((0xE000ED00, "SCB"),), ((0xE000ED00, "struct SCB"),))
    kept, skipped = scs.select_blocks(all_blocks, svd)
    assert "SCB" not in {b.symbol for b in kept} and skipped == (("SCB", "the view already has SCB at 0xe000ed00"),)
    user = Existing(((0xE000ED08, "my_vtor"),), ())
    assert scs.select_blocks(all_blocks, user)[1] == (("SCB", "the view already has my_vtor at 0xe000ed08"),)
    typed = Existing((), ((0xE000E010, "uint32_t"),))
    assert scs.select_blocks(all_blocks, typed)[1] == (("SysTick", "the view already has data of type uint32_t at "
                                                                   "0xe000e010"),)


def test_select_pages():
    pages = scs.pages_for(V7)
    image = Image([Region(0x08000000, b"\x00" * 4)])
    assert scs.select_pages(pages, image) == (pages, ())
    mapped = Image([Region(0x08000000, b"\x00" * 4)], [Segment(0xE000E000, 0xE000F000, False, False),
                                                       Segment(0xE0000000, 0xE0001000, False, False)])
    kept, skipped = scs.select_pages(pages, mapped)
    assert kept == () and skipped == (("cortexm.ppb", "an existing segment 0xe0000000-0xe0001000 overlaps it"),
                                      ("cortexm.scs", "already mapped at 0xe000e000-0xe000f000"))
    assert MemoryPage("a", 1, 2).end == 3


def test_cover_blocks():
    blocks = blocks_for(Profile(7, True))
    image = Image([Region(0x08000000, b"\x00" * 16)], [Segment(0x08000000, 0x08000010),
                                                       Segment(0xE000E100, 0xE000E200, False, False)])
    pages = (MemoryPage("cortexm.ppb", 0xE0000000, 0x3000),)
    kept, extra, skipped = cover_blocks(blocks, pages, image)
    names = {b.symbol for b in kept}
    assert {"DWT", "ITM", "FPB", "SCB", "SysTick"} <= names and "NVIC" not in names
    assert [s for s, _r in skipped] == ["NVIC"]
    assert {p.section for p in extra} >= {"cortexm.scb", "cortexm.systick", "cortexm.mpu"}
    assert "cortexm.dwt" not in {p.section for p in extra}
    whole = Image([Region(0x08000000, b"\x00" * 16)], [Segment(0xE000E000, 0xE000E800, False, False),
                                                       Segment(0xE000E800, 0xE000F000, False, False)])
    kept, extra, skipped = cover_blocks([b for b in blocks if b.base >= SCS_BASE], (), whole)
    assert len(kept) == len([b for b in blocks if b.base >= SCS_BASE]) and extra == () and skipped == ()
