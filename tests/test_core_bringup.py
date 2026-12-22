from __future__ import annotations

import dataclasses
import os
import time

from cortexm_bringup.core import bringup, vectors
from cortexm_bringup.core.bringup import BringupOptions, analyze, finish, not_decoded
from cortexm_bringup.core.model import APPLY, BASE_MISMATCH, Existing, Profile, StoreEvent, SvdInfo
from cortexm_bringup.core.svd import parse_svd

from fwgen import FLASH, PMSAV7_PROBE, SCS, SCS_NS, Firmware, basic_image, event, image_with_segments, sequence, \
    standard_table, svd_xml


def test_pass1_on_a_standard_image():
    fw, table = basic_image(irqs=10)
    plan = analyze(fw.image())
    assert plan.apply and plan.profile == Profile(7, True, "evidence") and plan.primary.address == FLASH
    assert len(plan.functions) == len(plan.names) == 13 and plan.layouts[0].symbol == "__vector_table"
    assert (plan.sram.start, plan.sram.end) == (0x20000000, 0x20020000)
    assert [p.section for p in plan.pages] == ["cortexm.ppb", "cortexm.scs"] and len(plan.blocks) == 12
    assert plan.veneers == () and plan.nsc is None and plan.image_base == FLASH and plan.map_core
    assert {n.address for n in plan.notes} >= {FLASH, 0xE000ED00, table.targets[1]}


def test_wrong_load_address_applies_nothing():
    fw = Firmware(0, 0x4000)
    standard_table(fw, 0, irqs=4, base=FLASH)
    plan = analyze(fw.image())
    assert not plan.apply and plan.primary.status == BASE_MISMATCH
    assert plan.names == () and plan.blocks == () and plan.functions == () and plan.sram is None
    assert "Reopen the file with the load address 0x8000000" in plan.warnings[-1]
    decoded = finish(plan, fw.image(), [event(SCS + 0xD08, 0x8000)])
    assert decoded.vtor[0].outcome == "points at 0x8000 (not checked: the load address does not fit)"


def test_secure_image_with_veneers():
    fw = Firmware(0x10000000, 0x8000)
    table = standard_table(fw, 0, irqs=4, sp=0x30008000)
    entry = table.targets[16]
    fw.veneer(0x7E00, entry)
    fw.veneer(0x7E20, table.targets[17] + 0x40)
    fw.stub(0x7000)
    plan = analyze(fw.image())
    assert plan.profile == Profile(8, True, "evidence") and plan.nsc == (0x10007E00, 0x10007E40)
    labels = {f.address: f.name for f in plan.functions}
    assert labels[0x10007E00] == f"sg_veneer_{entry:08x}" and labels[entry] == "IRQ0_Handler"
    assert labels[table.targets[17] + 0x40] == f"secure_entry_{table.targets[17] + 0x40:08x}"
    assert [p.section for p in plan.pages][-1] == "cortexm.scs_ns" and "SAU" in {b.symbol for b in plan.blocks}
    decoded = finish(plan, fw.image(), sequence([(SCS + 0xDD8, 0), (SCS + 0xDDC, 0x10007E00),
                                                 (SCS + 0xDE0, 0x10007FE3)]))
    assert decoded.veneer_checks == ((0x10007E00, True), (0x10007E20, True))


def test_profile_setting_conflicts_and_svd():
    fw, _table = basic_image(irqs=40, unique_irqs=(0, 37))
    svd = parse_svd(svd_xml("CM4", (("USART1", 37, "usart"),)))
    plan = analyze(fw.image(), svd, BringupOptions(profile="armv6-m"))
    assert plan.profile == Profile(6, False, "setting") and plan.primary.irq_count == 32
    assert any("SVD <cpu> CM4 implies armv7-m" in n for n in plan.profile_notes)
    assert any("point at a mainline profile" in n for n in plan.profile_notes)
    plan = analyze(fw.image(), svd)
    assert plan.profile == Profile(7, True, "SVD") and plan.primary.irq_count == 38
    assert any(n.name == "USART1_IRQHandler" for n in plan.names)
    assert plan.primary.stop_reason == "SVD interrupt count (38)"


def test_options_and_existing_names():
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image(), options=BringupOptions(map_core_peripherals=False, max_sram_size=0))
    assert plan.blocks == () and plan.pages == () and plan.sram is None and "off" in plan.sram_note
    plan = analyze(fw.image(), existing=Existing(((0xE000ED00, "SCB"),), ((0xE000ED00, "struct SCB"),)))
    assert ("SCB", "the view already has SCB at 0xe000ed00") in plan.skipped_blocks
    mapped = image_with_segments(fw, [(0xE000E000, 0xE000F000, False)])
    assert ("cortexm.scs", "already mapped at 0xe000e000-0xe000f000") in analyze(mapped).skipped_pages


def test_no_vector_table_still_maps_core_registers():
    plan = analyze(Firmware(FLASH, 0x1000).image())
    assert plan.apply and plan.tables == () and plan.blocks and plan.sram is None
    assert plan.sram_note == "no applied vector table, so no initial stack pointer"


def test_irq_hint_out_of_range_is_ignored():
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image(), SvdInfo(num_interrupts=9999))
    assert any("out of range" in w for w in plan.warnings)


def test_vtor_writes_find_tables_and_describe_others():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2)
    boot_only = Firmware(FLASH, 0x10000, data=bytearray(fw.data))
    app = standard_table(fw, 0x8000, irqs=3)
    full = fw.image()
    # as if the scan had stopped before the application's table: only the VTOR write points at it
    plan = analyze(boot_only.image())
    assert [t.status for t in plan.tables] == [APPLY]
    writes = [event(SCS + 0xD08, app.address), event(SCS + 0xD08, FLASH, site=FLASH + 0x500),
              event(SCS + 0xD08, 0x20000000), event(SCS + 0xD08, 0x40000000), event(SCS + 0xD08, None),
              event(SCS + 0xD08, FLASH + 0x100), event(SCS_NS + 0xD08, app.address | 0x40)]
    decoded = finish(plan, full, writes)
    outcomes = [w.outcome for w in decoded.vtor]
    assert outcomes[0] == f"a vector table at {app.address:#x} (APPLY), found through this write"
    assert outcomes[1] == "points at the primary vector table at 0x8000000 (APPLY)"
    assert outcomes[2] == "a table in RAM at 0x20000000, built at run time"
    assert outcomes[3] == "0x40000000 is outside the image (Peripheral space)"
    assert outcomes[4] == "unresolved: the value is not a constant"
    assert outcomes[5].startswith("no valid vector table at 0x8000100")
    assert outcomes[6] == f"points at the vector table at {app.address:#x} (APPLY); reserved low bits 0x40 are ignored"
    assert [t.address for t in decoded.tables] == [app.address] and decoded.tables[0].evidence[0].startswith("VTOR")
    assert decoded.layouts[0].symbol == "__vector_table_08008000"
    assert decoded.functions and all(f.name.endswith("_08008000") for f in decoded.functions)
    assert [w.table for w in decoded.vtor] == [app.address, FLASH, 0x20000000, None, None, None, app.address]
    assert any(n.line.startswith("[cortexm] SCB_NS.VTOR = 0x8008040") for n in decoded.site_notes)


def test_store_evidence_changes_the_profile_and_adds_blocks():
    fw, _table = basic_image(irqs=2)
    image = fw.image()
    plan = analyze(image)
    decoded = finish(plan, image, sequence([(SCS + 0xDC0, 0x44), (SCS + 0xD98, 0), (SCS + 0xD9C, 0x08000000),
                                            (SCS + 0xDA0, 0x0803FFE1)]))
    assert decoded.profile == Profile(8, True, "evidence")
    assert any("changed the profile from armv7-m to armv8-m.main" in n for n in decoded.profile_notes)
    symbols = {b.symbol for b in decoded.blocks}
    assert {"SAU", "MPU", "SCB_NS", "MPU_NS"} <= symbols and "STIR" not in symbols
    assert [p.section for p in decoded.pages] == ["cortexm.scs_ns"]
    assert decoded.mpu[0].attrs == "AttrIndx 0: Normal, non-cacheable" and decoded.mpu[0].layout == "PMSAv8"
    off = dataclasses.replace(plan, map_core=False)
    assert finish(off, image, sequence([(SCS + 0xDC0, 0x44)])).blocks == ()


def test_bitband_accesses():
    fw, _table = basic_image(irqs=2)
    image = fw.image()
    plan = analyze(image)
    refs = [(FLASH + 0x400, FLASH + 0x410, 0x22000084), (FLASH + 0x400, FLASH + 0x414, 0x42000002),
            (FLASH + 0x400, FLASH + 0x418, 0x30000000)]
    decoded = finish(plan, image, (), refs)
    assert [(a.word, a.bit, a.window, a.note) for a in decoded.bitband] == \
        [(0x20000004, 1, "SRAM", ""), (0x40000000, 0, "Peripheral", "unaligned alias address")]
    v8 = dataclasses.replace(plan, setting="armv8-m.main")
    skipped = finish(v8, image, (), refs)
    assert skipped.bitband == () and skipped.bitband_skipped == 3


def test_bitband_cap(monkeypatch):
    monkeypatch.setattr(bringup, "MAX_BITBAND_REFS", 1)
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image())
    decoded = finish(plan, fw.image(), (), [(1, 2, 0x22000000), (1, 4, 0x22000004)])
    assert len(decoded.bitband) == 1 and "more than 1 bit-band accesses" in decoded.warnings[0]


def test_not_decoded_and_the_probe_sequence():
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image())
    quiet = not_decoded(plan, "off")
    assert not quiet.ran and quiet.warnings == ("off",) and quiet.profile == plan.profile
    assert not_decoded(plan).warnings == ()
    decoded = finish(plan, fw.image(), sequence(PMSAV7_PROBE))
    assert decoded.ran and len(decoded.mpu) == 2 and decoded.events == 7
    assert all(isinstance(e, StoreEvent) for e in sequence(PMSAV7_PROBE))


def test_progress_is_reported():
    fw, _table = basic_image(irqs=2)
    said = []
    analyze(fw.image(), progress=said.append)
    assert said == ["Searching for SG veneers", "Searching for vector tables", "Planning names"]


def test_vtor_writes_to_thousands_of_tables_share_the_table_budget(monkeypatch):
    count = 3000
    fw = Firmware(FLASH, 0x400 + 0x80 * count)
    standard_table(fw, 0, irqs=2, code=0x100)
    plan = analyze(Firmware(FLASH, 0x400, data=bytearray(fw.data[:0x400])).image())
    handler = fw.stub(0x300)
    for index in range(count):  # 3000 valid tables that only VTOR writes point at
        entries = [0x20001000, handler | 1, handler | 1, handler | 1] + [0] * 12
        fw.table(0x400 + 0x80 * index, entries)
    writes = [event(SCS + 0xD08, FLASH + 0x400 + 0x80 * index, site=FLASH + 0x200 + 2 * index)
              for index in range(count)]
    ticks = []
    # CPU-time algorithmic-regression guard, not a benchmark: process_time() ignores other processes' load.
    started = time.process_time()
    decoded = finish(plan, fw.image(), writes, tick=lambda: ticks.append(1))
    elapsed = time.process_time() - started
    if os.environ.get("CORTEXM_BRINGUP_PERF"):
        assert elapsed < 30
    assert len(decoded.tables) == vectors.MAX_TABLES - len(plan.tables) and len(decoded.layouts) == len(decoded.tables)
    assert [w for w in decoded.warnings if "limit of 64" in w] == [
        "VTOR writes point at more tables than the limit of 64; the further ones are not checked."]
    assert decoded.vtor[-1].outcome.endswith("(not checked: the limit of 64 tables is reached)")
    assert len(ticks) >= count // bringup.VTOR_POLL


def test_failed_vtor_targets_are_checked_once(monkeypatch):
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image())
    calls = []
    real = vectors.table_at

    def counted(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(vectors, "table_at", counted)
    decoded = finish(plan, fw.image(), [event(SCS + 0xD08, FLASH + 0x100, site=FLASH + 0x200 + 2 * n)
                                        for n in range(50)])
    assert calls == [FLASH + 0x100] and len({w.outcome for w in decoded.vtor}) == 1


def test_a_vtor_write_applies_a_candidate_table():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2, code=0x100)
    other = standard_table(fw, 0xA000, irqs=2, sp=0x10008000)  # a stack in another region: a candidate
    plan = analyze(fw.image())
    assert [t.status for t in plan.tables] == [APPLY, "CANDIDATE"]
    decoded = finish(plan, fw.image(), [event(SCS + 0xD08, other.address)])
    assert decoded.vtor[0].outcome == (f"a vector table at {other.address:#x} (APPLY), candidate found by the scan, "
                                       "applied because of this write")
    assert [t.address for t in decoded.tables] == [other.address] and decoded.functions


def test_blocks_are_typed_only_where_they_are_mapped():
    fw, _table = basic_image(irqs=2)
    # an SVD import mapped STK (SysTick) and NVIC only: the SCS page itself is not added
    image = image_with_segments(fw, [(0xE000E010, 0xE000E020, False), (0xE000E100, 0xE000E400, False)])
    plan = analyze(image)
    symbols = {b.symbol for b in plan.blocks}
    assert {"SysTick", "SCB", "MPU", "CoreDebug"} <= symbols
    assert ("cortexm.scs", "an existing segment 0xe000e010-0xe000e020 overlaps it") in plan.skipped_pages
    added = {p.section: (p.start, p.end) for p in plan.pages}
    assert added["cortexm.scb"] == (0xE000ED00, 0xE000ED90) and "cortexm.systick" not in added
    nvic = [reason for symbol, reason in plan.skipped_blocks if symbol == "NVIC"]
    assert nvic == ["only part of it is mapped (the existing segment 0xe000e100-0xe000e400); it was not typed"]
    for block in plan.blocks:
        covered = [p for p in plan.pages if p.start <= block.base and block.end <= p.end]
        covered += [s for s in image.segments if s.start <= block.base and block.end <= s.end]
        assert covered, block.symbol


def test_mpu_writes_on_the_default_profile_are_marked_as_assumed():
    fw, _table = basic_image(irqs=2, mainline=False)
    plan = analyze(fw.image())
    assert plan.profile.source == "default"
    decoded = finish(plan, fw.image(), sequence(PMSAV7_PROBE))
    assert any("decoded with the PMSAv7 layout because the profile comes from the default" in note
               for note in decoded.profile_notes)
    assert all(any("assumed ARMv7-M profile" in issue for issue in region.issues) for region in decoded.mpu)
    pinned = analyze(fw.image(), options=BringupOptions(profile="armv7-m"))
    decoded = finish(pinned, fw.image(), sequence(PMSAV7_PROBE))
    assert not any("assumed" in issue for region in decoded.mpu for issue in region.issues)


def test_ambiguous_load_addresses_are_warned_about():
    fw = Firmware(FLASH, 0x1000)
    entries = [0x20001000] + [0] * 15
    for slot in (1, 2, 3, 11, 14, 15):
        entries[slot] = (FLASH + 0x200 + 4 * slot) | 1
    fw.table(0, entries)
    for offset in (0x200, 0x280):
        for slot in range(16):
            fw.stub(offset + 4 * slot)
    plan = analyze(fw.image())
    assert plan.apply and any("fits the load addresses 0x7ffff80 exactly as well" in w for w in plan.warnings)


def test_warnings_are_capped(monkeypatch):
    fw, _table = basic_image(irqs=2)
    svd = SvdInfo(warnings=tuple(f"warning {n}" for n in range(500)))
    plan = analyze(fw.image(), svd)
    assert len(plan.warnings) == bringup.MAX_WARNINGS + 1 and plan.warnings[-1] == "... and 400 more warnings"
    flood = bringup.programming.Programming(warnings=tuple(f"decoder warning {n}" for n in range(500)))
    monkeypatch.setattr(bringup.programming, "decode", lambda *args, **kwargs: flood)
    decoded = finish(plan, fw.image())
    assert len(decoded.warnings) == bringup.MAX_WARNINGS + 1 and decoded.warnings[-1] == "... and 400 more warnings"


def test_the_armv6_hint_needs_a_small_baseline_table():
    small, _table = basic_image(irqs=8, mainline=False)
    assert any("also fits ARMv6-M" in note for note in analyze(small.image()).profile_notes)
    large, _table = basic_image(irqs=40, mainline=False)
    plan = analyze(large.image())
    assert plan.profile.source == "default" and not any("ARMv6-M" in note for note in plan.profile_notes)


def test_bitband_is_not_annotated_on_a_cortex_m7_svd():
    fw, _table = basic_image(irqs=2)
    image = fw.image()
    refs = [(FLASH + 0x400, FLASH + 0x410, 0x22000084), (FLASH + 0x400, FLASH + 0x414, 0x42000002)]
    cm7 = analyze(image, parse_svd(svd_xml("CM7")))
    decoded = finish(cm7, image, (), refs)
    assert decoded.profile.name == "armv7-m" and decoded.bitband == () and decoded.bitband_skipped == 2
    assert not any("bit-band alias" in n.line for n in decoded.site_notes)
    cm4 = analyze(image, parse_svd(svd_xml("CM4")))
    assert len(finish(cm4, image, (), refs).bitband) == 2
