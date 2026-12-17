from __future__ import annotations

import dataclasses

from cortexm_bringup.core.model import APPLY, Profile
from cortexm_bringup.core.naming import (Spans, format_slots, plan_names, slot_label, table_symbol,
                                         table_type_name)
from cortexm_bringup.core.vectors import find_tables

from fwgen import FLASH, Firmware, basic_image, standard_table, words

V6, V7, V8M = Profile(6, False), Profile(7, True), Profile(8, True)


def names_of(fw, profile=V7, svd=None):
    search = find_tables(fw.image(), profile=profile)
    return plan_names(search.tables, svd or {}, profile, fw.image()), search


def test_standard_table_names():
    fw, table = basic_image(irqs=6)
    plan, _search = names_of(fw)
    by_target = {n.target: n for n in plan.names}
    assert by_target[table.targets[1]].name == "Reset_Handler"
    assert by_target[table.targets[15]].name == "SysTick_Handler" and by_target[table.targets[12]].name == "DebugMon_Handler"
    assert by_target[table.targets[16]].name == "IRQ0_Handler"
    default = by_target[table.default]
    assert default.name == "Default_Handler" and default.slots == (18, 19, 20, 21)
    assert [f.name for f in plan.functions] == [n.name for n in plan.names]
    assert all(f.address % 2 == 0 for f in plan.functions)
    notes = {n.address: n.line for n in plan.notes}
    assert notes[table.address].startswith("[cortexm] primary vector table: initial SP 0x20020000")
    assert "IRQ2 (18), IRQ3 (19)" in notes[table.default]


def test_shared_fault_handler_and_default_selection():
    fw, table = basic_image(irqs=6, shared_faults=True, unique_irqs=())
    plan, _search = names_of(fw)
    by_target = {n.target: n for n in plan.names}
    assert by_target[table.targets[3]].name == "HardFault_Handler" and by_target[table.targets[3]].slots == (3, 4, 5, 6)
    assert by_target[table.default].name == "Default_Handler" and len(by_target[table.default].slots) == 6
    tie, tied = basic_image(irqs=4, shared_faults=True, unique_irqs=())  # 4 slots each: the lower address wins
    plan, _search = names_of(tie)
    assert {n.target: n.name for n in plan.names}[tied.targets[3]] == "Default_Handler"


def test_reset_wins_over_other_slots_and_ties_are_deterministic():
    fw = Firmware(FLASH, 0x400)
    reset = fw.stub(0x100)
    a = fw.stub(0x104)
    b = fw.stub(0x108)
    entries = [0x20001000, reset | 1, reset | 1, a | 1] + [0] * 7 + [a | 1, 0, 0, b | 1, b | 1]
    fw.table(0, entries)
    plan, _search = names_of(fw)
    assert {n.target: n.name for n in plan.names} == {reset: "Reset_Handler", a: "Default_Handler",
                                                      b: "PendSV_Handler"}


def test_slot_7_and_profile_specific_slots():
    fw, table = basic_image(irqs=2, secure_fault=True)
    plan, _search = names_of(fw, V8M)
    assert any(n.name == "SecureFault_Handler" for n in plan.names)
    plan, _search = names_of(fw, V7)
    assert not any(n.name == "SecureFault_Handler" for n in plan.names)
    lpc, _table = basic_image(irqs=2, lpc=True)
    plan, search = names_of(lpc, V8M)
    assert not any("SecureFault" in n.name for n in plan.names)
    assert plan.layouts[0].fields[7].name == "checksum"
    assert "NXP LPC checksum" in plan.notes[0].line
    plan, _search = names_of(fw, V6)
    assert not {"MemManage_Handler", "BusFault_Handler", "UsageFault_Handler", "DebugMon_Handler"} & \
        {n.name for n in plan.names}


def test_secondary_tables_get_a_suffix_and_the_first_table_wins():
    fw = Firmware(FLASH, 0x10000)
    boot = standard_table(fw, 0, irqs=2)
    app = standard_table(fw, 0x8000, irqs=2)
    fw.word(0x8000 + 4 * 14, boot.targets[14] | 1)  # the application shares PendSV with the bootloader
    plan, search = names_of(fw)
    names = {n.target: n.name for n in plan.names}
    assert names[app.targets[1]] == "Reset_Handler_08008000" and names[boot.targets[14]] == "PendSV_Handler"
    assert [layout.symbol for layout in plan.layouts] == ["__vector_table", "__vector_table_08008000"]
    assert plan.layouts[1].type_name == "cortexm_vectors_08008000"
    assert table_symbol(search.tables[1]) == "__vector_table_08008000" and table_type_name(0x10) == "cortexm_vectors_00000010"


def test_svd_interrupt_names_and_collisions():
    fw, table = basic_image(irqs=4, unique_irqs=(0, 1, 2))
    plan, _search = names_of(fw, svd={0: "USART1", 1: "USART1", 2: "SysTick"})
    names = {n.target: n.name for n in plan.names}
    assert names[table.targets[16]] == "USART1_IRQHandler" and names[table.targets[17]] == "USART1_IRQHandler_2"
    fields = [f.name for f in plan.layouts[0].fields]
    assert fields[:3] == ["initial_sp", "Reset", "NMI"] and fields[16:19] == ["USART1", "USART1_2", "SysTick_2"]
    assert fields[19] == "IRQ3"


def test_targets_outside_the_image_or_inside_a_table_get_no_function():
    fw = Firmware(FLASH, 0x10000)
    boot = standard_table(fw, 0, irqs=2)
    app = standard_table(fw, 0x8000, irqs=2)
    fw.word(4 * 2, 0x1FFF0001)  # the bootloader's NMI entry points at boot ROM
    fw.word(0x8000 + 4 * 2, FLASH + 0x11)  # the application's NMI entry points into the bootloader's table
    plan, search = names_of(fw)
    assert [t.status for t in search.tables] == [APPLY, APPLY] and search.tables[1].irq_count == 2
    assert (FLASH, 2, 0x1FFF0000) in plan.outside and (app.address, 2, FLASH + 0x10) in plan.outside
    refs = dict(plan.layouts[0].refs)
    assert FLASH + 8 not in refs and refs[FLASH + 4] == boot.targets[1]
    assert dict(plan.layouts[1].refs)[app.address + 8] == FLASH + 0x10


def test_rejected_tables_are_never_named_and_taken_targets_are_kept():
    fw, table = basic_image(irqs=2)
    search = find_tables(fw.image())
    rejected = tuple(dataclasses.replace(t, status="REJECT") for t in search.tables)
    assert plan_names(rejected, {}, V7, fw.image()).names == ()
    plan = plan_names(search.tables, {}, V7, fw.image(), taken=[table.targets[1]], used_names=["NMI_Handler"])
    names = {n.target: n.name for n in plan.names}
    assert table.targets[1] not in names and names[table.targets[2]] == "NMI_Handler_2"


def test_slot_labels_and_lists():
    assert slot_label(3, {}) == "HardFault" and slot_label(20, {4: "TIM2"}) == "TIM2" and slot_label(21, {}) == "IRQ5"
    assert format_slots([3, 4], {}) == "HardFault (3), MemManage (4)"
    listed = format_slots(list(range(16, 60)), {})
    assert listed.endswith("and 20 more") and listed.count("(") == 24


def test_a_table_without_handlers_in_reserved_slots():
    fw = Firmware(FLASH, 0x400)
    handler = fw.stub(0x100)
    entries = [0x20001000, handler | 1, 0, handler | 1, 0, 0, 0, 0, handler | 1, 0, 0, 0, 0, 0, 0, 0]
    fw.put(0, words(*entries))
    plan, search = names_of(fw)
    assert search.tables[0].status == APPLY
    assert [(n.name, n.slots) for n in plan.names] == [("Reset_Handler", (1, 3))]


def test_an_odd_lpc_checksum_is_never_a_handler_and_names_stay_unique():
    fw = Firmware(FLASH, 0x400)
    handlers = [fw.stub(0x100 + 4 * n) for n in range(8)]
    entries = [0x20001000, handlers[0] | 1, handlers[1] | 1, handlers[2] | 1, 0, handlers[3] | 1,
               handlers[4] | 1] + [0] * 9
    entries[7] = (-sum(entries[:7])) & 0xFFFFFFFF
    assert entries[7] & 1  # five odd handlers: the checksum is odd, like a handler address
    fw.put(0, words(*entries))
    plan, search = names_of(fw, V8M)
    assert search.tables[0].lpc_checksum and not any("SecureFault" in n.name for n in plan.names)
    triple, table = basic_image(irqs=3, unique_irqs=(0, 1, 2))
    plan, _search = names_of(triple, svd={0: "TIM", 1: "TIM", 2: "TIM"})
    names = {n.target: n.name for n in plan.names}
    assert [names[table.targets[16 + n]] for n in range(3)] == ["TIM_IRQHandler", "TIM_IRQHandler_2",
                                                               "TIM_IRQHandler_3"]


def test_spans_and_polling():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2)
    standard_table(fw, 0x8000, irqs=2)
    search = find_tables(fw.image())
    spans = Spans(search.tables)
    assert FLASH in spans and FLASH + 4 * 17 in spans and FLASH + 4 * 18 not in spans
    assert FLASH + 0x8000 in spans and FLASH - 4 not in spans and "x" not in spans
    assert FLASH + 4 in Spans(list(search.tables) + [search.tables[0]])  # overlapping spans merge
    ticks = []
    plan = plan_names(search.tables, {}, V7, fw.image(), tick=lambda: ticks.append(1))
    assert ticks and len(plan.layouts) == 2


def test_reserved_and_vendor_entries_get_no_reference_or_name():
    fw, table = basic_image(irqs=2)
    fw.word(4 * 13, FLASH + 0x101)  # an odd vendor word in a reserved entry
    fw.word(4 * 9, FLASH + 0x103)
    plan, _search = names_of(fw)
    sources = {source for source, _target in plan.layouts[0].refs}
    assert FLASH + 4 * 13 not in sources and FLASH + 4 * 9 not in sources and FLASH + 4 in sources
    assert FLASH + 0x100 not in {n.target for n in plan.names}
    assert table.targets[1] in {n.target for n in plan.names}


def test_targets_inside_tables_applied_earlier_get_no_function():
    fw = Firmware(FLASH, 0x10000)
    boot = standard_table(fw, 0, irqs=2)
    app = standard_table(fw, 0x8000, irqs=2)
    fw.word(0x8000 + 4 * 2, FLASH + 0x11)
    search = find_tables(fw.image())
    boot_table, app_table = search.tables
    plan = plan_names([app_table], {}, V7, fw.image(), others=[boot_table])
    assert (app.address, 2, FLASH + 0x10) in plan.outside and boot.address == FLASH
