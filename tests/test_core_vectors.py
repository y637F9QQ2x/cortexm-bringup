from __future__ import annotations

import pytest

from cortexm_bringup.core import vectors
from cortexm_bringup.core.model import APPLY, BASE_MISMATCH, CANDIDATE, REJECT, Image, Profile, Region
from cortexm_bringup.core.vectors import (classify_slot7, clamp_irqs, entry_like, find_tables, handler_word,
                                          lpc_checksum, odd_handler, table_at, targets, valid_sp, vendor_word)

from fwgen import FLASH, Firmware, basic_image, lpc_checksum as lpc_word, standard_table, words

V6, V7, V8M = Profile(6, False), Profile(7, True), Profile(8, True)


def test_word_rules():
    assert valid_sp(0x20020000) and valid_sp(0x10002000) and valid_sp(0x60001000)
    assert not any(valid_sp(w) for w in (0, 0x20020002, 0x40001000, 0xA0000000, 0xE0000000, 0xFFFFFFFC))
    assert odd_handler(0x08000101) and not odd_handler(0x08000100) and not odd_handler(0xFFFFFFFF)
    assert handler_word(0) and handler_word(0x101) and not handler_word(0x100) and not handler_word(0xFFFFFFFF)
    entries = [0x20001000, 0x101, 0x103, 0x105, 0, 0, 0]
    assert classify_slot7(entries) == "absent"
    assert classify_slot7(entries + [0]) == "zero"
    assert classify_slot7(entries + [lpc_word(entries)]) == "checksum" and lpc_checksum(entries + [lpc_word(entries)])
    assert classify_slot7(entries + [0x201]) == "handler" and classify_slot7(entries + [0x200]) == "other"
    assert targets(entries + [0x201, 0, 0x301]) == ((1, 0x100), (2, 0x102), (3, 0x104), (7, 0x200), (9, 0x300))
    assert targets(entries + [0x200]) == ((1, 0x100), (2, 0x102), (3, 0x104))


@pytest.mark.parametrize("base", [0x0, FLASH])
@pytest.mark.parametrize("offset", [0, 0x100, 0x8000])
def test_tables_at_any_offset_and_base(base, offset):
    fw = Firmware(base, 0x10000)
    if offset:
        fw.put(0, words(0x4B32B500, 0x60994A32) * (offset // 8))  # boot code before the table (RP2040 boot2 style)
    table = standard_table(fw, offset, irqs=12)
    search = find_tables(fw.image())
    (found,) = [t for t in search.tables if t.status == APPLY]
    assert found.address == base + offset and found.primary and found.irq_count == 12
    assert list(found.entries) == table.entries and found.stop_reason.startswith("reached handler code")
    assert found.base_check.ok and found.base_check.ratio == 1.0 and found.score == 100
    assert found.evidence == (("at the reset position",) if offset == 0 else ("128-byte aligned scan",))


def test_bootloader_and_application():
    fw = Firmware(FLASH, 0x10000)
    boot = standard_table(fw, 0, irqs=4)
    app = standard_table(fw, 0x8000, irqs=30)
    search = find_tables(fw.image())
    assert [(t.address, t.status, t.primary, t.irq_count) for t in search.tables] == \
        [(boot.address, APPLY, True, 4), (app.address, APPLY, False, 30)]
    assert search.primary.address == boot.address


def test_minimal_table_at_the_reset_position():
    fw = Firmware(FLASH, 0x400)
    fw.put(0, words(0x20001000, FLASH + 8 + 1))
    fw.stub(8)
    fw.put(12, words(0x20001001, 0x08000101))  # data after the code is never part of the table
    (table,) = find_tables(fw.image()).tables
    assert table.entries == (0x20001000, FLASH + 9) and table.status == APPLY and table.irq_count == 0
    assert table.stop_reason == "short table at the reset position" and table.slot7 == "absent"
    elsewhere = Firmware(FLASH, 0x400)
    elsewhere.put(0x100, words(0x20001000, FLASH + 0x108 + 1))
    assert find_tables(elsewhere.image()).tables == ()  # 16 entries are required away from the reset position


def test_lpc_checksum_in_slot_7():
    fw, table = basic_image(lpc=True, irqs=4)
    (found,) = find_tables(fw.image()).tables
    assert found.lpc_checksum and found.slot7 == "checksum" and sum(found.entries[:8]) & 0xFFFFFFFF == 0
    assert (7, found.entries[7] & ~1) not in targets(found.entries)


@pytest.mark.parametrize("slot, value", [
    (0, 0), (0, 0x20001002), (0, 0x40001000), (1, 0x08000100), (1, 0xFFFFFFFF), (3, 0x08000100), (3, 0),
    (2, 0x08000100), (9, 0x08000100), (15, 0xFFFFFFFF),
])
def test_hard_rules_away_from_the_reset_position(slot, value):
    fw = Firmware(FLASH, 0x2000)
    standard_table(fw, 0, irqs=2)
    second = standard_table(fw, 0x400, irqs=2)
    fw.word(0x400 + 4 * slot, value)
    search = find_tables(fw.image())
    assert second.address not in [t.address for t in search.tables]


@pytest.mark.parametrize("fill", [0x00, 0xFF])
def test_empty_flash_has_no_tables(fill):
    assert find_tables(Firmware(FLASH, 0x2000, fill).image()).tables == ()


def test_reset_entry_without_the_thumb_bit_is_not_a_table():
    fw, table = basic_image(irqs=2)
    fw.word(4, table.entries[1] & ~1)
    assert find_tables(fw.image()).tables == ()


def test_wrong_load_address_gets_the_exact_suggestion():
    fw = Firmware(0, 0x4000)
    table = standard_table(fw, 0, irqs=8, base=FLASH)
    search = find_tables(fw.image())
    (found,) = search.tables
    check = found.base_check
    assert found.status == BASE_MISMATCH and found.primary and check.suggested_base == FLASH and not check.ok
    assert check.current_base == 0 and check.in_image == 0 and check.delta == FLASH
    assert check.feasible_lo <= FLASH <= check.feasible_hi and check.feasible_lo % 128 == 0
    assert found.irq_count == 8 and list(found.entries) == table.entries


def test_bootloader_and_application_at_the_wrong_load_address():
    fw = Firmware(0, 0x10000)
    standard_table(fw, 0, irqs=4, base=FLASH)
    standard_table(fw, 0x8000, irqs=6, base=FLASH)
    search = find_tables(fw.image())
    assert [(t.address, t.status, t.base_check.suggested_base) for t in search.tables] == \
        [(0, BASE_MISMATCH, FLASH), (0x8000, BASE_MISMATCH, FLASH)]


def test_a_table_away_from_the_reset_position_suggests_the_load_address():
    fw = Firmware(0, 0x4000)
    fw.put(0, words(0x4B32B500) * 64)
    standard_table(fw, 0x100, irqs=8, base=0x10000000)
    (found,) = find_tables(fw.image()).tables
    assert found.address == 0x100 and found.status == BASE_MISMATCH
    assert found.base_check.suggested_base == 0x10000000 and found.primary


def test_weak_tables_away_from_the_reset_position_suggest_nothing():
    fw = Firmware(0x1000, 0x2000)
    entries = [0x20001000, 0x101] + [0] * 14
    entries[3] = 0x101
    fw.table(0x400, entries)  # one distinct target, far outside: noise, never a load address suggestion
    assert find_tables(fw.image()).tables == ()


def test_handlers_that_fit_no_load_address_are_rejected():
    fw = Firmware(FLASH, 0x400)
    entries = [0x20001000, 0x00000101, 0x7FFF0001] + [0] * 13
    entries[3] = 0x101
    fw.table(0, entries)
    search = find_tables(fw.image())
    (table,) = search.tables
    assert table.status == REJECT and not table.primary and table.base_check.suggested_base is None


def test_interrupt_extension_stop_reasons():
    fw = Firmware(FLASH, 0x2000)
    standard_table(fw, 0, irqs=40, code=0x1000)
    fw.word(4 * (16 + 40), 0x08000100)  # an even word right after the last interrupt
    (table,) = find_tables(fw.image()).tables
    assert table.irq_count == 40 and table.stop_reason == "word 0x08000100 at 0x80000e0 is not a handler address"
    (limited,) = find_tables(fw.image(), profile=V6).tables
    assert limited.irq_count == 32 and limited.stop_reason == "profile limit (32 interrupts)"
    (hinted,) = find_tables(fw.image(), irq_hint=5).tables
    assert hinted.irq_count == 5 and hinted.stop_reason == "SVD interrupt count (5)"
    (over,) = find_tables(fw.image(), irq_hint=200, profile=V6).tables
    assert over.irq_count == 32 and over.stop_reason == "profile limit (32 interrupts)"


def test_trailing_zero_interrupts_are_trimmed_without_an_svd():
    fw = Firmware(FLASH, 0x2000)
    standard_table(fw, 0, irqs=6, code=0x600)  # zeros follow the table until the code at 0x600
    (table,) = find_tables(fw.image()).tables
    assert table.irq_count == 6
    assert table.stop_reason == "trailing zero entries dropped (reached handler code at 0x8000600)"
    (hinted,) = find_tables(fw.image(), irq_hint=10).tables
    assert hinted.irq_count == 10 and hinted.entries[-4:] == (0, 0, 0, 0)
    (capped,) = find_tables(fw.image(), profile=V6).tables
    assert capped.irq_count == 6 and capped.stop_reason == "trailing zero entries dropped (profile limit (32 interrupts))"


def test_interrupts_running_to_the_end_of_the_image():
    fw = Firmware(FLASH, 0x2000)
    standard_table(fw, 0x0, irqs=2, code=0x200)
    tail = standard_table(fw, 0x1F80, irqs=0, code=0x300)
    fw.put(0x1FC0, words(*([tail.targets[1] | 1] * 16)))
    search = find_tables(fw.image())
    last = [t for t in search.tables if t.address == FLASH + 0x1F80][0]
    assert last.irq_count == 16 and last.stop_reason == "end of the image"


def test_a_candidate_inside_an_accepted_table_is_dropped():
    fw = Firmware(0x08000064, 0x400)
    handler = fw.stub(0x300)
    entries = [0x20001000] + [handler | 1] * 6 + [0x20000800] + [handler | 1] * 24
    fw.table(0, entries)  # slot 7 sits at 0x08000080 and looks like the start of another table
    search = find_tables(fw.image())
    assert [t.address for t in search.tables] == [0x08000064] and search.rejected == 1


def test_scan_caps(monkeypatch):
    fw = Firmware(FLASH, 0x2000)
    for offset in range(0, 0x2000, 0x80):
        fw.put(offset, words(0x20001000, 0x08000001))
    monkeypatch.setattr(vectors, "MAX_SURVIVORS", 3)
    search = find_tables(fw.image())
    assert any("more than 3 positions" in w for w in search.warnings)
    monkeypatch.setattr(vectors, "MAX_SURVIVORS", 65536)
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2)
    standard_table(fw, 0x8000, irqs=2)
    monkeypatch.setattr(vectors, "MAX_TABLES", 1)
    search = find_tables(fw.image())
    assert len(search.tables) == 1 and any("more than 1 vector tables" in w for w in search.warnings)


def test_ticks_are_called_during_the_scan(monkeypatch):
    monkeypatch.setattr(vectors, "TICK_EVERY", 2)
    fw, _table = basic_image(irqs=2)
    ticks = []
    find_tables(fw.image(), tick=lambda: ticks.append(1))
    assert ticks


def test_table_at():
    fw = Firmware(FLASH, 0x4000)
    standard_table(fw, 0, irqs=2)
    second = standard_table(fw, 0x2000, irqs=3)
    image = fw.image()
    table, reason = table_at(image, second.address, evidence=("VTOR write at 0x8000400",))
    assert table.status == APPLY and table.irq_count == 3 and table.evidence == ("VTOR write at 0x8000400",)
    assert reason == "" and not table.primary
    assert table_at(image, FLASH + 0x3FF0)[1] == "fewer than 16 words of the image are there"
    assert "not an initial stack pointer" in table_at(image, FLASH + 0x100)[1]
    fw.word(0x2004, 0x08002000)
    assert "Reset entry" in table_at(fw.image(), second.address)[1]
    fw.word(0x2004, second.entries[1])
    fw.word(0x2008, 0x08002000)
    assert "neither 0 nor a Thumb handler" in table_at(fw.image(), second.address)[1]
    far = Firmware(FLASH, 0x400)
    far.table(0, [0x20001000] + [0x00000101] * 15)
    assert "point into the image" in table_at(far.image(), FLASH)[1]
    shifted, _ = table_at(far.image(), FLASH, delta=-FLASH)
    assert shifted is not None and shifted.status == BASE_MISMATCH


def test_clamp_irqs():
    fw, _table = basic_image(irqs=40)
    (table,) = find_tables(fw.image()).tables
    assert clamp_irqs(table, 496) is table
    clamped = clamp_irqs(table, 32)
    assert clamped.irq_count == 32 and len(clamped.entries) == 48 and clamped.stop_reason == "profile limit (32 interrupts)"


def test_best_base_helper():
    best = vectors._best_base
    assert best(0x07FF0000, 0x08000100, 0) == 0x08000000
    assert best(0, 0x100000, 0x4000) == 0
    assert best(0x100, 0x10000, 0x1004) == 0x1004
    assert best(0x2000, 0x10000, 0x1004) == 0x2004 and best(0x100, 0x1000, 0x8004) == 0xF84
    assert best(0x101, 0x102, 0) is None


def test_regions_shorter_than_a_table_and_unaligned_starts():
    image = Image([Region(0x08000004, words(0x20001000)), Region(0x08001000, b"")])
    assert find_tables(image).tables == ()
    fw = Firmware(0x08000040, 0x400)
    standard_table(fw, 0, irqs=2)
    (table,) = find_tables(fw.image()).tables
    assert table.address == 0x08000040 and table.status == APPLY


def test_interrupt_handlers_below_the_system_handlers_end_the_table_earlier():
    fw = Firmware(FLASH, 0x2000)
    table = standard_table(fw, 0, irqs=2, code=0x1000)
    fw.word(4 * 17, (FLASH + 0x100) | 1)  # IRQ1's handler sits right after a short gap, before the other handlers
    fw.put(4 * 18, words(*([table.targets[1] | 1] * 64)))
    fw.stub(0x100)  # written last: the handler's code, not more entries, is what lies at 0x100
    (found,) = find_tables(fw.image()).tables
    assert found.irq_count == (0x100 - 0x40) // 4 and found.stop_reason == "reached handler code at 0x8000100"


def test_trim_keeps_tables_whose_targets_lie_below_them():
    entries = (0x20001000, 0x101, 0x103, 0x105)
    assert vectors._trim(entries, 0x1000, 0) == entries
    assert vectors._trim((0x20001000, 0x1009, 0x101, 0x1011), 0x1000, 0) == (0x20001000, 0x1009)
    assert vectors._trim((0x20001000, 0x1011, 0x1101, 0x100D, 0, 0), 0x1000, 0) == (0x20001000, 0x1011, 0x1101)


def test_table_at_outside_the_image_and_ticks_while_evaluating(monkeypatch):
    fw, _table = basic_image(irqs=2)
    assert table_at(fw.image(), 0x100)[1] == "fewer than 16 words of the image are there"
    monkeypatch.setattr(vectors, "TICK_EVERY", 1)
    both = Firmware(FLASH, 0x10000)
    standard_table(both, 0, irqs=2)
    standard_table(both, 0x8000, irqs=2)
    ticks = []
    assert len(find_tables(both.image(), tick=lambda: ticks.append(1)).tables) == 2 and len(ticks) >= 2
    shifted = Firmware(0, 0x4000)
    shifted.put(0, words(0x4B32B500) * 64)
    standard_table(shifted, 0x100, irqs=8, base=0x10000000)
    ticks.clear()
    find_tables(shifted.image(), tick=lambda: ticks.append(1))
    assert len(ticks) >= 2


# --------------------------------------------------------------------------- load address by layout, vendor words


def shifted_views(fw, shift):
    """``fw`` opened ``shift`` bytes above (or below) the address it is linked at."""
    return Image([Region(fw.base + shift, fw.bytes())])


@pytest.mark.parametrize("shift", [0x80, -0x80, 0x100, -0x100, 0x400])
def test_a_load_address_off_by_multiples_of_0x80_is_found_out(shift):
    fw = Firmware(FLASH, 0x4000)
    table = standard_table(fw, 0, irqs=40, code=0x200)
    (found,) = find_tables(shifted_views(fw, shift)).tables
    check = found.base_check
    assert found.status == BASE_MISMATCH and found.primary and check.suggested_base == FLASH and not check.ok
    assert list(found.entries) == table.entries and found.irq_count == 40  # never shortened to fit a wrong address
    assert check.reason


def test_targets_inside_the_table_rule_the_load_address_out():
    fw = Firmware(FLASH, 0x4000)
    standard_table(fw, 0, irqs=82)  # handler code right after a 98-entry table
    (found,) = find_tables(shifted_views(fw, 0x80)).tables
    assert found.status == BASE_MISMATCH
    assert found.base_check.reason == "handler targets point into the vector table's own entries"
    assert found.irq_count == 82 and found.base_check.suggested_base == FLASH


def test_an_application_linked_behind_a_bootloader_and_padded():
    app = Firmware(0x08004000, 0x8000)
    table = standard_table(app, 0, irqs=40)
    for base in (0, FLASH):  # opened at 0, or at the most aligned address
        (found,) = find_tables(Image([Region(base, app.bytes())])).tables
        assert found.status == BASE_MISMATCH and found.base_check.suggested_base == 0x08004000, base
    for fill in (0x00, 0xFF):
        erased = Firmware(0x08004000, 0x8000, fill)
        standard_table(erased, 0, irqs=40)
        (found,) = find_tables(Image([Region(FLASH, erased.bytes())])).tables
        assert found.status == BASE_MISMATCH and found.base_check.suggested_base == 0x08004000
    (found,) = find_tables(app.image()).tables
    assert found.status == APPLY and list(found.entries) == table.entries and found.base_check.also == ()


def test_equally_fitting_load_addresses_are_reported():
    fw = Firmware(FLASH, 0x1000)
    entries = [0x20001000] + [0] * 15
    for slot in (1, 2, 3, 11, 14, 15):
        entries[slot] = (FLASH + 0x200 + 4 * slot) | 1
    fw.table(0, entries)
    for offset in (0x200, 0x280):  # the same handler stubs again 0x80 further on
        for slot in range(16):
            fw.stub(offset + 4 * slot)
    (found,) = find_tables(fw.image()).tables
    assert found.status == APPLY and found.base_check.also == (FLASH - 0x80,)
    assert found.base_check.evidence == 6


def test_vendor_words_in_reserved_entries_keep_the_table_whole():
    gecko = Firmware(FLASH, 0x4000)
    table = standard_table(gecko, 0, irqs=40)
    gecko.word(4 * 13, FLASH + 0x3F00)  # Silicon Labs: pointer to the application properties
    (found,) = find_tables(gecko.image()).tables
    assert found.status == APPLY and found.irq_count == 40 and found.entries[13] == FLASH + 0x3F00
    assert found.score == 90  # a non-zero reserved entry lowers the score, it does not end the table
    lpc = Firmware(FLASH, 0x4000)
    standard_table(lpc, 0, irqs=40)
    lpc.word(4 * 8, 0x4000)  # NXP: image length and image type
    lpc.word(4 * 9, 0x4)
    (found,) = find_tables(lpc.image()).tables
    assert found.status == APPLY and found.irq_count == 40
    baseline = Firmware(FLASH, 0x4000)
    standard_table(baseline, 0, irqs=8, mainline=False)
    baseline.word(4 * 4, 0x00010002)  # vendor data in an entry ARMv6-M reserves
    (found,) = find_tables(baseline.image()).tables
    assert found.status == APPLY and found.irq_count == 8
    (strict,) = find_tables(baseline.image(), profile=Profile(7, True)).tables  # MemManage exists on ARMv7-M
    assert len(strict.entries) == 4 and strict.stop_reason == "short table at the reset position"
    assert table.entries[0] == found.entries[0]


def test_vendor_words_behind_a_bootloader():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=4)
    app = standard_table(fw, 0x4000, irqs=20)
    fw.word(0x4000 + 4 * 13, FLASH + 0x4F00)
    fw.word(0x4000 + 4 * 8, 0xC000)
    fw.word(0x4000 + 4 * 9, 0x4)
    search = find_tables(fw.image())
    assert [(t.address, t.status, t.irq_count) for t in search.tables] == \
        [(FLASH, APPLY, 4), (app.address, APPLY, 20)]
    image = fw.image()
    assert vendor_word(13, FLASH + 0x4F00, image, app.address)
    assert not vendor_word(13, FLASH + 0x4F01, image, app.address)
    assert vendor_word(8, 0xC000, image, app.address) and not vendor_word(8, 0x20000, image, app.address)
    assert vendor_word(9, 0xFFFF, image, app.address) and not vendor_word(9, 0x10000, image, app.address)
    assert vendor_word(10, 0x100, image, app.address) and not vendor_word(10, 0xC000, image, app.address)
    assert vendor_word(7, 0, image, app.address) and not vendor_word(7, 1, image, app.address)
    assert not vendor_word(8, 4, image, 0x30000000)


def test_scan_tables_without_enough_evidence_are_candidates():
    fw = Firmware(FLASH, 0x10000)
    boot = standard_table(fw, 0, irqs=4, code=0x100)
    copy = Firmware(0x08004000, 0x1000)
    standard_table(copy, 0, irqs=4)
    fw.put(0x8000, copy.bytes()[:0x200])  # a stored copy of an application linked elsewhere
    other = standard_table(fw, 0xA000, irqs=2, sp=0x10008000)  # a stack in another memory region
    search = find_tables(fw.image())
    statuses = {t.address: t.status for t in search.tables}
    assert statuses == {boot.address: APPLY, FLASH + 0x8000: CANDIDATE, other.address: CANDIDATE}
    assert search.primary.address == boot.address


def test_a_survivor_flood_in_one_region_does_not_hide_the_next_region(monkeypatch):
    monkeypatch.setattr(vectors, "MAX_SURVIVORS", 8)
    first = Firmware(FLASH, 0x2000)
    standard_table(first, 0, irqs=2)
    for offset in range(0x80, 0x2000, 0x80):
        first.put(offset, words(0x20001000, 0x08000001, 0x2))
    second = Firmware(0x09000000, 0x1000)
    later = standard_table(second, 0, irqs=2)
    image = Image([Region(FLASH, first.bytes()), Region(0x09000000, second.bytes())])
    search = find_tables(image)
    assert [t.address for t in search.tables if t.status == APPLY] == [FLASH, later.address]
    assert search.warnings == ("more than 8 positions pass the quick vector table check in the region at "
                               "0x8000000 (at 0x8000400); the rest of that region was not scanned for vector "
                               "tables.",)


def test_entry_like_targets():
    fw = Firmware(FLASH, 0x200)
    fw.put(0x40, bytes.fromhex("7047") + bytes.fromhex("80b5"))  # BX LR, then PUSH {R7, LR}
    fw.put(0x50, bytes.fromhex("bde8f081") + bytes.fromhex("0068"))  # POP.W {..., PC}, then LDR
    fw.put(0x60, bytes.fromhex("00f000b8") + bytes.fromhex("0068"))  # B.W, then LDR
    fw.put(0x70, words(0x20000000) + bytes.fromhex("0068"))  # a literal pool word, then LDR
    fw.put(0x80, words(0x12345678) + bytes.fromhex("0068"))  # data that is not an address
    fw.put(0x90, bytes.fromhex("2de90041"))  # PUSH.W {R8, LR}
    fw.put(0xA0, bytes.fromhex("0068") + bytes.fromhex("80b5"))  # LDR, then PUSH {R7, LR}
    image = fw.image()
    assert entry_like(image, FLASH + 0x42, 0) and entry_like(image, FLASH + 0xA2, 0)
    assert not entry_like(image, FLASH + 0x44, 0)
    assert entry_like(image, FLASH + 0x54, 0) and entry_like(image, FLASH + 0x64, 0)
    assert entry_like(image, FLASH + 0x74, 0) and not entry_like(image, FLASH + 0x84, 0)
    assert entry_like(image, FLASH + 0x90, 0) and entry_like(image, FLASH + 0x100, FLASH + 0x100)
    assert not entry_like(image, FLASH, 0) and not entry_like(image, FLASH + 0x86, 0)
    assert not entry_like(Image([Region(FLASH, bytes.fromhex("0068"))]), FLASH + 2, 0)


def test_a_valid_table_starting_inside_the_unaligned_reset_table_is_dropped():
    fw = Firmware(0x08000064, 0x400)
    handler = fw.stub(0x300) | 1
    entries = [0x20001000] + [handler] * 6 + [0x20000800] + [handler] * 24
    for slot in (15, 16, 17, 20):  # the inner table's reserved entries hold 0, so it is valid on its own
        entries[slot] = 0
    fw.table(0, entries)
    inner = table_at(fw.image(), 0x08000080)[0]
    assert inner is not None and inner.status == APPLY
    search = find_tables(fw.image())
    assert [t.address for t in search.tables] == [0x08000064] and search.rejected == 1


# --------------------------------------------------------------------------- bounded work, reserved words, base checks


def table_regions(regions=3, per_region=40, stride=0x100000):
    """Regions full of back-to-back 128-byte tables (16 system entries, 16 interrupts) with their code after them."""
    found = []
    addresses = []
    for index in range(regions):
        fw = Firmware(FLASH + index * stride, 0x2000)
        code = per_region * 128
        for number in range(per_region):
            addresses.append(standard_table(fw, number * 128, code + number * 52, irqs=16).address)
        found.append(Region(fw.base, fw.bytes()))
    return Image(found), addresses


def counting(monkeypatch, name, calls, ticks=None):
    """Wrap ``vectors.<name>`` so each call is recorded (with the ticks seen so far, when ``ticks`` is given)."""
    real = getattr(vectors, name)

    def wrapper(*args, **kwargs):
        calls.append(len(ticks) if ticks is not None else 1)
        return real(*args, **kwargs)

    monkeypatch.setattr(vectors, name, wrapper)


def test_tables_past_the_limit_are_never_built(monkeypatch):
    image, addresses = table_regions()
    fits, builds = [], []
    counting(monkeypatch, "_fit", fits)
    counting(monkeypatch, "_build", builds)
    search = find_tables(image)
    assert [t.address for t in search.tables] == addresses[:vectors.MAX_TABLES]
    assert all(t.status == APPLY for t in search.tables) and search.primary.address == FLASH
    assert search.warnings == (f"more than {vectors.MAX_TABLES} vector tables were found; only the first "
                               f"{vectors.MAX_TABLES} are used.",)
    # the reset table's load address check, then one judgement per scan table up to the first one past the limit
    assert len(builds) == vectors.MAX_TABLES and len(fits) <= vectors.MAX_BASES + 1 + vectors.MAX_TABLES


def test_candidates_are_capped_across_regions(monkeypatch):
    image, addresses = table_regions()
    monkeypatch.setattr(vectors, "MAX_CANDIDATES", 50)
    fits = []
    counting(monkeypatch, "_fit", fits)
    search = find_tables(image)
    assert [t.address for t in search.tables] == addresses[:50]
    assert search.warnings == (f"more than 50 positions pass the vector table checks; the image from "
                               f"{addresses[50]:#x} on was not scanned for vector tables.",)
    assert len(fits) <= vectors.MAX_BASES + 1 + 50


def test_every_judged_table_polls_for_cancellation(monkeypatch):
    image, _addresses = table_regions(regions=2, per_region=20)
    ticks, fits, builds = [], [], []
    counting(monkeypatch, "_fit", fits, ticks)
    counting(monkeypatch, "_build", builds, ticks)
    search = find_tables(image, tick=lambda: ticks.append(1))
    assert len(search.tables) == 40 and len(builds) == 40
    judged = fits[-39:]  # after the reset table: one judgement per scan table, each after its own poll
    assert all(later > earlier for earlier, later in zip(judged, judged[1:])) and judged[0] > builds[0]
    without_reset = Image([Region(FLASH - 0x80, b"\xff" * 0x80 + bytes(image.regions[0].data))])
    ticks.clear()
    search = find_tables(without_reset, tick=lambda: ticks.append(1))
    assert len(search.tables) == 20 and search.primary.address == FLASH
    assert len(ticks) >= 2 * 20  # the search for the deciding table and the judging loop poll on every candidate


def test_odd_vendor_words_in_reserved_entries_never_shorten_the_table():
    tables = {}
    for image_type in (0x4, 0x5):  # an NXP image type in entry 9; 0x5 is odd like a handler address
        fw = Firmware(0x0, 0x4000)
        table = standard_table(fw, 0, irqs=8)
        fw.word(4 * 9, image_type)
        fw.put(table.targets[1], words(0x00000101))  # Reset_Handler starts with LSLS r1, r0, #4; MOVS r0, r0
        tables[image_type] = find_tables(fw.image()).primary
    for found in tables.values():
        assert found.status == APPLY and len(found.entries) == 24 and found.irq_count == 8
    assert tables[0x5].stop_reason == tables[0x4].stop_reason
    assert vectors._trim((0x20001000, 0x41, 0x43, 0x45, 0, 0, 0, 0, 0, 0x5) + (0x47,) * 6, 0, 0) == \
        (0x20001000, 0x41, 0x43, 0x45, 0, 0, 0, 0, 0, 0x5) + (0x47,) * 6


def test_base_checks_of_other_tables_count_at_the_current_load_address():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=4, base=0x08010000)
    standard_table(fw, 0x8000, irqs=20, base=0x08010000)
    search = find_tables(fw.image())
    deciding, other = search.tables
    assert (deciding.status, other.status) == (BASE_MISMATCH, BASE_MISMATCH)
    for table in (deciding, other):
        check = table.base_check
        assert check.current_base == FLASH and check.suggested_base == 0x08010000
        assert check.in_image == 0 and check.ratio == 0.0 and check.total > 0
    assert other.base_check.total == 30 and other.base_check.evidence > 0  # the evidence is the suggested address's
    far = Firmware(FLASH, 0x400)
    far.table(0, [0x20001000] + [0x00000101] * 15)
    shifted, _reason = table_at(far.image(), FLASH, delta=-FLASH)
    assert shifted.base_check.in_image == 0 and shifted.base_check.total == 11


def test_scan_and_judging_caps_are_flagged(monkeypatch):
    image, addresses = table_regions()
    assert len(addresses) > vectors.MAX_TABLES and find_tables(image).truncated  # the judging cap
    monkeypatch.setattr(vectors, "MAX_CANDIDATES", 50)
    assert find_tables(image).truncated
    monkeypatch.setattr(vectors, "MAX_CANDIDATES", 4096)
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2)
    standard_table(fw, 0x8000, irqs=2)
    assert not find_tables(fw.image()).truncated
    monkeypatch.setattr(vectors, "MAX_TABLES", 1)
    assert find_tables(fw.image()).truncated
    monkeypatch.setattr(vectors, "MAX_TABLES", 64)
    survivors = Firmware(FLASH, 0x2000)
    for offset in range(0, 0x2000, 0x80):
        survivors.put(offset, words(0x20001000, 0x08000001))
    monkeypatch.setattr(vectors, "MAX_SURVIVORS", 3)
    assert find_tables(survivors.image()).truncated
