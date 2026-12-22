from __future__ import annotations

import pytest

from cortexm_bringup.core import programming
from cortexm_bringup.core.model import Profile, StoreEvent
from cortexm_bringup.core.programming import (bank_of, decode, mair_attribute, size_text, store_evidence,
                                              v7_attributes)

from fwgen import PMSAV7_PROBE, SCS, SCS_NS, event, sequence

V6, V7, V8B, V8M = Profile(6, False), Profile(7, True), Profile(8, False), Profile(8, True)
RNR, RBAR, RASR, CTRL = SCS + 0xD98, SCS + 0xD9C, SCS + 0xDA0, SCS + 0xD94
RLAR = RASR
MAIR0, MAIR1 = SCS + 0xDC0, SCS + 0xDC4
SAU_CTRL, SAU_TYPE, SAU_RNR, SAU_RBAR, SAU_RLAR = (SCS + o for o in (0xDD0, 0xDD4, 0xDD8, 0xDDC, 0xDE0))


def test_the_pmsav7_probe_sequence():
    decoded = decode(sequence(PMSAV7_PROBE), V7)
    flash, sram = decoded.mpu
    assert (flash.number, flash.base, flash.limit, flash.enabled, flash.xn) == (0, 0x08000000, 0x0803FFFF, True, False)
    assert flash.ap == "full access (read/write)" and flash.attrs == "Strongly-ordered" and flash.srd == 0
    assert (sram.number, sram.base, sram.limit, sram.enabled, sram.xn) == (1, 0x20000000, 0x2001FFFF, True, True)
    assert flash.layout == "PMSAv7" and flash.issues == () and flash.bank == "S"
    (ctrl,) = decoded.mpu_ctrl
    assert ctrl.value == 5 and ctrl.text == "ENABLE, PRIVDEFENA" and decoded.events == 7 and not decoded.unresolved
    notes = [n.line for n in decoded.notes]
    assert "[cortexm] MPU.RASR = 0x3000023: region 0 256 KiB, full access (read/write), XN off, enabled" in notes
    assert any(line.startswith("[cortexm] MPU region 1: 0x20000000 to 0x2001ffff (128 KiB)") for line in notes)


def test_rbar_valid_bit_and_v7_aliases():
    decoded = decode(sequence([(RBAR, 0x08000012), (RASR, 0x0300001F), (RNR, 5), (SCS + 0xDA4, 0x20000000),
                               (SCS + 0xDA8, 0x13000011), (SCS + 0xDAC, 0x40000016), (SCS + 0xDB0, 0x00000001)]), V7)
    assert [(r.number, r.base, r.limit) for r in decoded.mpu] == \
        [(2, 0x08000000, 0x0800FFFF), (5, 0x20000000, 0x200001FF), (6, 0x40000000, None)]
    assert decoded.mpu[2].issues == ("SIZE 0 is below 4 (UNPREDICTABLE)",)


def test_out_of_order_and_repeated_programming():
    decoded = decode(sequence([(RNR, 3), (RASR, 0x0300001F), (RBAR, 0x10000000), (RASR, 0)]), V7)
    first, second = decoded.mpu
    assert (first.number, first.base, first.limit, first.enabled) == (3, 0x10000000, 0x1000FFFF, True)
    assert (second.base, second.enabled) == (0x10000000, False)


def test_unknown_values_and_region_numbers_are_unresolved():
    decoded = decode(sequence([(RASR, 0x0300001F), (RNR, None), (RBAR, 0x20000000), (RNR, 1), (RBAR, None),
                               (RASR, 0x0300001F), (RNR, 0x102), (RASR, None)]), V7)
    reasons = [(u.register, u.reason) for u in decoded.unresolved]
    assert reasons[0] == ("MPU.RASR", "the region number (RNR) is not known here")
    assert ("MPU.RNR", "the region number is not a constant") in reasons
    assert ("MPU.RBAR", "the base address (and VALID/REGION) is not a constant") in reasons
    assert ("MPU.RASR", "region 2 attributes are not a constant") in reasons
    (region,) = decoded.mpu
    assert (region.number, region.base, region.limit, region.enabled, region.ap) == (2, None, None, None, "unresolved")
    assert "the base address is not written in this function" in region.issues


def test_region_issues():
    decoded = decode(sequence([(RNR, 0), (RBAR, 0x08001000), (RASR, 0x0300001F), (RNR, 1), (RBAR, 0x08000000)]), V7)
    misaligned, base_only = decoded.mpu
    assert misaligned.base == 0x08000000 and misaligned.limit == 0x0800FFFF
    assert misaligned.issues == ("base 0x8001000 is not aligned to the 64 KiB size; the MPU uses 0x8000000",)
    assert base_only.issues == ("MPU_RASR is not written in this function",) and base_only.attrs == "unresolved"


def test_state_resets_per_function():
    first = [StoreEvent(0x100, 0x110, RNR, 4, 4)]
    second = [StoreEvent(0x200, 0x210, RASR, 4, 0x0300001F)]
    decoded = decode(first + second, V7)
    assert decoded.mpu == () and decoded.unresolved[0].function == 0x200


@pytest.mark.parametrize("tex, c, b, s, text", [
    (0, 0, 0, 0, "Strongly-ordered"), (0, 0, 1, 1, "Device, shareable"),
    (0, 1, 0, 1, "Normal, write-through, no write allocate, shareable"),
    (0, 1, 1, 0, "Normal, write-back, no write allocate"), (1, 0, 0, 0, "Normal, non-cacheable"),
    (1, 0, 1, 0, "reserved (TEX 001, C 0, B 1)"), (1, 1, 0, 0, "implementation defined"),
    (1, 1, 1, 0, "Normal, write-back, write and read allocate"), (2, 0, 0, 0, "Device, non-shareable"),
    (3, 1, 1, 0, "reserved (TEX 011, C 1, B 1)"),
    (5, 1, 0, 1, "Normal, outer write-back, write and read allocate, inner write-through, no write allocate, shareable"),
])
def test_v7_memory_attributes(tex, c, b, s, text):
    assert v7_attributes(tex, c, b, s) == text


@pytest.mark.parametrize("attr, text", [
    (0x00, "Device-nGnRnE"), (0x04, "Device-nGnRE"), (0x08, "Device-nGRE"), (0x0C, "Device-GRE"),
    (0x01, "Device, UNPREDICTABLE encoding 0x01"), (0x40, "UNPREDICTABLE encoding 0x40"),
    (0x44, "Normal, non-cacheable"), (0xFF, "Normal, write-back, read and write allocate"),
    (0xBB, "Normal, write-through, read and write allocate"),
    (0x4F, "Normal, outer non-cacheable, inner write-back, read and write allocate"),
    (0x12, "Normal, outer write-through transient, write allocate, inner write-through transient, read allocate"),
    (0x75, "Normal, outer write-back transient, read and write allocate, inner write-back transient, write allocate"),
])
def test_mair_attributes(attr, text):
    if attr == 0x12:
        assert mair_attribute(attr) == "Normal, outer write-through transient, write allocate, inner write-through " \
                                       "transient, read allocate"
    else:
        assert mair_attribute(attr) == text


def test_pmsav8_regions_aliases_and_mair():
    writes = [(MAIR0, 0x0044FF04), (RNR, 4), (RBAR, 0x08000003), (RLAR, 0x0803FFE3), (SCS + 0xDA4, 0x20000000),
              (SCS + 0xDA8, 0x2001FFE5), (SCS + 0xDAC, 0x40000001), (SCS + 0xDB0, 0x400FFFE1),
              (SCS + 0xDB4, 0x60000000), (SCS + 0xDB8, 0x5FFFFFF9), (CTRL, 1)]
    decoded = decode(sequence(writes), V8M)
    assert [(r.number, r.base, r.limit) for r in decoded.mpu] == [
        (4, 0x08000000, 0x0803FFFF), (5, 0x20000000, 0x2001FFFF), (6, 0x40000000, 0x400FFFFF),
        (7, 0x60000000, 0x5FFFFFFF)]
    flash, sram, device, broken = decoded.mpu
    assert flash.ap == "read/write, any privilege, non-shareable" and flash.xn is True and flash.layout == "PMSAv8"
    assert flash.attrs == "AttrIndx 1: Normal, write-back, read and write allocate"
    assert sram.attrs == "AttrIndx 2: Normal, non-cacheable" and device.attrs == "AttrIndx 0: Device-nGnRE"
    assert broken.attrs.endswith(", PXN") and "is below base" in broken.issues[0]
    (mair,) = decoded.mair
    assert mair.index == 0 and mair.attrs[1] == "Attr1 Normal, write-back, read and write allocate"


def test_pmsav8_attributes_without_and_with_a_global_mair():
    lone = decode(sequence([(RNR, 0), (RBAR, 0x0), (RLAR, 0xFFE3)]), V8M)
    assert lone.mpu[0].attrs == "AttrIndx 1 (MAIR0 not resolved)"
    elsewhere = sequence([(MAIR1, 0x000000FF)], function=0x100) + sequence([(RNR, 0), (RBAR, 0), (RLAR, 0xFFE9)])
    assert decode(elsewhere, V8M).mpu[0].attrs == "AttrIndx 4: Normal, write-back, read and write allocate"
    conflicting = sequence([(MAIR1, 0xFF)], function=0x100) + sequence([(MAIR1, 0x44)], function=0x200) + \
        sequence([(RNR, 0), (RBAR, 0), (RLAR, 0xFFE9)])
    assert decode(conflicting, V8M).mpu[0].attrs == "AttrIndx 4 (MAIR1 not resolved)"
    unknown = decode(sequence([(MAIR0, None), (RNR, 0), (RBAR, None), (RLAR, None)]), V8M)
    assert [u.reason for u in unknown.unresolved] == ["the attributes are not a constant",
                                                      "region 0 base address is not a constant",
                                                      "region 0 attributes are not a constant"]
    assert unknown.mpu[0].ap == "unresolved" and unknown.mpu[0].attrs == "unresolved"


def test_non_secure_bank_and_baseline_aliases():
    decoded = decode(sequence([(SCS_NS + 0xD98, 2), (SCS_NS + 0xD9C, 0x30000000), (SCS_NS + 0xDA0, 0x3000FFE1)]), V8B)
    (region,) = decoded.mpu
    assert region.bank == "NS" and region.number == 2 and region.limit == 0x3000FFFF
    assert "MPU (NS) region 2" in decoded.notes[-1].line


def test_sau_programming():
    writes = [(SAU_RNR, 0), (SAU_RBAR, 0x10000000), (SAU_RLAR, 0x1000FFE3), (SAU_RNR, 1), (SAU_RLAR, 0x2003FFE1),
              (SAU_RBAR, 0x20000000), (SAU_CTRL, 1), (SAU_TYPE, 8)]
    decoded = decode(sequence(writes), V8M)
    nsc, ns = decoded.sau
    assert (nsc.number, nsc.base, nsc.limit, nsc.nsc, nsc.enabled) == (0, 0x10000000, 0x1000FFFF, True, True)
    assert (ns.number, ns.base, ns.limit, ns.nsc) == (1, 0x20000000, 0x2003FFFF, False)
    assert decoded.sau_ctrl[0].text == "ENABLE" and decoded.other_writes == 1
    assert any("SAU.TYPE is read-only" in n.line for n in decoded.notes)
    assert any("SAU region 0: 0x10000000 to 0x1000ffff (64 KiB), non-secure callable, enabled" in n.line
               for n in decoded.notes)


def test_sau_edge_cases():
    decoded = decode(sequence([(SCS_NS + 0xDD0, 1), (SAU_RLAR, 0x1F), (SAU_RNR, 0), (SAU_RLAR, None),
                               (SAU_RBAR, 0x20000000), (SAU_RNR, 1), (SAU_RBAR, 0x30000000), (SAU_RLAR, 0x2000001F),
                               (SAU_CTRL, None)]), V8M)
    reasons = [u.reason for u in decoded.unresolved]
    assert reasons[:3] == ["the SAU has no non-secure alias (writes are ignored)",
                           "the region number (RNR) is not known here", "SAU region 0 limit is not a constant"]
    assert reasons[-1] == "the value is not a constant" and decoded.sau_ctrl[0].text == "unresolved (not a constant)"
    first, second = decoded.sau
    assert (first.base, first.limit, first.nsc) == (0x20000000, None, None)
    assert "limit 0x2000001f is below base 0x30000000" in second.issues[0]
    only_base = decode(sequence([(SAU_RNR, 3), (SAU_RBAR, 0x100)]), V8M).sau[0]
    assert only_base.issues == ("SAU_RLAR is not written in this function",)
    only_limit = decode(sequence([(SAU_RNR, 3), (SAU_RLAR, 0x101)]), V8M).sau[0]
    assert only_limit.issues == ("SAU_RBAR is not written in this function",) and only_limit.enabled is True
    assert decode(sequence([(SAU_RNR, 1)], width=1), V8M).unresolved == ()
    assert "2-byte store" in decode(sequence([(SAU_RBAR, 1)], width=2), V8M).unresolved[0].reason


def test_vtor_writes():
    decoded = decode([event(SCS + 0xD08, 0x08008000), event(SCS + 0xD08, 0x08008040),
                      event(SCS_NS + 0xD08, None), event(SCS + 0xD08, 0x8000, width=2)], V8M)
    assert [(w.bank, w.value, w.note) for w in decoded.vtor] == [
        ("S", 0x08008000, ""), ("S", 0x08008040, "reserved low bits 0x40 are ignored"), ("NS", None, ""),
        ("S", 0x8000, "2-byte store")]


def test_other_writes_partial_writes_and_read_only_registers():
    decoded = decode(sequence([(SCS + 0x100, 1), (SCS + 0xD88, 0xF00000), (SCS + 0x10, None), (SCS + 0xD90, 0),
                               (SCS + 0xD9E, 5), (0x40000000, 1)]), V7)
    assert decoded.other_writes == 4 and decoded.events == 6
    lines = [n.line for n in decoded.notes]
    assert "[cortexm] NVIC.ISER[0] = 0x1" in lines and "[cortexm] SCB.CPACR = 0xf00000" in lines
    assert "[cortexm] MPU.TYPE is read-only; the write has no effect" in lines
    assert decoded.unresolved[0].reason == "a 4-byte store into the middle of a register is not decoded"
    narrow = decode(sequence([(RBAR, 1), (RNR, 2)], width=1), V7)
    assert narrow.unresolved[0].reason == "a 1-byte store is not decoded" and len(narrow.unresolved) == 1
    assert decode(sequence([(SCS + 0x100, 1)], width=8), V7).notes == ()


def test_caps(monkeypatch):
    monkeypatch.setattr(programming, "MAX_EVENTS", 3)
    decoded = decode(sequence(PMSAV7_PROBE), V7)
    assert decoded.events == 3 and "more than 3 register writes" in decoded.warnings[0]
    monkeypatch.setattr(programming, "MAX_EVENTS", 200000)
    monkeypatch.setattr(programming, "MAX_REGIONS", 1)
    decoded = decode(sequence(PMSAV7_PROBE), V7)
    assert len(decoded.mpu) == 1 and "more than 1 MPU region records" in decoded.warnings[0]
    monkeypatch.setattr(programming, "MAX_REGIONS", 0)
    assert decode(sequence([(SAU_RNR, 0), (SAU_RBAR, 0)]), V8M).sau == ()


def test_store_evidence_and_banks():
    assert store_evidence(sequence(PMSAV7_PROBE)).v8 == ()
    evidence = store_evidence(sequence([(SAU_CTRL, 1), (MAIR0, 0), (SCS_NS + 0xD08, 0), (0x20000000, 1)]))
    assert evidence.v8 == ("stores to the SAU", "stores to MPU_MAIR0/MAIR1",
                           "stores to the non-secure alias of the System Control Space")
    assert bank_of(SCS + 0xD08) == ("S", 0xD08) and bank_of(SCS_NS) == ("NS", 0) and bank_of(SCS + 0x1000) is None


def test_ticks_and_sizes(monkeypatch):
    monkeypatch.setattr(programming, "TICK_EVERY", 1)
    ticks = []
    events = [StoreEvent(f, f + 2, RNR, 4, 0) for f in range(0x100, 0x110, 4)]
    decode(events, V7, lambda: ticks.append(1))
    assert len(ticks) == 4
    assert [size_text(n) for n in (32, 1024, 3 << 20, 1 << 30, 1 << 32, 1000)] == \
        ["32 bytes", "1 KiB", "3 MiB", "1 GiB", "4 GiB", "1000 bytes"]


def branchy(writes):
    """Stores ``(address, value, path_break)`` of one function, as the adapter lists them."""
    return [StoreEvent(0x08000400, 0x08000410 + 2 * index, address, 4, value, path_break)
            for index, (address, value, path_break) in enumerate(writes)]


def test_region_numbers_do_not_cross_a_join_of_paths():
    # if (x) MPU->RNR = 1; else MPU->RNR = 2; MPU->RBAR = A; MPU->RASR = Y;
    events = branchy([(RNR, 1, False), (RNR, 2, True), (RBAR, 0x08000000, True), (RASR, 0x0302002F, False)])
    decoded = decode(events, V7)
    assert decoded.mpu == ()
    assert [u.reason for u in decoded.unresolved] == ["the region number (RNR) is not known here"] * 2
    straight = decode(branchy([(RNR, 1, False), (RNR, 2, False), (RBAR, 0x08000000, False),
                               (RASR, 0x0302002F, False)]), V7)
    assert [(r.number, r.base) for r in straight.mpu] == [(2, 0x08000000)]


def test_pending_fields_are_emitted_at_a_join_and_not_combined_across_it():
    events = branchy([(RNR, 3, False), (RBAR, 0x20000000, False), (RNR, 3, True), (RASR, 0x13000021, False)])
    first, second = decode(events, V7).mpu
    assert (first.number, first.base, first.attrs) == (3, 0x20000000, "unresolved")
    assert first.issues == ("MPU_RASR is not written in this function",)
    assert (second.number, second.base) == (3, None)
    assert second.issues == ("the base address is not written on the path to this write",)


def test_sau_and_mair_state_do_not_cross_a_join_either():
    sau = decode(branchy([(SAU_RNR, 0, False), (SAU_RBAR, 0x10007E00, False), (SAU_RLAR, 0x10007FE3, True)]), V8M)
    assert [r.issues for r in sau.sau] == [("SAU_RLAR is not written in this function",)]
    assert [u.reason for u in sau.unresolved] == ["the region number (RNR) is not known here"]
    v8 = decode(branchy([(MAIR0, 0x44, False), (MAIR0, 0x00, False), (RNR, 0, True), (RBAR, 0x08000000, False),
                         (RLAR, 0x0803FFE1, False)]), V8M)
    assert v8.mpu[0].attrs == "AttrIndx 0 (MAIR0 not resolved)"


def test_assumed_profiles_mark_pmsav7_records():
    decoded = decode(sequence(PMSAV7_PROBE), V7, assumed=True)
    assert all("decoded with the PMSAv7 layout of the assumed ARMv7-M profile; set the profile for an ARMv8-M image"
               in region.issues for region in decoded.mpu)
    assert all(not region.issues for region in decode(sequence(PMSAV7_PROBE), V7).mpu)


@pytest.mark.parametrize("profile", [V6, V7])
def test_mair_writes_under_pmsav7_are_writes_to_absent_registers(profile):
    decoded = decode(sequence([(MAIR0, 0x44), (MAIR1, 0xFF), (SCS + 0xDBC, 1)]), profile)
    reasons = [u.reason for u in decoded.unresolved]
    assert reasons[:2] == [f"no {profile.name} MPU register is at this address (MPU_MAIR0/1 exist on ARMv8-M only); "
                           "the write is not decoded"] * 2
    assert reasons[2] == f"no {profile.name} MPU register is at this address (a reserved address); the write is not decoded"
    assert not any("middle of a register" in r for r in reasons) and decoded.mair == () and decoded.mpu == ()
    assert decode(sequence([(SCS + 0xDC1, 1)]), profile).unresolved[0].reason == \
        "a 4-byte store into the middle of a register is not decoded"


@pytest.mark.parametrize("profile", [V6, V8B])
def test_alias_registers_are_absent_without_the_main_extension(profile):
    writes = [(RNR, 4), (RBAR, 0x08000000), (RASR, 0x0300001F if profile.version == 7 else 0x0803FFE1),
              (SCS + 0xDA4, 0x20000000), (SCS + 0xDA8, 0x2001FFE1), (SCS + 0xDB4, 0x60000000)]
    decoded = decode(sequence(writes), profile)
    assert [r.number for r in decoded.mpu] == [4]
    reasons = [u.reason for u in decoded.unresolved]
    assert reasons == [f"no {profile.name} MPU register is at this address (the MPU region alias registers need the "
                       "Main Extension); the write is not decoded"] * 3
    assert decode(sequence([(RNR, 4), (SCS + 0xDA8, 1)], width=1), profile).unresolved[0].reason == reasons[0]


def test_alias_registers_are_still_decoded_on_mainline_profiles():
    v7 = decode(sequence([(RNR, 5), (SCS + 0xDA4, 0x20000000), (SCS + 0xDA8, 0x13000011)]), V7)
    assert [(r.number, r.base) for r in v7.mpu] == [(5, 0x20000000)] and v7.unresolved == ()
    v8 = decode(sequence([(MAIR0, 0x44), (RNR, 4), (SCS + 0xDA4, 0x20000000), (SCS + 0xDA8, 0x2001FFE1)]), V8M)
    assert [(r.number, r.base) for r in v8.mpu] == [(5, 0x20000000)] and v8.unresolved == () and len(v8.mair) == 1


def test_region_caps_are_flagged(monkeypatch):
    assert not decode(sequence(PMSAV7_PROBE), V7).mpu_truncated
    monkeypatch.setattr(programming, "MAX_REGIONS", 1)
    capped = decode(sequence(PMSAV7_PROBE), V7)
    assert capped.mpu_truncated and not capped.sau_truncated and len(capped.mpu) == 1
    exact = decode(sequence([(SAU_RNR, 0), (SAU_RBAR, 0)]), V8M)
    assert not exact.sau_truncated and len(exact.sau) == 1
    monkeypatch.setattr(programming, "MAX_REGIONS", 0)
    assert decode(sequence([(SAU_RNR, 0), (SAU_RBAR, 0)]), V8M).sau_truncated
    ns = decode(sequence([(SCS_NS + 0xD98, 0), (SCS_NS + 0xD9C, 0)]), V8M)
    assert ns.mpu_truncated and ns.mpu == ()
