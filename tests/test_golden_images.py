"""Golden tests on real compiler output (``tests/golden.py``, built from ``tools/golden/firmware.c``).

The images come from clang and lld, not from the test helpers, so these tests
check the plugin against layouts it did not shape: a CMSIS-style vector table
followed by compiled handlers, an application linked behind a bootloader,
vendor words in reserved entries, a TrustZone-M secure image with veneers and
a Cortex-M0+ image.
"""

from __future__ import annotations

import pytest

from cortexm_bringup.core.bringup import BringupOptions, analyze, finish
from cortexm_bringup.core.model import APPLY, BASE_MISMATCH, Image, Profile, Region
from cortexm_bringup.core.vectors import find_tables

from golden import IMAGES

#: name -> (entries of the table, external interrupts, profile from the image alone)
EXPECTED = {
    "m4": (98, 82, "armv7-m"),
    "app_08004000": (98, 82, "armv7-m"),
    "gecko_08004000": (98, 82, "armv7-m"),
    "boot": (32, 16, "armv7-m"),
    "m0": (48, 32, "armv7-m"),
    "secure": (64, 48, "armv8-m.main"),
}


def image_of(name, base=None, pad=0, fill=b"\x00"):
    link, raw, _symbols = IMAGES[name]
    data = raw + fill * max(0, pad - len(raw))
    return Image([Region(link if base is None else base, data)])


def words_of(raw, offset, count):
    return [int.from_bytes(raw[offset + 4 * n:offset + 4 * n + 4], "little") for n in range(count)]


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_image_at_its_load_address(name):
    link, raw, symbols = IMAGES[name]
    entries, irqs, profile = EXPECTED[name]
    plan = analyze(image_of(name))
    (table,) = plan.tables
    assert table.status == APPLY and table.primary and table.address == link == symbols["g_vectors"]
    assert len(table.entries) == entries and table.irq_count == irqs and list(table.entries) == \
        words_of(raw, 0, entries)
    assert table.stop_reason == f"reached handler code at {symbols['Default_Handler']:#x}"
    assert table.base_check.also == () and plan.profile.name == profile
    names = {n.target: n.name for n in plan.names}
    assert names[symbols["Reset_Handler"]] == "Reset_Handler"
    assert names[symbols["Default_Handler"]] == "Default_Handler"
    assert names[symbols["HardFault_Handler"]] == "HardFault_Handler"
    assert names[symbols["SysTick_Handler"]] == "SysTick_Handler"
    usart, tim2 = (37, 28) if irqs > 37 else (12, 9)
    assert names[symbols["USART1_IRQHandler"]] == f"IRQ{usart}_Handler"
    assert names[symbols["TIM2_IRQHandler"]] == f"IRQ{tim2}_Handler"
    assert all(label.address % 2 == 0 for label in plan.functions)
    assert plan.sram is not None and plan.sram.end == table.sp


@pytest.mark.parametrize("name", sorted(EXPECTED))
@pytest.mark.parametrize("shift", [0x80, -0x80, 0x100, -0x100])
def test_each_image_at_a_wrong_load_address(name, shift):
    link, _raw, _symbols = IMAGES[name]
    if link + shift < 0:
        return
    entries, irqs, _profile = EXPECTED[name]
    plan = analyze(image_of(name, link + shift))
    (table,) = plan.tables
    assert table.status == BASE_MISMATCH and table.base_check.suggested_base == link, (name, shift)
    assert len(table.entries) == entries and table.irq_count == irqs
    assert not plan.apply and plan.names == () and plan.functions == ()
    assert f"Reopen the file with the load address {link:#x}" in plan.warnings[-1]


@pytest.mark.parametrize("base", [0, 0x08000000])
@pytest.mark.parametrize("fill", [b"\x00", b"\xff"])
def test_an_application_padded_behind_a_bootloader_slot(base, fill):
    (table,) = analyze(image_of("app_08004000", base, 0x8000, fill)).tables
    assert table.status == BASE_MISMATCH and table.base_check.suggested_base == 0x08004000
    assert table.irq_count == 82


def bootloader_with(name):
    _link, boot, _symbols = IMAGES["boot"]
    _link, app, symbols = IMAGES[name]
    return Image([Region(0x08000000, boot + b"\xff" * (0x4000 - len(boot)) + app)]), symbols


@pytest.mark.parametrize("name", ["app_08004000", "gecko_08004000"])
def test_bootloader_and_application(name):
    image, symbols = bootloader_with(name)
    plan = analyze(image)
    assert [(t.address, t.status, t.irq_count, t.primary) for t in plan.tables] == \
        [(0x08000000, APPLY, 16, True), (0x08004000, APPLY, 82, False)]
    names = {n.target: n.name for n in plan.names}
    assert names[symbols["Reset_Handler"]] == "Reset_Handler_08004000"
    decoded = finish(plan, image)
    assert decoded.tables == ()


def test_the_gecko_application_properties_pointer_stays_data():
    image = image_of("gecko_08004000")
    _link, _raw, symbols = IMAGES["gecko_08004000"]
    plan = analyze(image)
    (table,) = plan.tables
    assert table.entries[13] == symbols["g_app_properties"] and table.irq_count == 82
    assert symbols["g_app_properties"] not in {label.address for label in plan.functions}
    assert all(source != table.address + 4 * 13 for source, _target in plan.layouts[0].refs)


def test_nxp_image_header_words():
    link, raw, _symbols = IMAGES["m4"]
    patched = bytearray(raw)
    patched[0x20:0x28] = len(raw).to_bytes(4, "little") + (4).to_bytes(4, "little")
    (table,) = find_tables(Image([Region(link, bytes(patched))])).tables
    assert table.status == APPLY and table.irq_count == 82


def test_a_stored_copy_of_an_application_is_not_applied():
    _link, boot, _symbols = IMAGES["boot"]
    _link, app, _symbols = IMAGES["app_08004000"]
    image = Image([Region(0x08000000, boot + bytes(0x8000 - len(boot)) + app)])
    plan = analyze(image)
    assert [(t.address, t.status) for t in plan.tables] == [(0x08000000, APPLY), (0x08008000, "CANDIDATE")]
    assert {n.table for n in plan.names} == {0x08000000}
    assert any("candidates found by the scan alone were not applied" in w for w in plan.warnings)


def test_the_secure_image():
    image = image_of("secure")
    _link, _raw, symbols = IMAGES["secure"]
    plan = analyze(image)
    assert plan.profile == Profile(8, True, "evidence")
    veneers = {v.address: v for v in plan.veneers}
    assert veneers[symbols["secure_add_veneer"]].target == symbols["secure_add"]
    assert veneers[symbols["secure_ticks_veneer"]].target == symbols["secure_ticks"]
    names = {n.target: n.name for n in plan.names}
    assert names[symbols["Default_Handler"]] == "Default_Handler"
    labels = {f.address: f.name for f in plan.functions}
    assert labels[symbols["secure_add_veneer"]] == f"sg_veneer_{symbols['secure_add']:08x}"
    assert labels[symbols["secure_add"]] == f"secure_entry_{symbols['secure_add']:08x}"
    assert plan.nsc[0] <= symbols["secure_add_veneer"] < plan.nsc[1]


def test_the_cortex_m0_image():
    plan = analyze(image_of("m0"))
    assert plan.profile.source == "default"
    assert any("also fits ARMv6-M" in note for note in plan.profile_notes)
    names = {n.name for n in plan.names}
    assert not names & {"MemManage_Handler", "BusFault_Handler", "UsageFault_Handler", "DebugMon_Handler"}
    v6 = analyze(image_of("m0"), options=BringupOptions(profile="armv6-m"))
    assert v6.profile.name == "armv6-m" and v6.primary.irq_count == 32 and not v6.profile_notes
