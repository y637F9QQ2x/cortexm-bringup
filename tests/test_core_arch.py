from __future__ import annotations

import pytest

from cortexm_bringup.core import arch
from cortexm_bringup.core.model import Evidence, Profile

V6, V7, V8B, V8M = Profile(6, False), Profile(7, True), Profile(8, False), Profile(8, True)


def test_memory_map_and_alignment():
    assert [arch.region_name(a) for a in (0, 0x20000000, 0x40000000, 0x60000000, 0x80000000, 0xA0000000,
                                          0xC0000000, 0xE000ED08)] == \
        ["Code", "SRAM", "Peripheral", "RAM", "RAM", "Device", "Device", "System"]
    assert arch.region_name(1 << 32) == "outside the 32-bit space"
    assert arch.align_up(0x20001, 0x400) == 0x20400 and arch.align_up(0x400, 0x400) == 0x400


def test_interrupt_caps():
    assert arch.irq_cap(None) == 496
    assert [arch.irq_cap(p) for p in (V6, V7, V8B, V8M)] == [32, 496, 480, 480]


def test_which_slots_each_profile_has():
    assert [s for s in range(16) if arch.slot_valid(s, V6)] == [1, 2, 3, 11, 14, 15]
    assert [s for s in range(16) if arch.slot_valid(s, V8B)] == [1, 2, 3, 11, 14, 15]
    assert [s for s in range(16) if arch.slot_valid(s, V7)] == [1, 2, 3, 4, 5, 6, 11, 12, 14, 15]
    assert [s for s in range(16) if arch.slot_valid(s, V8M)] == [1, 2, 3, 4, 5, 6, 7, 11, 12, 14, 15]
    assert [s for s in range(17) if arch.slot_valid(s, None)] == [1, 2, 3, 4, 5, 6, 7, 11, 12, 14, 15]


def test_slot_and_handler_names():
    assert arch.slot_field(7) == "Reserved7" and arch.slot_field(7, V8M) == "SecureFault"
    assert arch.slot_field(7, V8M, lpc_checksum=True) == "checksum" and arch.slot_field(3) == "HardFault"
    assert arch.handler_name(1) == "Reset_Handler" and arch.handler_name(13) is None
    assert arch.handler_name(16) is None and arch.handler_name(-1) is None
    assert arch.irq_field(5) == "IRQ5" and arch.irq_field(5, "USART1") == "USART1"
    assert arch.irq_handler_name(5) == "IRQ5_Handler" and arch.irq_handler_name(5, "USART1") == "USART1_IRQHandler"


def test_profiles_from_names_and_cpus():
    assert arch.profile_named("armv8-m.main", "setting") == Profile(8, True, "setting")
    with pytest.raises(ValueError):
        arch.profile_named("armv9", "setting")
    assert arch.cpu_profile("CM0+") == arch.cpu_profile("cm0plus") == "armv6-m"
    assert arch.cpu_profile(" CM 33 ") == "armv8-m.main" and arch.cpu_profile("ARMV8MBL") == "armv8-m.base"
    assert arch.cpu_profile("CA5") is None and arch.cpu_profile(None) is None and arch.cpu_profile("") is None


def test_profile_resolution_order():
    v8 = Evidence(("SG veneers",), ())
    main = Evidence((), ("slots",))
    assert arch.resolve_profile("armv6-m", "CM33", v8) == Profile(6, False, "setting")
    assert arch.resolve_profile("auto", "CM33", Evidence()) == Profile(8, True, "SVD")
    assert arch.resolve_profile("auto", "CA5", v8) == Profile(8, False, "evidence")
    assert arch.resolve_profile("auto", None, v8.merged(main)) == Profile(8, True, "evidence")
    assert arch.resolve_profile("auto", None, main) == Profile(7, True, "evidence")
    assert arch.resolve_profile("auto", None, Evidence()) == Profile(7, True, "default")
    assert arch.resolve_profile("bogus", None, Evidence()).source == "default"


def test_profile_conflicts_are_reported():
    v8 = Evidence(("stores to the SAU",), ("slots",))
    notes = arch.profile_notes(Profile(6, False, "setting"), v8, "CM4")
    assert any("SVD <cpu> CM4 implies armv7-m" in n for n in notes)
    assert any("stores to the SAU point at ARMv8-M; armv6-m is used" in n for n in notes)
    assert any("point at a mainline profile" in n for n in notes)
    assert arch.profile_notes(Profile(8, True, "SVD"), v8, "CM33") == ()
    assert "The SVD <cpu> says armv7-m" in arch.profile_notes(Profile(7, True, "SVD"), v8, "CM4")[0]
    assert "not an M-profile core" in arch.profile_notes(Profile(7, True, "default"), Evidence(), "CA9")[0]
    assert arch.profile_notes(Profile(7, True, "default"), v8, None) == ()


def test_mpu_model_and_bitband():
    assert [arch.pmsa(p) for p in (V6, V7, V8B, V8M)] == ["v7", "v7", "v8", "v8"]
    assert [arch.bitband_applies(p) for p in (V6, V7, V8B, V8M)] == [False, True, False, False]


@pytest.mark.parametrize("text, expected", [
    ("USART1", "USART1"), ("I2C-1 event", "I2C_1_event"), ("3DMA", "_3DMA"), ("__x", "__x"),
    ("--x--", "x"), ("", ""), ("!!!", ""), ("café", "caf"), ("a" * 300, "a" * 128), ("A\nB", "A_B"),
])
def test_sanitize_name(text, expected):
    assert arch.sanitize_name(text) == expected


def test_cortex_m7_has_no_bitband_regions():
    assert arch.cpu_key(" cm 7 ") == "CM7" and arch.cpu_key(None) == "" and arch.cpu_key("") == ""
    assert arch.bitband_applies(V7, "CM4") and arch.bitband_applies(V7, None)
    assert not arch.bitband_applies(V7, "CM7") and not arch.bitband_applies(V7, "cm7")
    assert not arch.bitband_applies(V8M, "CM4")
    assert arch.bitband_absent_reason(V7, "cm7") == "the SVD <cpu> CM7 (Cortex-M7) has no bit-band regions"
    assert arch.bitband_absent_reason(V8M, "CM7") == "armv8-m.main has no bit-band regions"
    assert arch.bitband_absent_reason(V6) == "armv6-m has no bit-band regions"


def test_newer_cmsis_cpu_profiles():
    assert arch.cpu_profile("CM52") == arch.cpu_profile("SMC1") == "armv8-m.main"
    assert arch.cpu_profile("CM42") is None
    assert arch.resolve_profile("auto", "SMC1", Evidence()) == Profile(8, True, "SVD")
    assert arch.profile_notes(Profile(8, True, "SVD"), Evidence(), "CM52") == ()
