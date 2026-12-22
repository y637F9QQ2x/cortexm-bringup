from __future__ import annotations

import pytest

from cortexm_bringup.core import svd
from cortexm_bringup.core.errors import AnalysisCancelled, LimitError, ParseError
from cortexm_bringup.core.svd import parse_bool, parse_number, parse_svd

from fwgen import svd_xml

IRQS = (("WWDG", 0, "Window watchdog"), ("USART1", 37, "USART1 global interrupt"), ("EXTI15_10", "0x28", "lines"))


def test_a_valid_device():
    info = parse_svd(svd_xml("CM4", IRQS, device="STM32F4X"))
    assert info.device_name == "STM32F4X" and info.cpu_name == "CM4" and info.profile_hint == "armv7-m"
    assert info.interrupts == ((0, "WWDG", "Window watchdog", "USART1"), (37, "USART1", "USART1 global interrupt",
                                                                          "USART1"), (40, "EXTI15_10", "lines", "USART1"))
    assert (info.nvic_prio_bits, info.vtor_present, info.mpu_present, info.fpu_present) == (4, True, True, True)
    assert info.irq_count == 41 and info.warnings == () and info.num_interrupts is None


@pytest.mark.parametrize("cpu, profile", [("CM0PLUS", "armv6-m"), ("CM7", "armv7-m"), ("CM23", "armv8-m.base"),
                                          ("CM33", "armv8-m.main"), ("CM85", "armv8-m.main"),
                                          ("CM52", "armv8-m.main"), ("SMC1", "armv8-m.main")])
def test_cpu_to_profile(cpu, profile):
    assert parse_svd(svd_xml(cpu)).profile_hint == profile


@pytest.mark.parametrize("text, value", [
    ("0x10", 16), ("0X1f", 31), ("#101", 5), ("+12", 12), ("4k", 4096), ("1M", 1 << 20), ("2g", 2 << 30),
    ("1t", 1 << 40), (" 7 ", 7), ("", None), ("0x", None), ("12a", None), ("#2", None), ("1" * 35, None),
    (None, None), ("-1", None), ("k", None),
])
def test_scaled_non_negative_integers(text, value):
    assert parse_number(text) == value


def test_booleans():
    assert [parse_bool(t) for t in ("true", "1", "FALSE", "0", "yes", None)] == [True, True, False, False, None, None]


def test_duplicates_and_out_of_range_values():
    info = parse_svd(svd_xml("CM4", (("TIM1", 25, "a"), ("TIM10", 25, "b"), ("TIM1", 25, "c"), ("BAD", 496, ""),
                                     ("NOVALUE", "x1", ""), ("", 3, "unnamed"), ("I2C-1 EV", 4, " multi\n line  "))))
    assert info.interrupts[0] == (3, "IRQ3", "unnamed", "USART1")
    assert info.interrupts[1] == (4, "I2C_1_EV", "multi line", "USART1")
    assert info.interrupts[2] == (25, "TIM1", "a (also TIM10)", "USART1")
    assert any("BAD has the value 496" in w for w in info.warnings)
    assert any("NOVALUE has no valid <value>" in w for w in info.warnings)


def test_cpu_details_and_missing_cpu():
    info = parse_svd(svd_xml("CM33", (), num_interrupts=90, cpu_extra="<sauNumRegions>8</sauNumRegions>"))
    assert info.num_interrupts == 90 and info.irq_count == 90 and info.sau_regions == 8
    bad = parse_svd(svd_xml("CM33", (), num_interrupts=600))
    assert bad.num_interrupts is None and any("deviceNumInterrupts" in w for w in bad.warnings)
    none = parse_svd(svd_xml(None, IRQS))
    assert none.profile_hint is None and none.cpu_name == "" and any("no <cpu>" in w for w in none.warnings)
    other = parse_svd(svd_xml("CA9"))
    assert other.profile_hint is None and any("not an M-profile core" in w for w in other.warnings)


@pytest.mark.parametrize("document, message", [
    (b'<?xml version="1.0"?><!DOCTYPE device [<!ENTITY a "x">]><device/>', "DOCTYPE"),
    (b'<?xml version="1.0"?><!DOCTYPE device SYSTEM "http://example.invalid/x.dtd"><device/>', "DOCTYPE"),
    (b"<device><name>&ext;</name></device>", "malformed SVD XML"),
    (b"<device><name>x</device>", "malformed SVD XML"),
    (b"<device><name>x</na", "malformed SVD XML"),
    (b"", "malformed SVD XML"),
    (b"<peripherals/>", "not a CMSIS-SVD file"),
    (b'<?xml version="1.0" encoding="x-unknown-8"?><device/>', "SVD XML"),
])
def test_unsafe_or_broken_documents_are_refused(document, message):
    with pytest.raises(ParseError, match=message):
        parse_svd(document)


def test_utf16_documents_parse():
    info = parse_svd(svd_xml("CM3", IRQS, prolog='<?xml version="1.0" encoding="utf-16"?>', encoding="utf-16"))
    assert info.profile_hint == "armv7-m" and len(info.interrupts) == 3


def test_limits(monkeypatch):
    deep = b"<device>" + b"<a>" * 70 + b"</a>" * 70 + b"</device>"
    with pytest.raises(LimitError, match="deeper than 64"):
        parse_svd(deep)
    monkeypatch.setattr(svd, "MAX_ELEMENTS", 5)
    with pytest.raises(LimitError, match="more than 5 elements"):
        parse_svd(svd_xml("CM4"))
    monkeypatch.setattr(svd, "MAX_ELEMENTS", 4000000)
    monkeypatch.setattr(svd, "MAX_INPUT", 10)
    with pytest.raises(LimitError, match="larger than"):
        parse_svd(svd_xml("CM4"))
    monkeypatch.setattr(svd, "MAX_INPUT", 64 << 20)
    monkeypatch.setattr(svd, "MAX_INTERRUPTS", 2)
    info = parse_svd(svd_xml("CM4", IRQS))
    assert len(info.interrupts) == 2 and any("1 were ignored" in w for w in info.warnings)
    long_text = parse_svd(svd_xml("CM4", (("A", 1, "x" * 5000),)))
    assert len(long_text.interrupts[0][2]) <= 200 and any("cut short" in w for w in long_text.warnings)


def test_chunk_boundaries_split_tags(monkeypatch):
    whole = parse_svd(svd_xml("CM4", IRQS))
    monkeypatch.setattr(svd, "CHUNK", 7)
    assert parse_svd(svd_xml("CM4", IRQS)) == whole
    assert parse_svd(memoryview(svd_xml("CM4", IRQS))) == whole


def test_cancellation_and_argument_errors():
    def cancel():
        raise AnalysisCancelled("stop")

    with pytest.raises(AnalysisCancelled):
        parse_svd(svd_xml("CM4"), cancel)
    with pytest.raises(TypeError):
        parse_svd("<device/>")  # type: ignore[arg-type]


def test_entity_handlers_refuse_as_a_second_line_of_defense():
    # The DOCTYPE handler refuses first, so expat never reaches these; they must still refuse.
    with pytest.raises(ParseError, match="declares an entity"):
        svd._refuse_entity("a", 0, "x", None, None, None, None)
    with pytest.raises(ParseError, match="external entity"):
        svd._refuse_external("a", None, "http://example.invalid/", None)


def test_repeated_interrupt_problems_are_counted_not_listed():
    bad = [(f"NOVALUE{n}", "x", "") for n in range(2000)] + [(f"FAR{n}", 4000, "") for n in range(2000)]
    bad.append(("OK", 5, ""))
    info = parse_svd(svd_xml("CM4", bad))
    assert len(info.warnings) == 2 * svd.MAX_SAMPLES + 2
    assert "2000 interrupts in all have no valid <value> and are ignored" in info.warnings
    assert "2000 interrupts in all have a value outside 0 to 495 and are ignored" in info.warnings
    assert info.interrupts == ((5, "OK", "", "USART1"),)


def test_warnings_are_capped(monkeypatch):
    monkeypatch.setattr(svd, "MAX_SAMPLES", 10000)
    info = parse_svd(svd_xml("CM4", [(f"NOVALUE{n}", "x", "") for n in range(500)]))
    assert len(info.warnings) == svd.MAX_WARNINGS + 1 and info.warnings[-1] == "... and 400 more warnings"


def test_name_and_attribute_floods_are_refused():
    names = b"<device>" + b"".join(b"<e%d/>" % n for n in range(svd.MAX_NAMES + 10)) + b"</device>"
    with pytest.raises(LimitError, match="distinct element and attribute names"):
        parse_svd(names)
    attributes = b"<device " + b" ".join(b'a%d=""' % n for n in range(svd.MAX_NAMES + 10)) + b"/>"
    assert len(attributes) < svd.MAX_RUN
    with pytest.raises(LimitError, match="distinct element and attribute names"):
        parse_svd(attributes)
    one_tag = b"<device " + b" ".join(b'a%d=""' % n for n in range(20000)) + b"/>"
    with pytest.raises(LimitError, match="bytes without a tag"):
        parse_svd(one_tag)


@pytest.mark.parametrize("document", [
    b"<device><name>" + b"x" * (200 << 10) + b"</name></device>",
    b" " * (70 << 10) + b"<device/>",
    b"<device><name>a</name>" + b"<!-- " + b"y" * (100 << 10) + b" -->" + b"</device>",
])
def test_long_runs_without_a_tag_are_refused(document):
    with pytest.raises(LimitError, match="bytes without a tag"):
        parse_svd(document)


def test_a_run_just_under_the_limit_parses():
    text = b"x" * (svd.MAX_RUN - len(b"</name>") - 8)
    info = parse_svd(b"<device><name>" + text + b"</name></device>")
    assert info.device_name.startswith("xxx") and any("cut short" in w for w in info.warnings)


def test_the_parser_interns_nothing(monkeypatch):
    created = []
    real = svd.expat.ParserCreate

    def spy(*args, **kwargs):
        created.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(svd.expat, "ParserCreate", spy)
    parse_svd(svd_xml("CM4"))
    assert created == [{"intern": None}]


def test_text_cut_short_across_chunks_and_elements(monkeypatch):
    monkeypatch.setattr(svd, "CHUNK", 1000)
    document = (b"<device><name>" + b"x" * 6000 + b"</name><description>" + b"y" * 6000 + b"</description>"
                b"<cpu><name>CM4</name></cpu></device>")
    info = parse_svd(document)
    assert info.device_name == "x" * 125 + "..." and info.cpu_name == "CM4"
    assert info.warnings == (f"element text longer than {svd.MAX_TEXT} characters was cut short",)


def test_the_element_cap_fits_real_files_and_no_more():
    # Real SVD files average about 30 bytes per element: the cap covers the 64 MiB input limit, and a flood
    # of tiny elements (4 bytes each) stops at half of it.
    assert svd.MAX_ELEMENTS * 32 >= svd.MAX_INPUT and svd.MAX_ELEMENTS <= svd.MAX_INPUT // 32
    assert svd.MAX_NAMES <= 4096 and svd.CHUNK <= svd.MAX_RUN



def test_newer_cmsis_cpu_names_are_known():
    for cpu in ("CM52", "SMC1", "smc1"):
        info = parse_svd(svd_xml(cpu))
        assert info.profile_hint == "armv8-m.main" and info.warnings == ()
