from __future__ import annotations

import dataclasses
import json

from cortexm_bringup.core import programming, report, vectors, veneers
from cortexm_bringup.core.arch import MAX_IRQS
from cortexm_bringup.core.bringup import BringupOptions, analyze, finish, not_decoded
from cortexm_bringup.core.model import APPLY, CANDIDATE, Image, Region, Unresolved
from cortexm_bringup.core.report import (COMMENT_PREFIX, comment_line, markdown, md_escape, merge_comment,
                                         metadata_summary, plain, plaintext, strip_comment)
from cortexm_bringup.core.svd import parse_svd
from cortexm_bringup.core.vectors import MAX_TABLES

from fwgen import (FLASH, PMSAV7_PROBE, SCS, Firmware, back_to_back_tables, basic_image, event, sequence,
                   standard_table, svd_xml)


def full_run():
    fw = Firmware(0x10000000, 0x8000)
    table = standard_table(fw, 0, irqs=4, sp=0x30008000)
    fw.veneer(0x7E00, table.targets[16])
    fw.put(0x7E40, b"\x7f\xe9\x7f\xe9\x70\x47\x00\xbf")
    fw.word(4 * 2, 0x1FFF0001)
    image = fw.image()
    plan = analyze(image, parse_svd(svd_xml("CM33", (("TIMER0", 0, "timer"), ("BAD", 999, "")))))
    events = sequence([(SCS + 0xD08, 0x10000000), (SCS + 0xD98, 0), (SCS + 0xD9C, 0x10000000),
                       (SCS + 0xDA0, 0x1007FFE1), (SCS + 0xDC0, 0x44), (SCS + 0xD94, 5), (SCS + 0xDD8, 0),
                       (SCS + 0xDDC, 0x10007E00), (SCS + 0xDE0, 0x10007FE3), (SCS + 0xDD0, 1), (SCS + 0xD98, None)])
    decoded = finish(plan, image, events, [(0x10000400, 0x10000410, 0x22000000)])
    return plan, decoded, table.targets[16]


def test_markdown_sections():
    plan, decoded, entry = full_run()
    text = markdown(plan, decoded, "Cortex-M Bring-up: fw.bin", "fw.bin", [("Functions created", "9")], ["a note"])
    for heading in ("## Summary", "## Changes to the view", "## Vector tables", "## Handlers",
                    "## Handler targets without a function", "## Base check", "## SRAM", "## Core peripherals",
                    "## Memory segments", "## VTOR writes", "## MPU", "## SAU", "## SG veneers", "## Bit-band",
                    "## Unresolved register writes", "## Warnings"):
        assert heading in text, heading
    assert "Profile: armv8\\-m.main (from the SVD <cpu>)" not in text  # escaped
    assert "Profile: armv8-m.main (from the SVD \\<cpu\\>)." in text and "\\- a note" not in text
    assert "- a note" in text and f"| 0x10007e00 | {entry:#x} | veneer | yes |" in text
    assert "outside the image (Code space)" in text and "MPU\\_MAIR0 (S)" in text
    assert "The veneers lie in 0x10007e00 to 0x10007e1f" in text and "1 accesses were not decoded" in text


def test_plaintext_and_summary_variants():
    plan, decoded, _entry = full_run()
    text = plaintext(plan, decoded, "Title", "fw.bin")
    assert text.startswith("Title\n=====\nFile: fw.bin\n") and "Summary:" in text and "SAU:" in text
    assert "Register writes decoded: 11 stores; 1 VTOR writes, 1 MPU and 1 SAU region records, 1 unresolved." in text
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image())
    quiet = not_decoded(plan)
    text = plaintext(plan, quiet, "T")
    assert "Register writes were not decoded." in text and "VTOR writes:" not in text
    bitband = finish(plan, fw.image(), (), [(1, 2, 0x22000004)])
    assert "Bit-band accesses annotated: 1." in plaintext(plan, bitband, "T")
    empty = analyze(Firmware(FLASH, 0x400).image())
    text = plaintext(empty, not_decoded(empty), "T")
    assert "No vector table was found." in text and "Base check:" not in text and "None." in text


def test_mismatch_and_rejected_tables_are_explained():
    fw = Firmware(0, 0x4000)
    standard_table(fw, 0, irqs=4, base=FLASH)
    plan = analyze(fw.image())
    text = plaintext(plan, not_decoded(plan), "T")
    assert "reopen the file with the load address 0x8000000" in text and "any multiple of 0x80 from" in text
    assert "Not inferred: no applied vector table" not in text and "Nothing was applied." in text
    bad = Firmware(FLASH, 0x400)
    bad.table(0, [0x20001000, 0x101, 0x7FFF0001, 0x101] + [0] * 12)
    plan = analyze(bad.image())
    assert "they fit no load address, so the table was not used" in plaintext(plan, not_decoded(plan), "T")


def test_row_caps_and_escaping(monkeypatch):
    monkeypatch.setattr(report, "MAX_ROWS", 2)
    fw, _table = basic_image(irqs=6, unique_irqs=range(6))
    plan = analyze(fw.image())
    decoded = dataclasses.replace(not_decoded(plan), unresolved=(Unresolved(1, 2, "X|Y", "a *b* `c`\n"),))
    text = markdown(plan, decoded, "T|itle")
    assert "and 14 more rows" in text and "# T\\|itle" in text and "X\\|Y" in text and "a \\*b\\* \\`c\\`\\x0a" in text
    assert "and 14 more rows" in plaintext(plan, decoded, "T")
    assert md_escape("#<>_[]\x7f") == "\\#\\<\\>\\_\\[\\]\\x7f"


def test_comment_helpers():
    assert plain("a\nb\x01") == "a\\x0ab\\x01" and plain("x" * 20, 10) == "x" * 10 + "..."
    assert comment_line("hello") == f"{COMMENT_PREFIX} hello" and comment_line(f"{COMMENT_PREFIX} x") == "[cortexm] x"
    assert strip_comment(None) == "" and strip_comment("mine\n[cortexm] old") == "mine"
    assert merge_comment("mine\n[cortexm] old", ["[cortexm] new", "new", "[cortexm] new"]) == "mine\n[cortexm] new"
    assert merge_comment("", ["a"]) == "[cortexm] a" and merge_comment("[cortexm] only", []) == ""


def test_metadata_summary_round_trips_through_json():
    plan, decoded, entry = full_run()
    summary = metadata_summary(plan, decoded)
    assert json.loads(json.dumps(summary)) == summary
    assert summary["format"] == "cortexm-bringup" and summary["version"] == 1 and summary["profile"] == "armv8-m.main"
    assert summary["tables"][0]["primary"] and summary["veneers"] == [[0x10007E00, entry]]
    assert "sram" not in summary or summary["sram"][0] < summary["sram"][1]
    assert summary["nsc"] == [0x10007E00, 0x10007E20] and summary["handlers"][0]["name"] == "Reset_Handler"
    assert summary["decoded"] and summary["mpu_regions"] == 1 and summary["sau_regions"] == 1
    fw = Firmware(0, 0x4000)
    standard_table(fw, 0, irqs=4, base=FLASH)
    mismatch = analyze(fw.image())
    stored = metadata_summary(mismatch, not_decoded(mismatch))
    assert stored["tables"][0]["suggested_base"] == FLASH and not stored["applied"] and "nsc" not in stored
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image())
    assert metadata_summary(plan, finish(plan, fw.image(), [event(SCS + 0xD08, None)]))["sram"] == \
        [0x20000000, 0x20020000]
    assert len(sequence(PMSAV7_PROBE)) == 7


#: Handler targets of one full table of back_to_back_tables: 10 system entries and every interrupt.
FULL_TABLE_NAMES = 10 + MAX_IRQS


def test_metadata_summary_keeps_every_handler_name_of_the_largest_plan():
    fw = back_to_back_tables(MAX_TABLES, MAX_IRQS)
    plan = analyze(fw.image(), options=BringupOptions(map_core_peripherals=False))
    assert len(plan.tables) == MAX_TABLES and all(t.status == APPLY for t in plan.tables)
    assert len(plan.names) == MAX_TABLES * FULL_TABLE_NAMES > 4096  # far more than the old cap of 4096
    handlers = metadata_summary(plan, not_decoded(plan))["handlers"]
    assert len(handlers) == len(plan.names)
    assert handlers == [{"address": n.target, "name": n.name} for n in plan.names]
    assert len(plan.names) <= report.MAX_HANDLERS


def test_metadata_summary_keeps_the_names_of_tables_found_through_vtor_too():
    half = MAX_TABLES // 2
    # tables with their stack in external RAM are only candidates for the scan; VTOR writes apply them in pass 2
    fw = back_to_back_tables(MAX_TABLES, MAX_IRQS, [0x20001000] * half + [0x60001000] * half)
    image = fw.image()
    plan = analyze(image, options=BringupOptions(map_core_peripherals=False))
    assert [t.status for t in plan.tables] == [APPLY] * half + [CANDIDATE] * half
    size = 4 * (16 + MAX_IRQS)
    writes = [event(SCS + 0xD08, FLASH + size * index, site=FLASH + 0x10 + 2 * index)
              for index in range(half, MAX_TABLES)]
    decoded = finish(plan, image, writes)
    assert len(decoded.tables) == half and all(t.status == APPLY for t in decoded.tables)
    names = tuple(plan.names) + tuple(decoded.names)
    assert len(names) == MAX_TABLES * FULL_TABLE_NAMES
    handlers = metadata_summary(plan, decoded)["handlers"]
    assert handlers == [{"address": n.target, "name": n.name} for n in names]
    assert len({entry["address"] for entry in handlers}) == len(handlers)


def test_section_lines_are_capped_like_rows(monkeypatch):
    monkeypatch.setattr(report, "MAX_ROWS", 3)
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image())
    writes = []
    for index in range(10):  # MPU_CTRL, MAIR0 and SAU_CTRL writes each give one text line
        writes += [(SCS + 0xD94, index), (SCS + 0xDC0, index), (SCS + 0xDD0, index)]
    decoded = finish(plan, fw.image(), sequence(writes))
    decoded = dataclasses.replace(decoded, warnings=tuple(f"warning {n}" for n in range(10)))
    text = markdown(plan, decoded, "T")
    mpu = text.split("## MPU\n", 1)[1].split("\n## ", 1)[0]
    assert mpu.count("\n- ") == 4 and "- and 17 more lines" in mpu
    warnings = text.split("## Warnings\n", 1)[1]
    assert warnings.count("\n- ") == 4 and "- and 7 more lines" in warnings
    plain_text = plaintext(plan, decoded, "T")
    assert "  and 17 more lines" in plain_text and "  and 7 more lines" in plain_text


def test_huge_inputs_give_a_bounded_report():
    fw, _table = basic_image(irqs=2)
    plan = analyze(fw.image())
    writes = []
    for index in range(20000):
        writes += [(SCS + 0xD94, index), (SCS + 0xDC0, index), (SCS + 0xDD0, index)]
    decoded = finish(plan, fw.image(), sequence(writes))
    text = markdown(plan, decoded, "T")
    assert len(text.splitlines()) < 12 * report.MAX_ROWS and len(text) < 4 << 20


def test_candidates_and_ambiguous_load_addresses_are_explained():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2, code=0x100)
    standard_table(fw, 0xA000, irqs=2, sp=0x10008000)
    plan = analyze(fw.image())
    text = plaintext(plan, not_decoded(plan), "T")
    assert "Vector tables: 1 applied, 0 for another load address, 1 candidates not applied" in text
    assert "found by the scan alone and not applied (a candidate)." in text
    shifted = Firmware(FLASH, 0x4000)
    standard_table(shifted, 0, irqs=40, code=0x200)
    moved = analyze(Image([Region(FLASH - 0x80, shifted.bytes())]))
    text = plaintext(moved, not_decoded(moved), "T")
    assert "they fit the load address 0x8000000 (at the load address 0x8000000, " in text
    ambiguous = Firmware(FLASH, 0x1000)
    entries = [0x20001000] + [0] * 15
    for slot in (1, 2, 3, 11, 14, 15):
        entries[slot] = (FLASH + 0x200 + 4 * slot) | 1
    ambiguous.table(0, entries)
    for offset in (0x200, 0x280):
        for slot in range(16):
            ambiguous.stub(offset + 4 * slot)
    plan = analyze(ambiguous.image())
    assert "It fits 0x7ffff80 exactly as well; check the load address." in plaintext(plan, not_decoded(plan), "T")


def test_metadata_holds_no_negative_integers():
    plan, decoded, _entry = full_run()

    def walk(value):
        if isinstance(value, dict):
            return all(walk(item) for item in value.values())
        if isinstance(value, list):
            return all(walk(item) for item in value)
        return not (isinstance(value, int) and not isinstance(value, bool) and value < 0)

    assert walk(metadata_summary(plan, decoded))


def test_uncapped_counts_are_exact_and_flagged_as_complete():
    plan, decoded, _entry = full_run()
    summary_lines = plaintext(plan, decoded, "T").split("Summary:", 1)[1].split("\n\n", 1)[0]
    assert "at least" not in summary_lines and "SG veneers: 1; other SG instructions: 1." in summary_lines
    summary = metadata_summary(plan, decoded)
    assert not (summary["tables_truncated"] or summary["veneers_truncated"] or summary["mpu_regions_truncated"]
                or summary["sau_regions_truncated"])
    assert (summary["table_count"], summary["veneer_count"], summary["vtor_count"]) == (1, 1, 1)


def test_counts_after_a_region_or_sg_cap_print_at_least(monkeypatch):
    monkeypatch.setattr(programming, "MAX_REGIONS", 0)
    monkeypatch.setattr(veneers, "MAX_HITS", 1)
    plan, decoded, _entry = full_run()
    assert plan.veneers_truncated and decoded.mpu_truncated and decoded.sau_truncated
    text = plaintext(plan, decoded, "T")
    assert "SG veneers: at least 1; other SG instructions: at least 0." in text
    assert "at least 0 MPU and at least 0 SAU region records" in text
    summary = metadata_summary(plan, decoded)
    assert summary["veneers_truncated"] and summary["mpu_regions_truncated"] and summary["sau_regions_truncated"]
    assert summary["mpu_regions"] == 0 and summary["sau_regions"] == 0
    assert "at least 0 MPU" in markdown(plan, decoded, "T")


def test_counts_after_the_table_cap_print_at_least(monkeypatch):
    monkeypatch.setattr(vectors, "MAX_TABLES", 1)
    plan = analyze(back_to_back_tables(3, 16).image(), options=BringupOptions(map_core_peripherals=False))
    assert plan.tables_truncated and len(plan.tables) == 1
    text = plaintext(plan, not_decoded(plan), "T")
    assert "Vector tables: at least 1 applied, at least 0 for another load address" in text
    assert "; at least 0 other candidates rejected." in text
    assert metadata_summary(plan, not_decoded(plan))["tables_truncated"]
    monkeypatch.setattr(vectors, "MAX_CANDIDATES", 0)
    scanned = analyze(back_to_back_tables(3, 16).image(), options=BringupOptions(map_core_peripherals=False))
    assert scanned.tables_truncated and scanned.tables == ()
    assert "No vector table was found (part of the image was not scanned)." in \
        plaintext(scanned, not_decoded(scanned), "T")


def test_metadata_lists_cut_at_max_rows_keep_their_full_counts(monkeypatch):
    monkeypatch.setattr(report, "MAX_ROWS", 1)
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2, code=0x100)
    standard_table(fw, 0xA000, irqs=2, sp=0x10008000)  # a candidate: two tables in all
    stubs = [fw.base + 0x8000 + 0x10 * n for n in range(3)]
    for n, target in enumerate(stubs):
        fw.stub(target - fw.base)
        fw.veneer(0x9000 + 0x20 * n, target)
    image = fw.image()
    plan = analyze(image)
    writes = [event(SCS + 0xD08, None, site=FLASH + 0x10 + 2 * n) for n in range(4)]
    summary = metadata_summary(plan, finish(plan, image, writes))
    assert len(summary["tables"]) == 1 and summary["table_count"] == 2
    assert len(summary["veneers"]) == 1 and summary["veneer_count"] == 3
    assert len(summary["vtor"]) == 1 and summary["vtor_count"] == 4
    assert not summary["tables_truncated"] and not summary["veneers_truncated"]


def test_a_candidate_applied_by_vtor_is_listed_and_counted_once():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2, code=0x100)
    other = standard_table(fw, 0xA000, irqs=2, sp=0x10008000)
    image = fw.image()
    plan = analyze(image)
    assert [t.status for t in plan.tables] == [APPLY, CANDIDATE]
    decoded = finish(plan, image, [event(SCS + 0xD08, other.address)])
    text = plaintext(plan, decoded, "T")
    assert "Vector tables: 2 applied, 0 for another load address; primary table at" in text
    assert "candidates not applied" not in text.split("Vector tables:", 1)[1].split("\n", 1)[0]
    tables = metadata_summary(plan, decoded)["tables"]
    assert [(t["address"], t["status"]) for t in tables] == [(FLASH, APPLY), (other.address, APPLY)]
    rows = markdown(plan, decoded, "T").split("## Vector tables\n", 1)[1].split("\n## ", 1)[0]
    assert rows.count(f"| {other.address:#x} |") == 1


def test_bitband_report_names_the_cortex_m7():
    fw, _table = basic_image(irqs=2)
    image = fw.image()
    refs = [(1, 2, 0x22000004)]
    cm7 = analyze(image, parse_svd(svd_xml("CM7")))
    decoded = finish(cm7, image, (), refs)
    text = plaintext(cm7, decoded, "T")
    assert ("Bit-band: 1 accesses to the alias windows were not decoded (the SVD <cpu> CM7 (Cortex-M7) has no "
            "bit-band regions).") in text
    assert "1 accesses were not decoded: the SVD <cpu> CM7 (Cortex-M7) has no bit-band regions." in text
    assert "1 accesses were not decoded: the SVD \\<cpu\\> CM7 (Cortex-M7)" in markdown(cm7, decoded, "T")
    v8 = dataclasses.replace(analyze(image), setting="armv8-m.main")
    text = plaintext(v8, finish(v8, image, (), refs), "T")
    assert "(armv8-m.main has no bit-band regions)" in text and "1 accesses were not decoded on armv8-m.main." in text
