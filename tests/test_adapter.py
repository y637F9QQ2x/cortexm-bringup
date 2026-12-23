from __future__ import annotations

import os
import random
import time

import binaryninja as bn
import pytest

from cortexm_bringup import bn_adapter as adapter
from cortexm_bringup.core import report
from cortexm_bringup.core.arch import MAX_IRQS
from cortexm_bringup.core.bringup import analyze, finish
from cortexm_bringup.core.errors import AnalysisCancelled
from cortexm_bringup.core.model import Existing, Image
from cortexm_bringup.core.report import metadata_summary
from cortexm_bringup.core.svd import parse_svd
from cortexm_bringup.core.vectors import MAX_TABLES

from fwgen import FLASH, SCS, SCS_NS, Firmware, basic_image, sequence, standard_table, svd_xml
from views import mapped_view


def plan_for(view, svd=None):
    image, _warnings = adapter.image_from_view(view)
    return image, analyze(image, svd, existing=adapter.existing_state(view))


def test_logging_and_ui_helpers(monkeypatch):
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", adapter.LOGGER_NAME)
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: 1 / 0)
    assert adapter.ui_enabled() is False
    monkeypatch.delattr(bn, "core_ui_enabled")
    assert adapter.ui_enabled() is False
    adapter.show_message("T", "x", error=True)
    adapter.show_message("T", "y", warning=True)
    adapter.show_message("T", "z")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                          bn.MessageBoxIcon.InformationIcon]
    view = bn.BinaryView(b"\x00" * 4)
    adapter.show_report(view, "T", "md", "plain")
    adapter.show_report(None, "T2", "md", "plain")
    assert bn.REPORTS[0][0] is view and bn.REPORTS[1][0] is None


def test_view_problems():
    fw, _table = basic_image(irqs=2)
    assert adapter.view_problem(mapped_view(fw, "thumb2")) is None
    assert adapter.view_problem(mapped_view(fw, "armv7")) is None
    assert "big-endian" in adapter.view_problem(mapped_view(fw, "thumb2eb"))
    assert "its architecture is x86_64" in adapter.view_problem(mapped_view(fw, "x86_64"))

    class Raw:
        arch = None

    assert "no architecture (a Raw view)" in adapter.view_problem(Raw())

    class Odd:
        arch = bn.Architecture["thumb2"]

        @property
        def endianness(self):
            raise RuntimeError("no")

    assert "big-endian" in adapter.view_problem(Odd())


def test_image_from_view_reads_file_backed_segments(monkeypatch):
    flags = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable
    view = bn.BinaryView(b"\x01" * 0x300, start=0x1000, segments=[
        bn.Segment(0x1000, 0x200, flags), bn.Segment(0x1200, 0x1000, flags, data_length=0x100),
        bn.Segment(0x1100, 0x40, flags), bn.Segment(0x3000, 0x10, 0), bn.Segment(0x4000, 0)])
    image, warnings = adapter.image_from_view(view)
    assert [(r.start, len(r.data)) for r in image.regions] == [(0x1000, 0x200), (0x1200, 0x100)]
    assert [(s.start, s.end, s.file_backed) for s in image.segments] == [
        (0x1000, 0x1200, True), (0x1100, 0x1140, True), (0x1200, 0x2200, True), (0x3000, 0x3010, True)]
    assert warnings == ("the segment at 0x1100 overlaps the one before it; it is not searched",)
    _image, warnings = adapter.image_from_view(view, max_bytes=0x280)
    assert any("the segment at 0x1200 is not searched" in w for w in warnings)
    assert (0x1200, 0x100) in view.reads


def test_existing_state_finds_names_and_user_types(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, 0xE000ED00, "SCB"))
    view.add_user_segment(0xE000E000, 0x1000, 0, 0, bn.SegmentFlag.SegmentReadable)
    view.define_user_type("SCB_Type", bn.Type.int(4))
    view.define_user_data_var(0xE000ED04, bn.Type.int(4, False))
    view.data_vars[0xE000ED08] = bn.DataVariable(0xE000ED08, bn.Type.int(4), auto_discovered=True)
    existing = adapter.existing_state(view)
    assert existing == Existing(((0xE000ED00, "SCB"),), ((0xE000ED04, "uint32_t"),))
    with pytest.raises(AnalysisCancelled):
        adapter.existing_state(view, lambda: True)

    def broken(addr, namespace=None):
        if addr == 0xE000E000:
            raise RuntimeError("odd")
        return None

    monkeypatch.setattr(view, "get_symbol_at", broken)
    assert adapter.existing_state(view).symbols == ()
    assert any("could not inspect 0xe000e000" in t for _l, t, _g in bn.LOG)


def test_read_svd(tmp_path, monkeypatch):
    path = tmp_path / "dev.svd"
    path.write_bytes(svd_xml("CM4"))
    data, problem = adapter.read_svd(str(path))
    assert data == svd_xml("CM4") and problem is None
    missing = adapter.read_svd(str(tmp_path / "missing.svd"))
    assert missing[0] is None and "could not be read" in missing[1]
    assert "could not be read" in adapter.read_svd(str(tmp_path))[1]  # a directory
    monkeypatch.setattr(adapter, "MAX_SVD_BYTES", 10)
    assert "larger than" in adapter.read_svd(str(path))[1]

    class Growing:
        def __init__(self, *args):
            pass

        def stat(self):
            return type("S", (), {"st_size": 1})()

    monkeypatch.setattr(adapter.pathlib, "Path", Growing)
    assert "larger than" in adapter.read_svd(str(path))[1]


def test_pass1_applies_everything_in_one_undo_group():
    fw, table = basic_image(irqs=4)
    view = mapped_view(fw)
    image, plan = plan_for(view)
    summary = adapter.apply_pass1(view, plan)
    assert view.undo_groups == 1 and summary.errors == 0 and summary.functions == len(plan.functions)
    segments = {s.start: s for s in view.segments}
    for start in (0xE0000000, 0xE000E000, 0x20000000):
        assert segments[start].readable and segments[start].writable and not segments[start].executable
        assert segments[start].data_length == 0
    assert view.sections["cortexm.scs"].semantics == bn.SectionSemantics.ReadWriteDataSectionSemantics
    assert set(view.sections) == {"cortexm.ppb", "cortexm.scs", "cortexm.sram"}
    thumb = bn.Architecture["thumb2"].standalone_platform
    reset = view.get_function_at(table.targets[1], thumb)
    assert reset is not None and reset.name == "Reset_Handler" and table.targets[1] % 2 == 0
    scb = view.user_types["cortexm_SCB"]
    assert scb.width == 0x90 and (8, "VTOR") in [(o, n) for o, n, _t in scb.members]
    nvic = view.user_types["cortexm_NVIC"]
    assert [(o, n, str(t)) for o, n, t in nvic.members if n == "IPR"] == [(0x300, "IPR", "uint8_t[0x1f0]")]
    assert str(view.get_data_var_at(0xE000ED00).type) == "struct cortexm_SCB"
    assert view.get_symbol_at(0xE000ED00).name == "SCB" and view.get_symbol_at(FLASH).name == "__vector_table"
    vectors = view.user_types["cortexm_vectors_08000000"]
    assert [n for _o, n, _t in vectors.members][:4] == ["initial_sp", "Reset", "NMI", "HardFault"]
    assert (FLASH + 4, table.targets[1]) in view.data_refs
    assert view.get_comment_at(FLASH).startswith("[cortexm] primary vector table")
    assert view.get_comment_at(table.targets[1]).startswith("[cortexm] Reset_Handler: handler of vector table")
    assert summary.rows()[0] == ("Segments added", "3")


def test_user_names_and_existing_blocks_are_kept():
    fw, table = basic_image(irqs=2)
    view = mapped_view(fw)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, table.targets[1], "my_reset"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, FLASH, "g_pfnVectors"))
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[2], "sub_8000058"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0xE000ED00, "SCB"))
    view.set_comment_at(FLASH, "my note\n[cortexm] stale")
    _image, plan = plan_for(view)
    assert "SCB" in {s for s, _r in plan.skipped_blocks}
    summary = adapter.apply_pass1(view, plan)
    assert view.get_symbol_at(table.targets[1]).name == "my_reset" and summary.names_kept >= 2
    assert view.get_symbol_at(FLASH).name == "g_pfnVectors" and view.get_data_var_at(FLASH) is not None
    assert view.get_symbol_at(table.targets[2]).name == "NMI_Handler"
    assert view.get_data_var_at(0xE000ED00) is None
    assert view.get_comment_at(FLASH).startswith("my note\n[cortexm] primary vector table")
    assert "stale" not in view.get_comment_at(FLASH)


def test_rerun_is_idempotent_and_updates_its_own_names():
    fw, table = basic_image(irqs=4, unique_irqs=(0, 1))
    view = mapped_view(fw)
    image, plan = plan_for(view)
    adapter.apply_pass1(view, plan)
    adapter.store_state(view, metadata_summary(plan, finish(plan, image)))
    segments, comments, types = len(view.segments), dict(view.comments), dict(view.user_types)
    _image, again = plan_for(view)
    assert again.pages == () and ("cortexm.scs", "already mapped at 0xe000e000-0xe000f000") in again.skipped_pages
    assert again.skipped_blocks == ()
    summary = adapter.apply_pass1(view, again, ours=adapter.previous_names(view))
    assert len(view.segments) == segments and summary.segments == 0 and summary.comments == 0
    assert view.comments == comments and set(view.user_types) == set(types) and summary.names == 0
    svd = parse_svd(svd_xml("CM4", (("USART1", 0, "u"),), num_interrupts=4))
    _image, renamed = plan_for(view, svd)
    adapter.apply_pass1(view, renamed, ours=adapter.previous_names(view))
    assert view.get_symbol_at(table.targets[16]).name == "USART1_IRQHandler"
    assert view.get_symbol_at(table.targets[1]).name == "Reset_Handler"
    assert view.get_comment_at(table.targets[16]).count("[cortexm]") == 1


def test_cancelling_reverts_the_group(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    _image, plan = plan_for(view)
    before = view.functions  # the Mapped view's entry function
    monkeypatch.setattr(adapter, "EDIT_POLL", 1)
    summary = adapter.apply_pass1(view, plan, cancelled=lambda: True)
    assert summary.cancelled and summary.reverted and view.reverted == 1
    assert len(view.segments) == 1 and view.functions == before and view.comments == {}
    assert any("every change of this step was undone" in t for _l, t, _g in bn.LOG)


def test_undo_fallback_without_transactions(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    _image, plan = plan_for(view)
    view.undoable_transaction = None
    monkeypatch.setattr(adapter, "EDIT_POLL", 1)
    summary = adapter.apply_pass1(view, plan, cancelled=lambda: True)
    assert summary.reverted and view.reverted == 1
    view.revert_undo_actions = None
    summary = adapter.apply_pass1(view, plan, cancelled=lambda: True)
    assert summary.cancelled and not summary.reverted
    assert any("changes made so far are kept" in t for _l, t, _g in bn.LOG)
    adapter.apply_pass1(view, plan)
    assert view.undo_groups >= 2


def test_thumb_platform_fallbacks(monkeypatch):
    fw, table = basic_image(irqs=2)
    view = mapped_view(fw, "armv7")
    view.platform = None
    _image, plan = plan_for(view)
    adapter.apply_pass1(view, plan)
    thumb = bn.Architecture["thumb2"].standalone_platform
    assert view.get_function_at(table.targets[1], thumb) is not None
    other = mapped_view(fw, "armv7")

    def failing(addr):
        raise RuntimeError("no platform")

    monkeypatch.setattr(other.platform, "get_associated_platform_by_address", failing)
    monkeypatch.setattr(bn, "Architecture", None)
    summary = adapter.apply_pass1(other, plan)
    assert summary.errors >= 1 and any("no thumb2 platform" in t for _l, t, _g in bn.LOG)


def test_edit_failures_are_counted_not_raised(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    _image, plan = plan_for(view)
    monkeypatch.setattr(bn.StructureBuilder, "create", classmethod(lambda cls, **kw: 1 / 0))
    monkeypatch.setattr(view, "add_user_data_ref", lambda a, b: 1 / 0)
    monkeypatch.setattr(view, "add_user_section", lambda *a: 1 / 0)
    monkeypatch.setattr(view, "set_comment_at", lambda a, c: 1 / 0)
    monkeypatch.setattr(view, "create_user_function", lambda a, p=None: 1 / 0)
    monkeypatch.setattr(view, "define_user_symbol", lambda s: 1 / 0)
    summary = adapter.apply_pass1(view, plan)
    assert summary.errors > adapter.MAX_LOGGED_ERRORS and view.user_types == {}
    warnings = [t for level, t, _g in bn.LOG if level == "warn"]
    assert len(warnings) == adapter.MAX_LOGGED_ERRORS + 1 and "more errors follow" in warnings[-1]


def test_user_typed_data_is_kept_and_segments_are_not_duplicated(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    _image, plan = plan_for(view)
    view.add_user_segment(0xE000E000, 0x1000, 0, 0, bn.SegmentFlag.SegmentReadable)
    view.add_user_section("mine", 0xE000E000, 0x10)
    view.define_user_data_var(FLASH, bn.Type.array(bn.Type.int(4), 4))
    summary = adapter.apply_pass1(view, plan)
    assert str(view.get_data_var_at(FLASH).type) == "int32_t[0x4]" and summary.names_kept >= 1
    assert len([s for s in view.segments if s.start == 0xE000E000]) == 1 and "cortexm.scs" not in view.sections
    monkeypatch.setattr(view, "get_data_var_at", lambda a: 1 / 0)
    assert adapter.apply_pass1(view, plan).errors > 0


def thumb_function(view, start):
    return view.add_fake_function(start, bn.Architecture["thumb2"].standalone_platform)


def test_collect_store_events():
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    init = thumb_function(view, FLASH + 0x400)
    init.set_fake_mlil([
        bn.mlil_store(FLASH + 0x402, SCS + 0xD08, 0x08008000),
        bn.mlil_store(FLASH + 0x404, SCS + 0xD00, 0x0, struct_offset=0x9C),
        bn.mlil_store(FLASH + 0x406, SCS + 0xD98, 0x1FF, size=1),
        bn.mlil_store(FLASH + 0x408, SCS + 0xDA0, None),
        bn.mlil_store(FLASH + 0x40A, None, 5),
        bn.mlil_store(FLASH + 0x40C, 0x20000000, 5),
        bn.MediumLevelILInstruction(bn.MediumLevelILOperation.MLIL_NOP, FLASH + 0x40E),
    ])
    other = thumb_function(view, FLASH + 0x500)
    other.set_fake_mlil([bn.mlil_store(FLASH + 0x502, SCS_NS + 0xD08, 0x10000000)])
    empty = thumb_function(view, FLASH + 0x600)
    view.add_code_ref(init, FLASH + 0x402, SCS + 0xD08)
    view.add_code_ref(init, FLASH + 0x404, SCS + 0xD9C)
    view.add_code_ref(other, FLASH + 0x502, SCS_NS + 0xD08)
    view.add_code_ref(empty, FLASH + 0x602, SCS + 0x10)
    view.code_refs.append((bn.ReferenceSource(None, None, 0x1234), SCS + 0x20))
    events, functions, warnings = adapter.collect_store_events(view, lambda: False, lambda text: None)
    assert [(e.function, e.site, e.address, e.width, e.value) for e in events] == [
        (FLASH + 0x400, FLASH + 0x402, SCS + 0xD08, 4, 0x08008000),
        (FLASH + 0x400, FLASH + 0x404, SCS + 0xD9C, 4, 0),
        (FLASH + 0x400, FLASH + 0x406, SCS + 0xD98, 1, 0xFF),
        (FLASH + 0x400, FLASH + 0x408, SCS + 0xDA0, 4, None),
        (FLASH + 0x500, FLASH + 0x502, SCS_NS + 0xD08, 4, 0x10000000)]
    assert functions[FLASH + 0x400] is init and warnings == ()
    with pytest.raises(AnalysisCancelled):
        adapter.collect_store_events(view, lambda: True)


class NoMlil(bn.Function):
    """A function whose MLIL cannot be produced."""

    @property
    def mlil(self):
        raise RuntimeError("no IL")


def test_collect_store_events_tolerates_failures(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    thumb = bn.Architecture["thumb2"].standalone_platform
    view._functions[(FLASH + 0x700, "thumb2")] = NoMlil(view, FLASH + 0x700, thumb)
    events, _functions, warnings = adapter.collect_store_events(view)
    assert events == () and "no MLIL for the function at 0x8000700" in warnings[0]
    for start in (FLASH + 0x800, FLASH + 0x900, FLASH + 0xA00, FLASH + 0xB00):
        view._functions[(start, "thumb2")] = NoMlil(view, start, thumb)
    (warning,) = adapter.collect_store_events(view)[2]
    assert warning.startswith("no MLIL for 5 functions, for example the function at 0x8000700: no IL")
    assert "(also 0x8000800, 0x8000900, 0x8000a00, ...)" in warning
    monkeypatch.setattr(bn.BinaryView, "functions", property(lambda self: 1 / 0))
    assert "could not list the functions" in adapter.collect_store_events(view)[2][0]


def test_store_event_cap(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    function = thumb_function(view, FLASH + 0x400)
    function.set_fake_mlil([bn.mlil_store(FLASH + 0x402 + 2 * i, SCS + 0x100, i) for i in range(10)])
    view.add_code_ref(function, FLASH + 0x402, SCS + 0x100)
    monkeypatch.setattr(adapter, "MAX_EVENTS", 3)
    events, _functions, warnings = adapter.collect_store_events(view)
    assert len(events) == 4 and "more than 3 register writes" in warnings[0]


def test_collect_bitband_refs(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    function = thumb_function(view, FLASH + 0x400)
    function.set_fake_mlil([
        bn.mlil_store(FLASH + 0x402, 0x22000084, 1),
        bn.mlil_store(FLASH + 0x402, 0x22000084, 1),  # the same access twice is listed once
        bn.mlil_if(FLASH + 0x404, bn.mlil_load(FLASH + 0x404, 0x43FFFFFC)),  # a load nested in a condition
        bn.mlil_set_var(FLASH + 0x406, bn.mlil_load(FLASH + 0x406, 0x20000000)),
        bn.mlil_set_var(FLASH + 0x408, bn.mlil_load(FLASH + 0x408, None)),
    ])
    refs, functions = adapter.collect_bitband_refs(view)
    assert refs == ((FLASH + 0x400, FLASH + 0x402, 0x22000084), (FLASH + 0x400, FLASH + 0x404, 0x43FFFFFC))
    assert functions == {FLASH + 0x400: function}
    assert list(view.get_code_refs(0x22000000, 0x2000000)) == []  # unmapped: Binary Ninja records no reference
    with pytest.raises(AnalysisCancelled):
        adapter.collect_bitband_refs(view, lambda: True)
    monkeypatch.setattr(function, "_mlil", None)
    assert adapter.collect_bitband_refs(view)[0] == ()


def test_pass2_comments_tables_and_blocks():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2)
    _image, plan = plan_for(mapped_view(fw))  # pass 1 before the application's table is there
    app = standard_table(fw, 0x8000, irqs=2)
    view = mapped_view(fw)
    image, _plan = plan_for(view)
    adapter.apply_pass1(view, plan)
    init = thumb_function(view, FLASH + 0x400)
    lost = thumb_function(view, FLASH + 0x500)
    events = sequence([(SCS + 0xD08, app.address), (SCS + 0xDC0, 0x44)]) + \
        sequence([(SCS + 0x100, 1)], function=FLASH + 0x500) + sequence([(SCS + 0x104, 1)], function=FLASH + 0x900)
    decoded = finish(plan, image, events)
    summary = adapter.apply_pass2(view, decoded, {FLASH + 0x400: init})
    assert view.undo_groups == 2 and summary.functions == len(decoded.functions) > 0
    assert init.get_comment_at(FLASH + 0x410).startswith("[cortexm] SCB.VTOR = 0x8008000: a vector table at")
    assert lost.get_comment_at(FLASH + 0x510) == "[cortexm] NVIC.ISER[0] = 0x1"
    assert view.get_symbol_at(app.address).name == "__vector_table_08008000" and "cortexm_SAU" in view.user_types
    assert any(s.start == 0xE002E000 for s in view.segments) and summary.errors == 1
    assert any("no function at 0x8000900" in t for _l, t, _g in bn.LOG)


def test_pass2_comment_failures_are_counted(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    image, plan = plan_for(view)
    function = thumb_function(view, FLASH + 0x400)
    monkeypatch.setattr(function, "set_comment_at", lambda a, c: 1 / 0)
    decoded = finish(plan, image, sequence([(SCS + 0x100, 1)]))
    assert adapter.apply_pass2(view, decoded, {FLASH + 0x400: function}).errors == 1
    function.comments[FLASH + 0x410] = "[cortexm] NVIC.ISER[0] = 0x1"
    monkeypatch.undo()
    summary = adapter.apply_pass2(view, decoded, {FLASH + 0x400: function})
    assert summary.comments == 0 and summary.errors == 0


def test_metadata_state():
    view = mapped_view(basic_image(irqs=2)[0])
    assert adapter.stored_state(view) is None and adapter.previous_names(view) == {}
    assert adapter.store_state(view, {"format": "cortexm-bringup", "version": 1,
                                      "handlers": [{"address": 0x100, "name": "Reset_Handler"}, {"address": "x"}, 5]})
    assert adapter.previous_names(view) == {0x100: "Reset_Handler"}
    for value in ({"format": "other", "version": 1}, {"format": "cortexm-bringup", "version": True},
                  {"format": "cortexm-bringup", "version": 2}, [1], {"format": "cortexm-bringup", "version": 1,
                                                                      "handlers": "x"}):
        view.store_metadata(adapter.METADATA_KEY, value)
        assert adapter.previous_names(view) == {}
    assert not adapter.store_state(view, {"bad": None})
    assert adapter.stored_state(object()) is None

    class Broken:
        def query_metadata(self, key):
            raise RuntimeError("no")

    assert adapter.stored_state(Broken()) is None


def test_wait_and_summaries():
    view = mapped_view(basic_image(irqs=2)[0])
    adapter.wait_for_analysis(view)
    assert view.analysis_waits == 1
    first = adapter.ApplySummary(segments=1, errors=1)
    merged = first.add(adapter.ApplySummary(functions=2, cancelled=True, reverted=True))
    assert (merged.segments, merged.functions, merged.errors, merged.cancelled, merged.reverted) == (1, 2, 1, True, True)
    assert dict(merged.rows())["Functions created"] == "2"
    assert Image  # the core image type is what image_from_view returns


def test_veneers_are_labeled_and_their_entries_become_functions():
    fw = Firmware(0x10000000, 0x8000)
    table = standard_table(fw, 0, irqs=2, sp=0x30008000)
    entry = table.targets[16] + 0x100
    fw.stub(entry - fw.base)
    veneer = fw.veneer(0x7E00, entry)
    view = mapped_view(fw)
    _image, plan = plan_for(view)
    adapter.apply_pass1(view, plan)
    thumb = bn.Architecture["thumb2"].standalone_platform
    assert view.get_symbol_at(veneer).name == f"sg_veneer_{entry:08x}" and view.get_function_at(veneer) is None
    assert view.get_function_at(entry, thumb) is not None and view.get_symbol_at(entry).name == f"secure_entry_{entry:08x}"
    assert (veneer + 4, entry) in view.data_refs
    assert view.get_comment_at(veneer) == f"[cortexm] secure gateway veneer: SG, then B.W to the secure entry {entry:#x}"
    assert "sau" not in view.sections and "cortexm.scs_ns" in view.sections and "cortexm_SAU" in view.user_types


# --------------------------------------------------------------------------- MLIL walk: paths, caps, analysis wait


def test_register_writes_carry_path_breaks():
    view = mapped_view(basic_image(irqs=2)[0])
    function = thumb_function(view, FLASH + 0x400)
    # block 0: RNR = 1 / block 1 (from 0 only): RBAR / block 2 (join of 0 and 1): RASR
    function.set_fake_mlil([bn.mlil_store(FLASH + 0x402, SCS + 0xD98, 1),
                            bn.mlil_store(FLASH + 0x404, SCS + 0xD9C, 0x08000000),
                            bn.mlil_store(FLASH + 0x406, SCS + 0xDA0, 0x0302002F)],
                           blocks=[(0, 1), (1, 2), (2, 3)], edges=[(0, 1), (0, 2), (1, 2)])
    events, _functions, _warnings = adapter.collect_store_events(view)
    assert [e.path_break for e in events] == [False, True, True]
    straight = thumb_function(view, FLASH + 0x500)
    straight.set_fake_mlil([bn.mlil_store(FLASH + 0x502, SCS + 0xD98, 1), bn.mlil_set_var(FLASH + 0x504,
                            bn.mlil_value(5)), bn.mlil_store(FLASH + 0x506, SCS + 0xD9C, 0x08000000)],
                           blocks=[(0, 1), (1, 2), (2, 3)], edges=[(0, 1), (1, 2)])
    events, _functions, _warnings = adapter.collect_store_events(view)
    assert [e.path_break for e in events if e.function == FLASH + 0x500] == [False, False]
    # blocks listed out of execution order: 0 -> 2 -> 1, with a store in block 2 that runs before block 1
    reordered = thumb_function(view, FLASH + 0x600)
    reordered.set_fake_mlil([bn.mlil_store(FLASH + 0x602, SCS + 0xD98, 1),
                             bn.mlil_store(FLASH + 0x604, SCS + 0xD9C, 0x08000000),
                             bn.mlil_store(FLASH + 0x606, SCS + 0xD98, 2)],
                            blocks=[(0, 1), (1, 2), (2, 3)], edges=[(0, 2), (2, 1)])
    events, _functions, _warnings = adapter.collect_store_events(view)
    assert [e.path_break for e in events if e.function == FLASH + 0x600] == [False, True, True]


def test_missing_edges_break_every_path(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    function = thumb_function(view, FLASH + 0x400)
    function.set_fake_mlil([bn.mlil_store(FLASH + 0x402, SCS + 0xD98, 1),
                            bn.mlil_store(FLASH + 0x404, SCS + 0xD9C, 0x08000000)],
                           blocks=[(0, 1), (1, 2)], edges=[(0, 1)])
    monkeypatch.setattr(bn.BasicBlock, "outgoing_edges", property(lambda self: 1 / 0))
    events, _functions, warnings = adapter.collect_store_events(view)
    assert [e.path_break for e in events] == [False, True] and warnings == ()


def test_collection_caps(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    for index in range(4):
        function = thumb_function(view, FLASH + 0x400 + 0x100 * index)
        function.set_fake_mlil([bn.mlil_store(FLASH + 0x402 + 0x100 * index + 2 * n, 0x22000000 + 4 * n, 1)
                                for n in range(5)] +
                               [bn.mlil_store(FLASH + 0x480 + 0x100 * index + 2 * n, SCS + 0x100, n)
                                for n in range(5)])
    monkeypatch.setattr(adapter, "MAX_BITBAND_REFS", 3)
    monkeypatch.setattr(adapter, "MAX_EVENTS", 2)
    found = adapter.collect_accesses(view)
    assert len(found.bitband) == 4 and len(found.events) == 3
    assert found.warnings == ("more than 2 register writes; the rest are not read",)
    assert set(found.functions) == {FLASH + 0x400}  # both caps were reached in the first function
    monkeypatch.setattr(adapter, "MAX_FUNCTIONS", 2)
    monkeypatch.setattr(adapter, "MAX_BITBAND_REFS", 1000)
    found = adapter.collect_accesses(view)
    assert found.warnings[0] == "the view has more than 2 functions; only the first 2 are read for register writes"
    nested = mapped_view(basic_image(irqs=2)[0])
    thumb_function(nested, FLASH + 0x400).set_fake_mlil([bn.mlil_if(FLASH + 0x402,
                                                                    bn.mlil_load(FLASH + 0x402, 0x22000004))])
    assert adapter.collect_accesses(nested).bitband == ((FLASH + 0x400, FLASH + 0x402, 0x22000004),)
    monkeypatch.setattr(adapter, "MAX_NODES", 1)
    assert adapter.collect_accesses(nested).bitband == ()  # only the statement itself was looked at
    monkeypatch.setattr(adapter, "MAX_NODES", 4096)
    monkeypatch.setattr(adapter, "MAX_DEPTH", 1)
    assert adapter.collect_accesses(nested).bitband == ()  # the load is two levels below the condition


def test_progress_while_reading_register_writes(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    for index in range(5):
        thumb_function(view, FLASH + 0x400 + 0x10 * index)
    monkeypatch.setattr(adapter, "FUNCTION_POLL", 2)
    said = []
    adapter.collect_accesses(view, lambda: False, said.append)
    assert said == ["Reading register writes (2/6 functions)", "Reading register writes (4/6 functions)"]


def test_waiting_for_analysis_polls_and_can_be_cancelled(monkeypatch):
    monkeypatch.setattr(adapter, "ANALYSIS_POLL", 0)
    view = mapped_view(basic_image(irqs=2)[0])
    view.analysis_states = [bn.AnalysisState.DisassembleState, bn.AnalysisState.AnalyzeState]
    said = []
    assert adapter.wait_for_analysis(view, lambda: False, said.append) is True
    assert said == ["Waiting for analysis (Disassemble)", "Waiting for analysis (Analyzing (1/2))"]
    view.analysis_states = [bn.AnalysisState.AnalyzeState] * 50
    polls = []

    def cancel_on_third():
        polls.append(1)
        return len(polls) >= 3

    assert adapter.wait_for_analysis(view, cancel_on_third) is False and len(polls) == 3
    view.analysis_states = [bn.AnalysisState.HoldState]
    monkeypatch.setattr(adapter, "IDLE_GRACE", 0)
    assert adapter.wait_for_analysis(view) is True
    monkeypatch.setattr(bn.BinaryView, "analysis_progress", property(lambda self: 1 / 0))
    assert adapter.wait_for_analysis(view) is True


def test_an_idle_state_right_after_the_request_is_trusted_only_after_a_grace_period(monkeypatch):
    monkeypatch.setattr(adapter, "ANALYSIS_POLL", 0)
    monkeypatch.setattr(adapter, "IDLE_GRACE", 0.05)
    view = mapped_view(basic_image(irqs=2)[0])
    view.analysis_hook = lambda bv: setattr(bv, "analysis_states", [bn.AnalysisState.IdleState] * 3)
    # Deliberately wall-clock: a lower bound on the same monotonic clock the adapter waits on, so load can
    # only lengthen it (CPU time would not advance while the adapter sleeps).
    started = time.monotonic()
    assert adapter.wait_for_analysis(view) is True
    if os.environ.get("CORTEXM_BRINGUP_PERF"):
        assert time.monotonic() - started >= 0.05


def test_analysis_code_on_tables_and_wrong_instruction_sets_is_removed():
    fw, table = basic_image(irqs=2)
    view = mapped_view(fw, "armv7")  # analysis made an ARM function at the load address (the entry point)
    arm = bn.Architecture["armv7"].standalone_platform
    view.add_fake_function(table.targets[1], arm)  # and an ARM-mode function at a Thumb handler
    mine = view.create_user_function(table.targets[2], arm)  # a function the user made is kept
    _image, plan = plan_for(view)
    summary = adapter.apply_pass1(view, plan)
    assert summary.functions_removed == 2 and dict(summary.rows())[
        "Functions removed (code found on a vector table, or in the wrong instruction set)"] == "2"
    assert view.get_functions_at(FLASH) == [] and view.get_function_at(table.targets[1], arm) is None
    assert view.get_function_at(table.targets[2], arm) is mine
    assert ("remove_function", FLASH) in view.mutations


def test_function_removal_failures_are_counted(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    _image, plan = plan_for(view)
    monkeypatch.setattr(view, "remove_user_function", lambda function: 1 / 0)
    summary = adapter.apply_pass1(view, plan)
    assert summary.errors == 1 and any("could not remove the function at 0x8000000" in t for _l, t, _g in bn.LOG)
    monkeypatch.setattr(view, "get_functions_at", lambda address: 1 / 0)
    assert adapter.apply_pass1(view, plan).errors > 1


def test_segment_warnings_are_aggregated():
    flags = bn.SegmentFlag.SegmentReadable
    segments = [bn.Segment(0x1000, 0x400, flags)] + [bn.Segment(0x1000 + 0x40 * n, 0x10, flags) for n in range(1, 6)]
    view = bn.BinaryView(b"\x01" * 0x400, start=0x1000, segments=segments)
    _image, warnings = adapter.image_from_view(view)
    assert warnings == ("5 segments overlap the ones before them (0x1040, 0x1080, 0x10c0, ...); they are not "
                        "searched",)
    _image, warnings = adapter.image_from_view(view, max_bytes=0x10)
    assert warnings == ("the view has more than 0 MiB of file-backed bytes; 5 segments (0x1000, 0x1080, 0x10c0, "
                        "...) are not searched",)


def test_stored_metadata_is_unsigned_like_binary_ninjas():
    view = mapped_view(basic_image(irqs=2)[0])
    view.store_metadata("k", {"a": -1, "b": [True, -2]})
    assert view.query_metadata("k") == {"a": (1 << 64) - 1, "b": [True, (1 << 64) - 2]}


def random_value(rng, depth=0):
    choice = rng.randrange(9 if depth < 4 else 5)
    if choice == 0:
        return rng.randrange(-(1 << 63), 1 << 64)
    if choice == 1:
        return rng.choice(("", "Reset_Handler", "\x00\n", "x" * 300, "cortexm-bringup"))
    if choice == 2:
        return rng.choice((True, False))
    if choice == 3:
        return rng.random()
    if choice == 4:
        return bytes(rng.randrange(256) for _ in range(rng.randrange(4)))
    if choice in (5, 6):
        return [random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    keys = ("format", "version", "handlers", "address", "name", "tables", "x")
    return {rng.choice(keys): random_value(rng, depth + 1) for _ in range(rng.randrange(5))}


def test_stored_state_survives_random_metadata():
    rng = random.Random(41)
    view = mapped_view(basic_image(irqs=2)[0])
    for _ in range(2500):
        value = random_value(rng)
        if rng.random() < 0.5:
            value = {"format": "cortexm-bringup", "version": rng.choice((1, 1, 0, 2, True, "1")),
                     "handlers": random_value(rng, 2) if rng.random() < 0.3 else
                     [random_value(rng, 3) if rng.random() < 0.3 else
                      {"address": random_value(rng, 4), "name": random_value(rng, 4)} for _ in range(3)]}
        view._metadata[adapter.METADATA_KEY] = value
        state = adapter.stored_state(view)
        assert state is None or (state["format"] == "cortexm-bringup" and state["version"] == 1)
        names = adapter.previous_names(view)
        assert all(isinstance(k, int) and isinstance(v, str) for k, v in names.items())


def test_named_type_references_render_like_binary_ninja():
    view = mapped_view(basic_image(irqs=2)[0])
    builder = bn.StructureBuilder.create(width=8)
    builder.insert(0, bn.Type.int(4, False), "a")
    struct = bn.Type.structure_type(builder)
    typedef = bn.Type.named_type_from_type("cortexm_X", struct)
    assert str(typedef) == "cortexm_X" and typedef.named_type_class == bn.NamedTypeReferenceClass.TypedefNamedTypeClass
    view.define_user_type("cortexm_X", struct)
    registered = bn.Type.named_type_from_registered_type(view, "cortexm_X")
    assert str(registered) == "struct cortexm_X" and registered.width == 8
    assert registered.named_type_class == bn.NamedTypeReferenceClass.StructNamedTypeClass
    view.define_user_type("cortexm_I", bn.Type.int(4))
    assert str(bn.Type.named_type_from_registered_type(view, "cortexm_I")) == "cortexm_I"
    assert bn.Type.named_type_from_registered_type(view, "missing").named_type_class ==         bn.NamedTypeReferenceClass.UnknownNamedTypeClass



# --------------------------------------------------------------------------- the entry function, cancellation, earlier names


def test_the_entry_function_on_a_vector_table_is_removed():
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    (entry,) = view.get_functions_at(FLASH)
    # as in Binary Ninja, the entry point is a user function; whether creating it counts as a user change is not
    # relied on
    assert entry.auto is False and view.entry_function is entry
    entry.user_annotations = True
    _image, plan = plan_for(view)
    summary = adapter.apply_pass1(view, plan)
    assert summary.functions_removed == 1 and view.get_functions_at(FLASH) == []
    removed = "Functions removed (code found on a vector table, or in the wrong instruction set)"
    assert dict(summary.rows())[removed] == "1"


def test_functions_on_a_vector_table_that_carry_the_users_work_are_kept():
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2)
    app = standard_table(fw, 0x8000, irqs=2)
    thumb = bn.Architecture["thumb2"].standalone_platform
    arm = bn.Architecture["armv7"].standalone_platform
    view = mapped_view(fw)
    entry = view.get_function_at(FLASH)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, FLASH, "boot_code"))  # the user named the code
    annotated = view.create_user_function(app.address, thumb)
    annotated.user_annotations = True  # the user changed it
    view.create_user_function(app.address, arm)  # a user function nobody changed: code made from table data
    _image, plan = plan_for(view)
    summary = adapter.apply_pass1(view, plan)
    assert summary.functions_removed == 1 and view.get_function_at(app.address, arm) is None
    assert view.get_function_at(FLASH) is entry and view.get_function_at(app.address, thumb) is annotated
    names = mapped_view(fw)  # a data name of the table, or this plugin's own table name, keeps nothing
    names.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, FLASH, "g_pfnVectors"))
    names.create_user_function(app.address, thumb)
    names.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, app.address, "__vector_table_08008000"))
    _image, plan = plan_for(names)
    assert adapter.apply_pass1(names, plan).functions_removed == 2
    assert names.get_functions_at(FLASH) == [] and names.get_functions_at(app.address) == []


def test_functions_on_a_vector_table_without_the_entry_api(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    view.get_function_at(FLASH).user_annotations = True
    monkeypatch.setattr(bn.BinaryView, "entry_function", property(lambda self: 1 / 0))
    monkeypatch.setattr(bn.BinaryView, "entry_functions", property(lambda self: 1 / 0))
    _image, plan = plan_for(view)
    assert adapter.apply_pass1(view, plan).functions_removed == 0  # without the entry point, annotations keep it
    assert any("no entry function" in t for _l, t, _g in bn.LOG)
    plain_view = mapped_view(fw)
    real = plain_view.get_symbol_at
    monkeypatch.setattr(plain_view, "get_symbol_at", lambda addr, namespace=None: 1 / 0 if addr == FLASH else
                        real(addr, namespace))
    _image, plan = plan_for(plain_view)
    assert adapter.apply_pass1(plain_view, plan).functions_removed == 1
    assert any("could not read the symbol at 0x8000000" in t for _l, t, _g in bn.LOG)


def test_the_readme_says_which_functions_on_a_vector_table_are_kept():
    """The Handlers text of the README matches the code: a change keeps a function, except the entry function."""
    readme_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")
    with open(readme_path, encoding="utf-8") as handle:
        readme = " ".join(handle.read().split())
    assert "its load address, as a user function) unless the user named them as code or, for functions other " \
           "than that entry function, changed them;" in readme
    assert "unless the user named them as code or changed them" not in readme
    # what that sentence describes: a changed entry function is removed, a changed function elsewhere on a table is
    # kept, and an entry function the user named as code is kept
    fw = Firmware(FLASH, 0x10000)
    standard_table(fw, 0, irqs=2)
    app = standard_table(fw, 0x8000, irqs=2)
    thumb = bn.Architecture["thumb2"].standalone_platform
    changed = mapped_view(fw)
    changed.get_function_at(FLASH).user_annotations = True
    elsewhere = changed.create_user_function(app.address, thumb)
    elsewhere.user_annotations = True
    _image, plan = plan_for(changed)
    assert adapter.apply_pass1(changed, plan).functions_removed == 1
    assert changed.get_functions_at(FLASH) == [] and changed.get_function_at(app.address, thumb) is elsewhere
    named = mapped_view(fw)
    entry = named.get_function_at(FLASH)
    entry.user_annotations = True
    named.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, FLASH, "boot_code"))
    _image, plan = plan_for(named)
    assert adapter.apply_pass1(named, plan).functions_removed == 0 and named.get_function_at(FLASH) is entry
    # "other than that entry function" includes a function at the entry point itself in the other instruction set
    beside = mapped_view(fw, "armv7")
    mine = beside.create_user_function(FLASH, thumb)
    mine.user_annotations = True
    _image, plan = plan_for(beside)
    assert adapter.apply_pass1(beside, plan).functions_removed == 1 and beside.get_functions_at(FLASH) == [mine]


def test_a_changed_function_beside_the_entry_function_at_its_address_is_kept():
    """Entry status is decided per function (start and platform), not per address."""
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw, "armv7")  # the entry function: armv7, at the load address (FLASH)
    arm = bn.Architecture["armv7"].standalone_platform
    thumb = bn.Architecture["thumb2"].standalone_platform
    entry = view.get_function_at(FLASH, arm)
    assert entry is view.entry_function and entry.auto is False
    mine = view.create_user_function(FLASH, thumb)  # the user made a Thumb function there and changed it
    mine.user_annotations = True
    entry.user_annotations = True  # the entry function is not judged by its annotations
    _image, plan = plan_for(view)
    summary = adapter.apply_pass1(view, plan)
    assert summary.functions_removed == 1
    assert view.get_function_at(FLASH, arm) is None and view.get_function_at(FLASH, thumb) is mine
    assert view.get_functions_at(FLASH) == [mine]
    # an unchanged Thumb function the user made there is still code made from table data and is removed
    plain_view = mapped_view(fw, "armv7")
    plain_view.create_user_function(FLASH, thumb)
    _image, plan = plan_for(plain_view)
    assert adapter.apply_pass1(plain_view, plan).functions_removed == 2 and plain_view.get_functions_at(FLASH) == []


def test_entry_functions_are_told_apart_by_platform_with_the_architecture_as_fallback(monkeypatch):
    class Named:
        def __init__(self, name):
            self.name = name

    class Bare:
        start = FLASH
        platform = None
        arch = Named("armv7")

    class Unnamed(Bare):
        platform = Named("")

    class Odd:
        @property
        def start(self):
            raise RuntimeError("gone")

    assert adapter._function_key(Bare()) == (FLASH, "armv7") == adapter._function_key(Unnamed())
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw, "armv7")
    writer = adapter._Writer(view, adapter.ApplySummary(), None, {})
    assert writer.entry_keys() == frozenset({(FLASH, "armv7")})
    assert writer.is_entry(view.get_function_at(FLASH)) and writer.is_entry(Bare())
    assert not writer.is_entry(view.create_user_function(FLASH, bn.Architecture["thumb2"].standalone_platform))
    assert not writer.is_entry(Odd()) and any("could not read a function's start or platform" in t
                                              for _l, t, _g in bn.LOG)
    # entry_functions is read as well as entry_function, and the keys are read once per run
    second = view.add_fake_function(FLASH + 0x400, bn.Architecture["thumb2"].standalone_platform, entry=True)
    other = adapter._Writer(view, adapter.ApplySummary(), None, {})
    assert other.entry_keys() == frozenset({(FLASH, "armv7"), (second.start, "thumb2")})
    monkeypatch.setattr(bn.BinaryView, "entry_functions", property(lambda self: 1 / 0))
    assert other.entry_keys() == frozenset({(FLASH, "armv7"), (second.start, "thumb2")})


def test_cancel_is_seen_without_waiting_for_a_poll():
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    image, plan = plan_for(view)
    before = view.functions
    summary = adapter.apply_pass1(view, plan, cancelled=lambda: True)  # far fewer edits than EDIT_POLL
    assert summary.cancelled and summary.reverted and view.functions == before and view.comments == {}
    function = thumb_function(view, FLASH + 0x400)
    decoded = finish(plan, image, sequence([(SCS + 0x100, 1)]))
    second = adapter.apply_pass2(view, decoded, {FLASH + 0x400: function}, cancelled=lambda: True)
    assert second.cancelled and second.reverted and function.comments == {}
    assert adapter.apply_pass2(view, decoded, {FLASH + 0x400: function}, cancelled=lambda: False).comments == 1


def test_applying_polls_on_the_clock_between_edit_polls(monkeypatch):
    monkeypatch.setattr(adapter, "POLL_INTERVAL", 0)
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    _image, plan = plan_for(view)
    asked = []

    def cancel_on_third():
        asked.append(1)
        return len(asked) >= 3

    summary = adapter.apply_pass1(view, plan, cancelled=cancel_on_third)
    assert summary.cancelled and summary.reverted and len(asked) == 3  # stopped at the third edit


def test_earlier_names_the_view_still_shows_are_kept_in_the_summary(monkeypatch):
    view = mapped_view(basic_image(irqs=2)[0])
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x200, "IRQ5_Handler"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x300, "renamed_by_the_user"))
    summary = {"format": "cortexm-bringup", "handlers": [{"address": 0x100, "name": "Reset_Handler"}]}
    earlier = {0x100: "Old_Handler", 0x200: "IRQ5_Handler", 0x300: "IRQ6_Handler", 0x400: "IRQ7_Handler"}
    kept = adapter.keep_earlier_names(view, summary, earlier)
    assert kept["handlers"] == [{"address": 0x100, "name": "Reset_Handler"}, {"address": 0x200, "name": "IRQ5_Handler"}]
    assert kept["format"] == "cortexm-bringup" and len(summary["handlers"]) == 1  # the summary itself is not changed
    assert not any("were not remembered" in t for _l, t, _g in bn.LOG)
    monkeypatch.setattr(adapter, "MAX_HANDLERS", 1)
    notes = []
    for _run in range(2):
        assert adapter.keep_earlier_names(view, summary, earlier, notes)["handlers"] == summary["handlers"]
    # only the name the view still shows counts as dropped, and the report gets the warning once
    text = ("1 handler names an earlier run gave were not remembered (the view keeps at most 1); the next run keeps "
            "them as the user's names.")
    assert notes == [text] and ("warn", text) in [(level, t) for level, t, _g in bn.LOG]
    monkeypatch.setattr(adapter, "MAX_HANDLERS", report.MAX_HANDLERS)
    monkeypatch.setattr(view, "get_symbol_at", lambda addr, namespace=None: 1 / 0)
    assert adapter.keep_earlier_names(view, summary, earlier)["handlers"] == summary["handlers"]
    assert any("could not read the symbol at 0x200" in t for _l, t, _g in bn.LOG)


def test_the_stored_handler_cap_is_every_name_one_run_can_give():
    # MAX_TABLES tables (VTOR tables included) of at most 16 system entries and MAX_IRQS interrupts each
    assert adapter.MAX_HANDLERS == report.MAX_HANDLERS == MAX_TABLES * (16 + MAX_IRQS) == 32768


def test_loader_auto_names_are_kept_and_placeholders_replaced():
    fw, table = basic_image(irqs=2)
    view = mapped_view(fw)
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[1], "Reset_Handler"))
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[2], "USART1_IRQHandler"))
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[3], "sub_8000060"))
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, FLASH, "g_pfnVectors"))
    _image, plan = plan_for(view)
    summary = adapter.apply_pass1(view, plan)
    assert view.get_symbol_at(table.targets[1]).name == "Reset_Handler"
    assert view.get_symbol_at(table.targets[2]).name == "USART1_IRQHandler"
    assert view.get_symbol_at(table.targets[3]).name != "sub_8000060"
    assert view.get_symbol_at(FLASH).name == "g_pfnVectors" and view.get_data_var_at(FLASH) is not None
    assert summary.names_kept >= 2


def test_a_loader_name_an_earlier_run_planned_too_is_not_taken_for_its_own():
    fw, table = basic_image(irqs=4, unique_irqs=(0, 1))
    view = mapped_view(fw)
    loader = bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[16], "USART1_IRQHandler")
    view.define_auto_symbol(loader)
    svd = parse_svd(svd_xml("CM4", (("USART1", 0, "u"),), num_interrupts=4))
    image, plan = plan_for(view, svd)
    first = adapter.apply_pass1(view, plan)
    adapter.store_state(view, metadata_summary(plan, finish(plan, image)))
    assert first.names_kept == 0 and view.get_symbol_at(table.targets[16]) is loader
    ours = adapter.previous_names(view)
    assert ours[table.targets[16]] == "USART1_IRQHandler"  # stored, as a 1.0.2 run stores it too
    _image, again = plan_for(view)  # without the SVD the plan says IRQ0_Handler
    assert any(label.name == "IRQ0_Handler" for label in again.functions)
    summary = adapter.apply_pass1(view, again, ours=ours)
    assert view.get_symbol_at(table.targets[16]) is loader and loader.auto
    assert summary.names_kept >= 1


def test_a_loader_name_equal_to_the_plan_is_left_as_it_is_on_a_rerun():
    fw, table = basic_image(irqs=2)
    view = mapped_view(fw)
    loader = bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[1], "Reset_Handler")
    view.define_auto_symbol(loader)
    image, plan = plan_for(view)
    adapter.apply_pass1(view, plan)
    adapter.store_state(view, metadata_summary(plan, finish(plan, image)))
    view.mutations.clear()
    _image, again = plan_for(view)
    summary = adapter.apply_pass1(view, again, ours=adapter.previous_names(view))
    assert view.get_symbol_at(table.targets[1]) is loader and loader.auto
    assert ("symbol", table.targets[1]) not in view.mutations
    assert summary.names == 0 and summary.names_kept == 0


def test_start_is_a_placeholder_only_at_the_entry_of_a_mapped_or_raw_view():
    fw, table = basic_image(irqs=2)
    elf = mapped_view(fw)
    elf.view_type = "ELF"
    elf.define_auto_symbol(bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[1], "_start"))
    elf.add_fake_function(table.targets[1], entry=True)
    _image, plan = plan_for(elf)
    summary = adapter.apply_pass1(elf, plan)
    assert elf.get_symbol_at(table.targets[1]).name == "_start" and summary.names_kept >= 1

    mapped = mapped_view(fw)  # the entry function is at the load address, on the vector table
    mapped.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, FLASH, "_start"))
    mapped.define_auto_symbol(bn.auto_symbol(bn.SymbolType.FunctionSymbol, table.targets[1], "_start"))
    _image, plan = plan_for(mapped)
    adapter.apply_pass1(mapped, plan)
    assert mapped.get_symbol_at(FLASH).name == "__vector_table"
    assert mapped.get_symbol_at(table.targets[1]).name == "_start"  # not the entry point

    raw = mapped_view(fw, entry=False)
    raw.view_type = "Raw"
    raw.entry_point = FLASH
    raw.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, FLASH, "_start"))
    _image, plan = plan_for(raw)
    adapter.apply_pass1(raw, plan)
    assert raw.get_symbol_at(FLASH).name == "__vector_table"


def test_a_rerun_removes_bitband_lines_it_does_not_write_again():
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    image, plan = plan_for(view)
    adapter.apply_pass1(view, plan)
    function = thumb_function(view, FLASH + 0x400)
    refs = ((FLASH + 0x400, FLASH + 0x402, 0x22000084), (FLASH + 0x400, FLASH + 0x404, 0x42000000),
            (FLASH + 0x700, FLASH + 0x702, 0x22000000))  # no function at 0x8000700: nothing to clean there
    first = finish(plan, image, (), refs)
    assert len(first.bitband) == 3 and first.bitband_sites == tuple((f, s) for f, s, _a in refs)
    adapter.apply_pass2(view, first, {FLASH + 0x400: function})
    assert function.get_comment_at(FLASH + 0x402).startswith("[cortexm] bit-band alias 0x22000084")
    function.set_comment_at(FLASH + 0x402, "mine\n" + function.get_comment_at(FLASH + 0x402))
    _image, cm7 = plan_for(view, parse_svd(svd_xml("CM7")))
    second = finish(cm7, image, (), refs)
    assert second.bitband == () and second.bitband_skipped == 3
    summary = adapter.apply_pass2(view, second, {})
    assert function.get_comment_at(FLASH + 0x402) == "mine"
    assert function.get_comment_at(FLASH + 0x404) == ""
    assert summary.comments == 2 and summary.errors == 0
    again = adapter.apply_pass2(view, second, {FLASH + 0x400: function})
    assert again.comments == 0  # nothing left to remove


def test_a_bitband_site_annotated_again_is_merged_once_and_failures_are_counted(monkeypatch):
    fw, _table = basic_image(irqs=2)
    view = mapped_view(fw)
    image, plan = plan_for(view)
    adapter.apply_pass1(view, plan)
    function = thumb_function(view, FLASH + 0x400)
    refs = ((FLASH + 0x400, FLASH + 0x402, 0x22000084),)
    decoded = finish(plan, image, (), refs)
    adapter.apply_pass2(view, decoded, {FLASH + 0x400: function})
    assert adapter.apply_pass2(view, decoded, {FLASH + 0x400: function}).comments == 0
    assert function.get_comment_at(FLASH + 0x402).count("[cortexm]") == 1
    _image, cm7 = plan_for(view, parse_svd(svd_xml("CM7")))

    def broken(site):
        raise RuntimeError("no comment API")

    monkeypatch.setattr(function, "get_comment_at", broken)
    summary = adapter.apply_pass2(view, finish(cm7, image, (), refs), {FLASH + 0x400: function})
    assert summary.errors == 1 and any("could not update the comment at 0x8000402" in t for _l, t, _g in bn.LOG)
