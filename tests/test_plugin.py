from __future__ import annotations

import binaryninja as bn
import pytest

from cortexm_bringup import bn_adapter as adapter
from cortexm_bringup import plugin

from fwgen import FLASH, SCS, Firmware, basic_image, standard_table, svd_xml
from views import mapped_view


@pytest.fixture(autouse=True)
def _settings():
    plugin._register_settings()
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


def settings():
    return bn.Settings()


def analyzed_view(irqs=4):
    """A view whose analysis (run by update_analysis) finds a function that sets VTOR and the MPU."""
    fw, table = basic_image(irqs=irqs)
    view = mapped_view(fw)

    def analyze(bv):
        function = bv.get_function_at(table.targets[1], bn.Architecture["thumb2"].standalone_platform)
        function.set_fake_mlil([bn.mlil_store(table.targets[1] + 2, SCS + 0xD08, FLASH),
                                bn.mlil_store(table.targets[1] + 4, SCS + 0xD98, 0),
                                bn.mlil_store(table.targets[1] + 6, SCS + 0xD9C, 0x08000000),
                                bn.mlil_store(table.targets[1] + 8, SCS + 0xDA0, 0x03000023),
                                bn.mlil_store(table.targets[1] + 10, 0x22000084, 1)])
        bv.add_code_ref(function, table.targets[1] + 2, SCS + 0xD08)
        bv.add_code_ref(function, table.targets[1] + 10, 0x22000084)

    view.analysis_hook = analyze
    return view, table


def test_options_from_settings(monkeypatch):
    assert plugin.Options.from_settings() == plugin.Options()
    settings().set_string("cortexm_bringup.profile", "armv9-m")
    settings().set_integer("cortexm_bringup.maxSramSize", 1 << 40)
    settings().set_string("cortexm_bringup.svdPath", "  dev.svd ")
    settings().set_bool("cortexm_bringup.decodeStores", False)
    options = plugin.Options.from_settings()
    assert options.profile == "auto" and options.max_sram_size == 512 << 20 and options.svd_path == "dev.svd"
    assert not options.decode_stores and options.core().max_sram_size == 512 << 20
    settings().set_string("cortexm_bringup.profile", "armv8-m.base")
    settings().set_integer("cortexm_bringup.maxSramSize", -5)
    options = plugin.Options.from_settings()
    assert options.profile == "armv8-m.base" and options.max_sram_size == 0
    monkeypatch.setattr(bn.Settings, "get_integer", lambda self, key, resource=None: "many")
    assert plugin.Options.from_settings().max_sram_size == 1 << 20
    monkeypatch.setattr(bn.Settings, "get_bool", lambda self, key, resource=None: 1 / 0)
    assert plugin.Options.from_settings().show_report is True
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()


def test_settings_schema_and_registration_failure(monkeypatch):
    keys = settings().keys()
    assert keys == sorted(f"cortexm_bringup.{name}" for name, _props in plugin.SETTINGS)
    bn.Settings.reset()
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_bring_up_image_runs_both_passes():
    view, table = analyzed_view()
    task = plugin.bring_up(view)
    assert task.completed and view.analysis_waits == 1 and view.undo_groups == 2
    assert view.get_symbol_at(table.targets[1]).name == "Reset_Handler"
    function = view.get_function_at(table.targets[1], bn.Architecture["thumb2"].standalone_platform)
    assert "points at the primary vector table" in function.get_comment_at(table.targets[1] + 2)
    assert function.get_comment_at(table.targets[1] + 8).startswith("[cortexm] MPU.RASR = 0x3000023")
    assert "bit-band alias 0x22000084" in function.get_comment_at(table.targets[1] + 10)
    _view, title, markdown, plaintext = bn.REPORTS[-1]
    assert title == "Cortex-M Bring-up: firmware.bin" and "## Changes to the view" in markdown
    assert "| Functions created |" in markdown and "MPU:" in plaintext
    state = view.query_metadata("cortexm_bringup.state")
    assert state["format"] == "cortexm-bringup" and state["mpu_regions"] == 1 and state["decoded"]
    assert task.summary.functions > 0 and not plugin._RUNNING


def test_bring_up_with_svd_prompts_for_the_file(tmp_path):
    view, table = analyzed_view()
    path = tmp_path / "dev.svd"
    path.write_bytes(svd_xml("CM4", (("USART1", 0, "usart"),), num_interrupts=4))
    bn.queue_response("get_open_filename_input", str(path))
    task = plugin.bring_up_with_svd(view)
    assert task.completed and view.get_symbol_at(table.targets[16]).name == "USART1_IRQHandler"
    assert bn.PROMPTS[-1] == ("get_open_filename_input", ("SVD file", "*.svd"))
    bn.queue_response("get_open_filename_input", None)
    assert plugin.bring_up_with_svd(view) is None


def test_svd_problems_are_reported_and_the_run_continues(tmp_path):
    view, _table = analyzed_view()
    settings().set_string("cortexm_bringup.svdPath", str(tmp_path / "missing.svd"))
    task = plugin.bring_up(view)
    assert task.completed and any("could not be read" in n for n in task.notes)
    assert "could not be read" in bn.REPORTS[-1][2]
    broken = tmp_path / "broken.svd"
    broken.write_bytes(b"<device><cpu>")
    view, _table = analyzed_view()
    task = plugin.BringUpTask(view, svd_path=str(broken))
    plugin._launch(view, task)
    assert task.completed and any("was not used: malformed SVD XML" in n for n in task.notes)


def test_show_report_changes_nothing_and_never_waits():
    view, table = analyzed_view()
    settings().set_bool("cortexm_bringup.showReport", False)
    function = view.add_fake_function(table.targets[1])
    function.set_fake_mlil([bn.mlil_store(table.targets[1] + 2, SCS + 0xD08, FLASH)])
    view.add_code_ref(function, table.targets[1] + 2, SCS + 0xD08)
    task = plugin.show_report_command(view)
    assert task.completed and view.mutations == [] and view.analysis_waits == 0
    _view, _title, markdown, _plain = bn.REPORTS[-1]
    assert "## VTOR writes" in markdown and "changed nothing" in markdown
    settings().set_bool("cortexm_bringup.decodeStores", False)
    task = plugin.show_report_command(view)
    assert task.decoded is None and "Register writes were not decoded." in bn.REPORTS[-1][2]


def test_unusable_views_get_a_message():
    fw, _table = basic_image(irqs=2)
    bn.STATE["ui"] = True
    for command in (plugin.bring_up, plugin.bring_up_with_svd, plugin.show_report_command):
        assert command(mapped_view(fw, "x86_64")) is None
    assert "Mapped view" in bn.MESSAGES[-1][1] and len(bn.MESSAGES) == 3
    assert not [p for p in bn.PROMPTS if p[0] == "get_open_filename_input"]  # no SVD prompt for an unusable view


def test_wrong_load_address_changes_nothing():
    fw = Firmware(0, 0x4000)
    standard_table(fw, 0, irqs=4, base=FLASH)
    view = mapped_view(fw)
    bn.STATE["ui"] = True
    task = plugin.bring_up(view)
    assert task.completed and view.mutations == [] and view.analysis_waits == 0
    assert "Reopen it with the load address 0x8000000" in bn.MESSAGES[-1][1]
    assert "Nothing was applied" in bn.REPORTS[-1][2]


def test_wrong_load_address_without_a_suggestion(monkeypatch):
    fw = Firmware(0, 0x4000)
    standard_table(fw, 0, irqs=4, base=FLASH)
    view = mapped_view(fw)
    real = plugin.bringup.analyze

    def no_suggestion(*args, **kwargs):
        plan = real(*args, **kwargs)
        return plugin.bringup.dataclasses.replace(plan, tables=())

    monkeypatch.setattr(plugin.bringup, "analyze", no_suggestion)
    assert plugin.bring_up(view).completed
    assert any("does not fit its load address; nothing was changed." in t for _l, t, _g in bn.LOG)


def test_decoding_can_be_turned_off_and_reports_hidden():
    view, _table = analyzed_view()
    settings().set_bool("cortexm_bringup.decodeStores", False)
    settings().set_bool("cortexm_bringup.showReport", False)
    task = plugin.bring_up(view)
    assert task.completed and view.analysis_waits == 0 and view.undo_groups == 1 and not bn.REPORTS
    assert not task.decoded.ran


def test_cancel_while_analysis_runs_keeps_pass_1():
    view, table = analyzed_view()
    task = plugin.BringUpTask(view)

    def cancel(bv):
        task.cancel()

    view.analysis_hook = cancel
    plugin._launch(view, task)
    assert not task.completed and view.get_symbol_at(table.targets[1]).name == "Reset_Handler"
    assert any("Cancelled while Binary Ninja was analyzing" in n for n in task.notes)
    assert "Cancelled while Binary Ninja was analyzing" in bn.REPORTS[-1][2]


def test_cancel_during_pass_1_and_pass_2(monkeypatch):
    view, _table = analyzed_view()
    monkeypatch.setattr(adapter, "EDIT_POLL", 1)
    task = plugin.BringUpTask(view)
    task.cancel()
    before = view.functions  # the Mapped view's entry function
    plugin._launch(view, task)
    assert not task.completed and view.functions == before
    view, _table = analyzed_view()
    task = plugin.BringUpTask(view)
    real = adapter.apply_pass2

    def cancelled_pass2(*args, **kwargs):
        task.cancel()
        return real(*args, **kwargs)

    monkeypatch.setattr(adapter, "apply_pass2", cancelled_pass2)
    plugin._launch(view, task)
    assert not task.completed and task.summary.cancelled and view.functions


def test_core_cancellation_is_logged(monkeypatch):
    view, _table = analyzed_view()

    def stop(*args, **kwargs):
        raise plugin.AnalysisCancelled("stop")

    monkeypatch.setattr(plugin.bringup, "analyze", stop)
    task = plugin.bring_up(view)
    assert not task.completed and any(t == "cancelled" for _l, t, _g in bn.LOG)


def test_only_one_task_per_view():
    view, _table = analyzed_view()
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.bring_up(view) is None
    assert any("already running" in t for _l, t, _g in bn.LOG)
    plugin._RUNNING.clear()
    assert plugin.bring_up(view).completed and not plugin._RUNNING


def test_task_failures_are_logged(monkeypatch):
    view, _table = analyzed_view()
    bn.STATE["ui"] = True
    monkeypatch.setattr(plugin.bringup, "analyze", lambda *a, **k: 1 / 0)
    task = plugin.bring_up(view)
    assert not task.completed and not plugin._RUNNING
    assert any("BringUpTask failed" in t for level, t, _g in bn.LOG if level == "error")
    assert "The command failed" in bn.MESSAGES[-1][1]


def test_launch_failure_releases_the_guard(monkeypatch):
    view, _table = analyzed_view()
    task = plugin.BringUpTask(view)
    monkeypatch.setattr(task, "start", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin._launch(view, task)
    assert not plugin._RUNNING


def test_view_warnings_reach_the_report(monkeypatch):
    view, _table = analyzed_view()
    monkeypatch.setattr(adapter, "MAX_IMAGE_BYTES", 16)
    monkeypatch.setattr(adapter.image_from_view, "__defaults__", (16,))
    task = plugin.show_report_command(view)
    assert any("is not searched" in n for n in task.notes)


def test_store_collection_warnings_are_kept(monkeypatch):
    view, _table = analyzed_view()
    monkeypatch.setattr(adapter, "collect_accesses", lambda *a, **k: adapter.Accesses((), (), {}, ("odd analysis",)))
    task = plugin.show_report_command(view)
    assert "odd analysis" in task.notes


def test_commands_are_registered_even_when_the_settings_fail(monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_group", lambda self, group, title: 1 / 0)
    plugin._REGISTERED = False
    try:
        plugin.register()
        assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)
        assert any("settings could not be registered" in t for level, t, _g in bn.LOG if level == "warn")
    finally:
        plugin._REGISTERED = False


def test_wrappers_contain_failures():
    bn.STATE["ui"] = True

    def broken(bv):
        raise RuntimeError("bad")

    assert plugin._safe(broken)(None) is None and bn.MESSAGES[-1][1] == "bad"
    assert plugin._safe_check(lambda bv: 1 / 0)(None) is False
    assert plugin._safe_check(lambda bv: 1)(None) is True


def test_file_names_and_titles():
    assert plugin._file_name(bn.BinaryView(b"", filename="C:\\a\\b.bin")) == "b.bin"
    assert plugin._file_name(bn.BinaryView(b"", filename="/x/y.elf")) == "y.elf"
    assert plugin._file_name(bn.BinaryView(b"", filename="")) == "view"
    assert plugin._title(bn.BinaryView(b"", filename="/x/y.elf")) == "Cortex-M Bring-up: y.elf"

    class NoFile:
        pass

    assert plugin._file_name(NoFile()) == "view" and plugin._view_key(NoFile())[0] == "object"


def test_register_is_idempotent():
    plugin._REGISTERED = False
    try:
        plugin.register()
        count = len(bn.PluginCommand.registered)
        plugin.register()
        assert len(bn.PluginCommand.registered) == count == len(plugin.COMMANDS)
    finally:
        plugin._REGISTERED = False
    check = bn.PluginCommand.find("Cortex-M Bring-up\\Bring Up Image")["is_valid"]
    assert check(object()) is True and check(None) is False


def test_an_oversized_svd_is_reported_and_skipped(tmp_path, monkeypatch):
    view, table = analyzed_view()
    path = tmp_path / "huge.svd"
    path.write_bytes(svd_xml("CM4", (("USART1", 0, "usart"),)))
    monkeypatch.setattr(adapter, "MAX_SVD_BYTES", 16)
    task = plugin.BringUpTask(view, svd_path=str(path))
    plugin._launch(view, task)
    assert task.completed and any("larger than" in n for n in task.notes)
    assert view.get_symbol_at(table.targets[16]).name == "IRQ0_Handler"  # the run continued without the SVD


def test_a_busy_view_constructs_no_task():
    view, _table = analyzed_view()
    plugin._RUNNING.add(plugin._view_key(view))
    for command in (plugin.bring_up, plugin.show_report_command):
        assert command(view) is None
    bn.queue_response("get_open_filename_input", "dev.svd")
    assert plugin.bring_up_with_svd(view) is None
    assert bn.RUNNING_TASKS == []  # nothing is left in Binary Ninja's task list
    task = plugin.BringUpTask(view)  # a task built beforehand is finished when the view is busy
    assert bn.RUNNING_TASKS == [task]
    assert plugin._launch(view, task) is None and task.finished and bn.RUNNING_TASKS == []


def test_a_task_that_cannot_start_is_finished(monkeypatch):
    view, _table = analyzed_view()
    monkeypatch.setattr(plugin.BringUpTask, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin.bring_up(view)
    assert bn.RUNNING_TASKS == [] and not plugin._RUNNING

    def broken_factory():
        raise RuntimeError("cannot build")

    with pytest.raises(RuntimeError):
        plugin._launch(view, broken_factory)
    assert not plugin._RUNNING and bn.RUNNING_TASKS == []


def test_finished_tasks_leave_the_task_list():
    view, _table = analyzed_view()
    assert plugin.bring_up(view).completed and bn.RUNNING_TASKS == []
    assert plugin.show_report_command(view).completed and bn.RUNNING_TASKS == []


def test_warnings_are_logged_up_to_a_limit(monkeypatch):
    view, _table = analyzed_view()
    real = plugin.bringup.analyze

    def noisy(*args, **kwargs):
        plan = real(*args, **kwargs)
        return plugin.bringup.dataclasses.replace(plan, warnings=tuple(f"warning {n}" for n in range(100)))

    monkeypatch.setattr(plugin.bringup, "analyze", noisy)
    plugin.show_report_command(view)
    logged = [t for level, t, _g in bn.LOG if level == "warn"]
    assert sum(t.startswith("warning ") for t in logged) == plugin.MAX_LOGGED_WARNINGS
    assert "80 more warnings are listed in the report" in logged
    assert "warning 99" in bn.REPORTS[-1][2]


def test_cancel_while_binary_ninja_is_still_busy(monkeypatch):
    monkeypatch.setattr(adapter, "ANALYSIS_POLL", 0)
    view, table = analyzed_view()
    task = plugin.BringUpTask(view)
    polls = []

    def busy(bv):
        bv.analysis_states = [bn.AnalysisState.AnalyzeState] * 1000

    view.analysis_hook = busy
    real = task._cancelled

    def cancel_later():  # Cancel is pressed after five polls of the analysis state
        polls.append(1)
        return 0 < len(view.analysis_states) <= 995 or real()

    monkeypatch.setattr(task, "_cancelled", cancel_later)
    plugin._launch(view, task)
    assert not task.completed and len(view.analysis_states) == 995  # stopped waiting long before analysis ended
    assert any("Cancelled while Binary Ninja was analyzing" in n for n in task.notes)
    assert any(text.startswith("Cortex-M Bring-up: Waiting for analysis (Analyzing") for text in task.progress_history)
    assert view.get_symbol_at(table.targets[1]).name == "Reset_Handler"
