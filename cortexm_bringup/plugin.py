"""Plugin registration (commands, settings) and the command implementations.

Every command runs as a cancellable background task; only one task runs
per view at a time, and a task is only constructed (which registers it with
Binary Ninja's task list) once the view is free.  Bring Up Image applies
pass 1 (one undo step), waits for Binary Ninja's analysis (Cancel works
while it waits), then decodes the register writes and applies pass 2 (a
second undo step).  Show Report changes nothing and does not wait.
"""

from __future__ import annotations

import functools
import json
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Set, Tuple, Union

import binaryninja as bn

from . import bn_adapter as adapter
from .core import bringup, report
from .core.arch import PROFILE_SETTINGS
from .core.errors import AnalysisCancelled, ParseError, cancel_poll
from .core.model import Decoded, Image, Plan, SvdInfo
from .core.svd import parse_svd

__all__ = ["COMMANDS", "MENU", "SETTINGS", "SETTINGS_GROUP", "BringUpTask", "Options", "ReportTask", "register"]

MENU = "Cortex-M Bring-up"
SETTINGS_GROUP = "cortexm_bringup"
MAX_SRAM_SETTING = 512 << 20
#: Warnings written to the log one by one before the rest are only counted (the report lists them).
MAX_LOGGED_WARNINGS = 20

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("svdPath", {
        "title": "SVD file",
        "type": "string",
        "default": "",
        "description": ("CMSIS-SVD file of the device. Bring Up Image reads its <cpu> and <interrupt> elements for "
                        "the profile and the interrupt handler names; leave it empty to work without one."),
        "ignore": ["SettingsProjectScope"],
    }),
    ("profile", {
        "title": "Architecture profile",
        "type": "string",
        "default": "auto",
        "enum": list(PROFILE_SETTINGS),
        "enumDescriptions": ["From the SVD <cpu>, else from evidence in the image, else ARMv7-M",
                             "ARMv6-M (Cortex-M0, M0+, M1)", "ARMv7-M (Cortex-M3, M4, M7)",
                             "ARMv8-M Baseline (Cortex-M23)", "ARMv8-M Mainline (Cortex-M33, M35P, M55, M85)"],
        "description": "The M-profile architecture of the image; auto decides from the SVD and the image.",
    }),
    ("maxSramSize", {
        "title": "Largest inferred SRAM size",
        "type": "number",
        "default": 1 << 20,
        "minValue": 0,
        "maxValue": MAX_SRAM_SETTING,
        "description": ("Largest SRAM segment (bytes) inferred below the initial stack pointer; 0 turns SRAM "
                        "inference off."),
    }),
    ("mapCorePeripherals", {
        "title": "Map core peripherals",
        "type": "boolean",
        "default": True,
        "description": ("Map and type the core register blocks (NVIC, SCB, SysTick, MPU, SAU, DWT, ITM, FPB, "
                        "CoreDebug, FPU, cache maintenance) where the view does not name them yet."),
    }),
    ("decodeStores", {
        "title": "Decode register programming",
        "type": "boolean",
        "default": True,
        "description": ("After analysis, decode constant writes to VTOR, the MPU and the SAU and annotate bit-band "
                        "accesses."),
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after Bring Up Image.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    svd_path: str = ""
    profile: str = "auto"
    max_sram_size: int = 1 << 20
    map_core_peripherals: bool = True
    decode_stores: bool = True
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read(name: str, getter: str):
            try:
                if not settings.contains(_key(name)):
                    return _DEFAULTS[name]
                return getattr(settings, getter)(_key(name), bv)
            except Exception:  # API differences: fall back to the default
                return _DEFAULTS[name]

        profile = str(read("profile", "get_string"))
        try:
            sram = int(read("maxSramSize", "get_integer"))
        except (TypeError, ValueError):
            sram = int(_DEFAULTS["maxSramSize"])
        return cls(svd_path=str(read("svdPath", "get_string") or "").strip(),
                   profile=profile if profile in PROFILE_SETTINGS else "auto",
                   max_sram_size=max(0, min(MAX_SRAM_SETTING, sram)),
                   map_core_peripherals=bool(read("mapCorePeripherals", "get_bool")),
                   decode_stores=bool(read("decodeStores", "get_bool")),
                   show_report=bool(read("showReport", "get_bool")))

    def core(self) -> bringup.BringupOptions:
        return bringup.BringupOptions(self.profile, self.max_sram_size, self.map_core_peripherals, self.decode_stores)


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _title(bv) -> str:
    return f"{MENU}: {_file_name(bv)}"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


# --------------------------------------------------------------------------- per-view guard


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _launch(bv, make: Union["_Task", Callable[[], "_Task"]]) -> Optional["_Task"]:
    """Start a task unless another task of this plugin is running on ``bv``.

    ``make`` builds the task; it is called only once the view is reserved,
    because constructing a ``BackgroundTask`` registers it with Binary Ninja
    (a task that is never started would stay listed as running).  A task
    built beforehand is finished when the view is busy or it cannot start.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        if isinstance(make, _Task):
            make.finish()
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    task: Optional[_Task] = None
    try:
        task = make if isinstance(make, _Task) else make()
        task.guard = key
        task.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        if task is not None:
            task.finish()
        raise
    return task


def _log_warnings(warnings: Sequence[str]) -> None:
    for warning in warnings[:MAX_LOGGED_WARNINGS]:
        adapter.log("warn", warning)
    if len(warnings) > MAX_LOGGED_WARNINGS:
        adapter.log("warn", f"{len(warnings) - MAX_LOGGED_WARNINGS} more warnings are listed in the report")


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, svd_path: Optional[str] = None, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options or Options.from_settings(bv)
        self.svd_path = self.options.svd_path if svd_path is None else svd_path
        self.guard: Optional[object] = None
        self.completed = False
        self.plan: Optional[Plan] = None
        self.decoded: Optional[Decoded] = None
        self.notes: List[str] = []

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            adapter.log("warn", "cancelled")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _svd(self) -> Optional[SvdInfo]:
        if not self.svd_path:
            return None
        data, problem = adapter.read_svd(self.svd_path)
        if data is None:
            self.notes.append(str(problem))
            adapter.log("warn", str(problem))
            return None
        try:
            return parse_svd(data, cancel_poll(self._cancelled))
        except ParseError as exc:
            text = f"the SVD file {self.svd_path} was not used: {exc}"
            self.notes.append(text)
            adapter.log("warn", text)
            return None

    def _pass1(self) -> Tuple[Image, Plan]:
        self._progress("Reading the view")
        image, warnings = adapter.image_from_view(self.bv)
        _log_warnings(warnings)
        self.notes += warnings
        svd = self._svd()
        existing = adapter.existing_state(self.bv, self._cancelled)
        plan = bringup.analyze(image, svd, self.options.core(), existing, cancel_poll(self._cancelled), self._progress)
        _log_warnings(plan.warnings)
        self.plan = plan
        return image, plan

    def _pass2(self, image: Image, plan: Plan) -> Tuple[Decoded, dict]:
        self._progress("Reading register writes")
        found = adapter.collect_accesses(self.bv, self._cancelled, self._progress)
        _log_warnings(found.warnings)
        self.notes += found.warnings
        decoded = bringup.finish(plan, image, found.events, found.bitband, cancel_poll(self._cancelled))
        _log_warnings(decoded.warnings)
        self.decoded = decoded
        return decoded, found.functions

    def _report(self, plan: Plan, decoded: Decoded, applied=(), force: bool = False) -> None:
        if not (force or self.options.show_report):
            return
        title = _title(self.bv)
        name = _file_name(self.bv)
        adapter.show_report(self.bv, title, report.markdown(plan, decoded, title, name, applied, self.notes),
                            report.plaintext(plan, decoded, title, name, applied, self.notes))


class BringUpTask(_Task):
    """Pass 1 (apply), wait for analysis, pass 2 (decode and apply), report."""

    def __init__(self, bv, svd_path: Optional[str] = None, options: Optional[Options] = None) -> None:
        super().__init__(bv, "bringing up the image", svd_path, options)
        self.summary: Optional[adapter.ApplySummary] = None

    def _run(self) -> None:
        image, plan = self._pass1()
        ours = adapter.previous_names(self.bv)
        name = _file_name(self.bv)
        if not plan.apply:
            primary = plan.primary
            suggested = primary.base_check.suggested_base if primary is not None else None
            _notify(f"The vector table of {name} does not fit its load address; nothing was changed. Reopen it "
                    f"with the load address {suggested:#x}." if suggested is not None else
                    f"The vector table of {name} does not fit its load address; nothing was changed.", level="warn")
            decoded = bringup.not_decoded(plan, "nothing was applied, so register writes were not decoded")
            self._report(plan, decoded)
            self.completed = True
            return
        self._progress("Applying pass 1")
        summary = adapter.apply_pass1(self.bv, plan, progress=self._progress, cancelled=self._cancelled, ours=ours)
        self.summary = summary
        if summary.cancelled:
            return
        # Remember the pass 1 names now: if the run stops before the end, the next run still knows they are its own.
        self._store(plan, bringup.not_decoded(plan, "register writes not decoded yet"), ours)
        if not self.options.decode_stores:
            decoded = bringup.not_decoded(plan, "decoding register writes is turned off (decodeStores)")
        else:
            self._progress("Waiting for analysis")
            finished = adapter.wait_for_analysis(self.bv, self._cancelled, self._progress)
            if not finished or self._cancelled():
                text = ("Cancelled while Binary Ninja was analyzing; the pass 1 changes stay (Undo reverts them) and "
                        "register writes were not decoded.")
                adapter.log("warn", text)
                self.notes.append(text)
                self._report(plan, bringup.not_decoded(plan, "cancelled"), summary.rows())
                return
            decoded, functions = self._pass2(image, plan)
            second = adapter.apply_pass2(self.bv, decoded, functions, cancelled=self._cancelled, ours=ours)
            summary = summary.add(second)
            self.summary = summary
            if second.cancelled:
                return
        self._store(plan, decoded, ours)
        self.decoded = decoded
        adapter.log("info", f"{name}: {len(plan.names) + len(decoded.names)} handlers named, "
                            f"{summary.functions} functions created, {len(plan.blocks) + len(decoded.blocks)} "
                            f"register blocks typed")
        self._report(plan, decoded, summary.rows())
        self.completed = True

    def _store(self, plan: Plan, decoded: Decoded, ours: dict) -> None:
        """Store the summary in the view, with the names of earlier runs this one did not list but kept."""
        adapter.store_state(self.bv, adapter.keep_earlier_names(self.bv, report.metadata_summary(plan, decoded), ours,
                                                                self.notes))


class ReportTask(_Task):
    """Pass 1 analysis and the register writes of the existing analysis; nothing is changed."""

    def __init__(self, bv, svd_path: Optional[str] = None, options: Optional[Options] = None) -> None:
        super().__init__(bv, "analyzing (no changes)", svd_path, options)

    def _run(self) -> None:
        image, plan = self._pass1()
        if self.options.decode_stores:
            decoded, _functions = self._pass2(image, plan)
        else:
            decoded = bringup.not_decoded(plan, "decoding register writes is turned off (decodeStores)")
        self.notes.append("Show Report (No Changes) changed nothing; Bring Up Image applies these results.")
        self._report(plan, decoded, force=True)
        self.completed = True


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def _usable(bv) -> bool:
    problem = adapter.view_problem(bv)
    if problem is not None:
        _notify(problem, level="warn")
        return False
    return True


def bring_up(bv) -> Optional[BringUpTask]:
    """Command: bring up the image (with the SVD file of the setting, if any)."""
    if not _usable(bv):
        return None
    return _launch(bv, lambda: BringUpTask(bv))  # type: ignore[return-value]


def bring_up_with_svd(bv) -> Optional[BringUpTask]:
    """Command: ask for an SVD file, then bring up the image with it."""
    if not _usable(bv):
        return None
    path = bn.get_open_filename_input("SVD file", "*.svd")
    if not path:
        return None
    return _launch(bv, lambda: BringUpTask(bv, svd_path=str(path)))  # type: ignore[return-value]


def show_report_command(bv) -> Optional[ReportTask]:
    """Command: report what Bring Up Image would find, without changing the view."""
    if not _usable(bv):
        return None
    return _launch(bv, lambda: ReportTask(bv))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


COMMANDS = (
    ("register", "Bring Up Image",
     "Find vector tables, name the handlers, map SRAM and core registers, decode VTOR/MPU/SAU programming",
     bring_up, _has_view),
    ("register", "Bring Up Image with SVD...",
     "Bring up the image with the CPU and interrupt names of a CMSIS-SVD file", bring_up_with_svd, _has_view),
    ("register", "Show Report (No Changes)", "Report what Bring Up Image finds without changing the view",
     show_report_command, _has_view),
)


def register() -> None:
    """Register settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
