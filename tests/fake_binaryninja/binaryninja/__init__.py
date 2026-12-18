"""Offline stand-in for the parts of the Binary Ninja Python API used by this plugin (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_api_conformance.py`` when an installation is present)
so that wrong argument lists fail here as they would in the product.
Module-level lists record what the plugin did; ``reset()`` clears every piece
of shared state between tests.

The view models segments and sections (a section must lie inside a segment),
functions per platform (user or found by analysis, and the Mapped view's entry
function, which like Binary Ninja's is not ``auto``: the entry point is
created as a user function), user and auto symbols, structure types built with
``StructureBuilder`` and named references to them, data variables, data
references, address and function comments, metadata (stored as Binary Ninja
stores it: integers unsigned), undo (an exception inside a transaction
restores the previous state), asynchronous analysis with its progress
states, code references (recorded, as in Binary Ninja 6.0, only for
addresses a segment maps), and MLIL functions made of basic blocks with
edges, whose instructions (stores, loads, assignments, conditions) nest
expressions that carry ``RegisterValue`` objects.

``RUNNING_TASKS`` lists the background tasks that were created and not
finished, as the core's task list does: a task is registered when it is
constructed, not when it starts.
"""

from __future__ import annotations

import enum
import json
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# --------------------------------------------------------------------------- enums (names and values of the public API)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


class StructureVariant(enum.IntEnum):
    ClassStructureType = 0
    StructStructureType = 1
    UnionStructureType = 2


class NamedTypeReferenceClass(enum.IntEnum):
    UnknownNamedTypeClass = 0
    TypedefNamedTypeClass = 1
    ClassNamedTypeClass = 2
    StructNamedTypeClass = 3
    UnionNamedTypeClass = 4
    EnumNamedTypeClass = 5


class AnalysisState(enum.IntEnum):
    InitialState = 0
    HoldState = 1
    IdleState = 2
    DiscoveryState = 3
    DisassembleState = 4
    AnalyzeState = 5
    ExtendedAnalyzeState = 6


class BranchType(enum.IntEnum):
    UnconditionalBranch = 0
    FalseBranch = 1
    TrueBranch = 2
    CallDestination = 3
    FunctionReturn = 4
    SystemCall = 5
    IndirectBranch = 6
    ExceptionBranch = 7
    UnresolvedBranch = 127
    UserDefinedBranch = 128


class MediumLevelILOperation(enum.IntEnum):
    MLIL_NOP = 0
    MLIL_SET_VAR = 1
    MLIL_SET_VAR_FIELD = 2
    MLIL_SET_VAR_SPLIT = 3
    MLIL_ASSERT = 4
    MLIL_FORCE_VER = 5
    MLIL_LOAD = 6
    MLIL_LOAD_STRUCT = 7
    MLIL_STORE = 8
    MLIL_STORE_STRUCT = 9
    MLIL_VAR = 10
    MLIL_VAR_FIELD = 11
    MLIL_VAR_SPLIT = 12
    MLIL_ADDRESS_OF = 13
    MLIL_ADDRESS_OF_FIELD = 14
    MLIL_PASS_BY_REF = 15
    MLIL_RETURN_BY_REF = 16
    MLIL_CONST = 17
    MLIL_CONST_PTR = 19
    MLIL_ADD = 23
    MLIL_CALL = 56
    MLIL_RET = 64
    MLIL_IF = 66
    MLIL_GOTO = 67
    MLIL_CMP_E = 68


class RegisterValueType(enum.IntEnum):
    UndeterminedValue = 0
    EntryValue = 1
    ConstantValue = 2
    ConstantPointerValue = 3
    ExternalPointerValue = 4
    StackFrameOffset = 5


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False}
RUNNING_TASKS: List[Any] = []  # BackgroundTask objects created and not finished


def queue_response(function: str, value: Any) -> None:
    """Script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def reset() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    STATE["ui"] = False
    RUNNING_TASKS.clear()
    PluginCommand.reset()
    Settings.reset()


# --------------------------------------------------------------------------- logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        if "enum" in props and props.get("default") not in props["enum"]:
            raise ValueError(f"setting {key} has a default outside its enum")
        if props["type"] == "number" and not props.get("minValue", 0) <= props["default"] <= \
                props.get("maxValue", props["default"]):
            raise ValueError(f"setting {key} has a default outside its range")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, resource, "string"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource, "number")

    def set_string(self, key: str, value: str, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource, "string")


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    """Constructing a task registers it with the core (``RUNNING_TASKS``); ``finish()`` removes it."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]
        RUNNING_TASKS.append(self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True
        if self in RUNNING_TASKS:
            RUNNING_TASKS.remove(self)

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def get_open_filename_input(prompt: str, ext: str = "") -> Optional[str]:
    return _answer("get_open_filename_input", (prompt, ext))


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


# --------------------------------------------------------------------------- architectures and platforms


class _ArchitectureMetaClass(type):
    def __getitem__(cls, name: str) -> "Architecture":
        found = _ARCHITECTURES.get(name)
        if found is None:
            raise KeyError(f"'{name}' is not a valid architecture")
        return found

    def __contains__(cls, name: object) -> bool:
        return isinstance(name, str) and name in _ARCHITECTURES


class Architecture(metaclass=_ArchitectureMetaClass):
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness
        self._standalone: Optional[Platform] = None

    @property
    def standalone_platform(self) -> "Platform":
        if self._standalone is None:
            self._standalone = Platform(self.name, self)
        return self._standalone

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    def __init__(self, name: str, arch: Optional[Architecture] = None) -> None:
        self.name = name
        self.arch = arch

    def get_associated_platform_by_address(self, addr: int) -> Tuple["Platform", int]:
        """ARM views switch to Thumb for odd addresses (and clear the Thumb bit), as Binary Ninja does."""
        name = self.arch.name if self.arch is not None else ""
        if name in ("armv7", "thumb2"):
            return (Architecture["thumb2"] if addr & 1 else Architecture["armv7"]).standalone_platform, addr & ~1
        if name in ("armv7eb", "thumb2eb"):
            return (Architecture["thumb2eb"] if addr & 1 else Architecture["armv7eb"]).standalone_platform, addr & ~1
        return self, addr

    def __repr__(self) -> str:
        return f"<platform: {self.name}>"


_ARCHITECTURES: Dict[str, Architecture] = {
    name: Architecture(name, size, order) for name, size, order in (
        ("x86_64", 8, Endianness.LittleEndian), ("aarch64", 8, Endianness.LittleEndian),
        ("armv7", 4, Endianness.LittleEndian), ("thumb2", 4, Endianness.LittleEndian),
        ("armv7eb", 4, Endianness.BigEndian), ("thumb2eb", 4, Endianness.BigEndian),
        ("ppc", 4, Endianness.BigEndian))
}


# --------------------------------------------------------------------------- types


class QualifiedName:
    """Just enough of ``types.QualifiedName``: hashable, compares equal to its string form."""

    def __init__(self, name: Any = None) -> None:
        if isinstance(name, QualifiedName):
            self.name = list(name.name)
        elif isinstance(name, (list, tuple)):
            self.name = [str(n) for n in name]
        else:
            self.name = [] if name is None else [str(name)]

    def __str__(self) -> str:
        return "::".join(self.name)

    def __repr__(self) -> str:
        return repr(str(self))

    def __hash__(self) -> int:
        return hash(str(self))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QualifiedName):
            return self.name == other.name
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented


class Type:
    """A type: ``kind`` is ``int``, ``array``, ``struct`` or ``named``; ``width`` its size in bytes.

    Named references render as Binary Ninja 6.0 renders them: a typedef
    reference (``named_type_from_type``) as its bare name, a reference to a
    registered structure (``named_type_from_registered_type``, and what a
    data variable typed with it shows) as ``struct <name>``.
    """

    def __init__(self, kind: str, width: int, text: str, members: Sequence[Tuple[int, str, "Type"]] = (),
                 target: Optional["Type"] = None, count: int = 0,
                 named_type_class: Optional[NamedTypeReferenceClass] = None) -> None:
        self.kind = kind
        self.width = width
        self.text = text
        self.members = list(members)  # (offset, name, type)
        self.target = target
        self.count = count
        self.named_type_class = named_type_class

    def immutable_copy(self) -> "Type":
        return self

    @staticmethod
    def int(width: int, sign: bool = True, alternate_name: str = "") -> "Type":
        if width not in (1, 2, 4, 8, 16):
            raise ValueError("unsupported integer width")
        return Type("int", width, alternate_name or f"{'' if sign else 'u'}int{8 * width}_t")

    @staticmethod
    def array(type: "Type", count: int) -> "Type":
        if not isinstance(type, Type) or not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise TypeError("Type.array needs a Type and a count")
        return Type("array", type.width * count, f"{type.text}[{count:#x}]", target=type, count=count)

    @staticmethod
    def structure_type(structure: "StructureBuilder") -> "Type":
        if not isinstance(structure, StructureBuilder):
            raise TypeError("Type.structure_type needs a StructureBuilder")
        return Type("struct", structure.width, "struct", sorted(structure.members, key=lambda m: m[0]))

    @staticmethod
    def named_type_from_type(name: Any, type: "Type") -> "Type":
        """A typedef reference with a fresh type id (``str()`` is the bare name, as in Binary Ninja 6.0)."""
        if not isinstance(type, Type):
            raise TypeError("named_type_from_type needs a Type")
        return Type("named", type.width, str(QualifiedName(name)), target=type,
                    named_type_class=NamedTypeReferenceClass.TypedefNamedTypeClass)

    @staticmethod
    def named_type_from_registered_type(view: "BinaryView", name: Any) -> "Type":
        """A reference to the type registered in ``view`` under ``name``."""
        registered = view.user_types.get(QualifiedName(name))
        if registered is None:
            return Type("named", 0, str(QualifiedName(name)),
                        named_type_class=NamedTypeReferenceClass.UnknownNamedTypeClass)
        if registered.kind == "struct":
            return Type("named", registered.width, f"struct {QualifiedName(name)}", target=registered,
                        named_type_class=NamedTypeReferenceClass.StructNamedTypeClass)
        return Type("named", registered.width, str(QualifiedName(name)), target=registered,
                    named_type_class=NamedTypeReferenceClass.TypedefNamedTypeClass)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"


class StructureBuilder:
    def __init__(self, packed: bool = False) -> None:
        self.packed = packed
        self._members: List[Tuple[int, str, Type]] = []
        self._width = 0

    @classmethod
    def create(cls, members: Optional[Sequence[Any]] = None,
               type: StructureVariant = StructureVariant.StructStructureType, packed: bool = False,
               width: Optional[int] = None, platform: Optional[Platform] = None,
               confidence: int = 255) -> "StructureBuilder":
        builder = cls(packed)
        if width is not None:
            if not isinstance(width, int) or width < 0:
                raise TypeError("the structure width must be a non-negative integer")
            builder._width = width
        for member_type, name in members or ():
            builder.insert(builder._width, member_type, name)
        return builder

    @property
    def width(self) -> int:
        return self._width

    @property
    def members(self) -> List[Tuple[int, str, Type]]:
        return list(self._members)

    def insert(self, offset: int, type: Type, name: str = "", overwrite_existing: bool = True,
               access: Any = None, scope: Any = None, bit_position: int = 0, bit_width: int = 0) -> None:
        if not isinstance(type, Type) or not isinstance(offset, int) or offset < 0 or not isinstance(name, str):
            raise TypeError("insert needs an offset, a Type and a name")
        end = offset + type.width
        clashing = [m for m in self._members if m[0] < end and offset < m[0] + m[2].width]
        if clashing and not overwrite_existing:
            return
        self._members = [m for m in self._members if m not in clashing] + [(offset, name, type)]
        self._width = max(self._width, end)


# --------------------------------------------------------------------------- symbols, segments, sections


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}{' (auto)' if self.auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


def auto_symbol(sym_type: SymbolType, addr: int, name: str) -> CoreSymbol:
    """Test helper: a symbol as analysis or a loader would create it."""
    return CoreSymbol(sym_type, addr, name, auto=True)


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable,
                 data_length: Optional[int] = None, data_offset: int = 0) -> None:
        self._start = start
        self._length = length
        self._data_length = length if data_length is None else data_length  # the file-backed part
        self._data_offset = data_offset
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def data_length(self) -> int:
        return self._data_length

    @property
    def data_offset(self) -> int:
        return self._data_offset

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    def __repr__(self) -> str:
        return f"<segment: {self.start:#x}-{self.end:#x}>"


class AnalysisProgress:
    def __init__(self, state: AnalysisState, count: int, total: int) -> None:
        self.state = state
        self.count = count
        self.total = total

    def __str__(self) -> str:
        if self.state == AnalysisState.AnalyzeState:
            return f"Analyzing ({self.count}/{self.total})"
        return self.state.name.replace("State", "")


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self._name = name
        self._start = start
        self._length = length
        self._semantics = semantics

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> int:
        return self._start

    @property
    def length(self) -> int:
        return self._length

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def semantics(self) -> SectionSemantics:
        return self._semantics


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id


class CoreDataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = False) -> None:
        self.address = address
        self.type = type_obj
        self.auto_discovered = auto_discovered


class DataVariable(CoreDataVariable):
    """What ``BinaryView.get_data_var_at`` returns."""


# --------------------------------------------------------------------------- MLIL


class RegisterValue:
    def __init__(self, value: int = 0, offset: int = 0, type: RegisterValueType = RegisterValueType.UndeterminedValue,
                 confidence: int = 255, size: int = 0) -> None:
        self.value = value
        self.offset = offset
        self.type = type
        self.confidence = confidence
        self.size = size


class Variable:
    """A variable of an IL function (only its name matters here)."""

    def __init__(self, name: str = "r0") -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<var {self.name}>"


class MediumLevelILInstruction:
    """An MLIL expression: ``operation``, ``address``, ``size``, the dataflow ``value`` and its operands.

    ``operands`` lists the operands as Binary Ninja's ``operands`` property
    does: sub-expressions are instructions, other operands are variables,
    integers or lists.
    """

    def __init__(self, operation: MediumLevelILOperation, address: int = 0, size: int = 4,
                 value: Optional[RegisterValue] = None, operands: Sequence[Any] = ()) -> None:
        self._operation = operation
        self._address = address
        self._size = size
        self._value = value if value is not None else RegisterValue()
        self._operands = list(operands)

    @property
    def operation(self) -> MediumLevelILOperation:
        return self._operation

    @property
    def address(self) -> int:
        return self._address

    @property
    def size(self) -> int:
        return self._size

    @property
    def value(self) -> RegisterValue:
        return self._value

    @property
    def detailed_operands(self) -> List[Tuple[str, Any, str]]:
        return [(f"operand{index}", operand, type(operand).__name__) for index, operand in enumerate(self._operands)]

    @property
    def operands(self) -> List[Any]:
        return [operand for _name, operand, _kind in self.detailed_operands]


class MediumLevelILStore(MediumLevelILInstruction):
    def __init__(self, dest: MediumLevelILInstruction, src: MediumLevelILInstruction, address: int = 0,
                 size: int = 4) -> None:
        super().__init__(MediumLevelILOperation.MLIL_STORE, address, size, operands=(dest, src))
        self._dest = dest
        self._src = src

    @property
    def dest(self) -> MediumLevelILInstruction:
        return self._dest

    @property
    def src(self) -> MediumLevelILInstruction:
        return self._src


class MediumLevelILStoreStruct(MediumLevelILInstruction):
    def __init__(self, dest: MediumLevelILInstruction, offset: int, src: MediumLevelILInstruction, address: int = 0,
                 size: int = 4) -> None:
        super().__init__(MediumLevelILOperation.MLIL_STORE_STRUCT, address, size, operands=(dest, offset, src))
        self._dest = dest
        self._offset = offset
        self._src = src

    @property
    def dest(self) -> MediumLevelILInstruction:
        return self._dest

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def src(self) -> MediumLevelILInstruction:
        return self._src


class MediumLevelILLoad(MediumLevelILInstruction):
    def __init__(self, src: MediumLevelILInstruction, address: int = 0, size: int = 4) -> None:
        super().__init__(MediumLevelILOperation.MLIL_LOAD, address, size, operands=(src,))
        self._src = src

    @property
    def src(self) -> MediumLevelILInstruction:
        return self._src


class MediumLevelILLoadStruct(MediumLevelILInstruction):
    def __init__(self, src: MediumLevelILInstruction, offset: int, address: int = 0, size: int = 4) -> None:
        super().__init__(MediumLevelILOperation.MLIL_LOAD_STRUCT, address, size, operands=(src, offset))
        self._src = src
        self._offset = offset

    @property
    def src(self) -> MediumLevelILInstruction:
        return self._src

    @property
    def offset(self) -> int:
        return self._offset


class BasicBlockEdge:
    """An edge between two basic blocks (``type``, ``source``, ``target``, ``back_edge``, ``fall_through``)."""

    def __init__(self, type: BranchType, source: "BasicBlock", target: "BasicBlock",
                 back_edge: bool = False, fall_through: bool = False) -> None:
        self.type = type
        self.source = source
        self.target = target
        self.back_edge = back_edge
        self.fall_through = fall_through


class BasicBlock:
    """A basic block: ``start`` and ``end``, its ``index`` and its incoming and outgoing edges."""

    def __init__(self, index: int, start: int, end: int) -> None:
        self._index = index
        self._start = start
        self._end = end
        self._incoming: List[BasicBlockEdge] = []
        self._outgoing: List[BasicBlockEdge] = []

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._end

    @property
    def index(self) -> int:
        return self._index

    @property
    def incoming_edges(self) -> List[BasicBlockEdge]:
        return list(self._incoming)

    @property
    def outgoing_edges(self) -> List[BasicBlockEdge]:
        return list(self._outgoing)



class MediumLevelILBasicBlock(BasicBlock):
    """Instructions ``start`` to ``end`` (indexes) of an MLIL function."""

    def __init__(self, function: "MediumLevelILFunction", index: int, start: int, end: int) -> None:
        super().__init__(index, start, end)
        self._il_function = function

    def __iter__(self) -> Iterator[MediumLevelILInstruction]:
        for index in range(self._start, self._end):
            yield self._il_function.instruction(index)


class MediumLevelILFunction:
    """``blocks`` are ``(start, end)`` instruction index ranges (default: one block), ``edges`` pairs of block
    indexes; ``basic_blocks`` lists the blocks in index order, as Binary Ninja does."""

    def __init__(self, instructions: Sequence[MediumLevelILInstruction] = (),
                 blocks: Optional[Sequence[Tuple[int, int]]] = None, edges: Sequence[Tuple[int, int]] = ()) -> None:
        self._instructions = list(instructions)
        ranges = list(blocks) if blocks is not None else ([(0, len(self._instructions))] if self._instructions else [])
        self._blocks = [MediumLevelILBasicBlock(self, index, lo, hi) for index, (lo, hi) in enumerate(ranges)]
        for source, target in edges:
            edge = BasicBlockEdge(BranchType.UnconditionalBranch, self._blocks[source], self._blocks[target],
                                  back_edge=target <= source)
            self._blocks[source]._outgoing.append(edge)
            self._blocks[target]._incoming.append(edge)

    def instruction(self, index: int) -> MediumLevelILInstruction:
        return self._instructions[index]

    @property
    def basic_blocks(self) -> List[MediumLevelILBasicBlock]:
        return list(self._blocks)

    @property
    def instructions(self) -> Iterator[MediumLevelILInstruction]:
        for block in self._blocks:
            yield from block


def mlil_value(value: Optional[int], pointer: bool = False, address: int = 0) -> MediumLevelILInstruction:
    """Test helper: an expression whose dataflow value is the constant ``value`` (``None``: undetermined)."""
    if value is None:
        return MediumLevelILInstruction(MediumLevelILOperation.MLIL_VAR, address, 4, RegisterValue(), (Variable(),))
    if pointer:
        return MediumLevelILInstruction(MediumLevelILOperation.MLIL_CONST_PTR, address, 4,
                                        RegisterValue(value, 0, RegisterValueType.ConstantPointerValue), (value,))
    return MediumLevelILInstruction(MediumLevelILOperation.MLIL_CONST, address, 4,
                                    RegisterValue(value, 0, RegisterValueType.ConstantValue), (value,))


def mlil_store(address: int, dest: Optional[int], value: Optional[int], size: int = 4,
               struct_offset: Optional[int] = None) -> MediumLevelILInstruction:
    """Test helper: ``[dest] = value`` (or ``[dest + struct_offset].size = value``) at ``address``."""
    if struct_offset is None:
        return MediumLevelILStore(mlil_value(dest, True, address), mlil_value(value, False, address), address, size)
    return MediumLevelILStoreStruct(mlil_value(dest, True, address), struct_offset,
                                    mlil_value(value, False, address), address, size)


def mlil_load(address: int, source: Optional[int], size: int = 4,
              struct_offset: Optional[int] = None) -> MediumLevelILInstruction:
    """Test helper: the expression ``[source].size`` (or ``[source + struct_offset].size``)."""
    if struct_offset is None:
        return MediumLevelILLoad(mlil_value(source, True, address), address, size)
    return MediumLevelILLoadStruct(mlil_value(source, True, address), struct_offset, address, size)


def mlil_set_var(address: int, src: MediumLevelILInstruction) -> MediumLevelILInstruction:
    """Test helper: ``r0 = src``."""
    return MediumLevelILInstruction(MediumLevelILOperation.MLIL_SET_VAR, address, src.size, operands=(Variable(), src))


def mlil_if(address: int, left: MediumLevelILInstruction, right: Optional[int] = 0) -> MediumLevelILInstruction:
    """Test helper: ``if (left == right) then 1 else 2``."""
    condition = MediumLevelILInstruction(MediumLevelILOperation.MLIL_CMP_E, address, 0,
                                         operands=(left, mlil_value(right, False, address)))
    return MediumLevelILInstruction(MediumLevelILOperation.MLIL_IF, address, 0, operands=(condition, 1, 2))


# --------------------------------------------------------------------------- functions and references


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Optional[Platform] = None,
                 auto: bool = False) -> None:
        self._view = view
        self._start = start
        self._platform = platform
        self._auto = auto
        #: Test setup: whether the user changed the function (its type, variables, ...).
        self.user_annotations = False
        self.comments: Dict[int, str] = {}
        self._mlil: Optional[MediumLevelILFunction] = None

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def arch(self) -> Optional[Architecture]:
        return self._platform.arch if self._platform is not None else self._view.arch

    @property
    def auto(self) -> bool:
        """Whether analysis found the function (False for user functions and for the view's entry function)."""
        return self._auto

    @property
    def has_user_annotations(self) -> bool:
        """Whether the function has ever been changed by the user."""
        return self.user_annotations

    @property
    def mlil(self) -> Optional[MediumLevelILFunction]:
        return self._mlil

    def set_fake_mlil(self, instructions: Sequence[MediumLevelILInstruction],
                      blocks: Optional[Sequence[Tuple[int, int]]] = None, edges: Sequence[Tuple[int, int]] = ()) -> None:
        """Test helper (not part of the real API): the MLIL analysis produced for this function."""
        self._mlil = MediumLevelILFunction(instructions, blocks, edges)

    @property
    def symbol(self) -> CoreSymbol:
        found = self._view.get_symbol_at(self._start)
        return found if found is not None else auto_symbol(SymbolType.FunctionSymbol, self._start,
                                                           f"sub_{self._start:x}")

    @property
    def name(self) -> str:
        return self.symbol.name

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._view.mutations.append(("function_comment", addr))
        self.comments[addr] = comment

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


class ReferenceSource:
    def __init__(self, function: Optional[Function], arch: Optional[Architecture], address: int) -> None:
        self.function = function
        self.arch = arch
        self.address = address

    def __repr__(self) -> str:
        return f"<ref: {self.address:#x}>"


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _unsigned(value: Any) -> Any:
    """``value`` as Binary Ninja stores it: ``Metadata(int)`` is unsigned unless asked otherwise."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value & 0xFFFFFFFFFFFFFFFF
    if isinstance(value, (list, tuple)):
        return [_unsigned(item) for item in value]
    if isinstance(value, dict):
        return {key: _unsigned(item) for key, item in value.items()}
    return value


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


# --------------------------------------------------------------------------- the view


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` used by the plugin."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, segments: Optional[Sequence[Segment]] = None,
                 sections: Optional[Sequence[Section]] = None, view_type: str = "Mapped",
                 filename: str = "firmware.bin") -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch if arch is not None else Architecture()
        self.platform = platform if platform is not None else self.arch.standalone_platform
        self.view_type = view_type
        self.file = FileMetadata(filename)
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self._sections = {s.name: s for s in (sections or [])}
        self.comments: Dict[int, str] = {}
        self._functions: Dict[Tuple[int, str], Function] = {}
        self._entry_keys: List[Tuple[int, str]] = []
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, CoreSymbol] = {}
        self._metadata: Dict[str, Any] = {}
        self.user_types: Dict[QualifiedName, Type] = {}
        self.data_vars: Dict[int, DataVariable] = {}
        self.data_refs: List[Tuple[int, int]] = []
        self.code_refs: List[Tuple[ReferenceSource, int]] = []  # (source, target): analysis results, test setup
        self.undo_groups = 0
        self.open_undo: Optional[str] = None
        self.mutations: List[tuple] = []
        self.reads: List[tuple] = []
        self.reverted = 0
        self.analysis_waits = 0
        self.analysis_hook: Optional[Callable[["BinaryView"], None]] = None
        #: Progress states the next polls of ``analysis_progress`` report (then idle).
        self.analysis_states: List[AnalysisState] = []
        self._session: Dict[str, Any] = {}
        self._snapshots: List[tuple] = []

    # -- state snapshots for revert
    def _snapshot(self) -> tuple:
        return (dict(self._user_symbols), dict(self.comments), dict(self._functions),
                {k: dict(f.comments) for k, f in self._functions.items()}, dict(self.user_types),
                dict(self.data_vars), list(self.data_refs), dict(self._metadata), list(self._segments),
                dict(self._sections))

    def _restore(self, snap: tuple) -> None:
        (self._user_symbols, self.comments, self._functions, comments, self.user_types, self.data_vars,
         self.data_refs, self._metadata, self._segments, self._sections) = snap
        for key, func in self._functions.items():
            func.comments = dict(comments.get(key, {}))
        self.reverted += 1

    @property
    def session_data(self) -> Dict[str, Any]:
        return self._session

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    def read(self, addr: int, length: int) -> bytes:
        self.reads.append((addr, length))
        lo = max(addr, self._start) - self._start
        hi = min(addr + length, self.end) - self._start
        return bytes(self._data[lo:hi]) if hi > lo and addr >= self._start else b""

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        return next((s for s in self._segments if s.start <= addr < s.end), None)

    def get_sections_at(self, addr: int) -> List[Section]:
        return [s for s in self._sections.values() if s.start <= addr < s.end]

    def add_user_segment(self, start: int, length: int, data_offset: int, data_length: int,
                         flags: SegmentFlag) -> None:
        for value in (start, length, data_offset, data_length):
            if not isinstance(value, int) or value < 0:
                raise TypeError("add_user_segment needs non-negative integers")
        self._segments.append(Segment(start, length, int(flags), data_length, data_offset))
        self.mutations.append(("segment", start))

    def add_user_section(self, name: str, start: int, length: int,
                         semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics, type: str = "",
                         align: int = 1, entry_size: int = 1, linked_section: str = "", info_section: str = "",
                         info_data: int = 0) -> None:
        if not any(s.start <= start and start + length <= s.end for s in self._segments):
            raise ValueError("a section must lie inside a segment")
        self._sections[name] = Section(name, start, length, semantics)
        self.mutations.append(("section", start))

    # -- functions
    @property
    def functions(self) -> List[Function]:
        return [self._functions[k] for k in sorted(self._functions)]

    def add_fake_function(self, start: int, platform: Optional[Platform] = None, entry: bool = False) -> Function:
        """Test helper (not part of the real API): a function found by analysis, or with ``entry`` the view's entry
        function, which Binary Ninja creates as a user function (``auto`` is False)."""
        platform = platform if platform is not None else Architecture["thumb2"].standalone_platform
        func = Function(self, start, platform, auto=not entry)
        self._functions[(start, platform.name)] = func
        if entry:
            self._entry_keys.append((start, platform.name))
        return func

    @property
    def entry_function(self) -> Optional[Function]:
        return next(iter(self.entry_functions), None)

    @property
    def entry_functions(self) -> List[Function]:
        return [self._functions[key] for key in self._entry_keys if key in self._functions]

    def get_functions_at(self, addr: int) -> List[Function]:
        return [f for (a, _p), f in sorted(self._functions.items()) if a == addr]

    def remove_user_function(self, func: Function) -> None:
        key = next((k for k, f in self._functions.items() if f is func), None)
        if key is None:
            raise ValueError("the function is not in this view")
        del self._functions[key]
        self.mutations.append(("remove_function", func.start))

    def create_user_function(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        platform = plat if plat is not None else self.platform
        if addr & 1 and platform is not None and platform.arch is not None and "thumb" in platform.arch.name:
            raise ValueError("Thumb functions start at even addresses")
        func = Function(self, addr, platform)
        self._functions[(addr, platform.name if platform is not None else "")] = func
        self.mutations.append(("function", addr))
        return func

    def get_function_at(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        if plat is not None:
            return self._functions.get((addr, plat.name))
        return next((f for (a, _p), f in sorted(self._functions.items()) if a == addr), None)

    def get_functions_containing(self, addr: int, plat: Optional[Platform] = None) -> List[Function]:
        found = self.get_function_at(addr, plat)
        return [found] if found is not None else []

    # -- references
    def add_code_ref(self, function: Function, site: int, target: int) -> None:
        """Test helper (not part of the real API): code at ``site`` in ``function`` references ``target``."""
        self.code_refs.append((ReferenceSource(function, function.arch, site), target))

    def get_code_refs(self, addr: int, length: Optional[int] = None,
                      max_items: Optional[int] = None) -> Iterator[ReferenceSource]:
        """Binary Ninja 6.0 records no code reference to an address that no segment maps."""
        end = addr + (length if length is not None else 1)
        found = [source for source, target in self.code_refs
                 if addr <= target < end and self.get_segment_at(target) is not None]
        yield from found[:max_items] if max_items is not None else found

    def get_code_refs_from(self, addr: int, func: Optional[Function] = None, arch: Optional[Architecture] = None,
                           length: Optional[int] = None) -> List[int]:
        return [target for source, target in self.code_refs
                if source.address == addr and (func is None or source.function is func)
                and self.get_segment_at(target) is not None]

    def add_user_data_ref(self, from_addr: int, to_addr: int) -> None:
        self.data_refs.append((from_addr, to_addr))
        self.mutations.append(("data_ref", from_addr))

    # -- analysis (the hook stands for what analysis finds; it runs when an update is requested)
    def update_analysis(self) -> None:
        """Requests an update: the hook runs, and the next poll of ``analysis_progress`` reports it as busy."""
        self.analysis_waits += 1
        if not self.analysis_states:
            self.analysis_states = [AnalysisState.AnalyzeState]
        if self.analysis_hook is not None:
            self.analysis_hook(self)

    def update_analysis_and_wait(self) -> None:
        self.update_analysis()
        self.analysis_states = []

    @property
    def analysis_progress(self) -> "AnalysisProgress":
        state = self.analysis_states.pop(0) if self.analysis_states else AnalysisState.IdleState
        return AnalysisProgress(state, 1, 2)

    # -- symbols
    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym.auto = True
        self._auto_symbols[sym.address] = sym

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return self._user_symbols.get(addr) or self._auto_symbols.get(addr)

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(_unsigned(md)))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    # -- comments
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.mutations.append(("comment", addr))
        self.comments[addr] = comment

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    @contextmanager
    def undoable_transaction(self):
        self.undo_groups += 1
        self.open_undo = "transaction"
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise
        finally:
            self.open_undo = None

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.open_undo = f"undo-{self.undo_groups}"
        self._snapshots.append(self._snapshot())
        return self.open_undo

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        self.open_undo = None
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        self.open_undo = None
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- types and data
    def define_user_type(self, name: Any, type_obj: Any) -> None:
        if not isinstance(type_obj, Type):
            raise TypeError("define_user_type needs a Type")
        self.user_types[QualifiedName(name)] = type_obj
        self.mutations.append(("type", str(QualifiedName(name))))

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if not isinstance(var_type, Type):
            raise TypeError("define_user_data_var needs a Type")
        if var_type.kind == "named" and QualifiedName(var_type.text.replace("struct ", "", 1)) not in self.user_types:
            raise ValueError(f"{var_type.text} is not defined")
        self.data_vars[addr] = DataVariable(addr, var_type, False)
        self.mutations.append(("data_var", addr))
        if name is not None:
            self.define_user_symbol(name if isinstance(name, CoreSymbol)
                                    else Symbol(SymbolType.DataSymbol, addr, name))
        return self.data_vars[addr]

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self.data_vars.get(addr)

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


FakeBinaryView = BinaryView
