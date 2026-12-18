"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "cortexm_bringup"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["get_open_filename_input", "show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register"],
    ("settings.py", "Settings"): ["register_group", "register_setting", "contains", "get_bool", "get_string",
                                  "get_integer", "set_bool", "set_string", "set_integer"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): [
        "read", "get_segment_at", "add_user_segment", "add_user_section", "get_sections_at", "create_user_function",
        "get_function_at", "get_symbol_at", "define_user_symbol", "define_user_type", "define_user_data_var",
        "get_data_var_at", "get_comment_at", "set_comment_at", "add_user_data_ref", "get_code_refs",
        "get_code_refs_from", "update_analysis_and_wait", "undoable_transaction", "begin_undo_actions",
        "commit_undo_actions", "revert_undo_actions", "store_metadata", "query_metadata", "show_markdown_report",
        "define_auto_symbol", "update_analysis", "get_functions_at", "remove_user_function"],
    ("function.py", "Function"): ["get_comment_at", "set_comment_at"],
    ("platform.py", "Platform"): ["get_associated_platform_by_address"],
    ("types.py", "StructureBuilder"): ["create", "insert"],
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "Type"): ["int", "array", "structure_type", "named_type_from_type", "named_type_from_registered_type"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["arch", "platform", "segments", "endianness", "file", "session_data",
                                      "functions", "analysis_progress", "entry_function", "entry_functions"],
    ("binaryview.py", "AnalysisProgress"): ["state", "count", "total"],
    ("binaryview.py", "Segment"): ["start", "end", "data_offset", "data_length", "readable", "writable",
                                   "executable"],
    ("binaryview.py", "Section"): ["name", "start", "end"],
    ("binaryview.py", "ReferenceSource"): ["function", "arch", "address"],
    ("binaryview.py", "CoreDataVariable"): ["type", "auto_discovered"],
    ("function.py", "Function"): ["start", "name", "symbol", "mlil", "arch", "comments", "auto", "platform",
                                  "has_user_annotations"],
    ("architecture.py", "Architecture"): ["name", "standalone_platform"],
    ("platform.py", "Platform"): ["name"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("types.py", "CoreSymbol"): ["auto", "name", "type"],
    ("mediumlevelil.py", "MediumLevelILInstruction"): ["operation", "size", "address", "value", "operands",
                                                      "detailed_operands"],
    ("mediumlevelil.py", "MediumLevelILStore"): ["dest", "src"],
    ("mediumlevelil.py", "MediumLevelILStoreStruct"): ["dest", "offset", "src"],
    ("mediumlevelil.py", "MediumLevelILLoad"): ["src"],
    ("mediumlevelil.py", "MediumLevelILLoadStruct"): ["src", "offset"],
    ("mediumlevelil.py", "MediumLevelILFunction"): ["instructions", "basic_blocks"],
    ("mediumlevelil.py", "MediumLevelILBasicBlock"): ["__iter__"],
    ("basicblock.py", "BasicBlock"): ["start", "end", "index", "incoming_edges", "outgoing_edges"],
    ("basicblock.py", "BasicBlockEdge"): ["type", "source", "target", "back_edge", "fall_through"],
    ("variable.py", "RegisterValue"): ["value", "type"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
}
ENUMS = ["Endianness", "MessageBoxButtonResult", "MessageBoxButtonSet", "MessageBoxIcon", "SegmentFlag",
         "SectionSemantics", "SymbolType", "SettingsScope", "StructureVariant", "MediumLevelILOperation",
         "RegisterValueType", "AnalysisState", "NamedTypeReferenceClass", "BranchType"]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    real = _class(_tree(module), cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assigned = {t.id for n in real.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert name in defined | annotated | assigned, f"{cls}.{name} is not defined by the real API"
    assert hasattr(getattr(fake, cls), name) or name in _fake_instance_attributes(cls), f"the fake {cls} lacks {name}"


def _fake_instance_attributes(cls):
    source = inspect.getsource(getattr(fake, cls))
    return {node.attr for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name) and node.value.id == "self"}


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def test_the_store_operations_and_constant_value_types():
    real = _class(_tree("enums.py"), "MediumLevelILOperation")
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body if isinstance(t, ast.Assign)}
    assert (values["MLIL_STORE"], values["MLIL_STORE_STRUCT"]) == (8, 9)
    real = _class(_tree("enums.py"), "RegisterValueType")
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body if isinstance(t, ast.Assign)}
    assert (values["ConstantValue"], values["ConstantPointerValue"]) == (2, 3)


def test_architecture_lookup_by_name():
    meta = _class(_tree("architecture.py"), "_ArchitectureMetaClass")
    assert "__getitem__" in {n.name for n in meta.body if isinstance(n, ast.FunctionDef)}
    assert type(fake.Architecture).__name__ == "_ArchitectureMetaClass"


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "Type",
                    "StructureBuilder", "Architecture", "MediumLevelILOperation", "RegisterValueType", "SegmentFlag",
                    "SectionSemantics", "log_info", "get_open_filename_input", "MediumLevelILInstruction",
                    "AnalysisState"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def test_bv_methods_the_plugin_calls_exist_in_the_real_api():
    """Every ``bv.<method>(...)`` (also through ``getattr(bv, "...")``) is a real BinaryView member."""
    real = _class(_tree("binaryview.py"), "BinaryView")
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and \
                    ((isinstance(node.args[0], ast.Name) and node.args[0].id == "bv") or
                     (isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "bv")):
                called.add(node.args[1].value)
    assert called and called <= defined, called - defined
    assert {"add_user_segment", "create_user_function", "update_analysis", "get_functions_at",
            "remove_user_function"} <= called


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` and ``self.bv.<method>(...)`` calls fit."""
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "get_open_filename_input": ("interaction.py", None, "get_open_filename_input"),
        "Symbol": ("types.py", "Symbol", "__init__"),
        "Settings": ("settings.py", "Settings", "__init__"),
    }
    bv_methods = {name: ("binaryview.py", "BinaryView", name) for name in CLASS_METHODS[("binaryview.py", "BinaryView")]}
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            name = node.func.attr
            if isinstance(owner, ast.Name) and owner.id == "bn" and name in targets:
                module, cls, function = targets[name]
            elif ((isinstance(owner, ast.Attribute) and owner.attr == "bv") or
                  (isinstance(owner, ast.Name) and owner.id == "bv")) and name in bv_methods:
                module, cls, function = bv_methods[name]
            else:
                continue
            seen.add(name)
            body = _class(_tree(module), cls).body if cls else _tree(module).body
            real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
            params = [p for p in _real_params(real) if p != "handle"]
            assert len(node.args) <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"show_message_box", "get_open_filename_input", "Symbol", "add_user_section", "define_user_data_var",
            "remove_user_function", "create_user_function", "update_analysis", "get_functions_at"} <= seen


def test_type_builders_the_adapter_calls():
    real = _class(_tree("types.py"), "Type")
    methods = {n.name: n for n in real.body if isinstance(n, ast.FunctionDef)}
    assert _real_params(methods["array"]) == ["type", "count"]
    assert _real_params(methods["int"])[:2] == ["width", "sign"]
    assert _real_params(methods["structure_type"]) == ["structure"]
    assert _real_params(methods["named_type_from_type"]) == ["name", "type"]
    assert _real_params(methods["named_type_from_registered_type"]) == ["view", "name"]
    assert "bn.Type.named_type_from_registered_type(self.bv, name)" in (PACKAGE / "bn_adapter.py").read_text(
        encoding="utf-8")
    builder = {n.name: n for n in _class(_tree("types.py"), "StructureBuilder").body if isinstance(n, ast.FunctionDef)}
    assert "width" in _real_params(builder["create"]) and _real_params(builder["insert"])[:3] == ["offset", "type", "name"]
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert "bn.StructureBuilder.create(width=size)" in adapter and "builder.insert(field.offset, member, field.name)" in adapter
