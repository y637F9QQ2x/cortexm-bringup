"""Reports (Markdown and plain text), comment helpers and the summary stored in the view's metadata."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .arch import COMMENT_PREFIX, MAX_IRQS, bitband_absent_reason, bitband_applies, region_name
from .model import APPLY, BASE_MISMATCH, CANDIDATE, Decoded, Plan, VectorTable
from .naming import Spans, format_slots
from .programming import size_text
from .vectors import MAX_TABLES, SYSTEM_WORDS

__all__ = ["COMMENT_PREFIX", "MAX_HANDLERS", "MAX_ROWS", "METADATA_FORMAT", "METADATA_VERSION", "comment_line",
           "markdown", "md_escape", "merge_comment", "metadata_summary", "plain", "plaintext", "strip_comment"]

#: Rows of one report table before the rest are counted.
MAX_ROWS = 512
#: Handler names remembered in the view's metadata: every name one run can give, so none is ever cut.  A run names at
#: most :data:`~.vectors.MAX_TABLES` tables (those found through VTOR count toward the same limit), and a table names
#: at most one target per entry (16 system entries and :data:`~.arch.MAX_IRQS` interrupts).
MAX_HANDLERS = MAX_TABLES * (SYSTEM_WORDS + MAX_IRQS)
#: Longest text from the image (names, descriptions) shown in a report cell, a comment or the metadata.
MAX_SHOWN = 256
METADATA_FORMAT = "cortexm-bringup"
METADATA_VERSION = 1
_MD_SPECIAL = "\\`*_[]<>|#"
_SOURCES = (("setting", "the profile setting"), ("SVD", "the SVD <cpu>"), ("evidence", "evidence in the image"),
            ("default", "the default"))

Row = Tuple[str, ...]
Section = Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[Row, ...]]


def md_escape(text: object) -> str:
    """``text`` as inert Markdown on one line."""
    out = []
    for char in str(text):
        if char in _MD_SPECIAL:
            out.append("\\" + char)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\x{ord(char):02x}")
        else:
            out.append(char)
    return "".join(out)


def _cut(text: object, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "..."


def plain(text: object, limit: int = 1024) -> str:
    """``text`` on one line (control characters escaped), cut to ``limit`` characters."""
    head = str(text)[:limit + 1]
    escaped = "".join(c if ord(c) >= 0x20 and ord(c) != 0x7F else f"\\x{ord(c):02x}" for c in head)
    return escaped if len(escaped) <= limit else escaped[:limit] + "..."


def comment_line(text: str) -> str:
    """One comment line that starts with :data:`COMMENT_PREFIX`."""
    line = plain(text)
    return line if line.startswith(COMMENT_PREFIX) else f"{COMMENT_PREFIX} {line}"


def strip_comment(text: Optional[str]) -> str:
    """``text`` without its ``[cortexm]`` lines."""
    if not text:
        return ""
    return "\n".join(line for line in text.split("\n") if not line.startswith(COMMENT_PREFIX))


def merge_comment(existing: Optional[str], lines: Sequence[str]) -> str:
    """``existing`` with its earlier ``[cortexm]`` lines replaced by ``lines`` (other text is kept)."""
    kept = strip_comment(existing)
    new = list(dict.fromkeys(comment_line(line) for line in lines))
    return "\n".join(([kept] if kept else []) + new)


def _hex(value: Optional[int]) -> str:
    return "-" if value is None else f"{value:#x}"


def _span(start: Optional[int], end_inclusive: Optional[int]) -> str:
    if start is None and end_inclusive is None:
        return "unresolved"
    return f"{_hex(start)} to {_hex(end_inclusive)}"


def _source(source: str) -> str:
    return next((text for key, text in _SOURCES if key == source), source)


def _cap(rows: Sequence[Row]) -> Tuple[Tuple[Row, ...], int]:
    rows = tuple(rows)
    return rows[:MAX_ROWS], max(0, len(rows) - MAX_ROWS)


def _cap_lines(lines: Sequence[str]) -> Tuple[str, ...]:
    """At most :data:`MAX_ROWS` lines of a section, then one line that counts the rest."""
    lines = tuple(lines)
    if len(lines) <= MAX_ROWS:
        return lines
    return lines[:MAX_ROWS] + (f"and {len(lines) - MAX_ROWS} more lines",)


def _svd_cpu(plan: Plan) -> Optional[str]:
    return plan.svd.cpu_name if plan.svd is not None else None


def _all_tables(plan: Plan, decoded: Decoded) -> Tuple[VectorTable, ...]:
    """Pass-1 and pass-2 tables; a pass-1 candidate that a VTOR write applied in pass 2 is listed once (as applied)."""
    promoted = {t.address for t in decoded.tables}
    return tuple(t for t in plan.tables if not (t.status == CANDIDATE and t.address in promoted)) + \
        tuple(decoded.tables)


def _summary(plan: Plan, decoded: Decoded, notes: Sequence[str]) -> Tuple[str, ...]:
    profile = decoded.profile
    lines = [f"Profile: {profile.name} (from {_source(profile.source)})."]
    lines += list(decoded.profile_notes)
    tables = _all_tables(plan, decoded)
    applied = [t for t in tables if t.status == APPLY]
    mismatched = [t for t in tables if t.status == BASE_MISMATCH]
    candidates = [t for t in tables if t.status == CANDIDATE]
    primary = plan.primary
    least = "at least " if plan.tables_truncated else ""
    if not tables:
        lines.append("No vector table was found" + (" (part of the image was not scanned)." if least else "."))
    else:
        text = f"Vector tables: {least}{len(applied)} applied, {least}{len(mismatched)} for another load address"
        if candidates:
            text += f", {least}{len(candidates)} candidates not applied"
        if primary is not None:
            text += f"; primary table at {primary.address:#x}"
        lines.append(text + f"; {least}{plan.rejected} other candidates rejected.")
    if primary is not None and primary.status == BASE_MISMATCH:
        lines.append(f"The load address does not fit the vector table: reopen the file with the load address "
                     f"{_hex(primary.base_check.suggested_base)}. Nothing was applied.")
    planned = [f for f in tuple(plan.functions) + tuple(decoded.functions) if f.create]
    lines.append(f"Handlers named: {len(plan.names) + len(decoded.names)}; functions planned: {len(planned)}.")
    if plan.sram is not None:
        lines.append(f"SRAM: {plan.sram.start:#x} to {plan.sram.end - 1:#x} ({size_text(plan.sram.end - plan.sram.start)}"
                     f", {plan.sram.reason}).")
    elif plan.sram_note:
        lines.append(f"SRAM: not inferred ({plan.sram_note}).")
    lines.append(f"Core register blocks: {len(plan.blocks) + len(decoded.blocks)} typed, "
                 f"{len(plan.skipped_blocks)} skipped.")
    real = [v for v in plan.veneers if v.kind == "veneer"]
    least = "at least " if plan.veneers_truncated else ""
    lines.append(f"SG veneers: {least}{len(real)}; other SG instructions: {least}{len(plan.veneers) - len(real)}.")
    if decoded.ran:
        mpu = ("at least " if decoded.mpu_truncated else "") + str(len(decoded.mpu))
        sau = ("at least " if decoded.sau_truncated else "") + str(len(decoded.sau))
        lines.append(f"Register writes decoded: {decoded.events} stores; {len(decoded.vtor)} VTOR writes, "
                     f"{mpu} MPU and {sau} SAU region records, "
                     f"{len(decoded.unresolved)} unresolved.")
        if decoded.bitband_skipped:
            lines.append(f"Bit-band: {decoded.bitband_skipped} accesses to the alias windows were not decoded "
                         f"({bitband_absent_reason(profile, _svd_cpu(plan))}).")
        else:
            lines.append(f"Bit-band accesses annotated: {len(decoded.bitband)}.")
    else:
        lines.append("Register writes were not decoded.")
    lines += list(notes)
    return tuple(lines)


def _table_rows(plan: Plan, decoded: Decoded) -> Tuple[Row, ...]:
    rows = []
    for table in _all_tables(plan, decoded):
        rows.append((_hex(table.address), table.status, "yes" if table.primary else "", str(len(table.entries)),
                     str(table.irq_count), str(table.score), table.stop_reason or "-",
                     ", ".join(table.evidence) or "-"))
    return tuple(rows)


def _handler_rows(plan: Plan, decoded: Decoded) -> Tuple[Row, ...]:
    svd_names = dict(plan.svd.interrupt_names()) if plan.svd is not None else {}
    return tuple((name.name, _hex(name.target), format_slots(name.slots, svd_names, decoded.profile),
                  _hex(name.table)) for name in tuple(plan.names) + tuple(decoded.names))


def _outside_rows(plan: Plan) -> Tuple[Row, ...]:
    spans = [(t.address, t.end) for t in plan.tables if t.status == APPLY]
    rows = []
    for table, slot, target in plan.outside:
        where = "inside a vector table" if any(lo <= target < hi for lo, hi in spans) else \
            f"outside the image ({region_name(target)} space)"
        rows.append((_hex(table), str(slot), _hex(target), where))
    return tuple(rows)


def _base_lines(plan: Plan) -> Tuple[str, ...]:
    lines = []
    for table in plan.tables:
        check = table.base_check
        head = f"Table at {table.address:#x}: {check.in_image} of {check.total} handler entries lie in the image "                f"at the load address {check.current_base:#x} ({check.ratio:.0%})"
        also = ", ".join(f"{base:#x}" for base in check.also)
        if table.status in (APPLY, CANDIDATE):
            text = head + "; the load address fits"
            if check.evidence:
                text += f" ({check.evidence} handler targets look like function starts)"
            if also:
                text += f". It fits {also} exactly as well; check the load address"
            lines.append(text + ("." if table.status == APPLY else
                                 "; found by the scan alone and not applied (a candidate)."))
        elif table.status == BASE_MISMATCH:
            text = head + f"; they fit the load address {_hex(check.suggested_base)}"
            if check.reason:
                text += f" ({check.reason})"
            if check.feasible_lo is not None and check.feasible_hi is not None and check.feasible_lo != check.feasible_hi:
                text += (f". The handler entries stay in the image at any multiple of 0x80 from {check.feasible_lo:#x} "
                         f"to {check.feasible_hi:#x}; the suggestion is the one whose handler targets look most like "
                         "function starts")
            if also:
                text += f"; {also} fit equally well"
            lines.append(text + ". Reopen the file with Open with Options and set the load address; this plugin "
                                "does not rebase.")
        else:
            reason = f" ({check.reason})" if check.reason else ""
            lines.append(head + f"; they fit no load address, so the table was not used{reason}.")
    return tuple(lines)


def _block_rows(plan: Plan, decoded: Decoded) -> Tuple[Row, ...]:
    rows = [(b.symbol, _hex(b.base), _hex(b.size), b.type_name, b.note or "-", "pass 1") for b in plan.blocks]
    rows += [(b.symbol, _hex(b.base), _hex(b.size), b.type_name, b.note or "-", "pass 2 (profile changed)")
             for b in decoded.blocks]
    return tuple(rows)


def _page_rows(plan: Plan, decoded: Decoded) -> Tuple[Row, ...]:
    rows = [(p.section, _span(p.start, p.end - 1), "added") for p in plan.pages]
    rows += [(p.section, _span(p.start, p.end - 1), "added in pass 2") for p in decoded.pages]
    rows += [(section, "-", f"skipped: {reason}") for section, reason in plan.skipped_pages]
    if plan.sram is not None:
        rows.append(("cortexm.sram", _span(plan.sram.start, plan.sram.end - 1), "added"))
    return tuple(rows)


def _region_rows(decoded: Decoded) -> Tuple[Row, ...]:
    rows = []
    for region in decoded.mpu:
        state = "-" if region.enabled is None else ("enabled" if region.enabled else "disabled")
        xn = "-" if region.xn is None else ("yes" if region.xn else "no")
        rows.append((_hex(region.function), _hex(region.site), region.bank, region.layout,
                     "-" if region.number is None else str(region.number), _span(region.base, region.limit),
                     region.ap, xn, region.attrs, state, "; ".join(region.issues) or "-"))
    return tuple(rows)


def _sau_rows(decoded: Decoded) -> Tuple[Row, ...]:
    rows = []
    for region in decoded.sau:
        kind = "-" if region.nsc is None else ("non-secure callable" if region.nsc else "non-secure")
        state = "-" if region.enabled is None else ("enabled" if region.enabled else "disabled")
        rows.append((_hex(region.function), _hex(region.site), "-" if region.number is None else str(region.number),
                     _span(region.base, region.limit), kind, state, "; ".join(region.issues) or "-"))
    return tuple(rows)


def _veneer_rows(plan: Plan, decoded: Decoded) -> Tuple[Row, ...]:
    checks = dict(decoded.veneer_checks)
    rows = []
    for veneer in plan.veneers:
        inside = checks.get(veneer.address)
        rows.append((_hex(veneer.address), _hex(veneer.target), veneer.kind,
                     "-" if inside is None else ("yes" if inside else "no")))
    return tuple(rows)


def _sections(plan: Plan, decoded: Decoded, applied: Sequence[Tuple[str, str]], notes: Sequence[str]
              ) -> List[Section]:
    sections: List[Section] = [("Summary", _summary(plan, decoded, notes), (), ())]
    if applied:
        sections.append(("Changes to the view", (), ("Change", "Count"), tuple((k, v) for k, v in applied)))
    sections.append(("Vector tables", (), ("Address", "Status", "Primary", "Entries", "Interrupts", "Score",
                                           "Stop reason", "Evidence"), _table_rows(plan, decoded)))
    handlers = _handler_rows(plan, decoded)
    if handlers:
        sections.append(("Handlers", (), ("Name", "Address", "Slots", "Table"), handlers))
    outside = _outside_rows(plan)
    if outside:
        sections.append(("Handler targets without a function", ("No function is created for these entries.",),
                         ("Table", "Slot", "Target", "Where"), outside))
    if plan.tables:
        sections.append(("Base check", _base_lines(plan), (), ()))
    sram = (f"{plan.sram.start:#x} to {plan.sram.end - 1:#x}: {plan.sram.reason}",) if plan.sram is not None \
        else (f"Not inferred: {plan.sram_note or 'nothing was applied'}.",)
    sections.append(("SRAM", sram, (), ()))
    lines = [f"Skipped {symbol}: {reason}." for symbol, reason in plan.skipped_blocks]
    if decoded.other_writes:
        lines.append(f"{decoded.other_writes} other core register writes are commented where they happen.")
    sections.append(("Core peripherals", tuple(lines), ("Symbol", "Address", "Size", "Type", "Layout", "When"),
                     _block_rows(plan, decoded)))
    sections.append(("Memory segments", (), ("Section", "Range", "Status"), _page_rows(plan, decoded)))
    if decoded.vtor:
        sections.append(("VTOR writes", (), ("Site", "Function", "Bank", "Value", "Outcome"),
                         tuple((_hex(w.site), _hex(w.function), w.bank, _hex(w.value), w.outcome)
                               for w in decoded.vtor)))
    if decoded.mpu or decoded.mpu_ctrl or decoded.mair:
        lines = [f"MPU_CTRL ({w.bank}) at {w.site:#x}: {_hex(w.value)}, {w.text}" for w in decoded.mpu_ctrl]
        lines += [f"MPU_MAIR{w.index} ({w.bank}) at {w.site:#x}: {_hex(w.value)}"
                  + (f": {'; '.join(w.attrs)}" if w.attrs else "") for w in decoded.mair]
        sections.append(("MPU", tuple(lines), ("Function", "Site", "Bank", "Layout", "Region", "Range", "Access",
                                               "XN", "Attributes", "State", "Issues"), _region_rows(decoded)))
    if decoded.sau or decoded.sau_ctrl:
        lines = [f"SAU_CTRL at {w.site:#x}: {_hex(w.value)}, {w.text}" for w in decoded.sau_ctrl]
        sections.append(("SAU", tuple(lines), ("Function", "Site", "Region", "Range", "Type", "State", "Issues"),
                         _sau_rows(decoded)))
    if plan.veneers:
        nsc = (f"The veneers lie in {plan.nsc[0]:#x} to {plan.nsc[1] - 1:#x}, so the Non-secure Callable region "
               "covers at least that range.",) if plan.nsc is not None else ()
        sections.append(("SG veneers", nsc, ("Address", "Target", "Kind", "In an SAU NSC region"),
                         _veneer_rows(plan, decoded)))
    if decoded.bitband or decoded.bitband_skipped:
        if decoded.bitband_skipped and bitband_applies(decoded.profile):  # the profile has them, the core does not
            lines = [f"{decoded.bitband_skipped} accesses were not decoded: "
                     f"{bitband_absent_reason(decoded.profile, _svd_cpu(plan))}."]
        elif decoded.bitband_skipped:
            lines = [f"{decoded.bitband_skipped} accesses were not decoded on {decoded.profile.name}."]
        else:
            lines = []
        sections.append(("Bit-band", tuple(lines), ("Site", "Function", "Alias", "Word", "Bit", "Window", "Note"),
                         tuple((_hex(a.site), _hex(a.function), _hex(a.alias), _hex(a.word), str(a.bit), a.window,
                                a.note or "-") for a in decoded.bitband)))
    if decoded.unresolved:
        sections.append(("Unresolved register writes", (), ("Site", "Function", "Register", "Reason"),
                         tuple((_hex(u.site), _hex(u.function), u.register, u.reason) for u in decoded.unresolved)))
    warnings = tuple(plan.warnings) + tuple(decoded.warnings)
    if warnings:
        sections.append(("Warnings", warnings, (), ()))
    return sections


def markdown(plan: Plan, decoded: Decoded, title: str, name: str = "",
             applied: Sequence[Tuple[str, str]] = (), notes: Sequence[str] = ()) -> str:
    out = [f"# {md_escape(title)}", ""]
    if name:
        out += [f"File: {md_escape(name)}", ""]
    for heading, lines, headers, rows in _sections(plan, decoded, applied, notes):
        lines = _cap_lines(lines)
        out += [f"## {md_escape(heading)}", ""]
        out += [f"- {md_escape(_cut(line, 1024))}" for line in lines]
        if lines:
            out.append("")
        if headers:
            shown, more = _cap(rows)
            if shown:
                out.append("| " + " | ".join(md_escape(h) for h in headers) + " |")
                out.append("|" + "---|" * len(headers))
                out += ["| " + " | ".join(md_escape(_cut(cell, MAX_SHOWN)) for cell in row) + " |" for row in shown]
                if more:
                    out.append(f"\nand {more} more rows")
            else:
                out.append("None.")
            out.append("")
    return "\n".join(out)


def plaintext(plan: Plan, decoded: Decoded, title: str, name: str = "",
              applied: Sequence[Tuple[str, str]] = (), notes: Sequence[str] = ()) -> str:
    out = [plain(title), "=" * min(len(title), 80)]
    if name:
        out.append(f"File: {plain(name)}")
    for heading, lines, headers, rows in _sections(plan, decoded, applied, notes):
        lines = _cap_lines(lines)
        out += ["", f"{heading}:"]
        out += [f"  {plain(line)}" for line in lines]
        if headers:
            shown, more = _cap(rows)
            out += ["  " + "  ".join(plain(cell, MAX_SHOWN) for cell in row) for row in shown]
            if more:
                out.append(f"  and {more} more rows")
            if not shown:
                out.append("  None.")
    return "\n".join(out) + "\n"


def metadata_summary(plan: Plan, decoded: Decoded) -> Dict[str, Any]:
    """A versioned summary for ``bv.store_metadata`` (strings, integers, booleans, lists and dicts only)."""
    tables = []
    every = _all_tables(plan, decoded)
    real = [[v.address, v.target] for v in plan.veneers if v.kind == "veneer"]
    for table in every[:MAX_ROWS]:
        entry: Dict[str, Any] = {"address": table.address, "status": table.status, "primary": table.primary,
                                 "interrupts": table.irq_count, "score": table.score}
        if table.base_check.suggested_base is not None:
            entry["suggested_base"] = table.base_check.suggested_base
        tables.append(entry)
    summary: Dict[str, Any] = {
        "format": METADATA_FORMAT,
        "version": METADATA_VERSION,
        "profile": decoded.profile.name,
        "profile_source": decoded.profile.source,
        "applied": plan.apply,
        "tables": tables,
        "handlers": [{"address": n.target, "name": plain(n.name, MAX_SHOWN)}
                     for n in (tuple(plan.names) + tuple(decoded.names))[:MAX_HANDLERS]],
        "blocks": [b.symbol for b in tuple(plan.blocks) + tuple(decoded.blocks)],
        "veneers": real[:MAX_ROWS],
        "vtor": [{"site": w.site, "outcome": plain(w.outcome, MAX_SHOWN)} for w in decoded.vtor[:MAX_ROWS]],
        # The lists above keep at most MAX_ROWS entries; these are the full counts (a list shorter than its
        # count was cut).  A ``*_truncated`` flag marks a count that a search cap made a lower bound.
        "table_count": len(every),
        "veneer_count": len(real),
        "vtor_count": len(decoded.vtor),
        "tables_truncated": plan.tables_truncated,
        "veneers_truncated": plan.veneers_truncated,
        "mpu_regions": len(decoded.mpu),
        "sau_regions": len(decoded.sau),
        "mpu_regions_truncated": decoded.mpu_truncated,
        "sau_regions_truncated": decoded.sau_truncated,
        "unresolved": len(decoded.unresolved),
        "decoded": decoded.ran,
    }
    if plan.sram is not None:
        summary["sram"] = [plan.sram.start, plan.sram.end]
    if plan.nsc is not None:
        summary["nsc"] = [plan.nsc[0], plan.nsc[1]]
    return summary
