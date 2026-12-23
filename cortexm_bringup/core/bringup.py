"""Bring-up orchestration: pass 1 from the bytes alone, pass 2 from the analyzed register writes."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import programming, scs, vectors, veneers
from .arch import (COMMENT_PREFIX, MAINLINE_SLOTS, MAX_IRQS, bitband_applies, irq_cap, profile_notes, region_name,
                   resolve_profile)
from .memmap import bitband_decode, infer_sram
from .model import (APPLY, BASE_MISMATCH, CANDIDATE, REJECT, BitbandAccess, DataNote, Decoded, Evidence, Existing,
                    FunctionLabel, Image, MemoryPage, Plan, Profile, Segment, SiteNote, StoreEvent, SvdInfo,
                    VectorTable, VtorWrite, cap_lines)
from .naming import plan_names

__all__ = ["BITBAND_PREFIX", "MAX_BITBAND_REFS", "MAX_WARNINGS", "BringupOptions", "analyze", "finish", "not_decoded"]

MAX_BITBAND_REFS = 200000
#: How a bit-band site comment line starts (a rerun removes the ones it does not write again).
BITBAND_PREFIX = f"{COMMENT_PREFIX} bit-band alias "
#: Warnings kept in a plan or a pass-2 result; the rest are counted.
MAX_WARNINGS = 100
#: VTOR writes handled between two cancellation polls.
VTOR_POLL = 256

Tick = Optional[Callable[[], None]]
Progress = Optional[Callable[[str], None]]


@dataclass(frozen=True, slots=True)
class BringupOptions:
    profile: str = "auto"
    max_sram_size: int = 1 << 20
    map_core_peripherals: bool = True
    decode_stores: bool = True


def _say(progress: Progress, text: str) -> None:
    if progress is not None:
        progress(text)


def _table_evidence(table: Optional[VectorTable]) -> Evidence:
    if table is None:
        return Evidence()
    used = [slot for slot in MAINLINE_SLOTS if slot < len(table.entries) and table.entries[slot] != 0]
    if not used:
        return Evidence()
    return Evidence((), ("non-zero MemManage/BusFault/UsageFault/DebugMonitor entries in the primary vector table",))


def _baseline_hint(profile: Profile, table: Optional[VectorTable]) -> Tuple[str, ...]:
    """A weak ARMv6-M hint for a profile that only comes from the default (the profile is not changed)."""
    if profile.source != "default" or table is None or table.status != APPLY or len(table.entries) < 16:
        return ()
    if any(table.entries[slot] for slot in MAINLINE_SLOTS) or table.irq_count > irq_cap(Profile(6, False)):
        return ()
    return (f"The primary vector table has no MemManage, BusFault, UsageFault or DebugMonitor entries and "
            f"{table.irq_count} interrupts, which also fits ARMv6-M (Cortex-M0, M0+, M1) or ARMv8-M Baseline "
            "(Cortex-M23); set the profile if the image is for one of those cores.",)


def _svd_names(svd: Optional[SvdInfo]) -> Dict[int, str]:
    return dict(svd.interrupt_names()) if svd is not None else {}


def _irq_hint(svd: Optional[SvdInfo], warnings: List[str]) -> Optional[int]:
    if svd is None:
        return None
    hint = svd.irq_count
    if hint is not None and not 0 <= hint <= MAX_IRQS:
        warnings.append(f"the SVD interrupt count {hint} is out of range; it is ignored")
        return None
    return hint


def _veneer_plan(found: Sequence, named: Dict[int, str]
                 ) -> Tuple[Tuple[FunctionLabel, ...], Tuple[DataNote, ...], Tuple[Tuple[int, int], ...]]:
    """Labels for the veneers, functions for their secure entries, comments, and veneer-to-entry references."""
    functions: List[FunctionLabel] = []
    notes: List[DataNote] = []
    refs: List[Tuple[int, int]] = []
    for veneer in found:
        if veneer.kind != "veneer":
            continue
        target = veneer.target
        functions.append(FunctionLabel(veneer.address, f"sg_veneer_{target:08x}", create=False))
        refs.append((veneer.address + 4, target))
        notes.append(DataNote(veneer.address, f"{COMMENT_PREFIX} secure gateway veneer: SG, then B.W to the secure "
                                              f"entry {target:#x}"))
        if target not in named:
            named[target] = f"secure_entry_{target:08x}"
            functions.append(FunctionLabel(target, named[target]))
        notes.append(DataNote(target, f"{COMMENT_PREFIX} secure entry reached through the SG veneer at "
                                      f"{veneer.address:#x}"))
    return tuple(functions), tuple(notes), tuple(refs)


def _block_notes(blocks: Sequence, profile: Profile) -> Tuple[DataNote, ...]:
    return tuple(DataNote(b.base, f"{COMMENT_PREFIX} {b.symbol}: core registers ({profile.name}"
                                  f"{', ' + b.note if b.note else ''})") for b in blocks)


def _table_warnings(tables: Sequence[VectorTable]) -> List[str]:
    warnings = []
    for table in tables:
        also = ", ".join(f"{base:#x}" for base in table.base_check.also)
        if table.primary and table.status == APPLY and also:
            warnings.append(f"The vector table at {table.address:#x} fits the load addresses {also} exactly as well "
                            "as the current one; check the load address (for example with Binary Ninja's base "
                            "address detection) before relying on the handler names.")
    candidates = [t for t in tables if t.status == CANDIDATE]
    if candidates:
        listed = ", ".join(f"{t.address:#x}" for t in candidates[:8]) + (" and more" if len(candidates) > 8 else "")
        warnings.append(f"{len(candidates)} vector table candidates found by the scan alone were not applied "
                        f"({listed}): their handlers do not follow them, their stack is in another memory region than the "
                        "primary table's or their score is low. A VTOR write that points at one applies it.")
    return warnings


def analyze(image: Image, svd: Optional[SvdInfo] = None, options: BringupOptions = BringupOptions(),
            existing: Existing = Existing(), tick: Tick = None, progress: Progress = None) -> Plan:
    """Pass 1: tables, base check, handler names, SRAM, core register blocks and SG veneers."""
    warnings: List[str] = list(svd.warnings) if svd is not None else []
    svd_cpu = svd.cpu_name if svd is not None else None
    _say(progress, "Searching for SG veneers")
    sg = veneers.find_sg(image, tick)
    warnings += sg.warnings
    early: Optional[Profile] = None
    if options.profile != "auto" or (svd is not None and svd.profile_hint is not None):
        early = resolve_profile(options.profile, svd_cpu, Evidence())
    _say(progress, "Searching for vector tables")
    search = vectors.find_tables(image, _irq_hint(svd, warnings), early, tick)
    warnings += search.warnings
    evidence = _table_evidence(search.primary)
    if any(v.kind == "veneer" for v in sg.veneers):
        evidence = evidence.merged(Evidence(("SG veneers (TrustZone-M secure entries)",), ()))
    profile = resolve_profile(options.profile, svd_cpu, evidence)
    notes_profile = profile_notes(profile, evidence, svd_cpu) + _baseline_hint(profile, search.primary)
    tables = search.tables if early is not None else tuple(vectors.clamp_irqs(t, irq_cap(profile))
                                                           for t in search.tables)
    primary = next((t for t in tables if t.primary), None)
    warnings += _table_warnings(tables)
    common = dict(profile=profile, profile_notes=notes_profile, tables=tables, rejected=search.rejected, svd=svd,
                  evidence=evidence, setting=options.profile, existing=existing, image_base=image.first_start,
                  map_core=options.map_core_peripherals, tables_truncated=search.truncated,
                  veneers_truncated=sg.truncated)
    if primary is not None and primary.status == BASE_MISMATCH:
        also = primary.base_check.also
        alternatives = f" ({', '.join(f'{b:#x}' for b in also)} fit equally well)" if also else ""
        warnings.append(f"The vector table at {primary.address:#x} does not fit the load address "
                        f"{primary.base_check.current_base:#x} ({primary.base_check.reason}); nothing was applied. "
                        f"Reopen the file with the load address {primary.base_check.suggested_base:#x}"
                        f"{alternatives}.")
        return Plan(apply=False, warnings=cap_lines(warnings, MAX_WARNINGS), veneers=sg.veneers,
                    nsc=veneers.nsc_estimate(sg.veneers), **common)
    _say(progress, "Planning names")
    named = plan_names(tables, _svd_names(svd), profile, image, tick=tick)
    sram, sram_note = (infer_sram(primary.sp, image, options.max_sram_size) if primary is not None
                       and primary.status == APPLY else (None, "no applied vector table, so no initial stack pointer"))
    blocks: Tuple = ()
    skipped_blocks: Tuple = ()
    pages: Tuple[MemoryPage, ...] = ()
    skipped_pages: Tuple = ()
    if options.map_core_peripherals:
        blocks, skipped_blocks = scs.select_blocks(scs.blocks_for(profile), existing)
        pages, skipped_pages = scs.select_pages(scs.pages_for(profile), image)
        blocks, extra, unmapped = scs.cover_blocks(blocks, pages, image)
        pages += extra
        skipped_blocks += unmapped
    taken = {label.address: label.name for label in named.functions}
    veneer_functions, veneer_notes, veneer_refs = _veneer_plan(sg.veneers, taken)
    return Plan(apply=True, names=named.names, layouts=named.layouts,
                functions=named.functions + veneer_functions, outside=named.outside, sram=sram, sram_note=sram_note,
                blocks=blocks, skipped_blocks=skipped_blocks, pages=pages, skipped_pages=skipped_pages,
                veneers=sg.veneers, nsc=veneers.nsc_estimate(sg.veneers), refs=veneer_refs,
                notes=named.notes + veneer_notes + _block_notes(blocks, profile),
                warnings=cap_lines(warnings, MAX_WARNINGS), **common)


def not_decoded(plan: Plan, reason: str = "") -> Decoded:
    """The pass-2 result when register writes are not decoded (the setting is off, or nothing was applied)."""
    return Decoded(plan.profile, plan.profile_notes, veneer_checks=veneers.cross_check(plan.veneers, ()),
                   warnings=(reason,) if reason else (), ran=False)


def _vtor(plan: Plan, image: Image, profile: Profile, writes: Sequence[VtorWrite], warnings: List[str],
          tick: Tick = None) -> Tuple[Tuple[VtorWrite, ...], Tuple[VectorTable, ...], Tuple[SiteNote, ...]]:
    """Each VTOR write judged: an existing table, a new table found through it, a RAM table, or nothing.

    Tables found through VTOR share the :data:`~.vectors.MAX_TABLES` budget
    with the tables of pass 1; once it is used up, further writes are only
    described.
    """
    known = {t.address: t for t in plan.tables if t.status not in (REJECT, CANDIDATE)}
    candidates = {t.address for t in plan.tables if t.status == CANDIDATE}
    failed: Dict[int, str] = {}
    hint = plan.svd.irq_count if plan.svd is not None else None
    budget = max(0, vectors.MAX_TABLES - len(known))
    found: List[VectorTable] = []
    out: List[VtorWrite] = []
    notes: List[SiteNote] = []
    full = False
    for index, write in enumerate(writes):
        if tick is not None and index % VTOR_POLL == 0:
            tick()
        register = "SCB.VTOR" if write.bank == "S" else "SCB_NS.VTOR"
        table_address: Optional[int] = None
        if write.value is None:
            outcome = "unresolved: the value is not a constant"
        else:
            target = write.value & ~0x7F & 0xFFFFFFFF
            table_address = target
            if target in known:
                table = known[target]
                outcome = (f"points at the {'primary ' if table.primary else ''}vector table at {target:#x} "
                           f"({table.status})")
            elif not plan.apply:
                outcome = f"points at {target:#x} (not checked: the load address does not fit)"
            elif target in failed:
                outcome = f"no valid vector table at {target:#x}: {failed[target]}"
                table_address = None
            elif image.in_file(target) and len(found) >= budget:
                outcome = f"points at {target:#x} (not checked: the limit of {vectors.MAX_TABLES} tables is reached)"
                if not full:
                    warnings.append(f"VTOR writes point at more tables than the limit of {vectors.MAX_TABLES}; "
                                    "the further ones are not checked.")
                    full = True
            elif image.in_file(target):
                table, reason = vectors.table_at(image, target, hint, profile, 0, (f"VTOR write at {write.site:#x}",))
                if table is not None:
                    known[target] = table
                    found.append(table)
                    kind = "candidate found by the scan, applied because of" if target in candidates else \
                        "found through"
                    outcome = f"a vector table at {target:#x} ({table.status}), {kind} this write"
                else:
                    failed[target] = reason
                    outcome = f"no valid vector table at {target:#x}: {reason}"
                    table_address = None
            elif region_name(target) in ("SRAM", "RAM"):
                outcome = f"a table in RAM at {target:#x}, built at run time"
            else:
                outcome = f"{target:#x} is outside the image ({region_name(target)} space)"
                table_address = None
        if write.note:
            outcome += f"; {write.note}"
        out.append(dataclasses.replace(write, outcome=outcome, table=table_address))
        value = "a non-constant value" if write.value is None else f"{write.value:#x}"
        notes.append(SiteNote(write.function, write.site, f"{COMMENT_PREFIX} {register} = {value}: {outcome}"))
    return tuple(out), tuple(found), tuple(notes)


def _bitband(refs: Sequence[Tuple[int, int, int]], profile: Profile, warnings: List[str],
             svd_cpu: Optional[str] = None) -> Tuple[Tuple[BitbandAccess, ...], int, Tuple[SiteNote, ...]]:
    if not bitband_applies(profile, svd_cpu):
        return (), len(refs), ()
    if len(refs) > MAX_BITBAND_REFS:
        warnings.append(f"more than {MAX_BITBAND_REFS} bit-band accesses were found; only the first "
                        f"{MAX_BITBAND_REFS} are decoded.")
        refs = refs[:MAX_BITBAND_REFS]
    accesses: List[BitbandAccess] = []
    notes: List[SiteNote] = []
    for function, site, alias in refs:
        target = bitband_decode(alias)
        if target is None:
            continue
        note = "" if target.aligned else "unaligned alias address"
        accesses.append(BitbandAccess(site, function, alias, target.word, target.bit, target.window, note))
        text = (f"{BITBAND_PREFIX}{alias:#x}: bit {target.bit} of the word at {target.word:#x} "
                f"({target.window}; byte {target.byte:#x} bit {target.bit_in_byte})")
        notes.append(SiteNote(function, site, text + (f"; {note}" if note else "")))
    return tuple(accesses), 0, tuple(notes)


def _upgrade(plan: Plan, image: Image, profile: Profile) -> Tuple[Tuple, Tuple[MemoryPage, ...]]:
    """Blocks and pages a profile found in pass 2 needs beyond what pass 1 applied."""
    if not plan.apply or not plan.map_core or profile.name == plan.profile.name:
        return (), ()
    applied = {b.symbol: b for b in plan.blocks}
    skipped = {symbol for symbol, _reason in plan.skipped_blocks}
    wanted, _skipped = scs.select_blocks(scs.blocks_for(profile), plan.existing)
    blocks = tuple(b for b in wanted if b.symbol not in skipped and applied.get(b.symbol) != b)
    segments = list(image.segments) + [Segment(p.start, p.end, False, False) for p in plan.pages]
    if plan.sram is not None:
        segments.append(Segment(plan.sram.start, plan.sram.end, False, False))
    mapped = Image(image.regions, segments)
    pages, _skipped_pages = scs.select_pages(scs.pages_for(profile), mapped)
    blocks, extra, _unmapped = scs.cover_blocks(blocks, pages, mapped)
    return blocks, pages + extra


def _default_profile_notes(profile: Profile, decoded: programming.Programming) -> Tuple[str, ...]:
    if profile.source != "default" or not (decoded.mpu or decoded.mpu_ctrl):
        return ()
    return ("The MPU writes are decoded with the PMSAv7 layout because the profile comes from the default "
            "(ARMv7-M): nothing in the image (no MAIR, SAU or non-secure alias write, no SG veneer) shows "
            "ARMv8-M. An ARMv8-M image without such evidence uses PMSAv8 (RBAR/RLAR); set the profile to decode "
            "it that way.",)


def finish(plan: Plan, image: Image, events: Sequence[StoreEvent] = (),
           bitband_refs: Sequence[Tuple[int, int, int]] = (), tick: Tick = None) -> Decoded:
    """Pass 2: decode the register writes and bit-band accesses found after analysis."""
    warnings: List[str] = []
    svd_cpu = plan.svd.cpu_name if plan.svd is not None else None
    evidence = plan.evidence.merged(programming.store_evidence(events))
    profile = resolve_profile(plan.setting, svd_cpu, evidence)
    notes_profile = profile_notes(profile, evidence, svd_cpu)
    if profile.name != plan.profile.name:
        notes_profile += (f"The register writes changed the profile from {plan.profile.name} to {profile.name}.",)
    decoded = programming.decode(events, profile, tick, assumed=profile.source == "default")
    notes_profile += _default_profile_notes(profile, decoded)
    warnings += decoded.warnings
    vtor, tables, vtor_notes = _vtor(plan, image, profile, decoded.vtor, warnings, tick)
    taken = [label.address for label in plan.functions]
    used = [label.name for label in plan.functions]
    named = plan_names(tables, _svd_names(plan.svd), profile, image, taken, used, tick=tick, others=plan.tables)
    bitband_refs = tuple(bitband_refs)
    accesses, skipped, bitband_notes = _bitband(bitband_refs, profile, warnings, svd_cpu)
    blocks, pages = _upgrade(plan, image, profile)
    return Decoded(profile, notes_profile, decoded.events, vtor, tables, named.names, named.layouts,
                   named.functions, decoded.mpu, decoded.mpu_ctrl, decoded.mair, decoded.sau, decoded.sau_ctrl,
                   decoded.unresolved, decoded.other_writes, accesses, skipped,
                   veneers.cross_check(plan.veneers, decoded.sau), blocks, pages,
                   decoded.notes + vtor_notes + bitband_notes, named.notes + _block_notes(blocks, profile),
                   cap_lines(warnings, MAX_WARNINGS), mpu_truncated=decoded.mpu_truncated,
                   sau_truncated=decoded.sau_truncated,
                   bitband_sites=tuple(dict.fromkeys((function, site) for function, site, _alias in bitband_refs)))
