"""Core register blocks of the Private Peripheral Bus, per profile.

Offsets and register names follow the register maps of the ARMv6-M,
ARMv7-M and ARMv8-M Architecture Reference Manuals (System Control Space,
Debug and trace components).  Block symbols use the common CMSIS block names
(``SCB``, ``NVIC``, ``SysTick``, ...).  On ARMv8-M the non-secure alias of
the System Control Space at 0xE002E000 gets ``<BLOCK>_NS`` symbols.
"""

from __future__ import annotations

import bisect
from typing import List, Optional, Sequence, Tuple

from .arch import irq_cap
from .model import Existing, Field, Image, MemoryPage, Profile, ScsBlock

__all__ = ["NS_OFFSET", "PAGES", "PPB_BASE", "SCS_BASE", "SCS_NS_BASE", "TYPE_PREFIX", "RegisterMap",
           "blocks_for", "cover_blocks", "pages_for", "probe_ranges", "register_name", "select_blocks",
           "select_pages", "validate_layout"]

PPB_BASE = 0xE0000000
SCS_BASE = 0xE000E000
SCS_NS_BASE = 0xE002E000
NS_OFFSET = SCS_NS_BASE - SCS_BASE
TYPE_PREFIX = "cortexm_"
#: ``(section name, start, length)`` of the pages the blocks live in; the last one exists on ARMv8-M only.
PAGES = (("cortexm.ppb", PPB_BASE, 0x3000), ("cortexm.scs", SCS_BASE, 0x1000), ("cortexm.scs_ns", SCS_NS_BASE, 0x1000))
#: Blocks that have a non-secure alias on ARMv8-M.
_NS_BLOCKS = ("SCnSCB", "SysTick", "NVIC", "SCB", "MPU", "CoreDebug", "FPU")


def _words(*names: str, start: int = 0) -> Tuple[Field, ...]:
    return tuple(Field(name, start + 4 * index) for index, name in enumerate(names) if name)


def _block(symbol: str, base: int, size: int, fields: Sequence[Field], note: str = "") -> ScsBlock:
    return ScsBlock(symbol, TYPE_PREFIX + symbol, base, size, tuple(sorted(fields, key=lambda f: f.offset)), note)


def _itm(profile: Profile) -> ScsBlock:
    fields = [Field("STIM", 0x000, 4, 256), Field("TER", 0xE00, 4, 8), Field("TPR", 0xE40), Field("TCR", 0xE80)]
    if profile.version == 7:
        fields += [Field("LAR", 0xFB0), Field("LSR", 0xFB4)]
    return _block("ITM", PPB_BASE, 0x1000, fields)


def _dwt(profile: Profile) -> ScsBlock:
    full = profile.mainline
    fields = list(_words("CTRL", "CYCCNT", "CPICNT", "EXCCNT", "SLEEPCNT", "LSUCNT", "FOLDCNT", "PCSR")) if full \
        else [Field("CTRL", 0x00), Field("PCSR", 0x1C)]
    for index in range(4 if full else 2):
        offset = 0x20 + 16 * index
        fields += [Field(f"COMP{index}", offset), Field(f"FUNCTION{index}", offset + 8)]
        if profile.version != 8:  # ARMv8-M has no DWT_MASKn
            fields.append(Field(f"MASK{index}", offset + 4))
    size = 0x60 if full else 0x40
    if profile.version == 7:
        fields += [Field("LAR", 0xFB0), Field("LSR", 0xFB4)]
        size = 0x1000
    return _block("DWT", PPB_BASE + 0x1000, size, fields)


def _fpb(profile: Profile) -> ScsBlock:
    if profile.version == 6:
        return _block("FPB", PPB_BASE + 0x2000, 0x18, [Field("BP_CTRL", 0), Field("BP_COMP", 8, 4, 4)], "BPU")
    count = 8 if profile.mainline else 4
    return _block("FPB", PPB_BASE + 0x2000, 8 + 4 * count,
                  [Field("FP_CTRL", 0), Field("FP_REMAP", 4), Field("FP_COMP", 8, 4, count)])


def _scnscb(profile: Profile) -> ScsBlock:
    fields = [Field("ACTLR", 0x8)]
    if profile.version != 6:
        fields.append(Field("ICTR", 0x4))
    return _block("SCnSCB", SCS_BASE, 0x10, fields)


def _systick() -> ScsBlock:
    return _block("SysTick", SCS_BASE + 0x10, 0x10, _words("CTRL", "LOAD", "VAL", "CALIB"))


def _nvic(profile: Profile) -> ScsBlock:
    interrupts = irq_cap(profile)
    words = (interrupts + 31) // 32
    fields = [Field("ISER", 0x000, 4, words), Field("ICER", 0x080, 4, words), Field("ISPR", 0x100, 4, words),
              Field("ICPR", 0x180, 4, words), Field("IPR", 0x300, 1, interrupts)]
    if profile.version != 6:
        fields.append(Field("IABR", 0x200, 4, words))
    if profile.version == 8:
        fields.append(Field("ITNS", 0x280, 4, words))
    return _block("NVIC", SCS_BASE + 0x100, 0x300 + interrupts, fields)


def _scb(profile: Profile) -> ScsBlock:
    base = SCS_BASE + 0xD00
    if not profile.mainline:
        fields = list(_words("CPUID", "ICSR", "VTOR", "AIRCR", "SCR", "CCR", "", "SHPR2", "SHPR3", "SHCSR"))
        return _block("SCB", base, 0x28, fields)
    fields = list(_words("CPUID", "ICSR", "VTOR", "AIRCR", "SCR", "CCR", "SHPR1", "SHPR2", "SHPR3", "SHCSR", "CFSR",
                         "HFSR", "DFSR", "MMFAR", "BFAR", "AFSR", "ID_PFR0", "ID_PFR1", "ID_DFR0", "ID_AFR0",
                         "ID_MMFR0", "ID_MMFR1", "ID_MMFR2", "ID_MMFR3", "ID_ISAR0", "ID_ISAR1", "ID_ISAR2",
                         "ID_ISAR3", "ID_ISAR4", "ID_ISAR5" if profile.version == 8 else "", "CLIDR", "CTR",
                         "CCSIDR", "CSSELR", "CPACR", "NSACR" if profile.version == 8 else ""))
    return _block("SCB", base, 0x90, fields)


def _mpu(profile: Profile) -> ScsBlock:
    base = SCS_BASE + 0xD90
    if profile.version == 8:
        names = ["TYPE", "CTRL", "RNR", "RBAR", "RLAR"]
        if profile.mainline:
            names += ["RBAR_A1", "RLAR_A1", "RBAR_A2", "RLAR_A2", "RBAR_A3", "RLAR_A3"]
        fields = list(_words(*names)) + [Field("MAIR0", 0x30), Field("MAIR1", 0x34)]
        return _block("MPU", base, 0x38, fields, "PMSAv8")
    names = ["TYPE", "CTRL", "RNR", "RBAR", "RASR"]
    if profile.mainline:
        names += ["RBAR_A1", "RASR_A1", "RBAR_A2", "RASR_A2", "RBAR_A3", "RASR_A3"]
    return _block("MPU", base, 4 * len(names), _words(*names), "PMSAv7")


def _sau(profile: Profile) -> ScsBlock:
    names = ["CTRL", "TYPE", "RNR", "RBAR", "RLAR"] + (["SFSR", "SFAR"] if profile.mainline else [])
    return _block("SAU", SCS_BASE + 0xDD0, 4 * len(names), _words(*names))


def _coredebug(profile: Profile) -> ScsBlock:
    fields = list(_words("DHCSR", "DCRSR", "DCRDR", "DEMCR"))
    if profile.version == 8:
        fields += [Field("DAUTHCTRL", 0x14), Field("DSCSR", 0x18)]
        return _block("CoreDebug", SCS_BASE + 0xDF0, 0x1C, fields)
    return _block("CoreDebug", SCS_BASE + 0xDF0, 0x10, fields)


def _stir() -> ScsBlock:
    return _block("STIR", SCS_BASE + 0xF00, 4, [Field("STIR", 0)])


def _fpu() -> ScsBlock:
    return _block("FPU", SCS_BASE + 0xF34, 0x18, _words("FPCCR", "FPCAR", "FPDSCR", "MVFR0", "MVFR1", "MVFR2"))


def _cache() -> ScsBlock:
    return _block("CacheMaint", SCS_BASE + 0xF50, 0x2C,
                  [Field("ICIALLU", 0x00), Field("ICIMVAU", 0x08), Field("DCIMVAC", 0x0C), Field("DCISW", 0x10),
                   Field("DCCMVAU", 0x14), Field("DCCMVAC", 0x18), Field("DCCSW", 0x1C), Field("DCCIMVAC", 0x20),
                   Field("DCCISW", 0x24), Field("BPIALL", 0x28)])


def blocks_for(profile: Profile) -> Tuple[ScsBlock, ...]:
    """The core register blocks ``profile`` implements, in address order (non-secure aliases last)."""
    main = profile.mainline
    blocks = [_dwt(profile), _fpb(profile), _scnscb(profile), _systick(), _nvic(profile), _scb(profile),
              _mpu(profile), _coredebug(profile)]
    if main:
        blocks += [_itm(profile), _stir(), _fpu(), _cache()]
    if profile.version == 8:
        blocks.append(_sau(profile))
    blocks.sort(key=lambda b: b.base)
    if profile.version == 8:
        blocks += [ScsBlock(f"{b.symbol}_NS", b.type_name, b.base + NS_OFFSET, b.size, b.fields, b.note)
                   for b in list(blocks) if b.symbol in _NS_BLOCKS]
    return tuple(blocks)


def pages_for(profile: Profile) -> Tuple[MemoryPage, ...]:
    pages = PAGES if profile.version == 8 else PAGES[:2]
    return tuple(MemoryPage(name, start, length, "core registers") for name, start, length in pages)


def probe_ranges() -> Tuple[Tuple[int, int], ...]:
    """Every address range a block of any profile may cover (where existing symbols are looked for)."""
    return tuple((start, length) for _name, start, length in PAGES)


class RegisterMap:
    """Register names of one profile's blocks, looked up by address (built once per analysis)."""

    __slots__ = ("_blocks", "_bases")

    def __init__(self, profile: Profile) -> None:
        self._blocks = tuple(sorted(blocks_for(profile), key=lambda b: b.base))
        self._bases = tuple(b.base for b in self._blocks)

    def name(self, address: int) -> Optional[str]:
        """``SCB.VTOR``, ``NVIC.IPR[5]``, ``MPU_NS.RBAR_A2`` or ``SCB.CPUID+1``; ``None`` outside the blocks."""
        index = bisect.bisect_right(self._bases, address) - 1
        if index < 0 or address >= self._blocks[index].end:
            return None
        block = self._blocks[index]
        offset = address - block.base
        for field in block.fields:
            if field.offset <= offset < field.end:
                element, byte = divmod(offset - field.offset, field.width)
                name = f"{block.symbol}.{field.name}" + (f"[{element}]" if field.count > 1 else "")
                return name + (f"+{byte}" if byte else "")
        return f"{block.symbol}+{offset:#x}"


def register_name(address: int, profile: Profile) -> Optional[str]:
    """The register at ``address`` (see :meth:`RegisterMap.name`)."""
    return RegisterMap(profile).name(address)


def validate_layout(blocks: Sequence[ScsBlock]) -> Tuple[str, ...]:
    """Problems of a block list: unsorted or overlapping members, members past the block, duplicate names."""
    problems = []
    for block in blocks:
        end = 0
        names = set()
        for field in block.fields:
            if field.offset < end:
                problems.append(f"{block.symbol}.{field.name} overlaps the member before it or is out of order")
            if field.end > block.size:
                problems.append(f"{block.symbol}.{field.name} ends past the block")
            if field.width not in (1, 2, 4) or field.count < 1:
                problems.append(f"{block.symbol}.{field.name} has an invalid width or count")
            if field.name in names:
                problems.append(f"{block.symbol}.{field.name} is defined twice")
            names.add(field.name)
            end = field.end
        page = next((p for p in PAGES if p[1] <= block.base and block.end <= p[1] + p[2]), None)
        if page is None:
            problems.append(f"{block.symbol} is outside the core register pages")
    ordered = sorted(blocks, key=lambda b: b.base)
    for left, right in zip(ordered, ordered[1:]):
        if right.base < left.end:
            problems.append(f"{left.symbol} and {right.symbol} overlap")
    return tuple(problems)


def select_blocks(blocks: Sequence[ScsBlock], existing: Existing
                  ) -> Tuple[Tuple[ScsBlock, ...], Tuple[Tuple[str, str], ...]]:
    """The blocks to apply and ``(symbol, reason)`` of those skipped because the view already names their range.

    A symbol counts as the plugin's own (from an earlier run) when it is the
    block's symbol at the block's address and the data there has the
    block's type; any other symbol, or user data of another type, in the
    range makes the plugin leave the block alone (for example after the
    built-in SVD import).
    """
    types = dict(existing.data_types)
    kept = []
    skipped = []
    for block in blocks:
        foreign = [(address, name) for address, name in existing.symbols
                   if block.base <= address < block.end
                   and not (address == block.base and name == block.symbol and block.type_name in types.get(address, ""))]
        foreign += [(address, f"data of type {text}") for address, text in existing.data_types
                    if block.base <= address < block.end and TYPE_PREFIX not in text]
        if foreign:
            address, name = sorted(foreign)[0]
            skipped.append((block.symbol, f"the view already has {name} at {address:#x}"))
        else:
            kept.append(block)
    return tuple(kept), tuple(skipped)


def select_pages(pages: Sequence[MemoryPage], image: Image
                 ) -> Tuple[Tuple[MemoryPage, ...], Tuple[Tuple[str, str], ...]]:
    """The pages to add as segments, and ``(section, reason)`` of those an existing segment already covers."""
    kept = []
    skipped = []
    for page in pages:
        overlapping = image.segments_overlapping(page.start, page.end)
        if not overlapping:
            kept.append(page)
            continue
        first = overlapping[0]
        if (first.start, first.end) == (page.start, page.end):
            skipped.append((page.section, f"already mapped at {page.start:#x}-{page.end:#x}"))
        else:
            skipped.append((page.section, f"an existing segment {first.start:#x}-{first.end:#x} overlaps it"))
    return tuple(kept), tuple(skipped)


def _mapped(start: int, end: int, ranges: Sequence[Tuple[int, int]]) -> bool:
    """Whether the ``ranges`` (sorted by start) together cover ``start`` to ``end``."""
    cursor = start
    for lo, hi in ranges:
        if lo > cursor:
            break
        cursor = max(cursor, hi)
        if cursor >= end:
            return True
    return cursor >= end


def cover_blocks(blocks: Sequence[ScsBlock], pages: Sequence[MemoryPage], image: Image
                 ) -> Tuple[Tuple[ScsBlock, ...], Tuple[MemoryPage, ...], Tuple[Tuple[str, str], ...]]:
    """The blocks whose addresses will be mapped, block-sized pages for those no segment touches, and
    ``(symbol, reason)`` of the blocks an existing segment covers only in part (typing them would put data
    variables on unmapped addresses)."""
    ranges = sorted([(p.start, p.end) for p in pages] + [(s.start, s.end) for s in image.segments])
    kept: List[ScsBlock] = []
    extra: List[MemoryPage] = []
    skipped: List[Tuple[str, str]] = []
    for block in blocks:
        if _mapped(block.base, block.end, ranges):
            kept.append(block)
        elif not image.segments_overlapping(block.base, block.end):
            kept.append(block)
            extra.append(MemoryPage(f"cortexm.{block.symbol.lower()}", block.base, block.size,
                                    "core registers (an existing segment overlaps the page)"))
        else:
            first = image.segments_overlapping(block.base, block.end)[0]
            skipped.append((block.symbol, f"only part of it is mapped (the existing segment {first.start:#x}-"
                                          f"{first.end:#x}); it was not typed"))
    return tuple(kept), tuple(extra), tuple(skipped)
