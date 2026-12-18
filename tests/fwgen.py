"""Synthetic Cortex-M images, SVD files and register-write sequences for the tests.

Nothing is bundled: every fixture is built here.  Images hold vector tables at
any offset, Thumb handler stubs (``B .`` = 0xE7FE, ``BX LR`` = 0x4770),
secure gateway veneers (SG followed by a B.W) and NXP LPC checksums.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from cortexm_bringup.core.model import Image, Region, Segment, StoreEvent

LOOP = 0xE7FE
RETURN = 0x4770
SG = b"\x7f\xe9\x7f\xe9"
FLASH = 0x08000000
SRAM_TOP = 0x20020000
SCS = 0xE000E000
SCS_NS = 0xE002E000

#: System slots that hold handlers on a mainline profile and on a baseline profile.
MAINLINE_SLOTS = (1, 2, 3, 4, 5, 6, 11, 12, 14, 15)
BASELINE_SLOTS = (1, 2, 3, 11, 14, 15)


def words(*values: int) -> bytes:
    return b"".join((v & 0xFFFFFFFF).to_bytes(4, "little") for v in values)


def encode_bw(source: int, target: int) -> bytes:
    """A B.W (T4) at ``source`` that branches to ``target`` (both even, within +-16 MiB)."""
    offset = target - (source + 4)
    if offset & 1 or not -(1 << 24) <= offset < (1 << 24):
        raise ValueError("B.W reaches even targets within +-16 MiB")
    s = (offset >> 24) & 1
    i1 = (offset >> 23) & 1
    i2 = (offset >> 22) & 1
    j1 = (1 - i1) ^ s
    j2 = (1 - i2) ^ s
    hw1 = 0xF000 | (s << 10) | ((offset >> 12) & 0x3FF)
    hw2 = 0x9000 | (j1 << 13) | (j2 << 11) | ((offset >> 1) & 0x7FF)
    return hw1.to_bytes(2, "little") + hw2.to_bytes(2, "little")


def lpc_checksum(entries: Sequence[int]) -> int:
    """The word 7 that makes the first eight words sum to 0 (NXP LPC boot ROM check)."""
    return (-sum(entries[:7])) & 0xFFFFFFFF


@dataclass
class Firmware:
    """A flash image under construction."""

    base: int = FLASH
    size: int = 0x4000
    fill: int = 0
    data: bytearray = field(default_factory=bytearray)

    def __post_init__(self) -> None:
        if not self.data:
            self.data = bytearray([self.fill]) * self.size

    def put(self, offset: int, raw: bytes) -> None:
        self.data[offset:offset + len(raw)] = raw

    def word(self, offset: int, value: int) -> None:
        self.put(offset, words(value))

    def stub(self, offset: int, kind: int = LOOP) -> int:
        """A Thumb handler at ``offset``; returns its address (Thumb bit clear)."""
        self.put(offset, kind.to_bytes(2, "little") + RETURN.to_bytes(2, "little"))
        return self.base + offset

    def table(self, offset: int, entries: Sequence[int]) -> int:
        self.put(offset, words(*entries))
        return self.base + offset

    def veneer(self, offset: int, target: int) -> int:
        """An SG veneer at ``offset`` branching to the address ``target``."""
        self.put(offset, SG + encode_bw(self.base + offset + 4, target))
        return self.base + offset

    def image(self) -> Image:
        return Image([Region(self.base, bytes(self.data))])

    def bytes(self) -> bytes:
        return bytes(self.data)


@dataclass
class Table:
    """A vector table placed by :func:`standard_table`: its address, words and handler targets per slot."""

    address: int
    entries: List[int]
    targets: Dict[int, int]
    default: Optional[int]

    @property
    def end(self) -> int:
        return self.address + 4 * len(self.entries)


def standard_table(fw: Firmware, offset: int, code: Optional[int] = None, *, sp: int = SRAM_TOP, irqs: int = 8,
                   mainline: bool = True, unique_irqs: Iterable[int] = (0, 1), secure_fault: bool = False,
                   lpc: bool = False, shared_faults: bool = False, base: Optional[int] = None) -> Table:
    """A CMSIS-style table at ``offset`` with stubs from ``code`` (default: right after the table).

    Every system handler gets its own stub, the listed IRQs too, and all
    other IRQs share one ``Default_Handler`` stub.  ``base`` is the link
    address of the image (default: where ``fw`` is), for wrong-base tests.
    """
    link = fw.base if base is None else base
    count = 16 + irqs
    code = offset + 4 * count if code is None else code
    cursor = code
    targets: Dict[int, int] = {}
    entries = [0] * count
    entries[0] = sp
    slots = list(MAINLINE_SLOTS if mainline else BASELINE_SLOTS) + ([7] if secure_fault else [])
    fault = None
    for slot in sorted(slots):
        if shared_faults and slot in (3, 4, 5, 6) and fault is not None:
            targets[slot] = fault
            entries[slot] = fault | 1
            continue
        fw.stub(cursor)
        targets[slot] = link + cursor
        entries[slot] = (link + cursor) | 1
        if shared_faults and slot == 3:
            fault = link + cursor
        cursor += 4
    unique = set(unique_irqs)
    default = None
    for number in range(irqs):
        slot = 16 + number
        if number in unique:
            fw.stub(cursor)
            targets[slot] = link + cursor
            cursor += 4
        else:
            if default is None:
                fw.stub(cursor)
                default = link + cursor
                cursor += 4
            targets[slot] = default
        entries[slot] = targets[slot] | 1
    if lpc:
        entries[7] = lpc_checksum(entries)
    fw.table(offset, entries)
    return Table(link + offset, entries, targets, default)


def basic_image(**kwargs) -> Tuple[Firmware, Table]:
    """A 16 KiB flash image at 0x08000000 with one standard table at its start."""
    fw = Firmware(kwargs.pop("base", FLASH), kwargs.pop("size", 0x4000))
    table = standard_table(fw, kwargs.pop("offset", 0), **kwargs)
    return fw, table


def back_to_back_tables(count: int, irqs: int, sps: Optional[Sequence[int]] = None) -> Firmware:
    """``count`` full tables (16 system entries and ``irqs`` interrupts) back to back, each entry a handler of its own
    (except the reserved entries 7 to 10 and 13), all handlers after the last table on a PUSH {R4, LR}.

    ``sps`` holds the initial stack pointer of each table (default:
    0x20001000 for all of them).
    """
    size = 4 * (16 + irqs)
    per_table = 10 + irqs
    code = count * size
    fw = Firmware(FLASH, code + 2 * count * per_table)
    fw.put(code, bytes.fromhex("10b5") * count * per_table)
    cursor = FLASH + code
    for index in range(count):
        entries = [sps[index] if sps is not None else 0x20001000] + [0] * (15 + irqs)
        for slot in range(1, 16 + irqs):
            if slot not in (7, 8, 9, 10, 13):
                entries[slot] = cursor | 1
                cursor += 2
        fw.table(index * size, entries)
    return fw


def image_with_segments(fw: Firmware, segments: Sequence[Tuple[int, int, bool]] = ()) -> Image:
    """``fw`` as an image plus extra (start, end, file-backed) segments."""
    all_segments = [Segment(fw.base, fw.base + len(fw.data), True, True)]
    all_segments += [Segment(start, end, backed, False) for start, end, backed in segments]
    return Image([Region(fw.base, bytes(fw.data))], all_segments)


# --------------------------------------------------------------------------- register writes


def event(address: int, value: Optional[int], *, function: int = FLASH + 0x400, site: Optional[int] = None,
          width: int = 4) -> StoreEvent:
    return StoreEvent(function, site if site is not None else function + 0x10, address, width, value)


def sequence(writes: Sequence[Tuple[int, Optional[int]]], *, function: int = FLASH + 0x400, width: int = 4
             ) -> List[StoreEvent]:
    """Stores ``(address, value)`` one after another in ``function`` (sites 2 bytes apart)."""
    return [StoreEvent(function, function + 0x10 + 2 * index, address, width, value)
            for index, (address, value) in enumerate(writes)]


#: The MPU programming observed in a Binary Ninja 6.0 probe of a Cortex-M4 image (PMSAv7).
PMSAV7_PROBE = ((SCS + 0xD98, 0), (SCS + 0xD9C, 0x08000000), (SCS + 0xDA0, 0x03000023),
                (SCS + 0xD98, 1), (SCS + 0xD9C, 0x20000000), (SCS + 0xDA0, 0x13000021), (SCS + 0xD94, 5))


# --------------------------------------------------------------------------- SVD files


def svd_xml(cpu: Optional[str] = "CM4", interrupts: Sequence[Tuple[str, object, str]] = (), *,
            device: str = "TESTDEV", peripheral: str = "USART1", num_interrupts: Optional[object] = None,
            cpu_extra: str = "", prolog: str = '<?xml version="1.0" encoding="utf-8"?>', encoding: str = "utf-8",
            extra_peripherals: str = "") -> bytes:
    """A minimal CMSIS-SVD document; interrupts are ``(name, value, description)``."""
    cpu_xml = ""
    if cpu is not None:
        count = f"<deviceNumInterrupts>{num_interrupts}</deviceNumInterrupts>" if num_interrupts is not None else ""
        cpu_xml = (f"<cpu><name>{cpu}</name><revision>r0p1</revision><endian>little</endian><mpuPresent>true"
                   f"</mpuPresent><fpuPresent>1</fpuPresent><vtorPresent>true</vtorPresent><nvicPrioBits>4"
                   f"</nvicPrioBits>{count}{cpu_extra}</cpu>")
    irq_xml = "".join(f"<interrupt><name>{name}</name><description>{text}</description><value>{value}</value>"
                      f"</interrupt>" for name, value, text in interrupts)
    body = (f"{prolog}\n<device schemaVersion=\"1.3\"><name>{device}</name>{cpu_xml}<peripherals><peripheral>"
            f"<name>{peripheral}</name><baseAddress>0x40011000</baseAddress>{irq_xml}<registers/></peripheral>"
            f"{extra_peripherals}</peripherals></device>\n")
    return body.encode(encoding)
