"""Read the ``<cpu>`` and ``<interrupt>`` elements of a CMSIS-SVD file.

Peripheral registers stay with Binary Ninja's built-in SVD import; this
reader only takes what the vector table needs: the core (for the profile),
the interrupt count and the interrupt names.  It uses expat directly and
refuses any DOCTYPE or entity declaration, so no entity is ever expanded and
nothing outside the given bytes is read.  The value grammar follows the
CMSIS-SVD format documentation (``scaledNonNegativeInteger``).

Memory and time stay bounded on hostile input: expat's name interning is
off, a document may use at most :data:`MAX_NAMES` distinct element and
attribute names (the SVD schema has fewer than 200), no run of bytes
between two ``<`` may be longer than :data:`MAX_RUN` (so one tag, and the
work expat does for it, is small), and repeated problems are counted rather
than listed one by one.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Set, Tuple
from xml.parsers import expat

from .arch import MAX_IRQS, cpu_profile, sanitize_name
from .errors import LimitError, ParseError
from .model import SvdInfo, cap_lines

__all__ = ["CHUNK", "MAX_DEPTH", "MAX_ELEMENTS", "MAX_INPUT", "MAX_INTERRUPTS", "MAX_NAMES", "MAX_RUN", "MAX_TEXT",
           "MAX_WARNINGS", "SvdInfo", "parse_bool", "parse_number", "parse_svd"]

MAX_INPUT = 64 << 20
MAX_DEPTH = 64
#: Real SVD files average about 30 bytes per element: 32 bytes each fill the 64 MiB input cap.
MAX_ELEMENTS = MAX_INPUT // 32
#: Distinct element and attribute names (expat keeps a table entry for each).
MAX_NAMES = 4096
#: Longest run of bytes between two ``<`` (a start tag with its attributes, or element text).
MAX_RUN = 64 << 10
MAX_TEXT = 4096
#: Warnings kept; the rest are counted.
MAX_WARNINGS = 100
#: Examples given of one kind of problem before the rest are only counted.
MAX_SAMPLES = 3
MAX_INTERRUPTS = 1024
MAX_DESCRIPTION = 200
MAX_NUMBER = 34
CHUNK = 64 << 10  # never more than MAX_RUN: a run inside one chunk is always short enough
_DIGITS = (("0x", 16, "0123456789abcdefABCDEF"), ("0X", 16, "0123456789abcdefABCDEF"), ("#", 2, "01"))
_SCALES = (("k", 1 << 10), ("m", 1 << 20), ("g", 1 << 30), ("t", 1 << 40))
_PERIPHERAL = ("device", "peripherals", "peripheral")

Tick = Optional[Callable[[], None]]


def parse_number(text: Optional[str]) -> Optional[int]:
    """A ``scaledNonNegativeInteger``: ``[+]?(0x|0X|#)?digits[kmgtKMGT]?`` (``#`` is binary); ``None`` if malformed."""
    if text is None:
        return None
    text = text.strip()
    if not text or len(text) > MAX_NUMBER:
        return None
    if text[0] == "+":
        text = text[1:]
    scale = 1
    if text and text[-1].lower() in "kmgt":
        scale = next(value for suffix, value in _SCALES if suffix == text[-1].lower())
        text = text[:-1]
    base, allowed = 10, "0123456789"
    for prefix, prefix_base, prefix_digits in _DIGITS:
        if text.startswith(prefix):
            text, base, allowed = text[len(prefix):], prefix_base, prefix_digits
            break
    if not text or any(char not in allowed for char in text):
        return None
    return int(text, base) * scale


def parse_bool(text: Optional[str]) -> Optional[bool]:
    value = (text or "").strip().lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    return None


def _one_line(text: str, limit: int = MAX_DESCRIPTION) -> str:
    line = " ".join("".join(c if c.isprintable() else " " for c in text[:4 * limit]).split())
    return line if len(line) <= limit else line[:limit - 3] + "..."


class _Collector:
    """expat callbacks: tracks the element path and keeps the few values the plugin reads."""

    def __init__(self) -> None:
        self.stack: List[str] = []
        self.root = ""
        self.elements = 0
        self.text: List[str] = []
        self.text_length = 0
        self.device_name = ""
        self.has_cpu = False
        self.cpu: Dict[str, str] = {}
        self.peripheral = ""
        self.interrupt: Dict[str, str] = {}
        self.interrupts: List[Tuple[int, str, str, str]] = []
        self.warnings: List[str] = []
        self.truncated = False
        self.dropped = 0
        self.names: Set[str] = set()
        self.no_value = 0
        self.out_of_range = 0

    def _name(self, name: str) -> None:
        if name not in self.names:
            if len(self.names) >= MAX_NAMES:
                raise LimitError(f"the SVD uses more than {MAX_NAMES} distinct element and attribute names")
            self.names.add(name)

    def start(self, name: str, attributes: Dict[str, str]) -> None:
        self.elements += 1
        if self.elements > MAX_ELEMENTS:
            raise LimitError(f"the SVD has more than {MAX_ELEMENTS} elements")
        self._name(name)
        for attribute in attributes:
            self._name(attribute)
        if len(self.stack) >= MAX_DEPTH:
            raise LimitError(f"the SVD nests elements deeper than {MAX_DEPTH} levels")
        if not self.stack:
            self.root = name
        self.stack.append(name)
        self.text = []
        self.text_length = 0
        path = tuple(self.stack)
        if path == ("device", "cpu"):
            self.has_cpu = True
        elif path == _PERIPHERAL:
            self.peripheral = ""
        elif path == _PERIPHERAL + ("interrupt",):
            self.interrupt = {}

    def data(self, text: str) -> None:
        room = MAX_TEXT - self.text_length
        if len(text) > room:
            if not self.truncated:
                self.warnings.append(f"element text longer than {MAX_TEXT} characters was cut short")
                self.truncated = True
            text = text[:max(0, room)]
        if text:
            self.text.append(text)
            self.text_length += len(text)

    def end(self, _name: str) -> None:
        path = tuple(self.stack)
        text = "".join(self.text).strip()
        if path == ("device", "name"):
            self.device_name = _one_line(text, 128)
        elif len(path) == 3 and path[:2] == ("device", "cpu"):
            self.cpu[path[2]] = text
        elif path == _PERIPHERAL + ("name",):
            self.peripheral = text
        elif len(path) == 5 and path[:4] == _PERIPHERAL + ("interrupt",):
            self.interrupt[path[4]] = text
        elif path == _PERIPHERAL + ("interrupt",):
            self.add_interrupt()
        self.stack.pop()
        self.text = []
        self.text_length = 0

    def add_interrupt(self) -> None:
        raw_name = self.interrupt.get("name", "")
        value = parse_number(self.interrupt.get("value"))
        shown = _one_line(raw_name, 64) or "(unnamed)"
        if value is None:
            self.no_value += 1
            if self.no_value <= MAX_SAMPLES:
                self.warnings.append(f"interrupt {shown} has no valid <value>; it is ignored")
            return
        if not 0 <= value < MAX_IRQS:
            self.out_of_range += 1
            if self.out_of_range <= MAX_SAMPLES:
                self.warnings.append(f"interrupt {shown} has the value {value}, outside 0 to {MAX_IRQS - 1}; "
                                     "it is ignored")
            return
        if len(self.interrupts) >= MAX_INTERRUPTS:
            self.dropped += 1
            return
        name = sanitize_name(raw_name) or f"IRQ{value}"
        self.interrupts.append((value, name, _one_line(self.interrupt.get("description", "")),
                                sanitize_name(self.peripheral)))


def _merge(interrupts: List[Tuple[int, str, str, str]]) -> Tuple[Tuple[int, str, str, str], ...]:
    """One entry per value: the first name wins, other names are added to its description."""
    first: Dict[int, Tuple[str, str, str]] = {}
    others: Dict[int, List[str]] = {}
    for value, name, description, peripheral in interrupts:
        if value not in first:
            first[value] = (name, description, peripheral)
            others[value] = []
        elif name != first[value][0] and name not in others[value]:
            others[value].append(name)
    merged = []
    for value in sorted(first):
        name, description, peripheral = first[value]
        if others[value]:
            description = _one_line(f"{description} (also {', '.join(others[value])})".strip())
        merged.append((value, name, description, peripheral))
    return tuple(merged)


def _refuse_doctype(*_args: object) -> None:
    raise ParseError("the SVD has a DOCTYPE declaration; DTDs and entities are not accepted")


def _refuse_entity(*_args: object) -> None:
    raise ParseError("the SVD declares an entity; entities are not accepted")


def _refuse_external(*_args: object) -> int:
    raise ParseError("the SVD references an external entity; entities are not accepted")


def parse_svd(data: bytes, tick: Tick = None) -> SvdInfo:
    """The device name, ``<cpu>`` facts and interrupts of an SVD file (see the module doc).

    Raises :class:`ParseError` for malformed XML, a DOCTYPE or entity
    declaration, a document that is not an SVD ``<device>``, and
    :class:`LimitError` past the size, depth, element, name or run caps.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("parse_svd needs the bytes of the file")
    if len(data) > MAX_INPUT:
        raise LimitError(f"the SVD file is larger than {MAX_INPUT >> 20} MiB")
    collector = _Collector()
    parser = expat.ParserCreate(intern=None)  # no interning dictionary that grows with every distinct name
    parser.buffer_text = True
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartDoctypeDeclHandler = _refuse_doctype
    parser.EntityDeclHandler = _refuse_entity
    parser.UnparsedEntityDeclHandler = _refuse_entity
    parser.ExternalEntityRefHandler = _refuse_external
    parser.StartElementHandler = collector.start
    parser.EndElementHandler = collector.end
    parser.CharacterDataHandler = collector.data
    view = memoryview(data).cast("B") if isinstance(data, memoryview) else memoryview(data)
    last_open = -1  # where the last "<" was seen
    try:
        for offset in range(0, len(view), CHUNK):
            if tick is not None:
                tick()
            chunk = bytes(view[offset:offset + CHUNK])
            first = chunk.find(b"<")
            run_end = offset + (first if first >= 0 else len(chunk))
            if run_end - last_open - 1 > MAX_RUN:
                raise LimitError(f"the SVD has more than {MAX_RUN} bytes without a tag (at {last_open + 1:#x})")
            if first >= 0:
                last_open = offset + chunk.rfind(b"<")
            parser.Parse(chunk, False)
        parser.Parse(b"", True)  # the run after the last "<" was checked chunk by chunk above
    except expat.ExpatError as exc:
        raise ParseError(f"malformed SVD XML: {exc}") from None
    except (ValueError, TypeError, LookupError) as exc:  # unknown or broken declared encodings (UnicodeError too)
        raise ParseError(f"unreadable SVD XML: {exc}") from None
    if collector.root != "device":
        raise ParseError(f"not a CMSIS-SVD file (the root element is <{_one_line(collector.root, 64)}>, "
                         "not <device>)")
    return _info(collector)


def _info(collector: _Collector) -> SvdInfo:
    warnings = list(collector.warnings)
    cpu = collector.cpu
    cpu_name = _one_line(cpu.get("name", ""), 64)
    if not collector.has_cpu:
        warnings.append("the SVD has no <cpu> element; the profile is not taken from it")
    elif cpu_name and cpu_profile(cpu_name) is None:
        warnings.append(f"the SVD <cpu> {cpu_name} is not an M-profile core this plugin knows")
    count = parse_number(cpu.get("deviceNumInterrupts")) if "deviceNumInterrupts" in cpu else None
    if count is not None and not 0 <= count <= MAX_IRQS:
        warnings.append(f"<deviceNumInterrupts> {count} is outside 0 to {MAX_IRQS}; it is ignored")
        count = None
    if collector.dropped:
        warnings.append(f"the SVD lists more than {MAX_INTERRUPTS} interrupts; {collector.dropped} were ignored")
    if collector.no_value > MAX_SAMPLES:
        warnings.append(f"{collector.no_value} interrupts in all have no valid <value> and are ignored")
    if collector.out_of_range > MAX_SAMPLES:
        warnings.append(f"{collector.out_of_range} interrupts in all have a value outside 0 to {MAX_IRQS - 1} and "
                        "are ignored")
    prio = parse_number(cpu.get("nvicPrioBits")) if "nvicPrioBits" in cpu else None
    sau = parse_number(cpu.get("sauNumRegions")) if "sauNumRegions" in cpu else None
    return SvdInfo(collector.device_name, cpu_name, cpu_profile(cpu_name), count,
                   prio if prio is not None and prio <= 8 else None, parse_bool(cpu.get("vtorPresent")),
                   parse_bool(cpu.get("mpuPresent")), parse_bool(cpu.get("fpuPresent")),
                   sau if sau is not None and sau <= 255 else None, _merge(collector.interrupts),
                   cap_lines(warnings, MAX_WARNINGS))
