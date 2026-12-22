"""Architectural constants and rules of the M profile.

Everything here follows the public ARMv6-M, ARMv7-M and ARMv8-M Architecture
Reference Manuals: the system address map, the exception numbers and which
profile implements which of them, and the interrupt limits.  Handler names
follow the CMSIS naming conventions (``Reset_Handler``, ``<NAME>_IRQHandler``).
"""

from __future__ import annotations

from typing import Optional, Tuple

from .model import Evidence, Profile

__all__ = [
    "COMMENT_PREFIX", "CPU_PROFILES", "HANDLER_NAMES", "IRQ_CAPS", "MAINLINE_SLOTS", "MAX_IRQS", "MAX_NAME", "MEMORY_MAP",
    "NO_BITBAND_CPUS", "PROFILE_SETTINGS", "RESERVED_SLOTS", "SLOT_FIELDS", "align_up", "bitband_applies",
    "bitband_absent_reason", "cpu_key", "cpu_profile",
    "handler_name", "irq_cap", "irq_field", "irq_handler_name", "pmsa", "profile_named", "profile_notes",
    "region_name", "resolve_profile", "sanitize_name", "slot_field", "slot_valid",
]

#: The architectural system address map: ``(start, end, name)``.
MEMORY_MAP = (
    (0x00000000, 0x20000000, "Code"),
    (0x20000000, 0x40000000, "SRAM"),
    (0x40000000, 0x60000000, "Peripheral"),
    (0x60000000, 0x80000000, "RAM"),
    (0x80000000, 0xA0000000, "RAM"),
    (0xA0000000, 0xC0000000, "Device"),
    (0xC0000000, 0xE0000000, "Device"),
    (0xE0000000, 0x100000000, "System"),
)

#: Structure member name of each of the 16 system words of a vector table (slot 7 varies, see slot_field).
SLOT_FIELDS = ("initial_sp", "Reset", "NMI", "HardFault", "MemManage", "BusFault", "UsageFault", "Reserved7",
               "Reserved8", "Reserved9", "Reserved10", "SVCall", "DebugMonitor", "Reserved13", "PendSV", "SysTick")
#: Handler names of the system exceptions (``None``: the stack pointer or a reserved slot).
HANDLER_NAMES = (None, "Reset_Handler", "NMI_Handler", "HardFault_Handler", "MemManage_Handler", "BusFault_Handler",
                 "UsageFault_Handler", "SecureFault_Handler", None, None, None, "SVC_Handler", "DebugMon_Handler",
                 None, "PendSV_Handler", "SysTick_Handler")
#: Slots no profile assigns.
RESERVED_SLOTS = (8, 9, 10, 13)
#: Exceptions that exist on ARMv7-M and the ARMv8-M Main Extension only (MemManage, BusFault, UsageFault, DebugMonitor).
MAINLINE_SLOTS = (4, 5, 6, 12)
#: Most external interrupts each architecture version allows.
IRQ_CAPS = ((6, 32), (7, 496), (8, 480))
MAX_IRQS = 496
MAX_NAME = 128
#: Every comment line the plugin writes starts with this; such lines are replaced when the command runs again.
COMMENT_PREFIX = "[cortexm]"

PROFILE_SETTINGS = ("auto", "armv6-m", "armv7-m", "armv8-m.base", "armv8-m.main")
#: CMSIS-SVD ``<cpu><name>`` values and the profile they imply.
CPU_PROFILES = (
    ("CM0", "armv6-m"), ("CM0PLUS", "armv6-m"), ("CM0+", "armv6-m"), ("CM1", "armv6-m"), ("SC000", "armv6-m"),
    ("CM3", "armv7-m"), ("SC300", "armv7-m"), ("CM4", "armv7-m"), ("CM7", "armv7-m"),
    ("CM23", "armv8-m.base"), ("ARMV8MBL", "armv8-m.base"),
    ("CM33", "armv8-m.main"), ("CM35P", "armv8-m.main"), ("CM55", "armv8-m.main"), ("CM85", "armv8-m.main"),
    ("ARMV8MML", "armv8-m.main"), ("ARMV81MML", "armv8-m.main"), ("CM52", "armv8-m.main"), ("SMC1", "armv8-m.main"),
)
#: CMSIS-SVD ``<cpu><name>`` values of ARMv7-M cores that implement no bit-band regions (the Cortex-M7).
NO_BITBAND_CPUS = ("CM7",)
_PROFILE_PARTS = (("armv6-m", 6, False), ("armv7-m", 7, True), ("armv8-m.base", 8, False), ("armv8-m.main", 8, True))
_NAME_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


def region_name(addr: int) -> str:
    return next((name for start, end, name in MEMORY_MAP if start <= addr < end), "outside the 32-bit space")


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def irq_cap(profile: Optional[Profile]) -> int:
    if profile is None:
        return MAX_IRQS
    return next(cap for version, cap in IRQ_CAPS if version == profile.version)


def slot_valid(slot: int, profile: Optional[Profile]) -> bool:
    """Whether exception ``slot`` (1 to 15) exists on ``profile`` (``None``: on any profile)."""
    if slot in RESERVED_SLOTS or not 1 <= slot <= 15:
        return False
    if slot == 7:
        return profile is None or (profile.version == 8 and profile.mainline)
    if slot in MAINLINE_SLOTS:
        return profile is None or profile.mainline
    return True


def slot_field(slot: int, profile: Optional[Profile] = None, lpc_checksum: bool = False) -> str:
    if slot == 7:
        if lpc_checksum:
            return "checksum"
        if profile is not None and profile.version == 8 and profile.mainline:
            return "SecureFault"
    return SLOT_FIELDS[slot]


def handler_name(slot: int) -> Optional[str]:
    return HANDLER_NAMES[slot] if 0 <= slot < len(HANDLER_NAMES) else None


def irq_field(number: int, svd_name: Optional[str] = None) -> str:
    return svd_name if svd_name else f"IRQ{number}"


def irq_handler_name(number: int, svd_name: Optional[str] = None) -> str:
    return f"{svd_name}_IRQHandler" if svd_name else f"IRQ{number}_Handler"


def profile_named(name: str, source: str) -> Profile:
    for known, version, mainline in _PROFILE_PARTS:
        if known == name:
            return Profile(version, mainline, source)
    raise ValueError(f"unknown profile {name!r}")


def cpu_key(cpu_name: Optional[str]) -> str:
    """An SVD ``<cpu><name>`` without white space, in upper case (``""`` for none)."""
    return "".join(cpu_name.split()).upper() if cpu_name else ""


def cpu_profile(cpu_name: Optional[str]) -> Optional[str]:
    """The profile an SVD ``<cpu><name>`` implies (``None`` when it names no M-profile core)."""
    key = cpu_key(cpu_name)
    if not key:
        return None
    return next((profile for name, profile in CPU_PROFILES if name == key), None)


def resolve_profile(setting: str, svd_cpu: Optional[str], evidence: Evidence) -> Profile:
    """The profile to use: the setting, else the SVD's ``<cpu>``, else the evidence, else ARMv7-M."""
    if setting in PROFILE_SETTINGS and setting != "auto":
        return profile_named(setting, "setting")
    from_svd = cpu_profile(svd_cpu)
    if from_svd is not None:
        return profile_named(from_svd, "SVD")
    if evidence.v8:
        return Profile(8, bool(evidence.mainline), "evidence")
    if evidence.mainline:
        return Profile(7, True, "evidence")
    return Profile(7, True, "default")


def profile_notes(profile: Profile, evidence: Evidence, svd_cpu: Optional[str] = None) -> Tuple[str, ...]:
    """Where the evidence or the SVD disagrees with the profile in use (the profile still wins)."""
    notes = []
    what = "setting" if profile.source == "setting" else "SVD <cpu>"
    from_svd = cpu_profile(svd_cpu)
    if profile.source == "setting" and from_svd is not None and from_svd != profile.name:
        notes.append(f"The SVD <cpu> {svd_cpu} implies {from_svd}; the profile setting {profile.name} is used.")
    if profile.source in ("setting", "SVD"):
        if evidence.v8 and profile.version != 8:
            notes.append(f"The {what} says {profile.name}, but {', '.join(evidence.v8)} point at ARMv8-M; "
                         f"{profile.name} is used.")
        if evidence.mainline and not profile.mainline:
            notes.append(f"The {what} says {profile.name}, but {', '.join(evidence.mainline)} point at a "
                         f"mainline profile; {profile.name} is used.")
    elif svd_cpu and from_svd is None:
        notes.append(f"The SVD <cpu> name {svd_cpu} is not an M-profile core known to this plugin.")
    return tuple(notes)


def pmsa(profile: Profile) -> str:
    """The MPU programmer's model: ``v7`` (ARMv6-M and ARMv7-M) or ``v8`` (ARMv8-M)."""
    return "v8" if profile.version == 8 else "v7"


def bitband_applies(profile: Profile, cpu_name: Optional[str] = None) -> bool:
    """Bit-band alias regions are an ARMv7-M feature (ARMv6-M and ARMv8-M have none).

    ``cpu_name`` is the SVD ``<cpu><name>``: an ARMv7-M core without bit-band
    regions (the Cortex-M7, :data:`NO_BITBAND_CPUS`) has none either.
    """
    return profile.version == 7 and cpu_key(cpu_name) not in NO_BITBAND_CPUS


def bitband_absent_reason(profile: Profile, cpu_name: Optional[str] = None) -> str:
    """Why bit-band accesses are not decoded on ``profile`` (and the SVD ``<cpu>`` ``cpu_name``)."""
    if profile.version == 7 and cpu_key(cpu_name) in NO_BITBAND_CPUS:
        return f"the SVD <cpu> {cpu_key(cpu_name)} (Cortex-M7) has no bit-band regions"
    return f"{profile.name} has no bit-band regions"


def sanitize_name(text: object, limit: int = MAX_NAME) -> str:
    """``text`` as an identifier: ``[A-Za-z0-9_]`` only, never starting with a digit, at most ``limit`` chars.

    Each run of other characters becomes one underscore (none at either
    end); an empty result stays empty (the caller picks a fallback name).
    """
    out = []  # (character, whether it replaces other characters)
    for char in str(text)[:4 * limit]:
        if char in _NAME_CHARS:
            out.append((char, False))
        elif not out or not out[-1][1]:
            out.append(("_", True))
    while out and out[0][1]:
        out.pop(0)
    while out and out[-1][1]:
        out.pop()
    name = "".join(char for char, _replaced in out)
    if name and name[0].isdigit():
        name = "_" + name
    return name[:limit]
