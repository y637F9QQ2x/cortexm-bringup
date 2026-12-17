"""Build the golden Cortex-M images of ``tests/golden.py`` from ``tools/golden/firmware.c``.

The images are real compiler and linker output: ``zig cc`` (clang and lld) builds
each variant of the C source for its core and load address, ``zig objcopy``
turns it into a raw image, and the addresses of the handler functions are read
from the ELF symbol table.  The result is written as base64 text into
``tests/golden.py``, so no binary file is committed and the tests need no
compiler.  Run from the repository root (the committed images were built with Zig 0.17.1;
set ``ZIG`` to use another ``zig`` executable):

    python tools/make_golden_images.py

This script is a development tool; the plugin never imports it.
"""

from __future__ import annotations

import base64
import os
import struct
import subprocess
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "tools", "golden", "firmware.c")
OUTPUT = os.path.join(ROOT, "tests", "golden.py")
ZIG = os.environ.get("ZIG", "zig")

#: name -> (variant macro, -mcpu, flash origin, flash length, RAM origin, RAM length)
VARIANTS = {
    "m4": ("VARIANT_M4", "cortex_m4", 0x08000000, 0x10000, 0x20000000, 0x20000),
    "app_08004000": ("VARIANT_M4", "cortex_m4", 0x08004000, 0x10000, 0x20000000, 0x20000),
    "gecko_08004000": ("VARIANT_GECKO", "cortex_m4", 0x08004000, 0x10000, 0x20000000, 0x20000),
    "boot": ("VARIANT_BOOT", "cortex_m4", 0x08000000, 0x4000, 0x20000000, 0x20000),
    "m0": ("VARIANT_M0", "cortex_m0plus", 0x00000000, 0x8000, 0x20000000, 0x2000),
    "secure": ("VARIANT_SECURE", "cortex_m33", 0x10000000, 0x8000, 0x30000000, 0x8000),
}
#: Symbols whose addresses the tests check (those a variant lacks are left out).
SYMBOLS = ("g_vectors", "Reset_Handler", "Default_Handler", "HardFault_Handler", "SysTick_Handler",
           "USART1_IRQHandler", "TIM2_IRQHandler", "main", "secure_add", "secure_ticks", "secure_add_veneer",
           "secure_ticks_veneer", "SecureFault_Handler", "g_app_properties")

LINKER_SCRIPT = """\
ENTRY(Reset_Handler)
MEMORY {{
  FLASH (rx) : ORIGIN = {flash:#x}, LENGTH = {flash_length:#x}
  RAM (rwx) : ORIGIN = {ram:#x}, LENGTH = {ram_length:#x}
}}
_estack = ORIGIN(RAM) + LENGTH(RAM);
SECTIONS {{
  .isr_vector : {{ KEEP(*(.isr_vector)) }} > FLASH
  .text : {{ *(.text*) *(.rodata*) . = ALIGN(4); }} > FLASH
  .gnu.sgstubs : ALIGN(32) {{ KEEP(*(.gnu.sgstubs*)) . = ALIGN(32); }} > FLASH
  _sidata = LOADADDR(.data);
  .data : {{ _sdata = .; *(.data*) . = ALIGN(4); _edata = .; }} > RAM AT> FLASH
  .bss (NOLOAD) : {{ _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; }} > RAM
  /DISCARD/ : {{ *(.ARM.exidx*) *(.ARM.extab*) *(.comment) }}
}}
"""


def _run(argv: list) -> None:
    result = subprocess.run(argv, capture_output=True, text=True, check=False)
    if result.returncode:
        raise SystemExit(f"{' '.join(argv)} failed:\n{result.stdout}{result.stderr}")


def elf_symbols(path: str) -> dict:
    """``name -> address`` of the defined symbols of a little-endian ELF32 file (Thumb bit cleared)."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:4] != b"\x7fELF" or data[4] != 1 or data[5] != 1:
        raise SystemExit(f"{path} is not a little-endian ELF32 file")
    shoff, = struct.unpack_from("<I", data, 0x20)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x2E)
    sections = [struct.unpack_from("<IIIIIIIIII", data, shoff + i * shentsize) for i in range(shnum)]
    found = {}
    for _name, kind, _flags, _addr, offset, size, link, _info, _align, entsize in sections:
        if kind != 2 or not entsize:  # SHT_SYMTAB
            continue
        strings = sections[link]
        for index in range(size // entsize):
            name_offset, value, _size, info, _other, shndx = struct.unpack_from("<IIIBBH", data, offset + index * entsize)
            if not name_offset or not shndx:
                continue
            start = strings[4] + name_offset
            name = data[start:data.index(b"\0", start)].decode("ascii")
            if name in SYMBOLS:
                found[name] = value & ~1 if info & 0xF == 2 else value  # STT_FUNC: clear the Thumb bit
    return found


def build(name: str, work: str) -> tuple:
    macro, cpu, flash, flash_length, ram, ram_length = VARIANTS[name]
    script = os.path.join(work, f"{name}.ld")
    with open(script, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(LINKER_SCRIPT.format(flash=flash, flash_length=flash_length, ram=ram, ram_length=ram_length))
    elf = os.path.join(work, f"{name}.elf")
    image = os.path.join(work, f"{name}.bin")
    argv = [ZIG, "cc", "-target", "thumb-freestanding-eabi", f"-mcpu={cpu}", "-O2", "-ffreestanding", "-nostdlib",
            "-fno-pic", "-fno-unwind-tables", "-fno-asynchronous-unwind-tables", f"-D{macro}", f"-Wl,-T,{script}",
            "-Wl,-e,Reset_Handler", "-o", elf, SOURCE]
    if name == "secure":
        argv.insert(argv.index("-O2"), "-mcmse")
    _run(argv)
    _run([ZIG, "objcopy", "-O", "binary", elf, image])
    with open(image, "rb") as handle:
        raw = handle.read()
    return flash, raw, elf_symbols(elf)


def main() -> int:
    images = {}
    with tempfile.TemporaryDirectory() as work:
        for name in VARIANTS:
            images[name] = build(name, work)
    lines = ['"""Golden Cortex-M images: real compiler output of ``tools/golden/firmware.c`` (generated, do not edit).',
             "",
             "Written by ``tools/make_golden_images.py`` (``zig cc`` and ``zig objcopy``) from the MIT-licensed",
             "C source in ``tools/golden/``; the source and this file are part of this repository and carry its",
             "license.  ``IMAGES`` maps a name to ``(load address, raw image, symbol addresses)``.",
             '"""',
             "",
             "from __future__ import annotations",
             "",
             "import base64",
             "",
             "_DATA = {"]
    for name, (base, raw, symbols) in images.items():
        encoded = base64.b64encode(raw).decode("ascii")
        chunks = textwrap.wrap(encoded, 100)
        lines.append(f"    {name!r}: ({base:#010x}, (")
        lines += [f"        {chunk!r}" for chunk in chunks]
        lines.append("    ), {")
        lines += [f"        {key!r}: {value:#010x}," for key, value in sorted(symbols.items())]
        lines.append("    }),")
    lines += ["}",
              "",
              "IMAGES = {name: (base, base64.b64decode(''.join(chunks)), dict(symbols))",
              "          for name, (base, chunks, symbols) in _DATA.items()}",
              ""]
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    for name, (base, raw, symbols) in images.items():
        print(f"{name}: {len(raw)} bytes at {base:#x}, {len(symbols)} symbols")
    return 0


if __name__ == "__main__":
    sys.exit(main())
