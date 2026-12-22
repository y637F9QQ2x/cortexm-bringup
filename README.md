# Cortex-M Bring-up

Turns a raw little-endian ARMv6-M, ARMv7-M or ARMv8-M firmware image into a
database you can navigate in Binary Ninja, and writes a Markdown report of
what it found. Open the image as a Mapped view with the platform `thumb2` (or
`armv7`) and its load address, then run one command: the plugin finds the
vector tables, checks the load address against them, creates and names the
handlers, adds the SRAM below the initial stack pointer, maps and types the
core registers, labels TrustZone-M secure gateway veneers and, after Binary
Ninja has analyzed the new functions, decodes how the code programs VTOR,
the MPU and the SAU.

All commands are in the `Plugins > Cortex-M Bring-up` menu; the settings are
under `Settings > Cortex-M Bring-up` (keys `cortexm_bringup.*`); log messages
come from the `Cortex-M Bring-up` logger.

## Features

- **Vector tables anywhere.** Every 128-byte aligned address (the alignment
  VTOR requires) and the start of the image are checked against the
  architectural rules: a word-aligned initial stack pointer in Code, SRAM or
  external RAM space, a Reset entry with the Thumb bit set, and NMI,
  HardFault, SVCall, PendSV and SysTick entries that are 0 or Thumb
  addresses (never erased flash). Away from the start of the image a table
  needs all 16 system entries; at the start a short table (stack pointer and
  Reset, code right after) is accepted. Several tables are kept, so a
  bootloader and its application are both found, as is a table behind a
  boot header (for example at 0x100). The external interrupt entries are
  read up to a word that is neither 0 nor a handler address in the image, up
  to where the handler code starts, or up to the profile's limit (32, 496 or
  480); the interrupt count of an SVD caps them and keeps unused (zero)
  entries.
- **Vendor words in reserved entries.** The reserved entries (7 to 10 and 13)
  and, unless the profile is known to have the Main Extension, the
  MemManage, BusFault, UsageFault and DebugMonitor entries are not checked:
  vendors keep boot data there. An NXP LPC checksum in entry 7, NXP image
  length and image type words in entries 8 and 9, and a Silicon Labs
  application properties pointer in entry 13 keep the table whole; such words
  lower the table's score and never become handler names or references. A
  table found only by the scan must have 0 or one of these words (an image
  length up to the end of the image, an image type below 0x10000, a header
  offset inside the image, a word-aligned pointer into the image) there.
- **Load address check by layout.** For the table at the start of the image
  (else the strongest table elsewhere), at least three quarters of the
  handler entries, the Reset entry included, must point into the image; a
  handler target inside the table's own entries rules the load address out;
  and the load addresses 0x80 apart are compared by how many handler targets
  land on zero or erased bytes and how many look like function starts (after
  a return, branch, padding or literal pool word, or at a `PUSH {..., LR}`).
  When another load address fits better, nothing is changed and the report
  gives it (the one whose handlers start right after the table, then the
  most aligned one, wins a tie), with the range of load addresses that keep
  the handlers in the image. When other load addresses fit exactly as well,
  the plugin applies the current one and says so in the report. A table is
  never shortened to fit the current load address. Finding the load address
  itself is left to Binary Ninja's Base Address Scan Engine; the plugin never
  rebases.
- **Candidates.** A table found only by the scan is applied when its own
  handlers follow it, its stack is in the same memory region as the primary
  table's and its score is high enough. Otherwise it is listed in the report
  as a candidate and not applied (for example a stored copy of an
  application linked elsewhere); a VTOR write that points at a candidate
  applies it.
- **Handlers.** A Thumb function is created at each handler target in the
  image and named after its slot (`Reset_Handler`, `HardFault_Handler`,
  `SVC_Handler`, ...). The target most slots share is `Default_Handler`; other
  shared targets take the name of their lowest slot; every slot list is in a
  comment. External interrupts are `<NAME>_IRQHandler` with the names of the
  `<interrupt>` elements of an SVD file, else `IRQ<n>_Handler`. Tables other
  than the primary one add `_<address>` to the names, and a name given twice
  gets `_2`, `_3`, ... Names stay within 128 characters: a long SVD name is
  shortened, never the `_IRQHandler`, table or `_<n>` part. Each table gets a
  structure type (`cortexm_vectors_<address>`), a symbol (`__vector_table`)
  and data references from its slots to the handlers. Functions on a vector
  table are removed (Binary Ninja creates one at a Mapped view's entry point,
  its load address, as a user function) unless the user named them as code
  or, for functions other than that entry function, changed them; so are
  functions Binary Ninja's analysis created in the ARM instruction set at a
  Thumb handler address, while functions the user created there are kept.
- **SRAM.** An unbacked, writable segment ends at the initial stack pointer
  (rounded up to 1 KiB) and starts at the start of its region (0x20000000 for
  SRAM, 0x60000000 or 0x80000000 for external RAM, the 1 MiB block of the
  stack pointer in the Code region), at most `maxSramSize` bytes below its end
  and above any segment the view already has.
- **Core registers without an SVD.** The register blocks of the Private
  Peripheral Bus are mapped (writable, not executable, read/write data
  sections, so register reads are never folded into constants) and typed:
  `NVIC`, `SCB`, `SysTick`, `SCnSCB`, `MPU` (PMSAv7 or PMSAv8 layout), `SAU`,
  `CoreDebug`, `STIR`, `FPU`, `CacheMaint`, `DWT`, `ITM` and `FPB`, as each
  profile implements them, plus the `<BLOCK>_NS` non-secure alias at
  0xE002E000 on ARMv8-M. A block whose addresses already carry another symbol
  or another user type (for example from the built-in SVD import) is left
  alone and listed in the report. When an existing segment overlaps a
  register page, the page is not added: a block no segment touches gets a
  segment of its own size, and a block an existing segment covers only in
  part is not typed.
- **TrustZone-M veneers.** SG instructions are found by their encoding; an SG
  followed by a B.W to code in the image is a secure gateway veneer. The
  veneer is labeled `sg_veneer_<entry>` with a reference to its secure entry,
  the entry becomes a function (`secure_entry_<address>` unless a handler
  name applies), and the report gives the range the veneers occupy (the
  Non-secure Callable region covers at least that). An SG without a B.W is
  listed as an inline secure entry.
- **Register programming (after analysis).** The MLIL of every function is
  read (Binary Ninja records no code reference to an address that no segment
  maps, so references are not relied on), and constant stores into the
  System Control Space and its non-secure alias are replayed per function in
  program order and commented where they happen. Register state (the region
  number, a base address written before) is carried from one store to the
  next only along a straight path; at a branch target or a join of paths it
  starts again from unknown.
  - VTOR and VTOR_NS writes: a table at the written address is checked and
    applied (handlers, type, names); an address in SRAM is reported as a table
    built at run time. Tables found through VTOR count toward the same limit
    of 64 tables as the others.
  - PMSAv7 MPU: `RNR`, `RBAR` (with the VALID/REGION override), `RASR` and the
    `A1` to `A3` aliases, decoded to address range, size, access permissions,
    XN, memory type and subregions; `MPU_CTRL` bits.
  - PMSAv8 MPU: `RBAR`, `RLAR`, the aliases (region `(RNR & ~3) + n`) and
    `MAIR0`/`MAIR1` attributes (Device or Normal with cache policies).
  - SAU: `CTRL`, `RNR`, `RBAR`, `RLAR` with the NSC bit; the veneers are
    checked against the decoded Non-secure Callable regions.
  - Other core register writes get their register name and value.
  - A value or region number the code does not determine is reported as
    unresolved, never guessed. Base addresses not aligned to the region size,
    `SIZE` below 4 and limits below the base are listed as issues. When the
    profile only comes from the default, PMSAv7 region records say that their
    layout is assumed.
- **Bit-band accesses (ARMv7-M).** Every constant-address load or store into
  the two alias windows (0x22000000 and 0x42000000) found in the MLIL, also
  one nested in a condition or an argument, is commented with the word and
  bit it selects.
- **Profile.** The `profile` setting wins; with `auto` the SVD `<cpu>` decides
  (CM0, CM0PLUS, CM1, SC000: ARMv6-M; CM3, SC300, CM4, CM7: ARMv7-M; CM23:
  ARMv8-M Baseline; CM33, CM35P, CM52, CM55, CM85, SMC1: ARMv8-M Mainline),
  else evidence in the image (SG veneers or SAU, MAIR or non-secure alias writes mean
  ARMv8-M; MemManage, BusFault, UsageFault or DebugMonitor entries mean a
  Mainline profile), else ARMv7-M. A primary table without those entries and
  with at most 32 interrupts adds a note that the image may be ARMv6-M or
  ARMv8-M Baseline. When register writes found after analysis change the
  profile, the missing blocks are added. Evidence that disagrees with the
  setting or the SVD is reported.
- **Safe on any input.** Every read is bounds-checked and every search is
  capped (scan candidates per region and per image, tables, interrupts, SG
  instructions, functions read, register writes, bit-band accesses, regions,
  report rows and lines, warnings, handler names remembered across runs);
  SVD files are parsed without DTDs, entities or name interning, with size,
  depth, element, distinct-name and tag-length limits, and repeated problems
  in them are counted rather than listed. A cap that is reached is a warning
  in the report, never a crash.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or copy (or clone) this repository into the Binary Ninja
user plugin directory (`Plugins > Open Plugin Folder...`) and restart Binary
Ninja. It needs Binary Ninja build 10601 or later with Python 3 and no other
packages.

## Usage

Open the firmware with `File > Open with Options`, choose the `Mapped` view,
the platform `thumb2` (or `armv7`) and the load address (image base), then
run a command:

| Command | What it does |
|---|---|
| Plugins > Cortex-M Bring-up > Bring Up Image | Pass 1 (tables, handlers, SRAM, core registers, veneers), then waits for Binary Ninja's analysis and runs pass 2 (register programming, bit-band accesses, tables found through VTOR). Uses the SVD file of the `svdPath` setting when it is set. |
| Plugins > Cortex-M Bring-up > Bring Up Image with SVD... | Asks for a CMSIS-SVD file, then does the same with its CPU and interrupt names. |
| Plugins > Cortex-M Bring-up > Show Report (No Changes) | Reports what Bring Up Image finds, decoding register writes from the analysis the view already has; changes nothing and does not wait for analysis. |

Notes:

- A view that is not a little-endian ARM or Thumb view (a Raw view, x86, a
  big-endian `armv7eb`/`thumb2eb` view) is not changed; a message explains how
  to reopen it.
- Commands run as a background task with Cancel; only one runs on a view at
  a time. Pass 1 and pass 2 are one undo step each; cancelling while either
  is applied undoes it. Cancel also works while Binary Ninja analyzes: the
  command stops waiting (the analysis itself goes on), keeps pass 1 (Undo
  reverts it) and skips pass 2.
- Running a command again is safe: existing segments are kept, user names
  and names a loader gave (for example the symbols of an ELF file) are never
  replaced, only Binary Ninja's placeholder names such as `sub_<address>`
  (the plugin updates only names it gave itself, for
  example when an SVD adds interrupt names; it remembers them as soon as
  pass 1 is applied, so this holds after a run that stopped later too), data
  typed differently by the user is left alone, and only `[cortexm]` comment
  lines are replaced.
- With `Reset_Handler` open,
  `Plugins > Main Finder > Find From Current Function (Report Only)` (or
  `Find and Annotate From Current Function`) of Main Finder (`entry-finder`),
  part of the same suite, follows the startup code to `main`.

## Settings

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `cortexm_bringup.svdPath` | SVD file | empty | CMSIS-SVD file read by Bring Up Image (only `<cpu>` and `<interrupt>`). |
| `cortexm_bringup.profile` | Architecture profile | `auto` | `auto`, `armv6-m`, `armv7-m`, `armv8-m.base` or `armv8-m.main`. |
| `cortexm_bringup.maxSramSize` | Largest inferred SRAM size | 1048576 | Largest SRAM segment in bytes (up to 512 MiB); 0 turns SRAM inference off. |
| `cortexm_bringup.mapCorePeripherals` | Map core peripherals | true | Map and type the core register blocks. |
| `cortexm_bringup.decodeStores` | Decode register programming | true | Run pass 2 after analysis (VTOR, MPU, SAU, bit-band). |
| `cortexm_bringup.showReport` | Show report | true | Show the Markdown report after Bring Up Image (Show Report always shows it). |

### Scripting

Bring Up Image stores a summary in the view metadata under
`cortexm_bringup.state` (`format` is `cortexm-bringup` and `version` is `1`;
treat anything else as absent):

```python
info = bv.query_metadata("cortexm_bringup.state")
info["profile"], info["tables"][0]["address"], info.get("sram"), info["handlers"][:3]
```

The analysis in `cortexm_bringup.core` uses only the Python standard library
and works on any bytes. From a clone of this repository, with its root on
`sys.path`:

```python
from cortexm_bringup.core.bringup import analyze, finish
from cortexm_bringup.core.model import Image, Region
from cortexm_bringup.core.report import plaintext

image = Image([Region(0x08000000, open("firmware.bin", "rb").read())])
plan = analyze(image)
print(plaintext(plan, finish(plan, image), "firmware.bin"))
```

Binary Ninja imports the plugin under its folder name, so in its Python
console look the modules up instead of importing them by name:

```python
import sys
bringup = next(m for n, m in sys.modules.items() if n.endswith("cortexm_bringup.core.bringup"))
model = next(m for n, m in sys.modules.items() if n.endswith("cortexm_bringup.core.model"))
```

## Limitations

- Raw little-endian images in a Mapped view only. The plugin checks the load
  address but does not find or change it; reopen the file with the address
  the report suggests (or the one Binary Ninja's base detection finds). The
  check compares load addresses 0x80 apart by the code at the handler
  targets; when several fit exactly as well it says so but cannot tell them
  apart.
- Vendor peripherals are not mapped: use Binary Ninja's SVD import (or
  Firmware Ninja). Only `<cpu>` and `<interrupt>` are read from an SVD.
- RAM contents and their initialization (data and bss copy loops), the
  reset path and the way from `Reset_Handler` to `main` are not recovered;
  a vector table built in RAM is only reported.
- Without an SVD the interrupt count comes from the table's shape and can
  stop early or late; with the default `auto` setting and no evidence, an
  ARMv6-M image is treated as ARMv7-M (the interrupt limit and register
  layouts differ; the report notes when the table also fits ARMv6-M).
- An ARMv8-M image with no SG veneer and no MAIR, SAU or non-secure alias
  write (for example a non-secure image) is treated as ARMv7-M, so its
  PMSAv8 `RBAR`/`RLAR` stores are decoded with the PMSAv7 layout; the report
  marks that layout as assumed. Set the profile for such images.
- Register programming is decoded only from stores whose address Binary
  Ninja resolves to a constant, one function at a time, along straight paths.
  Regions programmed through helper functions with arguments, loops, tables
  or branches between the writes are reported as unresolved, as is any value
  that is not a constant. Reading the MLIL of every function takes time on
  large images (the progress shows it; Cancel works).
- Bit-band accesses are annotated for the ARMv7-M profile only, from
  constant addresses in the MLIL; some ARMv7-M cores (the Cortex-M7) have no
  bit-band regions. With an SVD whose `<cpu>` is `CM7` they are not
  annotated and the report says why; without such an SVD the plugin cannot
  tell a Cortex-M7 from another ARMv7-M core.
- SG veneers are found by their byte pattern. Binary Ninja 6.0's Thumb-2
  disassembler shows the SG encoding as an `LDRD` (literal), so the veneer
  is a label, not a function.

## Prior art

The projects below load or annotate raw Cortex-M images in Binary Ninja, IDA Pro and Ghidra, or decode core registers on a live target. Many thanks to their authors.

- [binaryninja_cortex](https://github.com/kudelskisecurity/binaryninja_cortex) by Nagravision SA / Kudelski Security (Apache-2.0), with forks by Jordan Wiens (psifertex), Gulshan Singh (gsingh93) and Rick Mark (hack-different), is a Binary Ninja view that loads MCU dumps and fills in the vector table for a chosen MCU family.
- The [SVD import](https://github.com/Vector35/binaryninja-api/tree/dev/plugins/svd) built into Binary Ninja by Vector 35 (Apache-2.0), and its archived predecessor [SVD Mapper](https://github.com/Vector35/svdmap) (Apache-2.0), map the peripherals described in a vendor SVD file, including the core blocks when the vendor lists them. This plugin reads only the `<cpu>` and `<interrupt>` elements of an SVD and leaves peripheral mapping to the SVD import.
- The [Base Address Scan Engine](https://binary.ninja/2024/05/21/automatically-identifying-base-addresses.html) and [Firmware Ninja](https://docs.binary.ninja/guide/firmwareninja.html) by Vector 35 (built into Binary Ninja; Firmware Ninja in the Ultimate edition) find load addresses, board memory maps and memory-mapped I/O accesses. This plugin does not detect the load address. It checks the current one against the vector entries and suggests one when they disagree.
- [binaryninja-svd](https://github.com/ehntoo/binaryninja-svd) by Mitch Johnson (Apache-2.0) and [bn_svd_helper](https://github.com/jonpalmisc/bn_svd_helper) by Jon Palmisciano (BSD 3-Clause) add SVD peripherals to Binary Ninja.
- Travis Goodspeed's [MD380 loader script](https://github.com/travisgoodspeed/md380tools/blob/master/playground/binaryninja/md380.py) in md380tools (no repository license; the script carries an MIT notice from Vector 35's NDS loader example), described in PoC||GTFO 16:11, showed how to load a Cortex-M firmware image into Binary Ninja with its vectors.
- For IDA Pro:
  - the Cortex-M raw firmware loader built into IDA 8.3 and later, and `svdimport`, both by Hex-Rays (proprietary);
  - [FirmLoader](https://github.com/Accenture/FirmLoader) by Accenture (Apache-2.0);
  - the Cortex M Firmware module of [idapython](https://github.com/duo-labs/idapython) by Duo Labs (BSD 3-Clause);
  - [idapro-cortex-m-hwregs](https://github.com/stef/idapro-cortex-m-hwregs) by Stefan Marsiske (GPL-3.0), which sets up the segments and structures of the Cortex-M and STM32F2 hardware registers;
  - [IRQScope](https://github.com/shobhit1kapoor/irqscope) by Shobhit Kapoor (MIT);
  - [CMSIScribe](https://github.com/T0mm1-byte/CMSIScribe) by T0mm1-byte (MIT).
- For Ghidra:
  - the `ARMCortex.pspec` processor specification of [Ghidra](https://github.com/NationalSecurityAgency/ghidra) by the NSA (Apache-2.0), which labels the system vectors at address 0;
  - [SVD-Loader-Ghidra](https://github.com/leveldown-security/SVD-Loader-Ghidra) by leveldown security (GNU GPL v3);
  - [GhidraSVD](https://github.com/antoniovazquezblanco/GhidraSVD) by Antonio Vazquez Blanco (no license stated);
  - [ghidra-stm32](https://github.com/wrongbaud/ghidra-stm32) by wrongbaud (MIT);
  - [ghidra-stm32f0](https://github.com/Diverto/ghidra-stm32f0) by Diverto (MIT) and [Ghidra_STM32_Loader](https://github.com/giggi0x00/Ghidra_STM32_Loader) by giggi0x00 (no license stated), STM32 loaders that label the vector table;
  - [ARMify](https://github.com/ARMify-Project/ARMify) by SBA Research (MIT);
  - [FirmXRay](https://github.com/OSUSecLab/FirmXRay) by OSU SecLab (MIT), which recovers the base address and vector table of Cortex-M firmware.
- On a live target or across firmware sets:
  - [arm_gdb](https://github.com/pengi/arm_gdb) by pengi (MIT) shows NVIC, SCB, MPU and SAU registers in GDB;
  - [pyOCD](https://github.com/pyocd/pyOCD) by the pyOCD project (Apache-2.0) debugs Cortex-M targets, core registers included;
  - [SoK-Cortex-M](https://github.com/CactiLab/SoK-Cortex-M) by CactiLab (Apache-2.0), the code of a systematization-of-knowledge paper, measures how firmware uses the MPU and TrustZone-M.

No code from these projects is used. This implementation follows the public Arm ARMv6-M, ARMv7-M and ARMv8-M Architecture Reference Manuals and the CMSIS-SVD format documentation. Register and handler names follow the architecture manuals and the CMSIS naming conventions, the NXP LPC vector checksum and image header words follow NXP's user manuals, and the application properties pointer follows Silicon Labs' bootloader documentation. Arm and Cortex are trademarks of Arm Limited. This plugin is not affiliated with or endorsed by any of these projects, their authors, Vector 35, Hex-Rays, Accenture, Duo Labs, NXP, Silicon Labs or Arm.

## Development

The core in `cortexm_bringup/core/` uses only the Python standard library.
The tests replace Binary Ninja with a stand-in of its Python API
(`tests/fake_binaryninja`), so no Binary Ninja installation is needed. Test
images, SVD files and register-write sequences are built by `tests/fwgen.py`;
`tests/golden.py` holds a few small images compiled by clang and lld from
this repository's own C source (`tools/golden/firmware.c`), stored as base64
text so the tests need no compiler. `python tools/make_golden_images.py`
rebuilds them (it needs `zig` on the `PATH`).

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

Tests that need something outside the repository are skipped unless an
environment variable turns them on:

| Variable | Effect |
|---|---|
| `CORTEXM_BRINGUP_SAMPLES` | A directory: runs the core on every file below it (mapped at 0x08000000 and at 0). |
| `CORTEXM_BRINGUP_PERF` | Any value: also asserts the CPU-time bounds of the large-input scaling tests (machine-dependent, so off by default; the tests still run and check their results without it). |
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stand-in with its sources (the usual install locations are tried without it). |

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license), copied
  unmodified as its header invites; its notice is in `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and contains no code
  of Binary Ninja, but it repeats names, signatures and enumeration values of the Binary
  Ninja Python API ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api),
  MIT license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.
- The tests bundle no third-party code or data; their fixtures are generated, and the golden
  images are compiled from this repository's own source.

MIT, see [LICENSE](LICENSE).
