"""Fake Binary Ninja views of synthetic firmware (Mapped views with a thumb2 or armv7 platform)."""

from __future__ import annotations

from typing import Optional

import binaryninja as bn

from fwgen import Firmware


def mapped_view(fw: Firmware, arch: str = "thumb2", filename: str = "firmware.bin",
                segments: Optional[list] = None, entry: bool = True) -> bn.BinaryView:
    """``fw`` loaded as a Mapped view at its base, one readable and executable segment backed by the file.

    Like Binary Ninja's Mapped view, the load address is an entry point, so
    analysis has created a function there (with the view's platform) unless
    ``entry`` is false.  As in Binary Ninja, that entry function is not
    ``auto``: the entry point is created as a user function.
    """
    architecture = bn.Architecture[arch]
    flags = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable
    view = bn.BinaryView(fw.bytes(), start=fw.base, arch=architecture, platform=architecture.standalone_platform,
                         segments=segments if segments is not None else [bn.Segment(fw.base, len(fw.data), flags)],
                         filename=filename)
    if entry:
        view.add_fake_function(fw.base, architecture.standalone_platform, entry=True)
    return view
