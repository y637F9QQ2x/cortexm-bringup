"""Bounds-checked little-endian reads over a memoryview, and a windowed pattern search."""

from __future__ import annotations

from typing import Callable, Iterator, Optional, Tuple, Union

from .errors import ParseError

__all__ = ["WINDOW", "ByteReader"]

#: Bytes searched by one ``bytes.find`` call: a large image is never handed to one C-level call.
WINDOW = 1 << 20

Tick = Optional[Callable[[], None]]


class ByteReader:
    """Read-only, bounds-checked access to ``data`` mapped at address ``base``.

    Every read checks its range first and raises :class:`ParseError` when it
    falls outside the buffer, so callers never see ``IndexError`` or a short
    slice.  Words are little-endian (the only byte order this plugin handles).
    """

    __slots__ = ("_view", "base", "end")

    def __init__(self, data: Union[bytes, bytearray, memoryview], base: int = 0) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("ByteReader needs bytes, a bytearray or a memoryview")
        if not isinstance(base, int) or isinstance(base, bool) or base < 0:
            raise ValueError("the base address must be a non-negative integer")
        view = memoryview(data)
        if view.ndim != 1 or view.itemsize != 1:
            raise TypeError("ByteReader needs a one-dimensional byte buffer")
        self._view = view.toreadonly()
        self.base = base
        self.end = base + len(view)

    def __len__(self) -> int:
        return self.end - self.base

    def contains(self, addr: int, n: int = 1) -> bool:
        """Whether the ``n`` bytes at ``addr`` all lie inside the buffer."""
        return n >= 0 and self.base <= addr and addr + n <= self.end

    def _offset(self, addr: int, n: int) -> int:
        if not self.contains(addr, n):
            raise ParseError(f"read of {n} bytes outside {self.base:#x}-{self.end:#x}", addr)
        return addr - self.base

    def read(self, addr: int, n: int) -> bytes:
        offset = self._offset(addr, n)
        return bytes(self._view[offset:offset + n])

    def u16(self, addr: int) -> int:
        offset = self._offset(addr, 2)
        return int.from_bytes(self._view[offset:offset + 2], "little")

    def u32(self, addr: int) -> int:
        offset = self._offset(addr, 4)
        return int.from_bytes(self._view[offset:offset + 4], "little")

    def windows(self, start: Optional[int] = None, end: Optional[int] = None, size: int = WINDOW,
                overlap: int = 0) -> Iterator[Tuple[int, int, int]]:
        """``(lo, hi, own_end)`` windows covering ``start`` to ``end`` (clipped to the buffer).

        Each window spans at most ``size + overlap`` bytes; a match that starts
        in ``lo`` to ``own_end`` belongs to that window, so a pattern up to
        ``overlap + 1`` bytes long is found exactly once even across window
        edges.
        """
        if size <= 0 or overlap < 0:
            raise ValueError("windows need a positive size and a non-negative overlap")
        lo = self.base if start is None else max(start, self.base)
        stop = self.end if end is None else min(end, self.end)
        while lo < stop:
            own_end = min(lo + size, stop)
            yield lo, min(own_end + overlap, stop), own_end
            lo = own_end

    def find_all(self, pattern: bytes, start: Optional[int] = None, end: Optional[int] = None,
                 step_align: int = 1, tick: Tick = None) -> Iterator[int]:
        """Addresses (multiples of ``step_align``) where ``pattern`` starts, in ascending order.

        The search runs one ``bytes.find`` per window of :data:`WINDOW` bytes,
        so it can be cancelled between windows and never holds the GIL for a
        whole large image.
        """
        if not pattern:
            raise ValueError("an empty pattern matches everywhere")
        if step_align <= 0:
            raise ValueError("step_align must be positive")
        for lo, hi, own_end in self.windows(start, end, WINDOW, len(pattern) - 1):
            if tick is not None:
                tick()
            # The chunk ends len(pattern) - 1 bytes past own_end, so every match found in it starts before
            # own_end, and the next window (which starts at own_end) cannot find it again.
            chunk = bytes(self._view[lo - self.base:hi - self.base])
            position = chunk.find(pattern)
            while position >= 0:
                hit = lo + position
                if hit % step_align == 0:
                    yield hit
                position = chunk.find(pattern, position + 1)
