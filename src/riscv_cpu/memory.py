"""Byte-addressable little-endian main memory."""

from __future__ import annotations


class AccessFault(Exception):
    """Raised when an access falls outside the memory array."""

    def __init__(self, address: int, size: int, write: bool) -> None:
        self.address = address
        self.size = size
        self.write = write
        kind = "store" if write else "load"
        super().__init__(f"{kind} access fault at 0x{address:08x} ({size} bytes)")


class Memory:
    """A flat, byte-addressable, little-endian memory of ``size`` bytes.

    Addresses are absolute; the array covers ``[0, size)``. Alignment is the
    CPU's responsibility (it must raise the architecturally correct trap);
    this class only checks bounds.
    """

    def __init__(self, size: int = 1 << 20) -> None:
        if size <= 0:
            raise ValueError("memory size must be positive")
        self.size = size
        self.data = bytearray(size)

    def _check(self, address: int, size: int, write: bool) -> None:
        if address < 0 or address + size > self.size:
            raise AccessFault(address & 0xFFFF_FFFF, size, write)

    def read(self, address: int, size: int) -> int:
        """Read ``size`` (1, 2 or 4) bytes little-endian as an unsigned int."""
        self._check(address, size, write=False)
        return int.from_bytes(self.data[address:address + size], "little")

    def write(self, address: int, size: int, value: int) -> None:
        """Write the low ``size`` bytes of ``value`` little-endian."""
        self._check(address, size, write=True)
        mask = (1 << (8 * size)) - 1
        self.data[address:address + size] = (value & mask).to_bytes(size, "little")

    def read_bytes(self, address: int, length: int) -> bytes:
        self._check(address, length, write=False)
        return bytes(self.data[address:address + length])

    def write_bytes(self, address: int, blob: bytes) -> None:
        self._check(address, len(blob), write=True)
        self.data[address:address + len(blob)] = blob

    def load_words(self, words: list[int], address: int = 0) -> None:
        """Load a list of 32-bit words starting at ``address``."""
        blob = b"".join((w & 0xFFFF_FFFF).to_bytes(4, "little") for w in words)
        self.write_bytes(address, blob)

    def dump_words(self, address: int, count: int) -> list[int]:
        return [self.read(address + 4 * i, 4) for i in range(count)]
