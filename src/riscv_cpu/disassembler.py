"""Disassembler: 32-bit word -> canonical assembly text.

Branch and jump operands print as signed byte offsets, so disassembly
round-trips through the assembler. Pass ``pc`` to append the absolute
target as a comment for human readers.
"""

from __future__ import annotations

from .isa import REGISTER_NAMES, decode

_CSR_NAMES = {
    0x300: "mstatus", 0x304: "mie", 0x305: "mtvec", 0x340: "mscratch",
    0x341: "mepc", 0x342: "mcause", 0x343: "mtval", 0x344: "mip",
    0xC00: "cycle", 0xC01: "time", 0xC02: "instret",
    0xF11: "mvendorid", 0xF12: "marchid", 0xF13: "mimpid", 0xF14: "mhartid",
}


def _r(index: int) -> str:
    return REGISTER_NAMES[index]


def disassemble(word: int, pc: int | None = None) -> str:
    """Return the assembly text for one instruction word."""
    inst = decode(word)
    m = inst.mnemonic
    if m is None:
        return f".word 0x{word & 0xFFFF_FFFF:08x}"
    rd, rs1, rs2, imm = _r(inst.rd), _r(inst.rs1), _r(inst.rs2), inst.imm

    if m in ("add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and"):
        return f"{m} {rd}, {rs1}, {rs2}"
    if m in ("addi", "slti", "sltiu", "xori", "ori", "andi"):
        return f"{m} {rd}, {rs1}, {imm}"
    if m in ("slli", "srli", "srai"):
        return f"{m} {rd}, {rs1}, {inst.shamt}"
    if m in ("lb", "lh", "lw", "lbu", "lhu"):
        return f"{m} {rd}, {imm}({rs1})"
    if m in ("sb", "sh", "sw"):
        return f"{m} {rs2}, {imm}({rs1})"
    if m in ("beq", "bne", "blt", "bge", "bltu", "bgeu"):
        text = f"{m} {rs1}, {rs2}, {imm}"
        return text + (f"  # -> 0x{(pc + imm) & 0xFFFF_FFFF:08x}" if pc is not None else "")
    if m in ("lui", "auipc"):
        return f"{m} {rd}, 0x{(imm >> 12) & 0xFFFFF:x}"
    if m == "jal":
        text = f"jal {rd}, {imm}"
        return text + (f"  # -> 0x{(pc + imm) & 0xFFFF_FFFF:08x}" if pc is not None else "")
    if m == "jalr":
        return f"jalr {rd}, {imm}({rs1})"
    if m in ("csrrw", "csrrs", "csrrc"):
        csr = _CSR_NAMES.get(inst.csr, f"0x{inst.csr:03x}")
        return f"{m} {rd}, {csr}, {rs1}"
    if m in ("csrrwi", "csrrsi", "csrrci"):
        csr = _CSR_NAMES.get(inst.csr, f"0x{inst.csr:03x}")
        return f"{m} {rd}, {csr}, {inst.rs1}"
    return m  # ecall, ebreak, mret, wfi, fence, fence.i


def disassemble_program(words: list[int], base: int = 0) -> str:
    """Disassemble a word list with addresses, one instruction per line."""
    lines = []
    for i, word in enumerate(words):
        pc = base + 4 * i
        lines.append(f"{pc:08x}:  {word & 0xFFFF_FFFF:08x}  {disassemble(word, pc)}")
    return "\n".join(lines)
