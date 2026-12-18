"""RV32I instruction encoding and decoding, written from the ISA spec.

Everything in this module is pure bit manipulation: given a 32-bit word it
produces a decoded :class:`Instruction`; given fields it encodes a word.
The CPU, assembler, disassembler and pipeline model all share this layer so
there is exactly one place where bit layouts live.
"""

from __future__ import annotations

from dataclasses import dataclass

MASK32 = 0xFFFF_FFFF

# ABI register names, index == register number.
REGISTER_NAMES = (
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
)

# Opcodes (bits 6:0).
OP_LOAD = 0b0000011
OP_FENCE = 0b0001111
OP_OP_IMM = 0b0010011
OP_AUIPC = 0b0010111
OP_STORE = 0b0100011
OP_OP = 0b0110011
OP_LUI = 0b0110111
OP_BRANCH = 0b1100011
OP_JALR = 0b1100111
OP_JAL = 0b1101111
OP_SYSTEM = 0b1110011


def to_signed32(value: int) -> int:
    """Interpret the low 32 bits of ``value`` as a signed integer."""
    value &= MASK32
    return value - (1 << 32) if value & 0x8000_0000 else value


def sign_extend(value: int, bits: int) -> int:
    """Sign-extend a ``bits``-wide two's-complement value to a Python int."""
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


@dataclass(frozen=True)
class Instruction:
    """A decoded 32-bit instruction word.

    ``imm`` is already sign-extended according to the instruction format
    (for U-type it is the full ``imm20 << 12`` value). ``mnemonic`` is
    ``None`` when the encoding is not a legal RV32I instruction.
    """

    word: int
    opcode: int
    rd: int
    rs1: int
    rs2: int
    funct3: int
    funct7: int
    imm: int
    mnemonic: str | None

    @property
    def shamt(self) -> int:
        """Shift amount (the rs2 field) for shift-immediate instructions."""
        return self.rs2

    @property
    def csr(self) -> int:
        """CSR address (the I-type immediate field) for SYSTEM instructions."""
        return (self.word >> 20) & 0xFFF

    @property
    def writes_rd(self) -> bool:
        if self.mnemonic is None:
            return False
        if self.opcode in (OP_LOAD, OP_OP_IMM, OP_AUIPC, OP_OP, OP_LUI, OP_JALR, OP_JAL):
            return True
        return self.opcode == OP_SYSTEM and self.funct3 != 0

    @property
    def reads_rs1(self) -> bool:
        if self.mnemonic is None:
            return False
        if self.opcode in (OP_LOAD, OP_OP_IMM, OP_STORE, OP_OP, OP_BRANCH, OP_JALR):
            return True
        # CSR register forms read rs1; immediate forms (funct3 >= 5) do not.
        return self.opcode == OP_SYSTEM and 1 <= self.funct3 <= 3

    @property
    def reads_rs2(self) -> bool:
        return self.mnemonic is not None and self.opcode in (OP_STORE, OP_OP, OP_BRANCH)

    @property
    def is_load(self) -> bool:
        return self.opcode == OP_LOAD and self.mnemonic is not None

    @property
    def is_store(self) -> bool:
        return self.opcode == OP_STORE and self.mnemonic is not None

    @property
    def is_control(self) -> bool:
        return self.mnemonic is not None and self.opcode in (OP_BRANCH, OP_JAL, OP_JALR)


# --------------------------------------------------------------------------
# Encoding helpers (used by the assembler)
# --------------------------------------------------------------------------

def encode_r(funct7: int, rs2: int, rs1: int, funct3: int, rd: int, opcode: int) -> int:
    return ((funct7 & 0x7F) << 25 | (rs2 & 0x1F) << 20 | (rs1 & 0x1F) << 15
            | (funct3 & 0x7) << 12 | (rd & 0x1F) << 7 | opcode)


def encode_i(imm: int, rs1: int, funct3: int, rd: int, opcode: int) -> int:
    return ((imm & 0xFFF) << 20 | (rs1 & 0x1F) << 15
            | (funct3 & 0x7) << 12 | (rd & 0x1F) << 7 | opcode)


def encode_s(imm: int, rs2: int, rs1: int, funct3: int, opcode: int = OP_STORE) -> int:
    imm &= 0xFFF
    return ((imm >> 5) << 25 | (rs2 & 0x1F) << 20 | (rs1 & 0x1F) << 15
            | (funct3 & 0x7) << 12 | (imm & 0x1F) << 7 | opcode)


def encode_b(imm: int, rs2: int, rs1: int, funct3: int, opcode: int = OP_BRANCH) -> int:
    imm &= 0x1FFF
    return (((imm >> 12) & 1) << 31 | ((imm >> 5) & 0x3F) << 25
            | (rs2 & 0x1F) << 20 | (rs1 & 0x1F) << 15 | (funct3 & 0x7) << 12
            | ((imm >> 1) & 0xF) << 8 | ((imm >> 11) & 1) << 7 | opcode)


def encode_u(imm20: int, rd: int, opcode: int) -> int:
    return (imm20 & 0xFFFFF) << 12 | (rd & 0x1F) << 7 | opcode


def encode_j(imm: int, rd: int, opcode: int = OP_JAL) -> int:
    imm &= 0x1FFFFF
    return (((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3FF) << 21
            | ((imm >> 11) & 1) << 20 | ((imm >> 12) & 0xFF) << 12
            | (rd & 0x1F) << 7 | opcode)


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------

_R_TYPE = {
    (0b000, 0b0000000): "add", (0b000, 0b0100000): "sub",
    (0b001, 0b0000000): "sll", (0b010, 0b0000000): "slt",
    (0b011, 0b0000000): "sltu", (0b100, 0b0000000): "xor",
    (0b101, 0b0000000): "srl", (0b101, 0b0100000): "sra",
    (0b110, 0b0000000): "or", (0b111, 0b0000000): "and",
}
_OP_IMM = {0b000: "addi", 0b010: "slti", 0b011: "sltiu", 0b100: "xori",
           0b110: "ori", 0b111: "andi"}
_SHIFT_IMM = {(0b001, 0b0000000): "slli", (0b101, 0b0000000): "srli",
              (0b101, 0b0100000): "srai"}
_LOAD = {0b000: "lb", 0b001: "lh", 0b010: "lw", 0b100: "lbu", 0b101: "lhu"}
_STORE = {0b000: "sb", 0b001: "sh", 0b010: "sw"}
_BRANCH = {0b000: "beq", 0b001: "bne", 0b100: "blt", 0b101: "bge",
           0b110: "bltu", 0b111: "bgeu"}
_CSR = {0b001: "csrrw", 0b010: "csrrs", 0b011: "csrrc",
        0b101: "csrrwi", 0b110: "csrrsi", 0b111: "csrrci"}


def _mnemonic(word: int, opcode: int, funct3: int, funct7: int) -> str | None:
    if opcode == OP_LUI:
        return "lui"
    if opcode == OP_AUIPC:
        return "auipc"
    if opcode == OP_JAL:
        return "jal"
    if opcode == OP_JALR:
        return "jalr" if funct3 == 0 else None
    if opcode == OP_BRANCH:
        return _BRANCH.get(funct3)
    if opcode == OP_LOAD:
        return _LOAD.get(funct3)
    if opcode == OP_STORE:
        return _STORE.get(funct3)
    if opcode == OP_OP_IMM:
        if funct3 in (0b001, 0b101):
            return _SHIFT_IMM.get((funct3, funct7))
        return _OP_IMM.get(funct3)
    if opcode == OP_OP:
        return _R_TYPE.get((funct3, funct7))
    if opcode == OP_FENCE:
        if funct3 == 0b000:
            return "fence"
        if funct3 == 0b001:
            return "fence.i"
        return None
    if opcode == OP_SYSTEM:
        if funct3 == 0:
            return {0x00000073: "ecall", 0x00100073: "ebreak",
                    0x30200073: "mret", 0x10500073: "wfi"}.get(word)
        return _CSR.get(funct3)
    return None


def decode(word: int) -> Instruction:
    """Decode one 32-bit instruction word."""
    word &= MASK32
    opcode = word & 0x7F
    rd = (word >> 7) & 0x1F
    funct3 = (word >> 12) & 0x7
    rs1 = (word >> 15) & 0x1F
    rs2 = (word >> 20) & 0x1F
    funct7 = (word >> 25) & 0x7F

    if opcode in (OP_STORE,):
        imm = sign_extend(((word >> 25) << 5) | ((word >> 7) & 0x1F), 12)
    elif opcode == OP_BRANCH:
        imm = sign_extend(((word >> 31) << 12) | (((word >> 7) & 1) << 11)
                          | (((word >> 25) & 0x3F) << 5) | (((word >> 8) & 0xF) << 1), 13)
    elif opcode in (OP_LUI, OP_AUIPC):
        imm = word & 0xFFFFF000
    elif opcode == OP_JAL:
        imm = sign_extend(((word >> 31) << 20) | (((word >> 12) & 0xFF) << 12)
                          | (((word >> 20) & 1) << 11) | (((word >> 21) & 0x3FF) << 1), 21)
    else:  # I-type and everything else
        imm = sign_extend(word >> 20, 12)

    return Instruction(word=word, opcode=opcode, rd=rd, rs1=rs1, rs2=rs2,
                       funct3=funct3, funct7=funct7, imm=imm,
                       mnemonic=_mnemonic(word, opcode, funct3, funct7))
