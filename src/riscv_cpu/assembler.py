"""Two-pass assembler for a practical RV32I assembly subset.

Supported: every RV32I base instruction, the common pseudo-instructions
(``nop``, ``mv``, ``li``, ``la``, ``ret``, ``j``, ``jr``, ``call``,
``beqz``/``bnez``/``bgt``/``ble``/``bgtu``/``bleu``, ``seqz``, ``snez``,
``neg``, ``not``), labels, ABI register names, ``offset(reg)`` memory
operands, and the directives ``.text``, ``.data``, ``.word``, ``.half``,
``.byte``, ``.ascii``, ``.asciz``/``.string``, ``.space``, ``.align``,
``.equ`` and ``.globl`` (ignored).

Text is assembled at ``text_base`` (default 0) and data at ``data_base``
(default 0x8000). ``la`` therefore expands to an absolute ``lui``/``addi``
pair; programs must be loaded at the bases they were assembled for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .isa import (
    MASK32, OP_AUIPC, OP_JALR, OP_LUI, OP_OP, OP_OP_IMM, OP_SYSTEM,
    REGISTER_NAMES, encode_b, encode_i, encode_j, encode_r, encode_s, encode_u,
)

_REGISTERS: dict[str, int] = {name: i for i, name in enumerate(REGISTER_NAMES)}
_REGISTERS.update({f"x{i}": i for i in range(32)})
_REGISTERS["fp"] = 8

_R_OPS = {  # mnemonic -> (funct3, funct7)
    "add": (0b000, 0b0000000), "sub": (0b000, 0b0100000),
    "sll": (0b001, 0b0000000), "slt": (0b010, 0b0000000),
    "sltu": (0b011, 0b0000000), "xor": (0b100, 0b0000000),
    "srl": (0b101, 0b0000000), "sra": (0b101, 0b0100000),
    "or": (0b110, 0b0000000), "and": (0b111, 0b0000000),
}
_I_OPS = {"addi": 0b000, "slti": 0b010, "sltiu": 0b011,
          "xori": 0b100, "ori": 0b110, "andi": 0b111}
_SHIFT_OPS = {"slli": (0b001, 0b0000000), "srli": (0b101, 0b0000000),
              "srai": (0b101, 0b0100000)}
_LOAD_OPS = {"lb": 0b000, "lh": 0b001, "lw": 0b010, "lbu": 0b100, "lhu": 0b101}
_STORE_OPS = {"sb": 0b000, "sh": 0b001, "sw": 0b010}
_BRANCH_OPS = {"beq": 0b000, "bne": 0b001, "blt": 0b100, "bge": 0b101,
               "bltu": 0b110, "bgeu": 0b111}
_CSR_OPS = {"csrrw": 0b001, "csrrs": 0b010, "csrrc": 0b011,
            "csrrwi": 0b101, "csrrsi": 0b110, "csrrci": 0b111}
_CSR_NAMES = {
    "mstatus": 0x300, "mie": 0x304, "mtvec": 0x305, "mscratch": 0x340,
    "mepc": 0x341, "mcause": 0x342, "mtval": 0x343, "mip": 0x344,
    "cycle": 0xC00, "time": 0xC01, "instret": 0xC02,
    "mvendorid": 0xF11, "marchid": 0xF12, "mimpid": 0xF13, "mhartid": 0xF14,
}

_LABEL_RE = re.compile(r"^([A-Za-z_.$][\w.$]*)\s*:\s*(.*)$")
_MEM_RE = re.compile(r"^(.*?)\(\s*([A-Za-z0-9]+)\s*\)$")


class AssemblerError(Exception):
    """Assembly failed; the message carries the 1-based source line."""

    def __init__(self, line: int, message: str) -> None:
        self.line = line
        super().__init__(f"line {line}: {message}")


@dataclass
class AssemblyResult:
    words: list[int]
    text_base: int
    data: bytes
    data_base: int
    symbols: dict[str, int] = field(default_factory=dict)

    def symbol(self, name: str) -> int:
        return self.symbols[name]


def _parse_int(token: str, line: int) -> int:
    token = token.strip()
    try:
        return int(token, 0)
    except ValueError:
        raise AssemblerError(line, f"expected a number, got {token!r}") from None


def _li_words(rd: int, value: int) -> list[int]:
    """Expand ``li rd, value`` into 1-2 instructions (lui/addi pair)."""
    value_signed = value - (1 << 32) if value & 0x8000_0000 and value > 0xFFFF_FFFF // 2 else value
    if -2048 <= value_signed <= 2047:
        return [encode_i(value_signed, 0, 0b000, rd, OP_OP_IMM)]
    v = value & MASK32
    hi = ((v + 0x800) >> 12) & 0xFFFFF
    lo = (v - ((hi << 12) & MASK32)) & MASK32
    lo_signed = lo - (1 << 32) if lo & 0x8000_0000 else lo
    words = [encode_u(hi, rd, OP_LUI)]
    if lo_signed != 0:
        words.append(encode_i(lo_signed, rd, 0b000, rd, OP_OP_IMM))
    return words


class _Assembler:
    def __init__(self, text_base: int, data_base: int) -> None:
        self.text_base = text_base
        self.data_base = data_base
        self.symbols: dict[str, int] = {}
        self.constants: dict[str, int] = {}

    # -- operand helpers ----------------------------------------------------

    def _reg(self, token: str, line: int) -> int:
        try:
            return _REGISTERS[token.strip().lower()]
        except KeyError:
            raise AssemblerError(line, f"unknown register {token!r}") from None

    def _value(self, token: str, line: int) -> int:
        token = token.strip()
        if token in self.constants:
            return self.constants[token]
        return _parse_int(token, line)

    def _target_offset(self, token: str, pc: int, line: int) -> int:
        token = token.strip()
        if token in self.symbols:
            return self.symbols[token] - pc
        if token in self.constants:
            return self.constants[token]
        try:
            return int(token, 0)
        except ValueError:
            raise AssemblerError(line, f"undefined label {token!r}") from None

    def _check_range(self, value: int, lo: int, hi: int, what: str, line: int) -> None:
        if not lo <= value <= hi:
            raise AssemblerError(line, f"{what} {value} out of range [{lo}, {hi}]")

    # -- sizing (pass 1) ------------------------------------------------------

    def _instruction_size(self, mnemonic: str, operands: list[str], line: int) -> int:
        if mnemonic == "li":
            if len(operands) != 2:
                raise AssemblerError(line, "li expects: li rd, value")
            return 4 * len(_li_words(0, self._value(operands[1], line)))
        if mnemonic == "la":
            return 8  # always lui + addi, keeps pass-1 addresses stable
        return 4

    # -- encoding (pass 2) ------------------------------------------------------

    def _encode(self, mnemonic: str, operands: list[str], pc: int, line: int) -> list[int]:
        ops = operands

        def need(n: int) -> None:
            if len(ops) != n:
                raise AssemblerError(
                    line, f"{mnemonic} expects {n} operands, got {len(ops)}")

        # Pseudo-instructions first.
        if mnemonic == "nop":
            need(0)
            return [encode_i(0, 0, 0, 0, OP_OP_IMM)]
        if mnemonic == "mv":
            need(2)
            return [encode_i(0, self._reg(ops[1], line), 0, self._reg(ops[0], line), OP_OP_IMM)]
        if mnemonic == "li":
            need(2)
            return _li_words(self._reg(ops[0], line), self._value(ops[1], line))
        if mnemonic == "la":
            need(2)
            rd = self._reg(ops[0], line)
            addr = self.symbols.get(ops[1].strip())
            if addr is None:
                raise AssemblerError(line, f"undefined label {ops[1]!r}")
            words = _li_words(rd, addr)
            if len(words) == 1:  # pad to the 2 words pass 1 reserved
                words.append(encode_i(0, rd, 0, rd, OP_OP_IMM))
            return words
        if mnemonic == "ret":
            need(0)
            return [encode_i(0, 1, 0, 0, OP_JALR)]
        if mnemonic == "jr":
            need(1)
            return [encode_i(0, self._reg(ops[0], line), 0, 0, OP_JALR)]
        if mnemonic == "j":
            need(1)
            offset = self._target_offset(ops[0], pc, line)
            self._check_range(offset, -(1 << 20), (1 << 20) - 2, "jump offset", line)
            return [encode_j(offset, 0)]
        if mnemonic == "call":
            need(1)
            offset = self._target_offset(ops[0], pc, line)
            self._check_range(offset, -(1 << 20), (1 << 20) - 2, "jump offset", line)
            return [encode_j(offset, 1)]
        if mnemonic in ("beqz", "bnez", "bgt", "ble", "bgtu", "bleu"):
            if mnemonic in ("beqz", "bnez"):
                need(2)
                rs1, rs2 = self._reg(ops[0], line), 0
                base = "beq" if mnemonic == "beqz" else "bne"
            else:
                need(3)
                rs1, rs2 = self._reg(ops[1], line), self._reg(ops[0], line)
                base = {"bgt": "blt", "ble": "bge", "bgtu": "bltu", "bleu": "bgeu"}[mnemonic]
            offset = self._target_offset(ops[-1], pc, line)
            self._check_range(offset, -4096, 4094, "branch offset", line)
            return [encode_b(offset, rs2, rs1, _BRANCH_OPS[base])]
        if mnemonic in ("seqz", "snez", "neg", "not"):
            need(2)
            rd, rs = self._reg(ops[0], line), self._reg(ops[1], line)
            if mnemonic == "seqz":
                return [encode_i(1, rs, 0b011, rd, OP_OP_IMM)]  # sltiu rd, rs, 1
            if mnemonic == "snez":
                return [encode_r(0, rs, 0, 0b011, rd, OP_OP)]  # sltu rd, x0, rs
            if mnemonic == "neg":
                return [encode_r(0b0100000, rs, 0, 0b000, rd, OP_OP)]  # sub rd, x0, rs
            return [encode_i(-1, rs, 0b100, rd, OP_OP_IMM)]  # xori rd, rs, -1

        # Base instructions.
        if mnemonic in _R_OPS:
            need(3)
            funct3, funct7 = _R_OPS[mnemonic]
            return [encode_r(funct7, self._reg(ops[2], line), self._reg(ops[1], line),
                             funct3, self._reg(ops[0], line), OP_OP)]
        if mnemonic in _I_OPS:
            need(3)
            imm = self._value(ops[2], line)
            self._check_range(imm, -2048, 2047, "immediate", line)
            return [encode_i(imm, self._reg(ops[1], line), _I_OPS[mnemonic],
                             self._reg(ops[0], line), OP_OP_IMM)]
        if mnemonic in _SHIFT_OPS:
            need(3)
            shamt = self._value(ops[2], line)
            self._check_range(shamt, 0, 31, "shift amount", line)
            funct3, funct7 = _SHIFT_OPS[mnemonic]
            return [encode_i((funct7 << 5) | shamt, self._reg(ops[1], line), funct3,
                             self._reg(ops[0], line), OP_OP_IMM)]
        if mnemonic in _LOAD_OPS:
            need(2)
            offset, rs1 = self._mem_operand(ops[1], line)
            return [encode_i(offset, rs1, _LOAD_OPS[mnemonic],
                             self._reg(ops[0], line), 0b0000011)]
        if mnemonic in _STORE_OPS:
            need(2)
            offset, rs1 = self._mem_operand(ops[1], line)
            return [encode_s(offset, self._reg(ops[0], line), rs1, _STORE_OPS[mnemonic])]
        if mnemonic in _BRANCH_OPS:
            need(3)
            offset = self._target_offset(ops[2], pc, line)
            self._check_range(offset, -4096, 4094, "branch offset", line)
            if offset & 1:
                raise AssemblerError(line, "branch offset must be even")
            return [encode_b(offset, self._reg(ops[1], line), self._reg(ops[0], line),
                             _BRANCH_OPS[mnemonic])]
        if mnemonic in ("lui", "auipc"):
            need(2)
            imm = self._value(ops[1], line)
            self._check_range(imm, 0, 0xFFFFF, "upper immediate", line)
            opcode = OP_LUI if mnemonic == "lui" else OP_AUIPC
            return [encode_u(imm, self._reg(ops[0], line), opcode)]
        if mnemonic == "jal":
            if len(ops) == 1:
                rd, target = 1, ops[0]
            else:
                need(2)
                rd, target = self._reg(ops[0], line), ops[1]
            offset = self._target_offset(target, pc, line)
            self._check_range(offset, -(1 << 20), (1 << 20) - 2, "jump offset", line)
            return [encode_j(offset, rd)]
        if mnemonic == "jalr":
            if len(ops) == 2:
                offset, rs1 = self._mem_operand(ops[1], line)
                rd = self._reg(ops[0], line)
            else:
                need(3)
                rd = self._reg(ops[0], line)
                rs1 = self._reg(ops[1], line)
                offset = self._value(ops[2], line)
            self._check_range(offset, -2048, 2047, "immediate", line)
            return [encode_i(offset, rs1, 0, rd, OP_JALR)]
        if mnemonic in _CSR_OPS:
            need(3)
            rd = self._reg(ops[0], line)
            csr_token = ops[1].strip().lower()
            csr = _CSR_NAMES.get(csr_token)
            if csr is None:
                csr = _parse_int(csr_token, line)
            self._check_range(csr, 0, 0xFFF, "CSR address", line)
            if mnemonic.endswith("i"):
                zimm = self._value(ops[2], line)
                self._check_range(zimm, 0, 31, "CSR immediate", line)
                rs1_field = zimm
            else:
                rs1_field = self._reg(ops[2], line)
            return [encode_i(csr, rs1_field, _CSR_OPS[mnemonic], rd, OP_SYSTEM)]
        if mnemonic in ("ecall", "ebreak", "mret", "wfi", "fence", "fence.i"):
            need(0)
            return [{"ecall": 0x00000073, "ebreak": 0x00100073, "mret": 0x30200073,
                     "wfi": 0x10500073, "fence": 0x0FF0000F,
                     "fence.i": 0x0000100F}[mnemonic]]
        raise AssemblerError(line, f"unknown instruction {mnemonic!r}")

    def _mem_operand(self, token: str, line: int) -> tuple[int, int]:
        match = _MEM_RE.match(token.strip())
        if not match:
            raise AssemblerError(line, f"expected offset(reg), got {token!r}")
        offset_token, reg_token = match.groups()
        offset = self._value(offset_token, line) if offset_token.strip() else 0
        self._check_range(offset, -2048, 2047, "memory offset", line)
        return offset, self._reg(reg_token, line)

    # -- directives -------------------------------------------------------------

    def _directive_size(self, name: str, rest: str, line: int, offset: int) -> int:
        if name in (".word", ".half", ".byte"):
            count = len([t for t in rest.split(",") if t.strip()])
            return count * {".word": 4, ".half": 2, ".byte": 1}[name]
        if name in (".ascii", ".asciz", ".string"):
            blob = self._string_bytes(rest, line)
            return len(blob) + (0 if name == ".ascii" else 1)
        if name == ".space":
            return self._value(rest, line)
        if name == ".align":
            power = self._value(rest, line)
            boundary = 1 << power
            return (-offset) % boundary
        if name in (".text", ".data", ".globl", ".global", ".equ", ".section"):
            return 0
        raise AssemblerError(line, f"unknown directive {name!r}")

    def _string_bytes(self, rest: str, line: int) -> bytes:
        rest = rest.strip()
        if len(rest) < 2 or rest[0] != '"' or rest[-1] != '"':
            raise AssemblerError(line, "expected a quoted string")
        return bytes(rest[1:-1], "utf-8").decode("unicode_escape").encode("latin-1")

    def _emit_directive(self, name: str, rest: str, line: int, out: bytearray) -> None:
        if name in (".word", ".half", ".byte"):
            size = {".word": 4, ".half": 2, ".byte": 1}[name]
            for token in rest.split(","):
                token = token.strip()
                if not token:
                    continue
                value = self.symbols.get(token, None)
                if value is None:
                    value = self._value(token, line)
                out += (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
        elif name in (".ascii", ".asciz", ".string"):
            out += self._string_bytes(rest, line)
            if name != ".ascii":
                out += b"\x00"
        elif name == ".space":
            out += bytes(self._value(rest, line))
        elif name == ".align":
            boundary = 1 << self._value(rest, line)
            out += bytes((-len(out)) % boundary)

    # -- driver -------------------------------------------------------------------

    def assemble(self, source: str) -> AssemblyResult:
        # Pass 1: assign addresses to labels, collect constants.
        section = "text"
        offsets = {"text": 0, "data": 0}
        parsed: list[tuple[int, str, str]] = []  # (line, section, text)
        for lineno, raw in enumerate(source.splitlines(), start=1):
            text = raw.split("#", 1)[0].strip()
            while True:
                match = _LABEL_RE.match(text)
                if not match:
                    break
                label, text = match.group(1), match.group(2).strip()
                if label in self.symbols:
                    raise AssemblerError(lineno, f"duplicate label {label!r}")
                base = self.text_base if section == "text" else self.data_base
                self.symbols[label] = base + offsets[section]
            if not text:
                continue
            if text.startswith("."):
                parts = text.split(None, 1)
                name = parts[0].lower()
                rest = parts[1] if len(parts) > 1 else ""
                if name == ".text" or (name == ".section" and ".text" in rest):
                    section = "text"
                    continue
                if name == ".data" or (name == ".section" and ".data" in rest):
                    section = "data"
                    continue
                if name == ".equ":
                    cname, _, cvalue = rest.partition(",")
                    self.constants[cname.strip()] = _parse_int(cvalue, lineno)
                    continue
                size = self._directive_size(name, rest, lineno, offsets[section])
                parsed.append((lineno, section, text))
                offsets[section] += size
                continue
            if section != "text":
                raise AssemblerError(lineno, "instruction inside .data section")
            mnemonic, operands = self._split_instruction(text)
            offsets["text"] += self._instruction_size(mnemonic, operands, lineno)
            parsed.append((lineno, section, text))

        if self.text_base + offsets["text"] > self.data_base and offsets["data"]:
            raise AssemblerError(0, "text segment overlaps data segment")

        # Pass 2: encode.
        words: list[int] = []
        data = bytearray()
        text_offset = 0
        for lineno, section, text in parsed:
            if text.startswith("."):
                parts = text.split(None, 1)
                name = parts[0].lower()
                rest = parts[1] if len(parts) > 1 else ""
                if section == "data":
                    self._emit_directive(name, rest, lineno, data)
                else:
                    blob = bytearray()
                    self._emit_directive(name, rest, lineno, blob)
                    if len(blob) % 4:
                        blob += bytes(4 - len(blob) % 4)
                    words.extend(
                        int.from_bytes(blob[i:i + 4], "little")
                        for i in range(0, len(blob), 4))
                    text_offset += len(blob)
                continue
            mnemonic, operands = self._split_instruction(text)
            pc = self.text_base + text_offset
            encoded = self._encode(mnemonic, operands, pc, lineno)
            words.extend(encoded)
            text_offset += 4 * len(encoded)

        return AssemblyResult(words=words, text_base=self.text_base,
                              data=bytes(data), data_base=self.data_base,
                              symbols=dict(self.symbols))

    @staticmethod
    def _split_instruction(text: str) -> tuple[str, list[str]]:
        parts = text.split(None, 1)
        mnemonic = parts[0].lower()
        if len(parts) == 1:
            return mnemonic, []
        return mnemonic, [op.strip() for op in parts[1].split(",")]


def assemble(source: str, text_base: int = 0, data_base: int = 0x8000) -> AssemblyResult:
    """Assemble ``source`` and return words, data blob and symbol table."""
    return _Assembler(text_base, data_base).assemble(source)
