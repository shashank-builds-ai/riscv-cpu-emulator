"""RV32I fetch/decode/execute core with CSRs and M-mode trap handling.

Semantics notes (all deliberate, all tested):

* ``x0`` is hardwired to zero; writes to it are discarded.
* All arithmetic wraps modulo 2**32; signed comparisons reinterpret the
  operands as two's complement.
* ``ECALL`` with no trap handler installed (``mtvec == 0``) halts the
  machine cleanly with the exit code taken from ``a0`` -- the convention
  bare-metal test programs in this repo use. With a handler installed it
  traps to ``mtvec`` like real hardware. ``EBREAK`` behaves the same way
  (halt reason ``"ebreak"`` when no handler is installed).
* Any other trap (illegal instruction, misaligned access, access fault)
  with ``mtvec == 0`` raises :class:`TrapError` to the host instead of
  silently looping, so tests can assert on the exact cause.
* Trap entry records ``mepc``/``mcause``/``mtval``, saves ``mstatus.MIE``
  into ``MPIE`` and clears ``MIE``; ``MRET`` restores ``MIE`` from ``MPIE``
  and jumps to ``mepc``. Vectored ``mtvec`` mode (low bits ``01``) jumps to
  ``base + 4 * cause``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .isa import MASK32, Instruction, decode, to_signed32
from .memory import AccessFault, Memory

# mcause codes (exceptions; interrupts would set the top bit).
CAUSE_INSTRUCTION_MISALIGNED = 0
CAUSE_INSTRUCTION_ACCESS_FAULT = 1
CAUSE_ILLEGAL_INSTRUCTION = 2
CAUSE_BREAKPOINT = 3
CAUSE_LOAD_MISALIGNED = 4
CAUSE_LOAD_ACCESS_FAULT = 5
CAUSE_STORE_MISALIGNED = 6
CAUSE_STORE_ACCESS_FAULT = 7
CAUSE_ECALL_FROM_M = 11

# CSR addresses implemented by this core.
CSR_MSTATUS = 0x300
CSR_MIE = 0x304
CSR_MTVEC = 0x305
CSR_MSCRATCH = 0x340
CSR_MEPC = 0x341
CSR_MCAUSE = 0x342
CSR_MTVAL = 0x343
CSR_MIP = 0x344
CSR_CYCLE = 0xC00
CSR_TIME = 0xC01
CSR_INSTRET = 0xC02
CSR_MVENDORID = 0xF11
CSR_MARCHID = 0xF12
CSR_MIMPID = 0xF13
CSR_MHARTID = 0xF14

_KNOWN_CSRS = {
    CSR_MSTATUS, CSR_MIE, CSR_MTVEC, CSR_MSCRATCH, CSR_MEPC, CSR_MCAUSE,
    CSR_MTVAL, CSR_MIP, CSR_CYCLE, CSR_TIME, CSR_INSTRET,
    CSR_MVENDORID, CSR_MARCHID, CSR_MIMPID, CSR_MHARTID,
}

_MSTATUS_MIE = 1 << 3
_MSTATUS_MPIE = 1 << 7


class TrapError(Exception):
    """A trap occurred with no handler installed (``mtvec == 0``)."""

    def __init__(self, cause: int, pc: int, tval: int) -> None:
        self.cause = cause
        self.pc = pc
        self.tval = tval
        super().__init__(
            f"trap cause={cause} at pc=0x{pc:08x} mtval=0x{tval:08x} (no handler)"
        )


class _Trap(Exception):
    """Internal control-flow exception carrying a trap to the run loop."""

    def __init__(self, cause: int, tval: int) -> None:
        self.cause = cause
        self.tval = tval & MASK32


@dataclass
class RunResult:
    halted: bool
    reason: str  # "ecall", "ebreak", "step-limit"
    exit_code: int
    instructions: int


@dataclass
class Stats:
    instructions: int = 0
    loads: int = 0
    stores: int = 0
    branches_taken: int = 0
    branches_not_taken: int = 0
    jumps: int = 0
    traps: int = 0


@dataclass
class CPU:
    """A single-hart RV32I core."""

    memory_size: int = 1 << 20
    memory: Memory = field(init=False)
    regs: list[int] = field(init=False)
    pc: int = 0
    csrs: dict[int, int] = field(init=False)
    halted: bool = False
    halt_reason: str = ""
    exit_code: int = 0
    stats: Stats = field(default_factory=Stats)
    # Dynamic instruction trace: (pc, word) per retired instruction.
    trace: list[tuple[int, int]] = field(default_factory=list)
    record_trace: bool = True

    def __post_init__(self) -> None:
        self.memory = Memory(self.memory_size)
        self.regs = [0] * 32
        self.regs[2] = self.memory_size  # sp starts at top of memory
        self.csrs = {addr: 0 for addr in _KNOWN_CSRS}

    # -- register / CSR access ------------------------------------------------

    def _set_reg(self, index: int, value: int) -> None:
        if index != 0:  # x0 is hardwired zero
            self.regs[index] = value & MASK32

    def reg(self, index: int) -> int:
        return self.regs[index]

    def read_csr(self, address: int) -> int:
        if address not in _KNOWN_CSRS:
            raise _Trap(CAUSE_ILLEGAL_INSTRUCTION, 0)
        if address == CSR_CYCLE:
            return self.stats.instructions & MASK32
        if address == CSR_INSTRET:
            return self.stats.instructions & MASK32
        if address == CSR_TIME:
            return self.stats.instructions & MASK32
        return self.csrs[address]

    def write_csr(self, address: int, value: int) -> None:
        if address not in _KNOWN_CSRS:
            raise _Trap(CAUSE_ILLEGAL_INSTRUCTION, 0)
        if (address >> 10) & 0b11 == 0b11:  # read-only CSR space
            raise _Trap(CAUSE_ILLEGAL_INSTRUCTION, 0)
        self.csrs[address] = value & MASK32

    # -- program loading --------------------------------------------------------

    def load_program(self, words: list[int], address: int = 0) -> None:
        self.memory.load_words(words, address)
        self.pc = address

    def load_assembly(self, result) -> None:  # noqa: ANN001 - AssemblyResult
        """Load an :class:`~riscv_cpu.assembler.AssemblyResult`."""
        self.memory.load_words(result.words, result.text_base)
        if result.data:
            self.memory.write_bytes(result.data_base, result.data)
        self.pc = result.text_base

    # -- trap handling ------------------------------------------------------------

    def _enter_trap(self, cause: int, tval: int, fault_pc: int) -> None:
        self.stats.traps += 1
        mtvec = self.csrs[CSR_MTVEC]
        if mtvec == 0:
            if cause == CAUSE_ECALL_FROM_M:
                self.halted = True
                self.halt_reason = "ecall"
                self.exit_code = to_signed32(self.regs[10])  # a0
                return
            if cause == CAUSE_BREAKPOINT:
                self.halted = True
                self.halt_reason = "ebreak"
                self.exit_code = to_signed32(self.regs[10])
                return
            raise TrapError(cause, fault_pc, tval)
        self.csrs[CSR_MEPC] = fault_pc & MASK32
        self.csrs[CSR_MCAUSE] = cause
        self.csrs[CSR_MTVAL] = tval & MASK32
        mstatus = self.csrs[CSR_MSTATUS]
        if mstatus & _MSTATUS_MIE:
            mstatus |= _MSTATUS_MPIE
        else:
            mstatus &= ~_MSTATUS_MPIE
        mstatus &= ~_MSTATUS_MIE
        self.csrs[CSR_MSTATUS] = mstatus
        base = mtvec & ~0b11
        if mtvec & 0b11 == 0b01:  # vectored mode
            self.pc = (base + 4 * cause) & MASK32
        else:
            self.pc = base

    # -- execution ------------------------------------------------------------------

    def step(self) -> Instruction:
        """Execute one instruction. Returns the decoded instruction."""
        if self.halted:
            raise RuntimeError("CPU is halted")
        pc = self.pc
        if pc & 0b11:
            self._enter_trap(CAUSE_INSTRUCTION_MISALIGNED, pc, pc)
            return decode(0)
        try:
            word = self.memory.read(pc, 4)
        except AccessFault:
            self._enter_trap(CAUSE_INSTRUCTION_ACCESS_FAULT, pc, pc)
            return decode(0)
        inst = decode(word)
        if inst.mnemonic is None:
            self._enter_trap(CAUSE_ILLEGAL_INSTRUCTION, word, pc)
            return inst
        next_pc = (pc + 4) & MASK32
        try:
            next_pc = self._execute(inst, pc, next_pc)
        except _Trap as trap:
            # The instruction entered execute (ecall/ebreak/trapping access),
            # so it counts toward instructions executed and the trace.
            self.stats.instructions += 1
            if self.record_trace:
                self.trace.append((pc, word))
            self._enter_trap(trap.cause, trap.tval, pc)
            return inst
        self.pc = next_pc
        self.stats.instructions += 1
        if self.record_trace:
            self.trace.append((pc, word))
        self.regs[0] = 0
        return inst

    def run(self, max_steps: int = 1_000_000) -> RunResult:
        """Run until halt or ``max_steps`` instructions retire."""
        start = self.stats.instructions
        while not self.halted and self.stats.instructions - start < max_steps:
            self.step()
        reason = self.halt_reason if self.halted else "step-limit"
        return RunResult(
            halted=self.halted,
            reason=reason,
            exit_code=self.exit_code,
            instructions=self.stats.instructions - start,
        )

    # -- the execute stage ------------------------------------------------------------

    def _load(self, inst: Instruction, address: int) -> int:
        size = {0b000: 1, 0b001: 2, 0b010: 4, 0b100: 1, 0b101: 2}[inst.funct3]
        if address % size:
            raise _Trap(CAUSE_LOAD_MISALIGNED, address)
        try:
            raw = self.memory.read(address, size)
        except AccessFault:
            raise _Trap(CAUSE_LOAD_ACCESS_FAULT, address) from None
        self.stats.loads += 1
        if inst.mnemonic == "lb":
            return raw - 0x100 if raw & 0x80 else raw
        if inst.mnemonic == "lh":
            return raw - 0x10000 if raw & 0x8000 else raw
        return raw

    def _store(self, inst: Instruction, address: int, value: int) -> None:
        size = {0b000: 1, 0b001: 2, 0b010: 4}[inst.funct3]
        if address % size:
            raise _Trap(CAUSE_STORE_MISALIGNED, address)
        try:
            self.memory.write(address, size, value)
        except AccessFault:
            raise _Trap(CAUSE_STORE_ACCESS_FAULT, address) from None
        self.stats.stores += 1

    def _execute(self, inst: Instruction, pc: int, next_pc: int) -> int:
        m = inst.mnemonic
        a = self.regs[inst.rs1]
        b = self.regs[inst.rs2]
        imm = inst.imm

        # Upper-immediate and jumps.
        if m == "lui":
            self._set_reg(inst.rd, imm)
        elif m == "auipc":
            self._set_reg(inst.rd, pc + imm)
        elif m == "jal":
            self._set_reg(inst.rd, next_pc)
            self.stats.jumps += 1
            return (pc + imm) & MASK32
        elif m == "jalr":
            target = (a + imm) & ~1 & MASK32
            self._set_reg(inst.rd, next_pc)
            self.stats.jumps += 1
            return target

        # Branches.
        elif m in ("beq", "bne", "blt", "bge", "bltu", "bgeu"):
            sa, sb = to_signed32(a), to_signed32(b)
            taken = {
                "beq": a == b, "bne": a != b,
                "blt": sa < sb, "bge": sa >= sb,
                "bltu": a < b, "bgeu": a >= b,
            }[m]
            if taken:
                self.stats.branches_taken += 1
                return (pc + imm) & MASK32
            self.stats.branches_not_taken += 1

        # Loads / stores.
        elif inst.is_load:
            self._set_reg(inst.rd, self._load(inst, (a + imm) & MASK32))
        elif inst.is_store:
            self._store(inst, (a + imm) & MASK32, b)

        # ALU immediate.
        elif m == "addi":
            self._set_reg(inst.rd, a + imm)
        elif m == "slti":
            self._set_reg(inst.rd, int(to_signed32(a) < imm))
        elif m == "sltiu":
            self._set_reg(inst.rd, int(a < (imm & MASK32)))
        elif m == "xori":
            self._set_reg(inst.rd, a ^ imm)
        elif m == "ori":
            self._set_reg(inst.rd, a | imm)
        elif m == "andi":
            self._set_reg(inst.rd, a & imm)
        elif m == "slli":
            self._set_reg(inst.rd, a << inst.shamt)
        elif m == "srli":
            self._set_reg(inst.rd, a >> inst.shamt)
        elif m == "srai":
            self._set_reg(inst.rd, to_signed32(a) >> inst.shamt)

        # ALU register.
        elif m == "add":
            self._set_reg(inst.rd, a + b)
        elif m == "sub":
            self._set_reg(inst.rd, a - b)
        elif m == "sll":
            self._set_reg(inst.rd, a << (b & 31))
        elif m == "slt":
            self._set_reg(inst.rd, int(to_signed32(a) < to_signed32(b)))
        elif m == "sltu":
            self._set_reg(inst.rd, int(a < b))
        elif m == "xor":
            self._set_reg(inst.rd, a ^ b)
        elif m == "srl":
            self._set_reg(inst.rd, a >> (b & 31))
        elif m == "sra":
            self._set_reg(inst.rd, to_signed32(a) >> (b & 31))
        elif m == "or":
            self._set_reg(inst.rd, a | b)
        elif m == "and":
            self._set_reg(inst.rd, a & b)

        # System.
        elif m in ("fence", "fence.i", "wfi"):
            pass  # single hart, in-order: nothing to order against
        elif m == "ecall":
            raise _Trap(CAUSE_ECALL_FROM_M, 0)
        elif m == "ebreak":
            raise _Trap(CAUSE_BREAKPOINT, pc)
        elif m == "mret":
            mstatus = self.csrs[CSR_MSTATUS]
            if mstatus & _MSTATUS_MPIE:
                mstatus |= _MSTATUS_MIE
            else:
                mstatus &= ~_MSTATUS_MIE
            mstatus |= _MSTATUS_MPIE
            self.csrs[CSR_MSTATUS] = mstatus
            return self.csrs[CSR_MEPC] & MASK32
        elif m in ("csrrw", "csrrs", "csrrc", "csrrwi", "csrrsi", "csrrci"):
            self._execute_csr(inst, a)
        else:  # pragma: no cover - decode() already filtered these out
            raise _Trap(CAUSE_ILLEGAL_INSTRUCTION, inst.word)
        return next_pc

    def _execute_csr(self, inst: Instruction, rs1_value: int) -> None:
        m = inst.mnemonic
        immediate_form = m.endswith("i")
        source = inst.rs1 if immediate_form else rs1_value  # zimm is 5 bits
        old = self.read_csr(inst.csr)
        if m in ("csrrw", "csrrwi"):
            self.write_csr(inst.csr, source)
        elif m in ("csrrs", "csrrsi"):
            if source != 0:  # rs1 == x0 / zimm == 0 means "read only"
                self.write_csr(inst.csr, old | source)
        else:  # csrrc / csrrci
            if source != 0:
                self.write_csr(inst.csr, old & ~source)
        self._set_reg(inst.rd, old)
