"""Trap causes, handler entry/return, vectored mtvec, CSR semantics."""

import pytest

from conftest import reg, run_asm
from riscv_cpu import CPU, TrapError, assemble
from riscv_cpu.cpu import (
    CAUSE_ECALL_FROM_M,
    CAUSE_ILLEGAL_INSTRUCTION,
    CAUSE_LOAD_ACCESS_FAULT,
    CAUSE_LOAD_MISALIGNED,
    CAUSE_STORE_MISALIGNED,
    CSR_MCAUSE,
    CSR_MSCRATCH,
)


def run_expecting_trap(source: str) -> TrapError:
    cpu = CPU()
    cpu.load_assembly(assemble(source))
    with pytest.raises(TrapError) as exc:
        cpu.run()
    return exc.value


def test_ecall_halts_with_exit_code_in_a0():
    _, _, run = run_asm("li a0, 42\necall\nli a0, 1\necall")
    assert run.halted and run.reason == "ecall"
    assert run.exit_code == 42
    assert run.instructions == 2  # li + ecall; nothing after the halt


def test_ebreak_halts_without_handler():
    _, _, run = run_asm("li a0, 3\nebreak")
    assert run.halted and run.reason == "ebreak" and run.exit_code == 3


def test_illegal_instruction_traps_with_word_in_mtval():
    err = run_expecting_trap(".word 0xFFFFFFFF")
    assert err.cause == CAUSE_ILLEGAL_INSTRUCTION
    assert err.tval == 0xFFFFFFFF
    assert err.pc == 0


def test_misaligned_load_and_store_trap():
    err = run_expecting_trap("la t0, buf\nlw t1, 1(t0)\necall\n.data\nbuf: .word 0")
    assert err.cause == CAUSE_LOAD_MISALIGNED
    err = run_expecting_trap("la t0, buf\nsh t1, 1(t0)\necall\n.data\nbuf: .word 0")
    assert err.cause == CAUSE_STORE_MISALIGNED


def test_load_access_fault_outside_memory():
    err = run_expecting_trap("li t0, 0x7FFFFFF0\nlw t1, 0(t0)\necall")
    assert err.cause == CAUSE_LOAD_ACCESS_FAULT
    assert err.tval == 0x7FFFFFF0


def test_ecall_traps_to_handler_and_mret_resumes():
    cpu, _, run = run_asm("""
        la     t0, handler
        csrrw  zero, mtvec, t0
        li     a0, 7
        ecall                    # traps; handler bumps a0 and skips it
        li     a1, 99            # resumes here after mret
        csrrw  zero, mtvec, zero # uninstall: next ecall halts
        ecall
    handler:
        csrrs  t1, mcause, zero
        csrrs  t2, mepc, zero
        addi   t2, t2, 4
        csrrw  zero, mepc, t2
        addi   a0, a0, 1
        mret
    """)
    assert run.halted and run.exit_code == 8
    assert reg(cpu, "a1") == 99
    assert reg(cpu, "t1") == CAUSE_ECALL_FROM_M
    assert cpu.stats.traps == 2  # handler ecall + final halting ecall


def test_handler_recovers_from_misaligned_load():
    cpu, _, run = run_asm("""
        la     t0, handler
        csrrw  zero, mtvec, t0
        la     t0, buf
        li     a0, 5
        lw     a0, 1(t0)         # misaligned: traps, a0 untouched
        csrrw  zero, mtvec, zero
        ecall
    handler:
        csrrs  t1, mcause, zero
        csrrs  t2, mepc, zero
        addi   t2, t2, 4
        csrrw  zero, mepc, t2
        mret
        .data
    buf: .word 0x11223344
    """)
    assert run.exit_code == 5
    assert reg(cpu, "t1") == CAUSE_LOAD_MISALIGNED


def test_vectored_mtvec_dispatches_by_cause():
    cpu, _, run = run_asm("""
        la     t0, vecbase
        ori    t0, t0, 1         # vectored mode
        csrrw  zero, mtvec, t0
        ecall                    # cause 11 -> vecbase + 44
        csrrw  zero, mtvec, zero
        ecall
    vecbase:
        .space 44
    ecall_entry:                 # vecbase + 4 * 11
        li     a0, 42
        csrrs  t2, mepc, zero
        addi   t2, t2, 4
        csrrw  zero, mepc, t2
        mret
    """)
    assert run.halted and run.exit_code == 42
    assert cpu.csrs[CSR_MCAUSE] == CAUSE_ECALL_FROM_M


def test_csr_read_write_set_clear_semantics():
    cpu, _, _ = run_asm("""
        li     t0, 0xF00
        csrrw  t1, mscratch, t0   # t1 = old (0),    mscratch = 0xF00
        li     t0, 0x0F0
        csrrs  t2, mscratch, t0   # t2 = 0xF00,      mscratch = 0xFF0
        li     t0, 0xF00
        csrrc  t3, mscratch, t0   # t3 = 0xFF0,      mscratch = 0x0F0
        csrrs  t4, mscratch, zero # read-only form:  unchanged
        csrrwi t5, mscratch, 5    # t5 = 0x0F0,      mscratch = 5
        csrrsi t6, mscratch, 8    # t6 = 5,          mscratch = 13
        csrrci s0, mscratch, 1    # s0 = 13,         mscratch = 12
        li     a0, 0
        ecall
    """)
    assert reg(cpu, "t1") == 0
    assert reg(cpu, "t2") == 0xF00
    assert reg(cpu, "t3") == 0xFF0
    assert reg(cpu, "t4") == 0x0F0
    assert reg(cpu, "t5") == 0x0F0
    assert reg(cpu, "t6") == 5
    assert reg(cpu, "s0") == 13
    assert cpu.csrs[CSR_MSCRATCH] == 12


def test_write_to_read_only_csr_is_illegal():
    err = run_expecting_trap("li t0, 1\ncsrrw zero, mhartid, t0\necall")
    assert err.cause == CAUSE_ILLEGAL_INSTRUCTION


def test_unknown_csr_is_illegal():
    err = run_expecting_trap("csrrs t0, 0x7C0, zero\necall")
    assert err.cause == CAUSE_ILLEGAL_INSTRUCTION


def test_cycle_and_instret_counters_advance():
    cpu, _, _ = run_asm("""
        csrrs t0, instret, zero
        nop
        nop
        csrrs t1, instret, zero
        csrrs t2, cycle, zero
        ecall
    """)
    assert reg(cpu, "t0") == 0
    assert reg(cpu, "t1") == 3  # csrrs + 2 nops retired before it
    assert reg(cpu, "t2") == 4
