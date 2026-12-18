"""Loads/stores (widths, sign, endianness) and control flow."""

from conftest import reg, run_asm


def test_byte_load_sign_vs_zero_extend():
    cpu, _, _ = run_asm("""
        la  t0, buf
        lb  t1, 0(t0)
        lbu t2, 0(t0)
        lb  t3, 1(t0)
        ecall
        .data
    buf: .byte 0x80, 0x7F
    """)
    assert reg(cpu, "t1") == 0xFFFFFF80  # lb sign-extends
    assert reg(cpu, "t2") == 0x00000080  # lbu zero-extends
    assert reg(cpu, "t3") == 0x7F


def test_halfword_load_sign_vs_zero_extend():
    cpu, _, _ = run_asm("""
        la  t0, buf
        lh  t1, 0(t0)
        lhu t2, 0(t0)
        lh  t3, 2(t0)
        ecall
        .data
    buf: .half 0x8001, 0x1234
    """)
    assert reg(cpu, "t1") == 0xFFFF8001
    assert reg(cpu, "t2") == 0x00008001
    assert reg(cpu, "t3") == 0x1234


def test_word_store_is_little_endian():
    cpu, result, _ = run_asm("""
        la t0, buf
        li t1, 0xDEADBEEF
        sw t1, 0(t0)
        lw t2, 0(t0)
        lbu t3, 0(t0)
        lbu t4, 3(t0)
        ecall
        .data
    buf: .space 4
    """)
    assert reg(cpu, "t2") == 0xDEADBEEF
    assert reg(cpu, "t3") == 0xEF  # least-significant byte at lowest address
    assert reg(cpu, "t4") == 0xDE
    assert cpu.memory.read_bytes(result.symbol("buf"), 4) == bytes(
        [0xEF, 0xBE, 0xAD, 0xDE])


def test_partial_stores_only_touch_their_bytes():
    cpu, result, _ = run_asm("""
        la t0, buf
        li t1, 0xAA
        sb t1, 1(t0)
        li t2, 0xBBCC
        sh t2, 2(t0)
        lw t3, 0(t0)
        ecall
        .data
    buf: .word 0x11223344
    """)
    # bytes were 44 33 22 11 -> 44 AA CC BB
    assert reg(cpu, "t3") == 0xBBCCAA44


def test_negative_offsets_and_stack():
    cpu, _, _ = run_asm("""
        li   t0, 111
        li   t1, 222
        addi sp, sp, -8
        sw   t0, 0(sp)
        sw   t1, 4(sp)
        lw   t2, 4(sp)
        lw   t3, 0(sp)
        addi sp, sp, 8
        la   t4, buf
        addi t4, t4, 8
        lw   t5, -4(t4)
        ecall
        .data
    buf: .word 1, 99, 3
    """)
    assert reg(cpu, "t2") == 222
    assert reg(cpu, "t3") == 111
    assert reg(cpu, "t5") == 99
    assert reg(cpu, "sp") == cpu.memory_size  # stack restored


def test_all_branch_kinds():
    cpu, _, _ = run_asm("""
        li  t0, -1
        li  t1, 1
        li  s0, 0
        blt  t0, t1, a1
        j    bad
    a1: addi s0, s0, 1
        bge  t1, t0, a2
        j    bad
    a2: addi s0, s0, 1
        bltu t1, t0, a3
        j    bad
    a3: addi s0, s0, 1
        bgeu t0, t1, a4
        j    bad
    a4: addi s0, s0, 1
        beq  t0, t0, a5
        j    bad
    a5: addi s0, s0, 1
        bne  t0, t1, a6
        j    bad
    a6: addi s0, s0, 1
        bltu t0, t1, bad     # unsigned: 0xFFFFFFFF < 1 is false
        blt  t1, t0, bad     # signed: 1 < -1 is false
        li   a0, 0
        ecall
    bad:
        li   a0, 1
        ecall
    """)
    assert reg(cpu, "s0") == 6
    assert reg(cpu, "a0") == 0
    assert cpu.stats.branches_taken == 6
    assert cpu.stats.branches_not_taken == 2


def test_jal_link_and_skip():
    cpu, _, _ = run_asm("""
        jal  ra, target
        li   t0, 1
        j    done
    target:
        li   t0, 2
        jr   ra
    done:
        ecall
    """)
    assert reg(cpu, "t0") == 1   # returned, then fell through
    assert reg(cpu, "ra") == 4   # return address = jal pc + 4


def test_call_ret_and_nested_calls():
    cpu, _, _ = run_asm("""
        li   a0, 5
        call factorial
        ecall
    factorial:
        addi sp, sp, -8
        sw   ra, 4(sp)
        sw   a0, 0(sp)
        li   t0, 1
        ble  a0, t0, base
        addi a0, a0, -1
        call factorial
        lw   t1, 0(sp)
        li   t2, 0
    mul_loop:                  # multiply a0 * t1 by repeated addition
        beqz t1, mul_done
        add  t2, t2, a0
        addi t1, t1, -1
        j    mul_loop
    mul_done:
        mv   a0, t2
        j    out
    base:
        li   a0, 1
    out:
        lw   ra, 4(sp)
        addi sp, sp, 8
        ret
    """)
    assert reg(cpu, "a0") == 120  # 5!


def test_jalr_clears_low_bit():
    cpu, _, _ = run_asm("""
        la   t0, target
        addi t0, t0, 1
        jalr zero, 0(t0)
        li   a0, 1
        ecall
    target:
        li   a0, 0
        ecall
    """)
    assert reg(cpu, "a0") == 0
