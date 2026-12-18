"""ALU semantics: wrapping, sign handling, shifts, upper-immediate."""

from conftest import reg, run_asm


def test_x0_is_hardwired_zero():
    cpu, _, _ = run_asm("""
        addi zero, zero, 5
        li   t0, 7
        add  zero, t0, t0
        lui  zero, 0xFFFFF
        ecall
    """)
    assert cpu.regs[0] == 0
    assert reg(cpu, "t0") == 7


def test_add_sub_wrap_modulo_2_32():
    cpu, _, _ = run_asm("""
        li  t0, 0xFFFFFFFF
        addi t1, t0, 1
        li  t2, 0
        addi t3, t2, -1
        sub t4, t2, t0
        ecall
    """)
    assert reg(cpu, "t1") == 0           # 0xFFFFFFFF + 1 wraps
    assert reg(cpu, "t3") == 0xFFFFFFFF  # 0 - 1 wraps
    assert reg(cpu, "t4") == 1           # 0 - 0xFFFFFFFF == 1 (mod 2^32)


def test_logic_ops():
    cpu, _, _ = run_asm("""
        li   t0, 0xF0F0
        li   t1, 0x0FF0
        and  t2, t0, t1
        or   t3, t0, t1
        xor  t4, t0, t1
        andi t5, t0, 0x0F0
        ori  t6, t1, -256
        xori s0, t0, -1
        ecall
    """)
    assert reg(cpu, "t2") == 0x00F0
    assert reg(cpu, "t3") == 0xFFF0
    assert reg(cpu, "t4") == 0xFF00
    assert reg(cpu, "t5") == 0x00F0
    assert reg(cpu, "t6") == 0xFFFFFFF0  # -256 sign-extends before the OR
    assert reg(cpu, "s0") == (~0xF0F0) & 0xFFFFFFFF  # xori -1 == NOT


def test_shifts_and_sign_extension():
    cpu, _, _ = run_asm("""
        li   t0, 0x80000000
        srai t1, t0, 4
        srli t2, t0, 4
        slli t3, t0, 1
        li   t4, -16
        srai t5, t4, 2
        li   t6, 33
        srl  s0, t0, t6
        sll  s1, t6, t6
        ecall
    """)
    assert reg(cpu, "t1") == 0xF8000000   # arithmetic: sign bits fill in
    assert reg(cpu, "t2") == 0x08000000   # logical: zeros fill in
    assert reg(cpu, "t3") == 0            # shifted out entirely
    assert reg(cpu, "t5") == (-4) & 0xFFFFFFFF
    assert reg(cpu, "s0") == 0x40000000   # shift amount masked to 33 & 31 = 1
    assert reg(cpu, "s1") == 33 << 1


def test_signed_vs_unsigned_compare():
    cpu, _, _ = run_asm("""
        li   t0, -1
        li   t1, 1
        slt  t2, t0, t1
        sltu t3, t0, t1
        slti t4, t0, 0
        sltiu t5, t1, -1
        ecall
    """)
    assert reg(cpu, "t2") == 1   # -1 < 1 signed
    assert reg(cpu, "t3") == 0   # 0xFFFFFFFF > 1 unsigned
    assert reg(cpu, "t4") == 1
    # sltiu sign-extends the immediate first: 1 < 0xFFFFFFFF unsigned.
    assert reg(cpu, "t5") == 1


def test_lui_and_auipc():
    cpu, _, _ = run_asm("""
        lui   t0, 0x12345
        auipc t1, 0
        auipc t2, 0x1
        ecall
    """)
    assert reg(cpu, "t0") == 0x12345000
    assert reg(cpu, "t1") == 4            # pc of the auipc itself
    assert reg(cpu, "t2") == 8 + 0x1000   # pc + (1 << 12)


def test_li_pseudo_loads_full_constants():
    cpu, _, _ = run_asm("""
        li t0, 0xDEADBEEF
        li t1, -123456
        li t2, 2047
        li t3, 2048
        li t4, 0x80000000
        li t5, -2048
        ecall
    """)
    assert reg(cpu, "t0") == 0xDEADBEEF
    assert reg(cpu, "t1") == (-123456) & 0xFFFFFFFF
    assert reg(cpu, "t2") == 2047
    assert reg(cpu, "t3") == 2048
    assert reg(cpu, "t4") == 0x80000000
    assert reg(cpu, "t5") == (-2048) & 0xFFFFFFFF


def test_pseudo_seqz_snez_neg_not_mv():
    cpu, _, _ = run_asm("""
        li   t0, 0
        li   t1, 9
        seqz t2, t0
        seqz t3, t1
        snez t4, t1
        neg  t5, t1
        not  t6, t0
        mv   s0, t1
        ecall
    """)
    assert reg(cpu, "t2") == 1
    assert reg(cpu, "t3") == 0
    assert reg(cpu, "t4") == 1
    assert reg(cpu, "t5") == (-9) & 0xFFFFFFFF
    assert reg(cpu, "t6") == 0xFFFFFFFF
    assert reg(cpu, "s0") == 9
