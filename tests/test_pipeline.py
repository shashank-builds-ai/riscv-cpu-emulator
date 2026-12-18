"""Pipeline timing model: hazards, forwarding, flushes, CPI accounting.

Expected cycle counts are hand-derived from the 5-stage model
(ideal = instructions + 4 fill cycles, plus stall/bubble cycles).
"""

from conftest import run_asm
from riscv_cpu import compare_forwarding, simulate_pipeline


def reports(source: str):
    cpu, _, _ = run_asm(source)
    return compare_forwarding(cpu.trace)


def test_empty_trace():
    report = simulate_pipeline([])
    assert report.instructions == 0 and report.cycles == 0 and report.cpi == 0.0


def test_independent_instructions_never_stall():
    fwd, no_fwd = reports("""
        addi t0, zero, 1
        addi t1, zero, 2
        addi t2, zero, 3
        ecall
    """)
    for report in (fwd, no_fwd):
        assert report.instructions == 4
        assert report.cycles == 8  # 4 + 4 fill
        assert report.data_stalls == 0
        assert report.cpi == 2.0


def test_forwarding_covers_alu_chain_no_forwarding_stalls():
    fwd, no_fwd = reports("""
        addi t0, zero, 1
        addi t0, t0, 1
        addi t0, t0, 1
        ecall
    """)
    assert fwd.data_stalls == 0 and fwd.cycles == 8
    # Each distance-1 dependence stalls 2 cycles without forwarding.
    assert no_fwd.data_stalls == 4 and no_fwd.cycles == 12


def test_load_use_stalls_once_even_with_forwarding():
    fwd, _ = reports("""
        la   t0, data
        lw   t1, 0(t0)
        addi t2, t1, 1
        ecall
        .data
    data: .word 41
    """)
    assert fwd.instructions == 5
    assert fwd.data_stalls == 1
    assert fwd.cycles == fwd.ideal_cycles + 1


def test_load_use_at_distance_two_is_free_with_forwarding():
    fwd, _ = reports("""
        la   t0, data
        lw   t1, 0(t0)
        nop
        addi t2, t1, 1
        ecall
        .data
    data: .word 41
    """)
    assert fwd.data_stalls == 0
    assert fwd.cycles == fwd.ideal_cycles


def test_store_data_dependence_is_a_load_use_hazard():
    fwd, _ = reports("""
        la t0, data
        lw t1, 0(t0)
        sw t1, 4(t0)
        ecall
        .data
    data: .word 41, 0
    """)
    assert fwd.data_stalls == 1


def test_taken_branch_flushes_two_slots_not_taken_is_free():
    fwd, _ = reports("""
        li   t0, 3
    loop:
        addi t0, t0, -1
        bnez t0, loop
        ecall
    """)
    assert fwd.instructions == 8
    assert fwd.control_flushes == 2       # taken twice, falls through once
    assert fwd.control_bubbles == 4
    assert fwd.data_stalls == 0           # branch operand forwarded from EX
    assert fwd.cycles == fwd.ideal_cycles + 4

    fwd2, _ = reports("""
        li   t0, 0
        bnez t0, skip
        addi t1, zero, 5
    skip:
        ecall
    """)
    assert fwd2.control_flushes == 0
    assert fwd2.cycles == fwd2.ideal_cycles


def test_taken_jump_flushes():
    fwd, _ = reports("""
        jal  zero, target
        addi t0, zero, 1
    target:
        addi t1, zero, 2
        ecall
    """)
    assert fwd.instructions == 3
    assert fwd.control_flushes == 1
    assert fwd.cycles == fwd.ideal_cycles + 2


def test_x0_never_hazards():
    fwd, no_fwd = reports("""
        addi zero, zero, 1
        addi t0, zero, 2
        ecall
    """)
    assert fwd.data_stalls == 0 and no_fwd.data_stalls == 0
    assert no_fwd.cycles == no_fwd.ideal_cycles


def test_cycle_accounting_identity():
    # cycles == ideal + data stalls + control bubbles on a mixed program.
    from riscv_cpu.programs import BUBBLE_SORT
    cpu, _, _ = run_asm(BUBBLE_SORT)
    for report in compare_forwarding(cpu.trace):
        assert report.cycles == (
            report.ideal_cycles + report.data_stalls + report.control_bubbles)
        assert report.stall_cycles == report.data_stalls + report.control_bubbles
