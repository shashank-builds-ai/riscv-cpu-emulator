"""Dynamic trace profiler tests."""

import pytest

from conftest import run_asm
from riscv_cpu import profile_trace
from riscv_cpu.programs import BUBBLE_SORT, FIBONACCI, MEMCPY

LOOP = """
_start:
    li t0, 0
    li t1, 5
loop:
    addi t0, t0, 1
    blt t0, t1, loop
    li a0, 0
    ecall
"""


def test_loop_profile_counts_mix_branches_and_hot_pcs():
    cpu, _, run = run_asm(LOOP)
    report = profile_trace(cpu.trace)
    assert report.total_instructions == run.instructions == len(cpu.trace)
    # Loop body runs 5x; the three li pseudos also encode as addi.
    assert report.mnemonic_counts["addi"] == 8
    assert report.mnemonic_counts["blt"] == 5
    assert report.branches == 5
    assert report.branches_taken == 4  # falls through on the last pass
    assert report.branch_taken_rate == pytest.approx(0.8)
    assert report.category_counts["branch"] == 5
    assert report.category_counts["system"] == 1  # ecall
    assert sum(report.category_counts.values()) == report.total_instructions
    assert report.hot_pcs[0].count == 5
    assert report.hot_pcs[0].share == pytest.approx(5 / report.total_instructions)
    assert report.unique_pcs == 6
    assert report.code_footprint_bytes == 24


def test_register_pressure_excludes_x0():
    cpu, _, _ = run_asm(LOOP)
    report = profile_trace(cpu.trace)
    assert "zero" not in report.register_writes
    assert "zero" not in report.register_reads
    assert report.register_writes["t0"] == 6  # li + 5x addi
    assert report.register_reads["t0"] == 10  # addi rs1 + blt rs1, 5x each
    assert report.register_reads["t1"] == 5


def test_example_programs_profile_consistently_with_known_counts():
    # Pinned dynamic counts from test_programs / README table.
    for source, total in ((FIBONACCI, 157), (MEMCPY, 120), (BUBBLE_SORT, 675)):
        cpu, _, _ = run_asm(source)
        report = profile_trace(cpu.trace)
        assert report.total_instructions == total
        assert report.loads == cpu.stats.loads
        assert report.stores == cpu.stats.stores
        assert 0.0 < report.memory_fraction < 1.0
        assert report.unique_pcs < total  # loops reuse a small footprint
        shares = [h.share for h in report.hot_pcs]
        assert shares == sorted(shares, reverse=True)


def test_memcpy_is_memory_heavy_relative_to_fibonacci():
    fib_cpu, _, _ = run_asm(FIBONACCI)
    mem_cpu, _, _ = run_asm(MEMCPY)
    assert profile_trace(mem_cpu.trace).loads == 16  # one per word copied
    assert profile_trace(mem_cpu.trace).stores == 16
    assert (
        profile_trace(mem_cpu.trace).memory_fraction
        > profile_trace(fib_cpu.trace).memory_fraction
    )


def test_empty_trace_zeroed_report():
    report = profile_trace([])
    assert report.total_instructions == 0
    assert report.hot_pcs == ()
    assert report.branch_taken_rate == 0.0
    assert report.memory_fraction == 0.0
    assert set(report.category_counts.values()) == {0}
    assert "empty trace" in report.to_text()
    assert report.to_dict()["total_instructions"] == 0


def test_illegal_words_counted_not_raised_and_top_validated():
    report = profile_trace([(0, 0xFFFF_FFFF), (4, 0x0000_0013)])  # illegal, nop
    assert report.category_counts["illegal"] == 1
    assert report.mnemonic_counts["illegal"] == 1
    assert report.mnemonic_counts["addi"] == 1  # nop encodes as addi x0,x0,0
    assert report.register_writes == {}  # x0 write discarded
    with pytest.raises(ValueError, match="top"):
        profile_trace([], top=0)
    with pytest.raises(ValueError, match="unknown category"):
        report.category_fraction("vector")


def test_top_bounds_hot_list_and_text_dict_render():
    cpu, _, _ = run_asm(BUBBLE_SORT)
    report = profile_trace(cpu.trace, top=3)
    assert len(report.hot_pcs) == 3
    text = report.to_text()
    assert "675 instructions" in text and "hot PCs" in text
    data = report.to_dict()
    assert data["branches"] == report.branches
    assert data["hot_pcs"][0]["count"] == report.hot_pcs[0].count
    assert data["category_counts"]["load"] == report.loads
