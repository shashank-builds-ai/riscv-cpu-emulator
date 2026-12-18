"""End-to-end programs verified against expected register/memory state,
with exact instruction counts and pipeline numbers (measured, then pinned).
"""

from pathlib import Path

from conftest import reg, run_asm
from riscv_cpu import compare_forwarding
from riscv_cpu.programs import BUBBLE_SORT, FIBONACCI, MEMCPY, PROGRAMS

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_fibonacci_memory_and_result():
    cpu, result, run = run_asm(FIBONACCI)
    assert run.halted and run.exit_code == 6765  # fib(20)
    assert cpu.memory.dump_words(result.symbol("fibs"), 21) == [
        0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55,
        89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765,
    ]
    assert run.instructions == 157
    assert cpu.stats.stores == 21 and cpu.stats.loads == 1


def test_memcpy_copies_and_checksums():
    cpu, result, run = run_asm(MEMCPY)
    expected = [10 * i for i in range(1, 17)]
    assert cpu.memory.dump_words(result.symbol("src"), 16) == expected
    assert cpu.memory.dump_words(result.symbol("dst"), 16) == expected
    assert reg(cpu, "a1") == sum(expected) == 1360
    assert run.exit_code == 0 and run.instructions == 120


def test_bubble_sort_orders_array_in_place():
    cpu, result, run = run_asm(BUBBLE_SORT)
    assert cpu.memory.dump_words(result.symbol("array"), 12) == [
        3, 7, 8, 14, 19, 26, 30, 42, 58, 65, 73, 91]
    assert run.exit_code == 0 and run.instructions == 675


def test_program_pipeline_numbers():
    # (instr, fwd cycles, fwd CPI, fwd stalls, no-fwd cycles, no-fwd CPI)
    expected = {
        "fibonacci": (157, 201, 1.280, 0, 270, 1.720),
        "memcpy": (120, 170, 1.417, 16, 222, 1.850),
        "bubble_sort": (675, 987, 1.462, 66, 1386, 2.053),
    }
    for name, source in PROGRAMS.items():
        cpu, _, _ = run_asm(source)
        fwd, no_fwd = compare_forwarding(cpu.trace)
        n, f_cycles, f_cpi, f_stalls, nf_cycles, nf_cpi = expected[name]
        assert fwd.instructions == n
        assert fwd.cycles == f_cycles and round(fwd.cpi, 3) == f_cpi
        assert fwd.data_stalls == f_stalls
        assert no_fwd.cycles == nf_cycles and round(no_fwd.cpi, 3) == nf_cpi
        assert no_fwd.cycles > fwd.cycles  # forwarding always helps here


def test_example_files_match_canonical_sources():
    for name, source in PROGRAMS.items():
        assert (EXAMPLES / f"{name}.s").read_text(encoding="utf-8") == source
