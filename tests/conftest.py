"""Shared helpers: assemble + run a snippet, read registers by ABI name."""

from riscv_cpu import CPU, assemble
from riscv_cpu.isa import REGISTER_NAMES

REG = {name: i for i, name in enumerate(REGISTER_NAMES)}


def run_asm(source: str, **cpu_kwargs):
    """Assemble ``source``, run to halt, return (cpu, assembly, run_result)."""
    result = assemble(source)
    cpu = CPU(**cpu_kwargs)
    cpu.load_assembly(result)
    run = cpu.run()
    return cpu, result, run


def reg(cpu: CPU, name: str) -> int:
    return cpu.regs[REG[name]]
