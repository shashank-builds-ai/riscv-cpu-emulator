"""Run the three example programs and print a pipeline timing comparison.

Usage:  python examples/demo.py
All numbers are from this emulator / pipeline timing simulation.
"""

from riscv_cpu import CPU, assemble, compare_forwarding
from riscv_cpu.programs import PROGRAMS


def main() -> None:
    print("RV32I emulator demo (simulation -- no hardware involved)\n")
    header = (f"{'program':<14}{'instr':>7}{'fwd cyc':>9}{'fwd CPI':>9}"
              f"{'stalls':>8}{'flushes':>9}{'no-fwd cyc':>12}{'no-fwd CPI':>12}")
    print(header)
    print("-" * len(header))
    for name, source in PROGRAMS.items():
        result = assemble(source)
        cpu = CPU()
        cpu.load_assembly(result)
        run = cpu.run()
        fwd, no_fwd = compare_forwarding(cpu.trace)
        print(f"{name:<14}{fwd.instructions:>7}{fwd.cycles:>9}{fwd.cpi:>9.3f}"
              f"{fwd.data_stalls:>8}{fwd.control_flushes:>9}"
              f"{no_fwd.cycles:>12}{no_fwd.cpi:>12.3f}"
              f"   exit={run.exit_code}")
    print("\nForwarding removes every ALU-dependence stall; the remaining "
          "stalls are\nload-use hazards, and the flushes are taken branches "
          "resolved in EX\n(predict-not-taken fetch).")


if __name__ == "__main__":
    main()
