"""Command-line front end: assemble, optionally disassemble, run, time."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .assembler import AssemblerError, assemble
from .cpu import CPU, TrapError
from .disassembler import disassemble_program
from .isa import REGISTER_NAMES
from .pipeline import compare_forwarding


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="riscv-emu",
        description="Assemble and run an RV32I program, with an optional "
                    "5-stage pipeline timing report.",
    )
    parser.add_argument("file", help="assembly source file (.s)")
    parser.add_argument("--disassemble", action="store_true",
                        help="print the disassembly before running")
    parser.add_argument("--pipeline", action="store_true",
                        help="print CPI/stall report, forwarding on vs off")
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    parser.add_argument("--registers", action="store_true",
                        help="dump all 32 registers at halt")
    args = parser.parse_args(argv)

    source = Path(args.file).read_text(encoding="utf-8")
    try:
        result = assemble(source)
    except AssemblerError as exc:
        print(f"assembly failed: {exc}", file=sys.stderr)
        return 2

    if args.disassemble:
        print(disassemble_program(result.words, result.text_base))
        print()

    cpu = CPU()
    cpu.load_assembly(result)
    try:
        run = cpu.run(max_steps=args.max_steps)
    except TrapError as exc:
        print(f"trap: {exc}", file=sys.stderr)
        return 1

    print(f"halted: {run.reason}, exit code (a0) = {run.exit_code}")
    print(f"instructions executed: {run.instructions}")
    print(f"loads {cpu.stats.loads}, stores {cpu.stats.stores}, "
          f"branches taken {cpu.stats.branches_taken}/"
          f"{cpu.stats.branches_taken + cpu.stats.branches_not_taken}, "
          f"jumps {cpu.stats.jumps}, traps {cpu.stats.traps}")
    if args.registers:
        for i, value in enumerate(cpu.regs):
            print(f"  x{i:<2} {REGISTER_NAMES[i]:<5} 0x{value:08x}  ({value})")
    if args.pipeline:
        with_fwd, without_fwd = compare_forwarding(cpu.trace)
        print("pipeline timing model (simulation):")
        print(f"  {with_fwd.summary()}")
        print(f"  {without_fwd.summary()}")
    return 0 if run.halted else 1


if __name__ == "__main__":
    raise SystemExit(main())
