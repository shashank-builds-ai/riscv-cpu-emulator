"""riscv-cpu-emulator: an RV32I CPU emulator + assembler + pipeline model.

Written from scratch in pure Python (stdlib only) by Shashank Narayandas.
"""

from .assembler import AssemblyResult, AssemblerError, assemble
from .cpu import CPU, RunResult, Stats, TrapError
from .disassembler import disassemble, disassemble_program
from .isa import Instruction, decode
from .memory import AccessFault, Memory
from .pipeline import PipelineReport, compare_forwarding, simulate_pipeline
from .profiler import HotPc, ProfileReport, profile_trace

__version__ = "0.1.0"

__all__ = [
    "CPU",
    "AccessFault",
    "AssemblyResult",
    "AssemblerError",
    "Instruction",
    "Memory",
    "PipelineReport",
    "HotPc",
    "ProfileReport",
    "profile_trace",
    "RunResult",
    "Stats",
    "TrapError",
    "__version__",
    "assemble",
    "compare_forwarding",
    "decode",
    "disassemble",
    "disassemble_program",
    "simulate_pipeline",
]
