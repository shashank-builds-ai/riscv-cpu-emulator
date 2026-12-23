"""Dynamic trace profiler: where did the executed instructions go?

The pipeline model answers "how many cycles?"; this module answers the
question you ask next -- "which instructions, and how often?"  It
consumes the same ``(pc, word)`` dynamic trace the CPU records (and the
pipeline model replays) and reports:

* instruction mix by category (ALU / load / store / branch / jump /
  system / other) and by mnemonic,
* hot PCs -- the loop bodies that dominate execution, with each PC's
  share of the dynamic count,
* branch behaviour (taken rate, inferred from the next trace PC exactly
  as the pipeline model infers control flushes),
* register pressure in the dynamic stream (most-written / most-read
  registers, ``x0`` excluded since writes to it are discarded),
* code footprint (distinct PCs touched) vs. dynamic count -- the
  classic "small loop, huge count" signature.

Pure analysis of a recorded trace: no execution, no timing claims.
Counts describe this emulator's retired-instruction stream.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from .isa import (
    OP_AUIPC,
    OP_BRANCH,
    OP_FENCE,
    OP_JAL,
    OP_JALR,
    OP_LOAD,
    OP_LUI,
    OP_OP,
    OP_OP_IMM,
    OP_STORE,
    OP_SYSTEM,
    REGISTER_NAMES,
    decode,
)

_CATEGORY_BY_OPCODE = {
    OP_OP: "alu",
    OP_OP_IMM: "alu",
    OP_LUI: "alu",
    OP_AUIPC: "alu",
    OP_LOAD: "load",
    OP_STORE: "store",
    OP_BRANCH: "branch",
    OP_JAL: "jump",
    OP_JALR: "jump",
    OP_SYSTEM: "system",
    OP_FENCE: "other",
}
CATEGORIES = ("alu", "load", "store", "branch", "jump", "system", "other", "illegal")


@dataclass(frozen=True)
class HotPc:
    pc: int
    mnemonic: str
    count: int
    share: float  # fraction of all executed instructions


@dataclass(frozen=True)
class ProfileReport:
    total_instructions: int
    unique_pcs: int
    category_counts: dict[str, int]  # every category, zero-filled
    mnemonic_counts: dict[str, int]  # count desc, then mnemonic
    hot_pcs: tuple[HotPc, ...]
    branches: int
    branches_taken: int
    jumps: int
    loads: int
    stores: int
    register_writes: dict[str, int]  # ABI name -> count, count desc
    register_reads: dict[str, int]

    @property
    def branch_taken_rate(self) -> float:
        return self.branches_taken / self.branches if self.branches else 0.0

    @property
    def memory_fraction(self) -> float:
        """Loads+stores as a fraction of executed instructions."""
        if not self.total_instructions:
            return 0.0
        return (self.loads + self.stores) / self.total_instructions

    @property
    def code_footprint_bytes(self) -> int:
        return self.unique_pcs * 4

    def category_fraction(self, category: str) -> float:
        if category not in self.category_counts:
            raise ValueError(
                f"unknown category {category!r}; choose from {list(CATEGORIES)}"
            )
        if not self.total_instructions:
            return 0.0
        return self.category_counts[category] / self.total_instructions

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_instructions": self.total_instructions,
            "unique_pcs": self.unique_pcs,
            "code_footprint_bytes": self.code_footprint_bytes,
            "category_counts": dict(self.category_counts),
            "mnemonic_counts": dict(self.mnemonic_counts),
            "hot_pcs": [
                {"pc": h.pc, "mnemonic": h.mnemonic, "count": h.count,
                 "share": h.share}
                for h in self.hot_pcs
            ],
            "branches": self.branches,
            "branches_taken": self.branches_taken,
            "branch_taken_rate": self.branch_taken_rate,
            "jumps": self.jumps,
            "loads": self.loads,
            "stores": self.stores,
            "memory_fraction": self.memory_fraction,
            "register_writes": dict(self.register_writes),
            "register_reads": dict(self.register_reads),
        }

    def to_text(self) -> str:
        if not self.total_instructions:
            return "profile: empty trace (0 instructions)"
        lines = [
            f"profile: {self.total_instructions} instructions, "
            f"{self.unique_pcs} unique PCs "
            f"({self.code_footprint_bytes} B footprint)",
            "  mix: " + ", ".join(
                f"{name} {count} ({self.category_fraction(name):.1%})"
                for name, count in self.category_counts.items() if count
            ),
            f"  branches {self.branches} "
            f"({self.branches_taken} taken, {self.branch_taken_rate:.1%}), "
            f"jumps {self.jumps}, loads {self.loads}, stores {self.stores}",
            "  hot PCs:",
        ]
        for hot in self.hot_pcs:
            lines.append(
                f"    0x{hot.pc:08x} {hot.mnemonic:<8} "
                f"{hot.count:>7}  ({hot.share:.1%})"
            )
        if self.register_writes:
            top = ", ".join(
                f"{name}={count}"
                for name, count in list(self.register_writes.items())[:5]
            )
            lines.append(f"  most-written registers: {top}")
        return "\n".join(lines)


def _sorted_counts(counter: Counter) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def profile_trace(
    trace: list[tuple[int, int]], *, top: int = 10
) -> ProfileReport:
    """Profile a dynamic ``(pc, word)`` trace (e.g. ``cpu.trace``).

    A branch counts as taken when the next retired PC is not ``pc + 4``
    (the final instruction has no successor and never counts as taken).
    Illegal encodings are counted under ``illegal`` rather than raising,
    so a trace captured up to a trap still profiles.  An empty trace
    yields a zeroed report.  ``top`` bounds the hot-PC list.
    """
    if top <= 0:
        raise ValueError(f"top must be positive, got {top}")
    categories: Counter = Counter()
    mnemonics: Counter = Counter()
    pc_counts: Counter = Counter()
    pc_mnemonic: dict[int, str] = {}
    writes: Counter = Counter()
    reads: Counter = Counter()
    branches = branches_taken = jumps = loads = stores = 0

    for index, (pc, word) in enumerate(trace):
        inst = decode(word)
        mnemonic = inst.mnemonic or "illegal"
        category = (
            "illegal" if inst.mnemonic is None
            else _CATEGORY_BY_OPCODE.get(inst.opcode, "other")
        )
        categories[category] += 1
        mnemonics[mnemonic] += 1
        pc_counts[pc] += 1
        pc_mnemonic.setdefault(pc, mnemonic)
        if inst.is_load:
            loads += 1
        elif inst.is_store:
            stores += 1
        if inst.opcode == OP_BRANCH and inst.mnemonic is not None:
            branches += 1
            if index + 1 < len(trace) and trace[index + 1][0] != (pc + 4) & 0xFFFF_FFFF:
                branches_taken += 1
        elif inst.opcode in (OP_JAL, OP_JALR) and inst.mnemonic is not None:
            jumps += 1
        if inst.writes_rd and inst.rd != 0:
            writes[REGISTER_NAMES[inst.rd]] += 1
        if inst.reads_rs1 and inst.rs1 != 0:
            reads[REGISTER_NAMES[inst.rs1]] += 1
        if inst.reads_rs2 and inst.rs2 != 0:
            reads[REGISTER_NAMES[inst.rs2]] += 1

    total = len(trace)
    hot = tuple(
        HotPc(pc=pc, mnemonic=pc_mnemonic[pc], count=count,
              share=count / total if total else 0.0)
        for pc, count in sorted(
            pc_counts.items(), key=lambda kv: (-kv[1], kv[0])
        )[:top]
    )
    return ProfileReport(
        total_instructions=total,
        unique_pcs=len(pc_counts),
        category_counts={name: categories.get(name, 0) for name in CATEGORIES},
        mnemonic_counts=_sorted_counts(mnemonics),
        hot_pcs=hot,
        branches=branches,
        branches_taken=branches_taken,
        jumps=jumps,
        loads=loads,
        stores=stores,
        register_writes=_sorted_counts(writes),
        register_reads=_sorted_counts(reads),
    )
