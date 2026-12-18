"""Cycle-level 5-stage pipeline timing model (IF/ID/EX/MEM/WB).

The model replays a *dynamic instruction trace* -- the exact sequence the
functional core retired, in order -- through a classic in-order pipeline
and counts cycles, data-hazard stalls and control-hazard bubbles. It is a
timing simulation only; architectural state comes from the CPU core.

Model assumptions (textbook Patterson & Hennessy RISC-V pipeline):

* Single issue, in order, one instruction per stage per cycle.
* Separate instruction/data memories: no structural hazards.
* Register file writes in the first half of WB, reads in the second half
  of ID, so a consumer may decode in the same cycle its producer writes
  back.
* With forwarding enabled, EX/MEM->EX and MEM/WB->EX paths cover every
  ALU result; only a load-use dependence stalls (1 cycle), because load
  data exists only after MEM.
* With forwarding disabled, a consumer stalls in ID while its producer is
  in EX or MEM (2 stalls at distance 1, 1 stall at distance 2).
* Branches and jumps resolve in EX with predict-not-taken fetch: a taken
  transfer flushes the two younger instructions in ID and IF, which are
  then refetched from the target (2 bubble cycles). A transfer is "taken"
  when the next trace PC is not ``pc + 4``.
* ``x0`` never hazards. Stores and branches produce no register result.
"""

from __future__ import annotations

from dataclasses import dataclass

from .isa import Instruction, decode


@dataclass(frozen=True)
class PipelineReport:
    instructions: int
    cycles: int
    forwarding: bool
    data_stalls: int
    control_flushes: int  # taken transfers that flushed younger instructions
    control_bubbles: int  # bubble cycles those flushes inserted

    @property
    def cpi(self) -> float:
        return self.cycles / self.instructions if self.instructions else 0.0

    @property
    def ideal_cycles(self) -> int:
        """Cycles with no hazards at all: fill (4) + one per instruction."""
        return self.instructions + 4 if self.instructions else 0

    @property
    def stall_cycles(self) -> int:
        return self.cycles - self.ideal_cycles

    def summary(self) -> str:
        mode = "forwarding" if self.forwarding else "no forwarding"
        return (
            f"{mode}: {self.instructions} instr, {self.cycles} cycles, "
            f"CPI {self.cpi:.3f}, data stalls {self.data_stalls}, "
            f"control flushes {self.control_flushes} "
            f"({self.control_bubbles} bubbles)"
        )


@dataclass
class _Slot:
    index: int  # position in the trace
    pc: int
    inst: Instruction


def _sources(inst: Instruction) -> tuple[int, ...]:
    regs = []
    if inst.reads_rs1:
        regs.append(inst.rs1)
    if inst.reads_rs2:
        regs.append(inst.rs2)
    return tuple(r for r in regs if r != 0)


def _dest(inst: Instruction) -> int:
    """Destination register, or 0 when the instruction writes none/x0."""
    return inst.rd if inst.writes_rd else 0


def simulate_pipeline(
    trace: list[tuple[int, int]], forwarding: bool = True
) -> PipelineReport:
    """Replay ``trace`` (list of ``(pc, word)``) through the pipeline."""
    decoded = [(pc, decode(word)) for pc, word in trace]
    n = len(decoded)
    if n == 0:
        return PipelineReport(0, 0, forwarding, 0, 0, 0)

    def taken(index: int) -> bool:
        pc, inst = decoded[index]
        if not inst.is_control or index + 1 >= n:
            return False
        return decoded[index + 1][0] != (pc + 4) & 0xFFFF_FFFF

    # Stage occupants for the current cycle.
    fetch_ptr = 0
    stages: dict[str, _Slot | None] = {s: None for s in ("IF", "ID", "EX", "MEM", "WB")}

    def fetch() -> _Slot | None:
        nonlocal fetch_ptr
        if fetch_ptr >= n:
            return None
        pc, inst = decoded[fetch_ptr]
        slot = _Slot(fetch_ptr, pc, inst)
        fetch_ptr += 1
        return slot

    stages["IF"] = fetch()
    cycles = 0
    data_stalls = 0
    control_flushes = 0
    control_bubbles = 0

    while any(stages.values()):
        cycles += 1
        ex, mem, id_slot, if_slot = stages["EX"], stages["MEM"], stages["ID"], stages["IF"]

        # Control hazard: a taken transfer resolving in EX flushes the two
        # younger slots; fetch restarts at the target next cycle. In trace
        # terms the target is the instruction after the branch, so the
        # fetch pointer rewinds to just past it.
        flush = ex is not None and taken(ex.index)

        # Data hazard: does the ID instruction depend on EX/MEM producers?
        stall = False
        if id_slot is not None and not flush:
            sources = _sources(id_slot.inst)
            if sources:
                if forwarding:
                    # Only load-use: load still in EX, data not yet read.
                    stall = (
                        ex is not None and ex.inst.is_load
                        and _dest(ex.inst) in sources
                    )
                else:
                    stall = any(
                        producer is not None and _dest(producer.inst) in sources
                        for producer in (ex, mem)
                    )

        nxt: dict[str, _Slot | None] = {"WB": mem, "MEM": ex}
        if flush:
            assert ex is not None
            control_flushes += 1
            control_bubbles += sum(1 for s in (id_slot, if_slot) if s is not None)
            fetch_ptr = ex.index + 1
            nxt["EX"] = None
            nxt["ID"] = None
            nxt["IF"] = fetch()
        elif stall:
            data_stalls += 1
            nxt["EX"] = None  # bubble
            nxt["ID"] = id_slot  # held
            nxt["IF"] = if_slot  # fetch held
        else:
            nxt["EX"] = id_slot
            nxt["ID"] = if_slot
            nxt["IF"] = fetch()
        stages = nxt

    return PipelineReport(
        instructions=n,
        cycles=cycles,
        forwarding=forwarding,
        data_stalls=data_stalls,
        control_flushes=control_flushes,
        control_bubbles=control_bubbles,
    )


def compare_forwarding(trace: list[tuple[int, int]]) -> tuple[PipelineReport, PipelineReport]:
    """Return ``(with_forwarding, without_forwarding)`` reports for a trace."""
    return simulate_pipeline(trace, True), simulate_pipeline(trace, False)
