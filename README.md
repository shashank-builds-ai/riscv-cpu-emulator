# riscv-cpu-emulator

A **RV32I CPU emulator written from scratch in pure Python** (stdlib only) —
fetch/decode/execute core, a two-pass assembler, a disassembler, and a
cycle-level **5-stage pipeline timing model** with hazard detection,
forwarding, and CPI reporting. Built to understand computer architecture
from the inside: every encoding, sign-extension rule, trap cause, and stall
cycle is implemented explicitly and pinned by tests.

> All numbers below are **measured from this emulator / pipeline timing
> simulation** running the included programs — no hardware is involved.

## Measured results

Three programs (sources in [`examples/`](examples/)), each run on the
functional core and replayed through the pipeline model with forwarding on
and off:

| Program | Instructions | Cycles (fwd) | CPI (fwd) | Load-use stalls | Control flushes | Cycles (no fwd) | CPI (no fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fibonacci (fib 0–20 to memory) | 157 | 201 | 1.280 | 0 | 20 | 270 | 1.720 |
| memcpy (16 words + checksum) | 120 | 170 | 1.417 | 16 | 15 | 222 | 1.850 |
| bubble_sort (12 words) | 675 | 987 | 1.462 | 66 | 121 | 1,386 | 2.053 |

What the numbers show:

- **Forwarding is worth 26–40% of cycles** on these kernels (CPI drops from
  1.72→1.28, 1.85→1.42, 2.05→1.46) because it removes every
  ALU-dependence stall; without it, each distance-1 dependence costs
  2 stall cycles.
- With forwarding on, the only remaining data stalls are **load-use
  hazards** (1 cycle each) — memcpy's inner loop (`lw` immediately followed
  by `sw` of the loaded word) stalls once per word, 16 times.
- The rest of the CPI gap is **control hazards**: branches/jumps resolve in
  EX with predict-not-taken fetch, so each taken transfer flushes 2 slots.
  Bubble sort's 121 taken transfers add 242 bubble cycles — its single
  biggest CPI term, which is exactly why real cores predict branches.
- Cycle accounting is exact and test-pinned:
  `cycles = (instructions + 4 fill) + data stalls + control bubbles`.

Correctness anchors, also test-pinned: fibonacci leaves
`0, 1, 1, …, 6765` in memory with `a0 = 6765`; memcpy's destination matches
the source word-for-word with checksum `a1 = 1360`; bubble sort turns
`[42, 7, 19, 73, 3, 58, 26, 91, 14, 65, 30, 8]` into
`[3, 7, 8, 14, 19, 26, 30, 42, 58, 65, 73, 91]`. **61 tests, all passing.**

## Features / ISA coverage

**Core (RV32I base, complete):**

- All 40 base instructions: `lui`, `auipc`, `jal`, `jalr`, 6 branches,
  5 loads, 3 stores, 9 ALU-immediate, 10 ALU-register, `fence`/`fence.i`,
  `ecall`/`ebreak`
- 32 registers with `x0` hardwired to zero, wraparound arithmetic,
  sign-extending loads (`lb`/`lh`) vs zero-extending (`lbu`/`lhu`),
  `sltiu` immediate sign-extension, shift-amount masking, `jalr` low-bit
  clear — the easy-to-get-wrong corners are each covered by a test
- Byte-addressable little-endian memory (1 MiB default), stack pointer
  initialized to top of memory
- **CSRs**: `csrrw/s/c` + immediate forms with spec read/write semantics
  (read-only forms when `rs1`/`zimm` is 0, illegal write to read-only CSR
  space), `mstatus`, `mie`, `mtvec`, `mscratch`, `mepc`, `mcause`,
  `mtval`, `mip`, `cycle`/`time`/`instret`, `mhartid` et al.
- **Trap handling**: illegal instruction, misaligned load/store/fetch,
  load/store/instruction access faults, `ecall`, `ebreak` — with correct
  `mcause` codes, `mepc`/`mtval` capture, `mstatus` MPIE/MIE save-restore,
  direct **and vectored** `mtvec` dispatch, and `mret` return. With no
  handler installed, `ecall` halts with the exit code in `a0` (bare-metal
  test convention); other traps raise to the host with cause/pc/mtval.

**Assembler** (two-pass): labels, ABI register names, `offset(reg)`
operands, pseudo-instructions (`nop`, `mv`, `li`, `la`, `ret`, `j`, `jr`,
`call`, `beqz`/`bnez`/`bgt`/`ble`/`bgtu`/`bleu`, `seqz`, `snez`, `neg`,
`not`), directives (`.text`, `.data`, `.word`, `.half`, `.byte`, `.ascii`,
`.asciz`, `.space`, `.align`, `.equ`, `.globl`), and line-numbered errors
for unknown mnemonics/registers, undefined or duplicate labels, and
out-of-range immediates/offsets.

**Disassembler**: canonical text per word (branch/jump offsets, optional
absolute-target comments), full-program listings with addresses. Disassembly
round-trips through the assembler back to identical words — tested on all
three example programs.

**Pipeline timing model**: replays the core's dynamic instruction trace
through IF/ID/EX/MEM/WB, single-issue in-order, with

- EX/MEM→EX and MEM/WB→EX forwarding (toggleable for comparison)
- load-use hazard detection (1 stall), no-forwarding RAW stalls
  (2 cycles at distance 1, 1 at distance 2), `x0` never hazards
- control hazards: taken transfers resolve in EX and flush ID+IF
  (predict-not-taken), counted as flush events and bubble cycles
- a report of instructions, cycles, CPI, data stalls, and flushes

## Architecture

```
src/riscv_cpu/
├── isa.py           # encodings, decode(), sign extension -- one source of truth
├── memory.py        # byte-addressable little-endian memory, access faults
├── cpu.py           # fetch/decode/execute, CSRs, trap entry/return, stats, trace
├── assembler.py     # two-pass assembler -> words + data blob + symbols
├── disassembler.py  # word -> canonical assembly text
├── pipeline.py      # 5-stage timing model over the dynamic trace
├── profiler.py      # dynamic trace profile: mix, hot PCs, branches, registers
├── programs.py      # fibonacci / memcpy / bubble_sort sources
└── cli.py           # riscv-emu command line
```

The functional core and the timing model are deliberately separate (like a
real design's RTL vs. its performance model): the core produces architectural
state plus a dynamic trace; the pipeline model consumes only the trace.
Assembler, disassembler, core, and pipeline all share `isa.py`'s
encode/decode so bit layouts exist in exactly one place.

## Quickstart

```bash
pip install -e ".[dev]"     # stdlib-only runtime; pytest for tests
pytest                      # 61 tests
python examples/demo.py     # measured table above
riscv-emu examples/bubble_sort.s --pipeline
riscv-emu examples/fibonacci.s --disassemble --registers
```

Or from Python:

```python
from riscv_cpu import CPU, assemble, compare_forwarding

result = assemble("""
    li  a0, 0
    li  t0, 10
loop:
    add a0, a0, t0
    addi t0, t0, -1
    bnez t0, loop
    ecall
""")
cpu = CPU()
cpu.load_assembly(result)
run = cpu.run()
print(run.exit_code)                       # 55 (10+9+...+1)
fwd, no_fwd = compare_forwarding(cpu.trace)
print(fwd.summary())
print(no_fwd.summary())
```

## Example program + output

`examples/memcpy.s` (abridged):

```asm
_start:
    la   t0, src           # read pointer
    la   t1, dst           # write pointer
    li   t3, 16            # words remaining
    li   a1, 0             # checksum
loop:
    lw   t2, 0(t0)
    sw   t2, 0(t1)         # load-use dependence: stalls even with forwarding
    add  a1, a1, t2
    addi t0, t0, 4
    addi t1, t1, 4
    addi t3, t3, -1
    bnez t3, loop
    li   a0, 0
    ecall
```

```
$ riscv-emu examples/bubble_sort.s --pipeline
halted: ecall, exit code (a0) = 0
instructions executed: 675
loads 132, stores 64, branches taken 55/154, jumps 66, traps 1
pipeline timing model (simulation):
  forwarding: 675 instr, 987 cycles, CPI 1.462, data stalls 66, control flushes 121 (242 bubbles)
  no forwarding: 675 instr, 1386 cycles, CPI 2.053, data stalls 465, control flushes 121 (242 bubbles)
```

## Dynamic trace profiler

`profile_trace(cpu.trace)` answers "which instructions, and how
often?" over the same retired-instruction trace the pipeline model
replays: instruction mix by category/mnemonic, hot PCs with their
share of execution, branch taken rate (inferred from the next trace
PC, as the pipeline model infers flushes), load/store fraction,
most-written/read registers (`x0` excluded), and code footprint vs.
dynamic count. Illegal encodings are counted, not raised on, so a
trace captured up to a trap still profiles; an empty trace yields a
zeroed report.

```python
from riscv_cpu import CPU, assemble, profile_trace
from riscv_cpu.programs import BUBBLE_SORT

cpu = CPU()
cpu.load_assembly(assemble(BUBBLE_SORT))
cpu.run()
print(profile_trace(cpu.trace, top=5).to_text())
# profile: 675 instructions, 22 unique PCs (88 B footprint)
#   mix: alu 258 (38.2%), load 132 (19.6%), store 64 (9.5%), branch 154 (22.8%), jump 66 (9.8%), system 1 (0.1%)
#   branches 154 (55 taken, 35.7%), jumps 66, loads 132, stores 64
#   hot PCs:
#     0x0000001c bge           77  (11.4%)
#     ...
```

## Limitations

- RV32I only: no M (multiply/divide), A, F/D, or C (compressed) extensions;
  no privileged modes beyond M, no interrupts, no virtual memory, no cache
  or TLB model — memory is flat and single-cycle in the timing model.
- The pipeline model is a textbook in-order 5-stage design: no branch
  prediction (predict-not-taken), no superscalar issue, separate I/D memory
  assumed (no structural hazards), branches resolve in EX.
- `la` expands to an absolute `lui`/`addi` pair, so programs must load at
  the text/data bases they were assembled for (defaults: text `0x0`,
  data `0x8000`).
- `cycle`/`time`/`instret` CSRs all report retired-instruction count.
- Not cycle-accurate against any real core; it is a teaching/analysis
  simulation, and CPI figures describe this model, not silicon.

## License

MIT — see [LICENSE](LICENSE).
