"""Assembler encodings, directives, errors; disassembler round-trips."""

import pytest

from riscv_cpu import AssemblerError, assemble, disassemble, disassemble_program
from riscv_cpu.programs import PROGRAMS


def words(source: str) -> list[int]:
    return assemble(source).words


def test_known_encodings():
    assert words("addi a0, zero, 5") == [0x00500513]
    assert words("nop") == [0x00000013]
    assert words("ret") == [0x00008067]
    assert words("ecall") == [0x00000073]
    assert words("ebreak") == [0x00100073]
    assert words("mret") == [0x30200073]
    assert words("lui a0, 0x12345") == [0x12345537]
    assert words("add a0, a1, a2") == [0x00C58533]
    assert words("sub a0, a1, a2") == [0x40C58533]
    assert words("lw a0, 8(sp)") == [0x00812503]
    assert words("sw a0, 8(sp)") == [0x00A12423]


def test_labels_forward_and_backward():
    result = assemble("""
        j    later
    back:
        nop
    later:
        bnez t0, back
    """)
    assert result.symbols == {"back": 4, "later": 8}
    # jal x0, +8 ; nop ; bne t0, x0, -4
    assert result.words[0] == 0x0080006F
    assert disassemble(result.words[2]) == "bne t0, zero, -4"


def test_data_directives_and_symbols():
    result = assemble("""
        .data
    msg: .asciz "hi"
         .align 2
    vals: .word 1, -1, msg
          .half 0x1234
          .byte 0x7F
    """)
    assert result.symbol("msg") == 0x8000
    assert result.symbol("vals") == 0x8004  # aligned up from 0x8003
    assert result.data[:3] == b"hi\x00"
    assert result.data[4:16] == (
        (1).to_bytes(4, "little") + (0xFFFFFFFF).to_bytes(4, "little")
        + (0x8000).to_bytes(4, "little"))
    assert result.data[16:19] == bytes([0x34, 0x12, 0x7F])


def test_equ_constants():
    cpu_words = words("""
        .equ LIMIT, 42
        li t0, LIMIT
    """)
    assert cpu_words == words("li t0, 42")


def test_li_expansion_sizes():
    assert len(words("li t0, 100")) == 1
    assert len(words("li t0, 0x12345000")) == 1   # lui only, low bits zero
    assert len(words("li t0, 0x12345678")) == 2   # lui + addi
    assert len(words("la t0, x\nx: nop")) == 3    # la is always 2 words


def test_pseudo_branch_encodings():
    assert words("beqz t0, 8") == words("beq t0, zero, 8")
    assert words("bgt t0, t1, 8") == words("blt t1, t0, 8")
    assert words("ble t0, t1, 8") == words("bge t1, t0, 8")
    assert words("mv t0, t1") == words("addi t0, t1, 0")


def test_assembler_errors_carry_line_numbers():
    with pytest.raises(AssemblerError) as exc:
        assemble("nop\nfrob t0, t1")
    assert exc.value.line == 2
    with pytest.raises(AssemblerError, match="undefined label"):
        assemble("j nowhere")
    with pytest.raises(AssemblerError, match="out of range"):
        assemble("addi t0, t0, 5000")
    with pytest.raises(AssemblerError, match="duplicate label"):
        assemble("x: nop\nx: nop")
    with pytest.raises(AssemblerError, match="unknown register"):
        assemble("addi q0, t0, 1")
    with pytest.raises(AssemblerError, match="shift amount"):
        assemble("slli t0, t0, 32")


def test_disassemble_forms():
    assert disassemble(0x00500513) == "addi a0, zero, 5"
    assert disassemble(0x00C58533) == "add a0, a1, a2"
    assert disassemble(0x00812503) == "lw a0, 8(sp)"
    assert disassemble(0x00A12423) == "sw a0, 8(sp)"
    assert disassemble(0x12345537) == "lui a0, 0x12345"
    assert disassemble(0x00000073) == "ecall"
    assert disassemble(0xFFFFFFFF) == ".word 0xffffffff"


def test_disassembly_round_trips_through_assembler():
    for source in PROGRAMS.values():
        original = assemble(source).words
        text = "\n".join(disassemble(w) for w in original)
        assert assemble(text).words == original


def test_disassemble_program_shows_addresses_and_targets():
    listing = disassemble_program(assemble("loop: bnez t0, loop").words)
    assert listing.startswith("00000000:")
    assert "bne t0, zero, 0" in listing
    assert "# -> 0x00000000" in listing
