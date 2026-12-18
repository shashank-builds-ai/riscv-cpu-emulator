# memcpy.s -- copy 16 words src -> dst; a1 = checksum of copied words
    .text
    .globl _start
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

    .data
src:
    .word 10, 20, 30, 40, 50, 60, 70, 80
    .word 90, 100, 110, 120, 130, 140, 150, 160
dst:
    .space 64
