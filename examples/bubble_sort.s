# bubble_sort.s -- sort 12 words ascending, in place
    .text
    .globl _start
_start:
    la   s0, array
    li   s1, 12            # n
    li   t0, 0             # i
outer:
    addi t1, s1, -1
    sub  t1, t1, t0        # inner limit = n - 1 - i
    li   t2, 0             # j
inner:
    bge  t2, t1, next_outer
    slli t3, t2, 2
    add  t3, s0, t3        # t3 = &array[j]
    lw   t4, 0(t3)
    lw   t5, 4(t3)
    ble  t4, t5, no_swap   # already ordered?
    sw   t5, 0(t3)
    sw   t4, 4(t3)
no_swap:
    addi t2, t2, 1
    j    inner
next_outer:
    addi t0, t0, 1
    addi t1, s1, -1
    blt  t0, t1, outer
    li   a0, 0
    ecall

    .data
array:
    .word 42, 7, 19, 73, 3, 58, 26, 91, 14, 65, 30, 8
