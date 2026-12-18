"""Canonical test/example programs, shared by tests and the demo.

Each program halts via ``ecall`` with the exit code in ``a0``. The same
sources live as ``examples/*.s`` files for readers who prefer files; a test
keeps the two in sync.
"""

FIBONACCI = """\
# fibonacci.s -- store fib(0..20) into memory; a0 = fib(20) = 6765
    .text
    .globl _start
_start:
    la   t0, fibs          # t0 = &fibs[0]
    li   t1, 0             # a = fib(i)
    li   t2, 1             # b = fib(i + 1)
    li   t3, 21            # count
    li   t4, 0             # i
loop:
    sw   t1, 0(t0)         # fibs[i] = a
    addi t0, t0, 4
    add  t5, t1, t2        # next = a + b
    mv   t1, t2
    mv   t2, t5
    addi t4, t4, 1
    blt  t4, t3, loop
    la   t0, fibs
    lw   a0, 80(t0)        # a0 = fibs[20]
    ecall

    .data
fibs:
    .space 84              # 21 words
"""

MEMCPY = """\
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
"""

BUBBLE_SORT = """\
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
"""

PROGRAMS = {
    "fibonacci": FIBONACCI,
    "memcpy": MEMCPY,
    "bubble_sort": BUBBLE_SORT,
}
