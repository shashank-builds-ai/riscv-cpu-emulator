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
