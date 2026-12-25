# RUN: llvm-mca -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4eco4 -iterations=1 -resource-pressure=false -instruction-info=false < %s | FileCheck %s

# Scalar latencies measured on ESP32-P4 rev v3.0 (mcycle, dependent chains):
#   mul/mulh*: 2 cycles; lw/lb: 2 cycles; div/rem: 2..18 cycles (operand
#   dependent, the model uses a typical value of 12; the divider is not pipelined).
#   PIE: vmul dependent chain 2 cycles; vld.128.ip -> vadd pair 3 cycles.
# Each region is a dependent chain, so total cycles = (n-1)*latency + latency + 1.

# LLVM-MCA-BEGIN mul-chain
mul t1, t1, t2
mul t1, t1, t2
mul t1, t1, t2
mul t1, t1, t2
# LLVM-MCA-END

# LLVM-MCA-BEGIN lw-chain
lw t1, 0(t1)
lw t1, 0(t1)
lw t1, 0(t1)
lw t1, 0(t1)
# LLVM-MCA-END

# LLVM-MCA-BEGIN div-chain
div t1, t1, t2
div t1, t1, t2
# LLVM-MCA-END

# LLVM-MCA-BEGIN vmul-chain
esp.vmul.s16 q0, q0, q1
esp.vmul.s16 q0, q0, q1
esp.vmul.s16 q0, q0, q1
esp.vmul.s16 q0, q0, q1
# LLVM-MCA-END

# LLVM-MCA-BEGIN vld-vadd
esp.vld.128.ip q2, a0, 0
esp.vadd.s32 q3, q2, q1
# LLVM-MCA-END

# CHECK-LABEL: [0] Code Region - mul-chain
# CHECK: Total Cycles:      9
# CHECK-LABEL: [1] Code Region - lw-chain
# CHECK: Total Cycles:      9
# CHECK-LABEL: [2] Code Region - div-chain
# CHECK: Total Cycles:      25
# CHECK-LABEL: [3] Code Region - vmul-chain
# CHECK: Total Cycles:      9
# CHECK-LABEL: [4] Code Region - vld-vadd
# CHECK: Total Cycles:      4
