# ESP offset immediates: out-of-range values must produce clean
# diagnostics instead of an assembler crash (llvm_unreachable).
# RUN: not llvm-mc -triple=riscv32-esp-unknown-elf -mcpu=esp32p4 -mattr=+espv-lowering < %s 2>&1 | FileCheck %s
# Complements esp32p4-espv-imm-invalid.s (+xespv2p1/+xespv), which checks the
# same diagnostics; only the bound cases it lacks are kept here.

# offset_256_16: [-2048, 2032], multiple of 16.
esp.vld.128.ip q0, a1, -2049
# CHECK: :[[@LINE-1]]:24: error: immediate must be a multiple of 16 bytes in the range [-2048, 2032]

# offset_256_8: [-1024, 1016], multiple of 8.
esp.vld.l.64.ip q0, a1, 1024
# CHECK: :[[@LINE-1]]:25: error: immediate must be a multiple of 8 bytes in the range [-1024, 1016]
esp.vld.l.64.ip q0, a1, -1032
# CHECK: :[[@LINE-1]]:25: error: immediate must be a multiple of 8 bytes in the range [-1024, 1016]

# offset_16_16: [-128, 112], multiple of 16.
esp.vcmulas.s16.qacc.h.ld.ip q4, a3, -144, q3, q0, 1
# CHECK: :[[@LINE-1]]:38: error: immediate must be a multiple of 16 bytes in the range [-128, 112]

# offset_256_2: [-256, 254], multiple of 2.
esp.vldbc.16.ip q4, a3, -258
# CHECK: :[[@LINE-1]]:25: error: immediate must be a multiple of 2 bytes in the range [-256, 254]

# offset_256_4: [-512, 508], multiple of 4.
esp.vldbc.32.ip q4, a3, 512
# CHECK: :[[@LINE-1]]:25: error: immediate must be a multiple of 4 bytes in the range [-512, 508]
esp.vldbc.32.ip q4, a3, -516
# CHECK: :[[@LINE-1]]:25: error: immediate must be a multiple of 4 bytes in the range [-512, 508]
