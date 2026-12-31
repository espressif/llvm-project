# RUN: not llvm-mc -triple riscv32 -mattr=+xespv3p0 %s 2>&1 \
# RUN:     | FileCheck %s
# RUN: not llvm-mc -triple riscv32 -mattr=+xespv -defsym=V2=1 %s 2>&1 \
# RUN:     | FileCheck %s --check-prefix=CHECK-2P2
# RUN: not llvm-mc -triple riscv32 -mattr=+xespv,+xespv3p0 %s 2>&1 \
# RUN:     | FileCheck %s --check-prefix=CHECK-MIXED
# RUN: not llvm-mc -triple riscv32 -mattr=+xespv3p0,+zve32x %s 2>&1 \
# RUN:     | FileCheck %s --check-prefix=CHECK-ZVE

# CHECK-MIXED: LLVM ERROR: ESPV 3.0 cannot be combined with ESPV 2.x
# CHECK-ZVE: LLVM ERROR: ESPV does not support RVV/Zve extensions

.ifndef V2

# offset_256_32: multiple of 32 in [-4096, 4064].
esp.vld.ip q0, x8, 4096
# CHECK: :[[@LINE-1]]:20: error: immediate must be a multiple of 32 bytes in the range [-4096, 4064]
esp.vld.ip q0, x8, -4128
# CHECK: :[[@LINE-1]]:20: error: immediate must be a multiple of 32 bytes in the range [-4096, 4064]
esp.vld.ip q0, x8, 16
# CHECK: :[[@LINE-1]]:20: error: immediate must be a multiple of 32 bytes in the range [-4096, 4064]

# select_32: [0, 31].
esp.movi.8.a q0, x8, 32
# CHECK: :[[@LINE-1]]:22: error: immediate must be an integer in the range [0, 31]
esp.movi.8.a q0, x8, -1
# CHECK: :[[@LINE-1]]:22: error: immediate must be an integer in the range [0, 31]

# FP register operands are limited to f8-f15 and f24-f31.
esp.movi.32.f q0, f18, 0
# CHECK: :[[@LINE-1]]:19: error: invalid operand for instruction
esp.vfmul.f32.vf q1, q2, f7
# CHECK: :[[@LINE-1]]:26: error: invalid operand for instruction
esp.vfmul.f32.vf q1, q2, x8
# CHECK: :[[@LINE-1]]:26: error: invalid operand for instruction

# So are the integer registers (x8-x15, x24-x31), and there are 8 q registers.
esp.vld.ip q0, x18, 32
# CHECK: :[[@LINE-1]]:16: error: invalid operand for instruction
esp.vld.ip q8, x8, 32
# CHECK: :[[@LINE-1]]:12: error: invalid operand for instruction

esp.vadd.s16 q2, q4, q5, 2
# CHECK: :[[@LINE-1]]:26: error: operand must be 0 or 1
esp.vmul.s16 q0, q2, q5, sat, 8
# CHECK: :[[@LINE-1]]:31: error: operand must be between 0 and 7

# esp.cmul.u16 was removed in ESPV 3.0.
esp.cmul.u16 q0, q1, q2, 0
# CHECK: :[[@LINE-1]]:1: error: invalid instruction, any one of the following would fix this:
# CHECK: :[[@LINE-2]]:1: note: instruction requires the following: 'Espressif ESPV 2.1'
# CHECK: :[[@LINE-3]]:1: note: instruction requires the following: 'Espressif ESPV 2.2'

.else

# ESPV 3.0 instructions and operand ranges are not available in ESPV 2.2.
esp.vfadd.f32 q0, q1, q2
# CHECK-2P2: :[[@LINE-1]]:1: error: instruction requires the following: 'Espressif ESPV 3.0'
esp.vld.ip q0, x8, 32
# CHECK-2P2: :[[@LINE-1]]:1: error: instruction requires the following: 'Espressif ESPV 3.0'
esp.movi.8.a q0, x8, 31
# CHECK-2P2: :[[@LINE-1]]:1: error: invalid instruction, any one of the following would fix this:
# CHECK-2P2: :[[@LINE-2]]:22: note: immediate must be an integer in the range [0, 15]
# CHECK-2P2: :[[@LINE-3]]:1: note: instruction requires the following: 'Espressif ESPV 3.0'

.endif
