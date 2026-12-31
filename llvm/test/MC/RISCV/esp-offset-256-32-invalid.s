# offset_256_32: [-4096, 4064], multiple of 32. ESPV 3.0 ld.usar.ip form.
# RUN: not llvm-mc -triple=riscv32 -mattr=+xespv3p0 %s 2>&1 | FileCheck %s

esp.ld.usar.ip q0, a1, 8
// CHECK: :[[@LINE-1]]:24: error: immediate must be a multiple of 32 bytes in the range [-4096, 4064]
esp.ld.usar.ip q0, a1, 4096
// CHECK: :[[@LINE-1]]:24: error: immediate must be a multiple of 32 bytes in the range [-4096, 4064]
esp.ld.usar.ip q0, a1, -4128
// CHECK: :[[@LINE-1]]:24: error: immediate must be a multiple of 32 bytes in the range [-4096, 4064]
