# The 8-bit scaled offsets of esp.vld/vst.{128,l.64,h.64}.ip and friends must
# be sign-extended from 8 bits when disassembled (offset/scale spans
# [-128, 127]), under every ESPV version.
# RUN: llvm-mc -triple riscv32 -mattr=+xespv2p1 -filetype=obj %s \
# RUN:   | llvm-objdump -d --mattr=+xespv2p1 --no-print-imm-hex - | FileCheck %s
# RUN: llvm-mc -triple riscv32 -mattr=+xespv2p2 -filetype=obj %s \
# RUN:   | llvm-objdump -d --mattr=+xespv2p2 --no-print-imm-hex - | FileCheck %s
# RUN: llvm-mc -triple riscv32 -mattr=+xespv3p0 -filetype=obj %s \
# RUN:   | llvm-objdump -d --mattr=+xespv3p0 --no-print-imm-hex - | FileCheck %s

# CHECK: esp.vld.128.ip q0, a0, 416
esp.vld.128.ip q0, a0, 416
# CHECK: esp.vld.128.ip q0, a0, 2032
esp.vld.128.ip q0, a0, 2032
# CHECK: esp.vld.128.ip q0, a0, -2048
esp.vld.128.ip q0, a0, -2048
# CHECK: esp.vld.128.ip q0, a0, -16
esp.vld.128.ip q0, a0, -16
# CHECK: esp.ld.xacc.ip a0, 208
esp.ld.xacc.ip a0, 208
# CHECK: esp.ld.xacc.ip a0, 1016
esp.ld.xacc.ip a0, 1016
# CHECK: esp.ld.xacc.ip a0, -1024
esp.ld.xacc.ip a0, -1024
# CHECK: esp.ld.xacc.ip a0, -8
esp.ld.xacc.ip a0, -8
