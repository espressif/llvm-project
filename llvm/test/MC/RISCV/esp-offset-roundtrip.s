# ESP IP offsets: large immediates must survive an assemble/disassemble
# round-trip. The 8-bit signed fields were decoded with SignExtend64<4>,
# silently printing wrong values outside the ±16/±8 memmove range.
# RUN: llvm-mc %s -triple=riscv32-esp-unknown-elf -mattr=+xespv2p2 -show-encoding | FileCheck --check-prefix=ENC %s
# RUN: llvm-mc -filetype=obj -triple=riscv32-esp-unknown-elf -mattr=+xespv2p2 < %s | llvm-objdump --mattr=+xespv2p2 -M no-aliases -d - | FileCheck --check-prefix=DIS %s

# offset_256_16 full range anchors.
esp.vld.128.ip q0, a1, 16
# ENC: encoding: [0x9f,0x80,0x11,0x03]
# DIS: esp.vld.128.ip q0, a1, 16
esp.vld.128.ip q0, a1, 256
# ENC: encoding: [0x1f,0x80,0x11,0x0b]
# DIS: esp.vld.128.ip q0, a1, 256
esp.vld.128.ip q0, a1, 512
# ENC: encoding: [0x1f,0x80,0x11,0x13]
# DIS: esp.vld.128.ip q0, a1, 512
esp.vld.128.ip q0, a1, 2032
# ENC: encoding: [0x9f,0x83,0x11,0x3f]
# DIS: esp.vld.128.ip q0, a1, 2032
esp.vld.128.ip q0, a1, -16
# ENC: encoding: [0x9f,0x83,0x11,0x7f]
# DIS: esp.vld.128.ip q0, a1, -16
esp.vld.128.ip q0, a1, -256
# ENC: encoding: [0x1f,0x80,0x11,0x7b]
# DIS: esp.vld.128.ip q0, a1, -256
esp.vld.128.ip q0, a1, -2048
# ENC: encoding: [0x1f,0x80,0x11,0x43]
# DIS: esp.vld.128.ip q0, a1, -2048

# offset_256_8 full range anchors.
esp.vld.l.64.ip q0, a1, 8
# ENC: encoding: [0x9f,0x80,0x61,0x03]
# DIS: esp.vld.l.64.ip q0, a1, 8
esp.vld.l.64.ip q0, a1, 128
# ENC: encoding: [0x1f,0x80,0x61,0x07]
# DIS: esp.vld.l.64.ip q0, a1, 128
esp.vld.l.64.ip q0, a1, 1016
# ENC: encoding: [0x9f,0x83,0xe1,0x1f]
# DIS: esp.vld.l.64.ip q0, a1, 1016
esp.vld.l.64.ip q0, a1, -8
# ENC: encoding: [0x9f,0x83,0xe1,0x3f]
# DIS: esp.vld.l.64.ip q0, a1, -8
esp.vld.l.64.ip q0, a1, -1024
# ENC: encoding: [0x1f,0x80,0x61,0x23]
# DIS: esp.vld.l.64.ip q0, a1, -1024
