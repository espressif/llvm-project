// ESP 2.1 PERF fixed-register encodings. ENC-only companion to
// esp-fixedreg-roundtrip-2p1.s: the 2.1 PERF encodings are a subset of
// ESP_VMAX_S32_ST_INCP_2P2 (qx=4, qy=7, qu=qz=0), so the generated decoder
// picks the VMAX case and objdump crashes in the printer. Encoding-alias
// resolution is tracked with the VMAX_2P2 stack; these ENC lines lock the
// PERF encodings until then.
// RUN: llvm-mc %s -triple=riscv32-esp-unknown-elf -mattr=+xespv2p1 -show-encoding | FileCheck %s

esp.movx.w.perf s0
// CHECK: encoding: [0x5f,0x00,0xd0,0x9c]
esp.movx.r.perf a4, a1
// CHECK: encoding: [0x5f,0x83,0xd1,0x8c]
