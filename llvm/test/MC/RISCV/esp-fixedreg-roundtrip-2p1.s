// ESP 2.1 instructions with a fixed side-effect register operand (SAR, PERF,
// SAR_BYTES, ...) carry no encoding bits for that operand. The decoder must
// still produce it via the bits<0> DecoderMethod, otherwise the printer reads
// past the operand list (SmallVector OOB assert).
// Input-side fixed registers (PERF, UA_STATE) need the same treatment.
// RUN: llvm-mc %s -triple=riscv32-esp-unknown-elf -mattr=+xespv2p1 -show-encoding | FileCheck --check-prefix=ENC %s
// RUN: llvm-mc -filetype=obj -triple=riscv32-esp-unknown-elf -mattr=+xespv2p1 < %s | llvm-objdump --mattr=+xespv2p1 -M no-aliases -d - | FileCheck --check-prefix=DIS %s

esp.movx.w.sar s0
// ENC: encoding: [0x5f,0x00,0xb0,0x90]
// DIS: esp.movx.w.sar s0
esp.movx.w.sar.bytes s0
// ENC: encoding: [0x5f,0x00,0xb0,0x98]
// DIS: esp.movx.w.sar.bytes s0
// PERF encoding cases live in esp-fixedreg-perf-encoding-2p1.s (ENC only):
// the 2.1 PERF encodings alias ESP_VMAX_S32_ST_INCP_2P2 in the generated
// decoder, so round-tripping them through objdump crashes the printer.
esp.movx.w.fft.bit.width s0
// ENC: encoding: [0x5f,0x00,0xd0,0x94]
// DIS: esp.movx.w.fft.bit.width s0
esp.src.q q5, q6, q2
// ENC: encoding: [0xdb,0x02,0x2c,0x8a]
// DIS: esp.src.q q5, q6, q2
esp.ld.128.usar.ip q0, s0, 48
// ENC: encoding: [0x3b,0x22,0x10,0x08]
// DIS: esp.ld.128.usar.ip q0, s0, 48
esp.ld.128.usar.xp q0, s0, s1
// ENC: encoding: [0x5f,0x40,0x10,0x80]
// DIS: esp.ld.128.usar.xp q0, s0, s1
esp.ld.ua.state.ip a4, -1392
// ENC: encoding: [0x3b,0x45,0x53,0x60]
// DIS: esp.ld.ua.state.ip a4, -1392
esp.st.ua.state.ip a5, 1376
// ENC: encoding: [0x3b,0xd9,0xa3,0xa0]
// DIS: esp.st.ua.state.ip a5, 1376
esp.fft.ams.s16.ld.incp.uaup q1, a5, q3, q5, q6, q2, q0, 0
// ENC: encoding: [0xfb,0xa5,0x53,0xc2]
// DIS: esp.fft.ams.s16.ld.incp.uaup q1, a5, q3, q5, q6, q2, q0, 0
