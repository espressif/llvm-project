// ESP instructions with a fixed side-effect register operand (SAR, PERF,
// QACC/XACC halves, ...) carry no encoding bits for that operand. The
// decoder must still produce it via the bits<0> DecoderMethod, otherwise the
// printer reads past the operand list (SmallVector OOB assert).
// RUN: llvm-mc %s -triple=riscv32-esp-unknown-elf -mattr=+xespv2p2 -show-encoding | FileCheck --check-prefix=ENC %s
// RUN: llvm-mc -filetype=obj -triple=riscv32-esp-unknown-elf -mattr=+xespv2p2 < %s | llvm-objdump --mattr=+xespv2p2 -M no-aliases -d - | FileCheck --check-prefix=DIS %s

esp.ld.qacc.l.h.128.ip a0, 48
// ENC: encoding: [0x1f,0x06,0x01,0x00]
// DIS: esp.ld.qacc.l.h.128.ip a0, 48
esp.ld.qacc.l.l.128.ip a0, 48
// ENC: encoding: [0x1f,0x06,0x11,0x00]
// DIS: esp.ld.qacc.l.l.128.ip a0, 48
esp.ld.qacc.h.l.128.ip a0, 48
// ENC: encoding: [0x1f,0x06,0x11,0x08]
// DIS: esp.ld.qacc.h.l.128.ip a0, 48
esp.ld.qacc.h.h.128.ip a0, 48
// ENC: encoding: [0x1f,0x06,0x01,0x08]
// DIS: esp.ld.qacc.h.h.128.ip a0, 48
esp.st.qacc.l.h.128.ip a0, 48
// ENC: encoding: [0x1f,0x06,0x01,0x10]
// DIS: esp.st.qacc.l.h.128.ip a0, 48
esp.st.qacc.h.h.128.ip a0, 48
// ENC: encoding: [0x1f,0x06,0x01,0x18]
// DIS: esp.st.qacc.h.h.128.ip a0, 48
esp.zero.qacc
// ENC: encoding: [0x1b,0x02,0x00,0x00]
// DIS: esp.zero.qacc
esp.zero.xacc
// ENC: encoding: [0x1b,0x00,0x00,0x00]
// DIS: esp.zero.xacc
esp.ld.128.usar.ip q0, s0, 48
// ENC: encoding: [0x1f,0x03,0xa0,0x03]
// DIS: esp.ld.128.usar.ip q0, s0, 48
esp.ld.128.usar.xp q0, s0, s1
// ENC: encoding: [0x1b,0x60,0x10,0x40]
// DIS: esp.ld.128.usar.xp q0, s0, s1
