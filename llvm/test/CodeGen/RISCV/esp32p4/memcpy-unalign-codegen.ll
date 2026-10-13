; Code generated for memcpy with a misaligned source and/or destination on
; PIE 2.2 (esp32p4) and PIE 2.1 (esp32p4eco4):
; only aligned PIE accesses, so the result does not depend on CFG.mis_st and
; CFG.mis_ld. Run-time behaviour is covered by llvm/utils/esp32p4-memcpy-sim.
; esp.ld.128.usar, whose result depends on CFG.mis_ld rounding the address
; down, is never used. (The aligned-source tail may use 64-bit PIE accesses:
; its pointers are 16-byte aligned.) The P21/P22 checks prove the subtarget
; under test selected the helper's opcodes.
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -mattr=+espv-lowering \
; RUN:   -passes='default<O2>' -riscv-esp32-p4-mem-intrin=true < %s \
; RUN:   | llc -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -mattr=+espv-lowering \
; RUN:   -verify-machineinstrs --asm-show-inst -o - \
; RUN:   | FileCheck %s --check-prefixes=CHECK,P22 \
; RUN:   --implicit-check-not=esp.ld.128.usar
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4eco4 -mattr=+espv-lowering \
; RUN:   -passes='default<O2>' -riscv-esp32-p4-mem-intrin=true < %s \
; RUN:   | llc -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4eco4 -mattr=+espv-lowering \
; RUN:   -verify-machineinstrs --asm-show-inst -o - \
; RUN:   | FileCheck %s --check-prefixes=CHECK,P21 \
; RUN:   --implicit-check-not=esp.ld.128.usar \
; RUN:   --implicit-check-not=_2P2
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -mattr=+espv-lowering \
; RUN:   -passes='default<O2>' -riscv-esp32-p4-mem-intrin=true < %s \
; RUN:   | llc -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -mattr=+espv-lowering \
; RUN:   -filetype=obj -o /dev/null
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4eco4 -mattr=+espv-lowering \
; RUN:   -passes='default<O2>' -riscv-esp32-p4-mem-intrin=true < %s \
; RUN:   | llc -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4eco4 -mattr=+espv-lowering \
; RUN:   -filetype=obj -o /dev/null

target datalayout = "e-m:e-p:32:32-i64:64-n32-S128"
target triple = "riscv32-esp-unknown-elf"

declare void @llvm.memcpy.p0.p0.i32(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i32, i1 immarg)

; CHECK-LABEL: copy_unaligned:
; CHECK:         call esp32p4MemCpyUnalignDst1
define void @copy_unaligned(ptr %d, ptr %s) {
  call void @llvm.memcpy.p0.p0.i32(ptr align 1 %d, ptr align 1 %s, i32 100, i1 false)
  ret void
}

; The helper: scalar head (bytes), then either aligned vld/vst or
; SAR_BYTES + aligned vld + src.q, then a scalar tail.
; CHECK-LABEL: esp32p4MemCpyUnalignDst1:
; CHECK:         call memcpy
; CHECK:         andi {{.*}}, 15
; CHECK:         lbu
; CHECK:         sb
; CHECK:         # %src.shifted
; CHECK:         esp.vld.128.ip
; CHECK:         esp.vld.128.ip
; CHECK:         esp.movx.w.sar.bytes
; CHECK:         esp.src.q.ld.ip
; P22-SAME:      ESP_SRC_Q_LD_IP_2P2{{$}}
; P21-SAME:      ESP_SRC_Q_LD_IP{{$}}
; CHECK:         esp.vst.128.ip
; CHECK:         esp.src.q
; CHECK:         esp.vst.128.ip
