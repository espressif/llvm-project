; With -riscv-esp32-p4-mem-intrin / -riscv-esp32-p4-memmove enabled in the -O2
; pipeline, CPUs without PIE (and esp32p4 without +espv-lowering) must not get
; PIE intrinsics: the backend cannot split or select them and used to abort
; with "Do not know how to split the result of this operator".
; RUN: opt -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32c3 \
; RUN:   -riscv-esp32-p4-mem-intrin=true -riscv-esp32-p4-memmove=true -S %s \
; RUN:   | llc -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32c3 -o - \
; RUN:   | FileCheck %s
; RUN: opt -O2 -mtriple=riscv32-esp-unknown-elf -mattr=+m,+a,+c \
; RUN:   -riscv-esp32-p4-mem-intrin=true -riscv-esp32-p4-memmove=true -S %s \
; RUN:   | llc -O2 -mtriple=riscv32-esp-unknown-elf -mattr=+m,+a,+c -o - \
; RUN:   | FileCheck %s
; RUN: opt -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 \
; RUN:   -riscv-esp32-p4-mem-intrin=true -riscv-esp32-p4-memmove=true -S %s \
; RUN:   | llc -O2 -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -o - \
; RUN:   | FileCheck %s

; CHECK-LABEL: copy64:
; CHECK-NOT:     esp.v
; CHECK:         {{(call|tail)}} memcpy
define void @copy64(ptr align 16 %d, ptr align 16 %s) {
  call void @llvm.memcpy.p0.p0.i32(ptr align 16 %d, ptr align 16 %s, i32 64, i1 false)
  ret void
}

; CHECK-LABEL: move64:
; CHECK-NOT:     esp.v
; CHECK:         {{(call|tail)}} memmove
define void @move64(ptr align 16 %d, ptr align 16 %s) {
  call void @llvm.memmove.p0.p0.i32(ptr align 16 %d, ptr align 16 %s, i32 64, i1 false)
  ret void
}

declare void @llvm.memcpy.p0.p0.i32(ptr, ptr, i32, i1)
declare void @llvm.memmove.p0.p0.i32(ptr, ptr, i32, i1)
