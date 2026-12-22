; UTC_EXEMPT: focused checks on helper attribute matching for aligned and misaligned helpers.
; Verify that memcpy helpers are only reused when target attributes match:
; callers with different target-features get distinct helpers with matching
; attributes, while callers with identical target-features reuse the same one.
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -passes=riscv-esp32-p4-mem-intrin \
; RUN:   -riscv-esp32-p4-mem-intrin=true < %s | FileCheck %s --check-prefix=HELPERS
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -passes="function(riscv-esp32-p4-mem-intrin),always-inline" \
; RUN:   -riscv-esp32-p4-mem-intrin=true < %s | FileCheck %s --check-prefix=HELPERS

target datalayout = "e-m:e-p:32:32-i64:64-n32-S128"
target triple = "riscv32-esp-unknown-elf"

; Aligned out-of-line helpers: caller_v2p1 (#0) and caller_v2p2_a (#1) get
; separate helpers; caller_v2p2_b (#1) reuses caller_v2p2_a's helper.
define void @caller_v2p1(ptr align 16 %dst, ptr align 16 %src, i32 %n) #0 {
; HELPERS-LABEL: define void @caller_v2p1(
; HELPERS-NOT:     tail call
; HELPERS:         call void @esp32p4MemCpySrc16Dst16Var(ptr %dst, ptr %src, i32 %n)
  tail call void @llvm.memcpy.p0.p0.i32(ptr align 16 %dst, ptr align 16 %src, i32 %n, i1 false)
  ret void
}

define void @caller_v2p2_a(ptr align 16 %dst, ptr align 16 %src, i32 %n) #1 {
; HELPERS-LABEL: define void @caller_v2p2_a(
; HELPERS-NOT:     tail call
; HELPERS:         call void @esp32p4MemCpySrc16Dst16Var.1(ptr %dst, ptr %src, i32 %n)
  tail call void @llvm.memcpy.p0.p0.i32(ptr align 16 %dst, ptr align 16 %src, i32 %n, i1 false)
  ret void
}

define void @caller_v2p2_b(ptr align 16 %dst, ptr align 16 %src, i32 %n) #1 {
; HELPERS-LABEL: define void @caller_v2p2_b(
; HELPERS-NOT:     tail call
; HELPERS:         call void @esp32p4MemCpySrc16Dst16Var.1(ptr %dst, ptr %src, i32 %n)
  tail call void @llvm.memcpy.p0.p0.i32(ptr align 16 %dst, ptr align 16 %src, i32 %n, i1 false)
  ret void
}

; Caller alloca passed to helper must never get an unsound `tail` marker.
define void @caller_alloca(ptr align 16 %dst, i32 %n) #0 {
; HELPERS-LABEL: define void @caller_alloca(
; HELPERS-NOT:     tail call
; HELPERS:         call void @esp32p4MemCpySrc16Dst16Var(ptr %dst, ptr %buf, i32 %n)
  %buf = alloca [64 x i8], align 16
  call void @llvm.memcpy.p0.p0.i32(ptr align 16 %dst, ptr align 16 %buf, i32 %n, i1 false)
  ret void
}

; Misaligned out-of-line helpers: each caller gets a helper with its own
; target-features.
define void @unalign_v2p1(ptr align 8 %dst, ptr align 1 %src, i32 %n) #0 {
; HELPERS-LABEL: define void @unalign_v2p1(
; HELPERS:         call void @esp32p4MemCpyUnalignDst8(ptr %dst, ptr %src, i32 %n)
  call void @llvm.memcpy.p0.p0.i32(ptr align 8 %dst, ptr align 1 %src, i32 %n, i1 false)
  ret void
}

define void @unalign_v2p2(ptr align 8 %dst, ptr align 1 %src, i32 %n) #1 {
; HELPERS-LABEL: define void @unalign_v2p2(
; HELPERS:         call void @esp32p4MemCpyUnalignDst8.1(ptr %dst, ptr %src, i32 %n)
  call void @llvm.memcpy.p0.p0.i32(ptr align 8 %dst, ptr align 1 %src, i32 %n, i1 false)
  ret void
}

; HELPERS: define internal void @esp32p4MemCpySrc16Dst16Var(ptr %dst, ptr %src, i32 %size) #[[H0:[0-9]+]]
; HELPERS: define internal void @esp32p4MemCpySrc16Dst16From1To7Opt(ptr %dst, ptr %src, i32 %size) #[[H0]]
; HELPERS: define internal void @esp32p4MemCpySrc16Dst16Var.1(ptr %dst, ptr %src, i32 %size) #[[H1:[0-9]+]]
; HELPERS: define internal void @esp32p4MemCpySrc16Dst16From1To7Opt.2(ptr %dst, ptr %src, i32 %size) #[[H1]]
; HELPERS-NOT: define internal void @esp32p4MemCpySrc16Dst16Var.2
; HELPERS: define internal void @esp32p4MemCpyUnalignDst8(ptr %dst, ptr %src, i32 %size) #[[H0]]
; HELPERS: define internal void @esp32p4MemCpyUnalignDst8.1(ptr %dst, ptr %src, i32 %size) #[[H1]]
; HELPERS-NOT: define internal void @esp32p4MemCpyUnalignDst8.2
; HELPERS: attributes #[[H0]] = { noinline nounwind "target-features"="+xespv2p1,+espv-lowering" }
; HELPERS: attributes #[[H1]] = { noinline nounwind "target-features"="+xespv2p2,+espv-lowering" }

declare void @llvm.memcpy.p0.p0.i32(ptr, ptr, i32, i1)

attributes #0 = { "target-features"="+xespv2p1,+espv-lowering" }
attributes #1 = { "target-features"="+xespv2p2,+espv-lowering" }
