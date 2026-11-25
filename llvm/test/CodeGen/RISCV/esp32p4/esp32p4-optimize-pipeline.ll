; RUN: opt -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -O2 \
; RUN:   -enable-esp32-p4-optimize=true -debug-pass-manager -disable-output < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ON
; RUN: opt -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -O2 \
; RUN:   -enable-esp32-p4-optimize=false -debug-pass-manager -disable-output < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=OFF
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -O2 \
; RUN:   -enable-esp32-p4-optimize=true < %s \
; RUN:   | FileCheck %s --check-prefix=FORCE_IR
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -O2 \
; RUN:   -enable-esp32-p4-optimize=false < %s \
; RUN:   | FileCheck %s --check-prefix=OFF_IR
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 \
; RUN:   -passes=riscv-split-loop-by-length -riscv-split-loop-by-length=true < %s \
; RUN:   | FileCheck %s --check-prefix=CLOPT_IR

; Verify that -enable-esp32-p4-optimize schedules and executes the loop passes
; via constructor ForceEnable=true without mutating global cl::opt flags, and
; that the standalone cl::opt path still transforms the loop.

; ON: Running pass: RISCVSplitLoopByLengthPass
; ON: Running pass: RISCVCustomLICMPass
; ON: Running pass: RISCVLoopUnrollAndRemainderPass

; OFF-NOT: Running pass: RISCVSplitLoopByLengthPass
; OFF-NOT: Running pass: RISCVCustomLICMPass
; OFF-NOT: Running pass: RISCVLoopUnrollAndRemainderPass

; FORCE_IR-LABEL: define dso_local noundef i32 @dsps_dotprod_f32_ansi(
; FORCE_IR: for.body.clone:

; OFF_IR-LABEL: define dso_local noundef i32 @dsps_dotprod_f32_ansi(
; OFF_IR-NOT: for.body.clone:

; CLOPT_IR-LABEL: define dso_local noundef i32 @dsps_dotprod_f32_ansi(
; CLOPT_IR: for.body.clone:

define dso_local noundef i32 @dsps_dotprod_f32_ansi(ptr nocapture noundef readonly %src1, ptr nocapture noundef readonly %src2, ptr nocapture noundef writeonly %dest, i32 noundef %len) local_unnamed_addr {
entry:
  %cmp6 = icmp sgt i32 %len, 0
  br i1 %cmp6, label %for.body, label %for.cond.cleanup

for.cond.cleanup:
  %acc.0.lcssa = phi float [ 0.000000e+00, %entry ], [ %2, %for.body ]
  store float %acc.0.lcssa, ptr %dest, align 4
  ret i32 0

for.body:
  %i.08 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %acc.07 = phi float [ %2, %for.body ], [ 0.000000e+00, %entry ]
  %arrayidx = getelementptr inbounds float, ptr %src1, i32 %i.08
  %0 = load float, ptr %arrayidx, align 4
  %arrayidx1 = getelementptr inbounds float, ptr %src2, i32 %i.08
  %1 = load float, ptr %arrayidx1, align 4
  %2 = tail call float @llvm.fmuladd.f32(float %0, float %1, float %acc.07)
  %inc = add nuw nsw i32 %i.08, 1
  %exitcond.not = icmp eq i32 %inc, %len
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}
