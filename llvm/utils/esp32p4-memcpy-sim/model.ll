; IR shims that give the riscv.esp intrinsics host semantics (see model.c).
declare void @c_vld128(ptr, ptr)
declare void @c_vst128(ptr, ptr)
declare void @c_vld64(ptr, ptr)
declare void @c_vst64(ptr, ptr)
declare void @c_srcq(i32, ptr, ptr, ptr)
declare void @c_ld_usar(ptr, ptr, ptr)

define { <16 x i8>, ptr } @model.vld.128.ip(ptr %p, i32 %imm) {
  %b = alloca <16 x i8>, align 16
  call void @c_vld128(ptr %p, ptr %b)
  %v = load <16 x i8>, ptr %b, align 16
  %n = getelementptr i8, ptr %p, i32 %imm
  %r0 = insertvalue { <16 x i8>, ptr } poison, <16 x i8> %v, 0
  %r1 = insertvalue { <16 x i8>, ptr } %r0, ptr %n, 1
  ret { <16 x i8>, ptr } %r1
}
define ptr @model.vst.128.ip(<16 x i8> %v, ptr %p, i32 %imm) {
  %b = alloca <16 x i8>, align 16
  store <16 x i8> %v, ptr %b, align 16
  call void @c_vst128(ptr %b, ptr %p)
  %n = getelementptr i8, ptr %p, i32 %imm
  ret ptr %n
}
define { <8 x i8>, ptr } @model.vld.l.64.ip(ptr %p, i32 %imm) {
  %b = alloca <8 x i8>, align 8
  call void @c_vld64(ptr %p, ptr %b)
  %v = load <8 x i8>, ptr %b, align 8
  %n = getelementptr i8, ptr %p, i32 %imm
  %r0 = insertvalue { <8 x i8>, ptr } poison, <8 x i8> %v, 0
  %r1 = insertvalue { <8 x i8>, ptr } %r0, ptr %n, 1
  ret { <8 x i8>, ptr } %r1
}
define { <8 x i8>, ptr } @model.vld.h.64.ip(ptr %p, i32 %imm) {
  %r = call { <8 x i8>, ptr } @model.vld.l.64.ip(ptr %p, i32 %imm)
  ret { <8 x i8>, ptr } %r
}
define ptr @model.vst.l.64.ip(<8 x i8> %v, ptr %p, i32 %imm) {
  %b = alloca <8 x i8>, align 8
  store <8 x i8> %v, ptr %b, align 8
  call void @c_vst64(ptr %b, ptr %p)
  %n = getelementptr i8, ptr %p, i32 %imm
  ret ptr %n
}
define ptr @model.vst.h.64.ip(<8 x i8> %v, ptr %p, i32 %imm) {
  %r = call ptr @model.vst.l.64.ip(<8 x i8> %v, ptr %p, i32 %imm)
  ret ptr %r
}
define <16 x i8> @model.src.q(i32 %sar, <16 x i8> %qy, <16 x i8> %qw) {
  %by = alloca <16 x i8>, align 16
  %bw = alloca <16 x i8>, align 16
  %bo = alloca <16 x i8>, align 16
  store <16 x i8> %qy, ptr %by, align 16
  store <16 x i8> %qw, ptr %bw, align 16
  call void @c_srcq(i32 %sar, ptr %by, ptr %bw, ptr %bo)
  %o = load <16 x i8>, ptr %bo, align 16
  ret <16 x i8> %o
}
define { <16 x i8>, <16 x i8>, ptr } @model.src.q.ld.ip(i32 %sar, <16 x i8> %qy, <16 x i8> %qw, ptr %p, i32 %imm) {
  %sh = call <16 x i8> @model.src.q(i32 %sar, <16 x i8> %qy, <16 x i8> %qw)
  %ld = call { <16 x i8>, ptr } @model.vld.128.ip(ptr %p, i32 %imm)
  %lv = extractvalue { <16 x i8>, ptr } %ld, 0
  %np = extractvalue { <16 x i8>, ptr } %ld, 1
  %r0 = insertvalue { <16 x i8>, <16 x i8>, ptr } poison, <16 x i8> %sh, 0
  %r1 = insertvalue { <16 x i8>, <16 x i8>, ptr } %r0, <16 x i8> %lv, 1
  %r2 = insertvalue { <16 x i8>, <16 x i8>, ptr } %r1, ptr %np, 2
  ret { <16 x i8>, <16 x i8>, ptr } %r2
}
define i32 @model.movx.w.sar.bytes(i32 %x) {
  ret i32 %x
}

define { <16 x i8>, ptr, i32 } @model.ld.128.usar.ip(ptr %p, i32 %imm) {
  %b = alloca <16 x i8>, align 16
  %s = alloca i32, align 4
  call void @c_ld_usar(ptr %p, ptr %b, ptr %s)
  %v = load <16 x i8>, ptr %b, align 16
  %sar = load i32, ptr %s, align 4
  %n = getelementptr i8, ptr %p, i32 %imm
  %r0 = insertvalue { <16 x i8>, ptr, i32 } poison, <16 x i8> %v, 0
  %r1 = insertvalue { <16 x i8>, ptr, i32 } %r0, ptr %n, 1
  %r2 = insertvalue { <16 x i8>, ptr, i32 } %r1, i32 %sar, 2
  ret { <16 x i8>, ptr, i32 } %r2
}
