; RUN: llc --filetype=obj --mtriple=xtensa %s -o %t.o
; RUN: llvm-readobj -r %t.o | FileCheck %s

declare void @external_func()

define void @test_call() {
entry:
  call void @external_func()
  ret void
}

; CHECK:      Relocations [
; CHECK:        Section ({{[0-9]+}}) .rela.text {
; CHECK-DAG:      0x{{[0-9A-Fa-f]+}} R_XTENSA_SLOT0_OP .literal 0x0
; CHECK-DAG:      0x{{[0-9A-Fa-f]+}} R_XTENSA_ASM_EXPAND external_func 0x0
; CHECK:        }
; CHECK:      ]
