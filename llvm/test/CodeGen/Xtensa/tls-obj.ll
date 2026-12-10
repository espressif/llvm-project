; RUN: llc -mtriple=xtensa -mcpu=esp32 -filetype=obj %s -o %t.o
; RUN: llvm-readobj -r --symbols %t.o | FileCheck %s

;; TLS references must produce R_XTENSA_TLS_TPOFF against the plain symbol
;; (not a plain R_XTENSA_32 against an undefined symbol with '@TPOFF' baked
;; into its name), and the undefined referenced symbol must be typed STT_TLS,
;; matching GAS; GNU ld hard-errors when a TLS definition meets an untyped
;; reference.

@errno = external thread_local(localexec) global i32

define ptr @read_errno() {
  ret ptr @errno
}

; CHECK: Relocations [
; CHECK: R_XTENSA_TLS_TPOFF errno
; CHECK-NOT: @TPOFF
; CHECK: Symbols [
; CHECK: Name: errno
; CHECK: Type: TLS
