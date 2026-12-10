# RUN: llvm-mc -triple=xtensa -mcpu=esp32 -filetype=obj %s -o %t.o 2>%t.err
# RUN: llvm-readobj -h %t.o | FileCheck %s
# RUN: llvm-readelf -S -s %t.o | FileCheck --check-prefix=OBJ %s
# RUN: FileCheck --check-prefix=WARN %s < %t.err

## GAS emits .begin/.end schedule and no-schedule hints in newlib/picolibc
## Xtensa assembly; they carry no semantics and must be accepted.
## absolute-literals is warn-and-ignore: ESP cores are configured without
## absolute-literal (.lit4) support, matching GAS behavior on such cores.

	.text
	.begin schedule
	.align 4
	.global f
f:
	ret
	.end schedule
	.begin no-schedule
	.global g
g:
	ret
	.end no-schedule
	.begin no-transform
	.global h
h:
	ret
	.end no-transform
	.begin no-absolute-literals
	.global k
k:
	ret
	.end no-absolute-literals
	.begin absolute-literals
# WARN: [[#@LINE-1]]:9: warning: Xtensa absolute literals option not supported; ignored
	.global m
m:
	ret
	.end absolute-literals

# CHECK: Machine: EM_XTENSA

## The directives themselves emit nothing: .text holds just the five 3-byte
## RETs, there is no literal section, and the only symbols are the labels.
# OBJ-NOT:  literal
# OBJ:      .text PROGBITS 00000000 {{[0-9a-f]+}} 00000f
# OBJ-NOT:  literal
# OBJ:      Symbol table '.symtab' contains 6 entries:
# OBJ:      NOTYPE GLOBAL DEFAULT {{[0-9]+}} f
# OBJ-NEXT: NOTYPE GLOBAL DEFAULT {{[0-9]+}} g
# OBJ-NEXT: NOTYPE GLOBAL DEFAULT {{[0-9]+}} h
# OBJ-NEXT: NOTYPE GLOBAL DEFAULT {{[0-9]+}} k
# OBJ-NEXT: NOTYPE GLOBAL DEFAULT {{[0-9]+}} m
