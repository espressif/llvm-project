# RUN: llvm-mc -triple=xtensa -mcpu=esp32 %s -o - | FileCheck %s
# RUN: not llvm-mc -triple=xtensa -mcpu=esp32 --defsym ERR=1 %s -o /dev/null 2>&1 \
# RUN:   | FileCheck --check-prefix=ERR %s

## GAS treats rewriting an instruction into a different one as an assembler
## transformation: MOVI into a literal + L32R, ADDI into ADDMI + ADDI, SRLI
## into EXTUI and SLLI by 0 into OR. Inside a .begin no-transform region these
## must be rejected, and a nested .begin transform region re-enables them.
## Operands that encode directly need no transformation and stay legal
## everywhere.

	.text
	.align	4
	.global	f
f:
# CHECK-LABEL: f
	## Out-of-range MOVI outside any region expands to l32r.
	movi	a2, 100000
# CHECK: l32r a2, .Ltmp0
	addi	a2, a3, 1000
# CHECK: addmi a2, a3, 1024
# CHECK-NEXT: addi a2, a2, -24
	srli	a2, a3, 20
# CHECK: extui a2, a3, 20, 12
	slli	a2, a3, 0
# CHECK: or a2, a3, a3
	.begin	no-transform
	## In-range MOVI encodes directly; no transformation involved.
	movi	a3, 42
# CHECK: movi a3, 42
	addi	a3, a4, 100
# CHECK: addi a3, a4, 100
	srli	a3, a4, 4
# CHECK: srli a3, a4, 4
	slli	a3, a4, 4
# CHECK: slli a3, a4, 4
	.begin	transform
	## Innermost region wins: expansion is legal again.
	movi	a4, 100000
# CHECK: l32r a4, .Ltmp1
	addi	a4, a5, 1000
# CHECK: addmi a4, a5, 1024
# CHECK-NEXT: addi a4, a4, -24
	srli	a4, a5, 20
# CHECK: extui a4, a5, 20, 12
	slli	a4, a5, 0
# CHECK: or a4, a5, a5
	.end	transform
	.end	no-transform
	ret

.ifdef ERR
	.global	g
g:
	.begin	no-transform
	movi	a2, 100000
# ERR: [[#@LINE-1]]:2: error: out-of-range immediate needs expansion to l32r, which is disabled inside a no-transform region
	.end	no-transform
	.begin	no-transform
	movi	a3, some_symbol
# ERR: [[#@LINE-1]]:2: error: symbolic immediate needs expansion to l32r, which is disabled inside a no-transform region
	.end	no-transform
	.begin	no-transform
	addi	a2, a3, 1000
# ERR: [[#@LINE-1]]:2: error: out-of-range immediate needs expansion to addmi and addi, which is disabled inside a no-transform region
	srli	a2, a3, 20
# ERR: [[#@LINE-1]]:2: error: shift amount needs expansion to extui, which is disabled inside a no-transform region
	slli	a2, a3, 0
# ERR: [[#@LINE-1]]:2: error: zero shift amount needs expansion to or, which is disabled inside a no-transform region
	.end	no-transform
	ret
.endif
