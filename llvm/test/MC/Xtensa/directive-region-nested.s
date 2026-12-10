# RUN: llvm-mc -triple=xtensa -mcpu=esp32 -filetype=obj %s -o %t.o
# RUN: llvm-objdump -s %t.o | FileCheck %s

## Ending a literal_prefix region restores the prefix of the nearest enclosing
## literal_prefix region, or the default literal section if there is none.
## Other regions (schedule here) may sit on the region stack in between and
## must neither be mistaken for a prefix nor change it.

	.text
	.begin	schedule
	.begin	literal_prefix .inner
	movi	a2, 0x11111111
	.end	literal_prefix
	## No literal_prefix region is open any more: default section.
	movi	a2, 0x22222222
	.end	schedule
	movi	a2, 0x33333333

	.begin	literal_prefix .outer
	.begin	literal_prefix .nested
	movi	a2, 0x44444444
	.end	literal_prefix
	## Back to the enclosing region's prefix, not ".nested".
	movi	a2, 0x55555555
	.begin	schedule
	movi	a2, 0x66666666
	.end	schedule
	## Ending a non-prefix region leaves the prefix alone.
	movi	a2, 0x77777777
	.end	literal_prefix
	movi	a2, 0x88888888

# CHECK:      Contents of section .inner.literal:
# CHECK-NEXT:  0000 11111111
# CHECK:      Contents of section .literal:
# CHECK-NEXT:  0000 22222222 33333333 88888888
# CHECK:      Contents of section .nested.literal:
# CHECK-NEXT:  0000 44444444
# CHECK:      Contents of section .outer.literal:
# CHECK-NEXT:  0000 55555555 66666666 77777777
