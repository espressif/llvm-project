# RUN: not llvm-mc -triple=xtensa -mcpu=esp32 %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:

## Malformed .begin/.end region directives are diagnosed. Each case leaves the
## region stack empty for the next one.

	.text

## .end with no region open.
	.end	schedule
# CHECK: [[#@LINE-1]]:7: error: .end of the region without .begin

## .end naming a different region than the innermost open one. The mismatched
## .end still closes that region.
	.begin	schedule
	.end	no-schedule
# CHECK: [[#@LINE-1]]:7: error: .end directive differs from .begin directive

	.begin	schedule
	.begin	no-transform
	.end	schedule
# CHECK: [[#@LINE-1]]:7: error: .end directive differs from .begin directive
	.end	no-transform
# CHECK: [[#@LINE-1]]:7: error: .end directive differs from .begin directive

## Missing or malformed region name.
	.begin
# CHECK: [[#@LINE-1]]:8: error: region option must be a symbol
	.begin	no-
# CHECK: [[#@LINE-1]]:9: error: region option must be a symbol
	.begin	1
# CHECK: [[#@LINE-1]]:9: error: region option must be a symbol
	.begin	schedule
	.end
# CHECK: [[#@LINE-1]]:6: error: region option must be a symbol
	.end	no-
# CHECK: [[#@LINE-1]]:7: error: region option must be a symbol
	.end	1
# CHECK: [[#@LINE-1]]:7: error: region option must be a symbol
	.end	schedule

## Well-formed name of a region that is not supported.
	.begin	foo
# CHECK: [[#@LINE-1]]:9: error: unsupported region directive
	.begin	no-foo
# CHECK: [[#@LINE-1]]:9: error: unsupported region directive

## literal_prefix needs a section name prefix.
	.begin	literal_prefix
# CHECK: [[#@LINE-1]]:23: error: expected literal section name
	.begin	literal_prefix 1
# CHECK: [[#@LINE-1]]:25: error: literal_prefix name must be a symbol

## Tokens after the region name are diagnosed instead of being assembled as a
## new statement. The directive still takes effect, so the regions pair up.
	.begin	schedule ret
# CHECK: [[#@LINE-1]]:18: error: expected newline
	.end	schedule ret
# CHECK: [[#@LINE-1]]:16: error: expected newline
	.begin	literal_prefix .foo ret
# CHECK: [[#@LINE-1]]:29: error: expected newline
	.end	literal_prefix ret
# CHECK: [[#@LINE-1]]:22: error: expected newline

## No region is left open at this point.
	.end	schedule
# CHECK: [[#@LINE-1]]:7: error: .end of the region without .begin
