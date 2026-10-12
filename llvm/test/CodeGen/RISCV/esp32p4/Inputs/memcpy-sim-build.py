#!/usr/bin/env python3
"""Build the ESP32-P4 memcpy host model self-test binary.

Usage: memcpy-sim-build.py <llc> <sim-src-dir> <output-binary>

The model (model.ll + model.c) gives the riscv.esp PIE intrinsics host
semantics, so the self-test has to be compiled for the host with the clang that
sits next to llc. llvm/test has no C-compiler substitution, hence this helper.
"""

import os
import subprocess
import sys

if len(sys.argv) != 4:
    sys.exit("usage: memcpy-sim-build.py <llc> <sim-src-dir> <output>")

llc, src_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
clang = os.path.join(os.path.dirname(os.path.abspath(llc)), "clang")
host = "--target=x86_64-unknown-linux-gnu"
driver = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memcpy-sim-driver.c")
model_ll = os.path.join(src_dir, "model.ll")
model_c = os.path.join(src_dir, "model.c")

for path in (clang, driver, model_ll, model_c):
    if not os.path.isfile(path):
        sys.exit(f"missing {path}")

steps = [
    [clang, host, "-O1", "-w", "-c", "-x", "ir", model_ll, "-o", out + ".ir.o"],
    [clang, host, "-O1", "-w", driver, model_c, out + ".ir.o", "-o", out],
]
for cmd in steps:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(" ".join(cmd) + "\n" + r.stdout + r.stderr)
        sys.exit(r.returncode)

os.chmod(out, 0o755)
