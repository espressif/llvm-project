#!/usr/bin/env python3
"""Run every expanded memcpy of an ESP32-P4 alignment/size matrix on the host.

Usage: run_sim.py <llvm-bin-dir> [extra clang flags]
Env:   LLVM_BIN=<dir>    used when <llvm-bin-dir> is omitted
       MODEL_CFG=<0-3>   emulate CFG (bit0 mis_st, bit1 mis_ld); default strict
       MODEL_MUTATE=srcq|overread   break the model on purpose (self-test)
       SIM_OUT=<dir>     keep generated files there
Needs the x86 target in clang/llc, a host gcc and a POSIX system.

The riscv.esp.* intrinsics are replaced by a software model that aborts on any
misaligned PIE access (see model.c); source and destination live in mmap
regions with PROT_NONE guard pages placed so that a read past the last source
block, or a write outside the destination, faults.
"""

import os, re, subprocess, sys, textwrap

BIN = os.environ.get("LLVM_BIN", "")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SIM_OUT") or __import__("tempfile").mkdtemp(
    prefix="esp32p4-memcpy-sim-"
)
P4 = (
    "--target=riscv32-esp-elf -mcpu=esp32p4 -mabi=ilp32f -O2 "
    "-mllvm -riscv-esp32-p4-mem-intrin -Xclang -target-feature -Xclang +espv-lowering"
).split()
EXTRA = sys.argv[2:] if len(sys.argv) > 2 else []
BIN = sys.argv[1] if len(sys.argv) > 1 else BIN
if not BIN:
    sys.exit("usage: run_sim.py <llvm-bin-dir> [extra clang flags] (or set LLVM_BIN)")
ALIGNS = [16, 8, 4, 2, 1]
CONST = list(range(0, 140)) + [
    143,
    144,
    145,
    159,
    160,
    161,
    175,
    176,
    177,
    255,
    256,
    520,
    528,
    600,
    1023,
    1024,
    1032,
    1040,
    2056,
    4104,
    4112,
    20000,
    20008,
]
VAR = list(range(0, 300)) + [
    383,
    384,
    385,
    511,
    512,
    513,
    515,
    527,
    528,
    529,
    1023,
    1024,
    1025,
    1039,
    1040,
    1041,
    2049,
    4100,
    4111,
]

cases = []  # (name, da, sa, n or None)
src = []
for da in ALIGNS:
    for sa in ALIGNS:
        for n in CONST:
            name = f"c_d{da}_s{sa}_{n}"
            cases.append((name, da, sa, n))
            src.append(
                f"void {name}(char*d,const char*s){{__builtin_memcpy("
                f"__builtin_assume_aligned(d,{da}),__builtin_assume_aligned(s,{sa}),{n});}}"
            )
        name = f"v_d{da}_s{sa}"
        cases.append((name, da, sa, None))
        src.append(
            f"void {name}(char*d,const char*s,__SIZE_TYPE__ n){{__builtin_memcpy("
            f"__builtin_assume_aligned(d,{da}),__builtin_assume_aligned(s,{sa}),n);}}"
        )
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/cases.c", "w").write("\n".join(src) + "\n")


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.stderr.write(" ".join(cmd) + "\n" + r.stderr[-3000:])
        sys.exit(2)
    return r


run(
    [f"{BIN}/clang"]
    + P4
    + EXTRA
    + ["-S", "-emit-llvm", f"{OUT}/cases.c", "-o", f"{OUT}/cases.ll"]
)
ir = open(f"{OUT}/cases.ll").read()
ir = re.sub(
    r"^target datalayout = .*$",
    'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"',
    ir,
    flags=re.M,
)
ir = re.sub(
    r"^target triple = .*$",
    'target triple = "x86_64-unknown-linux-gnu"',
    ir,
    flags=re.M,
)
ir = re.sub(r'"(target-cpu|target-features|tune-cpu)"="[^"]*"', "", ir)
ir = re.sub(
    r'"(min-legal-vector-width|stack-protector-buffer-size|no-trapping-math)"="[^"]*"',
    "",
    ir,
)
ir = re.sub(r"^!llvm.module.flags = .*$", "", ir, flags=re.M)
used = set(re.findall(r"@llvm\.riscv\.esp\.[A-Za-z0-9_.]+", ir))
ir = ir.replace("@llvm.riscv.esp.", "@model.")
open(f"{OUT}/cases_x86.ll", "w").write(ir)
print(
    "intrinsics used:",
    ", ".join(sorted(u.replace("@llvm.riscv.esp.", "") for u in used)),
)

# Driver
tab = []
for name, da, sa, n in cases:
    tab.append(f'  {{"{name}", {da}, {sa}, {-1 if n is None else n}, (void*){name}}},')
driver = (
    textwrap.dedent(r"""
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
""")
    + "\n".join(f"void {n}();" for n, _, _, _ in cases)
    + textwrap.dedent(r"""
typedef struct { const char *name; int da, sa; long n; void *fn; } Case;
static const Case cases[] = {
""")
    + "\n".join(tab)
    + textwrap.dedent(r"""
};
sigjmp_buf *g_jmp; const char *g_what = "";
static sigjmp_buf jb;
static void on_segv(int sig) { g_what = "access fault (guard page)"; siglongjmp(jb, 3); }
#define PG 4096
static const long var_sizes[] = {VARSIZES};
typedef struct { uint8_t *base; size_t len; uint8_t *data; } Reg;
// Region whose usable pages end at a guard page. Returns pointer p with
// (p % 16 == off), the last byte of [p, p+n) in the last 16-byte block.
static uint8_t *place(Reg *r, long n, int off, int front) {
  size_t body = ((size_t)n + 64 + 64 + 16 + PG - 1) / PG * PG;
  r->len = body + 2 * PG;
  r->base = mmap(0, r->len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (r->base == MAP_FAILED) { perror("mmap"); exit(3); }
  mprotect(r->base + PG, body, PROT_READ | PROT_WRITE);
  uint8_t *end = r->base + PG + body;                  /* guard page starts here */
  long k = (((-(off + n)) % 16) + 16) % 16;            /* p+n lands in last block */
  uint8_t *p = end - n - k;
  (void)front;
  if (((uintptr_t)p & 15) != (uintptr_t)off) { fprintf(stderr, "bad place\n"); exit(3); }
  r->data = p;
  return p;
}
static void unplace(Reg *r) { munmap(r->base, r->len); }
static int run_one(const Case *c, int doff, int soff, long n) {
  Reg rs, rd;
  uint8_t *s = place(&rs, n, soff, 0), *d = place(&rd, n, doff, 1);
  for (long i = 0; i < n; ++i) s[i] = (uint8_t)(i * 7 + 13 + soff);
  uint8_t *dl = d - 64; uint8_t *dh = d + n;
  long after = (long)(rd.base + PG + ((n + 64 + 64 + 16 + PG - 1) / PG * PG) - dh);
  if (after > 64) after = 64;
  memset(dl, 0x5A, 64); memset(d, 0xAA, n); memset(dh, 0x5A, after);
  // make the source read-only: any store to it faults
  uintptr_t sp = (uintptr_t)s & ~(uintptr_t)(PG - 1);
  mprotect((void*)sp, (size_t)((s + n + PG - 1 - (uint8_t*)sp)) / PG * PG, PROT_READ);
  int rc = 0;
  struct sigaction sa = {0}; sa.sa_handler = on_segv; sigaction(SIGSEGV, &sa, 0);
  g_jmp = &jb;
  if (sigsetjmp(jb, 1) == 0) {
    if (c->n >= 0) ((void(*)(char*, const char*))c->fn)((char*)d, (const char*)s);
    else ((void(*)(char*, const char*, size_t))c->fn)((char*)d, (const char*)s, (size_t)n);
  } else rc = 1;
  if (!rc) {
    if (memcmp(d, s, n)) { g_what = "wrong data"; rc = 1; }
    else {
      for (int i = 0; i < 64; ++i) if (dl[i] != 0x5A) { g_what = "wrote before destination"; rc = 1; break; }
      for (int i = 0; i < after; ++i) if (dh[i] != 0x5A) { g_what = "wrote after destination"; rc = 1; break; }
    }
  }
  mprotect((void*)sp, (size_t)((s + n + PG - 1 - (uint8_t*)sp)) / PG * PG, PROT_READ | PROT_WRITE);
  unplace(&rs); unplace(&rd);
  return rc;
}
int main(int argc, char **argv) {
  int nc = (int)(sizeof cases / sizeof cases[0]), bad = 0;
  for (int i = 0; i < nc; ++i) {
    const Case *c = &cases[i];
    int dn = 16 / (c->da >= 16 ? 16 : c->da), sn = 16 / (c->sa >= 16 ? 16 : c->sa);
    long nsz = c->n >= 0 ? 1 : (long)(sizeof var_sizes / sizeof var_sizes[0]);
    int failed = 0, runs = 0; const char *why = ""; long fn_ = 0; int fd = 0, fs = 0;
    for (long z = 0; z < nsz && !failed; ++z) {
      long n = c->n >= 0 ? c->n : var_sizes[z];
      for (int a = 0; a < dn && !failed; ++a) for (int b = 0; b < sn && !failed; ++b) {
        int doff = c->da >= 16 ? 0 : a * c->da, soff = c->sa >= 16 ? 0 : b * c->sa;
        ++runs;
        if (run_one(c, doff, soff, n)) { failed = 1; why = g_what; fn_ = n; fd = doff; fs = soff; }
      }
    }
    if (failed) { ++bad; printf("FAIL %-18s n=%ld dst%%16=%d src%%16=%d: %s\n", c->name, fn_, fd, fs, why); }
  }
  printf("%d/%d functions pass\n", nc - bad, nc);
  return bad != 0;
}
""").replace("VARSIZES", ",".join(map(str, VAR)))
)
open(f"{OUT}/driver.c", "w").write(driver)
run(
    [
        f"{BIN}/clang",
        "--target=x86_64-unknown-linux-gnu",
        "-O1",
        "-c",
        "-x",
        "ir",
        f"{OUT}/cases_x86.ll",
        "-o",
        f"{OUT}/cases.o",
    ]
)
run(
    [
        f"{BIN}/clang",
        "--target=x86_64-unknown-linux-gnu",
        "-O1",
        "-c",
        "-x",
        "ir",
        f"{HERE}/model.ll",
        "-o",
        f"{OUT}/model_ir.o",
    ]
)
run(
    [
        "gcc",
        "-O1",
        "-w",
        f"{OUT}/driver.c",
        f"{HERE}/model.c",
        f"{OUT}/cases.o",
        f"{OUT}/model_ir.o",
        "-o",
        f"{OUT}/sim",
    ]
)
r = subprocess.run([f"{OUT}/sim"], capture_output=True, text=True)
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr)
sys.exit(r.returncode)
