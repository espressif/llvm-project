// Host model of the ESP32-P4 PIE instructions the memcpy expansion uses.
// Every PIE access must be naturally aligned: that is what makes the expansion
// independent of CFG.mis_st / CFG.mis_ld, so a misaligned access is a failure.
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern sigjmp_buf *g_jmp;
extern const char *g_what;
static void fail(int code, const void *p) {
  g_what = code == 1 ? "misaligned 128-bit PIE access"
                     : "misaligned 64-bit PIE access";
  (void)p;
  siglongjmp(*g_jmp, code);
}
// MODEL_CFG unset: strict, any misaligned access is a failure. MODEL_CFG=n
// emulates CFG = n of the chip: bit 0 mis_st, bit 1 mis_ld.
static int cfg(void) {
  static int c = -2;
  if (c == -2)
    c = getenv("MODEL_CFG") ? atoi(getenv("MODEL_CFG")) : -1;
  return c;
}
static int mutate(const char *m) {
  const char *e = getenv("MODEL_MUTATE");
  return e && !strcmp(e, m);
}
static const void *ld_addr(const void *p, int al, int code) {
  if (!((uintptr_t)p & (al - 1)))
    return p;
  if (cfg() < 0)
    fail(code, p);
  return (cfg() & 2) ? p : (const void *)((uintptr_t)p & ~(uintptr_t)(al - 1));
}
static void *st_addr(void *p, int al, int code) {
  if (!((uintptr_t)p & (al - 1)))
    return p;
  if (cfg() < 0)
    fail(code, p);
  return (cfg() & 1) ? p : (void *)((uintptr_t)p & ~(uintptr_t)(al - 1));
}
void c_vld128(const void *p, uint8_t *out) {
  p = ld_addr(p, 16, 1);
  if (mutate("overread"))
    (void)*(volatile const uint8_t *)((const uint8_t *)p + 16);
  memcpy(out, p, 16);
}
void c_vst128(const uint8_t *v, void *p) { memcpy(st_addr(p, 16, 1), v, 16); }
void c_vld64(const void *p, uint8_t *out) { memcpy(out, ld_addr(p, 8, 2), 8); }
void c_vst64(const uint8_t *v, void *p) { memcpy(st_addr(p, 8, 2), v, 8); }
// ld.128.usar: SAR_BYTE = p[3:0]; load128 follows mis_ld.
void c_ld_usar(const void *p, uint8_t *out, uint32_t *sar) {
  *sar = (uintptr_t)p & 15;
  const void *a = (cfg() < 0) ? p : ld_addr(p, 16, 1);
  if (cfg() < 0 && ((uintptr_t)p & 15))
    a = (const void *)((uintptr_t)p & ~(uintptr_t)15);
  memcpy(out, a, 16);
}
// qz = {qy[8*sar-1:0], qw[127:8*sar]}
void c_srcq(uint32_t sar, const uint8_t *qy, const uint8_t *qw, uint8_t *out) {
  sar &= 15;
  if (mutate("srcq"))
    sar = (sar + 1) & 15;
  for (int i = 0; i < 16; ++i)
    out[i] = i + (int)sar < 16 ? qw[i + sar] : qy[i + sar - 16];
}
