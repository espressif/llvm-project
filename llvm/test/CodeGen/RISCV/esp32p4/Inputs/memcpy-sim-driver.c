// Negative-control driver for the ESP32-P4 memcpy host model (model.c).
//
// Each scenario prints "<name>: ok" or "<name>: abort <why>". The .test file
// pins the exact sequence so the model cannot silently start accepting
// misaligned PIE accesses or overreads.
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

void c_vld128(const void *, uint8_t *);
void c_vst128(const uint8_t *, void *);
void c_vld64(const void *, uint8_t *);
void c_vst64(const uint8_t *, void *);
void c_ld_usar(const void *, uint8_t *, uint32_t *);
void c_srcq(uint32_t, const uint8_t *, const uint8_t *, uint8_t *);

// Defined here (the model only declares them extern) so a fault in the model
// lands in this driver's sigsetjmp instead of killing the process.
sigjmp_buf *g_jmp;
const char *g_what = "";

static sigjmp_buf jb;

static void on_fault(int sig) {
  (void)sig;
  g_what = "guard page fault";
  siglongjmp(jb, 3);
}

// Fail the current scenario with a reason, reusing the model's longjmp target.
static void fail(const char *why) {
  g_what = why;
  siglongjmp(*g_jmp, 9);
}

static void scenario(const char *name, void (*fn)(void)) {
  printf("%s: ", name);
  fflush(stdout);
  g_what = "";
  if (sigsetjmp(jb, 1) == 0) {
    fn();
    printf("ok\n");
  } else {
    printf("abort %s\n", g_what);
  }
}

static uint8_t buf[64] __attribute__((aligned(16)));
static uint8_t vec[16] __attribute__((aligned(16)));
static uint8_t qy[16] __attribute__((aligned(16)));
static uint8_t qw[16] __attribute__((aligned(16)));

// Buffer whose last `n` bytes butt against a PROT_NONE page, so reading past
// the end faults instead of returning silently. `mprotect` needs a page-aligned
// address, so the whole data page is writable and the buffer sits at its end.
static uint8_t *guarded(size_t n) {
  size_t pg = 4096;
  if (n > pg) {
    fprintf(stderr, "guarded(%zu): request larger than one page\n", n);
    return 0;
  }
  uint8_t *b = mmap(0, 2 * pg, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (b == MAP_FAILED) {
    perror("mmap");
    return 0;
  }
  if (mprotect(b + pg, pg, PROT_NONE) != 0 || mprotect(b, pg, PROT_READ | PROT_WRITE) != 0) {
    perror("mprotect");
    return 0;
  }
  return b + pg - n;
}

static void init(void) {
  for (int i = 0; i < 64; ++i)
    buf[i] = (uint8_t)(i * 7 + 1);
  for (int i = 0; i < 16; ++i) {
    vec[i] = (uint8_t)(200 + i);
    qy[i] = (uint8_t)i;
    qw[i] = (uint8_t)(100 + i);
  }
}

static void vld128_aligned(void) {
  memset(vec, 0, 16);
  c_vld128(buf, vec);
  if (memcmp(vec, buf, 16))
    fail("wrong data");
}

static void vst128_aligned(void) {
  memset(buf, 0, 16);
  c_vst128(vec, buf);
  if (memcmp(buf, vec, 16))
    fail("wrong data");
}

static void vld128_misaligned(void) { c_vld128(buf + 1, vec); }

static void vld64_misaligned(void) { c_vld64(buf + 4, vec); }

static void vst64_misaligned(void) { c_vst64(vec, buf + 2); }

// qz = {qy[8*sar-1:0], qw[127:8*sar]}
static void srcq_sar4(void) {
  memset(vec, 0, 16);
  c_srcq(4, qy, qw, vec);
  for (int i = 0; i < 12; ++i)
    if (vec[i] != qw[4 + i])
      fail("wrong data");
  for (int i = 12; i < 16; ++i)
    if (vec[i] != qy[i - 12])
      fail("wrong data");
}

static void ld_usar_aligned(void) {
  uint32_t sar = 99;
  memset(vec, 0, 16);
  c_ld_usar(buf, vec, &sar);
  if (sar != 0 || memcmp(vec, buf, 16))
    fail("wrong data");
}

static void ld_usar_misaligned(void) {
  uint32_t sar = 99;
  c_ld_usar(buf + 5, vec, &sar);
}

// Aligned access right before a guard page: the model must stay inside.
static void vld128_overread(void) {
  uint8_t *p = guarded(16);
  if (!p)
    fail("mmap failed");
  memset(p, 0x11, 16);
  c_vld128(p, vec);
  if (vec[0] != 0x11)
    fail("wrong data");
  memset(p, 0x22, 16);
  c_vst128(vec, p);
  if (memcmp(p, vec, 16))
    fail("wrong data");
}

int main(void) {
  struct sigaction sa = {0};
  sa.sa_handler = on_fault;
  sigaction(SIGSEGV, &sa, 0);
  sigaction(SIGBUS, &sa, 0);
  g_jmp = &jb;
  init();

  scenario("vld128 aligned", vld128_aligned);
  scenario("vst128 aligned", vst128_aligned);
  scenario("vld128 misaligned", vld128_misaligned);
  scenario("vld64 misaligned", vld64_misaligned);
  scenario("vst64 misaligned", vst64_misaligned);
  scenario("srcq sar=4", srcq_sar4);
  scenario("ld.usar aligned", ld_usar_aligned);
  scenario("ld.usar misaligned", ld_usar_misaligned);
  scenario("vld128 guarded", vld128_overread);
  return 0;
}
