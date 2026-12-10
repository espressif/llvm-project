// RUN: %clang_cc1 -triple xtensa -O0 -emit-llvm %s -o - | FileCheck %s

// References and 'this' get the nonnull, dereferenceable and align parameter
// attributes, which are only valid on pointer-typed IR arguments, so these
// arguments must not be coerced to i32.

struct Big {
  int a[64];
  int first() const;
};

int ref_arg(const Big &b) { return b.a[0]; }
// CHECK: define dso_local noundef i32 @_Z7ref_argRK3Big(ptr noundef nonnull align 4 dereferenceable(256) %b)

int Big::first() const { return a[0]; }
// CHECK: define dso_local noundef i32 @_ZNK3Big5firstEv(ptr noundef nonnull align 4 dereferenceable(256) %this)

// Once the argument registers are used up, a reference is still passed as a
// plain pointer, in a stack slot. Passing it byval would apply its attributes
// to the stack slot instead of the pointee, and would give the slot the
// alignment of the pointee, which is not where GCC puts it.

struct alignas(16) Aligned {
  int a[8];
};

int ref_stack(int a, int b, int c, int d, int e, int f, const Big &g) {
  return g.a[0];
}
// CHECK: define dso_local noundef i32 @_Z9ref_stackiiiiiiRK3Big(i32 noundef %a, i32 noundef %b, i32 noundef %c, i32 noundef %d, i32 noundef %e, i32 noundef %f, ptr noundef nonnull align 4 dereferenceable(256) %g)

int ref_stack_aligned(int a, int b, int c, int d, int e, int f, int g,
                      Aligned &h) {
  return h.a[0];
}
// CHECK: define dso_local noundef i32 @_Z17ref_stack_alignediiiiiiiR7Aligned(i32 noundef %a, i32 noundef %b, i32 noundef %c, i32 noundef %d, i32 noundef %e, i32 noundef %f, ptr noundef byval(i32) align 4 %0, ptr noundef nonnull align 16 dereferenceable(32) %h)
