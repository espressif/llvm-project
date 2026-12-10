// RUN: %clang_cc1 -triple xtensa -O0 -emit-llvm %s -o - | FileCheck %s

#define	__malloc_like	__attribute__((__malloc__))
char *bufalloc () __malloc_like ;//__result_use_check;
extern void* malloc (unsigned size);

char *bufalloc ()
{
  char* buf = malloc(1024);

  return buf;
}

// CHECK: define dso_local noalias ptr @bufalloc() #0 {

struct S16 { int a[4]; } __attribute__ ((aligned (16)));

void callee_struct_a16b_1(struct S16 a) {}

// CHECK: define dso_local void @callee_struct_a16b_1(i128 %a.coerce)

void callee_struct_a16b_2(struct S16 a, int b) {}

// CHECK: define dso_local void @callee_struct_a16b_2(i128 %a.coerce, i32 noundef %b)

void callee_struct_a16b_3(int a, struct S16 b) {}

// CHECK: define dso_local void @callee_struct_a16b_3(i32 noundef %a, ptr noundef byval(%struct.S16) align 16 %b)

// Pointer arguments must keep their natural IR type. Coercing them to i32
// used to produce invalid IR: pointer attributes (nonnull, dereferenceable)
// were attached to i32-typed arguments.
int *passthrough_ptr(int *p) { return p; }
// CHECK: define dso_local ptr @passthrough_ptr(ptr noundef %p)

int deref_ptr_arg(int *restrict p, char *q) { return *p + *q; }
// CHECK: define dso_local i32 @deref_ptr_arg(ptr noalias noundef %p, ptr noundef %q)

// The same holds for a pointer passed on the stack.
int *stack_ptr_arg(int a, int b, int c, int d, int e, int f, int *p) { return p; }
// CHECK: define dso_local ptr @stack_ptr_arg(i32 noundef %a, i32 noundef %b, i32 noundef %c, i32 noundef %d, i32 noundef %e, i32 noundef %f, ptr noundef %p)
