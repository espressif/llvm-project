// RUN: %clang_cc1 -triple xtensa -emit-llvm -o - %s \
// RUN:   | FileCheck %s --implicit-check-not='byval(ptr)'

struct Big { int a[25]; };

// Reference in a register (the original crash from cxx_guards.cpp).
// CHECK-LABEL: define {{.*}} @_Z5ref_1RKj(
// CHECK-SAME: ptr noundef nonnull align 4 dereferenceable(4) %r)
unsigned ref_1(const unsigned &r) { return r; }

// 7th argument: reference on the stack.
// CHECK-LABEL: define {{.*}} @_Z5ref_7iiiiiiRK3Big(
// CHECK-SAME: ptr noundef nonnull align 4 dereferenceable(100) %r)
int ref_7(int, int, int, int, int, int, const Big &r) { return r.a[24]; }

// 8th argument with an 8-byte-aligned pointee: no align 8 on a byval slot.
// CHECK-LABEL: define {{.*}} @_Z8ref_ll_8iiiiiiiRKx(
// CHECK-SAME: ptr noundef nonnull align 8 dereferenceable(8) %r)
long long ref_ll_8(int, int, int, int, int, int, int, const long long &r) {
  return r;
}

// Plain pointer on the stack.
// CHECK-LABEL: define {{.*}} @_Z5ptr_7iiiiiiPi(
// CHECK-SAME: ptr noundef %p)
int ptr_7(int, int, int, int, int, int, int *p) { return *p; }

// The i64 does not fit in a7 and goes to the stack; the pointer follows on
// the stack.
// CHECK-LABEL: define {{.*}} @_Z5mixediiiiixPi(
// CHECK-SAME: ptr noundef byval(i64) align 8 %{{.*}}, ptr noundef %p)
int mixed(int, int, int, int, int, long long, int *p) { return *p; }

// Call site.
// CHECK-LABEL: define {{.*}} @_Z6callerv(
// CHECK: call {{.*}} @_Z8ref_ll_8iiiiiiiRKx(
// CHECK-SAME: ptr noundef nonnull align 8 dereferenceable(8)
long long caller() {
  long long v = 42;
  return ref_ll_8(1, 2, 3, 4, 5, 6, 7, v);
}
