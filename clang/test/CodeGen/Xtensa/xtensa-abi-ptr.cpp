// RUN: %clang_cc1 -triple xtensa -emit-llvm -o - %s | FileCheck %s

unsigned g(const unsigned &a);
// CHECK-LABEL: define {{.*}} @_Z1fj(
// CHECK: call {{.*}} @_Z1gRKj(ptr noundef nonnull align 4 dereferenceable(4)
unsigned f(unsigned x) { return g(x); }

int h(int *p);
// CHECK-LABEL: define {{.*}} @_Z1kPi(ptr noundef %p)
// CHECK: call {{.*}} @_Z1hPi(ptr noundef
int k(int *p) { return h(p); }
