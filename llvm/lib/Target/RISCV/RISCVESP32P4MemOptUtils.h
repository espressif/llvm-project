//===-- RISCVESP32P4MemOptUtils.h - Shared ESP32-P4 memopt helpers --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVESP32P4MEMOPTUTILS_H
#define LLVM_LIB_TARGET_RISCV_RISCVESP32P4MEMOPTUTILS_H

#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"

namespace llvm {

/// True when function attributes \p Attrs allow ESP32-P4 PIE memcpy/memmove
/// lowering. Excludes functions that disallow implicit vector/PIE register use
/// (`noimplicitfloat`, RISC-V `"interrupt"` ISRs), size/debug-preserving
/// functions (`minsize`, `optnone`), and sanitizer-instrumented functions.
inline bool isEligibleForESPVMemOpt(const AttributeList &Attrs) {
  if (Attrs.hasFnAttr(Attribute::NoImplicitFloat) ||
      Attrs.hasFnAttr(Attribute::MinSize) ||
      Attrs.hasFnAttr(Attribute::OptimizeNone) || Attrs.hasFnAttr("interrupt"))
    return false;
  if (Attrs.hasFnAttr(Attribute::SanitizeAddress) ||
      Attrs.hasFnAttr(Attribute::SanitizeHWAddress) ||
      Attrs.hasFnAttr(Attribute::SanitizeMemory) ||
      Attrs.hasFnAttr(Attribute::SanitizeThread))
    return false;
  return true;
}

/// True when function \p F is eligible for ESP32-P4 PIE memcpy/memmove
/// lowering.
inline bool isEligibleForESPVMemOpt(const Function &F) {
  return isEligibleForESPVMemOpt(F.getAttributes());
}

} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVESP32P4MEMOPTUTILS_H
