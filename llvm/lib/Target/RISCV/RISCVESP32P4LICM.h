//===- RISCVESP32P4LICM.h - ESP32-P4 Custom LICM -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// RISCVESP32P4LICM pass - Custom Loop Invariant Code Motion for ESP32-P4.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVESP32P4LICM_H
#define LLVM_LIB_TARGET_RISCV_RISCVESP32P4LICM_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/CommandLine.h"

namespace llvm {

extern cl::opt<bool> EnableRISCVESP32P4LICM;

struct RISCVESP32P4LICMPass : public PassInfoMixin<RISCVESP32P4LICMPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);

  static bool isRequired() { return true; }
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVESP32P4LICM_H
