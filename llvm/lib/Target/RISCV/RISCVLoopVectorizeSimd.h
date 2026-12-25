//===-- RISCVLoopVectorizeSimd.h - ESP P4 loop SIMD vectorize ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//
// Scaffold: register RISCVLoopVectorizeSimdPass. Transforms land in follow-up
// stacked MRs.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVLOOPVECTORIZESIMD_H
#define LLVM_LIB_TARGET_RISCV_RISCVLOOPVECTORIZESIMD_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class Function;

struct RISCVLoopVectorizeSimdPass
    : public PassInfoMixin<RISCVLoopVectorizeSimdPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
  static bool isRequired() { return true; }
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVLOOPVECTORIZESIMD_H
