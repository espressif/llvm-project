//===-- RISCVLoopVectorizeSimd.cpp - ESP P4 loop SIMD vectorize -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Scaffold: no transforms yet. Follow-up MRs add recognition + codegen.
//
//===----------------------------------------------------------------------===//

#include "RISCVLoopVectorizeSimd.h"

using namespace llvm;

PreservedAnalyses RISCVLoopVectorizeSimdPass::run(Function &,
                                                  FunctionAnalysisManager &) {
  return PreservedAnalyses::all();
}
