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

#include "llvm/IR/Function.h"

using namespace llvm;

PreservedAnalyses RISCVLoopVectorizeSimdPass::run(Function &,
                                                  FunctionAnalysisManager &) {
  return PreservedAnalyses::all();
}

RISCVLoopVectorizeSimdPass::RISCVLoopVectorizeSimdPass() = default;

void RISCVLoopVectorizeSimdPass::setConfig(
    const VectorizationConfig &NewConfig) {
  Config = NewConfig;
}

Function *RISCVLoopVectorizeSimdPass::getOriginalFunction() const {
  return OriginalFunction;
}

void RISCVLoopVectorizeSimdPass::addAlwaysInlineAttr(Function *F) {
  if (F && !F->hasFnAttribute(Attribute::AlwaysInline)) {
    F->addFnAttr(Attribute::AlwaysInline);
  }
}

void RISCVLoopVectorizeSimdPass::resetState() {
  DotProdKind = DOTPROD_TYPE_UNKNOWN;
  OriginalFunction = nullptr;
  LoopBody = nullptr;
  M = nullptr;
  OrigFuncName = "test";

  Block8FuncS16 = nullptr;
  Block8x4FuncS16 = nullptr;
  OptimizedFuncS16 = nullptr;

  Block8FuncS16Skip2 = nullptr;
  Block8x4FuncS16Skip2 = nullptr;
  OptimizedFuncS16Skip2 = nullptr;

  Block8FuncS16Skip3 = nullptr;
  Block8x4FuncS16Skip3 = nullptr;
  OptimizedFuncS16Skip3 = nullptr;

  EspMovxWXaccLIntrin = nullptr;
  EspMovxWXaccHIntrin = nullptr;
  EspStSXaccIpIntrin = nullptr;

  EspVmulasS16XaccIntrin = nullptr;

  EspVmulasS16XaccLdIpIntrin = nullptr;

  EspVunzip16Intrin = nullptr;
  EspVunzipt16Intrin = nullptr;

  EspVsaddsS16Intrin = nullptr;

  EspVld128IpIntrin = nullptr;
}
