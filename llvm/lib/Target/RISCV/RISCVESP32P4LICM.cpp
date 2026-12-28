//===- RISCVESP32P4LICM.cpp - Custom LICM with Pattern-based AA -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Scaffold: no transforms yet. Follow-up MRs add FIR LICM implementation.
//
//===----------------------------------------------------------------------===//

#include "RISCVESP32P4LICM.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

cl::opt<bool> llvm::EnableRISCVESP32P4LICM(
    "riscv-esp32p4-licm", cl::init(false),
    cl::desc("Enable custom LICM for ESP32-P4 RISC-V"));

PreservedAnalyses RISCVESP32P4LICMPass::run(Function &,
                                            FunctionAnalysisManager &) {
  // Scaffold: no transforms yet.
  return PreservedAnalyses::all();
}
