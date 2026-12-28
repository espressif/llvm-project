//===-- RISCVESP32P4PIEMergePass.cpp - ESP pass scaffold --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Slice mr0: dummy pass scaffold and CLI flag for generic pipeline wiring.
// Real optimization implementation lands in the child MR.
//
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-esp32p4-pie-merge"

static cl::opt<bool> EnableEsp32P4PIEMerge(
    "riscv-enable-esp32p4-pie-merge", cl::init(false), cl::Hidden,
    cl::desc("Enable riscv-esp32p4-pie-merge optimization pass"));

namespace {

class RISCVESP32P4PIEMergePass : public MachineFunctionPass {
public:
  static char ID;

  RISCVESP32P4PIEMergePass() : MachineFunctionPass(ID) {
    initializeRISCVESP32P4PIEMergePassPass(*PassRegistry::getPassRegistry());
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!EnableEsp32P4PIEMerge)
      return false;

    const RISCVSubtarget &STI = MF.getSubtarget<RISCVSubtarget>();
    // Only fuse ESPV 2.1 legacy *_INCP forms; pure 2.2 uses *_2P2 opcodes.
    if (!STI.hasESPVTargetLowering() || !STI.hasVendorXespv2p1() ||
        STI.useESPV2P2Instructions())
      return false;

    // TODO: implement PIE instruction fusion (see !737).
    return false;
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  StringRef getPassName() const override {
    return "RISC-V ESP32P4 PIE Instruction Fusion";
  }
};

char RISCVESP32P4PIEMergePass::ID = 0;

} // end anonymous namespace

INITIALIZE_PASS(RISCVESP32P4PIEMergePass, "riscv-esp32p4-pie-merge",
                "RISC-V ESP32P4 PIE Instruction Fusion", false, false)

FunctionPass *llvm::createRISCVESP32P4PIEMergePass() {
  return new RISCVESP32P4PIEMergePass();
}
