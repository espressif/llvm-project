//===-- RISCVESP32P4IPToXPPass.cpp - ESP pass scaffold ----------*- C++ -*-===//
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

#define DEBUG_TYPE "riscv-esp32p4-ip-to-xp"

static cl::opt<bool> EnableRiscvEsp32p4IpToXp(
    "riscv-enable-esp32p4-ip-to-xp", cl::init(false), cl::Hidden,
    cl::desc("Enable riscv-esp32p4-ip-to-xp optimization pass"));

namespace {

class RISCVESP32P4IPToXP : public MachineFunctionPass {
public:
  static char ID;

  RISCVESP32P4IPToXP() : MachineFunctionPass(ID) {
    initializeRISCVESP32P4IPToXPPass(*PassRegistry::getPassRegistry());
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!EnableRiscvEsp32p4IpToXp)
      return false;
    const RISCVSubtarget &ST = MF.getSubtarget<RISCVSubtarget>();
    if (!ST.hasVendorXespv())
      return false;
    // TODO: Implement in the child MR. Stub is a no-op regardless of
    // -riscv-enable-esp32p4-ip-to-xp.
    return false;
  }

  StringRef getPassName() const override {
    return "RISC-V ESP32P4 IP to XP Address Mode Optimization";
  }
};

char RISCVESP32P4IPToXP::ID = 0;

} // end anonymous namespace

INITIALIZE_PASS(RISCVESP32P4IPToXP, "riscv-esp32p4-ip-to-xp",
                "RISC-V ESP32P4 IP to XP Address Mode Optimization", false,
                false)

FunctionPass *llvm::createRISCVESP32P4IPToXPPass() {
  return new RISCVESP32P4IPToXP();
}
