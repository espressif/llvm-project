//===-- RISCVESPDSPHazardRecognizer.cpp - ESP32-H4 DSP Hazard Recognizer --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// H4 ISA Section 4: MAC/MUL rd has Def 3; XACC has Def 3. Insert at least 2
// instructions before use to avoid stalls. This recognizer is invoked by the
// PostRAHazardRecognizer pass; PreEmitNoops returns the number of NOPs to
// insert before an instruction that would otherwise use a Def-3 result too
// early.
//
//===----------------------------------------------------------------------===//

#include "RISCVESPDSPHazardRecognizer.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-espdsp-hazard"

namespace {

// ESP instructions that define GPR rd (Def 3). Excludes pseudo.
bool isESPDefRdOpc(unsigned Opc) {
  switch (Opc) {
  case RISCV::ESP_MULS32I:
  case RISCV::ESP_MULS32:
  case RISCV::ESP_MULS16IX2:
  case RISCV::ESP_MULS16X2:
  case RISCV::ESP_SHL:
  case RISCV::ESP_SHR:
  case RISCV::ESP_ABS:
  case RISCV::ESP_MIN:
  case RISCV::ESP_MAX:
  case RISCV::ESP_CLZS:
  case RISCV::ESP_MOVR_XACC:
  case RISCV::ESP_LW_IP:
  case RISCV::ESP_LW_XP:
  case RISCV::ESP_LH_IP:
  case RISCV::ESP_LH_XP:
  case RISCV::ESP_LB_IP:
  case RISCV::ESP_LB_XP:
  case RISCV::ESP_LHU_IP:
  case RISCV::ESP_LHU_XP:
  case RISCV::ESP_LBU_IP:
  case RISCV::ESP_LBU_XP:
  case RISCV::ESP_FLW_IP:
  case RISCV::ESP_FLW_XP:
  case RISCV::ESP_MACS32_LD:
  case RISCV::ESP_MACS16X2_LD:
  case RISCV::ESP_MACS16X1_LD:
  case RISCV::ESP_MSUS32_LD:
  case RISCV::ESP_MSUS16X2_LD:
  case RISCV::ESP_MSUS16X1_LD:
    return true;
  default:
    return false;
  }
}

// ESP instructions that define XACC (Def 3).
bool isESPDefXACCOpc(unsigned Opc) {
  switch (Opc) {
  case RISCV::ESP_MOVW_XACC:
  case RISCV::ESP_MACS32I:
  case RISCV::ESP_MACS32:
  case RISCV::ESP_MACS32_ST:
  case RISCV::ESP_MACS32_LD:
  case RISCV::ESP_MACS16IX2:
  case RISCV::ESP_MACS16X2:
  case RISCV::ESP_MACS16X2_ST:
  case RISCV::ESP_MACS16X2_LD:
  case RISCV::ESP_MACS16X1_LD:
  case RISCV::ESP_MSUS32I:
  case RISCV::ESP_MSUS32:
  case RISCV::ESP_MSUS32_ST:
  case RISCV::ESP_MSUS32_LD:
  case RISCV::ESP_MSUS16IX2:
  case RISCV::ESP_MSUS16X2:
  case RISCV::ESP_MSUS16X2_ST:
  case RISCV::ESP_MSUS16X2_LD:
  case RISCV::ESP_MSUS16X1_LD:
    return true;
  default:
    return false;
  }
}

// ESP instructions that use (read) XACC.
bool isESPUseXACCOpc(unsigned Opc) {
  switch (Opc) {
  case RISCV::ESP_MOVR_XACC: // reads XACC
  case RISCV::ESP_MACS32I:
  case RISCV::ESP_MACS32:
  case RISCV::ESP_MACS32_LD:
  case RISCV::ESP_MACS32_ST:
  case RISCV::ESP_MACS16IX2:
  case RISCV::ESP_MACS16X2:
  case RISCV::ESP_MACS16X2_LD:
  case RISCV::ESP_MACS16X2_ST:
  case RISCV::ESP_MACS16X1_LD:
  case RISCV::ESP_MSUS32I:
  case RISCV::ESP_MSUS32:
  case RISCV::ESP_MSUS32_LD:
  case RISCV::ESP_MSUS32_ST:
  case RISCV::ESP_MSUS16IX2:
  case RISCV::ESP_MSUS16X2:
  case RISCV::ESP_MSUS16X2_LD:
  case RISCV::ESP_MSUS16X2_ST:
  case RISCV::ESP_MSUS16X1_LD:
    return true;
  default:
    return false;
  }
}

} // end anonymous namespace

RISCVESPDSPHazardRecognizer::RISCVESPDSPHazardRecognizer(
    const MachineFunction &MF)
    : MF(MF) {
  TRI = MF.getSubtarget().getRegisterInfo();
}

bool RISCVESPDSPHazardRecognizer::isESPDefRd(const MachineInstr &MI) const {
  return isESPDefRdOpc(MI.getOpcode());
}

bool RISCVESPDSPHazardRecognizer::isESPDefXACC(const MachineInstr &MI) const {
  return isESPDefXACCOpc(MI.getOpcode());
}

bool RISCVESPDSPHazardRecognizer::isESPUseXACC(const MachineInstr &MI) const {
  return isESPUseXACCOpc(MI.getOpcode());
}

void RISCVESPDSPHazardRecognizer::collectDefRegs(const MachineInstr &MI,
                                                 SmallSet<Register, 4> &Regs) {
  Regs.clear();
  for (const MachineOperand &MO : MI.operands()) {
    // Writes to X0 are discarded by the hardware and create no hazard, so
    // X0 must never be tracked as a Def-3 register: recording it would make
    // every later reader of `zero` (e.g. `li rd, 0` via addi) look like a
    // hazard use and attract spurious NOPs.
    if (MO.isReg() && MO.isDef() && MO.getReg().isPhysical() &&
        MO.getReg() != RISCV::X0)
      Regs.insert(MO.getReg());
  }
}

unsigned
RISCVESPDSPHazardRecognizer::noopsNeededBefore(const MachineInstr &MI) const {
  if (MI.isDebugInstr() || MI.isPseudo())
    return 0;
  unsigned Need = 0;
  for (Register Reg : Newer) {
    if (MI.readsRegister(Reg, TRI))
      Need = std::max(Need, 2u);
  }
  for (Register Reg : Older) {
    if (MI.readsRegister(Reg, TRI))
      Need = std::max(Need, 1u);
  }
  if (XACCWait > 0 && isESPUseXACC(MI))
    Need = std::max(Need, XACCWait);
  return Need;
}

// Advance all pending hazards by one instruction: last instruction's defs
// become one step older, and the XACC wait decreases by one. A register
// redefined by MI keeps its fresh (Newer) age instead of aging into Older.
void RISCVESPDSPHazardRecognizer::ageDefRegs(const MachineInstr *MI) {
  Older.clear();
  for (Register Reg : Newer) {
    if (!MI || !MI->modifiesRegister(Reg, TRI))
      Older.insert(Reg);
  }
  Newer.clear();
  if (XACCWait > 0)
    XACCWait--;
}

unsigned RISCVESPDSPHazardRecognizer::PreEmitNoops(MachineInstr *MI) {
  return noopsNeededBefore(*MI);
}

void RISCVESPDSPHazardRecognizer::EmitInstruction(MachineInstr *MI) {
  if (MI->isDebugInstr() || MI->isPseudo())
    return;
  ageDefRegs(MI);
  if (isESPDefRd(*MI)) {
    SmallSet<Register, 4> Defs;
    collectDefRegs(*MI, Defs);
    Newer.insert(Defs.begin(), Defs.end());
  }
  if (isESPDefXACC(*MI))
    XACCWait = 2;
}

void RISCVESPDSPHazardRecognizer::EmitNoop() { ageDefRegs(nullptr); }

void RISCVESPDSPHazardRecognizer::Reset() {
  Newer.clear();
  Older.clear();
  XACCWait = 0;
}
