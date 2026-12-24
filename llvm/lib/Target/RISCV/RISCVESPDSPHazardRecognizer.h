//===-- RISCVESPDSPHazardRecognizer.h - ESP32-H4 DSP Hazard Recognizer ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// H4 ISA: MAC/MUL rd and XACC have Def 3; insert at least 2 instructions before
// use to avoid pipeline stalls. This recognizer is used by the PostRA
// HazardRecognizer pass to insert NOPs when needed.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVESPDSPHAZARDRECOGNIZER_H
#define LLVM_LIB_TARGET_RISCV_RISCVESPDSPHAZARDRECOGNIZER_H

#include "llvm/ADT/SmallSet.h"
#include "llvm/CodeGen/Register.h"
#include "llvm/CodeGen/ScheduleHazardRecognizer.h"

namespace llvm {

class MachineFunction;
class MachineInstr;
class TargetRegisterInfo;

class RISCVESPDSPHazardRecognizer : public ScheduleHazardRecognizer {
  const MachineFunction &MF;
  const TargetRegisterInfo *TRI = nullptr;

  // Registers defined by ESP instructions with Def-3 (rd or rd2), split by
  // age: Newer regs were defined by the most recent instruction (their uses
  // need 2 intervening instructions), Older regs by the one before that
  // (1 intervening instruction). XACC has its own wait counter for the same
  // reason: a Def-3 rd instruction must not erase a pending XACC hazard (or
  // vice versa). Instructions are scanned in layout order (the base pass
  // does not reset at block boundaries); hazards are not merged across CFG
  // predecessors.
  SmallSet<Register, 4> Newer;
  SmallSet<Register, 4> Older;
  unsigned XACCWait = 0;

  bool isESPDefRd(const MachineInstr &MI) const;
  bool isESPDefXACC(const MachineInstr &MI) const;
  bool isESPUseXACC(const MachineInstr &MI) const;
  void collectDefRegs(const MachineInstr &MI, SmallSet<Register, 4> &Regs);
  unsigned noopsNeededBefore(const MachineInstr &MI) const;
  void ageDefRegs(const MachineInstr *MI);

public:
  RISCVESPDSPHazardRecognizer(const MachineFunction &MF);

  unsigned PreEmitNoops(MachineInstr *MI) override;
  void EmitInstruction(MachineInstr *MI) override;
  void EmitNoop() override;
  void Reset() override;
};

} // end namespace llvm

#endif
