//==- RISCVESPISelLowering.cpp - ESP32 P4 DAG Lowering Implementation -===//
//
//                     The LLVM Compiler Infrastructure
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the interfaces that Xtensa uses to lower LLVM code into a
// selection DAG.
//
//===----------------------------------------------------------------------===//

#include "RISCVISelLowering.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"

using namespace llvm;

// Q-register numbers arrive as immediates. Map one to Q0-Q7 after the same
// range check every pseudo used to emit inline.
static unsigned getQReg(const MachineInstr &MI, unsigned Idx) {
  unsigned Val = MI.getOperand(Idx).getImm();
  assert(Val < 8 && "Unexpected Q immediate, it must be in range [0,7]");
  return RISCV::Q0 + Val;
}

static MachineBasicBlock *erasePseudo(MachineInstr &MI,
                                      MachineBasicBlock *MBB) {
  MI.eraseFromParent();
  return MBB;
}

// qx, qy, qz  ->  qz = qx, qy
static MachineBasicBlock *emitQ3(MachineInstr &MI, const TargetInstrInfo &TII,
                                 DebugLoc DL, unsigned Opc) {
  MachineBasicBlock *MBB = MI.getParent();
  unsigned QX = getQReg(MI, 0);
  unsigned QY = getQReg(MI, 1);
  unsigned QZ = getQReg(MI, 2);
  BuildMI(*MBB, MI, DL, TII.get(Opc))
      .addReg(QZ, RegState::Define)
      .addReg(QX)
      .addReg(QY);
  return erasePseudo(MI, MBB);
}

// 2.1: qx, qy, sel, qz
// 2P2: qx, qy, sat, sel, rm, qz
// Real: qz = qx, qy, imms...
static MachineBasicBlock *emitCmul(MachineInstr &MI, const TargetInstrInfo &TII,
                                   DebugLoc DL, unsigned Opc, bool Is2P2) {
  MachineBasicBlock *MBB = MI.getParent();
  unsigned QX = getQReg(MI, 0);
  unsigned QY = getQReg(MI, 1);
  int64_t Imm0 = MI.getOperand(2).getImm();
  int64_t Imm1 = 0;
  int64_t Imm2 = 0;
  unsigned QZ;
  if (Is2P2) {
    Imm1 = MI.getOperand(3).getImm();
    Imm2 = MI.getOperand(4).getImm();
    QZ = getQReg(MI, 5);
  } else {
    QZ = getQReg(MI, 3);
  }
  MachineInstrBuilder MIB = BuildMI(*MBB, MI, DL, TII.get(Opc))
                                .addReg(QZ, RegState::Define)
                                .addReg(QX)
                                .addReg(QY)
                                .addImm(Imm0);
  if (Is2P2) {
    MIB.addImm(Imm1);
    MIB.addImm(Imm2);
  }
  return erasePseudo(MI, MBB);
}

// 2.1: gpr, qx, qy, rs1, sel, qz, qu
// 2P2: gpr, qx, qy, rs1, sat, sel, rm, qz, qu
// Real: qz, qu, gpr = qx, qy, rs1, imms...
static MachineBasicBlock *emitCmulLdIncp(MachineInstr &MI,
                                         const TargetInstrInfo &TII,
                                         DebugLoc DL, unsigned Opc,
                                         bool Is2P2) {
  MachineBasicBlock *MBB = MI.getParent();
  unsigned QX = getQReg(MI, 1);
  unsigned QY = getQReg(MI, 2);
  Register RS1 = MI.getOperand(3).getReg();
  int64_t Imm0 = MI.getOperand(4).getImm();
  int64_t Imm1 = 0;
  int64_t Imm2 = 0;
  unsigned QZ, QU;
  if (Is2P2) {
    Imm1 = MI.getOperand(5).getImm();
    Imm2 = MI.getOperand(6).getImm();
    QZ = getQReg(MI, 7);
    QU = getQReg(MI, 8);
  } else {
    QZ = getQReg(MI, 5);
    QU = getQReg(MI, 6);
  }
  MachineInstrBuilder MIB =
      BuildMI(*MBB, MI, DL, TII.get(Opc))
          .addReg(QZ, RegState::Define)
          .addReg(QU, RegState::Define)
          .addReg(MI.getOperand(0).getReg(), RegState::Define)
          .addReg(QX)
          .addReg(QY)
          .addReg(RS1)
          .addImm(Imm0);
  if (Is2P2) {
    MIB.addImm(Imm1);
    MIB.addImm(Imm2);
  }
  return erasePseudo(MI, MBB);
}

// 2.1: gpr, qx, qy, qu, rs1, sel, qz
// 2P2: gpr, qx, qy, qu, rs1, sat, sel, rm, qz
// Real: qz, gpr = qx, qy, qu, rs1, imms...
static MachineBasicBlock *emitCmulStIncp(MachineInstr &MI,
                                         const TargetInstrInfo &TII,
                                         DebugLoc DL, unsigned Opc,
                                         bool Is2P2) {
  MachineBasicBlock *MBB = MI.getParent();
  unsigned QX = getQReg(MI, 1);
  unsigned QY = getQReg(MI, 2);
  unsigned QU = getQReg(MI, 3);
  Register RS1 = MI.getOperand(4).getReg();
  int64_t Imm0 = MI.getOperand(5).getImm();
  int64_t Imm1 = 0;
  int64_t Imm2 = 0;
  unsigned QZ;
  if (Is2P2) {
    Imm1 = MI.getOperand(6).getImm();
    Imm2 = MI.getOperand(7).getImm();
    QZ = getQReg(MI, 8);
  } else {
    QZ = getQReg(MI, 6);
  }
  MachineInstrBuilder MIB =
      BuildMI(*MBB, MI, DL, TII.get(Opc))
          .addReg(QZ, RegState::Define)
          .addReg(MI.getOperand(0).getReg(), RegState::Define)
          .addReg(QX)
          .addReg(QY)
          .addReg(QU)
          .addReg(RS1)
          .addImm(Imm0);
  if (Is2P2) {
    MIB.addImm(Imm1);
    MIB.addImm(Imm2);
  }
  return erasePseudo(MI, MBB);
}

// gpr, rs1, off, qu  ->  qu, gpr = rs1, off
static MachineBasicBlock *emitVldbcIp(MachineInstr &MI,
                                      const TargetInstrInfo &TII, DebugLoc DL,
                                      unsigned Opc) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RS1 = MI.getOperand(1).getReg();
  int64_t Off = MI.getOperand(2).getImm();
  unsigned QU = getQReg(MI, 3);
  BuildMI(*MBB, MI, DL, TII.get(Opc))
      .addReg(QU, RegState::Define)
      .addReg(MI.getOperand(0).getReg(), RegState::Define)
      .addReg(RS1)
      .addImm(Off);
  return erasePseudo(MI, MBB);
}

// gpr, rs2, rs1, qu  ->  qu, gpr = rs2, rs1
static MachineBasicBlock *emitVldbcXp(MachineInstr &MI,
                                      const TargetInstrInfo &TII, DebugLoc DL,
                                      unsigned Opc) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RS2 = MI.getOperand(1).getReg();
  Register RS1 = MI.getOperand(2).getReg();
  unsigned QU = getQReg(MI, 3);
  BuildMI(*MBB, MI, DL, TII.get(Opc))
      .addReg(QU, RegState::Define)
      .addReg(MI.getOperand(0).getReg(), RegState::Define)
      .addReg(RS2)
      .addReg(RS1);
  return erasePseudo(MI, MBB);
}

// gpr, rs1, off, qu, qz  ->  qu, qz, gpr = rs1, off
static MachineBasicBlock *emitVldextIp(MachineInstr &MI,
                                       const TargetInstrInfo &TII, DebugLoc DL,
                                       unsigned Opc) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RS1 = MI.getOperand(1).getReg();
  int64_t Off = MI.getOperand(2).getImm();
  unsigned QU = getQReg(MI, 3);
  unsigned QZ = getQReg(MI, 4);
  BuildMI(*MBB, MI, DL, TII.get(Opc))
      .addReg(QU, RegState::Define)
      .addReg(QZ, RegState::Define)
      .addReg(MI.getOperand(0).getReg(), RegState::Define)
      .addReg(RS1)
      .addImm(Off);
  return erasePseudo(MI, MBB);
}

// gpr, rs2, rs1, qu, qz  ->  qu, qz, gpr = rs2, rs1
static MachineBasicBlock *emitVldextXp(MachineInstr &MI,
                                       const TargetInstrInfo &TII, DebugLoc DL,
                                       unsigned Opc) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RS2 = MI.getOperand(1).getReg();
  Register RS1 = MI.getOperand(2).getReg();
  unsigned QU = getQReg(MI, 3);
  unsigned QZ = getQReg(MI, 4);
  BuildMI(*MBB, MI, DL, TII.get(Opc))
      .addReg(QU, RegState::Define)
      .addReg(QZ, RegState::Define)
      .addReg(MI.getOperand(0).getReg(), RegState::Define)
      .addReg(RS2)
      .addReg(RS1);
  return erasePseudo(MI, MBB);
}

// gpr, rs1, qu, qz  ->  qu, qz, gpr = rs1
static MachineBasicBlock *emitVldhbc(MachineInstr &MI,
                                     const TargetInstrInfo &TII, DebugLoc DL,
                                     unsigned Opc) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RS1 = MI.getOperand(1).getReg();
  unsigned QU = getQReg(MI, 2);
  unsigned QZ = getQReg(MI, 3);
  BuildMI(*MBB, MI, DL, TII.get(Opc))
      .addReg(QU, RegState::Define)
      .addReg(QZ, RegState::Define)
      .addReg(MI.getOperand(0).getReg(), RegState::Define)
      .addReg(RS1);
  return erasePseudo(MI, MBB);
}

// Two fresh defs of RC (GPRPIE; GPR for the no-shamt MULS16X2). WithShamt
// appends the shift immediate (MULS16IX2).
static MachineBasicBlock *emitMuls16x2(MachineInstr &MI,
                                       const TargetInstrInfo &TII,
                                       MachineRegisterInfo &MRI, DebugLoc DL,
                                       unsigned Opc, bool WithShamt,
                                       const TargetRegisterClass *RC) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RS1 = MI.getOperand(0).getReg();
  Register RS2 = MI.getOperand(1).getReg();
  int64_t Shamt = 0;
  if (WithShamt)
    Shamt = MI.getOperand(2).getImm();
  Register R1 = MRI.createVirtualRegister(RC);
  Register R2 = MRI.createVirtualRegister(RC);
  MachineInstrBuilder MIB = BuildMI(*MBB, MI, DL, TII.get(Opc))
                                .addReg(R1, RegState::Define)
                                .addReg(R2, RegState::Define)
                                .addReg(RS1)
                                .addReg(RS2);
  if (WithShamt)
    MIB.addImm(Shamt);
  return erasePseudo(MI, MBB);
}

// One fresh GPRPIE def of rs1, rs2 (ADDX/SUBX 2 and 4).
static MachineBasicBlock *emitGprPieBin(MachineInstr &MI,
                                        const TargetInstrInfo &TII,
                                        MachineRegisterInfo &MRI, DebugLoc DL,
                                        unsigned Opc) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RS1 = MI.getOperand(0).getReg();
  Register RS2 = MI.getOperand(1).getReg();
  const TargetRegisterClass *RC = &RISCV::GPRPIERegClass;
  Register R1 = MRI.createVirtualRegister(RC);
  BuildMI(*MBB, MI, DL, TII.get(Opc))
      .addReg(R1, RegState::Define)
      .addReg(RS1)
      .addReg(RS2);
  return erasePseudo(MI, MBB);
}

// gpr tied out, rd, rs1, rs2  ->  gpr, rd = rs1, rs2
static MachineBasicBlock *emitSat(MachineInstr &MI, const TargetInstrInfo &TII,
                                  DebugLoc DL) {
  MachineBasicBlock *MBB = MI.getParent();
  Register RD = MI.getOperand(1).getReg();
  Register RS1 = MI.getOperand(2).getReg();
  Register RS2 = MI.getOperand(3).getReg();
  BuildMI(*MBB, MI, DL, TII.get(RISCV::ESP_SAT_2P2))
      .addReg(MI.getOperand(0).getReg(), RegState::Define)
      .addReg(RD)
      .addReg(RS1)
      .addReg(RS2);
  return erasePseudo(MI, MBB);
}

static MachineBasicBlock *emitMovxFft(MachineInstr &MI,
                                      const TargetInstrInfo &TII, DebugLoc DL) {
  MachineBasicBlock *MBB = MI.getParent();
  Register DstReg = MI.getOperand(0).getReg();
  Register SrcReg = MI.getOperand(1).getReg();
  BuildMI(*MBB, MI, DL, TII.get(RISCV::ESP_MOVX_W_FFT_BIT_WIDTH_2P2))
      .addReg(SrcReg);
  // $rd = $rs1 tie: regalloc may coalesce; COPY only if vregs differ here.
  if (DstReg != SrcReg)
    BuildMI(*MBB, MI, DL, TII.get(RISCV::COPY), DstReg).addReg(SrcReg);
  return erasePseudo(MI, MBB);
}

// qy, sat, qu  ->  qu = qy, sat
static MachineBasicBlock *emitVsl(MachineInstr &MI, const TargetInstrInfo &TII,
                                  DebugLoc DL) {
  MachineBasicBlock *MBB = MI.getParent();
  unsigned QY = getQReg(MI, 0);
  int64_t Sat = MI.getOperand(1).getImm();
  unsigned QU = getQReg(MI, 2);
  BuildMI(*MBB, MI, DL, TII.get(RISCV::ESP_VSL_U32_2P2))
      .addReg(QU, RegState::Define)
      .addReg(QY)
      .addImm(Sat);
  return erasePseudo(MI, MBB);
}

MachineBasicBlock *RISCVTargetLowering::emitDSPInstrWithCustomInserter(
    MachineInstr &MI, MachineBasicBlock *MBB, const TargetInstrInfo &TII,
    MachineFunction *MF, MachineRegisterInfo &MRI, DebugLoc DL) const {
  switch (MI.getOpcode()) {
  default:
    llvm_unreachable("Unexpected instr type to insert");
  case RISCV::ESP_CMUL_U16_P:
    return emitCmul(MI, TII, DL, RISCV::ESP_CMUL_U16, /*Is2P2=*/false);
  case RISCV::ESP_CMUL_U16_LD_INCP_P:
    return emitCmulLdIncp(MI, TII, DL, RISCV::ESP_CMUL_U16_LD_INCP,
                          /*Is2P2=*/false);
  case RISCV::ESP_CMUL_U16_ST_INCP_P:
    return emitCmulStIncp(MI, TII, DL, RISCV::ESP_CMUL_U16_ST_INCP,
                          /*Is2P2=*/false);
  case RISCV::ESP_CMUL_U8_P:
    return emitCmul(MI, TII, DL, RISCV::ESP_CMUL_U8, /*Is2P2=*/false);
  case RISCV::ESP_CMUL_U8_LD_INCP_P:
    return emitCmulLdIncp(MI, TII, DL, RISCV::ESP_CMUL_U8_LD_INCP,
                          /*Is2P2=*/false);
  case RISCV::ESP_CMUL_U8_ST_INCP_P:
    return emitCmulStIncp(MI, TII, DL, RISCV::ESP_CMUL_U8_ST_INCP,
                          /*Is2P2=*/false);
  case RISCV::ESP_VCMP_EQ_U16_P:
    return emitQ3(MI, TII, DL, RISCV::ESP_VCMP_EQ_U16);
  case RISCV::ESP_VCMP_EQ_U32_P:
    return emitQ3(MI, TII, DL, RISCV::ESP_VCMP_EQ_U32);
  case RISCV::ESP_VCMP_EQ_U8_P:
    return emitQ3(MI, TII, DL, RISCV::ESP_VCMP_EQ_U8);
  case RISCV::ESP_VCMP_GT_U16_P:
    return emitQ3(MI, TII, DL, RISCV::ESP_VCMP_GT_U16);
  case RISCV::ESP_VCMP_GT_U32_P:
    return emitQ3(MI, TII, DL, RISCV::ESP_VCMP_GT_U32);
  case RISCV::ESP_VCMP_GT_U8_P:
    return emitQ3(MI, TII, DL, RISCV::ESP_VCMP_GT_U8);
  case RISCV::ESP_VLDBC_16_IP_P:
    return emitVldbcIp(MI, TII, DL, RISCV::ESP_VLDBC_16_IP);
  case RISCV::ESP_VLDBC_16_XP_P:
    return emitVldbcXp(MI, TII, DL, RISCV::ESP_VLDBC_16_XP);
  case RISCV::ESP_VLDBC_32_IP_P:
    return emitVldbcIp(MI, TII, DL, RISCV::ESP_VLDBC_32_IP);
  case RISCV::ESP_VLDBC_32_XP_P:
    return emitVldbcXp(MI, TII, DL, RISCV::ESP_VLDBC_32_XP);
  case RISCV::ESP_VLDBC_8_IP_P:
    return emitVldbcIp(MI, TII, DL, RISCV::ESP_VLDBC_8_IP);
  case RISCV::ESP_VLDBC_8_XP_P:
    return emitVldbcXp(MI, TII, DL, RISCV::ESP_VLDBC_8_XP);
  case RISCV::ESP_VLDEXT_S16_IP_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_S16_IP);
  case RISCV::ESP_VLDEXT_S16_XP_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_S16_XP);
  case RISCV::ESP_VLDEXT_S8_IP_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_S8_IP);
  case RISCV::ESP_VLDEXT_S8_XP_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_S8_XP);
  case RISCV::ESP_VLDEXT_U16_IP_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_U16_IP);
  case RISCV::ESP_VLDEXT_U16_XP_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_U16_XP);
  case RISCV::ESP_VLDEXT_U8_IP_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_U8_IP);
  case RISCV::ESP_VLDEXT_U8_XP_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_U8_XP);
  case RISCV::ESP_VLDHBC_16_INCP_P:
    return emitVldhbc(MI, TII, DL, RISCV::ESP_VLDHBC_16_INCP);
  case RISCV::ESP_MULS16IX2_P:
    return emitMuls16x2(MI, TII, MRI, DL, RISCV::ESP_MULS16IX2,
                        /*WithShamt=*/true, &RISCV::GPRPIERegClass);
  case RISCV::ESP_MULS16X2_P:
    // The pseudo carries no real outputs (see RISCVInstrInfoESPDSP.td): its
    // rd/rd2 operand slots are placeholders for results ISel may discard.
    // Defining those vregs again here would break SSA (multiple defs,
    // LiveVariables assert), and rewriting later uses of the placeholder
    // registers to the fresh results is wrong: the placeholders can be
    // physical $x0 (constant-0 operand) or vregs whose later uses must keep
    // reading the original operands. Emit the real instruction with fresh
    // defs and the original inputs, then delete only the pseudo. Later uses
    // of the original input registers stay untouched, and any placeholder
    // COPY def with remaining uses is kept by the register allocator.
    return emitMuls16x2(MI, TII, MRI, DL, RISCV::ESP_MULS16X2,
                        /*WithShamt=*/false, &RISCV::GPRRegClass);
  case RISCV::ESP_CMUL_U16_2P2_P:
    return emitCmul(MI, TII, DL, RISCV::ESP_CMUL_U16_2P2, /*Is2P2=*/true);
  case RISCV::ESP_CMUL_U16_LD_INCP_2P2_P:
    return emitCmulLdIncp(MI, TII, DL, RISCV::ESP_CMUL_U16_LD_INCP_2P2,
                          /*Is2P2=*/true);
  case RISCV::ESP_CMUL_U16_ST_INCP_2P2_P:
    return emitCmulStIncp(MI, TII, DL, RISCV::ESP_CMUL_U16_ST_INCP_2P2,
                          /*Is2P2=*/true);
  case RISCV::ESP_CMUL_U8_2P2_P:
    return emitCmul(MI, TII, DL, RISCV::ESP_CMUL_U8_2P2, /*Is2P2=*/true);
  case RISCV::ESP_CMUL_U8_LD_INCP_2P2_P:
    return emitCmulLdIncp(MI, TII, DL, RISCV::ESP_CMUL_U8_LD_INCP_2P2,
                          /*Is2P2=*/true);
  case RISCV::ESP_CMUL_U8_ST_INCP_2P2_P:
    return emitCmulStIncp(MI, TII, DL, RISCV::ESP_CMUL_U8_ST_INCP_2P2,
                          /*Is2P2=*/true);
  case RISCV::ESP_ADDX2_2P2_P:
    return emitGprPieBin(MI, TII, MRI, DL, RISCV::ESP_ADDX2_2P2);
  case RISCV::ESP_ADDX4_2P2_P:
    return emitGprPieBin(MI, TII, MRI, DL, RISCV::ESP_ADDX4_2P2);
  case RISCV::ESP_SAT_2P2_P:
    return emitSat(MI, TII, DL);
  case RISCV::ESP_SUBX2_2P2_P:
    return emitGprPieBin(MI, TII, MRI, DL, RISCV::ESP_SUBX2_2P2);
  case RISCV::ESP_SUBX4_2P2_P:
    return emitGprPieBin(MI, TII, MRI, DL, RISCV::ESP_SUBX4_2P2);
  case RISCV::ESP_MOVX_W_FFT_BIT_WIDTH_M_2P2_P:
    return emitMovxFft(MI, TII, DL);
  case RISCV::ESP_VLDBC_16_IP_2P2_P:
    return emitVldbcIp(MI, TII, DL, RISCV::ESP_VLDBC_16_IP_2P2);
  case RISCV::ESP_VLDBC_16_XP_2P2_P:
    return emitVldbcXp(MI, TII, DL, RISCV::ESP_VLDBC_16_XP_2P2);
  case RISCV::ESP_VLDBC_32_IP_2P2_P:
    return emitVldbcIp(MI, TII, DL, RISCV::ESP_VLDBC_32_IP_2P2);
  case RISCV::ESP_VLDBC_32_XP_2P2_P:
    return emitVldbcXp(MI, TII, DL, RISCV::ESP_VLDBC_32_XP_2P2);
  case RISCV::ESP_VLDBC_8_IP_2P2_P:
    return emitVldbcIp(MI, TII, DL, RISCV::ESP_VLDBC_8_IP_2P2);
  case RISCV::ESP_VLDBC_8_XP_2P2_P:
    return emitVldbcXp(MI, TII, DL, RISCV::ESP_VLDBC_8_XP_2P2);
  case RISCV::ESP_VLDEXT_S16_IP_2P2_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_S16_IP_2P2);
  case RISCV::ESP_VLDEXT_S16_XP_2P2_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_S16_XP_2P2);
  case RISCV::ESP_VLDEXT_S8_IP_2P2_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_S8_IP_2P2);
  case RISCV::ESP_VLDEXT_S8_XP_2P2_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_S8_XP_2P2);
  case RISCV::ESP_VLDEXT_U16_IP_2P2_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_U16_IP_2P2);
  case RISCV::ESP_VLDEXT_U16_XP_2P2_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_U16_XP_2P2);
  case RISCV::ESP_VLDEXT_U8_IP_2P2_P:
    return emitVldextIp(MI, TII, DL, RISCV::ESP_VLDEXT_U8_IP_2P2);
  case RISCV::ESP_VLDEXT_U8_XP_2P2_P:
    return emitVldextXp(MI, TII, DL, RISCV::ESP_VLDEXT_U8_XP_2P2);
  case RISCV::ESP_VLDHBC_16_INCP_2P2_P:
    return emitVldhbc(MI, TII, DL, RISCV::ESP_VLDHBC_16_INCP_2P2);
  case RISCV::ESP_VSL_U32_2P2_P:
    return emitVsl(MI, TII, DL);
  }
}
