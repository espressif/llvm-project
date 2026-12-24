//===-- RISCVESPISelDAGToDAG.cpp - ESP DAG->DAG instruction selection -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// ESP-specific instruction selection for the RISC-V target. This file holds
// the ESP selection methods of RISCVDAGToDAGISel (selectESP and the ESP
// helpers), split out of RISCVISelDAGToDAG.cpp so that generic RISC-V MRs are
// not drowned in ESP-specific code and vice versa. Declarations stay in
// RISCVISelDAGToDAG.h; Select keeps the two ESP dispatch calls.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/RISCVMCTargetDesc.h"
#include "RISCVISelDAGToDAG.h"
#include "RISCVSelectionDAGInfo.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-isel"

void RISCVDAGToDAGISel::selectESPVExtractSubvector(SDNode *Node, SDValue V,
                                                   uint64_t Idx, MVT InVT,
                                                   MVT VT, SDLoc DL) {
  MVT XLenVT = Subtarget->getXLenVT();

  // ESP32P4: Handle QACC_L/QACC_H (v32i8) extract_subvector specially
  // Extract 128-bit subregisters (index 0 or 16) from v32i8
  if (InVT == MVT::v32i8 && VT == MVT::v16i8) {
    // First, ensure V is selected (it might be an SDNode that needs selection)
    if (!V.getNode()->isMachineOpcode()) {
      Select(V.getNode());
      V = SDValue(V.getNode(), V.getResNo());
    }

    // Determine which register class by checking if V is from a machine node
    // If V is from ESP_LDQA_* or ESP_MOV_*_QACC instruction, we can determine
    // the register class
    bool IsQACCH = false;

    // Check if V is from a machine node (instruction output)
    if (V.getNode()->isMachineOpcode()) {
      unsigned Opc = V.getNode()->getMachineOpcode();
      unsigned ResNo = V.getResNo();
      // Check if it's from ESP_LDQA_* instructions
      if (Opc == RISCV::ESP_LDQA_S16_128_IP ||
          Opc == RISCV::ESP_LDQA_S8_128_IP ||
          Opc == RISCV::ESP_LDQA_U16_128_IP ||
          Opc == RISCV::ESP_LDQA_U8_128_IP ||
          Opc == RISCV::ESP_LDQA_S16_128_XP ||
          Opc == RISCV::ESP_LDQA_S8_128_XP ||
          Opc == RISCV::ESP_LDQA_U16_128_XP ||
          Opc == RISCV::ESP_LDQA_U8_128_XP) {
        // ResNo 0 = QACC_L, ResNo 1 = QACC_H
        if (ResNo == 1)
          IsQACCH = true;
      }
      // Check if it's from ESP_MOV_*_QACC instructions
      else if (Opc == RISCV::ESP_MOV_S16_QACC ||
               Opc == RISCV::ESP_MOV_S8_QACC ||
               Opc == RISCV::ESP_MOV_U16_QACC ||
               Opc == RISCV::ESP_MOV_U8_QACC) {
        // ResNo 0 = QACC_L, ResNo 1 = QACC_H
        if (ResNo == 1)
          IsQACCH = true;
      }
    }

    // Use appropriate subregister index based on register class
    unsigned SubIdx;
    unsigned RegClassID;
    if (Idx == 0) {
      // Extract low 128-bit
      if (IsQACCH) {
        SubIdx = RISCV::sub_qacc_h_lo;
        RegClassID = RISCV::QACC_H_LOWRegClass.getID();
      } else {
        SubIdx = RISCV::sub_qacc_l_lo;
        RegClassID = RISCV::QACC_L_LOWRegClass.getID();
      }
    } else if (Idx == 16) {
      // Extract high 128-bit
      if (IsQACCH) {
        SubIdx = RISCV::sub_qacc_h_hi;
        RegClassID = RISCV::QACC_H_HIGHRegClass.getID();
      } else {
        SubIdx = RISCV::sub_qacc_l_hi;
        RegClassID = RISCV::QACC_L_HIGHRegClass.getID();
      }
    } else {
      // Fall through to default handling
      SelectCode(Node);
      return;
    }

    SDValue SubIdxVal = CurDAG->getTargetConstant(SubIdx, DL, XLenVT);
    SDNode *ExtractNode = CurDAG->getMachineNode(TargetOpcode::EXTRACT_SUBREG,
                                                 DL, VT, V, SubIdxVal);
    SDValue RC = CurDAG->getTargetConstant(RegClassID, DL, XLenVT);
    SDNode *CopyNode = CurDAG->getMachineNode(
        TargetOpcode::COPY_TO_REGCLASS, DL, VT, SDValue(ExtractNode, 0), RC);
    ReplaceNode(Node, CopyNode);
    return;
  }

  // ESP32P4: Handle QACC (v64i8) extract_subvector specially
  // Extract QACC_L (index 0) or QACC_H (index 32) from v64i8
  if (InVT == MVT::v64i8 && VT == MVT::v32i8) {
    // Note: CONCAT_VECTORS is handled by REG_SEQUENCE in ESP_MOV_*_QACC_M
    // selection. LLVM's PeepholeOptimizer will automatically optimize
    // EXTRACT_SUBVECTOR from REG_SEQUENCE to directly use the corresponding
    // operand, maintaining data dependency.
    //
    // If V is a LOAD from memory, we need to load the entire v64i8 first,
    // then extract the subvector. This avoids the issue where EXTRACT_SUBVECTOR
    // from memory gets optimized to a direct v32i8 load at offset 32, which
    // RISC-V backend cannot select.
    if (V.getOpcode() == ISD::LOAD) {
      LoadSDNode *LD = cast<LoadSDNode>(V.getNode());
      // Select the full v64i8 load first, which will put it in a register
      // After Select, LD will be replaced by a machine node
      Select(LD);
      // Get the result from the selected load (machine node)
      SDValue LoadedV = SDValue(LD, 0);
      if (Idx == 0) {
        SDValue SubIdx =
            CurDAG->getTargetConstant(RISCV::sub_qacc_l, DL, XLenVT);
        SDNode *ExtractNode = CurDAG->getMachineNode(
            TargetOpcode::EXTRACT_SUBREG, DL, VT, LoadedV, SubIdx);
        unsigned RegClassID = RISCV::QACC_LRegClass.getID();
        SDValue RC = CurDAG->getTargetConstant(RegClassID, DL, XLenVT);
        SDNode *CopyNode =
            CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS, DL, VT,
                                   SDValue(ExtractNode, 0), RC);
        ReplaceNode(Node, CopyNode);
        return;
      } else if (Idx == 32) {
        SDValue SubIdx =
            CurDAG->getTargetConstant(RISCV::sub_qacc_h, DL, XLenVT);
        SDNode *ExtractNode = CurDAG->getMachineNode(
            TargetOpcode::EXTRACT_SUBREG, DL, VT, LoadedV, SubIdx);
        unsigned RegClassID = RISCV::QACC_HRegClass.getID();
        SDValue RC = CurDAG->getTargetConstant(RegClassID, DL, XLenVT);
        SDNode *CopyNode =
            CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS, DL, VT,
                                   SDValue(ExtractNode, 0), RC);
        ReplaceNode(Node, CopyNode);
        return;
      }
    } else if (V.getOpcode() != ISD::EXTRACT_SUBVECTOR) {
      // V is already in a register (not a load from memory or CONCAT_VECTORS)
      // EXTRACT_SUBREG requires register input
      if (Idx == 0) {
        // Extract QACC_L: v64i8[31:0] -> v32i8
        // Create EXTRACT_SUBREG instruction directly with explicit
        // RegisterClass
        SDValue SubIdx =
            CurDAG->getTargetConstant(RISCV::sub_qacc_l, DL, XLenVT);
        SDNode *ExtractNode = CurDAG->getMachineNode(
            TargetOpcode::EXTRACT_SUBREG, DL, VT, V, SubIdx);
        // Explicitly set the RegisterClass to QACC_L (allocatable)
        unsigned RegClassID = RISCV::QACC_LRegClass.getID();
        SDValue RC = CurDAG->getTargetConstant(RegClassID, DL, XLenVT);
        SDNode *CopyNode =
            CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS, DL, VT,
                                   SDValue(ExtractNode, 0), RC);
        ReplaceNode(Node, CopyNode);
        return;
      } else if (Idx == 32) {
        // Extract QACC_H: v64i8[63:32] -> v32i8
        // Create EXTRACT_SUBREG instruction directly with explicit
        // RegisterClass
        SDValue SubIdx =
            CurDAG->getTargetConstant(RISCV::sub_qacc_h, DL, XLenVT);
        SDNode *ExtractNode = CurDAG->getMachineNode(
            TargetOpcode::EXTRACT_SUBREG, DL, VT, V, SubIdx);
        // Explicitly set the RegisterClass to QACC_H (allocatable)
        unsigned RegClassID = RISCV::QACC_HRegClass.getID();
        SDValue RC = CurDAG->getTargetConstant(RegClassID, DL, XLenVT);
        SDNode *CopyNode =
            CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS, DL, VT,
                                   SDValue(ExtractNode, 0), RC);
        ReplaceNode(Node, CopyNode);
        return;
      }
    }
  }

  // ESP32P4: Handle QR (v16i8) extract_subvector specially
  if (InVT == MVT::v16i8 && VT == MVT::v8i8) {
    if (!V.getNode()->isMachineOpcode()) {
      Select(V.getNode());
      V = SDValue(V.getNode(), V.getResNo());
    }

    auto SubIdx =
        getQR64SubRegIdxForExtractIndex(Idx, InVT.getVectorNumElements());
    if (!SubIdx) {
      SelectCode(Node);
      return;
    }

    SDValue SubIdxVal = CurDAG->getTargetConstant(*SubIdx, DL, XLenVT);
    SDNode *ExtractNode = CurDAG->getMachineNode(TargetOpcode::EXTRACT_SUBREG,
                                                 DL, VT, V, SubIdxVal);
    ReplaceNode(Node, ExtractNode);
    return;
  }

  // If no ESPV special handling, fall back to default
  SelectCode(Node);
}

SDValue RISCVDAGToDAGISel::selectESPQR64HalfVec(SDValue Vec, unsigned SubIdx,
                                                unsigned ExtractSubVecIdx,
                                                const SDLoc &DL) {
  MVT XLenVT = Subtarget->getXLenVT();

  if (Vec.getValueType() == MVT::v8i8 &&
      Vec.getOpcode() != ISD::EXTRACT_SUBVECTOR)
    return Vec;

  if (Vec.getOpcode() == ISD::EXTRACT_SUBVECTOR &&
      Vec.getValueType() == MVT::v8i8 &&
      Vec.getOperand(0).getValueType() == MVT::v16i8) {
    unsigned Idx = cast<ConstantSDNode>(Vec.getOperand(1))->getZExtValue();
    if (Idx == ExtractSubVecIdx) {
      SDValue SrcVec = Vec.getOperand(0);
      if (!SrcVec.getNode()->isMachineOpcode()) {
        Select(SrcVec.getNode());
        SrcVec = SDValue(SrcVec.getNode(), SrcVec.getResNo());
      } else {
        SrcVec = SDValue(SrcVec.getNode(), SrcVec.getResNo());
      }
      SDValue SubIdxVal = CurDAG->getTargetConstant(SubIdx, DL, XLenVT);
      SDNode *ExtractNode = CurDAG->getMachineNode(
          TargetOpcode::EXTRACT_SUBREG, DL, MVT::v8i8, SrcVec, SubIdxVal);
      return SDValue(ExtractNode, 0);
    }
    Select(Vec.getNode());
    return SDValue(Vec.getNode(), Vec.getResNo());
  }

  if (!Vec.getNode()->isMachineOpcode()) {
    Select(Vec.getNode());
    Vec = SDValue(Vec.getNode(), Vec.getResNo());
  }

  if (Vec.getValueType() == MVT::v16i8) {
    SDValue SubIdxVal = CurDAG->getTargetConstant(SubIdx, DL, XLenVT);
    SDNode *ExtractNode = CurDAG->getMachineNode(TargetOpcode::EXTRACT_SUBREG,
                                                 DL, MVT::v8i8, Vec, SubIdxVal);
    return SDValue(ExtractNode, 0);
  }

  return Vec;
}

bool RISCVDAGToDAGISel::selectESP(SDNode *Node) {
  unsigned Opcode = Node->getOpcode();
  SDLoc DL(Node);
  MVT XLenVT = Subtarget->getXLenVT();

  switch (Opcode) {
  case RISCVISD::ESP_VST_128_IP_M: {
    // Handle ESP_VST_128_IP_M node with MMO
    // Node: (chain, vec, ptr, imm) -> (ptr_out, chain)
    // Instruction: ESP_VST_128_IP (ins QR:$qu, GPRPIE:$rs1,
    // offset_256_16:$off25616) Operand order: [qu, rs1, off25616, chain] -
    // instruction operands first, then chain
    SDValue Chain = Node->getOperand(0);
    SDValue Vec = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      // Direct constant
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      // Load from memory (O0 optimization level)
      // Try to extract constant value from load
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        // Load from FrameIndex - try to find corresponding store with constant
        // value Search through the chain to find a store to this FrameIndex
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                // Found store to same FrameIndex
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          // Fallback: select the load node (will generate register)
          // This should not happen for offset_256_16 constraint, but handle
          // gracefully
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        // Load from non-FrameIndex address - select it
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      // Other node type - select it
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins QR:$qu,
    // GPRPIE:$rs1, offset_256_16:$off25616) Order: [instruction operands...,
    // chain]
    SDValue Ops[] = {Vec, Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VST_128_IP_2P2
                       : RISCV::ESP_VST_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VLD_128_IP_M: {
    // Handle ESP_VLD_128_IP_M node with MMO
    // Node: (chain, ptr, imm) -> (vec, ptr_out, chain)
    // Instruction: ESP_VLD_128_IP (ins GPRPIE:$rs1, offset_256_16:$off25616)
    // Operand order: [rs1, off25616, chain] - instruction operands first, then
    // chain
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      // Direct constant
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      // Load from memory (O0 optimization level)
      // Try to extract constant value from load
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        // Load from FrameIndex - try to find corresponding store with constant
        // value Search through the chain to find a store to this FrameIndex
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                // Found store to same FrameIndex
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          // Fallback: select the load node (will generate register)
          // This should not happen for offset_256_16 constraint, but handle
          // gracefully
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        // Load from non-FrameIndex address - select it
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      // Other node type - select it
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (qu, rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(MVT::v16i8, XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs1,
    // offset_256_16:$off25616) Order: [instruction operands..., chain]
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    // Mirror ESP_VST_128_IP_M: pure +xespv must emit 2P2, not 2.1
    // (HasVendorXespv2p1).
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VLD_128_IP_2P2
                       : RISCV::ESP_VLD_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_LD_UA_STATE_IP_M: {
    // 2.2: insn updates implicit UA state; v16i8 SD result is passthru only.
    // 2.1: fall through to EspVInst pattern (explicit UA_STATEReg).
    if (!Subtarget->useESPV2P2Instructions())
      return false;
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);
    SDValue Passthru = Node->getOperand(3);

    SDValue ImmOp = Imm;
    if (auto *C = dyn_cast<ConstantSDNode>(Imm.getNode()))
      ImmOp = CurDAG->getSignedTargetConstant(C->getSExtValue(), DL, XLenVT);
    else if (!Imm.getNode()->isMachineOpcode()) {
      Select(Imm.getNode());
      ImmOp = SDValue(Imm.getNode(), 0);
    }

    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    MachineSDNode *Res =
        CurDAG->getMachineNode(RISCV::ESP_LD_UA_STATE_IP_2P2, DL, VTs, Ops);
    if (auto *MemNode = dyn_cast<MemSDNode>(Node))
      CurDAG->setNodeMemRefs(Res, {MemNode->getMemOperand()});

    ReplaceUses(SDValue(Node, 0), Passthru);
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 0));
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 1));
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_ST_UA_STATE_IP_M: {
    // 2.1: fall through to EspVInst pattern (explicit UA_STATEReg).
    if (!Subtarget->useESPV2P2Instructions())
      return false;
    SDValue Chain = Node->getOperand(0);
    SDValue Passthru = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    SDValue ImmOp = Imm;
    if (auto *C = dyn_cast<ConstantSDNode>(Imm.getNode()))
      ImmOp = CurDAG->getSignedTargetConstant(C->getSExtValue(), DL, XLenVT);
    else if (!Imm.getNode()->isMachineOpcode()) {
      Select(Imm.getNode());
      ImmOp = SDValue(Imm.getNode(), 0);
    }

    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    MachineSDNode *Res =
        CurDAG->getMachineNode(RISCV::ESP_ST_UA_STATE_IP_2P2, DL, VTs, Ops);
    if (auto *MemNode = dyn_cast<MemSDNode>(Node))
      CurDAG->setNodeMemRefs(Res, {MemNode->getMemOperand()});

    ReplaceUses(SDValue(Node, 0), Passthru);
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 0));
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 1));
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_LDXQ_32_M: {
    // Node: (chain, ptr, qw, sel4, sel8) -> (qu, chain)
    // Instruction: ESP_LDXQ_32 (ins GPRPIE:$rs1, QR:$qw, select_4:$sel4,
    // select_8:$sel8)
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Qw = Node->getOperand(2);
    SDValue Sel4 = Node->getOperand(3);
    SDValue Sel8 = Node->getOperand(4);

    SDValue Sel4Op = Sel4;
    if (auto *C = dyn_cast<ConstantSDNode>(Sel4.getNode()))
      Sel4Op = CurDAG->getSignedTargetConstant(C->getSExtValue(), DL, XLenVT);
    else if (!Sel4.getNode()->isMachineOpcode()) {
      Select(Sel4.getNode());
      Sel4Op = Sel4;
    }

    SDValue Sel8Op = Sel8;
    if (auto *C = dyn_cast<ConstantSDNode>(Sel8.getNode()))
      Sel8Op = CurDAG->getSignedTargetConstant(C->getSExtValue(), DL, XLenVT);
    else if (!Sel8.getNode()->isMachineOpcode()) {
      Select(Sel8.getNode());
      Sel8Op = Sel8;
    }

    SDVTList VTs = CurDAG->getVTList(MVT::v4i32, MVT::Other);
    SDValue Ops[] = {Ptr, Qw, Sel4Op, Sel8Op, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions() ? RISCV::ESP_LDXQ_32_2P2
                                                       : RISCV::ESP_LDXQ_32;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VLD_128_XP_M: {
    // Handle ESP_VLD_128_XP_M node with MMO
    // Node: (chain, ptr, reg) -> (vec, ptr_out, chain)
    // Instruction: ESP_VLD_128_XP (ins GPRPIE:$rs2, GPRPIE:$rs1)
    // Operand order: [rs2, rs1, chain] - instruction operands first, then chain
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Reg = Node->getOperand(2);

    // getMachineNode will automatically select operands if needed
    // Instruction outputs: (qu, rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(MVT::v16i8, XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs2,
    // GPRPIE:$rs1) Order: [instruction operands..., chain]
    SDValue Ops[] = {Reg, Ptr, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VLD_128_XP_2P2
                       : RISCV::ESP_VLD_128_XP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VST_128_XP_M: {
    // Handle ESP_VST_128_XP_M node with MMO
    // Node: (chain, vec, ptr, reg) -> (ptr_out, chain)
    // Instruction: ESP_VST_128_XP (ins GPRPIE:$rs2, QR:$qu, GPRPIE:$rs1)
    // Operand order: [rs2, qu, rs1, chain] - instruction operands first, then
    // chain
    SDValue Chain = Node->getOperand(0);
    SDValue Vec = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Reg = Node->getOperand(3);

    // getMachineNode will automatically select operands if needed
    // Instruction outputs: (rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs2,
    // QR:$qu, GPRPIE:$rs1) Order: [instruction operands..., chain]
    SDValue Ops[] = {Reg, Vec, Ptr, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VST_128_XP_2P2
                       : RISCV::ESP_VST_128_XP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VLD_H_64_IP_M: {
    // Handle ESP_VLD_H_64_IP_M node with MMO
    // Node: (chain, ptr, imm) -> (vec, ptr_out, chain)
    // Instruction: ESP_VLD_H_64_IP (ins GPRPIE:$rs1, offset_256_8:$off2568)
    // Operand order: [rs1, off2568, chain] - instruction operands first, then
    // chain
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      // Direct constant
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      // Load from memory (O0 optimization level)
      // Try to extract constant value from load
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        // Load from FrameIndex - try to find corresponding store with constant
        // value Search through the chain to find a store to this FrameIndex
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                // Found store to same FrameIndex
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          // Fallback: select the load node (will generate register)
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        // Load from non-FrameIndex address - select it
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      // Other node type - select it
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (qu, rs1r, chain)
    // Note: The instruction definition requires QR_H:$qu.
    // The register class will be correctly set by InstrEmitter based on the
    // instruction definition.
    SDVTList VTs = CurDAG->getVTList(MVT::v8i8, XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs1,
    // offset_256_8:$off2568) Order: [instruction operands..., chain]
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    // Mirror ESP_VLD_128_IP_M: pure +xespv2p2 must emit 2P2, not 2.1.
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VLD_H_64_IP_2P2
                       : RISCV::ESP_VLD_H_64_IP;
    MachineSDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(NewNode, {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VLD_H_64_XP_M: {
    // Handle ESP_VLD_H_64_XP_M node with MMO
    // Node: (chain, ptr, reg) -> (vec, ptr_out, chain)
    // Instruction: ESP_VLD_H_64_XP (ins GPRPIE:$rs2, GPRPIE:$rs1)
    // Operand order: [rs2, rs1, chain] - instruction operands first, then chain
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Reg = Node->getOperand(2);

    // getMachineNode will automatically select operands if needed
    // Instruction outputs: (qu, rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(MVT::v8i8, XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs2,
    // GPRPIE:$rs1) Order: [instruction operands..., chain]
    SDValue Ops[] = {Reg, Ptr, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VLD_H_64_XP_2P2
                       : RISCV::ESP_VLD_H_64_XP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VLD_L_64_IP_M: {
    // Handle ESP_VLD_L_64_IP_M node with MMO
    // Node: (chain, ptr, imm) -> (vec, ptr_out, chain)
    // Instruction: ESP_VLD_L_64_IP (ins GPRPIE:$rs1, offset_256_8:$off2568)
    // Operand order: [rs1, off2568, chain] - instruction operands first, then
    // chain
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      // Direct constant
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      // Load from memory (O0 optimization level)
      // Try to extract constant value from load
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        // Load from FrameIndex - try to find corresponding store with constant
        // value Search through the chain to find a store to this FrameIndex
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                // Found store to same FrameIndex
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          // Fallback: select the load node (will generate register)
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        // Load from non-FrameIndex address - select it
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      // Other node type - select it
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (qu, rs1r, chain)
    // Note: The instruction definition requires QR_L:$qu.
    // The register class will be correctly set by InstrEmitter based on the
    // instruction definition.
    SDVTList VTs = CurDAG->getVTList(MVT::v8i8, XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs1,
    // offset_256_8:$off2568) Order: [instruction operands..., chain]
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->getESPReloadL64Opcode();
    MachineSDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(NewNode, {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VLD_L_64_XP_M: {
    // Handle ESP_VLD_L_64_XP_M node with MMO
    // Node: (chain, ptr, reg) -> (vec, ptr_out, chain)
    // Instruction: ESP_VLD_L_64_XP (ins GPRPIE:$rs2, GPRPIE:$rs1)
    // Operand order: [rs2, rs1, chain] - instruction operands first, then chain
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Reg = Node->getOperand(2);

    // getMachineNode will automatically select operands if needed
    // Instruction outputs: (qu, rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(MVT::v8i8, XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs2,
    // GPRPIE:$rs1) Order: [instruction operands..., chain]
    SDValue Ops[] = {Reg, Ptr, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VLD_L_64_XP_2P2
                       : RISCV::ESP_VLD_L_64_XP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VST_H_64_IP_M: {
    // Handle ESP_VST_H_64_IP_M node with MMO
    // Node: (chain, vec, ptr, imm) -> (ptr_out, chain)
    // Instruction: ESP_VST_H_64_IP (ins QR_H:$qu, GPRPIE:$rs1,
    // offset_256_8:$off2568) Operand order: [qu, rs1, off2568, chain] -
    // instruction operands first, then chain
    SDValue Chain = Node->getOperand(0);
    SDValue Vec = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      // Direct constant
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      // Load from memory (O0 optimization level)
      // Try to extract constant value from load
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        // Load from FrameIndex - try to find corresponding store with constant
        // value Search through the chain to find a store to this FrameIndex
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                // Found store to same FrameIndex
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          // Fallback: select the load node (will generate register)
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        // Load from non-FrameIndex address - select it
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      // Other node type - select it
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    SDValue ConstrainedVec = selectESPQR64HalfVec(
        Vec, RISCV::sub_qr_64_hi, getQR64HiExtractIndex(16), DL);

    // Instruction outputs: (rs1r, chain) - chain is needed for mayStore
    // instructions Even though instruction definition only has 1 output,
    // MachineNode needs chain for memory ordering
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins QR_H:$qu,
    // GPRPIE:$rs1, offset_256_8:$off2568) Order: [instruction operands...,
    // chain]
    SDValue Ops[] = {ConstrainedVec, Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VST_H_64_IP_2P2
                       : RISCV::ESP_VST_H_64_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    // ReplaceNode automatically handles all return values: Node(0)->NewNode(0),
    // Node(1)->NewNode(1)
    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VST_H_64_XP_M: {
    // Handle ESP_VST_H_64_XP_M node with MMO
    // Node: (chain, vec, ptr, reg) -> (ptr_out, chain)
    // Instruction: ESP_VST_H_64_XP (ins GPRPIE:$rs2, QR_H:$qu, GPRPIE:$rs1)
    // Operand order: [rs2, qu, rs1, chain] - instruction operands first, then
    // chain
    SDValue Chain = Node->getOperand(0);
    SDValue Vec = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Reg = Node->getOperand(3);

    SDValue ConstrainedVec = selectESPQR64HalfVec(
        Vec, RISCV::sub_qr_64_hi, getQR64HiExtractIndex(16), DL);

    // getMachineNode will automatically select operands if needed
    // Instruction outputs: (rs1r, chain) - chain is needed for mayStore
    // instructions Even though instruction definition only has 1 output,
    // MachineNode needs chain for memory ordering
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs2,
    // QR_H:$qu, GPRPIE:$rs1) Order: [instruction operands..., chain]
    SDValue Ops[] = {Reg, ConstrainedVec, Ptr, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VST_H_64_XP_2P2
                       : RISCV::ESP_VST_H_64_XP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    // ReplaceNode automatically handles all return values: Node(0)->NewNode(0),
    // Node(1)->NewNode(1)
    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VST_L_64_IP_M: {
    // Handle ESP_VST_L_64_IP_M node with MMO
    // Node: (chain, vec, ptr, imm) -> (ptr_out, chain)
    // Instruction: ESP_VST_L_64_IP (ins QR_L:$qu, GPRPIE:$rs1,
    // offset_256_8:$off2568) Operand order: [qu, rs1, off2568, chain] -
    // instruction operands first, then chain
    SDValue Chain = Node->getOperand(0);
    SDValue Vec = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      // Direct constant
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      // Load from memory (O0 optimization level)
      // Try to extract constant value from load
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        // Load from FrameIndex - try to find corresponding store with constant
        // value Search through the chain to find a store to this FrameIndex
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                // Found store to same FrameIndex
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          // Fallback: select the load node (will generate register)
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        // Load from non-FrameIndex address - select it
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      // Other node type - select it
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    SDValue ConstrainedVec = selectESPQR64HalfVec(Vec, RISCV::sub_qr_64, 0, DL);

    // Instruction outputs: (rs1r, chain) - chain is needed for mayStore
    // instructions Even though instruction definition only has 1 output,
    // MachineNode needs chain for memory ordering
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins QR_L:$qu,
    // GPRPIE:$rs1, offset_256_8:$off2568) Order: [instruction operands...,
    // chain]
    SDValue Ops[] = {ConstrainedVec, Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->getESPSpillL64Opcode();
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    // ReplaceNode automatically handles all return values: Node(0)->NewNode(0),
    // Node(1)->NewNode(1)
    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VST_L_64_XP_M: {
    // Handle ESP_VST_L_64_XP_M node with MMO
    // Node: (chain, vec, ptr, reg) -> (ptr_out, chain)
    // Instruction: ESP_VST_L_64_XP (ins GPRPIE:$rs2, QR_L:$qu, GPRPIE:$rs1)
    // Operand order: [rs2, qu, rs1, chain] - instruction operands first, then
    // chain
    SDValue Chain = Node->getOperand(0);
    SDValue Vec = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Reg = Node->getOperand(3);

    SDValue ConstrainedVec = selectESPQR64HalfVec(Vec, RISCV::sub_qr_64, 0, DL);

    // getMachineNode will automatically select operands if needed
    // Instruction outputs: (rs1r, chain) - chain is needed for mayStore
    // instructions Even though instruction definition only has 1 output,
    // MachineNode needs chain for memory ordering
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs2,
    // QR_L:$qu, GPRPIE:$rs1) Order: [instruction operands..., chain]
    SDValue Ops[] = {Reg, ConstrainedVec, Ptr, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_VST_L_64_XP_2P2
                       : RISCV::ESP_VST_L_64_XP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    // ReplaceNode automatically handles all return values: Node(0)->NewNode(0),
    // Node(1)->NewNode(1)
    ReplaceNode(Node, NewNode);
    return true;
  }
  case ISD::EXTRACT_VECTOR_ELT: {
    // Handle extract_vector_elt from ESP_VLD_128_IP_M multi-return node
    SDValue Vec = Node->getOperand(0);
    SDValue Idx = Node->getOperand(1);

    // Check if Vec is the first result of ESP_VLD_128_IP_M
    if (Vec.getOpcode() == RISCVISD::ESP_VLD_128_IP_M && Vec.getResNo() == 0) {
      SDNode *VLDNode = Vec.getNode();
      SDValue Ptr = VLDNode->getOperand(1);
      SDValue Imm = VLDNode->getOperand(2);

      // First, match ESP_VLD_128_IP instruction
      if (auto *ImmC = dyn_cast<ConstantSDNode>(Imm)) {
        int64_t ImmVal = ImmC->getSExtValue();
        // Check if ImmVal is a valid offset_256_16 immediate
        if (ImmVal >= -2048 && ImmVal <= 2032 && (ImmVal % 16 == 0)) {
          // Create ESP_VLD_128_IP instruction
          SDValue Ops[] = {Ptr, Imm};
          unsigned Opc = Subtarget->useESPV2P2Instructions()
                             ? RISCV::ESP_VLD_128_IP_2P2
                             : RISCV::ESP_VLD_128_IP;
          MachineSDNode *VLDInst = CurDAG->getMachineNode(
              Opc, DL, CurDAG->getVTList(MVT::v16i8, MVT::i32, MVT::Other),
              Ops);
          // Copy memory references from the original node
          if (auto *MemNode = dyn_cast<MemSDNode>(VLDNode)) {
            CurDAG->setNodeMemRefs(VLDInst, {MemNode->getMemOperand()});
          }

          // Replace the Vec operand with the instruction's vector output
          SDValue VecResult = SDValue(VLDInst, 0);
          SDValue NewExtract =
              CurDAG->getNode(ISD::EXTRACT_VECTOR_ELT, DL,
                              Node->getValueType(0), VecResult, Idx);
          ReplaceNode(Node, NewExtract.getNode());
          return true;
        }
      }
    }
    break;
  }
  case RISCVISD::ESP_ST_QACC_L_L_128_IP_M: {
    // Handle ESP_ST_QACC_L_L_128_IP_M node - same as esp.vst.128.ip
    // Node: (chain, qacc_l, ptr, imm) -> (ptr_out, chain)
    // Instruction: ESP_ST_QACC_L_L_128_IP (ins QACC_L:$src, GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue QACCL = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    SDValue Ops[] = {QACCL, Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_ST_QACC_L_L_128_IP_2P2
                       : RISCV::ESP_ST_QACC_L_L_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_ST_QACC_H_H_128_IP_M: {
    // Handle ESP_ST_QACC_H_H_128_IP_M node - same as esp.vst.128.ip
    // Node: (chain, qacc_h, ptr, imm) -> (ptr_out, chain)
    // Instruction: ESP_ST_QACC_H_H_128_IP (ins QACC_H_HIGH:$src, GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue QACCH = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (rs1r, chain)
    // Use XLenVT to match ESP_VST_128_IP_M pattern - consistent with
    // esp.vst.128.ip
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins QACC_H_HIGH:$src,
    // GPRPIE:$rs1, offset_256_16:$off25616)
    SDValue Ops[] = {QACCH, Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_ST_QACC_H_H_128_IP_2P2
                       : RISCV::ESP_ST_QACC_H_H_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_XACC_M:
  case RISCVISD::ESP_VMULAS_S8_XACC_M:
  case RISCVISD::ESP_VMULAS_U16_XACC_M:
  case RISCVISD::ESP_VMULAS_U8_XACC_M:
  case RISCVISD::ESP_VMULAS_S16_XACC_PIE22:
  case RISCVISD::ESP_VMULAS_S8_XACC_PIE22:
  case RISCVISD::ESP_VMULAS_U16_XACC_PIE22:
  case RISCVISD::ESP_VMULAS_U8_XACC_PIE22: {
    // Handle ESP_VMULAS_*_XACC_M nodes - Mixed model: XACC as {i32 low, i32
    // high} SDNode: (xacc_low_in, xacc_high_in, qx, qy) -> (xacc_low_out,
    // xacc_high_out) Instruction: ESP_VMULAS_*_XACC (ins XACC_LOW:$xacc_low_in,
    // XACC_HIGH:$xacc_high_in, QR:$qx, QR:$qy)
    //              (outs XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out)
    SDValue XACCLowIn = Node->getOperand(0);
    SDValue XACCHighIn = Node->getOperand(1);
    SDValue QX = Node->getOperand(2);
    SDValue QY = Node->getOperand(3);
    bool Is2P2Node = Opcode == RISCVISD::ESP_VMULAS_S16_XACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VMULAS_S8_XACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VMULAS_U16_XACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VMULAS_U8_XACC_PIE22;
    SDValue Sat = Is2P2Node ? Node->getOperand(4) : SDValue();

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_XACC_M:
      Opc = RISCV::ESP_VMULAS_S16_XACC;
      break;
    case RISCVISD::ESP_VMULAS_S8_XACC_M:
      Opc = RISCV::ESP_VMULAS_S8_XACC;
      break;
    case RISCVISD::ESP_VMULAS_U16_XACC_M:
      Opc = RISCV::ESP_VMULAS_U16_XACC;
      break;
    case RISCVISD::ESP_VMULAS_U8_XACC_M:
      Opc = RISCV::ESP_VMULAS_U8_XACC;
      break;
    case RISCVISD::ESP_VMULAS_S16_XACC_PIE22:
      Opc = RISCV::ESP_VMULAS_S16_XACC_2P2;
      break;
    case RISCVISD::ESP_VMULAS_S8_XACC_PIE22:
      Opc = RISCV::ESP_VMULAS_S8_XACC_2P2;
      break;
    case RISCVISD::ESP_VMULAS_U16_XACC_PIE22:
      Opc = RISCV::ESP_VMULAS_U16_XACC_2P2;
      break;
    case RISCVISD::ESP_VMULAS_U8_XACC_PIE22:
      Opc = RISCV::ESP_VMULAS_U8_XACC_2P2;
      break;
    }

    SDVTList VTs = CurDAG->getVTList(MVT::i32, MVT::i32);
    SDValue OpsLegacy[] = {XACCLowIn, XACCHighIn, QX, QY};
    SDValue Ops2P2[] = {XACCLowIn, XACCHighIn, QX, QY, Sat};
    SDNode *NewNode = CurDAG->getMachineNode(
        Opc, DL, VTs,
        Is2P2Node ? ArrayRef<SDValue>(Ops2P2) : ArrayRef<SDValue>(OpsLegacy));

    // Replace uses
    ReplaceUses(SDValue(Node, 0), SDValue(NewNode, 0)); // XACC Low
    ReplaceUses(SDValue(Node, 1), SDValue(NewNode, 1)); // XACC High

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRS_S_XACC_M:
  case RISCVISD::ESP_SRS_U_XACC_M:
  case RISCVISD::ESP_SRS_S_XACC_PIE22:
  case RISCVISD::ESP_SRS_U_XACC_PIE22: {
    // Handle ESP_SRS_*_XACC nodes - Mixed model: XACC as {i32 low, i32 high}
    // SDNode: (xacc_high_in, xacc_low_in, shift_amount[, sat, rm]) ->
    // (saturated_value, new_xacc_high, new_xacc_low)
    SDValue XACCHighIn = Node->getOperand(0);
    SDValue XACCLowIn = Node->getOperand(1);
    SDValue ShiftAmount = Node->getOperand(2);
    bool Is2P2Node = Opcode == RISCVISD::ESP_SRS_S_XACC_PIE22 ||
                     Opcode == RISCVISD::ESP_SRS_U_XACC_PIE22;
    SDValue Sat = Is2P2Node ? Node->getOperand(3) : SDValue();
    SDValue Rm = Is2P2Node ? Node->getOperand(4) : SDValue();

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_SRS_S_XACC_M:
      Opc = RISCV::ESP_SRS_S_XACC;
      break;
    case RISCVISD::ESP_SRS_U_XACC_M:
      Opc = RISCV::ESP_SRS_U_XACC;
      break;
    case RISCVISD::ESP_SRS_S_XACC_PIE22:
      Opc = RISCV::ESP_SRS_S_XACC_2P2;
      break;
    case RISCVISD::ESP_SRS_U_XACC_PIE22:
      Opc = RISCV::ESP_SRS_U_XACC_2P2;
      break;
    }

    SDVTList VTs = CurDAG->getVTList(MVT::i32, MVT::i32, MVT::i32);
    SDValue OpsLegacy[] = {XACCLowIn, XACCHighIn, ShiftAmount};
    SDValue Ops2P2[] = {XACCLowIn, XACCHighIn, ShiftAmount, Sat, Rm};
    SDNode *NewNode = CurDAG->getMachineNode(
        Opc, DL, VTs,
        Is2P2Node ? ArrayRef<SDValue>(Ops2P2) : ArrayRef<SDValue>(OpsLegacy));

    ReplaceUses(SDValue(Node, 0), SDValue(NewNode, 0));
    if (Is2P2Node) {
      ReplaceUses(SDValue(Node, 1), SDValue(NewNode, 1));
      ReplaceUses(SDValue(Node, 2), SDValue(NewNode, 2));
    } else {
      ReplaceUses(SDValue(Node, 1), SDValue(NewNode, 2));
      ReplaceUses(SDValue(Node, 2), SDValue(NewNode, 1));
    }

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_XACC_LD_IP_M:
  case RISCVISD::ESP_VMULAS_S8_XACC_LD_IP_M:
  case RISCVISD::ESP_VMULAS_U16_XACC_LD_IP_M:
  case RISCVISD::ESP_VMULAS_U8_XACC_LD_IP_M: {
    // Handle ESP_VMULAS_*_XACC_LD_IP_M nodes - Mixed model: XACC as {i32 low,
    // i32 high} SDNode: (chain, xacc_low_in, xacc_high_in, qx, qy, ptr, offset)
    // -> (qu, ptr, xacc_low_out, xacc_high_out, chain, glue) Instruction:
    // ESP_VMULAS_*_XACC_LD_IP (ins XACC_LOW:$xacc_low_in,
    // XACC_HIGH:$xacc_high_in, QR:$qx, QR:$qy, GPRPIE:$rs1,
    // offset_16_16:$off1616)
    //              (outs QR:$qu, GPRPIE:$rs1r, XACC_LOW:$xacc_low_out,
    //              XACC_HIGH:$xacc_high_out)
    SDValue Chain = Node->getOperand(0);
    SDValue XACCLowIn = Node->getOperand(1);
    SDValue XACCHighIn = Node->getOperand(2);
    SDValue QX = Node->getOperand(3);
    SDValue QY = Node->getOperand(4);
    SDValue Ptr = Node->getOperand(5);
    SDValue Offset = Node->getOperand(6);

    // Select instruction opcode
    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_XACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_S16_XACC_LD_IP;
      break;
    case RISCVISD::ESP_VMULAS_S8_XACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_S8_XACC_LD_IP;
      break;
    case RISCVISD::ESP_VMULAS_U16_XACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_U16_XACC_LD_IP;
      break;
    case RISCVISD::ESP_VMULAS_U8_XACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_U8_XACC_LD_IP;
      break;
    }

    // Check immediate operand
    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    // Validate range: [-128, 112], step 16
    if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
      SelectCode(Node);
      return true;
    }

    // Build VTList: (qu, rs1r, xacc_low_out, xacc_high_out, chain, glue)
    SmallVector<EVT, 6> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::i32);   // xacc_low_out
    VTs.push_back(MVT::i32);   // xacc_high_out
    VTs.push_back(MVT::Other); // chain
    VTs.push_back(MVT::Glue);  // glue
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list: (xacc_low_in, xacc_high_in, qx, qy, ptr, offset,
    // chain, glue)
    SmallVector<SDValue, 8> Ops;
    Ops.push_back(XACCLowIn);
    Ops.push_back(XACCHighIn);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    Ops.push_back(CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT));
    Ops.push_back(Chain);
    if (Node->getGluedNode()) {
      Ops.push_back(Node->getOperand(Node->getNumOperands() - 1));
    }

    // Create machine instruction node
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy memory operand information
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(InstNode), {MMO});
    }

    // Replace uses
    // SDNode: (qu, ptr, xacc_low, xacc_high, chain, glue)
    // Instruction: (qu, rs1r, xacc_low, xacc_high, chain, glue)
    ReplaceUses(SDValue(Node, 0), SDValue(InstNode, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(InstNode, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(InstNode, 2)); // xacc_low
    ReplaceUses(SDValue(Node, 3), SDValue(InstNode, 3)); // xacc_high
    ReplaceUses(SDValue(Node, 4), SDValue(InstNode, 4)); // chain
    if (Node->getValueType(Node->getNumValues() - 1) == MVT::Glue) {
      ReplaceUses(SDValue(Node, Node->getNumValues() - 1),
                  SDValue(InstNode, 5));
    }

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_XACC_LD_XP_M:
  case RISCVISD::ESP_VMULAS_S8_XACC_LD_XP_M:
  case RISCVISD::ESP_VMULAS_U16_XACC_LD_XP_M:
  case RISCVISD::ESP_VMULAS_U8_XACC_LD_XP_M: {
    // Handle ESP_VMULAS_*_XACC_LD_XP_M nodes - Mixed model: XACC as {i32 low,
    // i32 high} SDNode: (chain, xacc_low_in, xacc_high_in, qx, qy, ptr, rs2) ->
    // (qu, ptr, xacc_low_out, xacc_high_out, chain, glue) Instruction:
    // ESP_VMULAS_*_XACC_LD_XP (ins XACC_LOW:$xacc_low_in,
    // XACC_HIGH:$xacc_high_in, GPRPIE:$rs2, QR:$qx, QR:$qy, GPRPIE:$rs1)
    //              (outs QR:$qu, GPRPIE:$rs1r, XACC_LOW:$xacc_low_out,
    //              XACC_HIGH:$xacc_high_out)
    SDValue Chain = Node->getOperand(0);
    SDValue XACCLowIn = Node->getOperand(1);
    SDValue XACCHighIn = Node->getOperand(2);
    SDValue QX = Node->getOperand(3);
    SDValue QY = Node->getOperand(4);
    SDValue Ptr = Node->getOperand(5);
    SDValue Rs2 = Node->getOperand(6);

    // Select instruction opcode
    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_XACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_S16_XACC_LD_XP;
      break;
    case RISCVISD::ESP_VMULAS_S8_XACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_S8_XACC_LD_XP;
      break;
    case RISCVISD::ESP_VMULAS_U16_XACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_U16_XACC_LD_XP;
      break;
    case RISCVISD::ESP_VMULAS_U8_XACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_U8_XACC_LD_XP;
      break;
    }

    // Build VTList: (qu, rs1r, xacc_low_out, xacc_high_out, chain, glue)
    SmallVector<EVT, 6> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::i32);   // xacc_low_out
    VTs.push_back(MVT::i32);   // xacc_high_out
    VTs.push_back(MVT::Other); // chain
    VTs.push_back(MVT::Glue);  // glue
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list: (xacc_low_in, xacc_high_in, rs2, qx, qy, ptr, chain,
    // glue)
    SmallVector<SDValue, 8> Ops;
    Ops.push_back(XACCLowIn);
    Ops.push_back(XACCHighIn);
    Ops.push_back(Rs2);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    Ops.push_back(Chain);
    if (Node->getGluedNode()) {
      Ops.push_back(Node->getOperand(Node->getNumOperands() - 1));
    }

    // Create machine instruction node
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy memory operand information
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(InstNode), {MMO});
    }

    // Replace uses
    ReplaceUses(SDValue(Node, 0), SDValue(InstNode, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(InstNode, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(InstNode, 2)); // xacc_low
    ReplaceUses(SDValue(Node, 3), SDValue(InstNode, 3)); // xacc_high
    ReplaceUses(SDValue(Node, 4), SDValue(InstNode, 4)); // chain
    if (Node->getValueType(Node->getNumValues() - 1) == MVT::Glue) {
      ReplaceUses(SDValue(Node, Node->getNumValues() - 1),
                  SDValue(InstNode, 5));
    }

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_XACC_ST_IP_M:
  case RISCVISD::ESP_VMULAS_S8_XACC_ST_IP_M:
  case RISCVISD::ESP_VMULAS_U16_XACC_ST_IP_M:
  case RISCVISD::ESP_VMULAS_U8_XACC_ST_IP_M: {
    // Handle ESP_VMULAS_*_XACC_ST_IP_M nodes - Mixed model: XACC as {i32 low,
    // i32 high} SDNode: (chain, xacc_low_in, xacc_high_in, qu, qx, qy, ptr,
    // offset) -> (ptr, xacc_low_out, xacc_high_out, chain, glue) Instruction:
    // ESP_VMULAS_*_XACC_ST_IP (ins XACC_LOW:$xacc_low_in,
    // XACC_HIGH:$xacc_high_in, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1,
    // offset_16_16:$off1616)
    //              (outs GPRPIE:$rs1r, XACC_LOW:$xacc_low_out,
    //              XACC_HIGH:$xacc_high_out)
    SDValue Chain = Node->getOperand(0);
    SDValue XACCLowIn = Node->getOperand(1);
    SDValue XACCHighIn = Node->getOperand(2);
    SDValue QU = Node->getOperand(3);
    SDValue QX = Node->getOperand(4);
    SDValue QY = Node->getOperand(5);
    SDValue Ptr = Node->getOperand(6);
    SDValue Offset = Node->getOperand(7);

    // Select instruction opcode
    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_XACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_S16_XACC_ST_IP;
      break;
    case RISCVISD::ESP_VMULAS_S8_XACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_S8_XACC_ST_IP;
      break;
    case RISCVISD::ESP_VMULAS_U16_XACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_U16_XACC_ST_IP;
      break;
    case RISCVISD::ESP_VMULAS_U8_XACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_U8_XACC_ST_IP;
      break;
    }

    // Check immediate operand
    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    // Validate range: [-128, 112], step 16
    if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
      SelectCode(Node);
      return true;
    }

    // Build VTList: (rs1r, xacc_low_out, xacc_high_out, chain, glue)
    SmallVector<EVT, 5> VTs;
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::i32);   // xacc_low_out
    VTs.push_back(MVT::i32);   // xacc_high_out
    VTs.push_back(MVT::Other); // chain
    VTs.push_back(MVT::Glue);  // glue
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list: (xacc_low_in, xacc_high_in, qx, qy, qu, ptr, offset,
    // chain, glue)
    SmallVector<SDValue, 9> Ops;
    Ops.push_back(XACCLowIn);
    Ops.push_back(XACCHighIn);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(QU);
    Ops.push_back(Ptr);
    Ops.push_back(CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT));
    Ops.push_back(Chain);
    if (Node->getGluedNode()) {
      Ops.push_back(Node->getOperand(Node->getNumOperands() - 1));
    }

    // Create machine instruction node
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy memory operand information
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(InstNode), {MMO});
    }

    // Replace uses
    // SDNode: (ptr, xacc_low, xacc_high, chain, glue)
    // Instruction: (rs1r, xacc_low, xacc_high, chain, glue)
    ReplaceUses(SDValue(Node, 0), SDValue(InstNode, 0)); // ptr
    ReplaceUses(SDValue(Node, 1), SDValue(InstNode, 1)); // xacc_low
    ReplaceUses(SDValue(Node, 2), SDValue(InstNode, 2)); // xacc_high
    ReplaceUses(SDValue(Node, 3), SDValue(InstNode, 3)); // chain
    if (Node->getValueType(Node->getNumValues() - 1) == MVT::Glue) {
      ReplaceUses(SDValue(Node, Node->getNumValues() - 1),
                  SDValue(InstNode, 4));
    }

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_XACC_ST_XP_M:
  case RISCVISD::ESP_VMULAS_S8_XACC_ST_XP_M:
  case RISCVISD::ESP_VMULAS_U16_XACC_ST_XP_M:
  case RISCVISD::ESP_VMULAS_U8_XACC_ST_XP_M: {
    // Handle ESP_VMULAS_*_XACC_ST_XP_M nodes - Mixed model: XACC as {i32 low,
    // i32 high} SDNode: (chain, xacc_low_in, xacc_high_in, qu, qx, qy, ptr,
    // rs2) -> (ptr, xacc_low_out, xacc_high_out, chain, glue) Instruction:
    // ESP_VMULAS_*_XACC_ST_XP (ins XACC_LOW:$xacc_low_in,
    // XACC_HIGH:$xacc_high_in, GPRPIE:$rs2, QR:$qx, QR:$qy, QR:$qu,
    // GPRPIE:$rs1)
    //              (outs GPRPIE:$rs1r, XACC_LOW:$xacc_low_out,
    //              XACC_HIGH:$xacc_high_out)
    SDValue Chain = Node->getOperand(0);
    SDValue XACCLowIn = Node->getOperand(1);
    SDValue XACCHighIn = Node->getOperand(2);
    SDValue QU = Node->getOperand(3);
    SDValue QX = Node->getOperand(4);
    SDValue QY = Node->getOperand(5);
    SDValue Ptr = Node->getOperand(6);
    SDValue Rs2 = Node->getOperand(7);

    // Select instruction opcode
    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_XACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_S16_XACC_ST_XP;
      break;
    case RISCVISD::ESP_VMULAS_S8_XACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_S8_XACC_ST_XP;
      break;
    case RISCVISD::ESP_VMULAS_U16_XACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_U16_XACC_ST_XP;
      break;
    case RISCVISD::ESP_VMULAS_U8_XACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_U8_XACC_ST_XP;
      break;
    }

    // Build VTList: (rs1r, xacc_low_out, xacc_high_out, chain, glue)
    SmallVector<EVT, 5> VTs;
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::i32);   // xacc_low_out
    VTs.push_back(MVT::i32);   // xacc_high_out
    VTs.push_back(MVT::Other); // chain
    VTs.push_back(MVT::Glue);  // glue
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list: (xacc_low_in, xacc_high_in, rs2, qx, qy, qu, ptr,
    // chain, glue)
    SmallVector<SDValue, 9> Ops;
    Ops.push_back(XACCLowIn);
    Ops.push_back(XACCHighIn);
    Ops.push_back(Rs2);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(QU);
    Ops.push_back(Ptr);
    Ops.push_back(Chain);
    if (Node->getGluedNode()) {
      Ops.push_back(Node->getOperand(Node->getNumOperands() - 1));
    }

    // Create machine instruction node
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy memory operand information
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(InstNode), {MMO});
    }

    // Replace uses
    ReplaceUses(SDValue(Node, 0), SDValue(InstNode, 0)); // ptr
    ReplaceUses(SDValue(Node, 1), SDValue(InstNode, 1)); // xacc_low
    ReplaceUses(SDValue(Node, 2), SDValue(InstNode, 2)); // xacc_high
    ReplaceUses(SDValue(Node, 3), SDValue(InstNode, 3)); // chain
    if (Node->getValueType(Node->getNumValues() - 1) == MVT::Glue) {
      ReplaceUses(SDValue(Node, Node->getNumValues() - 1),
                  SDValue(InstNode, 4));
    }

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_ST_S_XACC_IP_M:
  case RISCVISD::ESP_ST_U_XACC_IP_M: {
    // Handle ESP_ST_S_XACC_IP_M and ESP_ST_U_XACC_IP_M nodes
    // Custom instruction selection needed because XACC_LOW/XACC_HIGH have only
    // one physical register This ensures virtual registers are correctly passed
    // to register allocator
    SDValue Chain = Node->getOperand(0);
    SDValue XACCLowIn = Node->getOperand(1);
    SDValue XACCHighIn = Node->getOperand(2);
    SDValue Ptr = Node->getOperand(3);
    SDValue Offset = Node->getOperand(4);

    // Select instruction opcode
    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_ST_S_XACC_IP_M:
      Opc = Subtarget->useESPV2P2Instructions() ? RISCV::ESP_ST_S_XACC_IP_2P2
                                                : RISCV::ESP_ST_S_XACC_IP;
      break;
    case RISCVISD::ESP_ST_U_XACC_IP_M:
      Opc = Subtarget->useESPV2P2Instructions() ? RISCV::ESP_ST_U_XACC_IP_2P2
                                                : RISCV::ESP_ST_U_XACC_IP;
      break;
    }

    // Check immediate operand: extract constant value if possible
    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      // If offset is not a constant, we cannot select this instruction
      // (ESP_ST_S_XACC_IP only accepts immediate offsets)
      SelectCode(Node);
      return true;
    }

    // Verify immediate range: [-1024, 1016], step 8 (ESP32P4 hardware
    // limitation)
    if (ImmVal < -1024 || ImmVal > 1016 || (ImmVal % 8) != 0) {
      SelectCode(Node);
      return true;
    }

    // Build MachineSDNode
    // Result types: [Ptr, XACC_LO (passthru), XACC_HI (passthru), Chain,
    // Glue(optional)]
    SmallVector<EVT, 5> VTs = {XLenVT, MVT::i32, MVT::i32, MVT::Other,
                               MVT::Glue};
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list
    // Note: Operand order must match instruction definition: (ins
    // XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1,
    // offset_256_8:$off2568)
    SmallVector<SDValue, 6> Ops = {
        XACCLowIn, XACCHighIn, Ptr,
        CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT), Chain};

    // Safely handle Glue operand (fix potential out-of-bounds access)
    // Node->getNumOperands() includes Chain, inputs, and optional Glue
    // If Glue exists, it's always the last operand
    if (Node->getGluedNode()) {
      Ops.push_back(Node->getOperand(Node->getNumOperands() - 1));
    }

    // Create machine instruction node
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy memory operand information (MemOperand) to preserve alias analysis
    // info
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(InstNode), {MMO});
    }

    // Extract results from instruction
    // Original Node result order: 0:Ptr, 1:XACCLo (passthru), 2:XACCHi
    // (passthru), 3:Chain, (4:Glue)
    SDValue PtrOut = SDValue(InstNode, 0);
    SDValue XACCLowOut = SDValue(InstNode, 1);
    SDValue XACCHighOut = SDValue(InstNode, 2);
    SDValue InstChain = SDValue(InstNode, 3);
    SDValue InstGlue = SDValue(InstNode, 4);

    // Replace uses
    ReplaceUses(SDValue(Node, 0), PtrOut);      // Ptr
    ReplaceUses(SDValue(Node, 1), XACCLowOut);  // XACC Low (passthru)
    ReplaceUses(SDValue(Node, 2), XACCHighOut); // XACC High (passthru)
    ReplaceUses(SDValue(Node, 3), InstChain);   // Chain

    // If original node produced Glue, replace it too
    if (Node->getValueType(Node->getNumValues() - 1) == MVT::Glue) {
      ReplaceUses(SDValue(Node, Node->getNumValues() - 1), InstGlue);
    }

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_ZERO_QACC_M: {
    // Handle ESP_ZERO_QACC_M node
    // Node: (chain) -> (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH,
    // chain, glue) Instruction outputs: 4x128-bit subregisters for precise
    // modeling
    SDValue Chain = Node->getOperand(0);

    // Instruction outputs: (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH,
    // Chain, Glue)
    SmallVector<EVT, 6> VTs = {MVT::v16i8, MVT::v16i8, MVT::v16i8,
                               MVT::v16i8, MVT::Other, MVT::Glue};
    SDVTList VTList = CurDAG->getVTList(VTs);
    SDValue Ops[] = {Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_ZERO_QACC_2P2
                       : RISCV::ESP_ZERO_QACC;
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Extract results from instruction
    SDValue QaccLLow = SDValue(InstNode, 0);  // Result 0: QACC_L[127:0]
    SDValue QaccLHigh = SDValue(InstNode, 1); // Result 1: QACC_L[255:128]
    SDValue QaccHLow = SDValue(InstNode, 2);  // Result 2: QACC_H[127:0]
    SDValue QaccHHigh = SDValue(InstNode, 3); // Result 3: QACC_H[255:128]
    SDValue InstChain = SDValue(InstNode, 4);
    SDValue InstGlue = SDValue(InstNode, 5);

    // SDNode returns (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH, Chain,
    // Glue) - 6 values total ReplaceUses must match the order
    ReplaceUses(SDValue(Node, 0), QaccLLow);  // QACC_L_LOW (Result 0)
    ReplaceUses(SDValue(Node, 1), QaccLHigh); // QACC_L_HIGH (Result 1)
    ReplaceUses(SDValue(Node, 2), QaccHLow);  // QACC_H_LOW (Result 2)
    ReplaceUses(SDValue(Node, 3), QaccHHigh); // QACC_H_HIGH (Result 3)
    ReplaceUses(SDValue(Node, 4), InstChain); // Chain
    ReplaceUses(SDValue(Node, 5), InstGlue);  // Glue
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_ZERO_XACC_M: {
    // Handle ESP_ZERO_XACC_M node - Mixed model: XACC as {i32 low, i32 high}
    // Node: (chain) -> (i32 xacc_low=0, i32 xacc_high=0, chain, glue)
    // Instruction outputs: XACC_LOW and XACC_HIGH (both set to 0 by hardware)
    SDValue Chain = Node->getOperand(0);

    // Instruction outputs: (XACC_LOW, XACC_HIGH, Chain, Glue)
    // Note: getMachineNode will automatically add Chain and Glue outputs
    // even if instruction definition only has 2 explicit outputs
    SmallVector<EVT, 4> VTs = {MVT::i32, MVT::i32, MVT::Other, MVT::Glue};
    SDVTList VTList = CurDAG->getVTList(VTs);
    SDValue Ops[] = {Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_ZERO_XACC_2P2
                       : RISCV::ESP_ZERO_XACC;
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Extract results from instruction
    SDValue XACCLow =
        SDValue(InstNode, 0); // Result 0: XACC_LOW (i32, set to 0)
    SDValue XACCHigh =
        SDValue(InstNode, 1); // Result 1: XACC_HIGH (i32, set to 0)
    SDValue InstChain = SDValue(InstNode, 2);
    SDValue InstGlue = SDValue(InstNode, 3);

    // SDNode returns (XACC_LOW, XACC_HIGH, Chain, Glue) - 4 values total
    // ReplaceUses must match the order
    ReplaceUses(SDValue(Node, 0), XACCLow);   // XACC_LOW (Result 0)
    ReplaceUses(SDValue(Node, 1), XACCHigh);  // XACC_HIGH (Result 1)
    ReplaceUses(SDValue(Node, 2), InstChain); // Chain
    ReplaceUses(SDValue(Node, 3), InstGlue);  // Glue
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_S16_QACC_M: {
    // Handle ESP_SRCMB_S16_QACC_M node
    // SDNode returns: v8i16 (qu)
    // SDNode operands: (v0, v1, v2, v3, rs1, sel2) - QACC as 4x128-bit explicit
    // phantom operands v0: QACC_L[127:0], v1: QACC_L[255:128], v2:
    // QACC_H[127:0], v3: QACC_H[255:128]
    SDValue V0 = Node->getOperand(0);   // QACC_L[127:0] phantom operand
    SDValue V1 = Node->getOperand(1);   // QACC_L[255:128] phantom operand
    SDValue V2 = Node->getOperand(2);   // QACC_H[127:0] phantom operand
    SDValue V3 = Node->getOperand(3);   // QACC_H[255:128] phantom operand
    SDValue RS1 = Node->getOperand(4);  // Shift amount
    SDValue Sel2 = Node->getOperand(5); // Saturation select

    unsigned Opc = RISCV::ESP_SRCMB_S16_QACC;

    // Instruction outputs: QR:$qu
    // Instruction inputs: QR:$v0, QR:$v1, QR:$v2, QR:$v3 (4x128-bit phantom
    // operands), GPRPIE:$rs1, select_2:$sel2 Phantom operands are not shown in
    // assembly string but are used for data flow tracking
    SDVTList VTList = CurDAG->getVTList(MVT::v8i16);
    // Operand order: [v0, v1, v2, v3, rs1, sel2] - matches instruction
    // definition
    SDValue Ops[] = {V0, V1, V2, V3, RS1, Sel2};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Extract explicit output from instruction
    SDValue QU = SDValue(Res, 0); // qu output (Result 0)

    ReplaceUses(SDValue(Node, 0), QU); // qu -> Node output 0
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_S8_QACC_M: {
    // Handle ESP_SRCMB_S8_QACC_M node
    // SDNode returns: v16i8 (qu)
    // SDNode operands: (v0, v1, v2, v3, rs1, sel2) - QACC as 4x128-bit explicit
    // phantom operands
    SDValue V0 = Node->getOperand(0);   // QACC_L[127:0] phantom operand
    SDValue V1 = Node->getOperand(1);   // QACC_L[255:128] phantom operand
    SDValue V2 = Node->getOperand(2);   // QACC_H[127:0] phantom operand
    SDValue V3 = Node->getOperand(3);   // QACC_H[255:128] phantom operand
    SDValue RS1 = Node->getOperand(4);  // Shift amount
    SDValue Sel2 = Node->getOperand(5); // Saturation select

    unsigned Opc = RISCV::ESP_SRCMB_S8_QACC;

    SDVTList VTList = CurDAG->getVTList(MVT::v16i8);
    SDValue Ops[] = {V0, V1, V2, V3, RS1, Sel2};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    SDValue QU = SDValue(Res, 0); // qu output (Result 0)

    ReplaceUses(SDValue(Node, 0), QU); // qu -> Node output 0
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_U16_QACC_M: {
    // Handle ESP_SRCMB_U16_QACC_M node
    // SDNode returns: v8i16 (qu)
    // SDNode operands: (v0, v1, v2, v3, rs1, sel2) - QACC as 4x128-bit explicit
    // phantom operands
    SDValue V0 = Node->getOperand(0);   // QACC_L[127:0] phantom operand
    SDValue V1 = Node->getOperand(1);   // QACC_L[255:128] phantom operand
    SDValue V2 = Node->getOperand(2);   // QACC_H[127:0] phantom operand
    SDValue V3 = Node->getOperand(3);   // QACC_H[255:128] phantom operand
    SDValue RS1 = Node->getOperand(4);  // Shift amount
    SDValue Sel2 = Node->getOperand(5); // Saturation select

    unsigned Opc = RISCV::ESP_SRCMB_U16_QACC;

    SDVTList VTList = CurDAG->getVTList(MVT::v8i16);
    SDValue Ops[] = {V0, V1, V2, V3, RS1, Sel2};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    SDValue QU = SDValue(Res, 0); // qu output (Result 0)

    ReplaceUses(SDValue(Node, 0), QU); // qu -> Node output 0
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_U8_QACC_M: {
    // Handle ESP_SRCMB_U8_QACC_M node
    // SDNode returns: v16i8 (qu)
    // SDNode operands: (v0, v1, v2, v3, rs1, sel2) - QACC as 4x128-bit explicit
    // phantom operands
    SDValue V0 = Node->getOperand(0);   // QACC_L[127:0] phantom operand
    SDValue V1 = Node->getOperand(1);   // QACC_L[255:128] phantom operand
    SDValue V2 = Node->getOperand(2);   // QACC_H[127:0] phantom operand
    SDValue V3 = Node->getOperand(3);   // QACC_H[255:128] phantom operand
    SDValue RS1 = Node->getOperand(4);  // Shift amount
    SDValue Sel2 = Node->getOperand(5); // Saturation select

    unsigned Opc = RISCV::ESP_SRCMB_U8_QACC;

    SDVTList VTList = CurDAG->getVTList(MVT::v16i8);
    SDValue Ops[] = {V0, V1, V2, V3, RS1, Sel2};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    SDValue QU = SDValue(Res, 0); // qu output (Result 0)

    ReplaceUses(SDValue(Node, 0), QU); // qu -> Node output 0
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_S16_Q_QACC_M: {
    // Handle ESP_SRCMB_S16_Q_QACC_M node
    // SDNode returns: v8i16 (qu)
    // SDNode operands: (v0, v1, v2, v3, qw, sel2) - QACC as 4x128-bit explicit
    // phantom operands v0: QACC_L[127:0], v1: QACC_L[255:128], v2:
    // QACC_H[127:0], v3: QACC_H[255:128]
    SDValue V0 = Node->getOperand(0);   // QACC_L[127:0] phantom operand
    SDValue V1 = Node->getOperand(1);   // QACC_L[255:128] phantom operand
    SDValue V2 = Node->getOperand(2);   // QACC_H[127:0] phantom operand
    SDValue V3 = Node->getOperand(3);   // QACC_H[255:128] phantom operand
    SDValue QW = Node->getOperand(4);   // Shift amounts vector
    SDValue Sel2 = Node->getOperand(5); // Saturation select

    unsigned Opc = RISCV::ESP_SRCMB_S16_Q_QACC;

    // Instruction outputs: QR:$qu
    // Instruction inputs: QR:$v0, QR:$v1, QR:$v2, QR:$v3 (4x128-bit phantom
    // operands), QR:$qw, select_2:$sel2 Phantom operands are not shown in
    // assembly string but are used for data flow tracking
    SDVTList VTList = CurDAG->getVTList(MVT::v8i16);
    // Operand order: [v0, v1, v2, v3, qw, sel2] - matches instruction
    // definition
    SDValue Ops[] = {V0, V1, V2, V3, QW, Sel2};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Extract explicit output from instruction
    SDValue QU = SDValue(Res, 0); // qu output (Result 0)

    ReplaceUses(SDValue(Node, 0), QU); // qu -> Node output 0
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_S8_Q_QACC_M: {
    // Handle ESP_SRCMB_S8_Q_QACC_M node
    // SDNode returns: v16i8 (qu)
    // SDNode operands: (v0, v1, v2, v3, qw, sel2) - QACC as 4x128-bit explicit
    // phantom operands v0: QACC_L[127:0], v1: QACC_L[255:128], v2:
    // QACC_H[127:0], v3: QACC_H[255:128]
    SDValue V0 = Node->getOperand(0);   // QACC_L[127:0] phantom operand
    SDValue V1 = Node->getOperand(1);   // QACC_L[255:128] phantom operand
    SDValue V2 = Node->getOperand(2);   // QACC_H[127:0] phantom operand
    SDValue V3 = Node->getOperand(3);   // QACC_H[255:128] phantom operand
    SDValue QW = Node->getOperand(4);   // Shift amounts vector
    SDValue Sel2 = Node->getOperand(5); // Saturation select

    unsigned Opc = RISCV::ESP_SRCMB_S8_Q_QACC;

    // Instruction outputs: QR:$qu
    // Instruction inputs: QR:$v0, QR:$v1, QR:$v2, QR:$v3 (4x128-bit phantom
    // operands), QR:$qw, select_2:$sel2 Phantom operands are not shown in
    // assembly string but are used for data flow tracking
    SDVTList VTList = CurDAG->getVTList(MVT::v16i8);
    // Operand order: [v0, v1, v2, v3, qw, sel2] - matches instruction
    // definition
    SDValue Ops[] = {V0, V1, V2, V3, QW, Sel2};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Extract explicit output from instruction
    SDValue QU = SDValue(Res, 0); // qu output (Result 0)

    ReplaceUses(SDValue(Node, 0), QU); // qu -> Node output 0
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_U16_Q_QACC_M: {
    SDValue V0 = Node->getOperand(0);
    SDValue V1 = Node->getOperand(1);
    SDValue V2 = Node->getOperand(2);
    SDValue V3 = Node->getOperand(3);
    SDValue QW = Node->getOperand(4);
    SDValue Sel2 = Node->getOperand(5);
    SDVTList VTList = CurDAG->getVTList(MVT::v8i16);
    SDValue Ops[] = {V0, V1, V2, V3, QW, Sel2};
    MachineSDNode *Res =
        CurDAG->getMachineNode(RISCV::ESP_SRCMB_U16_Q_QACC, DL, VTList, Ops);
    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0));
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_SRCMB_U8_Q_QACC_M: {
    SDValue V0 = Node->getOperand(0);
    SDValue V1 = Node->getOperand(1);
    SDValue V2 = Node->getOperand(2);
    SDValue V3 = Node->getOperand(3);
    SDValue QW = Node->getOperand(4);
    SDValue Sel2 = Node->getOperand(5);
    SDVTList VTList = CurDAG->getVTList(MVT::v16i8);
    SDValue Ops[] = {V0, V1, V2, V3, QW, Sel2};
    MachineSDNode *Res =
        CurDAG->getMachineNode(RISCV::ESP_SRCMB_U8_Q_QACC, DL, VTList, Ops);
    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0));
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VSMULAS_S16_QACC_M:
  case RISCVISD::ESP_VSMULAS_S8_QACC_M:
  case RISCVISD::ESP_VSMULAS_U16_QACC_M:
  case RISCVISD::ESP_VSMULAS_U8_QACC_M:
  case RISCVISD::ESP_VSMULAS_S16_QACC_PIE22:
  case RISCVISD::ESP_VSMULAS_S8_QACC_PIE22:
  case RISCVISD::ESP_VSMULAS_U16_QACC_PIE22:
  case RISCVISD::ESP_VSMULAS_U8_QACC_PIE22: {
    // Handle VSMULAS QACC nodes
    // SDNode returns: (v16i8, v16i8, v16i8, v16i8) - 4x128-bit QACC directly
    // SDNode operands: (v0, v1, v2, v3, qx, qy, sel16[, sat]) - 4x128-bit
    // passthru as explicit phantom operands
    SDValue V0In = Node->getOperand(0); // QACC_L[127:0] passthru (v16i8)
    SDValue V1In = Node->getOperand(1); // QACC_L[255:128] passthru (v16i8)
    SDValue V2In = Node->getOperand(2); // QACC_H[127:0] passthru (v16i8)
    SDValue V3In = Node->getOperand(3); // QACC_H[255:128] passthru (v16i8)
    bool Is2P2Node = Opcode == RISCVISD::ESP_VSMULAS_S16_QACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VSMULAS_S8_QACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VSMULAS_U16_QACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VSMULAS_U8_QACC_PIE22;
    SDValue QX = Node->getOperand(4);
    SDValue QY = Node->getOperand(5);
    SDValue SEL16 = Node->getOperand(6);
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected VSMULAS QACC opcode");
    case RISCVISD::ESP_VSMULAS_S16_QACC_M:
      Opc = RISCV::ESP_VSMULAS_S16_QACC;
      break;
    case RISCVISD::ESP_VSMULAS_U16_QACC_M:
      Opc = RISCV::ESP_VSMULAS_U16_QACC;
      break;
    case RISCVISD::ESP_VSMULAS_S8_QACC_M:
      Opc = RISCV::ESP_VSMULAS_S8_QACC;
      break;
    case RISCVISD::ESP_VSMULAS_U8_QACC_M:
      Opc = RISCV::ESP_VSMULAS_U8_QACC;
      break;
    case RISCVISD::ESP_VSMULAS_S16_QACC_PIE22:
      Opc = RISCV::ESP_VSMULAS_S16_QACC_2P2;
      break;
    case RISCVISD::ESP_VSMULAS_U16_QACC_PIE22:
      Opc = RISCV::ESP_VSMULAS_U16_QACC_2P2;
      break;
    case RISCVISD::ESP_VSMULAS_S8_QACC_PIE22:
      Opc = RISCV::ESP_VSMULAS_S8_QACC_2P2;
      break;
    case RISCVISD::ESP_VSMULAS_U8_QACC_PIE22:
      Opc = RISCV::ESP_VSMULAS_U8_QACC_2P2;
      break;
    }

    if (Is2P2Node) {
      SmallVector<EVT, 4> VTList2P2 = {MVT::v16i8, MVT::v16i8, MVT::v16i8,
                                       MVT::v16i8};
      SDVTList VTs2P2 = CurDAG->getVTList(VTList2P2);
      SDValue Ops2P2[] = {V0In, V1In, V2In, V3In, QX, QY, Sat, SEL16};
      MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTs2P2, Ops2P2);
      ReplaceUses(SDValue(Node, 0), SDValue(Res, 0));
      ReplaceUses(SDValue(Node, 1), SDValue(Res, 1));
      ReplaceUses(SDValue(Node, 2), SDValue(Res, 2));
      ReplaceUses(SDValue(Node, 3), SDValue(Res, 3));
      CurDAG->RemoveDeadNode(Node);
      return true;
    }

    // Instruction outputs: (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH)
    // Instruction inputs: (QACC_L_LOW_in, QACC_L_HIGH_in, QACC_H_LOW_in,
    // QACC_H_HIGH_in, QR:$qx, QR:$qy, select_16:$sel16)
    SmallVector<EVT, 4> VTList = {MVT::v16i8, MVT::v16i8, MVT::v16i8,
                                  MVT::v16i8};
    SDVTList VTs = CurDAG->getVTList(VTList);
    // Operand order: [v0, v1, v2, v3, qx, qy, sel16] - matches instruction
    // definition
    SDValue Ops[] = {V0In, V1In, V2In, V3In, QX, QY, SEL16};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Extract explicit outputs from instruction
    SDValue V0Out = SDValue(Res, 0); // QACC_L[127:0] output (Result 0)
    SDValue V1Out = SDValue(Res, 1); // QACC_L[255:128] output (Result 1)
    SDValue V2Out = SDValue(Res, 2); // QACC_H[127:0] output (Result 2)
    SDValue V3Out = SDValue(Res, 3); // QACC_H[255:128] output (Result 3)

    ReplaceUses(SDValue(Node, 0), V0Out); // v0 -> Node output 0
    ReplaceUses(SDValue(Node, 1), V1Out); // v1 -> Node output 1
    ReplaceUses(SDValue(Node, 2), V2Out); // v2 -> Node output 2
    ReplaceUses(SDValue(Node, 3), V3Out); // v3 -> Node output 3
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_FFT_BITREV_M: {
    // Handle ESP_FFT_BITREV_M node with explicit FFT_BIT_WIDTH state passing
    // SDNode returns: (rs1r, qv) - 2 outputs
    // SDNode operands: (rs1, fft_bit_width) - 2 operands
    SDValue RS1 = Node->getOperand(0); // rs1 pointer
    SDValue FftBitWidth =
        Node->getOperand(1); // FFT_BIT_WIDTH (i32, phantom operand)

    // 2.2: Pseudo keeps phantom bit_width so movx.w is not DCE'd; ExpandPseudo
    // kills it and emits ESP_FFT_BITREV_2P2 with tied QR.
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_FFT_BITREV_2P2_M_P
                       : RISCV::ESP_FFT_BITREV;

    // Instruction outputs: GPRPIE:$rs1r, QR:$qvr
    // 2.1 inputs: GPRPIE:$rs1, FFT_BIT_WIDTHReg:$fft_bit_width_in
    // 2.2 Pseudo: GPRPIE:$rs1, GPRPIE:$bit_width
    EVT PtrVT = RS1.getValueType();
    SDVTList VTList = CurDAG->getVTList(PtrVT, MVT::v8i16);
    SDValue Ops[] = {RS1, FftBitWidth};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Extract outputs from instruction
    SDValue RS1R = SDValue(Res, 0); // rs1r output (Result 0)
    SDValue QV = SDValue(Res, 1);   // qv output (Result 1)

    ReplaceUses(SDValue(Node, 0), RS1R); // rs1r -> Node output 0
    ReplaceUses(SDValue(Node, 1), QV);   // qv -> Node output 1
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S8_QACC_H_M:
  case RISCVISD::ESP_VCMULAS_S8_QACC_L_M:
  case RISCVISD::ESP_VCMULAS_S16_QACC_H_M:
  case RISCVISD::ESP_VCMULAS_S16_QACC_L_M:
  case RISCVISD::ESP_VCMULAS_S8_QACC_H_PIE22:
  case RISCVISD::ESP_VCMULAS_S8_QACC_L_PIE22:
  case RISCVISD::ESP_VCMULAS_S16_QACC_H_PIE22:
  case RISCVISD::ESP_VCMULAS_S16_QACC_L_PIE22: {
    // Handle ESP_VCMULAS_*_QACC_* nodes
    // SDNode returns: (v16i8, v16i8) - 2x128-bit QACC directly
    // SDNode operands: (v0/v2, v1/v3, qx, qy) - 2x128-bit passthru as explicit
    // phantom operands
    SDValue V0In = Node->getOperand(
        0); // QACC_L[127:0] or QACC_H[127:0] passthru (phantom operand)
    SDValue V1In = Node->getOperand(
        1); // QACC_L[255:128] or QACC_H[255:128] passthru (phantom operand)
    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S8_QACC_H_PIE22 ||
                     Opcode == RISCVISD::ESP_VCMULAS_S8_QACC_L_PIE22 ||
                     Opcode == RISCVISD::ESP_VCMULAS_S16_QACC_H_PIE22 ||
                     Opcode == RISCVISD::ESP_VCMULAS_S16_QACC_L_PIE22;
    SDValue QX = Node->getOperand(2);
    SDValue QY = Node->getOperand(3);
    SDValue Sat = Is2P2Node ? Node->getOperand(4) : SDValue();

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VCMULAS_S8_QACC_H_M:
      Opc = RISCV::ESP_VCMULAS_S8_QACC_H;
      break;
    case RISCVISD::ESP_VCMULAS_S8_QACC_L_M:
      Opc = RISCV::ESP_VCMULAS_S8_QACC_L;
      break;
    case RISCVISD::ESP_VCMULAS_S16_QACC_H_M:
      Opc = RISCV::ESP_VCMULAS_S16_QACC_H;
      break;
    case RISCVISD::ESP_VCMULAS_S16_QACC_L_M:
      Opc = RISCV::ESP_VCMULAS_S16_QACC_L;
      break;
    case RISCVISD::ESP_VCMULAS_S8_QACC_H_PIE22:
      Opc = RISCV::ESP_VCMULAS_S8_QACC_H_2P2;
      break;
    case RISCVISD::ESP_VCMULAS_S8_QACC_L_PIE22:
      Opc = RISCV::ESP_VCMULAS_S8_QACC_L_2P2;
      break;
    case RISCVISD::ESP_VCMULAS_S16_QACC_H_PIE22:
      Opc = RISCV::ESP_VCMULAS_S16_QACC_H_2P2;
      break;
    case RISCVISD::ESP_VCMULAS_S16_QACC_L_PIE22:
      Opc = RISCV::ESP_VCMULAS_S16_QACC_L_2P2;
      break;
    }

    SmallVector<EVT, 2> VTs = {MVT::v16i8, MVT::v16i8};
    SDVTList VTList = CurDAG->getVTList(VTs);
    SDValue OpsLegacy[] = {V0In, V1In, QX, QY};
    SDValue Ops2P2[] = {V0In, V1In, QX, QY, Sat};
    SDNode *NewNode = CurDAG->getMachineNode(
        Opc, SDLoc(Node), VTList,
        Is2P2Node ? ArrayRef<SDValue>(Ops2P2) : ArrayRef<SDValue>(OpsLegacy));

    // Replace uses
    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S16_QACC_H_LD_IP_M:
  case RISCVISD::ESP_VCMULAS_S16_QACC_H_LD_IP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S16_QACC_H_LD_IP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    // Handle ESP_VCMULAS_S16_QACC_H_LD_IP_M node
    // SDNode returns: (qu, ptr, v2, v3, chain) - 5 outputs (remove Glue)
    // SDNode operands: (chain, v2_in, v3_in, qx, qy, ptr, offset) - 7 operands
    // (remove Glue)
    SDValue Chain = Node->getOperand(0);
    SDValue V2In =
        Node->getOperand(1); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(2); // QACC_H[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);     // qx vector
    SDValue QY = Node->getOperand(4);     // qy vector
    SDValue Ptr = Node->getOperand(5);    // ptr
    SDValue Offset = Node->getOperand(6); // offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S16_QACC_H_LD_IP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S16_QACC_H_LD_IP_2P2
                             : RISCV::ESP_VCMULAS_S16_QACC_H_LD_IP;

    // Immediate check and conversion
    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      report_fatal_error("Offset argument for esp.vcmulas must be a constant");
    }

    // Validate range (step 16, [-128, 112])
    if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
      report_fatal_error(
          "Offset out of range [-128, 112] or not aligned to 16");
    }

    // Convert to TargetConstant
    SDValue TargetOffset = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);

    // Build VTList (must match MachineInstruction definition)
    // outs: $qu, $rs1r, $v2, $v3 + Chain (remove Glue)
    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // v2
    VTs.push_back(MVT::v16i8); // v3
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list
    // Order must match instruction definition ins: (v2_in, v3_in, qx, qy, rs1,
    // off) + Chain
    SmallVector<SDValue, 7> Ops;
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    if (Is2P2Node)
      Ops.push_back(Sat);
    Ops.push_back(TargetOffset); // Use TargetConstant
    Ops.push_back(Chain);

    // Create MachineNode
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);
    if (!Res) {
      report_fatal_error(
          "Failed to create MachineNode for ESP_VCMULAS_S16_QACC_H_LD_IP_M");
    }

    // Set memory reference info
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    // Replace uses
    // SDNode output order (from Lowering): qu, ptr, v2, v3, chain
    // Res output order (from VTList):      qu, ptr, v2, v3, chain
    SDValue NewChain = SDValue(Res, 4); // Chain is at index 4

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v2
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v3
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S16_QACC_L_LD_IP_M:
  case RISCVISD::ESP_VCMULAS_S16_QACC_L_LD_IP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S16_QACC_L_LD_IP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);     // qx vector
    SDValue QY = Node->getOperand(4);     // qy vector
    SDValue Ptr = Node->getOperand(5);    // ptr
    SDValue Offset = Node->getOperand(6); // offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S16_QACC_L_LD_IP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S16_QACC_L_LD_IP_2P2
                             : RISCV::ESP_VCMULAS_S16_QACC_L_LD_IP;

    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
      SelectCode(Node);
      return true;
    }

    SDValue TargetOffset = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);

    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // qacc_l_l
    VTs.push_back(MVT::v16i8); // qacc_l_h
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    SmallVector<SDValue, 7> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    if (Is2P2Node)
      Ops.push_back(Sat);
    Ops.push_back(TargetOffset);
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 4);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v0 (QACC_L_LOW)
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v1 (QACC_L_HIGH)
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S8_QACC_H_LD_IP_M:
  case RISCVISD::ESP_VCMULAS_S8_QACC_H_LD_IP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S8_QACC_H_LD_IP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    SDValue Chain = Node->getOperand(0);
    SDValue V2In =
        Node->getOperand(1); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(2); // QACC_H[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);     // qx vector
    SDValue QY = Node->getOperand(4);     // qy vector
    SDValue Ptr = Node->getOperand(5);    // ptr
    SDValue Offset = Node->getOperand(6); // offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S8_QACC_H_LD_IP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S8_QACC_H_LD_IP_2P2
                             : RISCV::ESP_VCMULAS_S8_QACC_H_LD_IP;

    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
      SelectCode(Node);
      return true;
    }

    SDValue TargetOffset = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);

    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // qacc_h_l
    VTs.push_back(MVT::v16i8); // qacc_h_h
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    SmallVector<SDValue, 7> Ops;
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    if (Is2P2Node)
      Ops.push_back(Sat);
    Ops.push_back(TargetOffset);
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 4);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v2 (QACC_H_LOW)
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v3 (QACC_H_HIGH)
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S8_QACC_L_LD_IP_M:
  case RISCVISD::ESP_VCMULAS_S8_QACC_L_LD_IP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S8_QACC_L_LD_IP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);     // qx vector
    SDValue QY = Node->getOperand(4);     // qy vector
    SDValue Ptr = Node->getOperand(5);    // ptr
    SDValue Offset = Node->getOperand(6); // offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S8_QACC_L_LD_IP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S8_QACC_L_LD_IP_2P2
                             : RISCV::ESP_VCMULAS_S8_QACC_L_LD_IP;

    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
      SelectCode(Node);
      return true;
    }

    SDValue TargetOffset = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);

    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // qacc_l_l
    VTs.push_back(MVT::v16i8); // qacc_l_h
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    SmallVector<SDValue, 7> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    if (Is2P2Node)
      Ops.push_back(Sat);
    Ops.push_back(TargetOffset);
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 4);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v0 (QACC_L_LOW)
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v1 (QACC_L_HIGH)
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S16_QACC_H_LD_XP_M:
  case RISCVISD::ESP_VCMULAS_S16_QACC_H_LD_XP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S16_QACC_H_LD_XP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    SDValue Chain = Node->getOperand(0);
    SDValue V2In =
        Node->getOperand(1); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(2); // QACC_H[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);  // qx vector
    SDValue QY = Node->getOperand(4);  // qy vector
    SDValue Ptr = Node->getOperand(5); // ptr
    SDValue Rs2 = Node->getOperand(6); // rs2 register offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S16_QACC_H_LD_XP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S16_QACC_H_LD_XP_2P2
                             : RISCV::ESP_VCMULAS_S16_QACC_H_LD_XP;

    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // qacc_h_l
    VTs.push_back(MVT::v16i8); // qacc_h_h
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    SmallVector<SDValue, 8> Ops;
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    if (Is2P2Node) {
      // 2.2 XP ins: qacc_l, qacc_h, rs2, QX, QY, rs1, sat
      Ops.push_back(Rs2);
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Sat);
    } else {
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Rs2);
    }
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 4);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v2 (QACC_H_LOW)
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v3 (QACC_H_HIGH)
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S16_QACC_L_LD_XP_M:
  case RISCVISD::ESP_VCMULAS_S16_QACC_L_LD_XP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S16_QACC_L_LD_XP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);  // qx vector
    SDValue QY = Node->getOperand(4);  // qy vector
    SDValue Ptr = Node->getOperand(5); // ptr
    SDValue Rs2 = Node->getOperand(6); // rs2 register offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S16_QACC_L_LD_XP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S16_QACC_L_LD_XP_2P2
                             : RISCV::ESP_VCMULAS_S16_QACC_L_LD_XP;

    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // qacc_l_l
    VTs.push_back(MVT::v16i8); // qacc_l_h
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    SmallVector<SDValue, 8> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    if (Is2P2Node) {
      // 2.2 XP ins: qacc_l, qacc_h, rs2, QX, QY, rs1, sat
      Ops.push_back(Rs2);
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Sat);
    } else {
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Rs2);
    }
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 4);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v0 (QACC_L_LOW)
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v1 (QACC_L_HIGH)
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S8_QACC_H_LD_XP_M:
  case RISCVISD::ESP_VCMULAS_S8_QACC_H_LD_XP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S8_QACC_H_LD_XP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    SDValue Chain = Node->getOperand(0);
    SDValue V2In =
        Node->getOperand(1); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(2); // QACC_H[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);  // qx vector
    SDValue QY = Node->getOperand(4);  // qy vector
    SDValue Ptr = Node->getOperand(5); // ptr
    SDValue Rs2 = Node->getOperand(6); // rs2 register offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S8_QACC_H_LD_XP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S8_QACC_H_LD_XP_2P2
                             : RISCV::ESP_VCMULAS_S8_QACC_H_LD_XP;

    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // qacc_h_l
    VTs.push_back(MVT::v16i8); // qacc_h_h
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    SmallVector<SDValue, 8> Ops;
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    if (Is2P2Node) {
      // 2.2 XP ins: qacc_l, qacc_h, rs2, QX, QY, rs1, sat
      Ops.push_back(Rs2);
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Sat);
    } else {
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Rs2);
    }
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 4);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v2 (QACC_H_LOW)
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v3 (QACC_H_HIGH)
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VCMULAS_S8_QACC_L_LD_XP_M:
  case RISCVISD::ESP_VCMULAS_S8_QACC_L_LD_XP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VCMULAS_S8_QACC_L_LD_XP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(3);  // qx vector
    SDValue QY = Node->getOperand(4);  // qy vector
    SDValue Ptr = Node->getOperand(5); // ptr
    SDValue Rs2 = Node->getOperand(6); // rs2 register offset

    bool Is2P2Node = Opcode == RISCVISD::ESP_VCMULAS_S8_QACC_L_LD_XP_PIE22_M;
    SDValue Sat = Is2P2Node ? Node->getOperand(7) : SDValue();
    unsigned Opc = Is2P2Node ? RISCV::ESP_VCMULAS_S8_QACC_L_LD_XP_2P2
                             : RISCV::ESP_VCMULAS_S8_QACC_L_LD_XP;

    SmallVector<EVT, 5> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // qacc_l_l
    VTs.push_back(MVT::v16i8); // qacc_l_h
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    SmallVector<SDValue, 8> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    if (Is2P2Node) {
      // 2.2 XP ins: qacc_l, qacc_h, rs2, QX, QY, rs1, sat
      Ops.push_back(Rs2);
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Sat);
    } else {
      Ops.push_back(QX);
      Ops.push_back(QY);
      Ops.push_back(Ptr);
      Ops.push_back(Rs2);
    }
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 4);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v0 (QACC_L_LOW)
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v1 (QACC_L_HIGH)
    ReplaceUses(SDValue(Node, 4), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_MOV_S16_QACC_M:
  case RISCVISD::ESP_MOV_S8_QACC_M:
  case RISCVISD::ESP_MOV_U16_QACC_M:
  case RISCVISD::ESP_MOV_U8_QACC_M: {
    // Handle ESP_MOV_*_QACC_M nodes
    // Node: (v8i16 or v16i8) -> (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW,
    // QACC_H_HIGH) Instruction outputs: 4x128-bit subregisters for precise
    // modeling
    SDValue QU = Node->getOperand(0); // Input vector (v8i16 or v16i8)

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_MOV_S16_QACC_M:
      Opc = RISCV::ESP_MOV_S16_QACC;
      break;
    case RISCVISD::ESP_MOV_S8_QACC_M:
      Opc = RISCV::ESP_MOV_S8_QACC;
      break;
    case RISCVISD::ESP_MOV_U16_QACC_M:
      Opc = RISCV::ESP_MOV_U16_QACC;
      break;
    case RISCVISD::ESP_MOV_U8_QACC_M:
      Opc = RISCV::ESP_MOV_U8_QACC;
      break;
    }

    // Instruction outputs: (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH)
    SmallVector<EVT, 4> VTs = {MVT::v16i8, MVT::v16i8, MVT::v16i8, MVT::v16i8};
    SDVTList VTList = CurDAG->getVTList(VTs);
    SDValue Ops[] = {QU};
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Extract results from instruction
    SDValue QaccLLow = SDValue(InstNode, 0);  // Result 0: QACC_L[127:0]
    SDValue QaccLHigh = SDValue(InstNode, 1); // Result 1: QACC_L[255:128]
    SDValue QaccHLow = SDValue(InstNode, 2);  // Result 2: QACC_H[127:0]
    SDValue QaccHHigh = SDValue(InstNode, 3); // Result 3: QACC_H[255:128]

    // SDNode returns (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH) - 4
    // values total
    ReplaceUses(SDValue(Node, 0), QaccLLow);  // QACC_L_LOW (Result 0)
    ReplaceUses(SDValue(Node, 1), QaccLHigh); // QACC_L_HIGH (Result 1)
    ReplaceUses(SDValue(Node, 2), QaccHLow);  // QACC_H_LOW (Result 2)
    ReplaceUses(SDValue(Node, 3), QaccHHigh); // QACC_H_HIGH (Result 3)
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_QACC_M:
  case RISCVISD::ESP_VMULAS_S8_QACC_M:
  case RISCVISD::ESP_VMULAS_U16_QACC_M:
  case RISCVISD::ESP_VMULAS_U8_QACC_M:
  case RISCVISD::ESP_VMULAS_S16_QACC_PIE22:
  case RISCVISD::ESP_VMULAS_S8_QACC_PIE22:
  case RISCVISD::ESP_VMULAS_U16_QACC_PIE22:
  case RISCVISD::ESP_VMULAS_U8_QACC_PIE22: {
    // Handle ESP_VMULAS_*_QACC_M nodes
    // SDNode returns: (v16i8, v16i8, v16i8, v16i8) - 4x128-bit QACC directly
    // SDNode operands: (v0, v1, v2, v3, qx, qy) - 4x128-bit passthru as
    // explicit phantom operands
    SDValue V0In =
        Node->getOperand(0); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(1); // QACC_L[255:128] passthru (phantom operand)
    SDValue V2In =
        Node->getOperand(2); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(3); // QACC_H[255:128] passthru (phantom operand)
    bool Is2P2Node = Opcode == RISCVISD::ESP_VMULAS_S16_QACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VMULAS_S8_QACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VMULAS_U16_QACC_PIE22 ||
                     Opcode == RISCVISD::ESP_VMULAS_U8_QACC_PIE22;
    SDValue QX = Node->getOperand(4);
    SDValue QY = Node->getOperand(5);
    SDValue Sat = Is2P2Node ? Node->getOperand(6) : SDValue();
    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_QACC_M:
      Opc = RISCV::ESP_VMULAS_S16_QACC;
      break;
    case RISCVISD::ESP_VMULAS_S8_QACC_M:
      Opc = RISCV::ESP_VMULAS_S8_QACC;
      break;
    case RISCVISD::ESP_VMULAS_U16_QACC_M:
      Opc = RISCV::ESP_VMULAS_U16_QACC;
      break;
    case RISCVISD::ESP_VMULAS_U8_QACC_M:
      Opc = RISCV::ESP_VMULAS_U8_QACC;
      break;
    case RISCVISD::ESP_VMULAS_S16_QACC_PIE22:
      Opc = RISCV::ESP_VMULAS_S16_QACC_2P2;
      break;
    case RISCVISD::ESP_VMULAS_S8_QACC_PIE22:
      Opc = RISCV::ESP_VMULAS_S8_QACC_2P2;
      break;
    case RISCVISD::ESP_VMULAS_U16_QACC_PIE22:
      Opc = RISCV::ESP_VMULAS_U16_QACC_2P2;
      break;
    case RISCVISD::ESP_VMULAS_U8_QACC_PIE22:
      Opc = RISCV::ESP_VMULAS_U8_QACC_2P2;
      break;
    }
    SmallVector<EVT, 4> VTs = {MVT::v16i8, MVT::v16i8, MVT::v16i8, MVT::v16i8};
    SDVTList VTList = CurDAG->getVTList(VTs);
    SDValue OpsLegacy[] = {V0In, V1In, V2In, V3In, QX, QY};
    SDValue Ops2P2[] = {V0In, V1In, V2In, V3In, QX, QY, Sat};
    SDNode *InstNode = CurDAG->getMachineNode(
        Opc, DL, VTList,
        Is2P2Node ? ArrayRef<SDValue>(Ops2P2) : ArrayRef<SDValue>(OpsLegacy));

    // Extract results from instruction
    SDValue QaccLLow = SDValue(InstNode, 0);  // Result 0: QACC_L[127:0]
    SDValue QaccLHigh = SDValue(InstNode, 1); // Result 1: QACC_L[255:128]
    SDValue QaccHLow = SDValue(InstNode, 2);  // Result 2: QACC_H[127:0]
    SDValue QaccHHigh = SDValue(InstNode, 3); // Result 3: QACC_H[255:128]

    // SDNode returns (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH) - 4
    // values total
    ReplaceUses(SDValue(Node, 0), QaccLLow);  // QACC_L_LOW (Result 0)
    ReplaceUses(SDValue(Node, 1), QaccLHigh); // QACC_L_HIGH (Result 1)
    ReplaceUses(SDValue(Node, 2), QaccHLow);  // QACC_H_LOW (Result 2)
    ReplaceUses(SDValue(Node, 3), QaccHHigh); // QACC_H_HIGH (Result 3)
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_QACC_LD_IP_M:
  case RISCVISD::ESP_VMULAS_S8_QACC_LD_IP_M:
  case RISCVISD::ESP_VMULAS_U16_QACC_LD_IP_M:
  case RISCVISD::ESP_VMULAS_U8_QACC_LD_IP_M:
  case RISCVISD::ESP_VSMULAS_S16_QACC_LD_INCP_M:
  case RISCVISD::ESP_VSMULAS_S8_QACC_LD_INCP_M:
  case RISCVISD::ESP_VSMULAS_U16_QACC_LD_INCP_M:
  case RISCVISD::ESP_VSMULAS_U8_QACC_LD_INCP_M:
  case RISCVISD::ESP_VSMULAS_S16_QACC_LD_INCP_PIE22_M:
  case RISCVISD::ESP_VSMULAS_S8_QACC_LD_INCP_PIE22_M:
  case RISCVISD::ESP_VSMULAS_U16_QACC_LD_INCP_PIE22_M:
  case RISCVISD::ESP_VSMULAS_U8_QACC_LD_INCP_PIE22_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VMULAS_*_QACC_LD_IP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    // Handle ESP_VMULAS_*_QACC_LD_IP_M nodes
    // SDNode returns: (qu, ptr, v16i8, v16i8, v16i8, v16i8, chain) - 7 outputs
    // (Glue removed) SDNode operands: (chain, v0, v1, v2, v3, qx, qy, ptr,
    // offset) - 9 operands (Glue removed) Reference: esp.vld.128.ip (no Glue),
    // esp.mov.s16.qacc (no Glue, no CopyToReg)
    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue V2In =
        Node->getOperand(3); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(4); // QACC_H[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(5);     // qx vector
    SDValue QY = Node->getOperand(6);     // qy vector
    SDValue Ptr = Node->getOperand(7);    // ptr
    SDValue Offset = Node->getOperand(8); // offset or sel16
    bool Is2P2VsmulasLdIncp =
        Opcode == RISCVISD::ESP_VSMULAS_S16_QACC_LD_INCP_PIE22_M ||
        Opcode == RISCVISD::ESP_VSMULAS_S8_QACC_LD_INCP_PIE22_M ||
        Opcode == RISCVISD::ESP_VSMULAS_U16_QACC_LD_INCP_PIE22_M ||
        Opcode == RISCVISD::ESP_VSMULAS_U8_QACC_LD_INCP_PIE22_M;
    SDValue Sat = Is2P2VsmulasLdIncp ? Node->getOperand(9) : SDValue();

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_QACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_S16_QACC_LD_IP;
      break;
    case RISCVISD::ESP_VMULAS_S8_QACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_S8_QACC_LD_IP;
      break;
    case RISCVISD::ESP_VMULAS_U16_QACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_U16_QACC_LD_IP;
      break;
    case RISCVISD::ESP_VMULAS_U8_QACC_LD_IP_M:
      Opc = RISCV::ESP_VMULAS_U8_QACC_LD_IP;
      break;
    case RISCVISD::ESP_VSMULAS_S16_QACC_LD_INCP_M:
      Opc = RISCV::ESP_VSMULAS_S16_QACC_LD_INCP;
      break;
    case RISCVISD::ESP_VSMULAS_S8_QACC_LD_INCP_M:
      Opc = RISCV::ESP_VSMULAS_S8_QACC_LD_INCP;
      break;
    case RISCVISD::ESP_VSMULAS_U16_QACC_LD_INCP_M:
      Opc = RISCV::ESP_VSMULAS_U16_QACC_LD_INCP;
      break;
    case RISCVISD::ESP_VSMULAS_U8_QACC_LD_INCP_M:
      Opc = RISCV::ESP_VSMULAS_U8_QACC_LD_INCP;
      break;
    case RISCVISD::ESP_VSMULAS_S16_QACC_LD_INCP_PIE22_M:
      Opc = RISCV::ESP_VSMULAS_S16_QACC_LD_INCP_2P2;
      break;
    case RISCVISD::ESP_VSMULAS_S8_QACC_LD_INCP_PIE22_M:
      Opc = RISCV::ESP_VSMULAS_S8_QACC_LD_INCP_2P2;
      break;
    case RISCVISD::ESP_VSMULAS_U16_QACC_LD_INCP_PIE22_M:
      Opc = RISCV::ESP_VSMULAS_U16_QACC_LD_INCP_2P2;
      break;
    case RISCVISD::ESP_VSMULAS_U8_QACC_LD_INCP_PIE22_M:
      Opc = RISCV::ESP_VSMULAS_U8_QACC_LD_INCP_2P2;
      break;
    }

    const bool IsVsmulasQaccLdIncp =
        Opcode == RISCVISD::ESP_VSMULAS_S16_QACC_LD_INCP_M ||
        Opcode == RISCVISD::ESP_VSMULAS_S8_QACC_LD_INCP_M ||
        Opcode == RISCVISD::ESP_VSMULAS_U16_QACC_LD_INCP_M ||
        Opcode == RISCVISD::ESP_VSMULAS_U8_QACC_LD_INCP_M || Is2P2VsmulasLdIncp;

    // Immediate value check and conversion
    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    if (IsVsmulasQaccLdIncp) {
      // VSMULAS.QACC.LD.INCP: last operand is select_16 (4-bit), not a 16-byte
      // offset.
      if (!isUInt<4>(ImmVal)) {
        SelectCode(Node);
        return true;
      }
    } else {
      // VMULAS.QACC.LD.IP: offset_16_16, step 16, [-128, 112]
      if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
        SelectCode(Node);
        return true;
      }
    }

    // Convert regular Constant to TargetConstant
    SDValue TargetOffset = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);

    if (Is2P2VsmulasLdIncp) {
      SmallVector<EVT, 7> VTs2P2 = {MVT::v16i8, XLenVT,     MVT::v16i8,
                                    MVT::v16i8, MVT::v16i8, MVT::v16i8,
                                    MVT::Other};
      SDVTList VTList2P2 = CurDAG->getVTList(VTs2P2);
      SmallVector<SDValue, 10> Ops2P2;
      Ops2P2.push_back(V0In);
      Ops2P2.push_back(V1In);
      Ops2P2.push_back(V2In);
      Ops2P2.push_back(V3In);
      Ops2P2.push_back(QX);
      Ops2P2.push_back(QY);
      Ops2P2.push_back(Ptr);
      Ops2P2.push_back(Sat);
      Ops2P2.push_back(TargetOffset);
      Ops2P2.push_back(Chain);
      MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList2P2, Ops2P2);
      if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
        MachineMemOperand *MMO = MemNode->getMemOperand();
        CurDAG->setNodeMemRefs(Res, {MMO});
      }
      SDValue NewChain = SDValue(Res, 6);
      ReplaceUses(SDValue(Node, 0), SDValue(Res, 0));
      ReplaceUses(SDValue(Node, 1), SDValue(Res, 1));
      ReplaceUses(SDValue(Node, 2), SDValue(Res, 2));
      ReplaceUses(SDValue(Node, 3), SDValue(Res, 3));
      ReplaceUses(SDValue(Node, 4), SDValue(Res, 4));
      ReplaceUses(SDValue(Node, 5), SDValue(Res, 5));
      ReplaceUses(SDValue(Node, 6), NewChain);
      CurDAG->RemoveDeadNode(Node);
      return true;
    }

    // Build VTList (must strictly match MachineInstruction definition)
    // outs: $qu, $rs1r, $v0, $v1, $v2, $v3 + Chain (Glue removed)
    SmallVector<EVT, 7> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // v0
    VTs.push_back(MVT::v16i8); // v1
    VTs.push_back(MVT::v16i8); // v2
    VTs.push_back(MVT::v16i8); // v3
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list (reference esp.vld.128.ip and esp.mov.s16.qacc)
    // Order must match instruction definition ins: (v0_in, v1_in, v2_in, v3_in,
    // qx, qy, rs1, off) + Chain
    SmallVector<SDValue, 9> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    Ops.push_back(TargetOffset); // Use TargetConstant
    Ops.push_back(Chain);

    // Create MachineNode
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Set memory reference info (important, otherwise may be incorrectly
    // optimized away)
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    // Replace results (ReplaceUses)
    // SDNode output order (from Lowering): qu, ptr, v0, v1, v2, v3, chain
    // Res output order (from VTList):      qu, ptr, v0, v1, v2, v3, chain
    SDValue NewChain = SDValue(Res, 6); // Chain is at index 6

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v0
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v1
    ReplaceUses(SDValue(Node, 4), SDValue(Res, 4)); // v2
    ReplaceUses(SDValue(Node, 5), SDValue(Res, 5)); // v3
    ReplaceUses(SDValue(Node, 6), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_QACC_LD_XP_M:
  case RISCVISD::ESP_VMULAS_S8_QACC_LD_XP_M:
  case RISCVISD::ESP_VMULAS_U16_QACC_LD_XP_M:
  case RISCVISD::ESP_VMULAS_U8_QACC_LD_XP_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VMULAS_*_QACC_LD_XP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    // Handle ESP_VMULAS_*_QACC_LD_XP_M nodes
    // SDNode returns: (qu, ptr, v16i8, v16i8, v16i8, v16i8, chain) - 7 outputs
    // (Glue removed) SDNode operands: (chain, v0, v1, v2, v3, qx, qy, ptr, rs2)
    // - 9 operands (Glue removed) Reference: esp.vld.128.ip (no Glue),
    // esp.mov.s16.qacc (no Glue, no CopyToReg)
    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue V2In =
        Node->getOperand(3); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(4); // QACC_H[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(5);  // qx vector
    SDValue QY = Node->getOperand(6);  // qy vector
    SDValue Ptr = Node->getOperand(7); // ptr
    SDValue Rs2 = Node->getOperand(8); // rs2 register offset

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_QACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_S16_QACC_LD_XP;
      break;
    case RISCVISD::ESP_VMULAS_S8_QACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_S8_QACC_LD_XP;
      break;
    case RISCVISD::ESP_VMULAS_U16_QACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_U16_QACC_LD_XP;
      break;
    case RISCVISD::ESP_VMULAS_U8_QACC_LD_XP_M:
      Opc = RISCV::ESP_VMULAS_U8_QACC_LD_XP;
      break;
    }

    // Build VTList (must strictly match MachineInstruction definition)
    // outs: $qu, $rs1r, $v0, $v1, $v2, $v3 + Chain (Glue removed)
    SmallVector<EVT, 7> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // v0
    VTs.push_back(MVT::v16i8); // v1
    VTs.push_back(MVT::v16i8); // v2
    VTs.push_back(MVT::v16i8); // v3
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list (reference esp.vld.128.ip and esp.mov.s16.qacc)
    // Order must match instruction definition ins: (v0_in, v1_in, v2_in, v3_in,
    // rs2, qx, qy, rs1) + Chain
    SmallVector<SDValue, 9> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    Ops.push_back(Rs2);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    Ops.push_back(Chain);

    // Create MachineNode
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Set memory reference info (important, otherwise may be incorrectly
    // optimized away)
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    // Replace results (ReplaceUses)
    // SDNode output order (from Lowering): qu, ptr, v0, v1, v2, v3, chain
    // Res output order (from VTList):      qu, ptr, v0, v1, v2, v3, chain
    SDValue NewChain = SDValue(Res, 6); // Chain is at index 6

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v0
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v1
    ReplaceUses(SDValue(Node, 4), SDValue(Res, 4)); // v2
    ReplaceUses(SDValue(Node, 5), SDValue(Res, 5)); // v3
    ReplaceUses(SDValue(Node, 6), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_QACC_ST_IP_M:
  case RISCVISD::ESP_VMULAS_S8_QACC_ST_IP_M:
  case RISCVISD::ESP_VMULAS_U16_QACC_ST_IP_M:
  case RISCVISD::ESP_VMULAS_U8_QACC_ST_IP_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VMULAS_*_QACC_ST_IP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    // Handle ESP_VMULAS_*_QACC_ST_IP_M nodes
    // SDNode returns: (ptr, v16i8, v16i8, v16i8, v16i8, chain) - 6 outputs (no
    // glue) SDNode operands: (chain, v0, v1, v2, v3, qu, qx, qy, ptr, offset) -
    // 10 operands (no glue)
    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue V2In =
        Node->getOperand(3); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(4); // QACC_H[255:128] passthru (phantom operand)
    SDValue QU = Node->getOperand(5);     // qu vector
    SDValue QX = Node->getOperand(6);     // qx vector
    SDValue QY = Node->getOperand(7);     // qy vector
    SDValue Ptr = Node->getOperand(8);    // ptr
    SDValue Offset = Node->getOperand(9); // offset

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_QACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_S16_QACC_ST_IP;
      break;
    case RISCVISD::ESP_VMULAS_S8_QACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_S8_QACC_ST_IP;
      break;
    case RISCVISD::ESP_VMULAS_U16_QACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_U16_QACC_ST_IP;
      break;
    case RISCVISD::ESP_VMULAS_U8_QACC_ST_IP_M:
      Opc = RISCV::ESP_VMULAS_U8_QACC_ST_IP;
      break;
    }

    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    if (ImmVal < -128 || ImmVal > 112 || (ImmVal % 16) != 0) {
      SelectCode(Node);
      return true;
    }

    SDValue TargetOffset = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);

    // VTList: (ptr, v0, v1, v2, v3, chain) - 6 outputs (no glue)
    SmallVector<EVT, 6> VTs;
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // v0
    VTs.push_back(MVT::v16i8); // v1
    VTs.push_back(MVT::v16i8); // v2
    VTs.push_back(MVT::v16i8); // v3
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Ops: (V0In, V1In, V2In, V3In, QU, QX, QY, Ptr, TargetOffset, Chain) - 10
    // operands (no glue)
    SmallVector<SDValue, 10> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    Ops.push_back(QU);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    Ops.push_back(TargetOffset);
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 5);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // ptr
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // v0
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v1
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v2
    ReplaceUses(SDValue(Node, 4), SDValue(Res, 4)); // v3
    ReplaceUses(SDValue(Node, 5), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_QACC_ST_XP_M:
  case RISCVISD::ESP_VMULAS_S8_QACC_ST_XP_M:
  case RISCVISD::ESP_VMULAS_U16_QACC_ST_XP_M:
  case RISCVISD::ESP_VMULAS_U8_QACC_ST_XP_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VMULAS_*_QACC_ST_XP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    // Handle ESP_VMULAS_*_QACC_ST_XP_M nodes
    // SDNode returns: (ptr, v16i8, v16i8, v16i8, v16i8, chain) - 6 outputs (no
    // glue) SDNode operands: (chain, v0, v1, v2, v3, qu, qx, qy, ptr, rs2) - 10
    // operands (no glue)
    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue V2In =
        Node->getOperand(3); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(4); // QACC_H[255:128] passthru (phantom operand)
    SDValue QU = Node->getOperand(5);  // qu vector
    SDValue QX = Node->getOperand(6);  // qx vector
    SDValue QY = Node->getOperand(7);  // qy vector
    SDValue Ptr = Node->getOperand(8); // ptr
    SDValue Rs2 = Node->getOperand(9); // rs2 register offset

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_QACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_S16_QACC_ST_XP;
      break;
    case RISCVISD::ESP_VMULAS_S8_QACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_S8_QACC_ST_XP;
      break;
    case RISCVISD::ESP_VMULAS_U16_QACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_U16_QACC_ST_XP;
      break;
    case RISCVISD::ESP_VMULAS_U8_QACC_ST_XP_M:
      Opc = RISCV::ESP_VMULAS_U8_QACC_ST_XP;
      break;
    }

    // VTList: (ptr, v0, v1, v2, v3, chain) - 6 outputs (no glue)
    SmallVector<EVT, 6> VTs;
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // v0
    VTs.push_back(MVT::v16i8); // v1
    VTs.push_back(MVT::v16i8); // v2
    VTs.push_back(MVT::v16i8); // v3
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Ops: (V0In, V1In, V2In, V3In, QU, QX, QY, Ptr, Rs2, Chain) - 10 operands
    // (no glue)
    SmallVector<SDValue, 10> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    Ops.push_back(QU);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    Ops.push_back(Rs2); // Register offset, not immediate
    Ops.push_back(Chain);

    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    SDValue NewChain = SDValue(Res, 5);

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // ptr
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // v0
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v1
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v2
    ReplaceUses(SDValue(Node, 4), SDValue(Res, 4)); // v3
    ReplaceUses(SDValue(Node, 5), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_VMULAS_S16_QACC_LDBC_INCP_M:
  case RISCVISD::ESP_VMULAS_S8_QACC_LDBC_INCP_M:
  case RISCVISD::ESP_VMULAS_U16_QACC_LDBC_INCP_M:
  case RISCVISD::ESP_VMULAS_U8_QACC_LDBC_INCP_M: {
    LLVM_DEBUG(dbgs() << "Selecting ESP_VMULAS_*_QACC_LDBC_INCP_M node\n");
    LLVM_DEBUG(Node->dump(CurDAG));

    // Handle ESP_VMULAS_*_QACC_LDBC_INCP_M nodes
    // SDNode returns: (qu, ptr, v16i8, v16i8, v16i8, v16i8, chain) - 7 outputs
    // SDNode operands: (chain, v0, v1, v2, v3, qx, qy, ptr) - 8 operands (no
    // offset for INCP)
    SDValue Chain = Node->getOperand(0);
    SDValue V0In =
        Node->getOperand(1); // QACC_L[127:0] passthru (phantom operand)
    SDValue V1In =
        Node->getOperand(2); // QACC_L[255:128] passthru (phantom operand)
    SDValue V2In =
        Node->getOperand(3); // QACC_H[127:0] passthru (phantom operand)
    SDValue V3In =
        Node->getOperand(4); // QACC_H[255:128] passthru (phantom operand)
    SDValue QX = Node->getOperand(5);  // qx vector
    SDValue QY = Node->getOperand(6);  // qy vector
    SDValue Ptr = Node->getOperand(7); // ptr

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_VMULAS_S16_QACC_LDBC_INCP_M:
      Opc = RISCV::ESP_VMULAS_S16_QACC_LDBC_INCP;
      break;
    case RISCVISD::ESP_VMULAS_S8_QACC_LDBC_INCP_M:
      Opc = RISCV::ESP_VMULAS_S8_QACC_LDBC_INCP;
      break;
    case RISCVISD::ESP_VMULAS_U16_QACC_LDBC_INCP_M:
      Opc = RISCV::ESP_VMULAS_U16_QACC_LDBC_INCP;
      break;
    case RISCVISD::ESP_VMULAS_U8_QACC_LDBC_INCP_M:
      Opc = RISCV::ESP_VMULAS_U8_QACC_LDBC_INCP;
      break;
    }

    // Build VTList (must strictly match MachineInstruction definition)
    // outs: $qu, $rs1r, $v0, $v1, $v2, $v3 + Chain
    SmallVector<EVT, 7> VTs;
    VTs.push_back(MVT::v16i8); // qu
    VTs.push_back(XLenVT);     // rs1r (ptr)
    VTs.push_back(MVT::v16i8); // v0
    VTs.push_back(MVT::v16i8); // v1
    VTs.push_back(MVT::v16i8); // v2
    VTs.push_back(MVT::v16i8); // v3
    VTs.push_back(MVT::Other); // Chain only
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list (reference esp.vld.128.ip and esp.mov.s16.qacc)
    // Order must match instruction definition ins: (v0_in, v1_in, v2_in, v3_in,
    // qx, qy, rs1) + Chain
    SmallVector<SDValue, 8> Ops;
    Ops.push_back(V0In);
    Ops.push_back(V1In);
    Ops.push_back(V2In);
    Ops.push_back(V3In);
    Ops.push_back(QX);
    Ops.push_back(QY);
    Ops.push_back(Ptr);
    Ops.push_back(Chain);

    // Create MachineNode
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Set memory reference info (important, otherwise may be incorrectly
    // optimized away)
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    // Replace results (ReplaceUses)
    // SDNode output order (from Lowering): qu, ptr, v0, v1, v2, v3, chain
    // Res output order (from VTList):      qu, ptr, v0, v1, v2, v3, chain
    SDValue NewChain = SDValue(Res, 6); // Chain is at index 6

    ReplaceUses(SDValue(Node, 0), SDValue(Res, 0)); // qu
    ReplaceUses(SDValue(Node, 1), SDValue(Res, 1)); // ptr
    ReplaceUses(SDValue(Node, 2), SDValue(Res, 2)); // v0
    ReplaceUses(SDValue(Node, 3), SDValue(Res, 3)); // v1
    ReplaceUses(SDValue(Node, 4), SDValue(Res, 4)); // v2
    ReplaceUses(SDValue(Node, 5), SDValue(Res, 5)); // v3
    ReplaceUses(SDValue(Node, 6), NewChain);        // chain

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_LDQA_S16_128_IP_M:
  case RISCVISD::ESP_LDQA_S8_128_IP_M:
  case RISCVISD::ESP_LDQA_U16_128_IP_M:
  case RISCVISD::ESP_LDQA_U8_128_IP_M: {
    // Handle ESP_LDQA_*_128_IP_M nodes
    // SDNode returns: (QACC_L, QACC_H, ptr, chain, glue) - 5 outputs
    // getMergeValues creates a node that extracts: (ptr, qacc, chain) from
    // SDNode Instruction: ESP_LDQA_*_128_IP (ins GPRPIE:$rs1,
    // offset_256_16:$off25616) Instruction writes QACC_H and QACC_L (both
    // 256-bit)
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Offset = Node->getOperand(2);

    // Check if Glue operand exists (SDNPOptInGlue means it's optional)
    SDValue Glue;
    if (Node->getNumOperands() > 3 &&
        Node->getOperand(3).getValueType() == MVT::Glue) {
      Glue = Node->getOperand(3);
    }

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_LDQA_S16_128_IP_M:
      Opc = RISCV::ESP_LDQA_S16_128_IP;
      break;
    case RISCVISD::ESP_LDQA_S8_128_IP_M:
      Opc = RISCV::ESP_LDQA_S8_128_IP;
      break;
    case RISCVISD::ESP_LDQA_U16_128_IP_M:
      Opc = RISCV::ESP_LDQA_U16_128_IP;
      break;
    case RISCVISD::ESP_LDQA_U8_128_IP_M:
      Opc = RISCV::ESP_LDQA_U8_128_IP;
      break;
    }

    // Select immediate operand
    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      SelectCode(Node);
      return true;
    }

    // Verify immediate range: [-2048, 2032], step 16
    if (ImmVal < -2048 || ImmVal > 2032 || (ImmVal % 16) != 0) {
      SelectCode(Node);
      return true;
    }

    // Instruction outputs: (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH,
    // rs1r, chain, glue) Instruction definition: (outs QACC_L_LOW:$qacc_l_l,
    // QACC_L_HIGH:$qacc_l_h, QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h,
    // GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616) Instruction
    // directly outputs 4x128-bit QACC subregisters (no need to extract from
    // v32i8) SDNode returns: (v16i8, v16i8, v16i8, v16i8, ptr, chain, glue) - 7
    // outputs (4x128-bit + ptr + chain + glue)
    SmallVector<EVT, 7> VTs = {MVT::v16i8, MVT::v16i8, MVT::v16i8, MVT::v16i8,
                               XLenVT,     MVT::Other, MVT::Glue};
    SDVTList VTList = CurDAG->getVTList(VTs);
    // Operand order: [instruction operands..., chain, glue]
    SDValue ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    SDValue Ops[] = {Ptr, ImmOp, Chain, Glue};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    // Extract explicit outputs from instruction (4x128-bit directly)
    SDValue V0 = SDValue(Res, 0);       // QACC_L_LOW output (Result 0) - v16i8
    SDValue V1 = SDValue(Res, 1);       // QACC_L_HIGH output (Result 1) - v16i8
    SDValue V2 = SDValue(Res, 2);       // QACC_H_LOW output (Result 2) - v16i8
    SDValue V3 = SDValue(Res, 3);       // QACC_H_HIGH output (Result 3) - v16i8
    SDValue PtrOut = SDValue(Res, 4);   // Updated pointer (Result 4)
    SDValue NewChain = SDValue(Res, 5); // Chain (Result 5)

    // SDNode returns (v16i8, v16i8, v16i8, v16i8, ptr, chain, glue) - 7 outputs
    ReplaceUses(SDValue(Node, 0), V0);       // QACC_L[127:0] -> Node output 0
    ReplaceUses(SDValue(Node, 1), V1);       // QACC_L[255:128] -> Node output 1
    ReplaceUses(SDValue(Node, 2), V2);       // QACC_H[127:0] -> Node output 2
    ReplaceUses(SDValue(Node, 3), V3);       // QACC_H[255:128] -> Node output 3
    ReplaceUses(SDValue(Node, 4), PtrOut);   // ptr -> Node output 4
    ReplaceUses(SDValue(Node, 5), NewChain); // chain -> Node output 5
    // Glue (output 6) is handled automatically
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_LDQA_S16_128_XP_M:
  case RISCVISD::ESP_LDQA_S8_128_XP_M:
  case RISCVISD::ESP_LDQA_U16_128_XP_M:
  case RISCVISD::ESP_LDQA_U8_128_XP_M: {
    // Handle ESP_LDQA_*_128_XP_M nodes
    // Node: (chain, ptr, rs2, glue) -> (ptr_out, qacc, chain)
    // Instruction: ESP_LDQA_*_128_XP (ins GPRPIE:$rs2, GPRPIE:$rs1)
    // Instruction writes QACC_H and QACC_L (both 256-bit)
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Rs2 = Node->getOperand(2);

    // Check if Glue operand exists (SDNPOptInGlue means it's optional)
    SDValue Glue;
    if (Node->getNumOperands() > 3 &&
        Node->getOperand(3).getValueType() == MVT::Glue) {
      Glue = Node->getOperand(3);
    }

    unsigned Opc;
    switch (Opcode) {
    default:
      llvm_unreachable("Unexpected opcode");
    case RISCVISD::ESP_LDQA_S16_128_XP_M:
      Opc = RISCV::ESP_LDQA_S16_128_XP;
      break;
    case RISCVISD::ESP_LDQA_S8_128_XP_M:
      Opc = RISCV::ESP_LDQA_S8_128_XP;
      break;
    case RISCVISD::ESP_LDQA_U16_128_XP_M:
      Opc = RISCV::ESP_LDQA_U16_128_XP;
      break;
    case RISCVISD::ESP_LDQA_U8_128_XP_M:
      Opc = RISCV::ESP_LDQA_U8_128_XP;
      break;
    }

    // Instruction outputs: (QACC_L_LOW, QACC_L_HIGH, QACC_H_LOW, QACC_H_HIGH,
    // rs1r, chain, glue) Instruction definition: (outs QACC_L_LOW:$qacc_l_l,
    // QACC_L_HIGH:$qacc_l_h, QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h,
    // GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1) Instruction directly
    // outputs 4x128-bit QACC subregisters (no need to extract from v32i8)
    // SDNode returns: (v16i8, v16i8, v16i8, v16i8, ptr, chain, glue) - 7
    // outputs (4x128-bit + ptr + chain + glue)
    SmallVector<EVT, 7> VTs = {MVT::v16i8, MVT::v16i8, MVT::v16i8, MVT::v16i8,
                               XLenVT,     MVT::Other, MVT::Glue};
    SDVTList VTList = CurDAG->getVTList(VTs);
    // Operand order: [instruction operands..., chain, glue]
    SDValue Ops[] = {Rs2, Ptr, Chain, Glue};
    MachineSDNode *Res = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(Res, {MMO});
    }

    // Extract explicit outputs from instruction (4x128-bit directly)
    SDValue V0 = SDValue(Res, 0);       // QACC_L_LOW output (Result 0) - v16i8
    SDValue V1 = SDValue(Res, 1);       // QACC_L_HIGH output (Result 1) - v16i8
    SDValue V2 = SDValue(Res, 2);       // QACC_H_LOW output (Result 2) - v16i8
    SDValue V3 = SDValue(Res, 3);       // QACC_H_HIGH output (Result 3) - v16i8
    SDValue PtrOut = SDValue(Res, 4);   // Updated pointer (Result 4)
    SDValue NewChain = SDValue(Res, 5); // Chain (Result 5)

    // SDNode returns (v16i8, v16i8, v16i8, v16i8, ptr, chain, glue) - 7 outputs
    ReplaceUses(SDValue(Node, 0), V0);       // QACC_L[127:0] -> Node output 0
    ReplaceUses(SDValue(Node, 1), V1);       // QACC_L[255:128] -> Node output 1
    ReplaceUses(SDValue(Node, 2), V2);       // QACC_H[127:0] -> Node output 2
    ReplaceUses(SDValue(Node, 3), V3);       // QACC_H[255:128] -> Node output 3
    ReplaceUses(SDValue(Node, 4), PtrOut);   // ptr -> Node output 4
    ReplaceUses(SDValue(Node, 5), NewChain); // chain -> Node output 5
    // Glue (output 6) is handled automatically
    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  case RISCVISD::ESP_LD_QACC_L_H_128_IP_M: {
    // Handle ESP_LD_QACC_L_H_128_IP_M node - same as esp.vld.128.ip
    // Node: (chain, ptr, imm) -> (qacc_l, ptr_out, chain)
    // Instruction: ESP_LD_QACC_L_H_128_IP (ins GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      // Direct constant
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      // Load from memory (O0 optimization level)
      // Try to extract constant value from load
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        // Load from FrameIndex - try to find corresponding store with constant
        // value Search through the chain to find a store to this FrameIndex
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                // Found store to same FrameIndex
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          // Fallback: select the load node (will generate register)
          // This should not happen for offset_256_16 constraint, but handle
          // gracefully
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        // Load from non-FrameIndex address - select it
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      // Other node type - select it
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (qacc_l, rs1r, chain)
    // Use v16i8 to match ESP_VLD_128_IP_M pattern - consistent with
    // esp.vld.128.ip
    SDVTList VTs = CurDAG->getVTList(MVT::v16i8, XLenVT, MVT::Other);
    // Operand order must match instruction definition: (ins GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_LD_QACC_L_H_128_IP_2P2
                       : RISCV::ESP_LD_QACC_L_H_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_LD_QACC_H_H_128_IP_M: {
    // Handle ESP_LD_QACC_H_H_128_IP_M node - same as esp.vld.128.ip
    // Node: (chain, ptr, imm) -> (qacc_h, ptr_out, chain)
    // Instruction: ESP_LD_QACC_H_H_128_IP (ins GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (qacc_h, rs1r, chain)
    // Use v16i8 to match ESP_VLD_128_IP_M pattern - consistent with
    // esp.vld.128.ip
    SDVTList VTs = CurDAG->getVTList(MVT::v16i8, XLenVT, MVT::Other);
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_LD_QACC_H_H_128_IP_2P2
                       : RISCV::ESP_LD_QACC_H_H_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_LD_QACC_H_L_128_IP_M: {
    // Handle ESP_LD_QACC_H_L_128_IP_M node - same as esp.vld.128.ip
    // Node: (chain, ptr, imm) -> (qacc_h, ptr_out, chain)
    // Instruction: ESP_LD_QACC_H_L_128_IP (ins GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (qacc_h, rs1r, chain)
    // Use v16i8 to match ESP_VLD_128_IP_M pattern - consistent with
    // esp.vld.128.ip
    SDVTList VTs = CurDAG->getVTList(MVT::v16i8, XLenVT, MVT::Other);
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_LD_QACC_H_L_128_IP_2P2
                       : RISCV::ESP_LD_QACC_H_L_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_LD_QACC_L_L_128_IP_M: {
    // Handle ESP_LD_QACC_L_L_128_IP_M node - same as esp.vld.128.ip
    // Node: (chain, ptr, imm) -> (qacc_l, ptr_out, chain)
    // Instruction: ESP_LD_QACC_L_L_128_IP (ins GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue Ptr = Node->getOperand(1);
    SDValue Imm = Node->getOperand(2);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (qacc_l, rs1r, chain)
    // Use v16i8 to match ESP_VLD_128_IP_M pattern - consistent with
    // esp.vld.128.ip
    SDVTList VTs = CurDAG->getVTList(MVT::v16i8, XLenVT, MVT::Other);
    SDValue Ops[] = {Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_LD_QACC_L_L_128_IP_2P2
                       : RISCV::ESP_LD_QACC_L_L_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_ST_QACC_H_L_128_IP_M: {
    // Handle ESP_ST_QACC_H_L_128_IP_M node - same as esp.vst.128.ip
    // Node: (chain, qacc_h, ptr, imm) -> (ptr_out, chain)
    // Instruction: ESP_ST_QACC_H_L_128_IP (ins QACC_H:$src, GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue QACCH = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (rs1r, chain)
    // Use XLenVT to match ESP_VST_128_IP_M pattern - consistent with
    // esp.vst.128.ip
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    SDValue Ops[] = {QACCH, Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_ST_QACC_H_L_128_IP_2P2
                       : RISCV::ESP_ST_QACC_H_L_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_ST_QACC_L_H_128_IP_M: {
    // Handle ESP_ST_QACC_L_H_128_IP_M node - same as esp.vst.128.ip
    // Node: (chain, qacc_l, ptr, imm) -> (ptr_out, chain)
    // Instruction: ESP_ST_QACC_L_H_128_IP (ins QACC_L:$src, GPRPIE:$rs1,
    // offset_256_16:$off25616)
    SDValue Chain = Node->getOperand(0);
    SDValue QACCL = Node->getOperand(1);
    SDValue Ptr = Node->getOperand(2);
    SDValue Imm = Node->getOperand(3);

    // Select immediate operand: extract constant value if possible
    SDValue ImmOp = Imm;
    if (auto *ImmNode = dyn_cast<ConstantSDNode>(Imm.getNode())) {
      int64_t ImmVal = ImmNode->getSExtValue();
      ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
    } else if (auto *LoadNode = dyn_cast<LoadSDNode>(Imm.getNode())) {
      SDValue BasePtr = LoadNode->getBasePtr();
      if (auto *FIN = dyn_cast<FrameIndexSDNode>(BasePtr.getNode())) {
        int64_t ImmVal = 0;
        bool FoundConstant = false;
        SDValue SearchChain = LoadNode->getChain();
        for (SDNode *ChainNode = SearchChain.getNode();
             ChainNode && !FoundConstant;
             ChainNode = (ChainNode->getNumOperands() > 0)
                             ? ChainNode->getOperand(0).getNode()
                             : nullptr) {
          if (auto *StoreNode = dyn_cast<StoreSDNode>(ChainNode)) {
            SDValue StorePtr = StoreNode->getBasePtr();
            if (auto *StoreFIN =
                    dyn_cast<FrameIndexSDNode>(StorePtr.getNode())) {
              if (StoreFIN->getIndex() == FIN->getIndex()) {
                SDValue StoredVal = StoreNode->getValue();
                if (auto *StoredConst =
                        dyn_cast<ConstantSDNode>(StoredVal.getNode())) {
                  ImmVal = StoredConst->getSExtValue();
                  FoundConstant = true;
                }
              }
            }
          }
        }
        if (FoundConstant) {
          ImmOp = CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT);
        } else {
          if (!Imm.getNode()->isMachineOpcode()) {
            Select(Imm.getNode());
            ImmOp = SDValue(Imm.getNode(), 0);
          } else {
            ImmOp = Imm;
          }
        }
      } else {
        if (!Imm.getNode()->isMachineOpcode()) {
          Select(Imm.getNode());
          ImmOp = SDValue(Imm.getNode(), 0);
        } else {
          ImmOp = Imm;
        }
      }
    } else {
      if (!Imm.getNode()->isMachineOpcode()) {
        Select(Imm.getNode());
        ImmOp = SDValue(Imm.getNode(), 0);
      } else {
        ImmOp = Imm;
      }
    }

    // Instruction outputs: (rs1r, chain)
    SDVTList VTs = CurDAG->getVTList(XLenVT, MVT::Other);
    SDValue Ops[] = {QACCL, Ptr, ImmOp, Chain};
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_ST_QACC_L_H_128_IP_2P2
                       : RISCV::ESP_ST_QACC_L_H_128_IP;
    SDNode *NewNode = CurDAG->getMachineNode(Opc, DL, VTs, Ops);

    // Copy MMO from MemSDNode if present
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(NewNode), {MMO});
    }

    ReplaceNode(Node, NewNode);
    return true;
  }
  case RISCVISD::ESP_LD_XACC_IP_M: {
    // Handle ESP_LD_XACC_IP_M node - Mixed model: XACC as {i32 low, i32 high}
    // Custom instruction selection needed because XACC_LOW/XACC_HIGH have only
    // one physical register This ensures virtual registers are correctly passed
    // to register allocator
    SDValue Chain = Node->getOperand(0);
    SDValue XACCLowIn = Node->getOperand(1);
    SDValue XACCHighIn = Node->getOperand(2);
    SDValue Ptr = Node->getOperand(3);
    SDValue Offset = Node->getOperand(4);

    // Check immediate operand: extract constant value if possible
    int64_t ImmVal = 0;
    if (auto *C = dyn_cast<ConstantSDNode>(Offset)) {
      ImmVal = C->getSExtValue();
    } else {
      // If offset is not a constant, we cannot select this instruction
      // (ESP_LD_XACC_IP only accepts immediate offsets)
      SelectCode(Node);
      return true;
    }

    // Verify immediate range: [-1024, 1016], step 8 (ESP32P4 hardware
    // limitation)
    if (ImmVal < -1024 || ImmVal > 1016 || (ImmVal % 8) != 0) {
      SelectCode(Node);
      return true;
    }

    // Build MachineSDNode
    // Result types: [Ptr, XACC_LO, XACC_HI, Chain, Glue(optional)]
    SmallVector<EVT, 5> VTs = {XLenVT, MVT::i32, MVT::i32, MVT::Other,
                               MVT::Glue};
    SDVTList VTList = CurDAG->getVTList(VTs);

    // Build operand list
    // Note: Operand order must match instruction definition: (ins
    // XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1,
    // offset_256_8:$off2568)
    SmallVector<SDValue, 6> Ops = {
        XACCLowIn, XACCHighIn, Ptr,
        CurDAG->getSignedTargetConstant(ImmVal, DL, XLenVT), Chain};

    // Safely handle Glue operand (fix potential out-of-bounds access)
    // Node->getNumOperands() includes Chain, inputs, and optional Glue
    // If Glue exists, it's always the last operand
    if (Node->getGluedNode()) {
      Ops.push_back(Node->getOperand(Node->getNumOperands() - 1));
    }

    // Create machine instruction node
    unsigned Opc = Subtarget->useESPV2P2Instructions()
                       ? RISCV::ESP_LD_XACC_IP_2P2
                       : RISCV::ESP_LD_XACC_IP;
    SDNode *InstNode = CurDAG->getMachineNode(Opc, DL, VTList, Ops);

    // Copy memory operand information (MemOperand) to preserve alias analysis
    // info
    if (auto *MemNode = dyn_cast<MemSDNode>(Node)) {
      MachineMemOperand *MMO = MemNode->getMemOperand();
      CurDAG->setNodeMemRefs(cast<MachineSDNode>(InstNode), {MMO});
    }

    // Extract results from instruction
    // Original Node result order: 0:Ptr, 1:XACCLo, 2:XACCHi, 3:Chain, (4:Glue)
    SDValue PtrOut = SDValue(InstNode, 0);
    SDValue NewXACCLow = SDValue(InstNode, 1);
    SDValue NewXACCHigh = SDValue(InstNode, 2);
    SDValue InstChain = SDValue(InstNode, 3);
    SDValue InstGlue = SDValue(InstNode, 4);

    // Replace uses
    ReplaceUses(SDValue(Node, 0), PtrOut);      // Ptr
    ReplaceUses(SDValue(Node, 1), NewXACCLow);  // XACC Low
    ReplaceUses(SDValue(Node, 2), NewXACCHigh); // XACC High
    ReplaceUses(SDValue(Node, 3), InstChain);   // Chain

    // If original node produced Glue, replace it too
    if (Node->getValueType(Node->getNumValues() - 1) == MVT::Glue) {
      ReplaceUses(SDValue(Node, Node->getNumValues() - 1), InstGlue);
    }

    CurDAG->RemoveDeadNode(Node);
    return true;
  }
  default:
    return false;
  }
  llvm_unreachable("covered switch");
}
