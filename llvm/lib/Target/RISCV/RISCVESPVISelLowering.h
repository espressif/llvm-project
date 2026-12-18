//===-- RISCVESPVISelLowering.h - ESPV DAG Lowering Interface ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines ESPV-specific lowering functions for RISC-V.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVESPVISELLOWERING_H
#define LLVM_LIB_TARGET_RISCV_RISCVESPVISELLOWERING_H

#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetLowering.h"

namespace llvm {
class CallBase;
class RISCVSubtarget;
class RISCVTargetLowering;

namespace RISCV {

/// Fill IntrinsicInfo for ESPV memory intrinsics. Returns true if \p Intrinsic
/// is an ESPV mem intrinsic (Info is filled), false otherwise.
bool getESPVTgtMemIntrinsic(TargetLowering::IntrinsicInfo &Info,
                            const CallBase &I, unsigned Intrinsic);

// ESPV intrinsic lowering functions
SDValue lowerESPVIntrinsicWOChain(SDValue Op, SelectionDAG &DAG,
                                  const RISCVSubtarget &Subtarget);
SDValue lowerESPVIntrinsicWChain(SDValue Op, SelectionDAG &DAG,
                                 const RISCVSubtarget &Subtarget);
SDValue lowerESPVIntrinsicVoid(SDValue Op, SelectionDAG &DAG,
                               const RISCVSubtarget &Subtarget);
SDValue lowerESPVectorShuffle(SDValue Op, SelectionDAG &DAG,
                              const RISCVSubtarget &Subtarget);
SDValue lowerESPVVectorMaskExt(SDValue Op, SelectionDAG &DAG,
                               const RISCVSubtarget &Subtarget,
                               int64_t ExtTrueVal);
SDValue lowerESPVVectorMaskTrunc(SDValue Op, SelectionDAG &DAG,
                                 const RISCVSubtarget &Subtarget);
SDValue lowerESPVConcatVectors(SDValue Op, SelectionDAG &DAG,
                               const RISCVSubtarget &Subtarget);
SDValue lowerESPVExtractSubvector(SDValue Op, SelectionDAG &DAG,
                                  const RISCVSubtarget &Subtarget);

bool isESPVI32ChunkTileVectorType(MVT VT);
bool needESPVI32ChunkMemLowering(const RISCVSubtarget &Subtarget);
bool preferESPVScalarChunkMemOps(SelectionDAG &DAG, EVT MemVT,
                                 unsigned AddrSpace, Align Alignment,
                                 MachineMemOperand::Flags Flags);
SDValue combineESPVUnalignedTileCopy(StoreSDNode *Store, SelectionDAG &DAG,
                                     const RISCVSubtarget &Subtarget);

} // namespace RISCV
} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVESPVISELLOWERING_H
