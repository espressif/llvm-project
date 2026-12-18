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

/// Return the optimal ESPV vector type for aligned constant-size memcpy or
/// memmove lowering, or MVT::Other to fall back to scalar operations.
EVT getESPVOptimalMemOpType(LLVMContext &Context, const MemOp &Op,
                            const AttributeList &FuncAttributes);

/// Find optimal memop lowering for ESPV, guarding non-zero address spaces and
/// capping PIE vector memmove plans at 4 ops to avoid Q-register spilling.
bool findESPVOptimalMemOpLowering(
    const TargetLowering &TLI, LLVMContext &Context, std::vector<EVT> &MemOps,
    unsigned Limit, const MemOp &Op, unsigned DstAS, unsigned SrcAS,
    const AttributeList &FuncAttributes, EVT *LargestVT);

/// Return true if ESPV SelectionDAGInfo should lower \p Op via chained
/// post-increment 128-bit PIE loads/stores instead of generic load/store
/// expansion.
bool shouldUseESPVTargetMemOp(const MemOp &Op, unsigned Limit,
                              const AttributeList &FuncAttributes);

/// Emit chained post-increment 128-bit PIE loads/stores for aligned
/// constant-size memcpy, or return SDValue() to fall back.
SDValue emitESPVTargetCodeForMemcpy(SelectionDAG &DAG, const SDLoc &DL,
                                    SDValue Chain, SDValue Dst, SDValue Src,
                                    SDValue Size, Align DstAlign,
                                    Align SrcAlign, bool IsVolatile,
                                    bool AlwaysInline,
                                    MachinePointerInfo DstPtrInfo,
                                    MachinePointerInfo SrcPtrInfo);

/// Emit chained post-increment 128-bit PIE loads/stores (all loads before
/// stores) for aligned constant-size memmove, or return SDValue() to fall back.
SDValue emitESPVTargetCodeForMemmove(SelectionDAG &DAG, const SDLoc &DL,
                                     SDValue Chain, SDValue Dst, SDValue Src,
                                     SDValue Size, Align DstAlign,
                                     Align SrcAlign, bool IsVolatile,
                                     MachinePointerInfo DstPtrInfo,
                                     MachinePointerInfo SrcPtrInfo);

/// Return false if DAGCombiner must not merge stores into \p MemVT for ESPV.
bool canESPVMergeStoresTo(unsigned AS, EVT MemVT, const MachineFunction &MF);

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

SDValue lowerESPVI32ChunkVectorLoad(LoadSDNode *Load, SelectionDAG &DAG,
                                    const RISCVSubtarget &Subtarget);
SDValue lowerESPVI32ChunkVectorStore(StoreSDNode *Store, SelectionDAG &DAG,
                                     const RISCVSubtarget &Subtarget);
SDValue spillLaneValuesToTileQRVector(SelectionDAG &DAG, const SDLoc &DL,
                                      MVT VecMVT, ArrayRef<SDValue> LaneVals,
                                      SDValue Chain);

/// Returns true (and zeroes \p Fast) when an ESPV vector memory access must
/// be refused because \p AddrSpace is not the internal address space.
bool espvVectorMemBlockedByAddrSpace(unsigned AddrSpace, unsigned *Fast);
/// Returns true (and zeroes \p Fast) when an ESPV >=64-bit fixed-length
/// vector access requires natural alignment.
bool espvVectorMemRequiresNaturalAlignment(bool HasESPVTargetLowering, EVT VT,
                                           unsigned *Fast);

} // namespace RISCV
} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVESPVISELLOWERING_H
