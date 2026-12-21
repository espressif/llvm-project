//===-- RISCVESP32P4Memmove.cpp - ESP32-P4 memmove (overlap slice) --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RISCVESP32P4Memmove.h"
#include "RISCVESP32P4MemOptUtils.h"
#include "RISCVSubtarget.h"
#include "RISCVTargetMachine.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "riscv-esp32-p4-memmove"

namespace {
static constexpr char ESP32P4MemmoveNoReprocessMDName[] =
    "riscv.esp32p4.memmove.no_reprocess";

static bool isEsp32P4MemmoveNoReprocess(const MemMoveInst *M) {
  return M->getMetadata(ESP32P4MemmoveNoReprocessMDName) != nullptr;
}

/// A memmove can only be safely replaced with memcpy if we can prove there is
/// no overlap.
static bool canProveNoOverlapDstBeforeSrc(const MemMoveInst *M,
                                          const DataLayout &DL) {
  auto *LenC = dyn_cast<ConstantInt>(M->getLength());
  if (!LenC)
    return false;
  const uint64_t Len = LenC->getZExtValue();
  if (Len == 0)
    return true;
  std::optional<int64_t> Offset =
      M->getDest()->getPointerOffsetFrom(M->getSource(), DL);
  if (!Offset)
    return false;
  if (Len > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    return false;
  return *Offset <= -static_cast<int64_t>(Len);
}
} // namespace

namespace {
constexpr unsigned MemIntrinUnrollThresholdDefault = 150;
} // namespace

cl::opt<bool> llvm::EnableRISCVESP32P4Memmove(
    "riscv-esp32-p4-memmove", cl::init(false),
    cl::desc("Enable ESP32-P4 memmove intrinsics optimization"));

bool RISCVESP32P4MemmovePass::handleInstructionDeletion(
    Instruction *I, BasicBlock::iterator &BBI) {
  // Update iterator to next instruction before deletion
  BBI = std::next(I->getIterator());
  // Delete the instruction
  I->eraseFromParent();
  return true;
}

CallInst *RISCVESP32P4MemmovePass::createOptimizedMemMove(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size,
    MaybeAlign DstAlign, MaybeAlign SrcAlign, bool IsVolatile,
    const MemMoveInst *OriginalInst, bool NoReprocess) {
  CallInst *MemMoveCall =
      Builder.CreateMemMove(Dst, DstAlign, Src, SrcAlign, Size, IsVolatile);

  if (OriginalInst)
    MemMoveCall->copyMetadata(*OriginalInst);

  if (NoReprocess)
    MemMoveCall->setMetadata(ESP32P4MemmoveNoReprocessMDName,
                             MDNode::get(MemMoveCall->getContext(), {}));

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Created optimized memmove with "
                    << "dst_align=" << (DstAlign ? DstAlign->value() : 0)
                    << ", src_align=" << (SrcAlign ? SrcAlign->value() : 0)
                    << ", volatile=" << IsVolatile << "\n");

  return MemMoveCall;
}

void RISCVESP32P4MemmovePass::generateByteWiseBackwardCopy(IRBuilder<> &Builder,
                                                           Value *Dst,
                                                           Value *Src,
                                                           uint64_t Size) {
  using Config = ESP32P4OptimizationConfig;
  // Fully unrolling huge byte copies explodes SelectionDAG into a single
  // serialized memory chain and can make llc instruction selection hang or
  // take impractically long. Fall back to one llvm.memmove for large sizes.
  if (Size > Config::MAX_UNROLL_SIZE) {
    (void)createOptimizedMemMove(
        Builder, Dst, Src, Builder.getInt32(static_cast<uint32_t>(Size)),
        MaybeAlign(Align(1)), MaybeAlign(Align(1)), false, nullptr,
        /*NoReprocess=*/true);
    return;
  }

  Value *SrcEnd = Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(), Src,
                                                     Size, "src.end");
  Value *DstEnd = Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(), Dst,
                                                     Size, "dst.end");

  // Pure byte-level backward copy - safe and correct
  for (uint64_t I = 0; I < Size; I++) {
    Value *SrcByte = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), SrcEnd, -(int64_t)(I + 1), "src.byte");
    Value *DstByte = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), DstEnd, -(int64_t)(I + 1), "dst.byte");

    Value *Data = Builder.CreateLoad(Builder.getInt8Ty(), SrcByte, "byte.data");
    Builder.CreateStore(Data, DstByte);
  }
}

void RISCVESP32P4MemmovePass::createRuntimeDispatch(
    MemMoveInst *M, BasicBlock::iterator &BBI, bool IsVarSize,
    std::function<void(IRBuilder<> &, Value *, Value *, Value *)>
        BackwardGenerator,
    std::function<void(IRBuilder<> &, Value *, Value *, Value *)>
        CustomForwardCopy) {
  ChangedCFG = true;
  IRBuilder<> Builder(M);
  Value *Dst = M->getRawDest();
  Value *Src = M->getRawSource();
  Value *Size = M->getLength();

  // For constant size, skip zero size check (caller has handled)
  BasicBlock *CurrentBB = Builder.GetInsertBlock();
  BasicBlock *RestBB;

  if (IsVarSize) {
    // Variable size: need runtime zero size check
    Value *IsZero = Builder.CreateICmpEQ(
        Size, ConstantInt::get(Size->getType(), 0), "size.is.zero");

    // Create zero size and non-zero size branches
    BasicBlock *ZeroSizeBB = BasicBlock::Create(
        CurrentBB->getContext(), "zero.size", CurrentBB->getParent());
    BasicBlock *NonZeroSizeBB = BasicBlock::Create(
        CurrentBB->getContext(), "non.zero.size", CurrentBB->getParent());

    RestBB =
        CurrentBB->splitBasicBlock(std::next(M->getIterator()), "memmove.end");
    CurrentBB->getTerminator()->eraseFromParent();

    Builder.SetInsertPoint(CurrentBB);
    Builder.CreateCondBr(IsZero, ZeroSizeBB, NonZeroSizeBB);

    // Zero size branch: directly jump to end
    Builder.SetInsertPoint(ZeroSizeBB);
    Builder.CreateBr(RestBB);

    // Set start point for overlap check
    Builder.SetInsertPoint(NonZeroSizeBB);
  } else {
    // Constant size: directly perform overlap check
    RestBB =
        CurrentBB->splitBasicBlock(std::next(M->getIterator()), "memmove.end");
    CurrentBB->getTerminator()->eraseFromParent();
    Builder.SetInsertPoint(CurrentBB);
  }

  // Runtime overlap check: dst <= src ? (or dst < src, depending on
  // the specific situation)
  Value *DstInt = Builder.CreatePtrToInt(Dst, Builder.getInt32Ty());
  Value *SrcInt = Builder.CreatePtrToInt(Src, Builder.getInt32Ty());

  // Most cases use ULE, but some unaligned cases use ULT
  // Here we use more conservative ULE, caller can adjust according to needs
  Value *NoOverlap = Builder.CreateICmpULE(DstInt, SrcInt, "dst.leq.src");

  // Create forward and backward copy basic blocks
  Function *F = CurrentBB->getParent();
  BasicBlock *ForwardBB =
      BasicBlock::Create(F->getContext(), "forward.copy", F, RestBB);
  BasicBlock *BackwardBB =
      BasicBlock::Create(F->getContext(), "backward.copy", F, RestBB);

  Builder.CreateCondBr(NoOverlap, ForwardBB, BackwardBB);

  // Forward copy when dst <= src (low-to-high). The other branch handles dst >
  // src. Optimized forward lowering may use memcpy; memmove overlap is resolved
  // by this split.
  Builder.SetInsertPoint(ForwardBB);
  if (CustomForwardCopy)
    CustomForwardCopy(Builder, Dst, Src, Size);
  else
    (void)createOptimizedMemMove(Builder, Dst, Src, Size, M->getDestAlign(),
                                 M->getSourceAlign(), M->isVolatile(), M,
                                 /*NoReprocess=*/true);
  Builder.CreateBr(RestBB);

  // Backward copy path: use provided generator
  Builder.SetInsertPoint(BackwardBB);
  BackwardGenerator(Builder, Dst, Src, Size);
  Builder.CreateBr(RestBB);

  // Delete original memmove instruction
  handleInstructionDeletion(M, BBI);
}

bool RISCVESP32P4MemmovePass::processConstantSizeDispatcher(
    MemMoveInst *M, BasicBlock::iterator &BBI, uint64_t MinSize,
    std::function<void(IRBuilder<> &, Value *, Value *, uint64_t)>
        BackwardGenerator) {
  (void)MinSize;

  // Read length from the intrinsic; do not rely on member Len from
  // getMemmoveKind().
  auto *LenC = cast<ConstantInt>(M->getLength());
  if (LenC->isZero()) {
    return handleInstructionDeletion(M, BBI);
  }

  createRuntimeDispatch(
      M, BBI, false, // IsVarSize = false
      [this, BackwardGenerator](IRBuilder<> &Builder, Value *Dst, Value *Src,
                                Value *Size) {
        uint64_t ConstSize = cast<ConstantInt>(Size)->getZExtValue();
        BackwardGenerator(Builder, Dst, Src, ConstSize);
      });

  return true;
}

bool RISCVESP32P4MemmovePass::processConstantSizeWithAlignment(
    MemMoveInst *M, BasicBlock::iterator &BBI, AlignmentCombo Combo) {
  ProcessingConfig config = getProcessingConfig(Combo);

  return processConstantSizeDispatcher(M, BBI, config.MinSize,
                                       config.BackwardGenerator);
}

RISCVESP32P4MemmovePass::ProcessingConfig
RISCVESP32P4MemmovePass::getProcessingConfig(AlignmentCombo Combo) {
  using Config = ESP32P4OptimizationConfig;
  switch (Combo) {
  case AlignmentCombo::Dst16Src16:
    return ProcessingConfig(
        Config::SIMD_REGISTER_SIZE,
        [this](IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
          Value *DstInt = Builder.CreatePtrToInt(Dst, Builder.getInt64Ty());
          Value *SrcInt = Builder.CreatePtrToInt(Src, Builder.getInt64Ty());
          generateOptimizedBackwardCopyDst16Src16(Builder, Dst, Src, Size,
                                                  DstInt, SrcInt);
        });
  case AlignmentCombo::Dst16Src8:
    return ProcessingConfig(
        ESP32P4OptimizationConfig::SIMD_REGISTER_SIZE,
        [this](IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
          generateOptimizedBackwardCopyDst16Src8(Builder, Dst, Src, Size);
        });
  case AlignmentCombo::Dst8Src16:
    return ProcessingConfig(
        ESP32P4OptimizationConfig::SIMD_REGISTER_SIZE,
        [this](IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
          generateOptimizedBackwardCopyDst8Src16(Builder, Dst, Src, Size);
        });
  case AlignmentCombo::Dst8Src8:
    return ProcessingConfig(
        ESP32P4OptimizationConfig::SIMD_REGISTER_SIZE,
        [this](IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
          generateOptimizedBackwardCopyDst8Src8(Builder, Dst, Src, Size);
        });
  case AlignmentCombo::ScalarUnalignedConst:
    return ProcessingConfig(
        8, [this](IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
          generateByteWiseBackwardCopy(Builder, Dst, Src, Size);
        });
  }
  llvm_unreachable("Unknown Alignment combination");
}

bool RISCVESP32P4MemmovePass::processDstUnalignConstMemIntrinBypass(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  using Config = ESP32P4OptimizationConfig;

  if (Len == 0)
    return handleInstructionDeletion(M, BBI);

  // Forward branch would become @llvm.memcpy and then RISCVEsp32P4MemIntrin may
  // lower dst-unaligned copies (e.g. Src8 or Src16) to helpers slower than
  // plain widened loads for sizes through ~47B. Require src>=8 so i64 chunks
  // in emitForwardSmallCopyBypassingMemCpyIntrinsic are legal.
  if (Config::shouldSimpleUnroll(Len) && Config::isWellAligned(SrcAlignValue)) {
    createRuntimeDispatch(
        M, BBI, /*IsVarSize=*/false,
        [this](IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size) {
          uint64_t ConstSize = cast<ConstantInt>(Size)->getZExtValue();
          generateByteWiseBackwardCopy(Builder, Dst, Src, ConstSize);
        },
        [this](IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size) {
          uint64_t ConstSize = cast<ConstantInt>(Size)->getZExtValue();
          emitForwardSmallCopyBypassingMemCpyIntrinsic(Builder, Dst, Src,
                                                       ConstSize);
        });
    return true;
  }

  return processConstantSizeWithAlignment(M, BBI,
                                          AlignmentCombo::ScalarUnalignedConst);
}

bool RISCVESP32P4MemmovePass::processDstUnalignSrcUnalignConst(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  return processDstUnalignConstMemIntrinBypass(M, BBI);
}

RISCVESP32P4MemmovePass::MemmoveKind
RISCVESP32P4MemmovePass::getMemmoveKind(MemMoveInst *M) {
  using Config = ESP32P4OptimizationConfig;
  MaybeAlign SrcAlign = M->getSourceAlign();
  MaybeAlign DstAlign = M->getDestAlign();
  SrcAlignValue = SrcAlign ? SrcAlign->value() : 1;
  DstAlignValue = DstAlign ? DstAlign->value() : 1;
  if (ConstantInt *CI = dyn_cast<ConstantInt>(M->getLength())) {
    Len = CI->getZExtValue();
    SizeValue = nullptr;
    if (Config::isDivisibleBy16(SrcAlignValue) &&
        Config::isDivisibleBy16(DstAlignValue)) {
      if (Config::isDivisibleBy16(Len))
        return MemmoveKind::Dst16Src16_Const16;
      if (Config::isDivisibleBy8(Len))
        return MemmoveKind::Dst16Src16_Const8;
      return MemmoveKind::Dst16Src16_OtherConst;
    }
    if (Config::isDivisibleBy8(SrcAlignValue) &&
        Config::isDivisibleBy16(DstAlignValue) &&
        !Config::isDivisibleBy16(SrcAlignValue))
      return MemmoveKind::Dst16Src8_Const;
    if (Config::isDivisibleBy16(SrcAlignValue) &&
        Config::isDivisibleBy8(DstAlignValue) &&
        !Config::isDivisibleBy16(DstAlignValue))
      return MemmoveKind::Dst8Src16_Const;
    if (Config::isDivisibleBy8(SrcAlignValue) &&
        Config::isDivisibleBy8(DstAlignValue) &&
        !Config::isDivisibleBy16(SrcAlignValue) &&
        !Config::isDivisibleBy16(DstAlignValue))
      return MemmoveKind::Dst8Src8_Const;
    if (Config::isDivisibleBy16(DstAlignValue) &&
        !Config::isDivisibleBy8(SrcAlignValue))
      return MemmoveKind::Dst16SrcUnalign_Const;
    if (Config::isDivisibleBy8(DstAlignValue) &&
        !Config::isDivisibleBy8(SrcAlignValue))
      return MemmoveKind::Dst8SrcUnalign_Const;
    if (Config::isDivisibleBy16(SrcAlignValue) &&
        !Config::isDivisibleBy8(DstAlignValue))
      return MemmoveKind::DstUnalignSrc16_Const;
    return MemmoveKind::DstUnalignSrcUnalign_Const;
  }
  Len = 0;
  SizeValue = M->getLength();
  if (Config::isDivisibleBy16(SrcAlignValue) &&
      Config::isDivisibleBy16(DstAlignValue))
    return MemmoveKind::Dst16Src16_Var;
  if (Config::isDivisibleBy8(SrcAlignValue) &&
      Config::isDivisibleBy16(DstAlignValue) &&
      !Config::isDivisibleBy16(SrcAlignValue))
    return MemmoveKind::Dst16Src8_Var;
  if (Config::isDivisibleBy16(SrcAlignValue) &&
      Config::isDivisibleBy8(DstAlignValue) &&
      !Config::isDivisibleBy16(DstAlignValue))
    return MemmoveKind::Dst8Src16_Var;
  if (Config::isDivisibleBy8(SrcAlignValue) &&
      Config::isDivisibleBy8(DstAlignValue) &&
      !Config::isDivisibleBy16(SrcAlignValue) &&
      !Config::isDivisibleBy16(DstAlignValue))
    return MemmoveKind::Dst8Src8_Var;
  if (Config::isDivisibleBy16(DstAlignValue) &&
      !Config::isDivisibleBy8(SrcAlignValue))
    return MemmoveKind::Dst16SrcUnalign_Var;
  if (Config::isDivisibleBy8(DstAlignValue) &&
      !Config::isDivisibleBy8(SrcAlignValue))
    return MemmoveKind::Dst8SrcUnalign_Var;
  if (Config::isDivisibleBy16(SrcAlignValue) &&
      !Config::isDivisibleBy8(DstAlignValue))
    return MemmoveKind::DstUnalignSrc16_Var;
  return MemmoveKind::DstUnalignSrcUnalign_Var;
}

bool RISCVESP32P4MemmovePass::processMemmoveToSIMD(MemMoveInst *M,
                                                   BasicBlock::iterator &BBI) {
  if (!isa<ConstantInt>(M->getLength()) &&
      !M->getLength()->getType()->isIntegerTy(32)) {
    // Runtime variable-size paths use 32-bit offsets on riscv32; do not
    // truncate a wider length and leave it to generic lowering.
    return false;
  }

  MemmoveKind Kind = getMemmoveKind(M);
  switch (Kind) {
  case MemmoveKind::Dst16Src16_Const16:
  case MemmoveKind::Dst16Src16_Const8:
  case MemmoveKind::Dst16Src16_OtherConst:
    return processDst16Src16Const(M, BBI, Kind);
  case MemmoveKind::Dst16Src8_Const:
    return processDst16Src8Const(M, BBI);
  case MemmoveKind::Dst8Src16_Const:
    return processDst8Src16Const(M, BBI);
  case MemmoveKind::Dst8Src8_Const:
    return processDst8Src8Const(M, BBI);
  case MemmoveKind::Dst16SrcUnalign_Const:
    return processDst16SrcUnalignConst(M, BBI);
  case MemmoveKind::Dst8SrcUnalign_Const:
    return processDst8SrcUnalignConst(M, BBI);
  case MemmoveKind::DstUnalignSrc16_Const:
    return processDstUnalignSrc16Const(M, BBI);
  case MemmoveKind::DstUnalignSrcUnalign_Const:
    return processDstUnalignSrcUnalignConst(M, BBI);
  case MemmoveKind::Dst16Src16_Var:
    return processDst16Src16Var(M, BBI);
  case MemmoveKind::Dst16Src8_Var:
    return processDst16Src8Var(M, BBI);
  case MemmoveKind::Dst8Src16_Var:
    return processDst8Src16Var(M, BBI);
  case MemmoveKind::Dst8Src8_Var:
    return processDst8Src8Var(M, BBI);
  case MemmoveKind::Dst16SrcUnalign_Var:
    return processDst16SrcUnalignVar(M, BBI);
  // Dst8SrcUnalign_Var intentionally uses this conservative shared handler;
  // source alignment is checked inside it before selecting forward widening.
  case MemmoveKind::DstUnalignSrcUnalign_Var:
  case MemmoveKind::Dst8SrcUnalign_Var:
  case MemmoveKind::DstUnalignSrc16_Var:
    return processDstUnalignSrcUnalignVar(M, BBI);
  default:
    return false;
  }
}

bool RISCVESP32P4MemmovePass::convertMemmoveToMemcpy(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Converting memmove to memcpy: " << *M
                    << "\n");

  // Create equivalent memcpy instruction
  IRBuilder<> Builder(M);

  // Create memcpy call, keep all original properties
  CallInst *NewMemcpy = Builder.CreateMemCpy(
      M->getRawDest(), M->getDestAlign(), M->getRawSource(),
      M->getSourceAlign(), M->getLength(), M->isVolatile());

  // Copy metadata
  NewMemcpy->copyMetadata(*M);

  // Copy debug information
  if (M->getDebugLoc())
    NewMemcpy->setDebugLoc(M->getDebugLoc());

  // Update MemorySSA (if needed)
  if (MSSAU) {
    auto *LastDef = cast<MemoryDef>(MSSA->getMemoryAccess(M));
    auto *NewAccess =
        MSSAU->createMemoryAccessAfter(NewMemcpy, nullptr, LastDef);
    MSSAU->insertDef(cast<MemoryDef>(NewAccess), /*RenameUses=*/true);
  }

  // Delete original memmove instruction
  handleInstructionDeletion(M, BBI);

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Successfully converted to memcpy: "
                    << *NewMemcpy << "\n");
  return true;
}

bool RISCVESP32P4MemmovePass::iterateOnFunction(Function &F) {
  bool MadeChange = false;

  // Preprocessing stage: convert memmove to memcpy only when no-overlap is
  // provable. Overlapping ranges must preserve memmove semantics.
  for (BasicBlock &BB : F) {
    for (BasicBlock::iterator BI = BB.begin(), BE = BB.end(); BI != BE;) {
      Instruction *I = &*BI++;

      if (auto *M = dyn_cast<MemMoveInst>(I)) {
        if (M->isVolatile() || M->getDestAddressSpace() != 0 ||
            M->getSourceAddressSpace() != 0)
          continue;

        // Convert even if the call carries no_reprocess (the replacement is
        // memcpy, so this pass will not recurse on it).
        const DataLayout &DL = F.getParent()->getDataLayout();
        if (canProveNoOverlapDstBeforeSrc(M, DL)) {
          BasicBlock::iterator TempBI = BI;
          --TempBI; // Point to current instruction
          if (convertMemmoveToMemcpy(M, TempBI)) {
            MadeChange = true;
            BI = TempBI; // Update iterator
          }
          continue;
        }

        if (isEsp32P4MemmoveNoReprocess(M))
          continue;
      }
    }
  }

  // Main processing stage: process remaining memory operations
  for (BasicBlock &BB : F) {
    for (BasicBlock::iterator BI = BB.begin(), BE = BB.end(); BI != BE;) {
      Instruction *I = &*BI++;

      if (auto *M = dyn_cast<MemMoveInst>(I)) {
        if (M->isVolatile() || M->getDestAddressSpace() != 0 ||
            M->getSourceAddressSpace() != 0)
          continue;
        if (isEsp32P4MemmoveNoReprocess(M))
          continue;

        // Process remaining memmove (already excluded dst < src case)
        if (processMemmoveToSIMD(M, BI)) {
          MadeChange = true;
        }
      }
    }
  }

  return MadeChange;
}

bool RISCVESP32P4MemmovePass::runImpl(Function &F, TargetLibraryInfo *TLI_,
                                      AAResults *AA_, AssumptionCache *AC_,
                                      DominatorTree *DT_,
                                      PostDominatorTree *PDT_, MemorySSA *MSSA_,
                                      ScalarEvolution *SE_,
                                      FunctionAnalysisManager &AM) {
  bool MadeChange = false;
  ChangedCFG = false;
  TLI = TLI_;
  AA = AA_;
  AC = AC_;
  DT = DT_;
  PDT = PDT_;
  MSSA = MSSA_;
  MemorySSAUpdater MSSAU_(MSSA_);
  MSSAU = &MSSAU_;
  SE = SE_; // Set ScalarEvolution

  while (true) {
    if (!iterateOnFunction(F))
      break;
    MadeChange = true;
  }

  return MadeChange;
}

static bool hasCandidateMemMove(const Function &F) {
  for (const BasicBlock &BB : F)
    for (const Instruction &I : BB)
      if (const auto *M = dyn_cast<MemMoveInst>(&I))
        if (!M->isVolatile() && M->getDestAddressSpace() == 0 &&
            M->getSourceAddressSpace() == 0)
          return true;
  return false;
}

PreservedAnalyses RISCVESP32P4MemmovePass::run(Function &F,
                                               FunctionAnalysisManager &AM) {
  if (!EnableRISCVESP32P4Memmove && !EnableEsp32P4MemOpt)
    return PreservedAnalyses::all();
  if (!TM || !TM->getSubtargetImpl(F)->hasESPVTargetLowering())
    return PreservedAnalyses::all();
  if (!isEligibleForESPVMemOpt(F))
    return PreservedAnalyses::all();
  if (!hasCandidateMemMove(F))
    return PreservedAnalyses::all();

  auto &TLI = AM.getResult<TargetLibraryAnalysis>(F);
  auto *AA = &AM.getResult<AAManager>(F);
  auto *AC = &AM.getResult<AssumptionAnalysis>(F);
  auto *DT = &AM.getResult<DominatorTreeAnalysis>(F);
  auto *PDT = &AM.getResult<PostDominatorTreeAnalysis>(F);
  auto *MSSA = &AM.getResult<MemorySSAAnalysis>(F);
  auto *SE = &AM.getResult<ScalarEvolutionAnalysis>(F); // Get ScalarEvolution
  TheModule = F.getParent();
  bool MadeChange = runImpl(F, &TLI, AA, AC, DT, PDT, &MSSA->getMSSA(), SE, AM);
  if (!MadeChange)
    return PreservedAnalyses::all();
  // Runtime dispatch splits blocks; do not claim CFG/MemorySSA.
  if (ChangedCFG)
    return PreservedAnalyses::none();

  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<MemorySSAAnalysis>();
  return PA;
}

namespace {

Value *combineEspV64LowHighToV128(IRBuilder<> &B, Value *VL, Value *VH) {
  return B.CreateShuffleVector(
      VL, VH,
      ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
}

Value *extractEspV128LowV64(IRBuilder<> &B, Value *V128) {
  return B.CreateShuffleVector(V128, V128,
                               ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7});
}

Value *extractEspV128HighV64(IRBuilder<> &B, Value *V128) {
  return B.CreateShuffleVector(V128, V128,
                               ArrayRef<int>{8, 9, 10, 11, 12, 13, 14, 15});
}

} // namespace

bool RISCVESP32P4MemmovePass::processDst16Src16Const(MemMoveInst *M,
                                                     BasicBlock::iterator &BBI,
                                                     MemmoveKind Kind) {
  return processConstantSizeWithAlignment(M, BBI, AlignmentCombo::Dst16Src16);
}

void RISCVESP32P4MemmovePass::generateOptimizedBackwardCopyDst16Src16(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size, Value *DstInt,
    Value *SrcInt) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Generating correct backward copy, size="
                    << Size << "\n");

  // Complete decomposition: size = 128*x + 16*y + 8*z + 4*a + 2*b + 1*c
  uint64_t Blocks128 = Size / 128;
  uint64_t RemainingAfter128 = Size % 128;

  uint64_t Blocks16 = RemainingAfter128 / 16;
  uint64_t RemainingAfter16 = RemainingAfter128 % 16;

  uint64_t Blocks8 = RemainingAfter16 / 8;
  uint64_t RemainingAfter8 = RemainingAfter16 % 8;

  uint64_t Blocks4 = RemainingAfter8 / 4;
  uint64_t RemainingAfter4 = RemainingAfter8 % 4;

  uint64_t Blocks2 = RemainingAfter4 / 2;
  uint64_t Blocks1 = RemainingAfter4 % 2;

  // Calculate the exact offset of each part (backward copy order)
  uint64_t Offset1 = Size - Blocks1;           // 1-byte end position
  uint64_t Offset2 = Offset1 - Blocks2 * 2;    // 2-byte end position
  uint64_t Offset4 = Offset2 - Blocks4 * 4;    // 4-byte end position
  uint64_t Offset8 = Offset4 - Blocks8 * 8;    // 8-byte end position
  uint64_t Offset16 = Offset8 - Blocks16 * 16; // 16-byte end position
  uint64_t Offset128 =
      Offset16 - Blocks128 * 128; // 128-byte end position (should be 0)

  assert(Offset128 == 0 && "128-byte offset should be 0");

  // Backward copy: strict order 1→2→4→8→16→128. First: 1 byte (if any).
  if (Blocks1 > 0) {
    Value *Block1Src = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Src, Size - 1, "block1.src");
    Value *Block1Dst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Dst, Size - 1, "block1.dst");

    Value *Data =
        Builder.CreateLoad(Builder.getInt8Ty(), Block1Src, "load.1byte");
    Builder.CreateStore(Data, Block1Dst);

    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed 1 byte at offset "
                      << (Size - 1) << "\n");
  }

  // Second step: process 2 bytes (if any)
  if (Blocks2 > 0) {
    Value *Block2Src = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Src, Offset1 - 2, "block2.src");
    Value *Block2Dst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Dst, Offset1 - 2, "block2.dst");

    Value *SrcPtr16 = Builder.CreateBitCast(
        Block2Src, PointerType::get(Builder.getInt16Ty(), 0), "src.ptr16");
    Value *Data =
        Builder.CreateLoad(Builder.getInt16Ty(), SrcPtr16, "load.2bytes");

    Value *DstPtr16 = Builder.CreateBitCast(
        Block2Dst, PointerType::get(Builder.getInt16Ty(), 0), "dst.ptr16");
    Builder.CreateStore(Data, DstPtr16);

    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed 2 bytes at offset "
                      << (Offset1 - 2) << "\n");
  }

  // Third step: process 4 bytes (if any)
  if (Blocks4 > 0) {
    Value *Block4Src = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Src, Offset2 - 4, "block4.src");
    Value *Block4Dst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Dst, Offset2 - 4, "block4.dst");

    Value *SrcPtr32 = Builder.CreateBitCast(
        Block4Src, PointerType::get(Builder.getInt32Ty(), 0), "src.ptr32");
    Value *Data =
        Builder.CreateLoad(Builder.getInt32Ty(), SrcPtr32, "load.4bytes");

    Value *DstPtr32 = Builder.CreateBitCast(
        Block4Dst, PointerType::get(Builder.getInt32Ty(), 0), "dst.ptr32");
    Builder.CreateStore(Data, DstPtr32);

    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed 4 bytes at offset "
                      << (Offset2 - 4) << "\n");
  }

  // Fourth step: process 8 bytes (if any)
  if (Blocks8 > 0) {
    Value *Block8Src = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Src, Offset4 - 8, "block8.src");
    Value *Block8Dst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Dst, Offset4 - 8, "block8.dst");

    // 8-byte chunk: vld.h.64.ip.m then vst.h.64.ip.m (explicit v8i8)
    auto [V8, SrcNext] = createEspVldH64IpM(Builder, Block8Src, 0);
    (void)SrcNext;
    createEspVstH64IpM(Builder, V8, Block8Dst, 0);

    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed 8 bytes at offset "
                      << (Offset4 - 8) << "\n");
  }

  // Fifth step: 16-byte blocks (if any), backward (high-offset block first).
  if (Blocks16 > 0) {
    assert(Blocks16 < 8 && "Blocks16 should be less than 8 for register limit");

    uint64_t Blocks16Offset = Offset8 - Blocks16 * 16; // i.e. Offset16

    // Highest block offset first, down to 0, so source bytes not yet copied
    // are not overwritten.
    for (uint64_t I = 0; I < Blocks16; ++I) {
      uint64_t BlockOffset =
          Blocks16Offset + (Blocks16 - 1 - I) * 16; // high block first
      Value *Blocks16SrcI = Builder.CreateConstInBoundsGEP1_64(
          Builder.getInt8Ty(), Src, BlockOffset, "Blocks16.src");
      Value *Blocks16DstI = Builder.CreateConstInBoundsGEP1_64(
          Builder.getInt8Ty(), Dst, BlockOffset, "Blocks16.dst");
      (void)emitBackwardDst16Src16OneBlock_Ptr(Builder, Blocks16SrcI,
                                               Blocks16DstI);
    }

    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed " << Blocks16
                      << " x 16-byte blocks (backward order) from offset "
                      << Blocks16Offset << "\n");
  }

  // Sixth step: process 128-byte blocks (if any) - backward processing
  if (Blocks128 > 0) {
    // 128-byte blocks start at offset 0, end address is Blocks128 * 128
    Value *Blocks128EndSrc = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Src, Blocks128 * 128 - 16, "Blocks128.end.src");
    Value *Blocks128EndDst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Dst, Blocks128 * 128 - 16, "Blocks128.end.dst");

    if (Blocks128 > static_cast<uint64_t>(MemIntrinUnrollThresholdDefault)) {
      generateLoopBased128BlockBackwardCopy(Builder, Blocks128EndSrc,
                                            Blocks128EndDst, Blocks128);
    } else {
      generateUnrolled128BlockBackwardCopy(Builder, Blocks128EndSrc,
                                           Blocks128EndDst, Blocks128);
    }
    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed " << Blocks128
                      << " x 128B\n");
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Completed backward copy decomposition\n");
}

void RISCVESP32P4MemmovePass::generateLoopBased128BlockBackwardCopy(
    IRBuilder<> &Builder, Value *EndSrc, Value *EndDst, uint64_t NumBlocks) {
  // Use loop dispatcher with ptr (no ptr2int): 8x (.m vld then vst) per
  // 128-byte block
  generateLoopDispatcher(
      Builder, EndSrc, EndDst, NumBlocks, "dst16src16.128backward",
      [this](IRBuilder<> &B, Value *&SrcPtr, Value *&DstPtr, Value *LoopIndex) {
        for (int I = 0; I < 8; ++I) {
          std::tie(SrcPtr, DstPtr) =
              emitBackwardDst16Src16OneBlock_Ptr(B, SrcPtr, DstPtr);
        }
      });

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Generated 128B backward loop for "
                    << NumBlocks << " iterations\n");
}

void RISCVESP32P4MemmovePass::generateUnrolled128BlockBackwardCopy(
    IRBuilder<> &Builder, Value *EndSrc, Value *EndDst, uint64_t NumBlocks) {
  Value *SrcPtr = EndSrc;
  Value *DstPtr = EndDst;

  // Completely unrolled: 8x (.m vld then vst) per 128-byte block (ptr in/out)
  for (uint64_t Block = 0; Block < NumBlocks; ++Block) {
    for (int I = 0; I < 8; ++I) {
      std::tie(SrcPtr, DstPtr) =
          emitBackwardDst16Src16OneBlock_Ptr(Builder, SrcPtr, DstPtr);
    }
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Unrolled " << NumBlocks
                    << " x 128B blocks\n");
}

void RISCVESP32P4MemmovePass::generateLoopDispatcher(
    IRBuilder<> &Builder, Value *InitSrcAddr, Value *InitDstAddr,
    uint64_t NumIterations, const std::string &LoopName,
    std::function<void(IRBuilder<> &, Value *&, Value *&, Value *)>
        BodyGenerator) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Loop dispatcher for " << LoopName << ", "
                    << NumIterations << " iterations\n");

  // Create loop basic blocks
  Function *F = getCurrentFunction(Builder);
  BasicBlock *LoopHeaderBB =
      BasicBlock::Create(F->getContext(), LoopName + ".loop.header", F);
  BasicBlock *LoopBodyBB =
      BasicBlock::Create(F->getContext(), LoopName + ".loop.body", F);
  BasicBlock *LoopExitBB =
      BasicBlock::Create(F->getContext(), LoopName + ".loop.exit", F);

  // Jump to loop header
  Builder.CreateBr(LoopHeaderBB);

  // Loop header: set PHI node and loop condition (addr type = type of
  // InitSrcAddr, may be ptr or i32)
  Builder.SetInsertPoint(LoopHeaderBB);
  Type *AddrTy = InitSrcAddr->getType();
  PHINode *LoopIndex = Builder.CreatePHI(Builder.getInt32Ty(), 2, "loop.index");
  PHINode *CurrentSrc = Builder.CreatePHI(AddrTy, 2, "current.src");
  PHINode *CurrentDst = Builder.CreatePHI(AddrTy, 2, "current.dst");

  // Initial value
  LoopIndex->addIncoming(Builder.getInt32(0),
                         Builder.GetInsertBlock()->getSinglePredecessor());
  CurrentSrc->addIncoming(InitSrcAddr,
                          Builder.GetInsertBlock()->getSinglePredecessor());
  CurrentDst->addIncoming(InitDstAddr,
                          Builder.GetInsertBlock()->getSinglePredecessor());

  // Loop condition
  Value *LoopCond = Builder.CreateICmpULT(
      LoopIndex, Builder.getInt32(NumIterations), "loop.cond");
  Builder.CreateCondBr(LoopCond, LoopBodyBB, LoopExitBB);

  // Loop body: execute specific SIMD operation
  Builder.SetInsertPoint(LoopBodyBB);
  Value *NewSrcAddr = CurrentSrc;
  Value *NewDstAddr = CurrentDst;

  // Call provided loop body generator
  BodyGenerator(Builder, NewSrcAddr, NewDstAddr, LoopIndex);

  // Update loop variable
  Value *NextIndex =
      Builder.CreateAdd(LoopIndex, Builder.getInt32(1), "next.index");
  LoopIndex->addIncoming(NextIndex, LoopBodyBB);
  CurrentSrc->addIncoming(NewSrcAddr, LoopBodyBB);
  CurrentDst->addIncoming(NewDstAddr, LoopBodyBB);

  Builder.CreateBr(LoopHeaderBB);

  // Loop exit
  Builder.SetInsertPoint(LoopExitBB);

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Loop dispatcher completed for "
                    << LoopName << "\n");
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::emitBackwardDst16Src16OneBlock_Ptr(
    IRBuilder<> &Builder, Value *SrcPtr, Value *DstPtr) {
  // Both sides Align(16): one vld.128/vst.128. Two vld.l.64 + shuffle collapses
  // to the same Q low-half in ISel and drops the first 8 bytes (board FAIL).
  auto [V128, NextSrc] = createEspVld128IpM(Builder, SrcPtr, -16);
  Value *NextDst = createEspVst128IpM(Builder, V128, DstPtr, -16);
  return {NextSrc, NextDst};
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::createEspVld128IpM(IRBuilder<> &Builder, Value *SrcPtr,
                                            int Step) {
  Type *I32Ty = Builder.getInt32Ty();
  Function *F = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vld_128_ip, {});
  Value *Args[] = {SrcPtr, ConstantInt::getSigned(I32Ty, Step)};
  CallInst *Call = Builder.CreateCall(F, Args, "vld128ip.m");
  Call->addFnAttr(Attribute::AlwaysInline);
  Value *Vec = Builder.CreateExtractValue(Call, 0, "vld128ip.m.vec");
  Value *NextPtr = Builder.CreateExtractValue(Call, 1, "vld128ip.m.nextptr");
  return {Vec, NextPtr};
}

Value *RISCVESP32P4MemmovePass::createEspVst128IpM(IRBuilder<> &Builder,
                                                   Value *Vec, Value *DstPtr,
                                                   int Step) {
  Type *I32Ty = Builder.getInt32Ty();
  Function *F = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vst_128_ip, {});
  Value *Args[] = {Vec, DstPtr, ConstantInt::getSigned(I32Ty, Step)};
  CallInst *Call = Builder.CreateCall(F, Args, "vst128ip.m");
  Call->addFnAttr(Attribute::AlwaysInline);
  return Call;
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::createEspVld128IpMThenVst128IpM(IRBuilder<> &Builder,
                                                         Value *SrcPtr,
                                                         Value *DstPtr,
                                                         int Step) {
  auto [Vec, NextSrcPtr] = createEspVld128IpM(Builder, SrcPtr, Step);
  Value *NextDstPtr = createEspVst128IpM(Builder, Vec, DstPtr, Step);
  return {NextSrcPtr, NextDstPtr};
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::createEspVldH64IpM(IRBuilder<> &Builder, Value *SrcPtr,
                                            int Step) {
  Type *I32Ty = Builder.getInt32Ty();
  Function *F = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vld_h_64_ip, {});
  CallInst *Call = Builder.CreateCall(
      F, {SrcPtr, ConstantInt::getSigned(I32Ty, Step)}, "vldh64ip.m");
  Call->addFnAttr(Attribute::AlwaysInline);
  Value *Vec = Builder.CreateExtractValue(Call, 0, "vldh64ip.m.vec");
  Value *NextPtr = Builder.CreateExtractValue(Call, 1, "vldh64ip.m.nextptr");
  return {Vec, NextPtr};
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::createEspVldL64IpM(IRBuilder<> &Builder, Value *SrcPtr,
                                            int Step) {
  Type *I32Ty = Builder.getInt32Ty();
  Function *F = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vld_l_64_ip, {});
  CallInst *Call = Builder.CreateCall(
      F, {SrcPtr, ConstantInt::getSigned(I32Ty, Step)}, "vldl64ip.m");
  Call->addFnAttr(Attribute::AlwaysInline);
  Value *Vec = Builder.CreateExtractValue(Call, 0, "vldl64ip.m.vec");
  Value *NextPtr = Builder.CreateExtractValue(Call, 1, "vldl64ip.m.nextptr");
  return {Vec, NextPtr};
}

Value *RISCVESP32P4MemmovePass::createEspVstH64IpM(IRBuilder<> &Builder,
                                                   Value *Vec, Value *DstPtr,
                                                   int Step) {
  Type *I32Ty = Builder.getInt32Ty();
  Function *F = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vst_h_64_ip, {});
  CallInst *Call = Builder.CreateCall(
      F, {Vec, DstPtr, ConstantInt::getSigned(I32Ty, Step)}, "vsth64ip.m");
  Call->addFnAttr(Attribute::AlwaysInline);
  return Call;
}

Value *RISCVESP32P4MemmovePass::createEspVstL64IpM(IRBuilder<> &Builder,
                                                   Value *Vec, Value *DstPtr,
                                                   int Step) {
  Type *I32Ty = Builder.getInt32Ty();
  Function *F = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vst_l_64_ip, {});
  CallInst *Call = Builder.CreateCall(
      F, {Vec, DstPtr, ConstantInt::getSigned(I32Ty, Step)}, "vstl64ip.m");
  Call->addFnAttr(Attribute::AlwaysInline);
  return Call;
}

CallInst *RISCVESP32P4MemmovePass::createOptimizedMemCpy(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size,
    MaybeAlign DstAlign, MaybeAlign SrcAlign, bool IsVolatile,
    const MemMoveInst *OriginalInst) {
  // Create memcpy call
  CallInst *MemcpyCall =
      Builder.CreateMemCpy(Dst, DstAlign, Src, SrcAlign, Size, IsVolatile);

  // If original instruction is provided, copy its metadata
  if (OriginalInst) {
    MemcpyCall->copyMetadata(*OriginalInst);
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Created optimized memcpy with "
                    << "dst_align=" << (DstAlign ? DstAlign->value() : 0)
                    << ", src_align=" << (SrcAlign ? SrcAlign->value() : 0)
                    << ", volatile=" << IsVolatile << "\n");

  return MemcpyCall;
}

Function *
RISCVESP32P4MemmovePass::getCurrentFunction(IRBuilder<> &Builder) const {
  return Builder.GetInsertBlock()->getParent();
}

Value *RISCVESP32P4MemmovePass::createPtrToIntAddr(IRBuilder<> &Builder,
                                                   Value *Ptr,
                                                   const std::string &Name) {
  // ESP32-P4 uses 32-bit address space
  Value *IntAddr = Builder.CreatePtrToInt(Ptr, Builder.getInt32Ty(),
                                          Name.empty() ? "ptr.addr" : Name);

  return IntAddr;
}

void RISCVESP32P4MemmovePass::generateOptimizedBackwardCopyDispatcher(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Alignment,
    std::function<void(IRBuilder<> &, Value *, Value *, uint64_t, uint64_t,
                       uint64_t)>
        UnrollGenerator,
    std::function<void(IRBuilder<> &, Value *, Value *, uint64_t, uint64_t,
                       uint64_t)>
        LoopGenerator) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Backend dispatcher for " << Alignment
                    << "-byte aligned copy, size=" << Size << "\n");

  // 1. Process tail non-aligned bytes
  uint64_t Remainder = Size % Alignment;
  if (Remainder > 0) {
    Value *TailSrc = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Src, Size - Remainder, "tail.src");
    Value *TailDst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), Dst, Size - Remainder, "tail.dst");

    // Historically Alignment==16 used TailAlign=1 so llvm.memcpy could handle
    // mixed dst/src tail alignment (e.g. dst16/src8). On riscv32, align-1
    // memcpy may widen to i64 load/store that the ESP32-P4 backend cannot
    // select. Emit explicit i8 copies for that case (Remainder < 16).
    uint64_t TailAlign = (Alignment == 16) ? 1 : Alignment;
    if (TailAlign == 1) {
      // This is a backward copy (runtime dst > src): the tail is the highest
      // addresses, so copy high-to-low within the tail. A forward loop would
      // destroy source bytes when 0 < dst-src < Remainder (e.g. dst=src+8,
      // Size=28 -> Remainder=12) before they are read.
      for (int64_t I = (int64_t)Remainder - 1; I >= 0; --I) {
        Value *S = Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(),
                                                      TailSrc, I, "tail.src.b");
        Value *D = Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(),
                                                      TailDst, I, "tail.dst.b");
        Value *B = Builder.CreateLoad(Builder.getInt8Ty(), S, "tail.ld");
        Builder.CreateStore(B, D);
      }
      LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed " << Remainder
                        << " tail bytes (scalar i8, high-to-low)\n");
    } else {
      Builder.CreateMemCpy(TailDst, Align(TailAlign), TailSrc, Align(TailAlign),
                           Builder.getInt32(Remainder), false);
      LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed " << Remainder
                        << " Remainder bytes with " << TailAlign
                        << "-byte Alignment\n");
    }
  }

  // 2. Process aligned blocks
  uint64_t Blocks = (Size - Remainder) / Alignment;
  if (Blocks > 0) {
    // Select unroll or loop version based on block number
    // Use LLVM's default unroll threshold, but adjust for larger blocks (e.g.
    // 16 bytes)
    uint64_t Threshold = static_cast<uint64_t>(MemIntrinUnrollThresholdDefault);
    if (Alignment == 16) {
      Threshold =
          Threshold / 2; // 16-byte block is larger, reduce unroll threshold
    }

    if (Blocks <= Threshold) {
      // Small loop: fully unroll
      LLVM_DEBUG(dbgs() << "RISCVESP32P4: Using unrolled version for " << Blocks
                        << " blocks\n");
      UnrollGenerator(Builder, Dst, Src, Size, Remainder, Blocks);
    } else {
      // Large loop: generate loop structure
      LLVM_DEBUG(dbgs() << "RISCVESP32P4: Using loop version for " << Blocks
                        << " blocks\n");
      LoopGenerator(Builder, Dst, Src, Size, Remainder, Blocks);
    }
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Backend dispatcher completed\n");
}

void RISCVESP32P4MemmovePass::generateUnrolledDispatcher(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t NumBlocks, uint64_t BlockSize,
    int64_t SrcOffsetFromEnd, int64_t DstOffsetFromEnd,
    const std::string &CopyName,
    std::function<void(IRBuilder<> &, Value *&, Value *&, uint64_t)>
        BlockGenerator) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Unrolled " << CopyName << ", "
                    << NumBlocks << " x " << BlockSize << "B blocks\n");

  // Calculate starting address (from end offset)
  Value *SrcStartAddr = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Src, Size - Remainder + SrcOffsetFromEnd,
      "src.start.addr");
  Value *DstStartAddr = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Dst, Size - Remainder + DstOffsetFromEnd,
      "dst.start.addr");

  // Convert to integer address
  Value *SrcAddr = Builder.CreatePtrToInt(SrcStartAddr, Builder.getInt32Ty());
  Value *DstAddr = Builder.CreatePtrToInt(DstStartAddr, Builder.getInt32Ty());

  // Fully unrolled: use improved step mode
  for (uint64_t I = 0; I < NumBlocks; ++I) {
    BlockGenerator(Builder, SrcAddr, DstAddr, I);
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Unrolled " << NumBlocks << " x "
                    << BlockSize << "B blocks using " << CopyName << "\n");
}

bool RISCVESP32P4MemmovePass::processDst16Src8Const(MemMoveInst *M,
                                                    BasicBlock::iterator &BBI) {
  return processConstantSizeWithAlignment(M, BBI, AlignmentCombo::Dst16Src8);
}

void RISCVESP32P4MemmovePass::generateOptimizedBackwardCopyDst16Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
  // Use backend dispatcher to handle generic logic
  generateOptimizedBackwardCopyDispatcher(
      Builder, Dst, Src, Size, /*Alignment=*/16,
      // Unroll version generator
      [this](IRBuilder<> &B, Value *Dst, Value *Src, uint64_t Size,
             uint64_t Remainder, uint64_t Blocks) {
        generateUnrolledBackwardCopyDst16Src8(B, Dst, Src, Size, Remainder,
                                              Blocks);
      },
      // Loop version generator
      [this](IRBuilder<> &B, Value *Dst, Value *Src, uint64_t Size,
             uint64_t Remainder, uint64_t Blocks) {
        generateLoopBackwardCopyDst16Src8(B, Dst, Src, Size, Remainder, Blocks);
      });
}

void RISCVESP32P4MemmovePass::generateUnrolledBackwardCopyDst16Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks16) {
  // Use unroll dispatcher to handle generic logic
  generateUnrolledDispatcher(
      Builder, Dst, Src, Size, Remainder, Blocks16, /*BlockSize=*/16,
      /*SrcOffsetFromEnd=*/-8, /*DstOffsetFromEnd=*/-16, "dst16src8.backward",
      [this](IRBuilder<> &B, Value *&SrcAddr, Value *&DstAddr, uint64_t) {
        std::tie(SrcAddr, DstAddr) =
            emitBackwardDst16Src8OneBlock_I32(B, SrcAddr, DstAddr);
      });
}

void RISCVESP32P4MemmovePass::generateLoopBackwardCopyDst16Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks16) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Loop backward copy dst16-src8, "
                    << Blocks16 << " blocks\n");

  // Calculate number of 128-byte blocks (8 16-byte blocks) and remaining
  // 16-byte blocks
  uint64_t Blocks128 = Blocks16 / 8;   // Number of complete 128-byte blocks
  uint64_t Remaining16 = Blocks16 % 8; // Number of remaining 16-byte blocks

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: " << Blocks128 << " x 128B blocks + "
                    << Remaining16 << " x 16B blocks\n");

  // First stage: process 128-byte blocks (if any)
  if (Blocks128 > 0) {
    generateLoop128ByteBackwardCopyDst16Src8(Builder, Dst, Src, Size, Remainder,
                                             Blocks128);
  }

  // Second stage: process remaining 16-byte blocks (if any)
  if (Remaining16 > 0) {
    generateRemaining16ByteBackwardCopyDst16Src8(
        Builder, Dst, Src, Size, Remainder, Blocks128, Remaining16);
  }
}

void RISCVESP32P4MemmovePass::generateLoop128ByteBackwardCopyDst16Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks128) {
  // 128-byte block region; last block: high 8 bytes of src (reverse starts
  // here).
  Value *Last128BlockSrcHigh = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Src, Size - Remainder - 8, "last.128block.src.high");
  Value *Last128BlockDst = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Dst, Size - Remainder - 16, "last.128block.dst");

  generateLoopDispatcher(
      Builder, Last128BlockSrcHigh, Last128BlockDst, Blocks128, "dst16src8.128",
      [this](IRBuilder<> &B, Value *&SrcAddr, Value *&DstAddr,
             Value *LoopIndex) {
        (void)LoopIndex;
        for (int I = 0; I < 8; ++I) {
          std::tie(SrcAddr, DstAddr) =
              emitBackwardDst16Src8OneBlock_Ptr(B, SrcAddr, DstAddr);
        }
      });

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Generated 128B loop for " << Blocks128
                    << " iterations\n");
}

void RISCVESP32P4MemmovePass::generateRemaining16ByteBackwardCopyDst16Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks128, uint64_t Remaining16) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processing remaining " << Remaining16
                    << " x 16B blocks\n");

  // Calculate correct position of remaining 16-byte block region.
  uint64_t Blocks128Size =
      Blocks128 * 128; // Total size of 128-byte block region

  // The starting address of the last remaining 16-byte block's high 8 bytes
  Value *Remaining16SrcHigh = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Src, Size - Remainder - Blocks128Size - 8,
      "remaining.src.high");
  Value *Remaining16Dst = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Dst, Size - Remainder - Blocks128Size - 16,
      "remaining.dst");

  Value *SrcPtr = Remaining16SrcHigh;
  Value *DstPtr = Remaining16Dst;
  // The block generator advances both pointers, so no loop index is needed.
  while (Remaining16-- > 0) {
    std::tie(SrcPtr, DstPtr) =
        emitBackwardDst16Src8OneBlock_Ptr(Builder, SrcPtr, DstPtr);
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed remaining " << Remaining16
                    << " x 16B blocks\n");
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::emitBackwardDst16Src8OneBlock_Ptr(IRBuilder<> &Builder,
                                                           Value *SrcPtr,
                                                           Value *DstPtr) {
  // Src Align(8): vld.h then vld.l into one Q (not two vld.l — same Bug2 trap).
  auto [VH, P1] = createEspVldH64IpM(Builder, SrcPtr, -8);
  auto [VL, P2] = createEspVldL64IpM(Builder, P1, -8);
  Value *V128 = combineEspV64LowHighToV128(Builder, VL, VH);
  Value *NextDst = createEspVst128IpM(Builder, V128, DstPtr, -16);
  return {P2, NextDst};
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::emitBackwardDst16Src8OneBlock_I32(IRBuilder<> &Builder,
                                                           Value *SrcAddrI32,
                                                           Value *DstAddrI32) {
  Type *I32Ty = Builder.getInt32Ty();
  Value *SrcPtr = Builder.CreateIntToPtr(SrcAddrI32, Builder.getPtrTy());
  Value *DstPtr = Builder.CreateIntToPtr(DstAddrI32, Builder.getPtrTy());
  auto [NS, ND] = emitBackwardDst16Src8OneBlock_Ptr(Builder, SrcPtr, DstPtr);
  return {Builder.CreatePtrToInt(NS, I32Ty), Builder.CreatePtrToInt(ND, I32Ty)};
}

bool RISCVESP32P4MemmovePass::processDst8Src16Const(MemMoveInst *M,
                                                    BasicBlock::iterator &BBI) {
  return processConstantSizeWithAlignment(M, BBI, AlignmentCombo::Dst8Src16);
}

void RISCVESP32P4MemmovePass::generateOptimizedBackwardCopyDst8Src16(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
  // Use backend dispatcher to handle generic logic
  generateOptimizedBackwardCopyDispatcher(
      Builder, Dst, Src, Size, /*Alignment=*/16,
      // Unroll version generator
      [this](IRBuilder<> &B, Value *Dst, Value *Src, uint64_t Size,
             uint64_t Remainder, uint64_t Blocks) {
        generateUnrolledBackwardCopyDst8Src16(B, Dst, Src, Size, Remainder,
                                              Blocks);
      },
      // Loop version generator
      [this](IRBuilder<> &B, Value *Dst, Value *Src, uint64_t Size,
             uint64_t Remainder, uint64_t Blocks) {
        generateLoopBackwardCopyDst8Src16(B, Dst, Src, Size, Remainder, Blocks);
      });
}

void RISCVESP32P4MemmovePass::generateUnrolledBackwardCopyDst8Src16(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks16) {
  // Use unroll dispatcher to handle generic logic
  // Dst starts at high 8B of the last block: vst.128 needs Align(16), dst is
  // only Align(8), so emit splits into vst.h.64 + vst.l.64.
  generateUnrolledDispatcher(
      Builder, Dst, Src, Size, Remainder, Blocks16, /*BlockSize=*/16,
      /*SrcOffsetFromEnd=*/-16, /*DstOffsetFromEnd=*/-8, "dst8src16.backward",
      [this](IRBuilder<> &B, Value *&SrcAddr, Value *&DstAddr, uint64_t I) {
        (void)I;
        std::tie(SrcAddr, DstAddr) =
            emitBackwardDst8Src16OneBlock_I32(B, SrcAddr, DstAddr);
      });
}

void RISCVESP32P4MemmovePass::generateLoopBackwardCopyDst8Src16(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks16) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Loop backward copy dst8-src16, "
                    << Blocks16 << " blocks\n");

  // Calculate number of 128-byte blocks (8 16-byte blocks) and remaining
  // 16-byte blocks
  uint64_t Blocks128 = Blocks16 / 8;   // Number of complete 128-byte blocks
  uint64_t Remaining16 = Blocks16 % 8; // Number of remaining 16-byte blocks

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: " << Blocks128 << " x 128B blocks + "
                    << Remaining16 << " x 16B blocks\n");

  // First stage: process 128-byte blocks (if any)
  if (Blocks128 > 0) {
    generateLoop128ByteBackwardCopyDst8Src16(Builder, Dst, Src, Size, Remainder,
                                             Blocks128);
  }

  // Second stage: process remaining 16-byte blocks (if any)
  if (Remaining16 > 0) {
    generateRemaining16ByteBackwardCopyDst8Src16(
        Builder, Dst, Src, Size, Remainder, Blocks128, Remaining16);
  }
}

void RISCVESP32P4MemmovePass::generateLoop128ByteBackwardCopyDst8Src16(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks128) {
  // Last 16B of the 128B region: src at block start; dst at high 8B (vst.h+l).
  Value *Last128BlockSrc = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Src, Size - Remainder - 16, "last.128block.src");
  Value *Last128BlockDstHigh = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Dst, Size - Remainder - 8, "last.128block.dst.high");

  generateLoopDispatcher(
      Builder, Last128BlockSrc, Last128BlockDstHigh, Blocks128, "dst8src16.128",
      [this](IRBuilder<> &B, Value *&SrcAddr, Value *&DstAddr,
             Value *LoopIndex) {
        (void)LoopIndex;
        for (int I = 0; I < 8; ++I) {
          std::tie(SrcAddr, DstAddr) =
              emitBackwardDst8Src16OneBlock_Ptr(B, SrcAddr, DstAddr);
        }
      });

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Generated 128B loop for " << Blocks128
                    << " iterations\n");
}

void RISCVESP32P4MemmovePass::generateRemaining16ByteBackwardCopyDst8Src16(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks128, uint64_t Remaining16) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processing remaining " << Remaining16
                    << " x 16B blocks (dst8-src16)\n");

  uint64_t Blocks128Size = Blocks128 * 128;

  // Last remaining 16B block: src at block start; dst at high 8B.
  Value *Remaining16Src = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Src, Size - Remainder - Blocks128Size - 16,
      "remaining.src");
  Value *Remaining16DstHigh = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Dst, Size - Remainder - Blocks128Size - 8,
      "remaining.dst.high");

  Value *SrcPtr = Remaining16Src;
  Value *DstPtr = Remaining16DstHigh;
  for (uint64_t I = 0; I < Remaining16; ++I) {
    (void)I;
    std::tie(SrcPtr, DstPtr) =
        emitBackwardDst8Src16OneBlock_Ptr(Builder, SrcPtr, DstPtr);
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed remaining " << Remaining16
                    << " x 16B blocks (dst8-src16)\n");
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::emitBackwardDst8Src16OneBlock_Ptr(IRBuilder<> &Builder,
                                                           Value *SrcPtr,
                                                           Value *DstPtr) {
  // Src Align(16), Dst Align(8). Do not vld.128 + extract + vst.l/vst.l: subreg
  // COPY into VST_*_64_IP_2P2 hits MC "Unhandled encodeInstruction length".
  // Mirror dst8src8: vld.h/vld.l then vst.h/vst.l from the high half pointer.
  Value *SrcHigh = Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(),
                                                      SrcPtr, 8, "src16.high");
  auto [VH, P1] = createEspVldH64IpM(Builder, SrcHigh, -8);
  auto [VL, P2] = createEspVldL64IpM(Builder, P1, -8);
  (void)P2;
  Value *D1 = createEspVstH64IpM(Builder, VH, DstPtr, -8);
  Value *NextDst = createEspVstL64IpM(Builder, VL, D1, -8);
  Value *NextSrc = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), SrcPtr, -16, "src16.prev");
  return {NextSrc, NextDst};
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::emitBackwardDst8Src16OneBlock_I32(IRBuilder<> &Builder,
                                                           Value *SrcAddrI32,
                                                           Value *DstAddrI32) {
  Type *I32Ty = Builder.getInt32Ty();
  Value *SrcPtr = Builder.CreateIntToPtr(SrcAddrI32, Builder.getPtrTy());
  Value *DstPtr = Builder.CreateIntToPtr(DstAddrI32, Builder.getPtrTy());
  auto [NS, ND] = emitBackwardDst8Src16OneBlock_Ptr(Builder, SrcPtr, DstPtr);
  return {Builder.CreatePtrToInt(NS, I32Ty), Builder.CreatePtrToInt(ND, I32Ty)};
}

bool RISCVESP32P4MemmovePass::processDst8Src8Const(MemMoveInst *M,
                                                   BasicBlock::iterator &BBI) {
  return processConstantSizeWithAlignment(M, BBI, AlignmentCombo::Dst8Src8);
}

void RISCVESP32P4MemmovePass::generateOptimizedBackwardCopyDst8Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
  // Use backend dispatcher to handle generic logic
  generateOptimizedBackwardCopyDispatcher(
      Builder, Dst, Src, Size, /*Alignment=*/16,
      // Unroll version generator
      [this](IRBuilder<> &B, Value *Dst, Value *Src, uint64_t Size,
             uint64_t Remainder, uint64_t Blocks) {
        generateUnrolledBackwardCopyDst8Src8(B, Dst, Src, Size, Remainder,
                                             Blocks);
      },
      // Loop version generator
      [this](IRBuilder<> &B, Value *Dst, Value *Src, uint64_t Size,
             uint64_t Remainder, uint64_t Blocks) {
        generateLoopBackwardCopyDst8Src8(B, Dst, Src, Size, Remainder, Blocks);
      });
}

void RISCVESP32P4MemmovePass::generateUnrolledBackwardCopyDst8Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks16) {
  // Use unroll dispatcher to handle generic logic
  generateUnrolledDispatcher(
      Builder, Dst, Src, Size, Remainder, Blocks16, /*BlockSize=*/16,
      /*SrcOffsetFromEnd=*/-8, /*DstOffsetFromEnd=*/-8, "dst8src8.backward",
      [this](IRBuilder<> &B, Value *&SrcAddr, Value *&DstAddr, uint64_t I) {
        (void)I;
        std::tie(SrcAddr, DstAddr) =
            emitBackwardDst8Src8OneBlock_I32(B, SrcAddr, DstAddr);
      });
}

void RISCVESP32P4MemmovePass::generateLoopBackwardCopyDst8Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks16) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Loop backward copy dst8-src8, "
                    << Blocks16 << " blocks\n");

  // Calculate the number of 128-byte blocks (8 16-byte blocks) and the
  // remaining 16-byte blocks
  uint64_t Blocks128 = Blocks16 / 8;   // Full 128-byte blocks
  uint64_t Remaining16 = Blocks16 % 8; // Remaining 16-byte blocks

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: " << Blocks128 << " x 128B blocks + "
                    << Remaining16 << " x 16B blocks\n");

  // First stage: process 128-byte blocks (if any)
  if (Blocks128 > 0) {
    generateLoop128ByteBackwardCopyDst8Src8(Builder, Dst, Src, Size, Remainder,
                                            Blocks128);
  }

  // Second stage: process remaining 16-byte blocks (if any)
  if (Remaining16 > 0) {
    generateRemaining16ByteBackwardCopyDst8Src8(
        Builder, Dst, Src, Size, Remainder, Blocks128, Remaining16);
  }
}

void RISCVESP32P4MemmovePass::generateLoop128ByteBackwardCopyDst8Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks128) {
  // Calculate the start and end positions of the 128-byte block region.
  // The starting address of the last 128-byte block (from here, reverse
  // processing).
  Value *Last128BlockSrc = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Src, Size - Remainder - 8, "last.128block.src");
  Value *Last128BlockDst = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Dst, Size - Remainder - 8, "last.128block.dst");

  // Use loop dispatcher with ptr addresses (explicit .m SSA)
  generateLoopDispatcher(
      Builder, Last128BlockSrc, Last128BlockDst, Blocks128, "dst8src8.128",
      [this](IRBuilder<> &B, Value *&SrcAddr, Value *&DstAddr,
             Value *LoopIndex) {
        (void)LoopIndex;
        for (int I = 0; I < 8; ++I) {
          std::tie(SrcAddr, DstAddr) =
              emitBackwardDst8Src8OneBlock_Ptr(B, SrcAddr, DstAddr);
        }
      });

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Generated 128B loop for " << Blocks128
                    << " iterations\n");
}

void RISCVESP32P4MemmovePass::generateRemaining16ByteBackwardCopyDst8Src8(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size,
    uint64_t Remainder, uint64_t Blocks128, uint64_t Remaining16) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processing remaining " << Remaining16
                    << " x 16B blocks (dst8-src8)\n");

  // Calculate the correct position of the remaining 16-byte block region
  uint64_t Blocks128Size =
      Blocks128 * 128; // Total size of the 128-byte block region

  // The remaining 16-byte block region is before the 128-byte block region
  // The starting address of the last remaining 16-byte block
  Value *Remaining16Src = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Src, Size - Remainder - Blocks128Size - 8,
      "remaining.src");
  Value *Remaining16Dst = Builder.CreateConstInBoundsGEP1_64(
      Builder.getInt8Ty(), Dst, Size - Remainder - Blocks128Size - 8,
      "remaining.dst");

  Value *SrcPtr = Remaining16Src;
  Value *DstPtr = Remaining16Dst;
  for (uint64_t I = 0; I < Remaining16; ++I) {
    (void)I;
    std::tie(SrcPtr, DstPtr) =
        emitBackwardDst8Src8OneBlock_Ptr(Builder, SrcPtr, DstPtr);
  }

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processed remaining " << Remaining16
                    << " x 16B blocks (dst8-src8)\n");
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::emitBackwardDst8Src8OneBlock_Ptr(IRBuilder<> &Builder,
                                                          Value *SrcPtr,
                                                          Value *DstPtr) {
  auto [VH, P1] = createEspVldH64IpM(Builder, SrcPtr, -8);
  auto [VL, P2] = createEspVldL64IpM(Builder, P1, -8);
  Value *V128 = combineEspV64LowHighToV128(Builder, VL, VH);
  Value *H64 = extractEspV128HighV64(Builder, V128);
  Value *L64 = extractEspV128LowV64(Builder, V128);
  Value *D1 = createEspVstH64IpM(Builder, H64, DstPtr, -8);
  Value *D2 = createEspVstL64IpM(Builder, L64, D1, -8);
  return {P2, D2};
}

std::pair<Value *, Value *>
RISCVESP32P4MemmovePass::emitBackwardDst8Src8OneBlock_I32(IRBuilder<> &Builder,
                                                          Value *SrcAddrI32,
                                                          Value *DstAddrI32) {
  Type *I32Ty = Builder.getInt32Ty();
  Value *SrcPtr = Builder.CreateIntToPtr(SrcAddrI32, Builder.getPtrTy());
  Value *DstPtr = Builder.CreateIntToPtr(DstAddrI32, Builder.getPtrTy());
  auto [NS, ND] = emitBackwardDst8Src8OneBlock_Ptr(Builder, SrcPtr, DstPtr);
  return {Builder.CreatePtrToInt(NS, I32Ty), Builder.CreatePtrToInt(ND, I32Ty)};
}

void RISCVESP32P4MemmovePass::emitForwardSmallCopyBypassingMemCpyIntrinsic(
    IRBuilder<> &Builder, Value *Dst, Value *Src, uint64_t Size) {
  using Config = ESP32P4OptimizationConfig;
  assert(Size > 0 && Config::shouldSimpleUnroll(Size) &&
         "emitForwardSmallCopyBypassingMemCpyIntrinsic: size out of range");

  Type *I8Ty = Builder.getInt8Ty();
  uint64_t Off = 0;

  while (Off + 8 <= Size) {
    Value *SP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Src, Off, "fwd.cp.src.i64");
    Value *V = Builder.CreateAlignedLoad(Builder.getInt64Ty(), SP, Align(8),
                                         "fwd.cp.ld.i64");
    Value *DP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Dst, Off, "fwd.cp.dst.i64");
    Builder.CreateAlignedStore(V, DP, Align(1));
    Off += 8;
  }
  if (Off + 4 <= Size) {
    Value *SP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Src, Off, "fwd.cp.src.i32");
    Value *V = Builder.CreateAlignedLoad(Builder.getInt32Ty(), SP, Align(4),
                                         "fwd.cp.ld.i32");
    Value *DP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Dst, Off, "fwd.cp.dst.i32");
    Builder.CreateAlignedStore(V, DP, Align(1));
    Off += 4;
  }
  if (Off + 2 <= Size) {
    Value *SP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Src, Off, "fwd.cp.src.i16");
    Value *V = Builder.CreateAlignedLoad(Builder.getInt16Ty(), SP, Align(2),
                                         "fwd.cp.ld.i16");
    Value *DP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Dst, Off, "fwd.cp.dst.i16");
    Builder.CreateAlignedStore(V, DP, Align(1));
    Off += 2;
  }
  if (Off < Size) {
    assert(Off + 1 == Size && "emitForwardSmallCopy: leftover must be 1 byte");
    Value *SP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Src, Off, "fwd.cp.src.i8");
    Value *V = Builder.CreateLoad(I8Ty, SP, "fwd.cp.ld.i8");
    Value *DP =
        Builder.CreateConstInBoundsGEP1_64(I8Ty, Dst, Off, "fwd.cp.dst.i8");
    Builder.CreateStore(V, DP);
  }
}

bool RISCVESP32P4MemmovePass::processDst16SrcUnalignConst(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  return processConstantSizeWithAlignment(M, BBI,
                                          AlignmentCombo::ScalarUnalignedConst);
}

bool RISCVESP32P4MemmovePass::processDstUnalignSrc16Const(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  return processDstUnalignConstMemIntrinBypass(M, BBI);
}

bool RISCVESP32P4MemmovePass::processDst8SrcUnalignConst(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  return processConstantSizeWithAlignment(M, BBI,
                                          AlignmentCombo::ScalarUnalignedConst);
}

void RISCVESP32P4MemmovePass::generateCorrectBackwardCopyDst16Src16(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size32,
    MemmoveKind Kind) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Correct backward copy dst16-src16\n");

  // Check if it is medium size (16-127 bytes)
  Value *IsMedium =
      Builder.CreateICmpULT(Size32, Builder.getInt32(128), "is.medium");

  Function *F = getCurrentFunction(Builder);
  BasicBlock *MediumBB =
      BasicBlock::Create(F->getContext(), "medium.backward", F);
  BasicBlock *LargeBB =
      BasicBlock::Create(F->getContext(), "large.backward", F);
  BasicBlock *ExitBB = BasicBlock::Create(F->getContext(), "backward.exit", F);

  Builder.CreateCondBr(IsMedium, MediumBB, LargeBB);

  // Medium size processing (16-127 bytes): first Remainder, then 16-byte blocks
  Builder.SetInsertPoint(MediumBB);
  {
    // Remainder bytes = size32 % 16; number of full 16-byte blocks = size32
    // / 16.
    Value *RemainderBytes =
        Builder.CreateURem(Size32, Builder.getInt32(16), "Remainder16");
    Value *Blocks16 =
        Builder.CreateUDiv(Size32, Builder.getInt32(16), "Blocks16");

    // End of range: src + size and dst + size.
    Value *SrcEnd =
        Builder.CreateInBoundsGEP(Builder.getInt8Ty(), Src, Size32, "src.end");
    Value *DstEnd =
        Builder.CreateInBoundsGEP(Builder.getInt8Ty(), Dst, Size32, "dst.end");

    // First step: process Remainder bytes (last 0-15 bytes)
    Value *HasRemainder = Builder.CreateICmpNE(
        RemainderBytes, Builder.getInt32(0), "has.Remainder");

    BasicBlock *RemainderBB =
        BasicBlock::Create(F->getContext(), "medium.Remainder", F);
    BasicBlock *Blocks16BB =
        BasicBlock::Create(F->getContext(), "medium.Blocks16", F);

    Builder.CreateCondBr(HasRemainder, RemainderBB, Blocks16BB);

    // Process Remainder bytes: use existing generateSmallMemmoveBackward
    Builder.SetInsertPoint(RemainderBB);
    {
      // Calculate start address of Remainder part
      Value *RemainderSrc = Builder.CreateInBoundsGEP(
          Builder.getInt8Ty(), SrcEnd, Builder.CreateNeg(RemainderBytes),
          "Remainder.src");
      Value *RemainderDst = Builder.CreateInBoundsGEP(
          Builder.getInt8Ty(), DstEnd, Builder.CreateNeg(RemainderBytes),
          "Remainder.dst");

      generateSmallMemmoveBackward(Builder, RemainderBB, RemainderDst,
                                   RemainderSrc, RemainderBytes, Blocks16BB);
    }

    // Correct version: first load, then decrement address
    Builder.SetInsertPoint(Blocks16BB);
    {
      Value *HasBlocks =
          Builder.CreateICmpNE(Blocks16, Builder.getInt32(0), "has.Blocks16");

      BasicBlock *SIMDLoopBB =
          BasicBlock::Create(F->getContext(), "simd.loop", F);

      // Initial SIMD pointer: start of the last full 16-byte block in the
      // block region. E.g. size=64 -> src+48; size=19 -> src+0 after remainder.
      Value *BlocksEndOffset = Builder.CreateMul(Blocks16, Builder.getInt32(16),
                                                 "blocks.total.size");
      Value *LastBlockStart = Builder.CreateSub(
          BlocksEndOffset, Builder.getInt32(16), "last.block.start");
      Value *SrcByteOff;
      Value *DstByteOff;
      switch (Kind) {
      case MemmoveKind::Dst16Src16_Var:
        SrcByteOff = Builder.getInt32(0);
        DstByteOff = Builder.getInt32(0);
        break;
      case MemmoveKind::Dst16Src8_Var:
        SrcByteOff = Builder.getInt32(8);
        DstByteOff = Builder.getInt32(0);
        break;
      case MemmoveKind::Dst8Src16_Var:
        // Dst is only Align(8): vst.h/vst.l from the high half of the block.
        SrcByteOff = Builder.getInt32(0);
        DstByteOff = Builder.getInt32(8);
        break;
      case MemmoveKind::Dst8Src8_Var:
        SrcByteOff = Builder.getInt32(8);
        DstByteOff = Builder.getInt32(8);
        break;
      default:
        SrcByteOff = Builder.getInt32(0);
        DstByteOff = Builder.getInt32(0);
        break;
      }
      Value *AdjSrc = Builder.CreateAdd(LastBlockStart, SrcByteOff);
      Value *AdjDst = Builder.CreateAdd(LastBlockStart, DstByteOff);
      Value *InitialSrcAddr = Builder.CreateInBoundsGEP(
          Builder.getInt8Ty(), Src, AdjSrc, "initial.src.addr");
      Value *InitialDstAddr = Builder.CreateInBoundsGEP(
          Builder.getInt8Ty(), Dst, AdjDst, "initial.dst.addr");

      Builder.CreateCondBr(HasBlocks, SIMDLoopBB, ExitBB);

      Builder.SetInsertPoint(SIMDLoopBB);

      Type *I8PtrTy = PointerType::get(Builder.getInt8Ty(), 0);
      PHINode *BlockCounter =
          Builder.CreatePHI(Builder.getInt32Ty(), 2, "block.counter");
      PHINode *CurrentSrcAddr =
          Builder.CreatePHI(I8PtrTy, 2, "current.src.addr");
      PHINode *CurrentDstAddr =
          Builder.CreatePHI(I8PtrTy, 2, "current.dst.addr");

      BlockCounter->addIncoming(Blocks16, Blocks16BB);
      CurrentSrcAddr->addIncoming(InitialSrcAddr, Blocks16BB);
      CurrentDstAddr->addIncoming(InitialDstAddr, Blocks16BB);

      Value *NewSrcAddr = nullptr;
      Value *NewDstAddr = nullptr;
      switch (Kind) {
      case MemmoveKind::Dst16Src16_Var:
        std::tie(NewSrcAddr, NewDstAddr) = createEspVld128IpMThenVst128IpM(
            Builder, CurrentSrcAddr, CurrentDstAddr, -16);
        break;
      case MemmoveKind::Dst8Src16_Var:
        std::tie(NewSrcAddr, NewDstAddr) = emitBackwardDst8Src16OneBlock_Ptr(
            Builder, CurrentSrcAddr, CurrentDstAddr);
        break;
      case MemmoveKind::Dst16Src8_Var:
        std::tie(NewSrcAddr, NewDstAddr) = emitBackwardDst16Src8OneBlock_Ptr(
            Builder, CurrentSrcAddr, CurrentDstAddr);
        break;
      case MemmoveKind::Dst8Src8_Var:
        std::tie(NewSrcAddr, NewDstAddr) = emitBackwardDst8Src8OneBlock_Ptr(
            Builder, CurrentSrcAddr, CurrentDstAddr);
        break;
      default:
        std::tie(NewSrcAddr, NewDstAddr) = createEspVld128IpMThenVst128IpM(
            Builder, CurrentSrcAddr, CurrentDstAddr, -16);
        break;
      }

      // Update PHI node
      CurrentSrcAddr->addIncoming(NewSrcAddr, SIMDLoopBB);
      CurrentDstAddr->addIncoming(NewDstAddr, SIMDLoopBB);

      // Update counter
      Value *NewCounter =
          Builder.CreateSub(BlockCounter, Builder.getInt32(1), "new.counter");
      BlockCounter->addIncoming(NewCounter, SIMDLoopBB);

      // Check loop condition
      Value *Continue =
          Builder.CreateICmpNE(NewCounter, Builder.getInt32(0), "continue");
      Builder.CreateCondBr(Continue, SIMDLoopBB, ExitBB);
    }
  }

  // Large size (≥128): Remainder → 16B → 128B via Runtime*.
  Builder.SetInsertPoint(LargeBB);
  {
    Value *Blocks128 =
        Builder.CreateUDiv(Size32, Builder.getInt32(128), "Blocks128");
    Value *Remaining128 =
        Builder.CreateURem(Size32, Builder.getInt32(128), "rem128");
    Value *Blocks16 =
        Builder.CreateUDiv(Remaining128, Builder.getInt32(16), "Blocks16");
    Value *RemainderBytes =
        Builder.CreateURem(Remaining128, Builder.getInt32(16), "Remainder");
    generateRuntimeLargeBackwardCopy(Builder, Dst, Src, Size32, RemainderBytes,
                                     Blocks16, Blocks128, Kind);
    Builder.CreateBr(ExitBB);
  }

  Builder.SetInsertPoint(ExitBB);
}

bool RISCVESP32P4MemmovePass::processVarMemmoveWithKind(
    MemMoveInst *M, BasicBlock::iterator &BBI, MemmoveKind Kind) {
  IRBuilder<> Builder(M);
  Value *Dst = M->getRawDest();
  Value *Src = M->getRawSource();
  Value *Size = M->getLength();

  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Processing Dst16Src16Var memmove\n");

  // First step: small size optimization (corresponding to constant version Len
  // < 16)
  Value *Size32 = Builder.CreateTrunc(Size, Builder.getInt32Ty());
  Value *IsSmall =
      Builder.CreateICmpULT(Size32, Builder.getInt32(16), "is.small");

  // Create basic block structure
  BasicBlock *CurrentBB = Builder.GetInsertBlock();
  BasicBlock *RestBB =
      CurrentBB->splitBasicBlock(std::next(M->getIterator()), "memmove.rest");
  CurrentBB->getTerminator()->eraseFromParent();

  Function *F = M->getFunction();
  BasicBlock *SmallBB =
      BasicBlock::Create(F->getContext(), "small.direct", F, RestBB);
  BasicBlock *LargeBB =
      BasicBlock::Create(F->getContext(), "large.dispatch", F, RestBB);

  // First layer branch: small size vs large size
  Builder.SetInsertPoint(CurrentBB);
  Builder.CreateCondBr(IsSmall, SmallBB, LargeBB);

  // Small size path: memmove — alignment does not rule out overlap (e.g.
  // backward_overlap with size < 16).
  Builder.SetInsertPoint(SmallBB);
  (void)createOptimizedMemMove(Builder, Dst, Src, Size, M->getDestAlign(),
                               M->getSourceAlign(), M->isVolatile(), M,
                               /*NoReprocess=*/true);
  Builder.CreateBr(RestBB);

  // Large size path: runtime overlap detection + forward/backward dispatch
  Builder.SetInsertPoint(LargeBB);

  // Runtime overlap detection: dst < src ?
  Value *DstInt = Builder.CreatePtrToInt(Dst, Builder.getInt32Ty());
  Value *SrcInt = Builder.CreatePtrToInt(Src, Builder.getInt32Ty());
  Value *DstLessThanSrc = Builder.CreateICmpULT(DstInt, SrcInt, "dst.lt.src");

  // Create forward and backward basic blocks
  BasicBlock *ForwardBB =
      BasicBlock::Create(F->getContext(), "forward.copy", F, RestBB);
  BasicBlock *BackwardBB =
      BasicBlock::Create(F->getContext(), "backward.copy", F, RestBB);

  Builder.CreateCondBr(DstLessThanSrc, ForwardBB, BackwardBB);

  // Forward path: keep memmove semantics. Even when dst < src, the ranges may
  // overlap and lowering llvm.memcpy is not required to preserve forward-copy
  // order.
  Builder.SetInsertPoint(ForwardBB);
  (void)createOptimizedMemMove(Builder, Dst, Src, Size, M->getDestAlign(),
                               M->getSourceAlign(), M->isVolatile(), M,
                               /*NoReprocess=*/true);
  Builder.CreateBr(RestBB);

  // Backward path: use correct order of layered copy
  Builder.SetInsertPoint(BackwardBB);
  generateCorrectBackwardCopyDst16Src16(Builder, Dst, Src, Size32, Kind);
  Builder.CreateBr(RestBB);

  // Delete original memmove instruction
  return handleInstructionDeletion(M, BBI);
}

bool RISCVESP32P4MemmovePass::processDst16Src16Var(MemMoveInst *M,
                                                   BasicBlock::iterator &BBI) {
  return processVarMemmoveWithKind(M, BBI, MemmoveKind::Dst16Src16_Var);
}

RISCVESP32P4MemmovePass::SimpleSwitchInfo
RISCVESP32P4MemmovePass::createSimpleSwitch(IRBuilder<> &Builder,
                                            Value *TestValue,
                                            const std::string &Prefix,
                                            unsigned NumCases) {
  Function *F = Builder.GetInsertBlock()->getParent();
  auto *Ty = cast<IntegerType>(TestValue->getType());

  SimpleSwitchInfo Info;

  // Create basic block
  Info.ExitBB = BasicBlock::Create(F->getContext(), Prefix + ".exit", F);
  Info.DefaultBB = BasicBlock::Create(F->getContext(), Prefix + ".default", F);

  // Create Switch instruction
  Info.SI = Builder.CreateSwitch(TestValue, Info.DefaultBB, NumCases);

  // Create case basic block
  Info.CaseBBs.reserve(NumCases);
  for (unsigned I = 0; I < NumCases; ++I) {
    BasicBlock *CaseBB = BasicBlock::Create(
        F->getContext(), Prefix + ".case." + std::to_string(I), F);
    Info.CaseBBs.push_back(CaseBB);
    Info.SI->addCase(ConstantInt::get(Ty, I), CaseBB);
  }

  return Info;
}

void RISCVESP32P4MemmovePass::generateSimpleBackwardCopy(IRBuilder<> &Builder,
                                                         Value *Dst, Value *Src,
                                                         uint64_t Size) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Simple backward copy, size=" << Size
                    << "\n");

  // Calculate source and destination end addresses
  Value *SrcEnd = Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(), Src,
                                                     Size, "src.end");
  Value *DstEnd = Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(), Dst,
                                                     Size, "dst.end");

  // Use decomposition strategy: 8→4→2→1 bytes
  uint64_t Remaining = Size;
  Value *CurrentSrc = SrcEnd;
  Value *CurrentDst = DstEnd;

  // Process 8-byte blocks. At loop entry CurrentSrc = Src + Remaining; after
  // GEP -8 the chunk starts at offset O8 = Remaining - 8 from Src. With Src
  // 16-byte aligned, (Src+O) mod k == O mod k. Width: i64 / 2xi32 / 4xi16 /
  // 8xi8. Opaque ptr: load/store typed value directly (no pointer bitcast).
  Type *I64Ty = Builder.getInt64Ty();
  Type *I32Ty = Builder.getInt32Ty();
  Type *I16Ty = Builder.getInt16Ty();
  Type *I8Ty = Builder.getInt8Ty();
  while (Remaining >= 8) {
    // Invariant at loop entry: CurrentSrc = Src + Remaining (exclusive tail
    // end).
    const uint64_t O8 = Remaining - 8;
    CurrentSrc = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentSrc, -8, "src.back8");
    CurrentDst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentDst, -8, "dst.back8");

    if ((O8 % 8) == 0) {
      Value *Data64 =
          Builder.CreateAlignedLoad(I64Ty, CurrentSrc, Align(8), "load.8bytes");
      Builder.CreateAlignedStore(Data64, CurrentDst, Align(8));
    } else if ((O8 % 4) == 0) {
      for (unsigned W = 0; W < 2; ++W) {
        Value *S = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentSrc, 4 * W,
                                                      "src.back8.w");
        Value *D = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentDst, 4 * W,
                                                      "dst.back8.w");
        Value *V = Builder.CreateAlignedLoad(I32Ty, S, Align(4), "load.4w");
        Builder.CreateAlignedStore(V, D, Align(4));
      }
    } else if ((O8 % 2) == 0) {
      for (unsigned H = 0; H < 4; ++H) {
        Value *S = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentSrc, 2 * H,
                                                      "src.back8.h");
        Value *D = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentDst, 2 * H,
                                                      "dst.back8.h");
        Value *V = Builder.CreateAlignedLoad(I16Ty, S, Align(2), "load.2h");
        Builder.CreateAlignedStore(V, D, Align(2));
      }
    } else {
      for (unsigned Idx = 0; Idx < 8; ++Idx) {
        Value *S = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentSrc, Idx,
                                                      "src.back8.b");
        Value *D = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentDst, Idx,
                                                      "dst.back8.b");
        Value *B = Builder.CreateAlignedLoad(I8Ty, S, Align(1), "load.8b");
        Builder.CreateAlignedStore(B, D, Align(1));
      }
    }

    Remaining -= 8;
    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Copied 8 bytes backward, remaining="
                      << Remaining << "\n");
  }

  // Process 4-byte blocks (offset O4 = Remaining - 4 from Src)
  if (Remaining >= 4) {
    const uint64_t O4 = Remaining - 4;
    CurrentSrc = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentSrc, -4, "src.back4");
    CurrentDst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentDst, -4, "dst.back4");

    if ((O4 % 4) == 0) {
      Value *Data =
          Builder.CreateAlignedLoad(I32Ty, CurrentSrc, Align(4), "load.4bytes");
      Builder.CreateAlignedStore(Data, CurrentDst, Align(4));
    } else if ((O4 % 2) == 0) {
      for (unsigned H = 0; H < 2; ++H) {
        Value *S = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentSrc, 2 * H,
                                                      "src.back4.h");
        Value *D = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentDst, 2 * H,
                                                      "dst.back4.h");
        Value *V = Builder.CreateAlignedLoad(I16Ty, S, Align(2), "load.2h4");
        Builder.CreateAlignedStore(V, D, Align(2));
      }
    } else {
      for (unsigned Idx = 0; Idx < 4; ++Idx) {
        Value *S = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentSrc, Idx,
                                                      "src.back4.b");
        Value *D = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentDst, Idx,
                                                      "dst.back4.b");
        Value *B = Builder.CreateAlignedLoad(I8Ty, S, Align(1), "load.4b");
        Builder.CreateAlignedStore(B, D, Align(1));
      }
    }

    Remaining -= 4;
    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Copied 4 bytes backward, remaining="
                      << Remaining << "\n");
  }

  // Process 2-byte blocks (offset O2 = Remaining - 2 from Src)
  if (Remaining >= 2) {
    const uint64_t O2 = Remaining - 2;
    CurrentSrc = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentSrc, -2, "src.back2");
    CurrentDst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentDst, -2, "dst.back2");

    if ((O2 % 2) == 0) {
      Value *Data =
          Builder.CreateAlignedLoad(I16Ty, CurrentSrc, Align(2), "load.2bytes");
      Builder.CreateAlignedStore(Data, CurrentDst, Align(2));
    } else {
      for (unsigned Idx = 0; Idx < 2; ++Idx) {
        Value *S = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentSrc, Idx,
                                                      "src.back2.b");
        Value *D = Builder.CreateConstInBoundsGEP1_64(I8Ty, CurrentDst, Idx,
                                                      "dst.back2.b");
        Value *B = Builder.CreateAlignedLoad(I8Ty, S, Align(1), "load.2b");
        Builder.CreateAlignedStore(B, D, Align(1));
      }
    }

    Remaining -= 2;
    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Copied 2 bytes backward, remaining="
                      << Remaining << "\n");
  }

  // Process last 1 byte (offset O1 = Remaining - 1 from Src)
  if (Remaining >= 1) {
    CurrentSrc = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentSrc, -1, "src.back1");
    CurrentDst = Builder.CreateConstInBoundsGEP1_64(
        Builder.getInt8Ty(), CurrentDst, -1, "dst.back1");

    Value *Data =
        Builder.CreateAlignedLoad(I8Ty, CurrentSrc, Align(1), "load.1byte");
    Builder.CreateAlignedStore(Data, CurrentDst, Align(1));

    Remaining -= 1;
    LLVM_DEBUG(dbgs() << "RISCVESP32P4: Copied 1 byte backward, remaining="
                      << Remaining << "\n");
  }

  assert(Remaining == 0 && "All bytes should be copied");
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Simple backward copy completed\n");
}

void RISCVESP32P4MemmovePass::generateSmallMemmoveBackward(
    IRBuilder<> &Builder, BasicBlock *BB, Value *Dst, Value *Src, Value *Size,
    BasicBlock *EndBB) {
  Builder.SetInsertPoint(BB);

  // Dst/Src must be remainder-region starts (not the original memmove bases).
  // Callers compute Remainder.{dst,src} = *End - RemainderBytes before entry.
  // Cases 0..15 only; callers (var remainder tails) must keep Size in range.
  auto SwitchInfo = createSimpleSwitch(Builder, Size, "small.back", 16);

  // Case 0: do nothing
  Builder.SetInsertPoint(SwitchInfo.CaseBBs[0]);
  Builder.CreateBr(SwitchInfo.ExitBB);

  // Cases 1-15: call corresponding backward copy
  for (unsigned I = 1; I <= 15; ++I) {
    Builder.SetInsertPoint(SwitchInfo.CaseBBs[I]);
    generateSimpleBackwardCopy(Builder, Dst, Src, I);
    Builder.CreateBr(SwitchInfo.ExitBB);
  }

  // Size > 15 is a caller contract violation, not a silent 15-byte under-copy.
  Builder.SetInsertPoint(SwitchInfo.DefaultBB);
  Builder.CreateUnreachable();

  Builder.SetInsertPoint(SwitchInfo.ExitBB);
  Builder.CreateBr(EndBB);
}

void RISCVESP32P4MemmovePass::generateRuntime128BlocksBackwardCopy(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size32,
    Value *RemainderBytes, Value *Blocks16, Value *Blocks128,
    MemmoveKind Kind) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Runtime 128-byte blocks backward copy\n");

  Function *F = getCurrentFunction(Builder);
  BasicBlock *LoopHeaderBB =
      BasicBlock::Create(F->getContext(), "Blocks128.header", F);
  BasicBlock *LoopBodyBB =
      BasicBlock::Create(F->getContext(), "Blocks128.body", F);
  BasicBlock *ExitBB = BasicBlock::Create(F->getContext(), "Blocks128.exit", F);

  BasicBlock *Preheader = Builder.GetInsertBlock();
  // Loop-invariant region geometry. Use original Blocks128 (not the PHI
  // counter): region start is fixed for the whole loop.
  Value *Blocks16TotalSize =
      Builder.CreateMul(Blocks16, Builder.getInt32(16), "Blocks16.total.size");
  Value *Blocks128TotalSize = Builder.CreateMul(
      Blocks128, Builder.getInt32(128), "Blocks128.total.size");
  // Region start = size - Remainder - Blocks16*16 - Blocks128*128.
  Value *Blocks128RegionStart = Builder.CreateSub(
      Builder.CreateSub(
          Builder.CreateSub(Size32, RemainderBytes, "size.minus.Remainder"),
          Blocks16TotalSize, "minus.Blocks16"),
      Blocks128TotalSize, "Blocks128.region.start");
  Builder.CreateBr(LoopHeaderBB);

  Builder.SetInsertPoint(LoopHeaderBB);

  // PHI node must be at the top
  PHINode *CurrentBlocks =
      Builder.CreatePHI(Builder.getInt32Ty(), 2, "current.Blocks128");
  CurrentBlocks->addIncoming(Blocks128, Preheader);

  Value *HasMoreBlocks = Builder.CreateICmpNE(
      CurrentBlocks, Builder.getInt32(0), "has.more.Blocks128");
  Builder.CreateCondBr(HasMoreBlocks, LoopBodyBB, ExitBB);

  // Loop body: correctly process 128-byte blocks
  Builder.SetInsertPoint(LoopBodyBB);
  {
    // Offset of the current 128-byte block within the region (backward loop:
    // e.g. current==2 -> +128, then current==1 -> +0).
    Value *BlockIndex =
        Builder.CreateSub(CurrentBlocks, Builder.getInt32(1), "block.index");
    Value *BlockOffset =
        Builder.CreateMul(BlockIndex, Builder.getInt32(128), "block.offset");

    // Calculate start address of current 128-byte block
    Value *CurrentBlockStart = Builder.CreateAdd(
        Blocks128RegionStart, BlockOffset, "current.block.start");

    // End offsets within the 128-byte slice (Kind-dependent tail reservation).
    Value *CurrentBlockSrcEnd, *CurrentBlockDstEnd;

    switch (Kind) {
    case MemmoveKind::Dst16Src16_Var:
      // vld.128/vst.128 steps of -16: both pointers at slice end - 16 (112).
      CurrentBlockSrcEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(112), "current.block.src.end16");
      CurrentBlockDstEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(112), "current.block.dst.end16");
      break;

    case MemmoveKind::Dst8Src16_Var:
      // Src 16B / dst 8B: src at slice end - 16 (112), dst high half (120).
      CurrentBlockSrcEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(112), "current.block.src.end16");
      CurrentBlockDstEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(120), "current.block.dst.end8");
      break;

    case MemmoveKind::Dst16Src8_Var:
      // Src 8B / dst 16B: reserve 8 and 16 bytes at end of slice (120 / 112).
      CurrentBlockSrcEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(120), "current.block.src.end8");
      CurrentBlockDstEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(112), "current.block.dst.end16");
      break;

    case MemmoveKind::Dst8Src8_Var:
      // Source 8-byte aligned, target 8-byte aligned: both reserve 8 bytes
      // Source: 128 - 8 = 120, target: 128 - 8 = 120
      CurrentBlockSrcEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(120), "current.block.src.end8");
      CurrentBlockDstEnd = Builder.CreateAdd(
          CurrentBlockStart, Builder.getInt32(120), "current.block.dst.end8");
      break;
    default:
      llvm_unreachable("unexpected MemmoveKind for 128-block end offsets");
    }

    // GEP to src/dst end positions for this 128-byte block.
    Value *Block128SrcEnd = Builder.CreateInBoundsGEP(
        Builder.getInt8Ty(), Src, CurrentBlockSrcEnd, "block128.src.end");
    Value *Block128DstEnd = Builder.CreateInBoundsGEP(
        Builder.getInt8Ty(), Dst, CurrentBlockDstEnd, "block128.dst.end");

    switch (Kind) {
    case MemmoveKind::Dst16Src16_Var: {
      Value *WorkingSrcPtr = Block128SrcEnd;
      Value *WorkingDstPtr = Block128DstEnd;
      for (int I = 0; I < 8; ++I) {
        std::tie(WorkingSrcPtr, WorkingDstPtr) =
            createEspVld128IpMThenVst128IpM(Builder, WorkingSrcPtr,
                                            WorkingDstPtr, -16);
      }
      break;
    }

    case MemmoveKind::Dst8Src16_Var: {
      Value *WorkingSrcPtr = Block128SrcEnd;
      Value *WorkingDstPtr = Block128DstEnd;
      for (int I = 0; I < 8; ++I) {
        std::tie(WorkingSrcPtr, WorkingDstPtr) =
            emitBackwardDst8Src16OneBlock_Ptr(Builder, WorkingSrcPtr,
                                              WorkingDstPtr);
      }
      break;
    }

    case MemmoveKind::Dst16Src8_Var: {
      Value *WorkingSrcPtr = Block128SrcEnd;
      Value *WorkingDstPtr = Block128DstEnd;
      for (int I = 0; I < 8; ++I) {
        std::tie(WorkingSrcPtr, WorkingDstPtr) =
            emitBackwardDst16Src8OneBlock_Ptr(Builder, WorkingSrcPtr,
                                              WorkingDstPtr);
      }
      break;
    }

    case MemmoveKind::Dst8Src8_Var: {
      Value *WorkingSrcPtr = Block128SrcEnd;
      Value *WorkingDstPtr = Block128DstEnd;
      for (int I = 0; I < 8; ++I) {
        std::tie(WorkingSrcPtr, WorkingDstPtr) =
            emitBackwardDst8Src8OneBlock_Ptr(Builder, WorkingSrcPtr,
                                             WorkingDstPtr);
      }
      break;
    }
    default:
      llvm_unreachable("unexpected MemmoveKind for 128-block copy");
    }
    // Update counter and jump back to loop header
    Value *NewBlocks =
        Builder.CreateSub(CurrentBlocks, Builder.getInt32(1), "new.Blocks128");
    CurrentBlocks->addIncoming(NewBlocks, LoopBodyBB);
    Builder.CreateBr(LoopHeaderBB);
  }

  Builder.SetInsertPoint(ExitBB);
}

void RISCVESP32P4MemmovePass::generateRuntime16BlocksBackwardCopy(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size32,
    Value *RemainderBytes, Value *Blocks16, MemmoveKind Kind) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Runtime 16-byte blocks backward copy\n");

  // Src/dst byte offsets within each 16-byte block depend on Kind.
  Value *SrcAddrOffset, *DstAddrOffset;
  bool UseHighLowPattern = false;

  switch (Kind) {
  case MemmoveKind::Dst16Src16_Var:
    // 128-bit instruction: directly from block start position
    SrcAddrOffset = Builder.getInt32(0);
    DstAddrOffset = Builder.getInt32(0);
    UseHighLowPattern = false;
    break;

  case MemmoveKind::Dst16Src8_Var:
    // Source 8-byte aligned: need to read high 8 bytes from block start + 8
    // Target 16-byte aligned: directly store from block start position
    SrcAddrOffset = Builder.getInt32(8); // Start from high 8 bytes
    DstAddrOffset = Builder.getInt32(0); // Target from start position
    UseHighLowPattern = true;
    break;

  case MemmoveKind::Dst8Src16_Var:
    // Src 16-byte aligned: block start. Dst 8-byte aligned: high 8 bytes.
    SrcAddrOffset = Builder.getInt32(0);
    DstAddrOffset = Builder.getInt32(8);
    UseHighLowPattern = true;
    break;

  case MemmoveKind::Dst8Src8_Var:
    // Source and target are 8-byte aligned: need to process high 8 bytes from
    // block start + 8
    SrcAddrOffset = Builder.getInt32(8); // Start from high 8 bytes
    DstAddrOffset = Builder.getInt32(8); // Start from high 8 bytes
    UseHighLowPattern = true;
    break;
  default:
    llvm_unreachable("unexpected MemmoveKind for 16-block offsets");
  }

  Function *F = getCurrentFunction(Builder);
  BasicBlock *LoopHeaderBB =
      BasicBlock::Create(F->getContext(), "Blocks16.header", F);
  BasicBlock *LoopBodyBB =
      BasicBlock::Create(F->getContext(), "Blocks16.body", F);
  BasicBlock *ExitBB = BasicBlock::Create(F->getContext(), "Blocks16.exit", F);

  BasicBlock *Preheader = Builder.GetInsertBlock();
  // Loop-invariant 16-byte region start (original Blocks16, not PHI counter).
  Value *Blocks16TotalSize =
      Builder.CreateMul(Blocks16, Builder.getInt32(16), "Blocks16.total.size");
  Value *Blocks16RegionStart = Builder.CreateSub(
      Builder.CreateSub(Size32, RemainderBytes, "size.minus.Remainder"),
      Blocks16TotalSize, "Blocks16.region.start");
  Builder.CreateBr(LoopHeaderBB);

  // Loop header: check if there are 16-byte blocks to process
  Builder.SetInsertPoint(LoopHeaderBB);

  // PHI node must be at the top
  PHINode *CurrentBlocks =
      Builder.CreatePHI(Builder.getInt32Ty(), 2, "current.Blocks16");
  CurrentBlocks->addIncoming(Blocks16, Preheader);

  Value *HasMoreBlocks = Builder.CreateICmpNE(
      CurrentBlocks, Builder.getInt32(0), "has.more.Blocks16");
  Builder.CreateCondBr(HasMoreBlocks, LoopBodyBB, ExitBB);

  // Loop body: process one 16-byte block
  Builder.SetInsertPoint(LoopBodyBB);
  {
    // Calculate offset of current block in region
    Value *BlockIndex =
        Builder.CreateSub(CurrentBlocks, Builder.getInt32(1), "block.index");
    Value *BlockOffset =
        Builder.CreateMul(BlockIndex, Builder.getInt32(16), "block.offset");

    // Calculate start address of current block
    Value *CurrentBlockStart = Builder.CreateAdd(
        Blocks16RegionStart, BlockOffset, "current.block.start");

    // Apply Kind-specific in-block offsets from the block start.
    Value *CurrentSrcOffset = Builder.CreateAdd(
        CurrentBlockStart, SrcAddrOffset, "current.src.offset");
    Value *CurrentDstOffset = Builder.CreateAdd(
        CurrentBlockStart, DstAddrOffset, "current.dst.offset");

    Value *CurrentSrc = Builder.CreateInBoundsGEP(
        Builder.getInt8Ty(), Src, CurrentSrcOffset, "current.src");
    Value *CurrentDst = Builder.CreateInBoundsGEP(
        Builder.getInt8Ty(), Dst, CurrentDstOffset, "current.dst");

    if (UseHighLowPattern) {
      if (Kind == MemmoveKind::Dst16Src8_Var) {
        emitBackwardDst16Src8OneBlock_Ptr(Builder, CurrentSrc, CurrentDst);
      } else if (Kind == MemmoveKind::Dst8Src16_Var) {
        emitBackwardDst8Src16OneBlock_Ptr(Builder, CurrentSrc, CurrentDst);
      } else { // Dst8Src8_Var
        emitBackwardDst8Src8OneBlock_Ptr(Builder, CurrentSrc, CurrentDst);
      }
    } else {
      if (Kind == MemmoveKind::Dst16Src16_Var) {
        // .m: ptr in/out
        createEspVld128IpMThenVst128IpM(Builder, CurrentSrc, CurrentDst, -16);
      } else {
        // Fall back to byte copy
        generateByteWiseBackwardCopy(Builder, CurrentDst, CurrentSrc, 16);
      }
    }

    // Update counter and jump back to loop header
    Value *NewBlocks =
        Builder.CreateSub(CurrentBlocks, Builder.getInt32(1), "new.Blocks16");
    CurrentBlocks->addIncoming(NewBlocks, LoopBodyBB);
    Builder.CreateBr(LoopHeaderBB);
  }

  Builder.SetInsertPoint(ExitBB);
}

void RISCVESP32P4MemmovePass::generateRuntimeLargeBackwardCopy(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size32,
    Value *RemainderBytes, Value *Blocks16, Value *Blocks128,
    MemmoveKind Kind) {
  LLVM_DEBUG(dbgs() << "RISCVESP32P4: Runtime large backward copy\n");

  Function *F = getCurrentFunction(Builder);
  BasicBlock *Step1BB =
      BasicBlock::Create(F->getContext(), "step1.Remainder", F);
  BasicBlock *Step2BB =
      BasicBlock::Create(F->getContext(), "step2.Blocks16", F);
  BasicBlock *Step3BB =
      BasicBlock::Create(F->getContext(), "step3.Blocks128", F);
  BasicBlock *ExitBB = BasicBlock::Create(F->getContext(), "large.exit", F);

  // Step 1: process final Remainder bytes (0-15 bytes)
  Value *HasRemainder = Builder.CreateICmpNE(
      RemainderBytes, Builder.getInt32(0), "has.Remainder");
  Builder.CreateCondBr(HasRemainder, Step1BB, Step2BB);

  Builder.SetInsertPoint(Step1BB);
  {
    // Calculate start address of Remainder (from the end of total size)
    Value *SrcEnd =
        Builder.CreateInBoundsGEP(Builder.getInt8Ty(), Src, Size32, "src.end");
    Value *DstEnd =
        Builder.CreateInBoundsGEP(Builder.getInt8Ty(), Dst, Size32, "dst.end");

    Value *RemainderSrc = Builder.CreateInBoundsGEP(
        Builder.getInt8Ty(), SrcEnd, Builder.CreateNeg(RemainderBytes),
        "Remainder.src");
    Value *RemainderDst = Builder.CreateInBoundsGEP(
        Builder.getInt8Ty(), DstEnd, Builder.CreateNeg(RemainderBytes),
        "Remainder.dst");

    // Use existing small size backward copy
    generateSmallMemmoveBackward(Builder, Step1BB, RemainderDst, RemainderSrc,
                                 RemainderBytes, Step2BB);
  }

  // Step 2: process 16-byte blocks
  Builder.SetInsertPoint(Step2BB);
  {
    Value *HasBlocks16 =
        Builder.CreateICmpNE(Blocks16, Builder.getInt32(0), "has.Blocks16");

    BasicBlock *Process16BB =
        BasicBlock::Create(F->getContext(), "process.Blocks16", F);
    Builder.CreateCondBr(HasBlocks16, Process16BB, Step3BB);

    Builder.SetInsertPoint(Process16BB);
    generateRuntime16BlocksBackwardCopy(Builder, Dst, Src, Size32,
                                        RemainderBytes, Blocks16, Kind);
    // Insert point is now Blocks16.exit (moved by the helper), not Process16BB.
    Builder.CreateBr(Step3BB);
  }

  // Step 3: process 128-byte blocks
  Builder.SetInsertPoint(Step3BB);
  {
    Value *HasBlocks128 =
        Builder.CreateICmpNE(Blocks128, Builder.getInt32(0), "has.Blocks128");

    BasicBlock *Process128BB =
        BasicBlock::Create(F->getContext(), "process.Blocks128", F);
    Builder.CreateCondBr(HasBlocks128, Process128BB, ExitBB);

    Builder.SetInsertPoint(Process128BB);
    generateRuntime128BlocksBackwardCopy(
        Builder, Dst, Src, Size32, RemainderBytes, Blocks16, Blocks128, Kind);
    Builder.CreateBr(ExitBB);
  }

  Builder.SetInsertPoint(ExitBB);
}

bool RISCVESP32P4MemmovePass::processDst16Src8Var(MemMoveInst *M,
                                                  BasicBlock::iterator &BBI) {
  return processVarMemmoveWithKind(M, BBI, MemmoveKind::Dst16Src8_Var);
}

bool RISCVESP32P4MemmovePass::processDst8Src16Var(MemMoveInst *M,
                                                  BasicBlock::iterator &BBI) {
  return processVarMemmoveWithKind(M, BBI, MemmoveKind::Dst8Src16_Var);
}

bool RISCVESP32P4MemmovePass::processDst8Src8Var(MemMoveInst *M,
                                                 BasicBlock::iterator &BBI) {
  return processVarMemmoveWithKind(M, BBI, MemmoveKind::Dst8Src8_Var);
}

bool RISCVESP32P4MemmovePass::processVarUnalignedMemmove(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  // Widening is only used when source alignment makes 8-byte loads legal;
  // destination alignment alone is not enough.
  IRBuilder<> Builder(M);
  Value *Dst = M->getRawDest();
  Value *Src = M->getRawSource();
  Value *Size = M->getLength();

  // The dispatcher rejects wider runtime lengths before reaching this path;
  // runtime offsets here are therefore safely represented as i32.
  Value *Size32 = Builder.CreateTrunc(Size, Builder.getInt32Ty());
  Value *IsSmall =
      Builder.CreateICmpULT(Size32, Builder.getInt32(16), "unalign.is.small");

  BasicBlock *CurrentBB = Builder.GetInsertBlock();
  BasicBlock *RestBB =
      CurrentBB->splitBasicBlock(std::next(M->getIterator()), "unalign.rest");
  CurrentBB->getTerminator()->eraseFromParent();

  Function *F = M->getFunction();
  BasicBlock *SmallBB =
      BasicBlock::Create(F->getContext(), "unalign.small", F, RestBB);
  BasicBlock *LargeBB =
      BasicBlock::Create(F->getContext(), "unalign.large", F, RestBB);

  Builder.SetInsertPoint(CurrentBB);
  Builder.CreateCondBr(IsSmall, SmallBB, LargeBB);

  Builder.SetInsertPoint(SmallBB);
  (void)createOptimizedMemMove(Builder, Dst, Src, Size, M->getDestAlign(),
                               M->getSourceAlign(), M->isVolatile(), M,
                               /*NoReprocess=*/true);
  Builder.CreateBr(RestBB);

  Builder.SetInsertPoint(LargeBB);
  Value *DstInt = Builder.CreatePtrToInt(Dst, Builder.getInt32Ty());
  Value *SrcInt = Builder.CreatePtrToInt(Src, Builder.getInt32Ty());
  // Same as createRuntimeDispatch: forward copy is valid when dst <= src.
  Value *ForwardSafe =
      Builder.CreateICmpULE(DstInt, SrcInt, "unalign.dst.leq.src");

  BasicBlock *ForwardBB =
      BasicBlock::Create(F->getContext(), "unalign.forward", F, RestBB);
  BasicBlock *BackwardBB =
      BasicBlock::Create(F->getContext(), "unalign.backward", F, RestBB);
  Builder.CreateCondBr(ForwardSafe, ForwardBB, BackwardBB);

  Builder.SetInsertPoint(ForwardBB);
  using Config = ESP32P4OptimizationConfig;
  MaybeAlign SrcA = M->getSourceAlign();
  const bool SrcWellAligned =
      SrcA && SrcA->value() >= Config::SECONDARY_ALIGNMENT;
  if (SrcWellAligned) {
    Value *FwdUseMemcpy = Builder.CreateICmpUGE(
        Size32, Builder.getInt32(Config::SIMPLE_UNROLL_THRESHOLD),
        "unalign.fwd.memcpy");
    BasicBlock *FwdMedBB =
        BasicBlock::Create(F->getContext(), "unalign.fwd.med", F, RestBB);
    BasicBlock *FwdMemcpyBB =
        BasicBlock::Create(F->getContext(), "unalign.fwd.memcpy", F, RestBB);
    Builder.CreateCondBr(FwdUseMemcpy, FwdMemcpyBB, FwdMedBB);

    Builder.SetInsertPoint(FwdMedBB);
    emitDynamicForwardWidenedCopy(Builder, Dst, Src, Size32, RestBB);

    Builder.SetInsertPoint(FwdMemcpyBB);
    (void)createOptimizedMemMove(Builder, Dst, Src, Size, M->getDestAlign(),
                                 M->getSourceAlign(), M->isVolatile(), M,
                                 /*NoReprocess=*/true);
    Builder.CreateBr(RestBB);
  } else {
    (void)createOptimizedMemMove(Builder, Dst, Src, Size, M->getDestAlign(),
                                 M->getSourceAlign(), M->isVolatile(), M,
                                 /*NoReprocess=*/true);
    Builder.CreateBr(RestBB);
  }

  // Large backward: use llvm.memmove + no_reprocess (same as unalign.small). A
  // scalar Rev=(Size-1)-i loop did not match memcpy-style lowering and stayed
  // slow on RISC-V; the intrinsic path matches sizes 1..15 behavior.
  Builder.SetInsertPoint(BackwardBB);
  (void)createOptimizedMemMove(Builder, Dst, Src, Size, M->getDestAlign(),
                               M->getSourceAlign(), M->isVolatile(), M,
                               /*NoReprocess=*/true);
  Builder.CreateBr(RestBB);

  return handleInstructionDeletion(M, BBI);
}

void RISCVESP32P4MemmovePass::emitDynamicForwardWidenedCopy(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size32,
    BasicBlock *RestBB) {
  Function *F = RestBB->getParent();
  LLVMContext &Ctx = F->getContext();
  Type *I32Ty = Builder.getInt32Ty();
  Type *I8Ty = Builder.getInt8Ty();
  BasicBlock *Entry = Builder.GetInsertBlock();

  BasicBlock *L8Head =
      BasicBlock::Create(Ctx, "unalign.fwd.w8.head", F, RestBB);
  BasicBlock *L8Body =
      BasicBlock::Create(Ctx, "unalign.fwd.w8.body", F, RestBB);
  BasicBlock *L8End = BasicBlock::Create(Ctx, "unalign.fwd.w8.end", F, RestBB);
  BasicBlock *L1Head =
      BasicBlock::Create(Ctx, "unalign.fwd.w1.head", F, RestBB);
  BasicBlock *L1Body =
      BasicBlock::Create(Ctx, "unalign.fwd.w1.body", F, RestBB);

  Builder.CreateBr(L8Head);
  Builder.SetInsertPoint(L8Head);
  PHINode *Idx8 = Builder.CreatePHI(I32Ty, 2, "unalign.fwd.w8.i");
  Idx8->addIncoming(ConstantInt::get(I32Ty, 0), Entry);
  Value *Next8 = Builder.CreateAdd(Idx8, ConstantInt::get(I32Ty, 8));
  Value *Can8 = Builder.CreateICmpULE(Next8, Size32, "unalign.fwd.w8.more");
  Builder.CreateCondBr(Can8, L8Body, L8End);

  Builder.SetInsertPoint(L8Body);
  Value *SP8 = Builder.CreateInBoundsGEP(I8Ty, Src, Idx8, "unalign.fwd.w8.sp");
  Value *DP8 = Builder.CreateInBoundsGEP(I8Ty, Dst, Idx8, "unalign.fwd.w8.dp");
  Value *V8 = Builder.CreateAlignedLoad(Builder.getInt64Ty(), SP8, Align(8),
                                        "unalign.fwd.w8.ld");
  Builder.CreateAlignedStore(V8, DP8, Align(1));
  Idx8->addIncoming(Next8, L8Body);
  Builder.CreateBr(L8Head);

  Builder.SetInsertPoint(L8End);
  Value *TailIdx = Idx8;
  Builder.CreateBr(L1Head);

  Builder.SetInsertPoint(L1Head);
  PHINode *J = Builder.CreatePHI(I32Ty, 2, "unalign.fwd.w1.j");
  J->addIncoming(TailIdx, L8End);
  Value *Done1 = Builder.CreateICmpUGE(J, Size32, "unalign.fwd.w1.done");
  Builder.CreateCondBr(Done1, RestBB, L1Body);

  Builder.SetInsertPoint(L1Body);
  Value *SP1 = Builder.CreateInBoundsGEP(I8Ty, Src, J, "unalign.fwd.w1.sp");
  Value *DP1 = Builder.CreateInBoundsGEP(I8Ty, Dst, J, "unalign.fwd.w1.dp");
  Value *V1 = Builder.CreateLoad(I8Ty, SP1, "unalign.fwd.w1.ld");
  Builder.CreateStore(V1, DP1);
  Value *JNext = Builder.CreateAdd(J, ConstantInt::get(I32Ty, 1));
  J->addIncoming(JNext, L1Body);
  Builder.CreateBr(L1Head);
}

bool RISCVESP32P4MemmovePass::processDst16SrcUnalignVar(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  return processVarUnalignedMemmove(M, BBI);
}

bool RISCVESP32P4MemmovePass::processDstUnalignSrcUnalignVar(
    MemMoveInst *M, BasicBlock::iterator &BBI) {
  return processVarUnalignedMemmove(M, BBI);
}
