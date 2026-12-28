//===-- RISCVLoopVectorizeSimd.h - ESP32-P4 dot-product loop SIMD pass ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declares RISCVLoopVectorizeSimdPass: ESP32-P4 dot-product loops get
// vectorizer metadata, optional LV/SLP on helpers, pattern match, then
// lowering to ESP intrinsics or outlined block functions. Implementation and
// pipeline section markers: RISCVLoopVectorizeSimd.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVLOOPVECTORIZESIMD_H
#define LLVM_LIB_TARGET_RISCV_RISCVLOOPVECTORIZESIMD_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include <cassert>
#include <string>
#include <utility>

namespace llvm {
class AllocaInst;
class AssumptionCache;
class BasicBlock;
class BinaryOperator;
class BranchInst;
class DominatorTree;
class Function;
class FunctionType;
class Instruction;
class LLVMContext;
class LoadInst;
class Loop;
class LoopInfo;
class Module;
class PHINode;
class PointerType;
class Type;
class Value;

extern cl::opt<bool> EnableRISCVLoopVectorizeSimd;

/// Controls LLVM LoopVectorize + SLP inside this pass on Block8 helpers.
/// \c BOU_UNSET (default): run only when the function/triple looks like
/// ESP32-P4 PIE (RV32 + \c +xespv1v + \c +espv-lowering in \c target-features,
/// or \c riscv32-*-esp-* triple). \c BOU_TRUE / \c BOU_FALSE force on/off.
extern cl::opt<cl::boolOrDefault> EnableRISCVLoopVectorizeSimdInternalLVSLP;

struct VectorizationConfig {
  unsigned VectorWidth = 8;
  unsigned InterleaveCount = 4;
  bool ForceVectorization = false;
  bool ForceInterleaving = false;
  std::string TargetFeatures = "+zve32x";
};

struct RISCVLoopVectorizeSimdPass
    : public PassInfoMixin<RISCVLoopVectorizeSimdPass> {
  RISCVLoopVectorizeSimdPass();

  struct DotProdFunctionSet {
    llvm::Function *Block8Func = nullptr;
    llvm::Function *Block8x4Func = nullptr;
    llvm::Function *OptimizedFunc = nullptr;
  };

  struct OptimizedFunctionInfrastructure {
    llvm::BasicBlock *EntryBB = nullptr;
    llvm::BasicBlock *If16ThenBB = nullptr;
    llvm::BasicBlock *If16EndBB = nullptr;
    llvm::BasicBlock *If8ThenBB = nullptr;
    llvm::BasicBlock *If8EndBB = nullptr;
    llvm::BasicBlock *RemLoopHeaderBB = nullptr;
    llvm::BasicBlock *RemLoopBodyBB = nullptr;
    llvm::BasicBlock *CleanupBB = nullptr;
    llvm::AllocaInst *PSrc1 = nullptr;
    llvm::AllocaInst *PSrc2 = nullptr;
    llvm::AllocaInst *CurrentAcc = nullptr;
  };

  enum DotprodType {
    DOTPROD_TYPE_UNKNOWN,
    DOTPROD_S16_TYPE_STEP1,
    DOTPROD_S16_TYPE_STEP2,
    DOTPROD_S16_TYPE_STEP3,
  };
  static constexpr StringRef GeneratedBySimdAttr =
      "riscv.esp32p4.simd.generated";
  DotprodType DotProdKind = DOTPROD_TYPE_UNKNOWN;
  Function *OriginalFunction = nullptr;
  BasicBlock *LoopBody = nullptr;
  VectorizationConfig Config;
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
  Function *Block8FuncS16 = nullptr;
  Function *Block8x4FuncS16 = nullptr;
  Function *OptimizedFuncS16 = nullptr;
  std::string Block8FuncNameS16 = "dsps_dotprod_s16_block8";
  std::string Block8x4FuncNameS16 = "dsps_dotprod_s16_block8_4";
  std::string OptimizedFuncNameS16 = "dsps_dotprod_s16_ansi_for_body";

  Function *Block8FuncS16Skip2 = nullptr;
  Function *Block8x4FuncS16Skip2 = nullptr;
  Function *OptimizedFuncS16Skip2 = nullptr;
  std::string Block8FuncNameS16Skip2 = "dsps_dotprod_s16_block8_skip2";
  std::string Block8x4FuncNameS16Skip2 = "dsps_dotprod_s16_block8_4_skip2";
  std::string OptimizedFuncNameS16Skip2 =
      "dsps_dotprod_s16_ansi_for_body_skip2";

  Function *Block8FuncS16Skip3 = nullptr;
  Function *Block8x4FuncS16Skip3 = nullptr;
  Function *OptimizedFuncS16Skip3 = nullptr;
  std::string Block8FuncNameS16Skip3 = "dsps_dotprod_s16_block8_skip3";
  std::string Block8x4FuncNameS16Skip3 = "dsps_dotprod_s16_block8_4_skip3";
  std::string OptimizedFuncNameS16Skip3 =
      "dsps_dotprod_s16_ansi_for_body_skip3";

  std::string OrigFuncName = "test";
  Module *M = nullptr;
  Function *EspMovxWXaccLIntrin = nullptr;
  Function *EspMovxWXaccHIntrin = nullptr;
  Function *EspStSXaccIpIntrin = nullptr;
  Function *EspVmulasS16XaccIntrin = nullptr;

  Function *EspVmulasS16XaccLdIpIntrin = nullptr;

  Function *EspVunzip16Intrin = nullptr;  // esp.vunzip.16
  Function *EspVunzipt16Intrin = nullptr; // esp.vunzipt.16

  Function *EspVsaddsS16Intrin = nullptr; // esp.vsadds.s16

  Function *EspVld128IpIntrin = nullptr;

  static bool isRequired() { return true; }
  void setConfig(const VectorizationConfig &NewConfig);
  bool runVectorizationPass(Function &F, FunctionAnalysisManager &AM,
                            unsigned VectorWidth, unsigned InterleaveCount);
  void prepareLoopForVectorization(Function &F, FunctionAnalysisManager &AM,
                                   unsigned VectorWidth,
                                   unsigned InterleaveCount);
  Function *getOriginalFunction() const;
  void transformVector2SimdS16(Function &F, DotprodType DotProdKind);
  bool transformVector2Simd4S16(Function &F, LoopInfo &LI);
  bool transformVector2Simd4S16Skip2(Function &F, LoopInfo &LI);
  bool transformVector2Simd4S16Skip3(Function &F, LoopInfo &LI);

  bool transformVector2Simd4xNSkip2Internal(Function &F, LoopInfo &LI,
                                            const std::string &BlockFuncName,
                                            const std::string &AsmSuffix,
                                            const std::string &DataType,
                                            Type *AccTy);
  bool transformVector2Simd4xNSkip2InternalWithOffset(
      Function &F, LoopInfo &LI, const std::string &BlockFuncName,
      const std::string &AsmSuffix, const std::string &DataType, Type *AccTy,
      Value *OptionalFilterOffset);
  bool transformVector2Simd4xNSkip3Internal(Function &F, LoopInfo &LI,
                                            const std::string &BlockFuncName,
                                            const std::string &AsmSuffix,
                                            const std::string &DataType,
                                            Type *AccTy);
  bool transformVector2Simd4xNSkip3InternalWithOffset(
      Function &F, LoopInfo &LI, const std::string &TargetFuncName,
      const std::string &AsmSuffix, const std::string &DataType, Type *AccTy,
      Value *OptionalFilterOffset);

  void checkDotprodAndTransform(Function &F);
  bool findDotProductPatterns(Function &F, LoopInfo &LI, DominatorTree &DT,
                              AssumptionCache *AC);
  Value *stripCastsAndOffsets(Value *V, bool &hasOffset);
  bool isFromMul(Value *V);
  bool isFromAccPhi(Value *V, PHINode *AccPhi);
  bool isDotProductLoop(Loop *L, LoopInfo &LI);
  bool tryRecognizeDotProductInLoop(Loop *L);

  bool isLoopHeader(BasicBlock *BB);
  bool canBeOffsetForDotProduct(BinaryOperator *BO);
  bool isValueFromLoad(Value *V, const SmallVector<LoadInst *, 2> &Loads);
  void runLoopExtractor(Function &F);
  bool transformLoopUseBlockFunctionS16(Function &F);
  bool transformLoopUseBlockFunctionS16Skip2(Function &F);
  bool transformLoopUseBlockFunctionS16Skip3(Function &F);
  Function *createBlock8FunctionS16(Module &M, std::string FuncName,
                                    unsigned ColumnStrideMul = 1);
  Function *createBlock8x4FunctionS16(Module &M, Function *Func,
                                      std::string FuncName);
  Function *createBlock8FunctionInternal(Module &M, std::string FuncName,
                                         Type *DataType, Type *AccumType,
                                         bool IsSigned,
                                         unsigned ColumnStrideMul = 1);
  Function *createBlock8x4FunctionInternal(Module &M, Function *Block8Func,
                                           std::string FuncName);
  void runLoopSimplify(Function &F);
  void runoptPasses(Module &M, Function &F);
  void addLoopMetadata(BranchInst *LoopBranch);
  /// Attach mustprogress + llvm.loop.unroll.disable on the Skip3 inner latch
  /// so the small counted inner loop is not fully unrolled (avoids excessive
  /// simultaneous QR live ranges in Machine IR).
  void addSkip3InnerLoopNoUnrollMetadata(BranchInst *LatchBr);
  bool sinkLifeEnd(Function &F);
  void set16ByteAlignment(Function &F);
  bool checkGepOffsetIsThree(Value *PtrOperand);
  bool checkGepOffsetIsTwo(Value *PtrOperand);
  bool checkGepOffsetIsOne(Value *PtrOperand, Value *InductionVar);
  bool checkGepOffsetIsOneMul(Value *PtrOperand, Value *InductionVar);
  bool transformVector2Simd4xN_Internal(Function &F, LoopInfo &LI,
                                        const std::string &BlockFuncName,
                                        const std::string &AsmSuffix,
                                        Type *AccTy);
  bool transformLoopUseBlockFunctionInternal(
      Module &M, LLVMContext &Ctx, IRBuilder<> &Builder, Function *OrigFunc,
      Type *DataType, Type *AccumType, bool IsSigned, Function *Block8Func,
      Function *Block8x4Func, const std::string &OptimizedFuncName,
      Function *&OptimizedFuncMember, unsigned LifetimeSize,
      PointerType *DataPtrTy);
  bool transformLoopUseBlockFunctionInternal(Function &F,
                                             DotprodType DotProdKind,
                                             Type *DataType, bool IsSigned,
                                             bool is16);

  using TransformFuncPtr = void (RISCVLoopVectorizeSimdPass::*)(Function &,
                                                                DotprodType);
  using Transform4FuncPtr = bool (RISCVLoopVectorizeSimdPass::*)(Function &,
                                                                 LoopInfo &);

  static void addAlwaysInlineAttr(Function *F);

  bool processDotProdVariant(Function *Block8Func, Function *Block8x4Func,
                             Function *OptimizedFunc,
                             FunctionAnalysisManager &AM,
                             const VectorizationConfig &Config,
                             DotprodType Block8Type,
                             TransformFuncPtr TransformFunc,
                             Transform4FuncPtr Transform4Func);

  void initializeIntrinsics(Function &F);

private:
  void resetState();
  void
  cleanupInstructions(SmallVectorImpl<Instruction *> &InstructionsToRemove);
  DotProdFunctionSet
  createDotProdFunctionSet(llvm::Module &M, DotprodType DotProdKind,
                           llvm::FunctionType *OptimizedFuncType);

  /// \p DataType logical accumulator (e.g. i32 for 8-bit dotprod API).
  /// \p AccSlotTy storage for \a current_acc (use i64 when st.s.xacc writes 64
  /// bits). If nullptr, defaults to \p DataType.
  OptimizedFunctionInfrastructure setupOptimizedFunctionInfrastructure(
      llvm::Function *OptimizedFunc, llvm::IRBuilder<> &Builder,
      llvm::Module &M, llvm::Type *DataType, llvm::Type *AccSlotTy,
      llvm::Type *PtrTy, llvm::Type *I64Ty, bool is16, bool IsSigned,
      llvm::Value *InitialAccArg, llvm::Value *Src1InArg,
      llvm::Value *Src2InArg);

  void buildBlockProcessingLogic(
      llvm::IRBuilder<> &Builder, llvm::BasicBlock *EntryBB,
      llvm::Value *LenArg, llvm::Value *OffsetArg, /* nullable */
      llvm::Function *Block8Func, llvm::Function *Block8x4Func,
      llvm::AllocaInst *PSrc1, llvm::AllocaInst *PSrc2,
      llvm::AllocaInst *CurrentAcc, llvm::Type *I32Ty, bool is16,
      llvm::BasicBlock *If16ThenBB, llvm::BasicBlock *If16EndBB,
      llvm::BasicBlock *If8ThenBB, llvm::BasicBlock *If8EndBB,
      bool S8U8SimdMain64ElemsPerShr = false,
      bool ScaleBlock8x4MainCountByFour = false);

  void buildRemainderLoopLogic(
      llvm::IRBuilder<> &Builder,
      llvm::BasicBlock *PrevBB,                    /* BB before remainder */
      llvm::Value *LenArg, llvm::Value *OffsetArg, /* nullable */
      llvm::AllocaInst *PSrc1, llvm::AllocaInst *PSrc2,
      llvm::AllocaInst *CurrentAcc, llvm::Type *DataType, llvm::Type *ITy,
      llvm::Type *IPtrTy, llvm::Type *I32Ty, DotprodType DotProdKind,
      bool IsSigned, bool is16, llvm::BasicBlock *RemLoopHeaderBB,
      llvm::BasicBlock *RemLoopBodyBB, llvm::BasicBlock *CleanupBB,
      llvm::Value *FinalAccOutArg, llvm::Function *OptimizedFunc);

  void finalizeOptimizedFunction(llvm::IRBuilder<> &Builder, llvm::Module &M,
                                 llvm::AllocaInst *PSrc1,
                                 llvm::AllocaInst *PSrc2,
                                 llvm::AllocaInst *CurrentAcc,
                                 llvm::Type *I64Ty, bool is16);
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVLOOPVECTORIZESIMD_H
