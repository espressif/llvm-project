//===-- RISCVEsp32P4MemIntrin.cpp - ESP32-P4 Memory Intrinsics ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements optimization passes for ESP32-P4 memory operations.
// It transforms standard memcpy operations into optimized instruction sequences
// using specialized SIMD instructions available on the ESP32-P4 processor.
//
// The pass analyzes memory copy operations based on:
// - Source address alignment (16-byte, 8-byte, or unalign)
// - Destination address alignment (16-byte, 8-byte, or unalign)
// - Copy size (constant divisible by 16, constant divisible by 8,
//   other constants, or variable)
//
// For different combinations of these factors, it generates specialized code:
// - Small copies (<16 bytes): Uses optimized load/store instruction sequences
// - Medium copies: Utilizes SIMD vector load/store operations
// - Large copies: Implements block-based copy loops with SIMD instructions
//
// Key optimizations include:
// - Using 128-bit SIMD registers (q0-q7) for bulk transfers
// - Specialized patterns for handling alignment boundaries
// - Loop unrolling for common copy sizes
// - Special handling for different alignment combinations
// - Efficient tail handling for non-power-of-two sizes
//
// The pass creates helper functions for complex patterns to avoid code bloat
// and handles both constant-size and variable-size memory copies.
//
//===----------------------------------------------------------------------===//
#include "RISCVEsp32P4MemIntrin.h"
#include "RISCVESP32P4MemOptUtils.h"
#include "RISCVSubtarget.h"
#include "RISCVTargetMachine.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IntrinsicsRISCV.h"
#include "llvm/IR/Verifier.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-esp32-p4-mem-intrin"

// Command line option to enable the RISCVEsp32P4MemIntrin pass
cl::opt<bool> llvm::EnableRISCVEsp32P4MemIntrin(
    "riscv-esp32-p4-mem-intrin", cl::init(false),
    cl::desc("Expand memcpy with ESP32-P4 PIE vector instructions"));

static cl::opt<unsigned> MemIntrinUnrollThresholdDefault(
    "riscv-esp32-p4-mem-intrin-unroll-threshold", cl::init(512), cl::Hidden,
    cl::desc("Maximum memcpy size (in bytes) to fully unroll instead of "
             "generating a loop."));

// Common method to check if function exists and create call
static bool helperCallTypesMatch(Function *F, Value *DstAddr, Value *SrcAddr,
                                 Value *Size) {
  FunctionType *FTy = F->getFunctionType();
  return FTy->getNumParams() == 3 &&
         FTy->getParamType(0) == DstAddr->getType() &&
         FTy->getParamType(1) == SrcAddr->getType() &&
         FTy->getParamType(2) == Size->getType();
}

static constexpr StringRef TargetAttrKinds[] = {"target-cpu", "target-features",
                                                "tune-cpu"};

// Helpers must share the caller's subtarget: AlwaysInliner rejects mismatched
// target attributes, and out-of-line helpers must still select PIE intrinsics.
static void copyTargetAttrs(Function *Helper, const Function *Caller) {
  for (StringRef Kind : TargetAttrKinds)
    if (Caller->hasFnAttribute(Kind))
      Helper->addFnAttr(Caller->getFnAttribute(Kind));
}

static bool targetAttrsMatch(const Function *Helper, const Function *Caller) {
  for (StringRef Kind : TargetAttrKinds) {
    bool HasH = Helper->hasFnAttribute(Kind);
    bool HasC = Caller->hasFnAttribute(Kind);
    if (HasH != HasC)
      return false;
    if (HasH && Helper->getFnAttribute(Kind) != Caller->getFnAttribute(Kind))
      return false;
  }
  return true;
}

static Function *findMatchingHelper(Module *M, StringRef BaseName,
                                    const Function *Caller) {
  auto IsUniquifiedName = [BaseName](StringRef Name) {
    if (Name == BaseName)
      return true;
    if (!Name.starts_with(BaseName) || Name.size() <= BaseName.size() + 1 ||
        Name[BaseName.size()] != '.')
      return false;
    return all_of(Name.drop_front(BaseName.size() + 1), isDigit);
  };
  for (Function &F : *M) {
    if (F.isDeclaration() || !F.hasInternalLinkage())
      continue;
    if (IsUniquifiedName(F.getName()) && targetAttrsMatch(&F, Caller))
      return &F;
  }
  return nullptr;
}

bool RISCVEsp32P4MemIntrinBase::useExistingHelperFunction(
    MemCpyInst *M, IRBuilder<> &Builder, const std::string &FuncName,
    Value *DstAddr, Value *SrcAddr, Value *Size) {
  // Check if a matching helper exists in TheModule
  if (Function *ExistingFunc = findMatchingHelper(
          TheModule, FuncName, Builder.GetInsertBlock()->getParent())) {
    if (!helperCallTypesMatch(ExistingFunc, DstAddr, SrcAddr, Size))
      return false;
    // If function exists, create call directly
    Builder.CreateCall(ExistingFunc, {DstAddr, SrcAddr, Size});
    M->eraseFromParent();
    return true;
  }

  return false;
}

// Common method to check if function exists and create call
bool RISCVEsp32P4MemIntrinBase::useExistingHelperFunction(
    IRBuilder<> &Builder, const std::string &FuncName, Value *DstAddr,
    Value *SrcAddr, Value *Size) {
  // Check if a matching helper exists in TheModule
  if (Function *ExistingFunc = findMatchingHelper(
          TheModule, FuncName, Builder.GetInsertBlock()->getParent())) {
    if (!helperCallTypesMatch(ExistingFunc, DstAddr, SrcAddr, Size))
      return false;
    // If function exists, create call directly
    Builder.CreateCall(ExistingFunc, {DstAddr, SrcAddr, Size});
    return true;
  }

  return false;
}

// Create new helper function with inline control parameter
Function *RISCVEsp32P4MemIntrinBase::createMemCpyHelperFunction(
    IRBuilder<> &Builder, const std::string &FuncName, Value *DstAddr,
    Value *SrcAddr, bool isInline) {

  // Create new function type
  FunctionType *FuncTy = FunctionType::get(
      Builder.getVoidTy(), {Builder.getInt32Ty(), Builder.getInt32Ty()}, false);

  // Create new function
  Function *MCFunc = Function::Create(FuncTy, GlobalValue::InternalLinkage,
                                      FuncName, TheModule);
  auto ArgIt = MCFunc->arg_begin();
  ArgIt->setName("dst");
  (++ArgIt)->setName("src");

  // Create function call
  CallInst *Call = Builder.CreateCall(MCFunc, {DstAddr, SrcAddr});

  // For non-inline functions, set tail call
  if (!isInline) {
    Call->setTailCallKind(CallInst::TCK_Tail);
  }

  // Set function attributes
  MCFunc->addFnAttr(Attribute::NoUnwind);
  copyTargetAttrs(MCFunc, Builder.GetInsertBlock()->getParent());

  if (isInline) {
    MCFunc->addFnAttr(Attribute::AlwaysInline);
    MCFunc->addFnAttr(Attribute::InlineHint);
  } else {
    MCFunc->addFnAttr(Attribute::NoInline);
  }

  return MCFunc;
}

Function *RISCVEsp32P4MemIntrinBase::createMemCpyHelperFunctionGeneric(
    IRBuilder<> &Builder, const std::string &FuncName, Value *DstAddr,
    Value *SrcAddr, Value *Size, bool isInline, bool usePointers) {

  // Choose pointer type or int32 type based on usePointers parameter
  Type *ParamType;
  if (usePointers) {
    ParamType = Builder.getPtrTy();
  } else {
    ParamType = Builder.getInt32Ty();
  }

  // Create new function type
  FunctionType *FuncTy = FunctionType::get(
      Builder.getVoidTy(), {ParamType, ParamType, Builder.getInt32Ty()}, false);

  // ponytail: erase stale same-name helper when ptr/i32 signature migrates.
  if (Function *Existing = TheModule->getFunction(FuncName)) {
    if (Existing->getFunctionType() != FuncTy)
      Existing->eraseFromParent();
  }

  // Create new function
  Function *MCFunc = Function::Create(FuncTy, GlobalValue::InternalLinkage,
                                      FuncName, TheModule);
  // Name args at create — callers that also setName are redundant but OK.
  auto ArgIt = MCFunc->arg_begin();
  ArgIt->setName("dst");
  (++ArgIt)->setName("src");
  (++ArgIt)->setName("size");

  // Create function call
  CallInst *Call = Builder.CreateCall(MCFunc, {DstAddr, SrcAddr, Size});

  // For non-inline functions, set tail call
  if (!isInline) {
    Call->setTailCallKind(CallInst::TCK_Tail);
  }

  // Set function attributes
  MCFunc->addFnAttr(Attribute::NoUnwind);
  copyTargetAttrs(MCFunc, Builder.GetInsertBlock()->getParent());

  if (isInline) {
    MCFunc->addFnAttr(Attribute::AlwaysInline);
    MCFunc->addFnAttr(Attribute::InlineHint);
  } else {
    MCFunc->addFnAttr(Attribute::NoInline);
  }

  return MCFunc;
}

Function *RISCVEsp32P4MemIntrinBase::createMemCpyHelperFunction(
    IRBuilder<> &Builder, const std::string &FuncName, Value *DstAddr,
    Value *SrcAddr, Value *Size, bool isInline) {
  return createMemCpyHelperFunctionGeneric(Builder, FuncName, DstAddr, SrcAddr,
                                           Size, isInline, false);
}

Function *RISCVEsp32P4MemIntrinBase::createMemCpyHelperFunctionPtr(
    IRBuilder<> &Builder, const std::string &FuncName, Value *DstAddr,
    Value *SrcAddr, Value *Size, bool isInline) {
  return createMemCpyHelperFunctionGeneric(Builder, FuncName, DstAddr, SrcAddr,
                                           Size, isInline, true);
}

Function *RISCVEsp32P4MemIntrinBase::createMemCpyHelperFunctionPtrNoSize(
    IRBuilder<> &Builder, const std::string &FuncName, Value *Dst, Value *Src,
    bool isInline) {
  Type *PtrTy = Builder.getPtrTy();
  FunctionType *FuncTy =
      FunctionType::get(Builder.getVoidTy(), {PtrTy, PtrTy}, false);
  Function *MCFunc = Function::Create(FuncTy, GlobalValue::InternalLinkage,
                                      FuncName, TheModule);
  auto ArgIt = MCFunc->arg_begin();
  ArgIt->setName("dst");
  (++ArgIt)->setName("src");
  CallInst *Call = Builder.CreateCall(MCFunc, {Dst, Src});
  if (!isInline)
    Call->setTailCallKind(CallInst::TCK_Tail);
  MCFunc->addFnAttr(Attribute::NoUnwind);
  copyTargetAttrs(MCFunc, Builder.GetInsertBlock()->getParent());
  MCFunc->addFnAttr(isInline ? Attribute::InlineHint : Attribute::NoInline);
  return MCFunc;
}

void RISCVEsp32P4MemIntrinBase::createLoopBlocks(Function *F,
                                                 BasicBlock *&EntryBB,
                                                 BasicBlock *&ForBodyBB,
                                                 BasicBlock *&ForCleanupBB) {

  // Create basic blocks
  EntryBB = BasicBlock::Create(F->getContext(), "entry", F);
  ForBodyBB = BasicBlock::Create(F->getContext(), "for.body", F);
  ForCleanupBB = BasicBlock::Create(F->getContext(), "for.cond.cleanup", F);
}

// Set loop metadata
void RISCVEsp32P4MemIntrinBase::setLoopMetadata(Instruction *TermInst) {

  MDNode *LoopID = MDNode::get(TermInst->getContext(), {});
  MDNode *LoopMD = MDNode::get(
      TermInst->getContext(),
      {MDString::get(TermInst->getContext(), "llvm.loop.mustprogress")});
  MDNode *LoopMetadata = MDNode::get(TermInst->getContext(), {LoopID, LoopMD});

  cast<BranchInst>(TermInst)->setMetadata("llvm.loop", LoopMetadata);
}

// Add helper function to handle load/store instruction generation
std::pair<Value *, Value *> RISCVEsp32P4MemIntrin::generateLoadInstructions(
    IRBuilder<> &Builder, Value *SrcAddr, MemCpyType Type) {
  switch (Type) {
  case MemCpyType::Src16_Dst16_Const16:
  case MemCpyType::Src16_Dst16_Const8:
  case MemCpyType::Src16_Dst8_Const16:
  case MemCpyType::Src16_Dst8_Const8:
    return createEspVld128Ip(Builder, SrcAddr);
  case MemCpyType::Src8_Dst16_Const16:
  case MemCpyType::Src8_Dst16_Const8:
  case MemCpyType::Src8_Dst8_Const16: {
    // Load L64 first, then H64, combine into 128-bit vector
    auto [L64Data, L64Ptr] = createEspVldL64Ip(Builder, SrcAddr);
    auto [H64Data, H64Ptr] = createEspVldH64Ip(Builder, L64Ptr);

    // Combine L64 and H64 into 128-bit vector
    // L64 is lower 64 bits, H64 is upper 64 bits
    Value *CombinedVector = Builder.CreateShuffleVector(
        L64Data, H64Data,
        ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});

    return {CombinedVector, H64Ptr};
  }
  case MemCpyType::Src8_Dst8_Const8:
    return createEspVldH64Ip(Builder, SrcAddr);
  default:
    // For unhandled cases, return null vector and original pointer
    return {nullptr, SrcAddr};
  }
}

// Add helper function to handle load/store instruction generation
Value *RISCVEsp32P4MemIntrin::generateStoreInstructions(IRBuilder<> &Builder,
                                                        Value *VectorData,
                                                        Value *DstAddr,
                                                        MemCpyType Type) {
  switch (Type) {
  case MemCpyType::Src16_Dst16_Const16:
  case MemCpyType::Src16_Dst16_Const8:
    // Store 128-bit vector directly
    return createEspVst128Ip(Builder, VectorData, DstAddr);
  case MemCpyType::Src8_Dst16_Const16:
  case MemCpyType::Src8_Dst16_Const8: {
    // For Src8_Dst16, VectorData is already 128-bit, split into L64 + H64
    // Extract lower 64 bits (L64) - indices 0-7 of v16i8
    Value *L64Data = Builder.CreateShuffleVector(
        VectorData, VectorData, // Use same vector for both operands
        ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7});
    // Extract upper 64 bits (H64) - indices 8-15 of v16i8
    Value *H64Data = Builder.CreateShuffleVector(
        VectorData, VectorData, // Use same vector for both operands
        ArrayRef<int>{8, 9, 10, 11, 12, 13, 14, 15});

    // Store L64 first, then H64
    Value *AfterL64 = createEspVstL64Ip(Builder, L64Data, DstAddr);
    return createEspVstH64Ip(Builder, H64Data, AfterL64);
  }
  case MemCpyType::Src16_Dst8_Const16:
  case MemCpyType::Src16_Dst8_Const8:
  case MemCpyType::Src8_Dst8_Const16: {
    // For Src16_Dst8 / Src8_Dst8 with 128-bit block: store L64 then H64
    // (dst 8-byte aligned, so we must store both halves for full 16-byte copy)
    Value *L64Data = Builder.CreateShuffleVector(
        VectorData, VectorData, ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7});
    Value *H64Data = Builder.CreateShuffleVector(
        VectorData, VectorData, ArrayRef<int>{8, 9, 10, 11, 12, 13, 14, 15});
    Value *AfterL64 = createEspVstL64Ip(Builder, L64Data, DstAddr);
    return createEspVstH64Ip(Builder, H64Data, AfterL64);
  }
  case MemCpyType::Src8_Dst8_Const8:
    // Store 64-bit vector directly (H64 part)
    return createEspVstH64Ip(Builder, VectorData, DstAddr);
  default:
    // Return the original address for unhandled cases
    return DstAddr;
  }
}

// Process a complete data block
void RISCVEsp32P4MemIntrin::processDataBlock(IRBuilder<> &Builder,
                                             Value *&SrcAddr, Value *&DstAddr,
                                             MemCpyType Type, int BlockSize) {
  // Use local variables to track the current address in the loop
  Value *CurrentSrc = SrcAddr;
  Value *CurrentDst = DstAddr;

  // Vector to store loaded data for each block
  SmallVector<Value *, 8> LoadedVectors;

  // Load loop: collect vector data and update source pointer
  for (int J = 0; J < BlockSize; J++) {
    auto [VectorData, UpdatedSrc] =
        generateLoadInstructions(Builder, CurrentSrc, Type);
    if (VectorData) {
      LoadedVectors.push_back(VectorData);
    }
    CurrentSrc = UpdatedSrc;
  }

  // Store loop: use stored vector data and update destination pointer
  for (int J = 0; J < BlockSize && J < LoadedVectors.size(); J++) {
    Value *VectorData = LoadedVectors[J];
    CurrentDst =
        generateStoreInstructions(Builder, VectorData, CurrentDst, Type);
  }

  // Update the original pointer variables passed by reference
  SrcAddr = CurrentSrc;
  DstAddr = CurrentDst;
}

std::pair<Value *, Value *>
RISCVEsp32P4MemIntrin::createEspVld128Ip(IRBuilder<> &Builder, Value *Src) {
  Type *i32Ty = Builder.getInt32Ty();

  // Get new intrinsic declaration with _m suffix
  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vld_128_ip, {});
  // Create intrinsic call, returns {vector_data, updated_pointer}
  Value *Call = Builder.CreateCall(
      IntrinsicFunc, {Src, ConstantInt::get(i32Ty, 16)}, "vld128ip_m");

  // Extract vector data and updated pointer from struct return
  Value *VectorData = Builder.CreateExtractValue(Call, 0);
  Value *UpdatedPtr = Builder.CreateExtractValue(Call, 1);

  return {VectorData, UpdatedPtr};
}

// Legacy interface for backward compatibility during migration
Value *RISCVEsp32P4MemIntrin::createEspVld128Ip(IRBuilder<> &Builder,
                                                Value *Src, int Index) {
  assert(Index >= 0 && Index <= 7 && "Index must be between 0 and 7");
  Type *i32Ty = Builder.getInt32Ty();
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_vld_128_ip_pie, {});
  return Builder.CreateCall(
      IntrinsicFunc,
      {Src, ConstantInt::get(i32Ty, 16), ConstantInt::get(i32Ty, Index)},
      "vld128ip");
}

// Migrated to use intrinsic esp.vld.h.64.ip_m
// Returns {vector_data, updated_pointer}
std::pair<Value *, Value *>
RISCVEsp32P4MemIntrin::createEspVldH64Ip(IRBuilder<> &Builder, Value *Src) {
  Type *i32Ty = Builder.getInt32Ty();

  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vld_h_64_ip, {});
  Value *Call = Builder.CreateCall(
      IntrinsicFunc, {Src, ConstantInt::get(i32Ty, 8)}, "vldh64ip_m");

  Value *VectorData = Builder.CreateExtractValue(Call, 0);
  Value *UpdatedPtr = Builder.CreateExtractValue(Call, 1);

  return {VectorData, UpdatedPtr};
}

// Legacy interface for backward compatibility during migration
Value *RISCVEsp32P4MemIntrin::createEspVldH64Ip(IRBuilder<> &Builder,
                                                Value *Src, int Index) {
  assert(Index >= 0 && Index <= 7 && "Index must be between 0 and 7");
  Type *i32Ty = Builder.getInt32Ty();
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_vld_h_64_ip_pie, {});
  return Builder.CreateCall(
      IntrinsicFunc,
      {Src, ConstantInt::get(i32Ty, 8), ConstantInt::get(i32Ty, Index)},
      "vldh64ip");
}

// Migrated to use intrinsic esp.vld.l.64.ip_m
// Returns {vector_data, updated_pointer}
std::pair<Value *, Value *>
RISCVEsp32P4MemIntrin::createEspVldL64Ip(IRBuilder<> &Builder, Value *Src) {
  Type *i32Ty = Builder.getInt32Ty();

  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vld_l_64_ip, {});
  Value *Call = Builder.CreateCall(
      IntrinsicFunc, {Src, ConstantInt::get(i32Ty, 8)}, "vldl64ip_m");

  Value *VectorData = Builder.CreateExtractValue(Call, 0);
  Value *UpdatedPtr = Builder.CreateExtractValue(Call, 1);

  return {VectorData, UpdatedPtr};
}

// Legacy interface for backward compatibility during migration
Value *RISCVEsp32P4MemIntrin::createEspVldL64Ip(IRBuilder<> &Builder,
                                                Value *Src, int Index) {
  assert(Index >= 0 && Index <= 7 && "Index must be between 0 and 7");
  Type *i32Ty = Builder.getInt32Ty();
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_vld_l_64_ip_pie, {});
  return Builder.CreateCall(
      IntrinsicFunc,
      {Src, ConstantInt::get(i32Ty, 8), ConstantInt::get(i32Ty, Index)},
      "vldl64ip");
}

// Rename and modify: use intrinsic esp.vst.128.ip
// Return the updated dst pointer (i32)
Value *RISCVEsp32P4MemIntrin::createEspVst128Ip(IRBuilder<> &Builder,
                                                Value *VectorData, Value *dst) {
  Type *i32Ty = Builder.getInt32Ty();

  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vst_128_ip, {});
  Value *CallResult = Builder.CreateCall(
      IntrinsicFunc, {VectorData, dst, ConstantInt::get(i32Ty, 16)},
      "vst128ip_m");

  return CallResult;
}

// Legacy interface for backward compatibility during migration
Value *RISCVEsp32P4MemIntrin::createEspVst128Ip(IRBuilder<> &Builder,
                                                Value *Dst, int Index) {
  assert(Index >= 0 && Index <= 7 && "Index must be between 0 and 7");
  Type *i32Ty = Builder.getInt32Ty();
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_vst_128_ip_pie, {});
  return Builder.CreateCall(
      IntrinsicFunc,
      {ConstantInt::get(i32Ty, Index), Dst, ConstantInt::get(i32Ty, 16)},
      "vst128ip");
}

// Migrated to use intrinsic esp.vst.h.64.ip_m
// Returns updated dst pointer
Value *RISCVEsp32P4MemIntrin::createEspVstH64Ip(IRBuilder<> &Builder,
                                                Value *VectorData, Value *dst) {
  Type *i32Ty = Builder.getInt32Ty();

  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vst_h_64_ip, {});
  Value *CallResult = Builder.CreateCall(
      IntrinsicFunc, {VectorData, dst, ConstantInt::get(i32Ty, 8)},
      "vsth64ip_m");

  return CallResult;
}

// Legacy interface for backward compatibility during migration
Value *RISCVEsp32P4MemIntrin::createEspVstH64Ip(IRBuilder<> &Builder,
                                                Value *Dst, int Index) {
  assert(Index >= 0 && Index <= 7 && "Index must be between 0 and 7");
  Type *i32Ty = Builder.getInt32Ty();
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_vst_h_64_ip_pie, {});
  return Builder.CreateCall(
      IntrinsicFunc,
      {ConstantInt::get(i32Ty, Index), Dst, ConstantInt::get(i32Ty, 8)},
      "vsth64ip");
}

// Migrated to use intrinsic esp.vst.l.64.ip_m
// Returns updated dst pointer
Value *RISCVEsp32P4MemIntrin::createEspVstL64Ip(IRBuilder<> &Builder,
                                                Value *VectorData, Value *dst) {
  Type *i32Ty = Builder.getInt32Ty();

  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_vst_l_64_ip, {});
  Value *CallResult = Builder.CreateCall(
      IntrinsicFunc, {VectorData, dst, ConstantInt::get(i32Ty, 8)},
      "vstl64ip_m");

  return CallResult;
}

// Legacy interface for backward compatibility during migration
Value *RISCVEsp32P4MemIntrin::createEspVstL64Ip(IRBuilder<> &Builder,
                                                Value *Dst, int Index) {
  assert(Index >= 0 && Index <= 7 && "Index must be between 0 and 7");
  Type *i32Ty = Builder.getInt32Ty();
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_vst_l_64_ip_pie, {});
  return Builder.CreateCall(
      IntrinsicFunc,
      {ConstantInt::get(i32Ty, Index), Dst, ConstantInt::get(i32Ty, 8)},
      "vstl64ip");
}

enum MemCpyType RISCVEsp32P4MemIntrinBase::getMemCpyType(MemCpyInst *M) {
  MaybeAlign SrcAlign = M->getSourceAlign();
  SrcAlignValue = SrcAlign->value();
  // Determine the source alignment category
  SrcAlignment SrcAlignCat = SrcAlignment::SrcUnalign;
  if (isDivisibleBy16(SrcAlignValue))
    SrcAlignCat = SrcAlignment::Src16;
  else if (isDivisibleBy8(SrcAlignValue))
    SrcAlignCat = SrcAlignment::Src8;

  MaybeAlign DstAlign = M->getDestAlign();
  DstAlignValue = DstAlign->value();
  // Determine the destination alignment category
  DstAlignment DstAlignCat = DstAlignment::DstUnalign;
  if (isDivisibleBy16(DstAlignValue))
    DstAlignCat = DstAlignment::Dst16;
  else if (isDivisibleBy8(DstAlignValue))
    DstAlignCat = DstAlignment::Dst8;

  // Determine the length type
  SizeType SizeType = SizeType::Var;
  if (ConstantInt *CI = dyn_cast<ConstantInt>(M->getLength())) {
    Len = CI->getZExtValue();
    if (isDivisibleBy16(Len))
      SizeType = SizeType::Const16;
    else if (isDivisibleBy8(Len))
      SizeType = SizeType::Const8;
    else
      SizeType = SizeType::OtherConst;
  }
  // for size variable, can't inline the function
  else {
    SizeValue = M->getLength();
  }

  // Three-dimensional conditional judgment
  switch (SrcAlignCat) {
  case SrcAlignment::Src16:
    switch (DstAlignCat) {
    case DstAlignment::Dst16:
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::Src16_Dst16_Const16;
      case SizeType::Const8:
        return MemCpyType::Src16_Dst16_Const8;
      case SizeType::OtherConst:
        return MemCpyType::Src16_Dst16_OtherConst;
      default:
        return MemCpyType::Src16_Dst16_Var;
      }
    case DstAlignment::Dst8:
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::Src16_Dst8_Const16;
      case SizeType::Const8:
        return MemCpyType::Src16_Dst8_Const8;
      case SizeType::OtherConst:
        return MemCpyType::Src16_Dst8_OtherConst;
      default:
        return MemCpyType::Src16_Dst8_Var;
      }
    default: // DstUnalign
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::Src16_DstUnalign_Const16;
      case SizeType::Const8:
        return MemCpyType::Src16_DstUnalign_Const8;
      case SizeType::OtherConst:
        return MemCpyType::Src16_DstUnalign_OtherConst;
      default:
        return MemCpyType::Src16_DstUnalign_Var;
      }
    }
  case SrcAlignment::Src8:
    switch (DstAlignCat) {
    case DstAlignment::Dst16:
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::Src8_Dst16_Const16;
      case SizeType::Const8:
        return MemCpyType::Src8_Dst16_Const8;
      case SizeType::OtherConst:
        return MemCpyType::Src8_Dst16_OtherConst;
      default:
        return MemCpyType::Src8_Dst16_Var;
      }
    case DstAlignment::Dst8:
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::Src8_Dst8_Const16;
      case SizeType::Const8:
        return MemCpyType::Src8_Dst8_Const8;
      case SizeType::OtherConst:
        return MemCpyType::Src8_Dst8_OtherConst;
      default:
        return MemCpyType::Src8_Dst8_Var;
      }
    default: // DstUnalign
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::Src8_DstUnalign_Const16;
      case SizeType::Const8:
        return MemCpyType::Src8_DstUnalign_Const8;
      case SizeType::OtherConst:
        return MemCpyType::Src8_DstUnalign_OtherConst;
      default:
        return MemCpyType::Src8_DstUnalign_Var;
      }
    }
  default: // SrcUnalign
    switch (DstAlignCat) {
    case DstAlignment::Dst16:
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::SrcUnalign_Dst16_Const16;
      case SizeType::Const8:
        return MemCpyType::SrcUnalign_Dst16_Const8;
      case SizeType::OtherConst:
        return MemCpyType::SrcUnalign_Dst16_OtherConst;
      default:
        return MemCpyType::SrcUnalign_Dst16_Var;
      }
    case DstAlignment::Dst8:
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::SrcUnalign_Dst8_Const16;
      case SizeType::Const8:
        return MemCpyType::SrcUnalign_Dst8_Const8;
      case SizeType::OtherConst:
        return MemCpyType::SrcUnalign_Dst8_OtherConst;
      default:
        return MemCpyType::SrcUnalign_Dst8_Var;
      }
    default: // DstUnalign
      switch (SizeType) {
      case SizeType::Const16:
        return MemCpyType::SrcUnalign_DstUnalign_Const16;
      case SizeType::Const8:
        return MemCpyType::SrcUnalign_DstUnalign_Const8;
      case SizeType::OtherConst:
        return MemCpyType::SrcUnalign_DstUnalign_OtherConst;
      default:
        return MemCpyType::SrcUnalign_DstUnalign_Var;
      }
    }
  }
}

// Generic memory copy processing function
bool RISCVEsp32P4MemIntrinPass::processMemCpyWithAlignment(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI,
    const std::string &FuncName, uint64_t BlockSize, uint64_t ChunkSize) {

  IRBuilder<> Builder(M);
  Value *Src = M->getSource();
  Value *Dst = M->getDest();

  uint64_t Times = Len / ChunkSize;
  // A block of BlockSize bytes is BlockSize / ChunkSize chunk copies.
  const unsigned ChunksPerBlock = BlockSize / ChunkSize;
  Value *SrcAddr = nullptr;
  Value *DstAddr = nullptr;

  // Len exceeds the specified size, need for loop
  if (Times > 8) {
    uint64_t totalBlocks = Len / BlockSize;
    uint64_t Remainder = Len % BlockSize;
    Times = Remainder / ChunkSize;
    SrcAddr = Src;
    DstAddr = Dst;

    // Copies longer than the threshold (in bytes) use a loop in a helper
    // function instead of being fully unrolled.
    if (Len > MemIntrinUnrollThresholdDefault) {
      // The helper copies the whole range, including the code for the bytes
      // left after the 128-byte blocks, so it is shared only between copies
      // with the same remainder.
      std::string HelperName = FuncName + "Rem" + std::to_string(Remainder);
      // First check if function exists in current TheModule
      if (useExistingHelperFunction(M, Builder, HelperName, DstAddr, SrcAddr,
                                    Builder.getInt32(Len))) {
        return true;
      }

      // Create loop processing function with ptr args, must not inline
      Function *MCFunc = createMemCpyHelperFunctionPtr(
          Builder, HelperName, DstAddr, SrcAddr, Builder.getInt32(Len), false);

      BasicBlock *EntryBB = nullptr, *ForBodyBB = nullptr,
                 *ForCleanupBB = nullptr;
      createLoopBlocks(MCFunc, EntryBB, ForBodyBB, ForCleanupBB);

      IRBuilder<> FuncBuilder(EntryBB);
      Function::arg_iterator ArgIt = MCFunc->arg_begin();
      Value *Dst = ArgIt++;
      Value *Src = ArgIt++;
      Value *Size = ArgIt++;

      Value *Div = FuncBuilder.CreateLShr(
          Size, FuncBuilder.getInt32(Log2_64(BlockSize)));
      Value *Cmp =
          FuncBuilder.CreateICmpULT(Size, FuncBuilder.getInt32(BlockSize));
      FuncBuilder.CreateCondBr(Cmp, ForCleanupBB, ForBodyBB);

      FuncBuilder.SetInsertPoint(ForBodyBB);
      PHINode *I = FuncBuilder.CreatePHI(Builder.getInt32Ty(), 2);
      I->addIncoming(FuncBuilder.getInt32(0), EntryBB);

      // Create PHI nodes for source and destination addresses (ptr), used to
      // track the current address being processed in the loop
      PHINode *SrcPtrLoop =
          FuncBuilder.CreatePHI(Builder.getPtrTy(), 2, "src.ptr.loop");
      SrcPtrLoop->addIncoming(Src, EntryBB);
      Value *SrcPtrInit = SrcPtrLoop;
      PHINode *DstPtrLoop =
          FuncBuilder.CreatePHI(Builder.getPtrTy(), 2, "dst.ptr.loop");
      DstPtrLoop->addIncoming(Dst, EntryBB);
      Value *DstPtrInit = DstPtrLoop;

      // Generate instructions based on different load/store styles
      processDataBlock(FuncBuilder, SrcPtrInit, DstPtrInit, Type,
                       ChunksPerBlock);
      SrcPtrLoop->addIncoming(SrcPtrInit, ForBodyBB);
      DstPtrLoop->addIncoming(DstPtrInit, ForBodyBB);

      Value *Inc =
          FuncBuilder.CreateAdd(I, FuncBuilder.getInt32(1), "", true, true);
      Value *ExitCond = FuncBuilder.CreateICmpEQ(Inc, Div);
      FuncBuilder.CreateCondBr(ExitCond, ForCleanupBB, ForBodyBB);
      I->addIncoming(Inc, ForBodyBB);

      FuncBuilder.SetInsertPoint(ForCleanupBB);
      // Create PHI nodes for source and destination addresses (ptr)
      PHINode *SrcPtrCleanup =
          FuncBuilder.CreatePHI(Builder.getPtrTy(), 2, "src.ptr.cleanup");
      SrcPtrCleanup->addIncoming(Src, EntryBB);
      SrcPtrCleanup->addIncoming(SrcPtrInit, ForBodyBB);
      Value *SrcPtrCleanupInit = SrcPtrCleanup;
      PHINode *DstPtrCleanup =
          FuncBuilder.CreatePHI(Builder.getPtrTy(), 2, "dst.ptr.cleanup");
      DstPtrCleanup->addIncoming(Dst, EntryBB);
      DstPtrCleanup->addIncoming(DstPtrInit, ForBodyBB);
      Value *DstPtrCleanupInit = DstPtrCleanup;
      // The remaining Remainder part is directly generated
      processDataBlock(FuncBuilder, SrcPtrCleanupInit, DstPtrCleanupInit, Type,
                       Times);
      emitTrailing8Bytes(FuncBuilder, Type, SrcPtrCleanupInit,
                         DstPtrCleanupInit);
      FuncBuilder.CreateRetVoid();
      setLoopMetadata(ForBodyBB->getTerminator());
      // The helper did the whole copy; nothing is left for the call site.
      M->eraseFromParent();
      return true;

    } else {
      // Fully expand
      for (uint64_t I = 0; I < totalBlocks; I++) {
        processDataBlock(Builder, SrcAddr, DstAddr, Type, ChunksPerBlock);
      }

      processDataBlock(Builder, SrcAddr, DstAddr, Type, Times);
    }

  } else {
    // Len does not exceed the specified size, can be processed in one go
    SrcAddr = Src;
    DstAddr = Dst;
    // Directly expand to handle small data (ptr passed directly)
    processDataBlock(Builder, SrcAddr, DstAddr, Type, Times);
  }

  // Process possible additional remaining parts (e.g. src16dst8const8 and
  // src8dst16const8 at the end of the function) This part needs to be added
  // based on actual conditions
  emitTrailing8Bytes(Builder, Type, SrcAddr, DstAddr);
  M->eraseFromParent();
  return true;
}

// Types whose size is 8 modulo 16 end with one 64-bit half-block.
void RISCVEsp32P4MemIntrinPass::emitTrailing8Bytes(IRBuilder<> &Builder,
                                                   MemCpyType Type,
                                                   Value *&SrcAddr,
                                                   Value *&DstAddr) {
  switch (Type) {
  case MemCpyType::Src16_Dst16_Const8:
  case MemCpyType::Src8_Dst16_Const8:
  case MemCpyType::Src16_Dst8_Const8: {
    auto [VectorData, UpdatedSrc] = createEspVldL64Ip(Builder, SrcAddr);
    DstAddr = createEspVstL64Ip(Builder, VectorData, DstAddr);
    SrcAddr = UpdatedSrc;
    break;
  }
  default:
    break;
  }
}

// src 16-byte aligned, dst 16-byte aligned, size divisible by 16
bool RISCVEsp32P4MemIntrinPass::processSrc16Dst16Const16(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI,
                                    "esp32p4MemCpySrc16Dst16Const16", 128, 16);
}

// src 16-byte aligned, dst 16-byte aligned, size divisible by 8
bool RISCVEsp32P4MemIntrinPass::processSrc16Dst16Const8(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI,
                                    "esp32p4MemCpySrc16Dst16Const8", 128, 16);
}

// src 16-byte aligned, dst 8-byte aligned, size divisible by 16
bool RISCVEsp32P4MemIntrinPass::processSrc16Dst8Const16(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI,
                                    "esp32p4MemCpySrc16Dst8Const16", 128, 16);
}

// src is 16-byte aligned, dst is 8-byte aligned, size is divisible by 8
bool RISCVEsp32P4MemIntrinPass::processSrc16Dst8Const8(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI, "esp32p4MemCpySrc16Dst8Var",
                                    128, 16);
}

// src 8-byte aligned, dst 16-byte aligned, size divisible by 16
bool RISCVEsp32P4MemIntrinPass::processSrc8Dst16Const16(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI,
                                    "esp32p4MemCpySrc8Dst16Const16", 128, 16);
}

// src 8-byte aligned, dst 16-byte aligned, size divisible by 8
bool RISCVEsp32P4MemIntrinPass::processSrc8Dst16Const8(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI,
                                    "esp32p4MemCpySrc8Dst16Const8", 128, 16);
}

// src 8-byte aligned, dst 8-byte aligned, size divisible by 16
bool RISCVEsp32P4MemIntrinPass::processSrc8Dst8Const16(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI,
                                    "esp32p4MemCpySrc8Dst8Const16", 128, 16);
}

// src 8-byte aligned, dst 8-byte aligned, size divisible by 8
bool RISCVEsp32P4MemIntrinPass::processSrc8Dst8Const8(
    MemCpyType Type, MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processMemCpyWithAlignment(Type, M, BBI, "esp32p4MemCpySrc8Dst8Const8",
                                    64, 8);
}

// it supports 1-15 bytes
// src 16| 8 align and dst 16| 8 align
bool RISCVEsp32P4MemIntrinPass::processSrc16Dst16From1To15Const(
    MemCpyInst *M, BasicBlock::iterator &BBI) {
  IRBuilder<> Builder(M);
  Value *OrigSrc = M->getSource(); // Keep original pointers
  Value *OrigDst = M->getDest();
  Value *CurrentSrc = OrigSrc; // Pointers to use for copying
  Value *CurrentDst = OrigDst;

  ConstantInt *LenCI = dyn_cast<ConstantInt>(M->getLength());
  if (!LenCI)
    return false;
  uint64_t Len = LenCI->getZExtValue();

  assert(Len > 0 && Len < 16 && "Len must be between 1 and 15");

  Type *I8Ty = Builder.getInt8Ty();
  Type *I16Ty = Builder.getInt16Ty();
  Type *I32Ty = Builder.getInt32Ty();

  uint64_t BytesCopied = 0;

  // If length >= 8, prioritize using 8-byte copy (ptr passed directly)
  if (Len >= 8) {
    auto [VectorData, UpdatedSrc] = createEspVldL64Ip(Builder, CurrentSrc);
    CurrentDst = createEspVstL64Ip(Builder, VectorData, CurrentDst);
    CurrentSrc = UpdatedSrc;
    BytesCopied = 8;
  }

  // --- Use LLVM IR to handle remaining bytes (Len - BytesCopied) ---

  // Handle remaining 4 bytes
  if (Len - BytesCopied >= 4) {
    handleRemainingBytes(Builder, I32Ty, I8Ty, CurrentSrc, CurrentDst, 4);
    BytesCopied += 4;
  }

  // Handle remaining 2 bytes
  if (Len - BytesCopied >= 2) {
    handleRemainingBytes(Builder, I16Ty, I8Ty, CurrentSrc, CurrentDst, 2);
    BytesCopied += 2;
  }

  // Handle remaining 1 byte
  if (Len - BytesCopied >= 1) {
    Value *LoadVal = Builder.CreateAlignedLoad(I8Ty, CurrentSrc, Align(1));
    Builder.CreateAlignedStore(LoadVal, CurrentDst, Align(1));
    BytesCopied += 1;
  }

  // Remove the original memcpy instruction
  M->eraseFromParent();
  return true;
}

void RISCVEsp32P4MemIntrinPass::handleRemainingBytes(
    IRBuilder<> &Builder, Type *I16TimesTy, Type *I8Ty, Value *&CurrentSrc,
    Value *&CurrentDst, int BytesNum) {
  Value *LoadVal =
      Builder.CreateAlignedLoad(I16TimesTy, CurrentSrc, Align(BytesNum));
  Builder.CreateAlignedStore(LoadVal, CurrentDst, Align(BytesNum));
  // Update pointers and counter
  CurrentSrc = Builder.CreateGEP(I8Ty, CurrentSrc, Builder.getInt32(BytesNum));
  CurrentDst = Builder.CreateGEP(I8Ty, CurrentDst, Builder.getInt32(BytesNum));
}

// Split len into multiples of 16 and Remainder
bool RISCVEsp32P4MemIntrinPass::processOtherConstAlign(MemCpyInst *M,
                                                       BasicBlock::iterator &BI,
                                                       uint64_t dstAlign,
                                                       uint64_t srcAlign) {
  uint64_t Remainder = Len % 16;
  uint64_t mainSize = Len - Remainder;

  IRBuilder<> Builder(M);
  Value *Src = M->getSource();
  Value *Dst = M->getDest();
  Builder.CreateMemCpy(Dst, Align(dstAlign), Src, Align(srcAlign), mainSize);

  Value *NewSrc =
      Builder.CreateGEP(Builder.getInt8Ty(), Src, Builder.getInt64(mainSize));
  Value *NewDst =
      Builder.CreateGEP(Builder.getInt8Ty(), Dst, Builder.getInt64(mainSize));

  Builder.CreateMemCpy(NewDst, Align(dstAlign), NewSrc, Align(srcAlign),
                       Remainder);

  M->eraseFromParent();
  return true;
}

// src 16-byte aligned, dst 16-byte aligned, size is other constant
bool RISCVEsp32P4MemIntrinPass::processSrc16Dst16OtherConst(
    MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processOtherConstAlign(M, BBI, 16, 16);
}

// src 16-byte aligned, dst 8-byte aligned, size is other constant
bool RISCVEsp32P4MemIntrinPass::processSrc16Dst8OtherConst(
    MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processOtherConstAlign(M, BBI, 8, 16);
}

// src 8-byte aligned, dst 8-byte aligned, size is other constant
bool RISCVEsp32P4MemIntrinPass::processSrc8Dst8OtherConst(
    MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processOtherConstAlign(M, BBI, 8, 8);
}

// src 8-byte aligned, dst 16-byte aligned, size is other constant
bool RISCVEsp32P4MemIntrinPass::processSrc8Dst16OtherConst(
    MemCpyInst *M, BasicBlock::iterator &BBI) {
  return processOtherConstAlign(M, BBI, 16, 8);
}

// src 16| 8 align, dst 16|8 align , var 1-15
void RISCVEsp32P4MemIntrinPass::processSrc16Dst16From1To15Var(
    IRBuilder<> &Builder, Value *Dst, Value *Src, Value *Size, bool isInline,
    MemCpyType Type) {
  processMemCpyVarFrom1To15(Builder, "esp32p4MemCpySrc16Dst16From0To15Opt", Dst,
                            Src, Size, isInline, Type);
}

void RISCVEsp32P4MemIntrinPass::processMemCpyVarFrom1To15(
    IRBuilder<> &Builder, const std::string &FuncName, Value *Dst, Value *Src,
    Value *Size, bool isInline, MemCpyType Type) {

  LLVMContext &Ctx = Builder.getContext();
  // Check if the function already exists in the current TheModule
  if (useExistingHelperFunction(Builder, FuncName, Dst, Src, Size)) {
    return;
  }

  // Create the helper function signature (ptr, ptr, i32) -> void
  Function *MemCpyFunc = createMemCpyHelperFunctionPtr(Builder, FuncName, Dst,
                                                       Src, Size, isInline);

  // Create basic blocks for the helper function
  BasicBlock *EntryBB = BasicBlock::Create(Ctx, "entry", MemCpyFunc);
  BasicBlock *ReturnBB = BasicBlock::Create(Ctx, "return",
                                            MemCpyFunc); // Common exit block

  // Create basic blocks for each case in the switch
  std::vector<BasicBlock *> SwitchBBs;
  for (int I = 1; I <= 15; I++) {
    SwitchBBs.push_back(
        BasicBlock::Create(Ctx, "sw.bb" + std::to_string(I), MemCpyFunc));
  }

  // --- Populate Entry Basic Block ---
  IRBuilder<> FuncBuilder(EntryBB);

  // Get function parameters
  Value *DstArg = MemCpyFunc->arg_begin();
  DstArg->setName("dst");
  Value *SrcArg = MemCpyFunc->arg_begin() + 1;
  SrcArg->setName("src");
  Value *SizeArg = MemCpyFunc->arg_begin() + 2;
  SizeArg->setName("size");

  // Create switch statement in the entry block
  SwitchInst *SI =
      FuncBuilder.CreateSwitch(SizeArg, ReturnBB, 15); // Default to return
  for (int I = 1; I <= 15; I++) {
    // Add case: if SizeArg == i, jump to SwitchBBs[i-1]
    SI->addCase(FuncBuilder.getInt32(I), SwitchBBs[I - 1]);
  }

  // --- Populate Switch Case Basic Blocks with LLVM IR ---
  llvm::Type *I8Ty = FuncBuilder.getInt8Ty();
  llvm::Type *I16Ty = FuncBuilder.getInt16Ty();
  llvm::Type *I32Ty = FuncBuilder.getInt32Ty();

  for (int I = 1; I <= 15; I++) {
    FuncBuilder.SetInsertPoint(
        SwitchBBs[I - 1]); // Set builder to the correct case block
    uint64_t BytesToCopy = I;
    uint64_t BytesCopied = 0;
    if (Type == MemCpyType::Src16_Dst16_Var ||
        Type == MemCpyType::Src16_Dst8_Var ||
        Type == MemCpyType::Src8_Dst16_Var ||
        Type == MemCpyType::Src8_Dst8_Var) {
      if (BytesToCopy - BytesCopied >= 8) {
        // Load and store 64-bit data (ptr passed directly)
        auto [VectorData, UpdatedSrc] = createEspVldL64Ip(FuncBuilder, SrcArg);
        DstArg = createEspVstL64Ip(FuncBuilder, VectorData, DstArg);
        SrcArg = UpdatedSrc;
        BytesCopied += 8;
      }
    }
    // Generate load/store sequence for copying 'i' bytes
    // Prioritize 4-byte copies
    while (BytesToCopy - BytesCopied >= 4) {
      Value *SrcOffset = FuncBuilder.getInt32(BytesCopied);
      Value *DstOffset = FuncBuilder.getInt32(BytesCopied);
      Value *SrcPtr =
          FuncBuilder.CreateGEP(I8Ty, SrcArg, SrcOffset, "src.gep.i32");
      Value *DstPtr =
          FuncBuilder.CreateGEP(I8Ty, DstArg, DstOffset, "dst.gep.i32");
      // Use natural alignment for the types
      Value *LoadVal = FuncBuilder.CreateAlignedLoad(I32Ty, SrcPtr, Align(4));
      FuncBuilder.CreateAlignedStore(LoadVal, DstPtr, Align(4));
      BytesCopied += 4;
    }
    // Handle remaining 2 bytes
    if (BytesToCopy - BytesCopied >= 2) {
      Value *SrcOffset = FuncBuilder.getInt32(BytesCopied);
      Value *DstOffset = FuncBuilder.getInt32(BytesCopied);
      Value *SrcPtr =
          FuncBuilder.CreateGEP(I8Ty, SrcArg, SrcOffset, "src.gep.i16");
      Value *DstPtr =
          FuncBuilder.CreateGEP(I8Ty, DstArg, DstOffset, "dst.gep.i16");
      Value *LoadVal = FuncBuilder.CreateAlignedLoad(I16Ty, SrcPtr, Align(2));
      FuncBuilder.CreateAlignedStore(LoadVal, DstPtr, Align(2));
      BytesCopied += 2;
    }
    // Handle remaining 1 byte
    if (BytesToCopy - BytesCopied >= 1) {
      Value *SrcOffset = FuncBuilder.getInt32(BytesCopied);
      Value *DstOffset = FuncBuilder.getInt32(BytesCopied);
      Value *SrcPtr =
          FuncBuilder.CreateGEP(I8Ty, SrcArg, SrcOffset, "src.gep.i8");
      Value *DstPtr =
          FuncBuilder.CreateGEP(I8Ty, DstArg, DstOffset, "dst.gep.i8");
      Value *LoadVal = FuncBuilder.CreateAlignedLoad(I8Ty, SrcPtr, Align(1));
      FuncBuilder.CreateAlignedStore(LoadVal, DstPtr, Align(1));
      BytesCopied += 1;
    }

    // After copying, branch to the common return block
    FuncBuilder.CreateBr(ReturnBB);
  }

  // --- Populate Return Basic Block ---
  FuncBuilder.SetInsertPoint(ReturnBB);
  FuncBuilder.CreateRetVoid(); // Add return void instruction

  return;
}

void RISCVEsp32P4MemIntrinPass::processMemCpyVarFrom1To7(
    IRBuilder<> &Builder, const std::string &FuncName, Value *Dst, Value *Src,
    Value *Size, bool isInline) {

  LLVMContext &Ctx = Builder.getContext();
  // Check if the function already exists in the current TheModule
  if (useExistingHelperFunction(Builder, FuncName, Dst, Src, Size)) {
    return;
  }

  // Create the helper function signature (ptr, ptr, i32) -> void
  Function *MemCpyFunc = createMemCpyHelperFunctionPtr(Builder, FuncName, Dst,
                                                       Src, Size, isInline);

  // Create basic blocks for the helper function
  BasicBlock *EntryBB = BasicBlock::Create(Ctx, "entry", MemCpyFunc);
  BasicBlock *ReturnBB = BasicBlock::Create(Ctx, "return",
                                            MemCpyFunc); // Common exit block

  // Create basic blocks for each case in the switch
  std::vector<BasicBlock *> SwitchBBs;
  for (int I = 1; I <= 7; I++) {
    SwitchBBs.push_back(
        BasicBlock::Create(Ctx, "sw.bb" + std::to_string(I), MemCpyFunc));
  }

  // --- Populate Entry Basic Block ---
  IRBuilder<> FuncBuilder(EntryBB);

  // Get function parameters
  Value *DstArg = MemCpyFunc->arg_begin();
  DstArg->setName("dst");
  Value *SrcArg = MemCpyFunc->arg_begin() + 1;
  SrcArg->setName("src");
  Value *SizeArg = MemCpyFunc->arg_begin() + 2;
  SizeArg->setName("size");

  // Create switch statement in the entry block
  SwitchInst *SI =
      FuncBuilder.CreateSwitch(SizeArg, ReturnBB, 7); // Default to return
  for (int I = 1; I <= 7; I++) {
    // Add case: if SizeArg == i, jump to SwitchBBs[i-1]
    SI->addCase(FuncBuilder.getInt32(I), SwitchBBs[I - 1]);
  }

  // --- Populate Switch Case Basic Blocks with LLVM IR ---
  llvm::Type *I8Ty = FuncBuilder.getInt8Ty();
  llvm::Type *I16Ty = FuncBuilder.getInt16Ty();
  llvm::Type *I32Ty = FuncBuilder.getInt32Ty();

  for (int I = 1; I <= 7; I++) {
    FuncBuilder.SetInsertPoint(
        SwitchBBs[I - 1]); // Set builder to the correct case block
    uint64_t BytesToCopy = I;
    uint64_t BytesCopied = 0;
    // Generate load/store sequence for copying 'i' bytes
    // Prioritize 4-byte copies
    while (BytesToCopy - BytesCopied >= 4) {
      Value *SrcOffset = FuncBuilder.getInt32(BytesCopied);
      Value *DstOffset = FuncBuilder.getInt32(BytesCopied);
      Value *SrcPtr =
          FuncBuilder.CreateGEP(I8Ty, SrcArg, SrcOffset, "src.gep.i32");
      Value *DstPtr =
          FuncBuilder.CreateGEP(I8Ty, DstArg, DstOffset, "dst.gep.i32");
      // Use natural alignment for the types
      Value *LoadVal = FuncBuilder.CreateAlignedLoad(I32Ty, SrcPtr, Align(4));
      FuncBuilder.CreateAlignedStore(LoadVal, DstPtr, Align(4));
      BytesCopied += 4;
    }
    // Handle remaining 2 bytes
    if (BytesToCopy - BytesCopied >= 2) {
      Value *SrcOffset = FuncBuilder.getInt32(BytesCopied);
      Value *DstOffset = FuncBuilder.getInt32(BytesCopied);
      Value *SrcPtr =
          FuncBuilder.CreateGEP(I8Ty, SrcArg, SrcOffset, "src.gep.i16");
      Value *DstPtr =
          FuncBuilder.CreateGEP(I8Ty, DstArg, DstOffset, "dst.gep.i16");
      Value *LoadVal = FuncBuilder.CreateAlignedLoad(I16Ty, SrcPtr, Align(2));
      FuncBuilder.CreateAlignedStore(LoadVal, DstPtr, Align(2));
      BytesCopied += 2;
    }
    // Handle remaining 1 byte
    if (BytesToCopy - BytesCopied >= 1) {
      Value *SrcOffset = FuncBuilder.getInt32(BytesCopied);
      Value *DstOffset = FuncBuilder.getInt32(BytesCopied);
      Value *SrcPtr =
          FuncBuilder.CreateGEP(I8Ty, SrcArg, SrcOffset, "src.gep.i8");
      Value *DstPtr =
          FuncBuilder.CreateGEP(I8Ty, DstArg, DstOffset, "dst.gep.i8");
      Value *LoadVal = FuncBuilder.CreateAlignedLoad(I8Ty, SrcPtr, Align(1));
      FuncBuilder.CreateAlignedStore(LoadVal, DstPtr, Align(1));
      BytesCopied += 1;
    }

    // After copying, branch to the common return block
    FuncBuilder.CreateBr(ReturnBB);
  }

  // --- Populate Return Basic Block ---
  FuncBuilder.SetInsertPoint(ReturnBB);
  FuncBuilder.CreateRetVoid(); // Add return void instruction

  return;
}

bool RISCVEsp32P4MemIntrinPass::processSrc16Dst16Var(MemCpyInst *M) {
  return processMemCpyWithAlignmentVar(M, "Src16Dst16", 16, 16);
}

bool RISCVEsp32P4MemIntrinPass::processMemCpyWithAlignmentVar(
    MemCpyInst *M, std::string srcdstcase, unsigned SrcAlign,
    unsigned DstAlign) {
  IRBuilder<> Builder(M);
  Value *Src = M->getSource();
  Value *Dst = M->getDest();
  Value *Size = M->getLength();
  std::string FuncName = "esp32p4MemCpy" + srcdstcase + "Var";

  if (useExistingHelperFunction(M, Builder, FuncName, Dst, Src, Size)) {
    return true;
  }

  Function *MemCpyFunc =
      createMemCpyHelperFunctionPtr(Builder, FuncName, Dst, Src, Size, false);

  Value *DstArg = MemCpyFunc->arg_begin();
  Value *SrcArg = MemCpyFunc->arg_begin() + 1;
  Value *SizeArg = MemCpyFunc->arg_begin() + 2;
  Value *DstArgOrg = DstArg;
  Value *SrcArgOrg = SrcArg;

  BasicBlock *EntryBB =
      BasicBlock::Create(M->getContext(), "entry", MemCpyFunc);
  BasicBlock *HandleSmallSize =
      BasicBlock::Create(M->getContext(), "handle.small.size", MemCpyFunc);
  BasicBlock *CheckMidSizeRange =
      BasicBlock::Create(M->getContext(), "check.mid.range", MemCpyFunc);
  BasicBlock *HandleMidSize =
      BasicBlock::Create(M->getContext(), "handle.mid.size", MemCpyFunc);
  BasicBlock *HandleLargeSizeLoop =
      BasicBlock::Create(M->getContext(), "handle.large.loop", MemCpyFunc);
  BasicBlock *ReturnBB =
      BasicBlock::Create(M->getContext(), "return", MemCpyFunc);

  IRBuilder<> FuncBuilder(EntryBB);
  Value *IsLT8 =
      FuncBuilder.CreateICmpULT(SizeArg, FuncBuilder.getInt32(8), "is.lt.8");
  FuncBuilder.CreateCondBr(IsLT8, HandleSmallSize, CheckMidSizeRange);

  FuncBuilder.SetInsertPoint(HandleSmallSize);
  std::string FuncName1_7 = "esp32p4MemCpy" + srcdstcase + "From1To7Opt";
  processMemCpyVarFrom1To7(FuncBuilder, FuncName1_7, DstArg, SrcArg, SizeArg,
                           false);
  FuncBuilder.CreateBr(ReturnBB);

  FuncBuilder.SetInsertPoint(CheckMidSizeRange);
  Value *IsLT16 =
      FuncBuilder.CreateICmpULT(SizeArg, FuncBuilder.getInt32(16), "is.lt.16");
  FuncBuilder.CreateCondBr(IsLT16, HandleMidSize, HandleLargeSizeLoop);

  FuncBuilder.SetInsertPoint(HandleMidSize);
  auto [VectorData, UpdatedSrc] = createEspVldL64Ip(FuncBuilder, SrcArg);
  SrcArg = UpdatedSrc;
  DstArg = createEspVstL64Ip(FuncBuilder, VectorData, DstArg);
  Value *SizeMinus8 = FuncBuilder.CreateAdd(SizeArg, FuncBuilder.getInt32(-8),
                                            "size.minus.8", false, true);
  processMemCpyVarFrom1To7(FuncBuilder, FuncName1_7, DstArg, SrcArg, SizeMinus8,
                           true);
  FuncBuilder.CreateBr(ReturnBB);

  FuncBuilder.SetInsertPoint(HandleLargeSizeLoop);
  Value *Num128BBlocks = FuncBuilder.CreateLShr(
      SizeArg, FuncBuilder.getInt32(7), "num.128B.blocks");
  Value *Num16BBlocks = FuncBuilder.CreateLShr(SizeArg, FuncBuilder.getInt32(4),
                                               "num.16B.blocks");
  Value *Remaining16B = FuncBuilder.CreateAnd(
      Num16BBlocks, FuncBuilder.getInt32(7), "remaining.16B.blocks");
  Value *RemainingBytes = FuncBuilder.CreateAnd(
      SizeArg, FuncBuilder.getInt32(7), "remaining.bytes");
  Value *IsSmallSize128 = FuncBuilder.CreateICmpULT(
      SizeArg, FuncBuilder.getInt32(128), "is.lt.128");

  BasicBlock *LoopExitCleanup =
      BasicBlock::Create(M->getContext(), "loop.exit.cleanup", MemCpyFunc);
  BasicBlock *LoopBody128B =
      BasicBlock::Create(M->getContext(), "loop.body.128B", MemCpyFunc);
  BasicBlock *HandleTailBlockSwitch =
      BasicBlock::Create(M->getContext(), "handle.tail.switch", MemCpyFunc);
  BasicBlock *InvalidCaseTrap =
      BasicBlock::Create(M->getContext(), "invalid.switch.trap", MemCpyFunc);

  FuncBuilder.CreateCondBr(IsSmallSize128, LoopExitCleanup, LoopBody128B);

  FuncBuilder.SetInsertPoint(InvalidCaseTrap);
  FuncBuilder.CreateUnreachable();

  FuncBuilder.SetInsertPoint(LoopBody128B);
  PHINode *LoopIndex =
      FuncBuilder.CreatePHI(FuncBuilder.getInt32Ty(), 2, "loop.index");
  LoopIndex->addIncoming(FuncBuilder.getInt32(0), HandleLargeSizeLoop);
  PHINode *SrcPtrInLoop =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "src.ptr.loop");
  SrcPtrInLoop->addIncoming(SrcArgOrg, HandleLargeSizeLoop);
  PHINode *DstPtrInLoop =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "dst.ptr.loop");
  DstPtrInLoop->addIncoming(DstArgOrg, HandleLargeSizeLoop);

  Value *CurrentSrc = SrcPtrInLoop;
  Value *CurrentDst = DstPtrInLoop;
  for (int BatchStart = 0; BatchStart < 8; BatchStart += 4) {
    SmallVector<std::pair<Value *, Value *>, 4> LoadedVectorPairs;
    for (int I = 0; I < 4; I++) {
      if (SrcAlign == 16 && DstAlign == 16) {
        auto [Data, UpdatedPtr] = createEspVld128Ip(FuncBuilder, CurrentSrc);
        LoadedVectorPairs.push_back({Data, nullptr});
        CurrentSrc = UpdatedPtr;
      } else {
        auto [L64Data, L64Ptr] = createEspVldL64Ip(FuncBuilder, CurrentSrc);
        auto [H64Data, H64Ptr] = createEspVldH64Ip(FuncBuilder, L64Ptr);
        LoadedVectorPairs.push_back({L64Data, H64Data});
        CurrentSrc = H64Ptr;
      }
    }

    for (auto [FirstData, SecondData] : LoadedVectorPairs) {
      if (SecondData == nullptr) {
        if (DstAlign == 16) {
          CurrentDst = createEspVst128Ip(FuncBuilder, FirstData, CurrentDst);
        } else {
          Value *L64Data = FuncBuilder.CreateShuffleVector(
              FirstData, PoisonValue::get(FirstData->getType()),
              ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7});
          Value *H64Data = FuncBuilder.CreateShuffleVector(
              FirstData, PoisonValue::get(FirstData->getType()),
              ArrayRef<int>{8, 9, 10, 11, 12, 13, 14, 15});
          Value *AfterL64 = createEspVstL64Ip(FuncBuilder, L64Data, CurrentDst);
          CurrentDst = createEspVstH64Ip(FuncBuilder, H64Data, AfterL64);
        }
      } else {
        Value *AfterL64 = createEspVstL64Ip(FuncBuilder, FirstData, CurrentDst);
        CurrentDst = createEspVstH64Ip(FuncBuilder, SecondData, AfterL64);
      }
    }
  }
  SrcPtrInLoop->addIncoming(CurrentSrc, LoopBody128B);
  DstPtrInLoop->addIncoming(CurrentDst, LoopBody128B);

  Value *LoopNext = FuncBuilder.CreateAdd(LoopIndex, FuncBuilder.getInt32(1),
                                          "loop.inc", true, true);
  LoopIndex->addIncoming(LoopNext, LoopBody128B);
  Value *IsLoopDone =
      FuncBuilder.CreateICmpEQ(LoopNext, Num128BBlocks, "loop.done");
  FuncBuilder.CreateCondBr(IsLoopDone, LoopExitCleanup, LoopBody128B);

  FuncBuilder.SetInsertPoint(LoopExitCleanup);
  PHINode *SrcPtrAfterLoop =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "src.ptr.after.loop");
  SrcPtrAfterLoop->addIncoming(SrcArgOrg, HandleLargeSizeLoop);
  // Use CurrentSrc (which is %20 in .ll) instead of SrcPtrInLoop
  SrcPtrAfterLoop->addIncoming(CurrentSrc, LoopBody128B);
  PHINode *DstPtrAfterLoop =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "dst.ptr.after.loop");
  DstPtrAfterLoop->addIncoming(DstArgOrg, HandleLargeSizeLoop);
  // Use CurrentDst (which is %vst128ip_m14 in .ll) instead of DstPtrInLoop
  DstPtrAfterLoop->addIncoming(CurrentDst, LoopBody128B);

  SwitchInst *Switch = FuncBuilder.CreateSwitch(Remaining16B, InvalidCaseTrap);
  FuncBuilder.SetInsertPoint(HandleTailBlockSwitch);

  PHINode *SrcPtrInTailSwitch =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "src.ptr.tail");
  SrcPtrInTailSwitch->addIncoming(SrcPtrAfterLoop, LoopExitCleanup);
  PHINode *DstPtrInTailSwitch =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "dst.ptr.tail");
  DstPtrInTailSwitch->addIncoming(DstPtrAfterLoop, LoopExitCleanup);

  BasicBlock *Handle8ByteTail =
      BasicBlock::Create(M->getContext(), "handle.8B.tail", MemCpyFunc);
  BasicBlock *After8ByteTail =
      BasicBlock::Create(M->getContext(), "after.8B.tail", MemCpyFunc);

  Value *Has8ByteTail = FuncBuilder.CreateICmpEQ(
      FuncBuilder.CreateAnd(SizeArg, FuncBuilder.getInt32(8)),
      FuncBuilder.getInt32(0));
  FuncBuilder.CreateCondBr(Has8ByteTail, After8ByteTail, Handle8ByteTail);

  for (int I = 1; I <= 7; I++) {
    BasicBlock *CaseBB = BasicBlock::Create(
        M->getContext(), "tail.case." + std::to_string(I), MemCpyFunc);
    Switch->addCase(FuncBuilder.getInt32(I), CaseBB);
    FuncBuilder.SetInsertPoint(CaseBB);

    Value *CurrentSrc = SrcPtrAfterLoop;
    Value *CurrentDst = DstPtrAfterLoop;

    for (int BatchStart = 0; BatchStart < I; BatchStart += 4) {
      int BatchSize = I - BatchStart;
      if (BatchSize > 4)
        BatchSize = 4;

      SmallVector<std::pair<Value *, Value *>, 4> TailVectorPairs;
      for (int J = 0; J < BatchSize; J++) {
        if (SrcAlign == 16) {
          auto [Data, UpdatedPtr] = createEspVld128Ip(FuncBuilder, CurrentSrc);
          TailVectorPairs.push_back({Data, nullptr});
          CurrentSrc = UpdatedPtr;
        } else {
          auto [L64Data, L64Ptr] = createEspVldL64Ip(FuncBuilder, CurrentSrc);
          auto [H64Data, H64Ptr] = createEspVldH64Ip(FuncBuilder, L64Ptr);
          TailVectorPairs.push_back({L64Data, H64Data});
          CurrentSrc = H64Ptr;
        }
      }

      for (auto [FirstData, SecondData] : TailVectorPairs) {
        if (SecondData == nullptr) {
          if (DstAlign == 16) {
            CurrentDst = createEspVst128Ip(FuncBuilder, FirstData, CurrentDst);
          } else {
            Value *L64Data = FuncBuilder.CreateShuffleVector(
                FirstData, PoisonValue::get(FirstData->getType()),
                ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7});
            Value *H64Data = FuncBuilder.CreateShuffleVector(
                FirstData, PoisonValue::get(FirstData->getType()),
                ArrayRef<int>{8, 9, 10, 11, 12, 13, 14, 15});
            Value *AfterL64 =
                createEspVstL64Ip(FuncBuilder, L64Data, CurrentDst);
            CurrentDst = createEspVstH64Ip(FuncBuilder, H64Data, AfterL64);
          }
        } else {
          Value *AfterL64 =
              createEspVstL64Ip(FuncBuilder, FirstData, CurrentDst);
          CurrentDst = createEspVstH64Ip(FuncBuilder, SecondData, AfterL64);
        }
      }
    }

    SrcPtrInTailSwitch->addIncoming(CurrentSrc, CaseBB);
    DstPtrInTailSwitch->addIncoming(CurrentDst, CaseBB);
    FuncBuilder.CreateBr(HandleTailBlockSwitch);
  }
  Switch->addCase(FuncBuilder.getInt32(0), HandleTailBlockSwitch);

  FuncBuilder.SetInsertPoint(Handle8ByteTail);
  auto [TailVectorData, TailUpdatedSrc] =
      createEspVldL64Ip(FuncBuilder, SrcPtrInTailSwitch);
  SrcArg = TailUpdatedSrc;
  DstArg = createEspVstL64Ip(FuncBuilder, TailVectorData, DstPtrInTailSwitch);
  FuncBuilder.CreateBr(After8ByteTail);

  FuncBuilder.SetInsertPoint(After8ByteTail);
  PHINode *SrcPtrAfter8B =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "src.ptr.after.8B");
  SrcPtrAfter8B->addIncoming(SrcPtrInTailSwitch, HandleTailBlockSwitch);
  SrcPtrAfter8B->addIncoming(SrcArg, Handle8ByteTail);
  PHINode *DstPtrAfter8B =
      FuncBuilder.CreatePHI(FuncBuilder.getPtrTy(), 2, "dst.ptr.after.8B");
  DstPtrAfter8B->addIncoming(DstPtrInTailSwitch, HandleTailBlockSwitch);
  DstPtrAfter8B->addIncoming(DstArg, Handle8ByteTail);
  Value *HasRemainingBytes =
      FuncBuilder.CreateICmpEQ(RemainingBytes, FuncBuilder.getInt32(0));
  BasicBlock *HandleRemainingBytes =
      BasicBlock::Create(M->getContext(), "handle.remaining.bytes", MemCpyFunc);
  FuncBuilder.CreateCondBr(HasRemainingBytes, ReturnBB, HandleRemainingBytes);

  FuncBuilder.SetInsertPoint(HandleRemainingBytes);
  processMemCpyVarFrom1To7(FuncBuilder, FuncName1_7, DstPtrAfter8B,
                           SrcPtrAfter8B, RemainingBytes, true);
  FuncBuilder.CreateBr(ReturnBB);

  FuncBuilder.SetInsertPoint(ReturnBB);
  FuncBuilder.CreateRetVoid();

  M->eraseFromParent();
  return true;
}

bool RISCVEsp32P4MemIntrinPass::processSrc16Dst8Var(MemCpyInst *M) {
  return processMemCpyWithAlignmentVar(M, "Src16Dst8", 16, 8);
}

bool RISCVEsp32P4MemIntrinPass::processSrc8Dst16Var(MemCpyInst *M) {
  return processMemCpyWithAlignmentVar(M, "Src8Dst16", 8, 16);
}

bool RISCVEsp32P4MemIntrinPass::processSrc8Dst8Var(MemCpyInst *M) {
  return processMemCpyWithAlignmentVar(M, "Src8Dst8", 8, 8);
}

// Return the updated src pointer (i32)
std::tuple<Value *, Value *, Value *>
RISCVEsp32P4MemIntrin::createEspLd128UsarIp(IRBuilder<> &Builder, Value *Src) {
  Type *i32Ty = Builder.getInt32Ty();
  Type *PtrTy = Builder.getPtrTy();
  Value *SrcPtr =
      Src->getType()->isPointerTy() ? Src : Builder.CreateIntToPtr(Src, PtrTy);

  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_ld_128_usar_ip, {});
  Value *Call = Builder.CreateCall(
      IntrinsicFunc, {SrcPtr, ConstantInt::get(i32Ty, 16)}, "ld128usarip_m");

  Value *VectorData = Builder.CreateExtractValue(Call, 0);
  Value *UpdatedPtr = Builder.CreateExtractValue(Call, 1);
  Value *SarBytes = Builder.CreateExtractValue(Call, 2);

  return {VectorData, UpdatedPtr, SarBytes};
}

// Legacy interface for backward compatibility during migration
Value *RISCVEsp32P4MemIntrin::createEspLd128UsarIp(IRBuilder<> &Builder,
                                                   Value *Src, int Index) {
  assert(Index >= 0 && Index <= 7 && "Index must be between 0 and 7");
  Type *i32Ty = Builder.getInt32Ty();
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_ld_128_usar_ip_pie, {});
  return Builder.CreateCall(
      IntrinsicFunc,
      {Src, ConstantInt::get(i32Ty, 16), ConstantInt::get(i32Ty, Index)},
      "ld128usarip");
}

// Unified SRC.Q.LD.IP: (SarBytes, Qy, Qw, SrcPtr, Imm) -> (QwNew, QuNew, Ptr).
std::tuple<Value *, Value *, Value *>
RISCVEsp32P4MemIntrin::createEspSrcQLdIp(IRBuilder<> &Builder, Value *SarBytes,
                                         Value *Qy, Value *Qw, Value *SrcPtr,
                                         int Imm) {
  Type *i32Ty = Builder.getInt32Ty();
  Type *PtrTy = Builder.getPtrTy();
  Value *Ptr = SrcPtr->getType()->isPointerTy()
                   ? SrcPtr
                   : Builder.CreateIntToPtr(SrcPtr, PtrTy);
  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_src_q_ld_ip, {});
  Value *Call = Builder.CreateCall(
      IntrinsicFunc, {SarBytes, Qy, Qw, Ptr, ConstantInt::get(i32Ty, Imm)},
      "srcqldip");
  Value *QwNew = Builder.CreateExtractValue(Call, 0);
  Value *QuNew = Builder.CreateExtractValue(Call, 1);
  Value *UpdatedPtr = Builder.CreateExtractValue(Call, 2);
  return {QwNew, QuNew, UpdatedPtr};
}

Value *RISCVEsp32P4MemIntrin::createEspSrcQM(IRBuilder<> &Builder,
                                             Value *SarBytes, Value *Qy,
                                             Value *Qw) {
  Function *IntrinsicFunc = Intrinsic::getOrInsertDeclaration(
      TheModule, Intrinsic::riscv_esp_src_q, {});
  return Builder.CreateCall(IntrinsicFunc, {SarBytes, Qy, Qw}, "srcq");
}

// No pointer returned, pure calculation instructions
void RISCVEsp32P4MemIntrin::createEspSrcQ(IRBuilder<> &Builder, int Index0,
                                          int Index1, int Index2) {
  assert(Index0 >= 0 && Index0 <= 7 && "Index must be between 0 and 7");
  assert(Index1 >= 0 && Index1 <= 7 && "Index must be between 0 and 7");
  assert(Index2 >= 0 && Index2 <= 7 && "Index must be between 0 and 7");
  Function *IntrinsicFunc = Intrinsic::getDeclarationIfExists(
      TheModule, Intrinsic::riscv_esp_src_q_pie);
  Type *i32Ty = Builder.getInt32Ty();
  // Intrinsic arguments: q_idx1, q_idx2, q_idx_dst
  Builder.CreateCall(IntrinsicFunc, {ConstantInt::get(i32Ty, Index2),
                                     ConstantInt::get(i32Ty, Index1),
                                     ConstantInt::get(i32Ty, Index0)});
}

//===----------------------------------------------------------------------===//
// Copies whose source or destination is not 8-byte aligned.
//
// Only aligned PIE accesses are emitted, so the result does not depend on the
// CFG misaligned-access bits (mis_st / mis_ld):
//   1. peel the head with scalar chunks until the destination is 16-byte
//      aligned (the head length comes from the run-time address);
//   2. copy 16-byte blocks. A source that is 16-byte aligned at run time uses
//      vld/vst. Otherwise SAR_BYTES = src & 15 and aligned loads feed
//      esp.src.q, which funnel-shifts two neighbouring blocks. Exactly
//      ceil((r + 16 * Blocks) / 16) source blocks are loaded, so no block that
//      holds no source byte is touched;
//   3. copy the 0-15 byte tail with scalar chunks.
// The body lives in a per-module helper so call sites stay small.
//===----------------------------------------------------------------------===//

static cl::opt<unsigned> MemIntrinUnalignMinSize(
    "riscv-esp32-p4-mem-intrin-unalign-min-size", cl::init(32), cl::Hidden,
    cl::desc("Smallest size (in bytes, at least 32) for which a memcpy with an "
             "unaligned source or destination is expanded with PIE. Smaller "
             "copies are left to the generic lowering."));

static const char *const MemIntrinSkipMD = "riscv.esp32p4.memintrin.skip";

namespace {
using StateVec = SmallVector<Value *, 4>;

/// Emits `if (Count != 0) do { Body } while (--Count);`. The values in `Init`
/// are carried through the loop; their values after the loop are returned.
/// `Body` must be straight-line code.
StateVec
emitCountedLoop(IRBuilder<> &B, Value *Count, ArrayRef<Value *> Init,
                function_ref<StateVec(IRBuilder<> &, ArrayRef<Value *>)> Body,
                const Twine &Name) {
  Function *F = B.GetInsertBlock()->getParent();
  LLVMContext &Ctx = B.getContext();
  Type *CountTy = Count->getType();
  BasicBlock *Pre = B.GetInsertBlock();
  BasicBlock *LoopBB = BasicBlock::Create(Ctx, Name + ".loop", F);
  BasicBlock *ExitBB = BasicBlock::Create(Ctx, Name + ".exit", F);
  B.CreateCondBr(B.CreateICmpEQ(Count, ConstantInt::get(CountTy, 0)), ExitBB,
                 LoopBB);

  B.SetInsertPoint(LoopBB);
  PHINode *Rem = B.CreatePHI(CountTy, 2, Name + ".rem");
  Rem->addIncoming(Count, Pre);
  StateVec Phis;
  for (Value *V : Init) {
    PHINode *P = B.CreatePHI(V->getType(), 2, Name + ".state");
    P->addIncoming(V, Pre);
    Phis.push_back(P);
  }
  StateVec Next = Body(B, Phis);
  assert(Next.size() == Phis.size() && "loop body must return all state");
  Value *RemNext = B.CreateSub(Rem, ConstantInt::get(CountTy, 1));
  Rem->addIncoming(RemNext, LoopBB);
  for (size_t I = 0; I < Phis.size(); ++I)
    cast<PHINode>(Phis[I])->addIncoming(Next[I], LoopBB);
  B.CreateCondBr(B.CreateICmpEQ(RemNext, ConstantInt::get(CountTy, 0)), ExitBB,
                 LoopBB);

  B.SetInsertPoint(ExitBB);
  StateVec Out;
  for (size_t I = 0; I < Init.size(); ++I) {
    PHINode *P = B.CreatePHI(Init[I]->getType(), 2, Name + ".out");
    P->addIncoming(Init[I], Pre);
    P->addIncoming(Next[I], LoopBB);
    Out.push_back(P);
  }
  return Out;
}

/// Emits `if (Cond) { Body }`; the values in `Init` are carried through and
/// their values after the conditional are returned. `Body` must be
/// straight-line code.
StateVec emitIf(IRBuilder<> &B, Value *Cond, ArrayRef<Value *> Init,
                function_ref<StateVec(IRBuilder<> &, ArrayRef<Value *>)> Body,
                const Twine &Name) {
  Function *F = B.GetInsertBlock()->getParent();
  LLVMContext &Ctx = B.getContext();
  BasicBlock *Pre = B.GetInsertBlock();
  BasicBlock *ThenBB = BasicBlock::Create(Ctx, Name + ".then", F);
  BasicBlock *JoinBB = BasicBlock::Create(Ctx, Name + ".join", F);
  B.CreateCondBr(Cond, ThenBB, JoinBB);
  B.SetInsertPoint(ThenBB);
  StateVec Next = Body(B, Init);
  B.CreateBr(JoinBB);
  B.SetInsertPoint(JoinBB);
  StateVec Out;
  for (size_t I = 0; I < Init.size(); ++I) {
    PHINode *P = B.CreatePHI(Init[I]->getType(), 2, Name + ".out");
    P->addIncoming(Init[I], Pre);
    P->addIncoming(Next[I], ThenBB);
    Out.push_back(P);
  }
  return Out;
}

/// For each chunk size C in `Chunks` (in order), copies C bytes when bit C of
/// `Count` is set and advances the pointers. Ascending order makes the
/// destination C-aligned at every step; descending order from a 16-byte
/// aligned destination keeps it C-aligned. With `WideAccess` the chunk is one
/// C-byte load and store, which requires `Src` to be 16-byte aligned too;
/// otherwise it is C byte copies, because an unaligned wide load is expanded
/// into byte loads plus shifts anyway. Returns the advanced {Dst, Src}.
std::pair<Value *, Value *> emitChunkChain(IRBuilder<> &B, Value *Dst,
                                           Value *Src, Value *Count,
                                           ArrayRef<unsigned> Chunks,
                                           bool WideAccess, const Twine &Name) {
  Type *I8Ty = B.getInt8Ty();
  for (unsigned C : Chunks) {
    StateVec Out = emitIf(
        B, B.CreateICmpNE(B.CreateAnd(Count, B.getInt32(C)), B.getInt32(0)),
        {Dst, Src},
        [&](IRBuilder<> &LB, ArrayRef<Value *> S) {
          if (WideAccess) {
            Value *V =
                LB.CreateAlignedLoad(LB.getIntNTy(8 * C), S[1], Align(C));
            LB.CreateAlignedStore(V, S[0], Align(C));
          } else {
            for (unsigned K = 0; K < C; ++K) {
              Value *V = LB.CreateAlignedLoad(
                  I8Ty, LB.CreateGEP(I8Ty, S[1], LB.getInt32(K)), Align(1));
              LB.CreateAlignedStore(V, LB.CreateGEP(I8Ty, S[0], LB.getInt32(K)),
                                    Align(1));
            }
          }
          return StateVec{LB.CreateGEP(I8Ty, S[0], LB.getInt32(C)),
                          LB.CreateGEP(I8Ty, S[1], LB.getInt32(C))};
        },
        Name + Twine(C));
    Dst = Out[0];
    Src = Out[1];
  }
  return {Dst, Src};
}
} // namespace

Function *
RISCVEsp32P4MemIntrinPass::getOrCreateUnalignHelper(Function &Caller,
                                                    unsigned DstAlign) {
  LLVMContext &Ctx = TheModule->getContext();
  Type *PtrTy = PointerType::getUnqual(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Ctx), {PtrTy, PtrTy, I32Ty}, false);

  // The helper emits PIE, so it must be compiled for the same subtarget as the
  // function that calls it.
  static const char *const CopiedAttrs[] = {"target-cpu", "target-features",
                                            "tune-cpu"};
  auto SameAttrs = [&](Function *H) {
    for (const char *K : CopiedAttrs)
      if (H->getFnAttribute(K).getValueAsString() !=
          Caller.getFnAttribute(K).getValueAsString())
        return false;
    return true;
  };

  std::string Base = "esp32p4MemCpyUnalignDst" + std::to_string(DstAlign);
  std::string Name = Base;
  for (unsigned I = 1;; ++I) {
    Function *Existing = TheModule->getFunction(Name);
    if (!Existing)
      break;
    if (Existing->getFunctionType() == FTy && Existing->hasLocalLinkage() &&
        SameAttrs(Existing))
      return Existing;
    Name = Base + "." + std::to_string(I);
  }

  Function *H =
      Function::Create(FTy, GlobalValue::InternalLinkage, Name, TheModule);
  H->addFnAttr(Attribute::NoUnwind);
  H->addFnAttr(Attribute::NoInline);
  for (const char *K : CopiedAttrs) {
    Attribute A = Caller.getFnAttribute(K);
    if (A.isValid())
      H->addFnAttr(A);
  }
  Argument *DstArg = H->getArg(0);
  Argument *SrcArg = H->getArg(1);
  Argument *SizeArg = H->getArg(2);
  DstArg->setName("dst");
  SrcArg->setName("src");
  SizeArg->setName("size");

  const unsigned MinSize = std::max(32u, MemIntrinUnalignMinSize.getValue());
  Type *I8Ty = Type::getInt8Ty(Ctx);

  BasicBlock *EntryBB = BasicBlock::Create(Ctx, "entry", H);
  BasicBlock *SmallBB = BasicBlock::Create(Ctx, "small", H);
  BasicBlock *BigBB = BasicBlock::Create(Ctx, "big", H);
  IRBuilder<> B(EntryBB);

  // Too small for the PIE sequence to pay off (and the sequence below assumes
  // at least one full block after the head): use the generic lowering.
  B.CreateCondBr(B.CreateICmpULT(SizeArg, B.getInt32(MinSize)), SmallBB, BigBB);
  B.SetInsertPoint(SmallBB);
  CallInst *Small =
      B.CreateMemCpy(DstArg, Align(DstAlign), SrcArg, Align(1), SizeArg);
  Small->setMetadata(MemIntrinSkipMD, MDNode::get(Ctx, {}));
  B.CreateRetVoid();

  // 1. Head: scalar chunks until the destination is 16-byte aligned.
  B.SetInsertPoint(BigBB);
  SmallVector<unsigned, 4> HeadChunks;
  // Bits of the head length below the known destination alignment are zero.
  for (unsigned C : {1u, 2u, 4u, 8u})
    if (C >= DstAlign)
      HeadChunks.push_back(C);
  Value *Head = B.getInt32(0);
  Value *Dst = DstArg;
  Value *Src = SrcArg;
  if (!HeadChunks.empty()) {
    Value *DstInt = B.CreatePtrToInt(DstArg, I32Ty);
    Head = B.CreateAnd(B.CreateNeg(DstInt), B.getInt32(15), "head");
    std::tie(Dst, Src) = emitChunkChain(B, Dst, Src, Head, HeadChunks,
                                        /*WideAccess=*/false, "head");
  }
  Value *Rest = B.CreateSub(SizeArg, Head, "rest");
  Value *Blocks = B.CreateLShr(Rest, 4, "blocks");
  Value *Tail = B.CreateAnd(Rest, B.getInt32(15), "tail");
  Value *SrcOff =
      B.CreateAnd(B.CreatePtrToInt(Src, I32Ty), B.getInt32(15), "src.off");

  BasicBlock *AlignedBB = BasicBlock::Create(Ctx, "src.aligned", H);
  BasicBlock *ShiftedBB = BasicBlock::Create(Ctx, "src.shifted", H);
  B.CreateCondBr(B.CreateICmpEQ(SrcOff, B.getInt32(0)), AlignedBB, ShiftedBB);

  // Runs `Step(4)` in a loop, then `Step(2)` and `Step(1)` for the remaining
  // count & 3. The counts are straight-line so the Q registers rotate by
  // renaming instead of copies.
  using StepFn =
      function_ref<StateVec(IRBuilder<> &, ArrayRef<Value *>, unsigned)>;
  auto RunBlocks = [&](Value *Count, ArrayRef<Value *> Init, StepFn Step,
                       const Twine &Name) {
    StateVec St = emitCountedLoop(
        B, B.CreateLShr(Count, 2), Init,
        [&](IRBuilder<> &LB, ArrayRef<Value *> S) { return Step(LB, S, 4); },
        Name + "4");
    for (unsigned U : {2u, 1u})
      St = emitIf(
          B, B.CreateICmpNE(B.CreateAnd(Count, B.getInt32(U)), B.getInt32(0)),
          St,
          [&](IRBuilder<> &LB, ArrayRef<Value *> S) { return Step(LB, S, U); },
          Name + Twine(U));
    return St;
  };

  auto EmitTail = [&](Value *TailDst, Value *TailSrc, bool Wide,
                      const Twine &Name) {
    emitChunkChain(B, TailDst, TailSrc, Tail, {8, 4, 2, 1}, Wide, Name);
    B.CreateRetVoid();
  };

  // 2a. Source 16-byte aligned at run time: plain vld/vst, no overread.
  B.SetInsertPoint(AlignedBB);
  {
    StateVec St = RunBlocks(
        Blocks, {Src, Dst},
        [this](IRBuilder<> &LB, ArrayRef<Value *> S, unsigned U) {
          Value *SP = S[0], *DP = S[1];
          SmallVector<Value *, 4> Vecs;
          for (unsigned I = 0; I < U; ++I) {
            auto [V, SP2] = createEspVld128Ip(LB, SP);
            Vecs.push_back(V);
            SP = SP2;
          }
          for (Value *V : Vecs)
            DP = createEspVst128Ip(LB, V, DP);
          return StateVec{SP, DP};
        },
        "aligned");
    // Both tail pointers are 16-byte aligned: use wide accesses.
    EmitTail(St[1], St[0], /*Wide=*/true, "tail.a");
  }

  // 2b. Source misaligned: funnel-shift neighbouring aligned blocks.
  B.SetInsertPoint(ShiftedBB);
  {
    Function *SarFn = Intrinsic::getOrInsertDeclaration(
        TheModule, Intrinsic::riscv_esp_movx_w_sar_bytes, {});
    Value *Sar = B.CreateCall(SarFn, {SrcOff}, "sar");
    Value *Base = B.CreateGEP(I8Ty, Src, B.CreateNeg(SrcOff), "src.base");
    auto [Qw0, P1] = createEspVld128Ip(B, Base);
    auto [Qy0, P2] = createEspVld128Ip(B, P1);
    // Blocks >= 1 here. The last block is stored without a further load, so
    // exactly Blocks + 1 source blocks are read.
    Value *Fused = B.CreateSub(Blocks, B.getInt32(1), "fused");
    StateVec St = RunBlocks(
        Fused, {P2, Dst, Qy0, Qw0},
        [this, Sar](IRBuilder<> &LB, ArrayRef<Value *> S, unsigned U) {
          Value *SP = S[0], *DP = S[1], *Qy = S[2], *Qw = S[3];
          for (unsigned I = 0; I < U; ++I) {
            auto [Shifted, Loaded, SP2] =
                createEspSrcQLdIp(LB, Sar, Qy, Qw, SP, 16);
            DP = createEspVst128Ip(LB, Shifted, DP);
            Qw = Qy;
            Qy = Loaded;
            SP = SP2;
          }
          return StateVec{SP, DP, Qy, Qw};
        },
        "shifted");
    Value *Last = createEspSrcQM(B, Sar, St[2], St[3]);
    Value *TailDst = createEspVst128Ip(B, Last, St[1]);
    // The source tail is misaligned: copy it bytewise.
    Value *TailSrc = B.CreateGEP(I8Ty, Src, B.CreateShl(Blocks, 4), "tail.src");
    EmitTail(TailDst, TailSrc, /*Wide=*/false, "tail.s");
  }
  return H;
}

bool RISCVEsp32P4MemIntrinPass::processUnalignCopy(MemCpyInst *M) {
  if (auto *CI = dyn_cast<ConstantInt>(M->getLength()))
    if (CI->getZExtValue() < std::max(32u, MemIntrinUnalignMinSize.getValue()))
      return false; // Leave short copies to the generic lowering.

  unsigned DstAlign = std::min<uint64_t>(DstAlignValue, 16);
  DstAlign = 1u << Log2_32(DstAlign); // round down to a power of two
  Function *Helper = getOrCreateUnalignHelper(*M->getFunction(), DstAlign);
  Value *Dst = M->getDest(), *Src = M->getSource(), *Size = M->getLength();
  if (isa<ConstantInt>(Size)) {
    IRBuilder<> Builder(M);
    Builder.CreateCall(Helper, {Dst, Src, Size});
    M->eraseFromParent();
    return true;
  }

  // Variable size: short copies stay a plain memcpy (generic lowering), so
  // they do not pay for the helper call. The memcpy is marked so that it is
  // not expanded again.
  IRBuilder<> Builder(M);
  Value *IsSmall = Builder.CreateICmpULT(
      Size, Builder.getInt32(std::max(32u, MemIntrinUnalignMinSize.getValue())),
      "size.small");
  Instruction *ThenTerm, *ElseTerm;
  SplitBlockAndInsertIfThenElse(IsSmall, M, &ThenTerm, &ElseTerm);
  M->moveBefore(ThenTerm->getIterator());
  M->setMetadata(MemIntrinSkipMD, MDNode::get(M->getContext(), {}));
  IRBuilder<> ElseBuilder(ElseTerm);
  ElseBuilder.CreateCall(Helper, {Dst, Src, Size});
  ChangedCFG = true;
  return true;
}

void RISCVEsp32P4MemIntrinBase::inlineEsp32P4MemCpy() {
  PassBuilder PB;
  // Populate analysis managers and register Polly-specific analyses.
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  ModulePassManager MPM;
  MPM.addPass(AlwaysInlinerPass());
  PreservedAnalyses PA = MPM.run(*TheModule, MAM);
}

bool RISCVEsp32P4MemIntrinPass::processMemCpyToSIMD(MemCpyInst *M,
                                                    BasicBlock::iterator &BBI,
                                                    MemCpyType Type) {

  // A source or destination that is not 8-byte aligned.
  if (!isDivisibleBy8(SrcAlignValue) || !isDivisibleBy8(DstAlignValue))
    return processUnalignCopy(M);

  switch (Type) {
  case MemCpyType::Src16_Dst16_Const16:
    return processSrc16Dst16Const16(Type, M, BBI);
  case MemCpyType::Src16_Dst16_Const8:
    return processSrc16Dst16Const8(Type, M, BBI);
  case MemCpyType::Src16_Dst16_OtherConst: {
    if (Len < 16) {
      // Use the specific handler for 16-aligned small constant copies
      // Assuming processSrc16Dst16From1To15Const exists and takes (M, BBI)
      // If it needs Type, add it: processSrc16Dst16From1To15Const(Type, M,
      // BBI);
      return processSrc16Dst16From1To15Const(M, BBI);
    } else if (Len >= 16) {
      return processSrc16Dst16OtherConst(M, BBI);
    }
    return false; // Length is 0 or not constant
  }
  case MemCpyType::Src16_Dst16_Var:
    return processSrc16Dst16Var(M);
  case MemCpyType::Src16_Dst8_Const16:
    return processSrc16Dst8Const16(Type, M, BBI);
  case MemCpyType::Src16_Dst8_Const8:
    return processSrc16Dst8Const8(Type, M, BBI);
  case MemCpyType::Src16_Dst8_OtherConst: {
    if (Len < 16) {

      return processSrc16Dst16From1To15Const(M, BBI);
    } else if (Len >= 16) {
      return processSrc16Dst8OtherConst(M, BBI);
    }
    return false;
  }
  case MemCpyType::Src16_Dst8_Var:
    return processSrc16Dst8Var(M);
  case MemCpyType::Src8_Dst16_Const16:
    return processSrc8Dst16Const16(Type, M, BBI);
  case MemCpyType::Src8_Dst16_Const8:
    return processSrc8Dst16Const8(Type, M, BBI);
  case MemCpyType::Src8_Dst16_OtherConst:
    if (Len < 16) {
      return processSrc16Dst16From1To15Const(M, BBI);
    } else if (Len >= 16) {
      return processSrc8Dst16OtherConst(M, BBI);
    }
    return false;
  case MemCpyType::Src8_Dst16_Var:
    return processSrc8Dst16Var(M);
  case MemCpyType::Src8_Dst8_Const16:
    return processSrc8Dst8Const16(Type, M, BBI);
  case MemCpyType::Src8_Dst8_Const8:
    return processSrc8Dst8Const8(Type, M, BBI);
  case MemCpyType::Src8_Dst8_OtherConst:
    if (Len < 16) {
      return processSrc16Dst16From1To15Const(M, BBI);
    } else if (Len >= 16) {
      return processSrc8Dst8OtherConst(M, BBI);
    }
    return false;
  case MemCpyType::Src8_Dst8_Var:
    return processSrc8Dst8Var(M);
  }

  return false;
}

/// Executes one iteration of RISCVEsp32P4MemIntrinPass.
bool RISCVEsp32P4MemIntrinPass::iterateOnFunction(Function &F) {
  bool MadeChange = false;
  // Collect first: expanding a memcpy may split blocks.
  SmallVector<MemCpyInst *, 8> Worklist;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *M = dyn_cast<MemCpyInst>(&I))
        if (!M->isVolatile() && !M->getMetadata(MemIntrinSkipMD) &&
            M->getDestAddressSpace() == 0 && M->getSourceAddressSpace() == 0)
          Worklist.push_back(M);

  for (MemCpyInst *M : Worklist) {
    // Add zero size check - if size is 0, directly remove the instruction
    if (ConstantInt *CI = dyn_cast<ConstantInt>(M->getLength())) {
      if (CI->isZero()) {
        M->eraseFromParent();
        MadeChange = true;
        continue;
      }
    }

    // Convert memcpy to vst/vld
    MemCpyType Type = getMemCpyType(M);
    BasicBlock::iterator BI = M->getIterator();
    if (processMemCpyToSIMD(M, BI, Type))
      MadeChange = true;
  }
  if (MadeChange)
    inlineEsp32P4MemCpy();

  return MadeChange;
}

bool RISCVEsp32P4MemIntrinPass::runImpl(Function &F, TargetLibraryInfo *TLI_,
                                        AAResults *AA_, AssumptionCache *AC_,
                                        DominatorTree *DT_,
                                        PostDominatorTree *PDT_,
                                        MemorySSA *MSSA_,
                                        FunctionAnalysisManager &AM) {
  bool MadeChange = false;
  TLI = TLI_;
  AA = AA_;
  AC = AC_;
  DT = DT_;
  PDT = PDT_;
  MSSA = MSSA_;
  MemorySSAUpdater MSSAU_(MSSA_);
  MSSAU = &MSSAU_;

  while (true) {
    if (!iterateOnFunction(F))
      break;
    MadeChange = true;
  }
  if (VerifyMemorySSA)
    MSSA_->verifyMemorySSA();

  return MadeChange;
}

static bool hasCandidateMemCpy(const Function &F) {
  for (const BasicBlock &BB : F)
    for (const Instruction &I : BB)
      if (const auto *M = dyn_cast<MemCpyInst>(&I))
        if (!M->isVolatile() && !M->getMetadata(MemIntrinSkipMD) &&
            M->getDestAddressSpace() == 0 && M->getSourceAddressSpace() == 0)
          return true;
  return false;
}

PreservedAnalyses RISCVEsp32P4MemIntrinPass::run(Function &F,
                                                 FunctionAnalysisManager &AM) {
  if (!EnableRISCVEsp32P4MemIntrin && !EnableEsp32P4MemOpt)
    return PreservedAnalyses::all();
  if (!TM || !TM->getSubtargetImpl(F)->hasESPVTargetLowering())
    return PreservedAnalyses::all();
  if (!isEligibleForESPVMemOpt(F))
    return PreservedAnalyses::all();
  if (!hasCandidateMemCpy(F))
    return PreservedAnalyses::all();

  TheModule = F.getParent();
  auto &TLI = AM.getResult<TargetLibraryAnalysis>(F);
  auto *AA = &AM.getResult<AAManager>(F);
  auto *AC = &AM.getResult<AssumptionAnalysis>(F);
  auto *DT = &AM.getResult<DominatorTreeAnalysis>(F);
  auto *PDT = &AM.getResult<PostDominatorTreeAnalysis>(F);
  auto *MSSA = &AM.getResult<MemorySSAAnalysis>(F);

  ChangedCFG = false;
  bool MadeChange = runImpl(F, &TLI, AA, AC, DT, PDT, &MSSA->getMSSA(), AM);
  if (!MadeChange)
    return PreservedAnalyses::all();
  if (ChangedCFG)
    AM.invalidate(F, PreservedAnalyses::none());
  if (MadeChange) {
    FunctionPassManager FPM;
    // Basic dead code elimination
    FPM.addPass(DCEPass());

    // Simplify control flow graph - merge basic blocks and delete unreachable
    // code
    FPM.addPass(SimplifyCFGPass());

    // Instruction combination - simplify and optimize instruction sequence
    FPM.addPass(InstCombinePass());

    FPM.run(F, AM);
  }

  PreservedAnalyses PA;
  if (ChangedCFG)
    return PA;
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<MemorySSAAnalysis>();

  return PA;
}