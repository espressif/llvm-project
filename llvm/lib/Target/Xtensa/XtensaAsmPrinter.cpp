//===- XtensaAsmPrinter.cpp Xtensa LLVM Assembly Printer ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains a printer that converts from our internal representation
// of machine-dependent LLVM code to GAS-format Xtensa assembly language.
//
//===----------------------------------------------------------------------===//

#include "XtensaAsmPrinter.h"
#include "MCTargetDesc/XtensaInstPrinter.h"
#include "MCTargetDesc/XtensaMCAsmInfo.h"
#include "MCTargetDesc/XtensaMCExpr.h"
#include "MCTargetDesc/XtensaTargetStreamer.h"
#include "TargetInfo/XtensaTargetInfo.h"
#include "XtensaConstantPoolValue.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/CodeGen/MachineConstantPool.h"
#include "llvm/CodeGen/MachineModuleInfoImpls.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInstBuilder.h"
#include "llvm/MC/MCSectionELF.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/MC/MCSymbolELF.h"
#include "llvm/MC/TargetRegistry.h"

using namespace llvm;

static Xtensa::Specifier
getModifierSpecifier(XtensaCP::XtensaCPModifier Modifier) {
  switch (Modifier) {
  case XtensaCP::no_modifier:
    return Xtensa::S_None;
  case XtensaCP::TPOFF:
    return Xtensa::S_TPOFF;
  }
  report_fatal_error("Invalid XtensaCPModifier!");
}

void XtensaAsmPrinter::emitInstruction(const MachineInstr *MI) {
  unsigned Opc = MI->getOpcode();
  const MachineConstantPool *MCP = MF->getConstantPool();

  // If we just ended a constant pool, mark it as such.
  if (InConstantPool && Opc != Xtensa::CONSTPOOL_ENTRY) {
    OutStreamer->emitDataRegion(MCDR_DataRegionEnd);
    InConstantPool = false;
  }

  if (Opc == Xtensa::CONSTPOOL_ENTRY) {
    // CONSTPOOL_ENTRY - This instruction represents a floating
    // constant pool in the function.  The first operand is the ID#
    // for this instruction, the second is the index into the
    // MachineConstantPool that this is, the third is the size in
    // bytes of this constant pool entry.
    // The required alignment is specified on the basic block holding this MI.
    //
    unsigned LabelId = (unsigned)MI->getOperand(0).getImm();
    unsigned CPIdx = (unsigned)MI->getOperand(1).getIndex();

    // If this is the first entry of the pool, mark it.
    if (!InConstantPool) {
      if (OutStreamer->hasRawTextSupport()) {
        OutStreamer->emitRawText(StringRef("\t.literal_position\n"));
      }
      OutStreamer->emitDataRegion(MCDR_DataRegion);
      InConstantPool = true;
    }
    const MachineConstantPoolEntry &MCPE = MCP->getConstants()[CPIdx];

    emitMachineConstantPoolEntry(MCPE, LabelId);
    return;
  }

  switch (Opc) {
  case Xtensa::BR_JT:
    EmitToStreamer(
        *OutStreamer,
        MCInstBuilder(Xtensa::JX).addReg(MI->getOperand(0).getReg()));
    return;
  case Xtensa::LOOPEND:
    return;
  default:
    MCInst LoweredMI;
    lowerToMCInst(MI, LoweredMI);
    EmitToStreamer(*OutStreamer, LoweredMI);
    return;
  }
}

/// Return true if constant-pool entry C does not fit in one 32-bit L32R
/// literal. Such entries are emitted out of line by
/// XtensaAsmPrinter::emitConstantPool, and their L32R literal holds the
/// entry's address, so XtensaTargetLowering::LowerConstantPool must
/// return (load PCREL_WRAPPER) for them, i.e. the loaded literal is the
/// address of the data (espressif/llvm-project#139).
/// Both sides MUST use this predicate.
inline bool isOutOfLineConstantPoolEntry(const Constant *C,
                                         const DataLayout &DL) {
  Type *Ty = C->getType();
  bool FitsInLiteral =
      (isa<ConstantInt>(C) || isa<ConstantFP>(C) || Ty->isPointerTy()) &&
      DL.getTypeAllocSize(Ty) <= 4;
  return !FitsInLiteral;
}

void XtensaAsmPrinter::emitMachineConstantPoolValue(
    MachineConstantPoolValue *MCPV) {
  XtensaConstantPoolValue *XtensaCPV =
      static_cast<XtensaConstantPoolValue *>(MCPV);
  MCSymbol *MCSym;

  if (XtensaCPV->isBlockAddress()) {
    const BlockAddress *BA =
        cast<XtensaConstantPoolConstant>(XtensaCPV)->getBlockAddress();
    MCSym = GetBlockAddressSymbol(BA);
  } else if (XtensaCPV->isMachineBasicBlock()) {
    const MachineBasicBlock *MBB =
        cast<XtensaConstantPoolMBB>(XtensaCPV)->getMBB();
    MCSym = MBB->getSymbol();
  } else if (XtensaCPV->isJumpTable()) {
    unsigned Idx = cast<XtensaConstantPoolJumpTable>(XtensaCPV)->getIndex();
    MCSym = this->GetJTISymbol(Idx, false);
  } else {
    assert(XtensaCPV->isExtSymbol() && "unrecognized constant pool value");
    XtensaConstantPoolSymbol *XtensaSym =
        cast<XtensaConstantPoolSymbol>(XtensaCPV);
    const char *SymName = XtensaSym->getSymbol();

    if (XtensaSym->isPrivateLinkage()) {
      const DataLayout &DL = getDataLayout();
      MCSym = OutContext.getOrCreateSymbol(Twine(DL.getInternalSymbolPrefix()) +
                                           SymName);
    } else {
      MCSym = OutContext.getOrCreateSymbol(SymName);
    }
  }

  MCSymbol *LblSym = GetCPISymbol(XtensaCPV->getLabelId());
  auto *TS =
      static_cast<XtensaTargetStreamer *>(OutStreamer->getTargetStreamer());
  auto Spec = getModifierSpecifier(XtensaCPV->getModifier());

  const MCExpr *Expr = MCSymbolRefExpr::create(MCSym, Spec, OutContext);
  TS->emitLiteral(LblSym, Expr, false);
}

// Label of the data of an out-of-line constant-pool entry, derived from the
// entry's literal label: .LCPI<fn>_<i> -> .LCPI<fn>_<i>_data. Names with the
// private prefix are temporary and do not reach the symbol table.
static MCSymbol *getCPIDataSymbol(MCContext &Ctx, const MCSymbol *LblSym) {
  return Ctx.getOrCreateSymbol(LblSym->getName() + "_data");
}

void XtensaAsmPrinter::emitMachineConstantPoolEntry(
    const MachineConstantPoolEntry &CPE, int i) {
  if (CPE.isMachineConstantPoolEntry()) {
    XtensaConstantPoolValue *XtensaCPV =
        static_cast<XtensaConstantPoolValue *>(CPE.Val.MachineCPVal);
    XtensaCPV->setLabelId(i);
    emitMachineConstantPoolValue(CPE.Val.MachineCPVal);
    return;
  }

  MCSymbol *LblSym = GetCPISymbol(i);
  auto *TS =
      static_cast<XtensaTargetStreamer *>(OutStreamer->getTargetStreamer());
  const Constant *C = CPE.Val.ConstVal;
  const MCExpr *Value = nullptr;

  if (isOutOfLineConstantPoolEntry(C, getDataLayout())) {
    // The literal holds the address of the data, which emitConstantPool
    // emits separately. LowerConstantPool loads this literal and uses it
    // as a base register.
    Value = MCSymbolRefExpr::create(getCPIDataSymbol(OutContext, LblSym),
                                    OutContext);
  } else if (const auto *CFP = dyn_cast<ConstantFP>(C)) {
    Value = MCConstantExpr::create(
        CFP->getValueAPF().bitcastToAPInt().getSExtValue(), OutContext);
  } else if (const auto *CI = dyn_cast<ConstantInt>(C)) {
    Value = MCConstantExpr::create(CI->getValue().getSExtValue(), OutContext);
  } else {
    assert(C->getType()->isPointerTy() &&
           "isOutOfLineConstantPoolEntry let through a non-literal constant");
    Value = lowerConstant(C);
  }

  TS->emitLiteral(LblSym, Value, false);
}

// EmitConstantPool - Print to the current output stream assembly
// representations of the constants in the constant pool MCP. This is
// used to print out constants which have been "spilled to memory" by
// the code generator.
void XtensaAsmPrinter::emitConstantPool() {
  auto *ST = &MF->getSubtarget<XtensaSubtarget>();
  if (ST->useTextSectionLiterals())
    return;

  const Function &F = MF->getFunction();
  const MachineConstantPool *MCP = MF->getConstantPool();
  const std::vector<MachineConstantPoolEntry> &CP = MCP->getConstants();
  if (CP.empty())
    return;

  const DataLayout &DL = getDataLayout();
  OutStreamer->pushSection();

  auto *TS =
      static_cast<XtensaTargetStreamer *>(OutStreamer->getTargetStreamer());
  MCSection *CS = getObjFileLowering().SectionForGlobal(&F, TM);
  TS->startLiteralSection(CS);

  // First all L32R literals (they must stay contiguous in the literal
  // section), then the data of out-of-line entries in read-only sections.
  SmallVector<std::pair<MCSymbol *, const MachineConstantPoolEntry *>, 4>
      OutOfLine;
  int CPIdx = 0;
  for (const MachineConstantPoolEntry &CPE : CP) {
    if (!CPE.isMachineConstantPoolEntry() &&
        isOutOfLineConstantPoolEntry(CPE.Val.ConstVal, DL))
      OutOfLine.push_back(
          {getCPIDataSymbol(OutContext, GetCPISymbol(CPIdx)), &CPE});
    emitMachineConstantPoolEntry(CPE, CPIdx++);
  }

  for (const auto &[DataSym, CPE] : OutOfLine) {
    const Constant *C = CPE->Val.ConstVal;
    Align Alignment =
        std::max(CPE->getAlign(), DL.getPrefTypeAlign(C->getType()));
    MCSection *S = getObjFileLowering().getSectionForConstant(
        DL, CPE->getSectionKind(&DL), C, Alignment, /*F=*/nullptr);
    OutStreamer->switchSection(S);
    emitAlignment(Alignment);
    OutStreamer->emitLabel(DataSym);
    emitGlobalConstant(DL, C);
  }

  OutStreamer->popSection();
}

void XtensaAsmPrinter::printOperand(const MachineInstr *MI, int OpNo,
                                    raw_ostream &O) {
  const MachineOperand &MO = MI->getOperand(OpNo);

  switch (MO.getType()) {
  case MachineOperand::MO_Register:
  case MachineOperand::MO_Immediate: {
    MCOperand MC = lowerOperand(MI->getOperand(OpNo));
    XtensaInstPrinter::printOperand(MC, O);
    break;
  }
  default:
    llvm_unreachable("unknown operand type");
  }
}

bool XtensaAsmPrinter::PrintAsmOperand(const MachineInstr *MI, unsigned OpNo,
                                       const char *ExtraCode, raw_ostream &O) {
  // Print the operand if there is no operand modifier.
  if (!ExtraCode || !ExtraCode[0]) {
    printOperand(MI, OpNo, O);
    return false;
  }

  // Fallback to the default implementation.
  return AsmPrinter::PrintAsmOperand(MI, OpNo, ExtraCode, O);
}

bool XtensaAsmPrinter::PrintAsmMemoryOperand(const MachineInstr *MI,
                                             unsigned OpNo,
                                             const char *ExtraCode,
                                             raw_ostream &OS) {
  if (ExtraCode && ExtraCode[0])
    return true; // Unknown modifier.

  assert(OpNo + 1 < MI->getNumOperands() && "Insufficient operands");

  const MachineOperand &Base = MI->getOperand(OpNo);
  const MachineOperand &Offset = MI->getOperand(OpNo + 1);

  assert(Base.isReg() &&
         "Unexpected base pointer for inline asm memory operand.");
  assert(Offset.isImm() && "Unexpected offset for inline asm memory operand.");

  OS << XtensaInstPrinter::getRegisterName(Base.getReg());
  OS << ", ";
  OS << Offset.getImm();

  return false;
}

MCSymbol *XtensaAsmPrinter::getMCSymbol(XtensaConstantPoolValue *XCPV) const {
  if (!XCPV->isExtSymbol())
    return nullptr;

  XtensaConstantPoolSymbol *XtensaSym = cast<XtensaConstantPoolSymbol>(XCPV);
  const char *SymName = XtensaSym->getSymbol();

  if (XtensaSym->isPrivateLinkage()) {
    const DataLayout &DL = getDataLayout();
    return OutContext.getOrCreateSymbol(Twine(DL.getInternalSymbolPrefix()) +
                                        SymName);
  }
  return OutContext.getOrCreateSymbol(SymName);
}

MCSymbol *
XtensaAsmPrinter::GetConstantPoolIndexSymbol(const MachineOperand &MO) const {
  // Create a symbol for the name.
  return GetCPISymbol(MO.getIndex());
}

MCSymbol *XtensaAsmPrinter::GetJumpTableSymbol(const MachineOperand &MO) const {
  return GetJTISymbol(MO.getIndex());
}

static bool isLiveOut(const MachineBasicBlock &MBB, Register Reg) {
  assert(Reg.isPhysical() && "Block live-ins only track physical registers");
  MCRegister PhysReg = Reg.asMCReg();

  for (const MachineBasicBlock *Succ : MBB.successors())
    if (Succ->isLiveIn(PhysReg))
      return true;
  return false;
}

// True only if every use of the register defined by this L32R is one single
// call in the same block, and the register is not live out.
static bool hasSingleCallUser(const MachineOperand &MO,
                              const TargetRegisterInfo *TRI) {
  const MachineInstr *MI = MO.getParent();
  const MachineBasicBlock *MBB = MI->getParent();
  const MachineOperand &Dest = MI->getOperand(0);
  if (!Dest.isReg())
    return false;
  Register Reg = Dest.getReg();

  unsigned Cnt = 0;
  for (auto I = std::next(MI->getIterator()), E = MBB->instr_end(); I != E;
       ++I) {
    const MachineInstr &Cur = *I;
    bool IsCallTarget = Cur.isCall() && Cur.getOperand(0).isReg() &&
                        Cur.getOperand(0).getReg() == Reg;
    if (Cur.isDebugInstr())
      continue;
    for (const MachineOperand &Op : Cur.operands()) {
      if (!Op.isReg() || !Op.isUse() || !TRI->regsOverlap(Op.getReg(), Reg))
        continue;
      if (!IsCallTarget) // stored, passed as an argument, anything else
        return false;
      ++Cnt;
    }
    if (Cur.definesRegister(Reg, TRI)) // any redefinition, not just L32R
      return Cnt == 1;
  }
  // Reached the end of the block: the value may be live out.
  return Cnt == 1 && !isLiveOut(*MBB, Reg);
}

MCOperand
XtensaAsmPrinter::LowerSymbolOperand(const MachineOperand &MO,
                                     MachineOperand::MachineOperandType MOTy,
                                     unsigned Offset) const {
  const MCSymbol *Symbol;
  const MCSymbol *CPSymbol;
  const MCExpr *XtensaSymbolRefExpr = nullptr;

  switch (MOTy) {
  case MachineOperand::MO_GlobalAddress:
    Symbol = getSymbol(MO.getGlobal());
    Offset += MO.getOffset();
    break;
  case MachineOperand::MO_MachineBasicBlock:
    Symbol = MO.getMBB()->getSymbol();
    break;
  case MachineOperand::MO_BlockAddress:
    Symbol = GetBlockAddressSymbol(MO.getBlockAddress());
    Offset += MO.getOffset();
    break;
  case MachineOperand::MO_ExternalSymbol:
    Symbol = GetExternalSymbolSymbol(MO.getSymbolName());
    Offset += MO.getOffset();
    break;
  case MachineOperand::MO_JumpTableIndex:
    Symbol = GetJumpTableSymbol(MO);
    break;
  case MachineOperand::MO_ConstantPoolIndex: {
    Symbol = GetConstantPoolIndexSymbol(MO);
    Offset += MO.getOffset();
    const MachineFunction *MF = MO.getParent()->getParent()->getParent();
    const MachineConstantPoolEntry &CPE =
        MF->getConstantPool()->getConstants()[MO.getIndex()];
    if (CPE.isMachineConstantPoolEntry()) {
      XtensaConstantPoolValue *XCPV =
          static_cast<XtensaConstantPoolValue *>(CPE.Val.MachineCPVal);
      CPSymbol = getMCSymbol(XCPV);
      if (CPSymbol && !CPSymbol->getName().empty() &&
          hasSingleCallUser(MO, MF->getSubtarget().getRegisterInfo()))
        XtensaSymbolRefExpr = MCSymbolRefExpr::create(CPSymbol, OutContext);
    }
    break;
  }
  default:
    report_fatal_error("<unknown operand type>");
  }

  const MCExpr *ME = MCSymbolRefExpr::create(Symbol, OutContext);
  ME = XtensaMCExpr::create(ME, XtensaSymbolRefExpr,
                            XtensaMCExpr::VK_Xtensa_None, OutContext);

  if (Offset) {
    // Assume offset is never negative.
    assert(Offset > 0);

    const MCConstantExpr *OffsetExpr =
        MCConstantExpr::create(Offset, OutContext);
    ME = MCBinaryExpr::createAdd(ME, OffsetExpr, OutContext);
  }

  return MCOperand::createExpr(ME);
}

MCOperand XtensaAsmPrinter::lowerOperand(const MachineOperand &MO,
                                         unsigned Offset) const {
  MachineOperand::MachineOperandType MOTy = MO.getType();

  switch (MOTy) {
  case MachineOperand::MO_Register:
    // Ignore all implicit register operands.
    if (MO.isImplicit())
      break;
    return MCOperand::createReg(MO.getReg());
  case MachineOperand::MO_Immediate:
    return MCOperand::createImm(MO.getImm() + Offset);
  case MachineOperand::MO_RegisterMask:
    break;
  case MachineOperand::MO_GlobalAddress:
  case MachineOperand::MO_MachineBasicBlock:
  case MachineOperand::MO_BlockAddress:
  case MachineOperand::MO_ExternalSymbol:
  case MachineOperand::MO_JumpTableIndex:
  case MachineOperand::MO_ConstantPoolIndex:
    return LowerSymbolOperand(MO, MOTy, Offset);
  default:
    report_fatal_error("unknown operand type");
  }

  return MCOperand();
}

void XtensaAsmPrinter::lowerToMCInst(const MachineInstr *MI,
                                     MCInst &OutMI) const {
  OutMI.setOpcode(MI->getOpcode());

  for (unsigned i = 0, e = MI->getNumOperands(); i != e; ++i) {
    const MachineOperand &MO = MI->getOperand(i);
    MCOperand MCOp = lowerOperand(MO);

    if (MCOp.isValid())
      OutMI.addOperand(MCOp);
  }
}

char XtensaAsmPrinter::ID = 0;

INITIALIZE_PASS(XtensaAsmPrinter, "xtensa-asm-printer",
                "Xtensa Assembly Printer", false, false)

extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeXtensaAsmPrinter() {
  RegisterAsmPrinter<XtensaAsmPrinter> A(getTheXtensaTarget());
}
