//===-- RISCVESPDisassembler.cpp - ESP32P4 disassembly helpers ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See RISCVESPDisassembler.h for why these decoders exist. The register ones
// insert the single member of their class; the offset ones sign-extend the
// encoded 8-bit field before applying the operand's scale.
//
//===----------------------------------------------------------------------===//

#include "RISCVESPDisassembler.h"
#include "MCTargetDesc/RISCVMCTargetDesc.h"
#include "llvm/Support/MathExtras.h"

using namespace llvm;

namespace llvm {
namespace RISCV {

// The fixed side-effect registers have no encoding bits, so the generated
// decoder would skip them and the printer's operand indices would shift
// (a SmallVector OOB assert in the InstPrinter).
static MCDisassembler::DecodeStatus addFixedReg(MCInst &Inst, MCRegister Reg) {
  Inst.addOperand(MCOperand::createReg(Reg));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus DecodeQACCLLowDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::QACC_L_LO_REG);
}
MCDisassembler::DecodeStatus DecodeQACCLHighDefault(MCInst &Inst,
                                                    const void *) {
  return addFixedReg(Inst, RISCV::QACC_L_HI_REG);
}
MCDisassembler::DecodeStatus DecodeQACCHLowDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::QACC_H_LO_REG);
}
MCDisassembler::DecodeStatus DecodeQACCHHighDefault(MCInst &Inst,
                                                    const void *) {
  return addFixedReg(Inst, RISCV::QACC_H_HI_REG);
}
MCDisassembler::DecodeStatus DecodeXACCLowDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::XACC_LO_REG);
}
MCDisassembler::DecodeStatus DecodeXACCHighDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::XACC_HI_REG);
}
MCDisassembler::DecodeStatus DecodeSARDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::SAR);
}
MCDisassembler::DecodeStatus DecodeSARBytesDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::SAR_BYTES);
}
MCDisassembler::DecodeStatus DecodePERFDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::PERF);
}
MCDisassembler::DecodeStatus DecodeFFTBitWidthDefault(MCInst &Inst,
                                                      const void *) {
  return addFixedReg(Inst, RISCV::FFT_BIT_WIDTH);
}
MCDisassembler::DecodeStatus DecodeUAStateDefault(MCInst &Inst, const void *) {
  return addFixedReg(Inst, RISCV::UA_STATE);
}

// These offsets carry a full byte, so sign-extend from bit 7. They used to be
// widened with SignExtend64<4>, which printed wrong values outside +/-16 and
// +/-8; 256_2/256_4 already used the 8-bit form.
MCDisassembler::DecodeStatus decodeOffset_256_8Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder) {
  assert(isInt<16>(Imm) && "Invalid immediate");
  auto ImmSigned = SignExtend64<8>(Imm);
  Inst.addOperand(MCOperand::createImm(ImmSigned * 8));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeOffset_256_16Operand(MCInst &Inst,
                                                        int64_t Imm,
                                                        int64_t Address,
                                                        const void *Decoder) {
  assert(isInt<16>(Imm) && "Invalid immediate");
  auto ImmSigned = SignExtend64<8>(Imm);
  Inst.addOperand(MCOperand::createImm(ImmSigned * 16));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeSelect_2Operand(MCInst &Inst, uint64_t Imm,
                                                   int64_t Address,
                                                   const void *Decoder) {
  assert(isUInt<8>(Imm) && "Invalid immediate");
  Inst.addOperand(MCOperand::createImm(Imm));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeSelect_4Operand(MCInst &Inst, uint64_t Imm,
                                                   int64_t Address,
                                                   const void *Decoder) {
  assert(isUInt<8>(Imm) && "Invalid immediate");
  Inst.addOperand(MCOperand::createImm(Imm));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeSelect_8Operand(MCInst &Inst, uint64_t Imm,
                                                   int64_t Address,
                                                   const void *Decoder) {
  assert(isUInt<8>(Imm) && "Invalid immediate");
  Inst.addOperand(MCOperand::createImm(Imm));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeSelect_16Operand(MCInst &Inst, uint64_t Imm,
                                                    int64_t Address,
                                                    const void *Decoder) {
  assert(isUInt<8>(Imm) && "Invalid immediate");
  Inst.addOperand(MCOperand::createImm(Imm));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeSelect_32Operand(MCInst &Inst, uint64_t Imm,
                                                    int64_t Address,
                                                    const void *Decoder) {
  assert(isUInt<5>(Imm) && "Invalid immediate");
  Inst.addOperand(MCOperand::createImm(Imm));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeOffset_16_16Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder) {
  assert(isInt<8>(Imm) && "Invalid immediate");
  auto ImmSigned = SignExtend64<4>(Imm);
  Inst.addOperand(MCOperand::createImm(ImmSigned * 16));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeImm8Operand(MCInst &Inst, uint64_t Imm,
                                               int64_t Address,
                                               const void *Decoder) {
  assert(isUInt<8>(Imm) && "Invalid immediate");
  Inst.addOperand(MCOperand::createImm(SignExtend64<8>(Imm)));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeOffset_256_2Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder) {
  assert(isInt<16>(Imm) && "Invalid immediate");
  auto ImmSigned = SignExtend64<8>(Imm);
  Inst.addOperand(MCOperand::createImm(ImmSigned * 2));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeOffset_256_4Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder) {
  assert(isInt<32>(Imm) && "Invalid immediate");
  auto ImmSigned = SignExtend64<8>(Imm);
  Inst.addOperand(MCOperand::createImm(ImmSigned * 4));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeOffset_256_32Operand(MCInst &Inst,
                                                        int64_t Imm,
                                                        int64_t Address,
                                                        const void *Decoder) {
  assert(isUInt<8>(Imm) && "Invalid immediate");
  Inst.addOperand(MCOperand::createImm(SignExtend64<8>(Imm) * 32));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeUImm13_Step4Operand(MCInst &Inst,
                                                       uint64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder) {
  assert(isUInt<13>(Imm) && "Invalid immediate");
  // The encoded field holds the loop offset / 2; recover the byte offset.
  Inst.addOperand(MCOperand::createImm(Imm * 2));
  return MCDisassembler::Success;
}

MCDisassembler::DecodeStatus decodeUImm10_Step4Operand(MCInst &Inst,
                                                       uint64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder) {
  assert(isUInt<10>(Imm) && "Invalid immediate");
  // The encoded field holds the loop offset / 2; recover the byte offset.
  Inst.addOperand(MCOperand::createImm(Imm * 2));
  return MCDisassembler::Success;
}

} // end namespace RISCV
} // end namespace llvm
