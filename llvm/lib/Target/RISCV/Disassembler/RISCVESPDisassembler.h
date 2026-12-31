//===-- RISCVESPDisassembler.h - ESP32P4 disassembly helpers -----*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Decoders for ESP instructions whose operand is a fixed side-effect register
// (SAR, SAR_BYTES, PERF, FFT bit width, UA_STATE, QACC/XACC halves) or a
// scaled offset. Those operands carry no encoding bits or an 8-bit field, so
// the generated disassembler needs an explicit DecoderMethod; each decoder
// here inserts the class's only register or sign-extends the field.
//
// RISCVGenDisassemblerTables.inc (in RISCVDisassembler.cpp) calls these, so
// the generic translation unit includes this header. The bodies live in
// RISCVESPDisassembler.cpp to keep ESP decoding out of shared code.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_DISASSEMBLER_RISCVESPDISASSEMBLER_H
#define LLVM_LIB_TARGET_RISCV_DISASSEMBLER_RISCVESPDISASSEMBLER_H

#include "llvm/MC/MCDisassembler/MCDisassembler.h"
#include "llvm/MC/MCInst.h"

namespace llvm {
namespace RISCV {

// Fixed side-effect registers: the operand has no encoding bits, so TableGen
// would drop it and the printer's operand indices would shift. Each decoder
// inserts the only register of its class.
MCDisassembler::DecodeStatus DecodeQACCLLowDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeQACCLHighDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeQACCHLowDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeQACCHHighDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeXACCLowDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeXACCHighDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeSARDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeSARBytesDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodePERFDefault(MCInst &Inst, const void *);
MCDisassembler::DecodeStatus DecodeFFTBitWidthDefault(MCInst &Inst,
                                                      const void *);
MCDisassembler::DecodeStatus DecodeUAStateDefault(MCInst &Inst, const void *);

// Scaled offsets: sign-extend the 8-bit encoded field before applying the
// operand's scale. Used only by RISCVESPOperands.td.
MCDisassembler::DecodeStatus decodeOffset_256_8Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder);
MCDisassembler::DecodeStatus decodeOffset_256_16Operand(MCInst &Inst,
                                                        int64_t Imm,
                                                        int64_t Address,
                                                        const void *Decoder);

MCDisassembler::DecodeStatus decodeSelect_2Operand(MCInst &Inst, uint64_t Imm,
                                                   int64_t Address,
                                                   const void *Decoder);
MCDisassembler::DecodeStatus decodeSelect_4Operand(MCInst &Inst, uint64_t Imm,
                                                   int64_t Address,
                                                   const void *Decoder);
MCDisassembler::DecodeStatus decodeSelect_8Operand(MCInst &Inst, uint64_t Imm,
                                                   int64_t Address,
                                                   const void *Decoder);
MCDisassembler::DecodeStatus decodeSelect_16Operand(MCInst &Inst, uint64_t Imm,
                                                    int64_t Address,
                                                    const void *Decoder);
MCDisassembler::DecodeStatus decodeSelect_32Operand(MCInst &Inst, uint64_t Imm,
                                                    int64_t Address,
                                                    const void *Decoder);
MCDisassembler::DecodeStatus decodeOffset_16_16Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder);
MCDisassembler::DecodeStatus decodeImm8Operand(MCInst &Inst, uint64_t Imm,
                                               int64_t Address,
                                               const void *Decoder);
MCDisassembler::DecodeStatus decodeOffset_256_2Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder);
MCDisassembler::DecodeStatus decodeOffset_256_4Operand(MCInst &Inst,
                                                       int64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder);
MCDisassembler::DecodeStatus decodeOffset_256_32Operand(MCInst &Inst,
                                                        int64_t Imm,
                                                        int64_t Address,
                                                        const void *Decoder);
MCDisassembler::DecodeStatus decodeUImm13_Step4Operand(MCInst &Inst,
                                                       uint64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder);
MCDisassembler::DecodeStatus decodeUImm10_Step4Operand(MCInst &Inst,
                                                       uint64_t Imm,
                                                       int64_t Address,
                                                       const void *Decoder);

} // end namespace RISCV
} // end namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_DISASSEMBLER_RISCVESPDISASSEMBLER_H
