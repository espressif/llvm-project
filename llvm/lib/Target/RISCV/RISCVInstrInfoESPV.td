//===- RISCVInstrInfoESPV.td - RISCV Target Description -*- tablegen -*----===//
//
//                     The LLVM Compiler Infrastructure
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the RISCV ESPV instructions in TableGen format.
//
// These definitions are generated
// This file is generated
//
//===----------------------------------------------------------------------===//

include "RISCVESPOperands.td"
include "RISCVInstrFormatsESP.td"
include "RISCVInstrInfoESPLOOP.td"
include "RISCVInstrInfoESPVNode.td"

// ESP_VCMULAS_S16_QACC_H: Complex multiply-accumulate to QACC_H with explicit passthru
// QACC_H_LOW:$qacc_h_l_in and QACC_H_HIGH:$qacc_h_h_in are phantom operands (not shown in assembly string)
// for data flow tracking. They are explicit operands but hidden in assembly output.
// esp.vcmulas.<s8|s16>.qacc.<h|l> (plain/.ld.ip/.ld.xp). A 2-bit code
// tc = {half(H=1/L=0), size(16=1/8=0)} at {18,17} (plain) or {25,24} (ld
// modes), identical in 2.1 and 2.2. Each defm emits the isCodeGenOnly codegen
// record (phantom H- or L-half accumulator passthru, tied), the assembly-only
// _MC record, and the _2P2 record (no phantoms; sat at {16} plain, {23} ld.ip,
// {19} ld.xp).
defvar VCmulasHOuts = (outs QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h);
defvar VCmulasHIns = (ins QACC_H_LOW:$qacc_h_l_in, QACC_H_HIGH:$qacc_h_h_in);
defvar VCmulasHTies = "$qacc_h_l = $qacc_h_l_in, $qacc_h_h = $qacc_h_h_in";
defvar VCmulasLOuts = (outs QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h);
defvar VCmulasLIns = (ins QACC_L_LOW:$qacc_l_l_in, QACC_L_HIGH:$qacc_l_h_in);
defvar VCmulasLTies = "$qacc_l_l = $qacc_l_l_in, $qacc_l_h = $qacc_l_h_in";

class ESP_VCmulas_Base<bits<2> tc, dag outs, dag ins, string asmstr, bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b1010000;
  let Inst{18} = tc{1};
  let Inst{17} = tc{0};
  let Inst{16} = !if(v22, sat{0}, 1);
  let Inst{15} = 1;
  let Inst{14} = 0;
  let Inst{13} = v22;
  let Inst{12-7} = 0b000000;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

class ESP_VCmulasLdIp_Base<bits<2> tc, dag outs, dag ins, string asmstr,
                           bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<1> sat;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let Constraints = !if(v22, "$rs1r = $rs1", "");
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<4> off1616;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = tc{1};
  let Inst{24} = tc{0};
  let Inst{23} = !if(v22, sat{0}, 1);
  let Inst{22-19} = off1616{3-0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = !if(v22, 0, 1);
  let Inst{13} = 1;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = 1;
  let Inst{8} = !if(v22, 0, 1);
  let Inst{7} = v22;
  let Inst{6} = 0;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-3} = 0b11;
  let Inst{2} = v22;
  let Inst{1-0} = 0b11;
}

class ESP_VCmulasLdXp_Base<bits<2> tc, dag outs, dag ins, string asmstr,
                           bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<1> sat;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let Constraints = !if(v22, "$rs1r = $rs1", "");
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<5> rs2;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = tc{1};
  let Inst{24} = tc{0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = !if(v22, sat{0}, 0);
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = v22;
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12-10} = qu{2-0};
  let Inst{9} = v22;
  let Inst{8} = v22;
  let Inst{7} = v22;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-0} = 0b11111;
}

class ESP_VMulas_3P0<bits<4> opc, string mnemonic>
    : Esp32V3P0Inst<(outs),
                    (ins QR:$qx, QR:$qy, sat:$sat),
                    mnemonic # "\t $qx, $qy$sat", []> {
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b1011000;
  let Inst{18} = opc{3};
  let Inst{17-16} = 0b00;
  let Inst{15} = opc{2};
  let Inst{14-13} = 0b01;
  let Inst{12-11} = opc{1-0};
  let Inst{10} = sat{0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_VCmulas<bits<2> tc, string mnemonic, dag houts, dag hins,
                       string ties> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom half accumulator).
  def "" : ESP_VCmulas_Base<tc, houts, !con(hins, (ins QR:$qx, QR:$qy)),
             mnemonic # "\t $qx, $qy", /*v22=*/0> {
    let isCodeGenOnly = 1;
    let Constraints = ties;
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VCmulas_Base<tc, (outs), (ins QR:$qx, QR:$qy),
              mnemonic # "\t $qx, $qy", /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VCmulas_Base<tc, (outs), (ins QR:$qx, QR:$qy, sat:$sat),
               mnemonic # "\t $qx, $qy$sat", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulas_3P0<{0b01, tc}, mnemonic>;
}

class ESP_VCmulasLdIp_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_16_16:$off1616, QR:$qx, QR:$qy, sat:$sat),
                    mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<4> off1616;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = opc{1-0};
  let Inst{23} = sat{0};
  let Inst{22-20} = 0b010;
  let Inst{19} = off1616{3};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = off1616{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VCmulasLdIp<bits<2> tc, string mnemonic, dag houts, dag hins,
                           string ties> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom half accumulator).
  def "" : ESP_VCmulasLdIp_Base<tc,
             !con((outs QR:$qu, GPRPIE:$rs1r), houts),
             !con(hins, (ins QR:$qx, QR:$qy, GPRPIE:$rs1, offset_16_16:$off1616)),
             mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy", /*v22=*/0> {
    let isCodeGenOnly = 1;
    let Constraints = !strconcat("$rs1r = $rs1, ", ties);
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VCmulasLdIp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
              (ins QR:$qx, QR:$qy, GPRPIE:$rs1, offset_16_16:$off1616),
              mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy", /*v22=*/0> {
    let hasSideEffects = 1;
    let Constraints = "$rs1r = $rs1";
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VCmulasLdIp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
               (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat, offset_16_16:$off1616),
               mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy$sat", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VCmulasLdIp_3P0<tc, mnemonic>;
}

class ESP_VCmulasLdXp_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qx, QR:$qy, sat:$sat),
                    mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = opc{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = sat{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1010111111;
}

multiclass ESP_VCmulasLdXp<bits<2> tc, string mnemonic, dag houts, dag hins,
                           string ties> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom half accumulator).
  def "" : ESP_VCmulasLdXp_Base<tc,
             !con((outs QR:$qu, GPRPIE:$rs1r), houts),
             !con(hins, (ins QR:$qx, QR:$qy, GPRPIE:$rs1, GPRPIE:$rs2)),
             mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy", /*v22=*/0> {
    let isCodeGenOnly = 1;
    let Constraints = !strconcat("$rs1r = $rs1, ", ties);
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VCmulasLdXp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
              (ins QR:$qx, QR:$qy, GPRPIE:$rs1, GPRPIE:$rs2),
              mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy", /*v22=*/0> {
    let hasSideEffects = 1;
    let Constraints = "$rs1r = $rs1";
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VCmulasLdXp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
               (ins GPRPIE:$rs2, QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat),
               mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy$sat", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VCmulasLdXp_3P0<tc, mnemonic>;
}

defm ESP_VCMULAS_S8_QACC_H  : ESP_VCmulas<0b10, "esp.vcmulas.s8.qacc.h",  VCmulasHOuts, VCmulasHIns, "">;
defm ESP_VCMULAS_S8_QACC_L  : ESP_VCmulas<0b00, "esp.vcmulas.s8.qacc.l",  VCmulasLOuts, VCmulasLIns, "">;
defm ESP_VCMULAS_S16_QACC_H : ESP_VCmulas<0b11, "esp.vcmulas.s16.qacc.h", VCmulasHOuts, VCmulasHIns, VCmulasHTies>;
defm ESP_VCMULAS_S16_QACC_L : ESP_VCmulas<0b01, "esp.vcmulas.s16.qacc.l", VCmulasLOuts, VCmulasLIns, VCmulasLTies>;

defm ESP_VCMULAS_S8_QACC_H_LD_IP  : ESP_VCmulasLdIp<0b10, "esp.vcmulas.s8.qacc.h.ld.ip",  VCmulasHOuts, VCmulasHIns, VCmulasHTies>;
defm ESP_VCMULAS_S8_QACC_L_LD_IP  : ESP_VCmulasLdIp<0b00, "esp.vcmulas.s8.qacc.l.ld.ip",  VCmulasLOuts, VCmulasLIns, VCmulasLTies>;
defm ESP_VCMULAS_S16_QACC_H_LD_IP : ESP_VCmulasLdIp<0b11, "esp.vcmulas.s16.qacc.h.ld.ip", VCmulasHOuts, VCmulasHIns, VCmulasHTies>;
defm ESP_VCMULAS_S16_QACC_L_LD_IP : ESP_VCmulasLdIp<0b01, "esp.vcmulas.s16.qacc.l.ld.ip", VCmulasLOuts, VCmulasLIns, VCmulasLTies>;

defm ESP_VCMULAS_S8_QACC_H_LD_XP  : ESP_VCmulasLdXp<0b10, "esp.vcmulas.s8.qacc.h.ld.xp",  VCmulasHOuts, VCmulasHIns, VCmulasHTies>;
defm ESP_VCMULAS_S8_QACC_L_LD_XP  : ESP_VCmulasLdXp<0b00, "esp.vcmulas.s8.qacc.l.ld.xp",  VCmulasLOuts, VCmulasLIns, VCmulasLTies>;
defm ESP_VCMULAS_S16_QACC_H_LD_XP : ESP_VCmulasLdXp<0b11, "esp.vcmulas.s16.qacc.h.ld.xp", VCmulasHOuts, VCmulasHIns, VCmulasHTies>;
defm ESP_VCMULAS_S16_QACC_L_LD_XP : ESP_VCmulasLdXp<0b01, "esp.vcmulas.s16.qacc.l.ld.xp", VCmulasLOuts, VCmulasLIns, VCmulasLTies>;


// esp.vmulas.<type>.<qacc|xacc> (plain accumulate forms; ld/st variants stay
// per-instruction below for now). One 3-bit code tc = {acc(Q=1/X=0),
// size(16=1/8=0), sign(S=1/U=0)} at {18,17,16}, identical in 2.1 and 2.2.
// Each defm emits three records:
//  - the codegen form with phantom accumulator passthru operands (not shown in
//    assembly; QACC uses the four QACC_*_LOW/HIGH halves untied, XACC uses
//    XACC_LOW/HIGH tied) for data-flow tracking, isCodeGenOnly;
//  - the assembly-only _MC form without phantoms (hasSideEffects);
//  - the 2.2 _2P2 form, which drops the phantoms and adds the sat operand at
//    {15} with a different fixed-bit tail.
class ESP_VMulasAcc_Base<bits<3> tc, string asmstr, dag outs, dag ins,
                         bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22} = !if(v22, 0, 1);
  let Inst{21} = v22;
  let Inst{20-19} = 0b00;
  let Inst{18} = tc{2};
  let Inst{17} = tc{1};
  let Inst{16} = tc{0};
  let Inst{15} = !if(v22, sat{0}, 0);
  let Inst{14} = 0;
  let Inst{13} = v22;
  let Inst{12-7} = 0b000000;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

multiclass ESP_VMulasQacc<bits<3> tc, string mnemonic> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom accumulator).
  def "" : ESP_VMulasAcc_Base<tc, mnemonic # "\t $qx, $qy",
             (outs QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h,
                   QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h),
             (ins QACC_L_LOW:$qacc_l_l_in, QACC_L_HIGH:$qacc_l_h_in,
                  QACC_H_LOW:$qacc_h_l_in, QACC_H_HIGH:$qacc_h_h_in,
                  QR:$qx, QR:$qy), /*v22=*/0> {
    let isCodeGenOnly = 1;
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VMulasAcc_Base<tc, mnemonic # "\t $qx, $qy",
              (outs), (ins QR:$qx, QR:$qy), /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VMulasAcc_Base<tc, mnemonic # "\t $qx, $qy$sat",
               (outs), (ins QR:$qx, QR:$qy, sat:$sat), /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulas_3P0<{0b10, tc{1-0}}, mnemonic>;
}

multiclass ESP_VMulasXacc<bits<3> tc, string mnemonic> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom accumulator).
  def "" : ESP_VMulasAcc_Base<tc, mnemonic # "\t $qx, $qy",
             (outs XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out),
             (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in,
                  QR:$qx, QR:$qy), /*v22=*/0> {
    let isCodeGenOnly = 1;
    let Constraints = "$xacc_low_out = $xacc_low_in, $xacc_high_out = $xacc_high_in";
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VMulasAcc_Base<tc, mnemonic # "\t $qx, $qy",
              (outs), (ins QR:$qx, QR:$qy), /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VMulasAcc_Base<tc, mnemonic # "\t $qx, $qy$sat",
               (outs), (ins QR:$qx, QR:$qy, sat:$sat), /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulas_3P0<{0b00, tc{1-0}}, mnemonic>;
}

defm ESP_VMULAS_S8_QACC  : ESP_VMulasQacc<0b101, "esp.vmulas.s8.qacc">;
defm ESP_VMULAS_S16_QACC : ESP_VMulasQacc<0b111, "esp.vmulas.s16.qacc">;
defm ESP_VMULAS_U8_QACC  : ESP_VMulasQacc<0b100, "esp.vmulas.u8.qacc">;
defm ESP_VMULAS_U16_QACC : ESP_VMulasQacc<0b110, "esp.vmulas.u16.qacc">;
defm ESP_VMULAS_S8_XACC  : ESP_VMulasXacc<0b001, "esp.vmulas.s8.xacc">;
defm ESP_VMULAS_S16_XACC : ESP_VMulasXacc<0b011, "esp.vmulas.s16.xacc">;
defm ESP_VMULAS_U8_XACC  : ESP_VMulasXacc<0b000, "esp.vmulas.u8.xacc">;
defm ESP_VMULAS_U16_XACC : ESP_VMulasXacc<0b010, "esp.vmulas.u16.xacc">;


// esp.vmulas memory forms (.ld.ip/.st.ip/.ld.xp/.st.xp/.ldbc.incp). The same
// 3-bit code tc = {acc,size,sign} as the plain forms, at mode-specific
// positions: {25,23,22} for .ip, {25,19,9} for .xp; ldbc.incp (QACC only)
// uses a 2-bit {size,sign} at {22,21} (2.1) / {23,22} (2.2). Within a mode,
// ST equals LD except {24}. Each defm emits the isCodeGenOnly codegen record
// (phantom accumulator passthru, tied), the assembly-only _MC record, and the
// _2P2 record (no phantoms, sat operand; .ip re-splits off1616 to make room
// for sat at {21}, .xp puts sat at {8}, ldbc at {21}).
defvar VMulasQaccOuts = (outs QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h,
                              QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h);
defvar VMulasQaccIns = (ins QACC_L_LOW:$qacc_l_l_in, QACC_L_HIGH:$qacc_l_h_in,
                            QACC_H_LOW:$qacc_h_l_in, QACC_H_HIGH:$qacc_h_h_in);
defvar VMulasQaccTies = ", $qacc_l_l = $qacc_l_l_in, $qacc_l_h = $qacc_l_h_in, $qacc_h_l = $qacc_h_l_in, $qacc_h_h = $qacc_h_h_in";
defvar VMulasXaccOuts = (outs XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out);
defvar VMulasXaccIns = (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in);
defvar VMulasXaccTies = ", $xacc_low_out = $xacc_low_in, $xacc_high_out = $xacc_high_in";
// The hand-written 2.1 ST records used different operand orders for QACC vs
// XACC; preserved verbatim so MI operand indices stay stable.
defvar VMulasStIpInsQ = (ins QR:$qu, QR:$qx, QR:$qy, GPRPIE:$rs1, offset_16_16:$off1616);
defvar VMulasStIpInsX = (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, offset_16_16:$off1616);
defvar VMulasStXpInsQ = (ins QR:$qu, QR:$qx, QR:$qy, GPRPIE:$rs1, GPRPIE:$rs2);
defvar VMulasStXpInsX = (ins GPRPIE:$rs2, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1);

class ESP_VMulasIp_21_Base<bits<3> tc, bit st, dag outs, dag ins, string asmstr>
    : EspVInst<outs, ins, asmstr, []> {
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<4> off1616;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = 0;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = tc{2};
  let Inst{24} = st;
  let Inst{23} = tc{1};
  let Inst{22} = tc{0};
  let Inst{21-19} = off1616{3-1};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off1616{0};
  let Inst{8-0} = 0b010111011;
}

class ESP_VMulasIp_22_Base<bits<3> tc, bit st, dag outs, dag ins, string asmstr>
    : Esp32V2P2Inst<outs, ins, asmstr, []> {
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<4> off1616;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = tc{2};
  let Inst{24} = st;
  let Inst{23} = tc{1};
  let Inst{22} = tc{0};
  let Inst{21} = sat{0};
  let Inst{20-19} = off1616{3-2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = off1616{1-0};
  let Inst{7-0} = 0b00011111;
}

class ESP_VMulasXp_Base<bits<3> tc, bit st, dag outs, dag ins, string asmstr,
                        bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<5> rs2;
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<3> qu;
  bits<5> rs1r;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let hasSideEffects = v22;
  let Constraints = !if(v22, "$rs1r = $rs1", "");
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = tc{2};
  let Inst{24} = st;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = tc{1};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = tc{0};
  let Inst{8} = !if(v22, sat{0}, 0);
  let Inst{7} = !if(v22, 0, 1);
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-0} = 0b11111;
}

class ESP_VMulasLdbcIncp_Base<bits<2> tc, dag outs, dag ins, string asmstr,
                              bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<3> qu;
  bits<5> rs1r;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = v22;
  let Constraints = !if(v22, "$rs1r = $rs1", "");
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b00;
  let Inst{23} = !if(v22, tc{1}, 0);
  let Inst{22} = !if(v22, tc{0}, tc{1});
  let Inst{21} = !if(v22, sat{0}, tc{0});
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = 0;
  let Inst{8} = !if(v22, 0, 1);
  let Inst{7} = 1;
  let Inst{6} = 0;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-3} = 0b11;
  let Inst{2} = v22;
  let Inst{1-0} = 0b11;
}

class ESP_VMulasLdStIp_3P0<bits<3> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, offset_16_16:$off1616, QR:$qx, QR:$qy, sat:$sat)),
                    mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<4> off1616;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = opc{2};
  let Inst{24} = st;
  let Inst{23-22} = opc{1-0};
  let Inst{21} = sat{0};
  let Inst{20} = off1616{3};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = off1616{2-0};
  let Inst{6-0} = 0b0011111;
}

multiclass ESP_VMulasLdIp<bits<3> tc, string mnemonic, dag aouts, dag ains,
                          string ties> {
  def "" : ESP_VMulasIp_21_Base<tc, 0,
             !con((outs QR:$qu, GPRPIE:$rs1r), aouts),
             !con(ains, (ins QR:$qx, QR:$qy, GPRPIE:$rs1, offset_16_16:$off1616)),
             mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy"> {
    let isCodeGenOnly = 1;
    let mayLoad = 1;
    let mayStore = 0;
    let Constraints = !strconcat("$rs1r = $rs1", ties);
  }
  def _MC : ESP_VMulasIp_21_Base<tc, 0, (outs QR:$qu, GPRPIE:$rs1r),
              (ins QR:$qx, QR:$qy, GPRPIE:$rs1, offset_16_16:$off1616),
              mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy"> {
    let hasSideEffects = 1;
    let mayLoad = 1;
    let mayStore = 0;
    let Constraints = "$rs1r = $rs1";
  }
  def _2P2 : ESP_VMulasIp_22_Base<tc, 0, (outs QR:$qu, GPRPIE:$rs1r),
               (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat, offset_16_16:$off1616),
               mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy$sat"> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulasLdStIp_3P0<tc, /*st=*/0, mnemonic>;
}

multiclass ESP_VMulasStIp<bits<3> tc, string mnemonic, dag aouts, dag ains,
                          string ties, dag coreins> {
  def "" : ESP_VMulasIp_21_Base<tc, 1,
             !con((outs GPRPIE:$rs1r), aouts),
             !con(ains, coreins),
             mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy"> {
    let isCodeGenOnly = 1;
    let mayLoad = 0;
    let mayStore = 1;
    let Constraints = !strconcat("$rs1r = $rs1", ties);
  }
  def _MC : ESP_VMulasIp_21_Base<tc, 1, (outs GPRPIE:$rs1r),
              coreins,
              mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy"> {
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 1;
    let Constraints = "$rs1r = $rs1";
  }
  def _2P2 : ESP_VMulasIp_22_Base<tc, 1, (outs GPRPIE:$rs1r),
               (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, sat:$sat, offset_16_16:$off1616),
               mnemonic # "\t $qu, $rs1, $off1616, $qx, $qy$sat"> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulasLdStIp_3P0<tc, /*st=*/1, mnemonic>;
}

class ESP_VMulasLdStXp_3P0<bits<3> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qx, QR:$qy, sat:$sat)),
                    mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = opc{2};
  let Inst{24} = st;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 1;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = opc{1-0};
  let Inst{7} = sat{0};
  let Inst{6-0} = 0b0011111;
}

multiclass ESP_VMulasLdXp<bits<3> tc, string mnemonic, dag aouts, dag ains,
                          string ties> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom accumulator).
  def "" : ESP_VMulasXp_Base<tc, 0,
             !con((outs QR:$qu, GPRPIE:$rs1r), aouts),
             !con(ains, (ins GPRPIE:$rs2, QR:$qx, QR:$qy, GPRPIE:$rs1)),
             mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy", /*v22=*/0> {
    let isCodeGenOnly = 1;
    let mayLoad = 1;
    let mayStore = 0;
    let Constraints = !strconcat("$rs1r = $rs1", ties);
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VMulasXp_Base<tc, 0, (outs QR:$qu, GPRPIE:$rs1r),
              (ins GPRPIE:$rs2, QR:$qx, QR:$qy, GPRPIE:$rs1),
              mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy", /*v22=*/0> {
    let hasSideEffects = 1;
    let mayLoad = 1;
    let mayStore = 0;
    let Constraints = "$rs1r = $rs1";
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VMulasXp_Base<tc, 0, (outs QR:$qu, GPRPIE:$rs1r),
               (ins GPRPIE:$rs2, QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat),
               mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy$sat", /*v22=*/1> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulasLdStXp_3P0<tc, /*st=*/0, mnemonic>;
}

multiclass ESP_VMulasStXp<bits<3> tc, string mnemonic, dag aouts, dag ains,
                          string ties, dag coreins> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom accumulator).
  def "" : ESP_VMulasXp_Base<tc, 1,
             !con((outs GPRPIE:$rs1r), aouts),
             !con(ains, coreins),
             mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy", /*v22=*/0> {
    let isCodeGenOnly = 1;
    let mayLoad = 0;
    let mayStore = 1;
    let Constraints = !strconcat("$rs1r = $rs1", ties);
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VMulasXp_Base<tc, 1, (outs GPRPIE:$rs1r),
              coreins,
              mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy", /*v22=*/0> {
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 1;
    let Constraints = "$rs1r = $rs1";
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VMulasXp_Base<tc, 1, (outs GPRPIE:$rs1r),
               (ins GPRPIE:$rs2, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, sat:$sat),
               mnemonic # "\t $qu, $rs1, $rs2, $qx, $qy$sat", /*v22=*/1> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulasLdStXp_3P0<tc, /*st=*/1, mnemonic>;
}

class ESP_VMulasLdbcIncp_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, QR:$qx, QR:$qy, sat:$sat),
                    mnemonic # "\t $qu, $rs1, $qx, $qy$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = opc{1-0};
  let Inst{23-20} = 0b0010;
  let Inst{19} = sat{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_VMulasLdbcIncp<bits<2> tc, string mnemonic, string ties> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom accumulator).
  def "" : ESP_VMulasLdbcIncp_Base<tc,
             !con((outs QR:$qu, GPRPIE:$rs1r), VMulasQaccOuts),
             !con(VMulasQaccIns, (ins QR:$qx, QR:$qy, GPRPIE:$rs1)),
             mnemonic # "\t $qu, $rs1, $qx, $qy", /*v22=*/0> {
    let isCodeGenOnly = 1;
    let Constraints = !strconcat("$rs1r = $rs1", ties);
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VMulasLdbcIncp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
              (ins QR:$qx, QR:$qy, GPRPIE:$rs1),
              mnemonic # "\t $qu, $rs1, $qx, $qy", /*v22=*/0> {
    let hasSideEffects = 1;
    let Constraints = "$rs1r = $rs1";
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand; type code moved up one bit).
  def _2P2 : ESP_VMulasLdbcIncp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
               (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat),
               mnemonic # "\t $qu, $rs1, $qx, $qy$sat", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulasLdbcIncp_3P0<tc, mnemonic>;
}

defm ESP_VMULAS_S8_QACC_LD_IP  : ESP_VMulasLdIp<0b101, "esp.vmulas.s8.qacc.ld.ip",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_S16_QACC_LD_IP : ESP_VMulasLdIp<0b111, "esp.vmulas.s16.qacc.ld.ip", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_U8_QACC_LD_IP  : ESP_VMulasLdIp<0b100, "esp.vmulas.u8.qacc.ld.ip",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_U16_QACC_LD_IP : ESP_VMulasLdIp<0b110, "esp.vmulas.u16.qacc.ld.ip", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_S8_XACC_LD_IP  : ESP_VMulasLdIp<0b001, "esp.vmulas.s8.xacc.ld.ip",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;
defm ESP_VMULAS_S16_XACC_LD_IP : ESP_VMulasLdIp<0b011, "esp.vmulas.s16.xacc.ld.ip", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;
defm ESP_VMULAS_U8_XACC_LD_IP  : ESP_VMulasLdIp<0b000, "esp.vmulas.u8.xacc.ld.ip",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;
defm ESP_VMULAS_U16_XACC_LD_IP : ESP_VMulasLdIp<0b010, "esp.vmulas.u16.xacc.ld.ip", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;

defm ESP_VMULAS_S8_QACC_ST_IP : ESP_VMulasStIp<0b101, "esp.vmulas.s8.qacc.st.ip",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStIpInsQ>;
defm ESP_VMULAS_S16_QACC_ST_IP : ESP_VMulasStIp<0b111, "esp.vmulas.s16.qacc.st.ip", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStIpInsQ>;
defm ESP_VMULAS_U8_QACC_ST_IP : ESP_VMulasStIp<0b100, "esp.vmulas.u8.qacc.st.ip",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStIpInsQ>;
defm ESP_VMULAS_U16_QACC_ST_IP : ESP_VMulasStIp<0b110, "esp.vmulas.u16.qacc.st.ip", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStIpInsQ>;
defm ESP_VMULAS_S8_XACC_ST_IP : ESP_VMulasStIp<0b001, "esp.vmulas.s8.xacc.st.ip",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStIpInsX>;
defm ESP_VMULAS_S16_XACC_ST_IP : ESP_VMulasStIp<0b011, "esp.vmulas.s16.xacc.st.ip", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStIpInsX>;
defm ESP_VMULAS_U8_XACC_ST_IP : ESP_VMulasStIp<0b000, "esp.vmulas.u8.xacc.st.ip",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStIpInsX>;
defm ESP_VMULAS_U16_XACC_ST_IP : ESP_VMulasStIp<0b010, "esp.vmulas.u16.xacc.st.ip", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStIpInsX>;

defm ESP_VMULAS_S8_QACC_LD_XP  : ESP_VMulasLdXp<0b101, "esp.vmulas.s8.qacc.ld.xp",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_S16_QACC_LD_XP : ESP_VMulasLdXp<0b111, "esp.vmulas.s16.qacc.ld.xp", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_U8_QACC_LD_XP  : ESP_VMulasLdXp<0b100, "esp.vmulas.u8.qacc.ld.xp",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_U16_QACC_LD_XP : ESP_VMulasLdXp<0b110, "esp.vmulas.u16.qacc.ld.xp", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies>;
defm ESP_VMULAS_S8_XACC_LD_XP  : ESP_VMulasLdXp<0b001, "esp.vmulas.s8.xacc.ld.xp",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;
defm ESP_VMULAS_S16_XACC_LD_XP : ESP_VMulasLdXp<0b011, "esp.vmulas.s16.xacc.ld.xp", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;
defm ESP_VMULAS_U8_XACC_LD_XP  : ESP_VMulasLdXp<0b000, "esp.vmulas.u8.xacc.ld.xp",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;
defm ESP_VMULAS_U16_XACC_LD_XP : ESP_VMulasLdXp<0b010, "esp.vmulas.u16.xacc.ld.xp", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies>;

defm ESP_VMULAS_S8_QACC_ST_XP : ESP_VMulasStXp<0b101, "esp.vmulas.s8.qacc.st.xp",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStXpInsQ>;
defm ESP_VMULAS_S16_QACC_ST_XP : ESP_VMulasStXp<0b111, "esp.vmulas.s16.qacc.st.xp", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStXpInsQ>;
defm ESP_VMULAS_U8_QACC_ST_XP : ESP_VMulasStXp<0b100, "esp.vmulas.u8.qacc.st.xp",  VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStXpInsQ>;
defm ESP_VMULAS_U16_QACC_ST_XP : ESP_VMulasStXp<0b110, "esp.vmulas.u16.qacc.st.xp", VMulasQaccOuts, VMulasQaccIns, VMulasQaccTies, VMulasStXpInsQ>;
defm ESP_VMULAS_S8_XACC_ST_XP : ESP_VMulasStXp<0b001, "esp.vmulas.s8.xacc.st.xp",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStXpInsX>;
defm ESP_VMULAS_S16_XACC_ST_XP : ESP_VMulasStXp<0b011, "esp.vmulas.s16.xacc.st.xp", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStXpInsX>;
defm ESP_VMULAS_U8_XACC_ST_XP : ESP_VMulasStXp<0b000, "esp.vmulas.u8.xacc.st.xp",  VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStXpInsX>;
defm ESP_VMULAS_U16_XACC_ST_XP : ESP_VMulasStXp<0b010, "esp.vmulas.u16.xacc.st.xp", VMulasXaccOuts, VMulasXaccIns, VMulasXaccTies, VMulasStXpInsX>;

defm ESP_VMULAS_S8_QACC_LDBC_INCP : ESP_VMulasLdbcIncp<0b01, "esp.vmulas.s8.qacc.ldbc.incp", VMulasQaccTies>;
defm ESP_VMULAS_S16_QACC_LDBC_INCP : ESP_VMulasLdbcIncp<0b11, "esp.vmulas.s16.qacc.ldbc.incp", VMulasQaccTies>;
defm ESP_VMULAS_U8_QACC_LDBC_INCP : ESP_VMulasLdbcIncp<0b00, "esp.vmulas.u8.qacc.ldbc.incp", "">;
defm ESP_VMULAS_U16_QACC_LDBC_INCP : ESP_VMulasLdbcIncp<0b10, "esp.vmulas.u16.qacc.ldbc.incp", VMulasQaccTies>;


// esp.vsmulas.<type>.qacc (plain and .ld.incp). A 2-bit code
// tc = {size(16=1/8=0), sign(S=1/U=0)} at {22,21} (plain) or {25,24}
// (ld.incp), identical in 2.1 and 2.2. Each defm emits the isCodeGenOnly
// codegen record (phantom QACC halves, untied), the assembly-only _MC record,
// and the _2P2 record (sat at {20} plain, {23} ld.incp).
class ESP_VSmulas_Base<bits<2> tc, dag outs, dag ins, string asmstr, bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  bits<4> sel16;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22} = tc{1};
  let Inst{21} = tc{0};
  let Inst{20} = !if(v22, sat{0}, 1);
  let Inst{19} = 0;
  let Inst{18-15} = sel16{3-0};
  let Inst{14} = 0;
  let Inst{13} = v22;
  let Inst{12-11} = 0b00;
  let Inst{10} = v22;
  let Inst{9-7} = 0b000;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

class ESP_VSmulasLdIncp_Base<bits<2> tc, dag outs, dag ins, string asmstr,
                             bit v22>
    : EspBase<outs, ins, asmstr, [], !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<1> sat;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let Constraints = !if(v22, "$rs1r = $rs1", "");
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<4> sel16;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = tc{1};
  let Inst{24} = tc{0};
  let Inst{23} = !if(v22, sat{0}, 1);
  let Inst{22-19} = sel16{3-0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = 0b111;
  let Inst{6} = 0;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-3} = 0b11;
  let Inst{2} = v22;
  let Inst{1-0} = 0b11;
}

class ESP_VSmulas_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs),
                    (ins QR:$qx, QR:$qy, select_16:$sel16, sat:$sat),
                    mnemonic # "\t $qx, $qy, $sel16$sat", []> {
  bits<3> qx;
  bits<3> qy;
  bits<4> sel16;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0111000;
  let Inst{18-17} = opc{1-0};
  let Inst{16} = sat{0};
  let Inst{15} = sel16{3};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = sel16{2-0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_VSmulasQacc<bits<2> tc, string mnemonic> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom QACC).
  def "" : ESP_VSmulas_Base<tc, VMulasQaccOuts,
             !con(VMulasQaccIns, (ins QR:$qx, QR:$qy, select_16:$sel16)),
             mnemonic # "\t $qx, $qy, $sel16", /*v22=*/0> {
    let isCodeGenOnly = 1;
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VSmulas_Base<tc, (outs),
              (ins QR:$qx, QR:$qy, select_16:$sel16),
              mnemonic # "\t $qx, $qy, $sel16", /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VSmulas_Base<tc, (outs),
               (ins QR:$qx, QR:$qy, sat:$sat, select_16:$sel16),
               mnemonic # "\t $qx, $qy, $sel16$sat", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VSmulas_3P0<tc, mnemonic>;
}

class ESP_VSmulasLdIncp_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, QR:$qx, QR:$qy, select_16:$sel16, sat:$sat),
                    mnemonic # "\t $qu, $rs1, $qx, $qy, $sel16$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qx;
  bits<3> qy;
  bits<4> sel16;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = opc{1-0};
  let Inst{23} = sat{0};
  let Inst{22-20} = 0b110;
  let Inst{19} = sel16{3};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = sel16{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VSmulasQaccLdIncp<bits<2> tc, string mnemonic, string ties = ""> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom QACC).
  def "" : ESP_VSmulasLdIncp_Base<tc,
             !con((outs QR:$qu, GPRPIE:$rs1r), VMulasQaccOuts),
             !con(VMulasQaccIns, (ins QR:$qx, QR:$qy, GPRPIE:$rs1, select_16:$sel16)),
             mnemonic # "\t $qu, $rs1, $qx, $qy, $sel16", /*v22=*/0> {
    let isCodeGenOnly = 1;
    let Constraints = !strconcat("$rs1r = $rs1", ties);
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_VSmulasLdIncp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
              (ins QR:$qx, QR:$qy, GPRPIE:$rs1, select_16:$sel16),
              mnemonic # "\t $qu, $rs1, $qx, $qy, $sel16", /*v22=*/0> {
    let hasSideEffects = 1;
    let Constraints = "$rs1r = $rs1";
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand).
  def _2P2 : ESP_VSmulasLdIncp_Base<tc, (outs QR:$qu, GPRPIE:$rs1r),
               (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat, select_16:$sel16),
               mnemonic # "\t $qu, $rs1, $qx, $qy, $sel16$sat", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VSmulasLdIncp_3P0<tc, mnemonic>;
}

defm ESP_VSMULAS_S8_QACC  : ESP_VSmulasQacc<0b01, "esp.vsmulas.s8.qacc">;
defm ESP_VSMULAS_S16_QACC : ESP_VSmulasQacc<0b11, "esp.vsmulas.s16.qacc">;
defm ESP_VSMULAS_U8_QACC  : ESP_VSmulasQacc<0b00, "esp.vsmulas.u8.qacc">;
defm ESP_VSMULAS_U16_QACC : ESP_VSmulasQacc<0b10, "esp.vsmulas.u16.qacc">;

defm ESP_VSMULAS_S8_QACC_LD_INCP  : ESP_VSmulasQaccLdIncp<0b01, "esp.vsmulas.s8.qacc.ld.incp">;
defm ESP_VSMULAS_S16_QACC_LD_INCP : ESP_VSmulasQaccLdIncp<0b11, "esp.vsmulas.s16.qacc.ld.incp">;
defm ESP_VSMULAS_U8_QACC_LD_INCP  : ESP_VSmulasQaccLdIncp<0b00, "esp.vsmulas.u8.qacc.ld.incp">;
defm ESP_VSMULAS_U16_QACC_LD_INCP : ESP_VSmulasQaccLdIncp<0b10, "esp.vsmulas.u16.qacc.ld.incp", VMulasQaccTies>;


// esp.cmul.<type> complex multiply (plain/.ld.incp/.st.incp). A 2-bit code
// tc = {size(16=1/8=0), sign(S=1/U=0)}: 2.1 puts it at {18,17} (plain) or
// {23,22} (mem); 2.2 splits it to {23,18} (plain) or uses {24,23} (mem).
// ST equals LD except {25}. 2.1 threads accumulator state explicitly (tied
// $qz_in plus SAR as an explicit input); 2.2 drops both and adds sat + rm.
class ESP_Cmul_Base<bits<2> tc, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qz),
              !if(v22, (ins QR:$qx, QR:$qy, sat:$sat, select_4:$sel4, rm:$rm),
                       (ins QR:$qz_in, QR:$qx, QR:$qy, select_4:$sel4,
                            SARReg:$sar_in)),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  bits<2> sel4;
  bits<3> rm;
  bits<3> qz;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Constraints = !if(v22, "", "$qz = $qz_in");
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = v22;
  let Inst{24} = v22;
  let Inst{23} = !if(v22, tc{1}, 0);
  let Inst{22-19} = 0b0000;
  let Inst{18} = !if(v22, tc{0}, tc{1});
  let Inst{17} = !if(v22, sat{0}, tc{0});
  let Inst{16-15} = sel4{1-0};
  let Inst{14} = 0;
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12} = !if(v22, rm{2}, 0);
  let Inst{11} = !if(v22, rm{1}, 0);
  let Inst{10} = !if(v22, rm{0}, 1);
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011111;
}

class ESP_CmulMem_Base<bits<2> tc, bit st, dag outs, dag ins, string asmstr,
                       list<dag> pat, bit v22>
    : EspBase<outs, ins, asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<2> sel4;
  bits<3> rm;
  bits<3> qz;
  bits<3> qu;
  bits<5> rs1r;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let hasSideEffects = v22;
  let Constraints = !if(v22, "$rs1r = $rs1",
                        !interleave(["$rs1r = $rs1", "$qz = $qz_in"], ","));
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = st;
  let Inst{24} = !if(v22, tc{1}, 0);
  let Inst{23} = !if(v22, tc{0}, tc{1});
  let Inst{22} = !if(v22, sat{0}, tc{0});
  let Inst{21-20} = sel4{1-0};
  let Inst{19} = !if(v22, rm{2}, 0);
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = !if(v22, rm{1}, 1);
  let Inst{13} = !if(v22, rm{0}, 0);
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6} = v22;
  let Inst{5-3} = 0b111;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

// The signed forms select through the unified intrinsics, which also carry the
// 2.2 sat/rm operands (pinned to 0 and 7 on 2.1); uni = 1 picks that shape, and
// op22 is the 2.2 node. The unsigned forms keep their _m intrinsic/node and
// have no 2.2 pattern.
class ESP_Cmul_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, QR:$qy, select_4:$sel4, sat:$sat, rm:$rm),
                    mnemonic # "\t $qz, $qx, $qy, $sel4$sat$rm", []> {
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  bits<2> sel4;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0101100;
  let Inst{18} = opc;
  let Inst{17} = sat{0};
  let Inst{16-15} = sel4{1-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = rm{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_CmulP<bits<2> tc, string mnemonic, SDPatternOperator op,
                     bit uni = 0, SDPatternOperator op22 = null_frag> {
  // v22 = 0: ESPV 2.1 encoding (tied $qz_in + SAR, patterned).
  def "" : ESP_Cmul_Base<tc, mnemonic # "\t $qz, $qx, $qy, $sel4",
             !if(uni,
                 [(set QR:$qz, (op QR:$qz_in, QR:$qx, QR:$qy, timm:$sel4,
                                   (i32 0), (i32 7), SARReg:$sar_in))],
                 [(set QR:$qz, (op QR:$qz_in, QR:$qx, QR:$qy, timm:$sel4,
                                   SARReg:$sar_in))]), /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (sat + rm; no accumulator state).
  def _2P2 : ESP_Cmul_Base<tc, mnemonic # "\t $qz, $qx, $qy, $sel4$sat$rm",
               [(set QR:$qz, (op22 QR:$qx, QR:$qy, timm:$sel4, timm:$sat,
                                   timm:$rm))], /*v22=*/1>;
  // ESPV 3.0 encoding (signed forms only).
  if uni then def _3P0 : ESP_Cmul_3P0<tc{1}, mnemonic>;
}

class ESP_CmulLdStIncp_3P0<bit opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qz)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, QR:$qy, select_4:$sel4, sat:$sat, rm:$rm)),
                    mnemonic # "\t $qu, $rs1, $qz, $qx, $qy, $sel4$sat$rm", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  bits<2> sel4;
  bits<1> sat;
  bits<3> rm;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = st;
  let Inst{24} = opc;
  let Inst{23} = sat{0};
  let Inst{22-21} = sel4{1-0};
  let Inst{20-19} = rm{2-1};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = rm{0};
  let Inst{13} = 0;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011011;
}

multiclass ESP_CmulLdIncp<bits<2> tc, string mnemonic, SDPatternOperator op,
                          bit uni = 0, SDPatternOperator op22 = null_frag> {
  // v22 = 0: ESPV 2.1 encoding (tied $qz_in + SAR, patterned).
  def "" : ESP_CmulMem_Base<tc, 0,
             (outs QR:$qz, QR:$qu, GPRPIE:$rs1r),
             (ins QR:$qz_in, QR:$qx, QR:$qy, GPRPIE:$rs1, select_4:$sel4, SARReg:$sar_in),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy, $sel4",
             !if(uni,
                 [(set QR:$qz, QR:$qu, GPRPIE:$rs1r,
                    (op QR:$qz_in, QR:$qx, QR:$qy, GPRPIE:$rs1, timm:$sel4,
                        (i32 0), (i32 7), SARReg:$sar_in))],
                 [(set QR:$qz, QR:$qu, GPRPIE:$rs1r,
                    (op QR:$qz_in, QR:$qx, QR:$qy, GPRPIE:$rs1, select_4:$sel4,
                        SARReg:$sar_in))]), /*v22=*/0> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // v22 = 1: ESPV 2.2 encoding (sat + rm; no accumulator state).
  def _2P2 : ESP_CmulMem_Base<tc, 0,
               (outs QR:$qz, QR:$qu, GPRPIE:$rs1r),
               (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat, select_4:$sel4, rm:$rm),
               mnemonic # "\t $qu, $rs1, $qz, $qx, $qy, $sel4$sat$rm",
               [(set QR:$qz, QR:$qu, GPRPIE:$rs1r,
                  (op22 QR:$qx, QR:$qy, GPRPIE:$rs1, timm:$sat, timm:$sel4,
                        timm:$rm))], /*v22=*/1> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // ESPV 3.0 encoding (signed forms only).
  if uni then def _3P0 : ESP_CmulLdStIncp_3P0<tc{1}, /*st=*/0, mnemonic>;
}

multiclass ESP_CmulStIncp<bits<2> tc, string mnemonic, SDPatternOperator op,
                          bit uni = 0, SDPatternOperator op22 = null_frag> {
  // v22 = 0: ESPV 2.1 encoding (tied $qz_in + SAR, patterned).
  def "" : ESP_CmulMem_Base<tc, 1,
             (outs QR:$qz, GPRPIE:$rs1r),
             (ins QR:$qz_in, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, select_4:$sel4, SARReg:$sar_in),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy, $sel4",
             !if(uni,
                 [(set QR:$qz, GPRPIE:$rs1r,
                    (op QR:$qz_in, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1,
                        timm:$sel4, (i32 0), (i32 7), SARReg:$sar_in))],
                 [(set QR:$qz, GPRPIE:$rs1r,
                    (op QR:$qz_in, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1,
                        select_4:$sel4, SARReg:$sar_in))]), /*v22=*/0> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat + rm; no accumulator state).
  def _2P2 : ESP_CmulMem_Base<tc, 1,
               (outs QR:$qz, GPRPIE:$rs1r),
               (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, sat:$sat, select_4:$sel4, rm:$rm),
               mnemonic # "\t $qu, $rs1, $qz, $qx, $qy, $sel4$sat$rm",
               [(set QR:$qz, GPRPIE:$rs1r,
                  (op22 QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, timm:$sat,
                        timm:$sel4, timm:$rm))], /*v22=*/1> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // ESPV 3.0 encoding (signed forms only).
  if uni then def _3P0 : ESP_CmulLdStIncp_3P0<tc{1}, /*st=*/1, mnemonic>;
}

defm ESP_CMUL_S8  : ESP_CmulP<0b01, "esp.cmul.s8",  int_riscv_esp_cmul_s8,
                              /*uni=*/1, riscv_esp_cmul_s8_pie22_m_node>;
defm ESP_CMUL_S16 : ESP_CmulP<0b11, "esp.cmul.s16", int_riscv_esp_cmul_s16,
                              /*uni=*/1, riscv_esp_cmul_s16_pie22_m_node>;
defm ESP_CMUL_U8  : ESP_CmulP<0b00, "esp.cmul.u8",  int_riscv_esp_cmul_u8_m>;
defm ESP_CMUL_U16 : ESP_CmulP<0b10, "esp.cmul.u16", int_riscv_esp_cmul_u16_m>;

defm ESP_CMUL_S8_LD_INCP  : ESP_CmulLdIncp<0b01, "esp.cmul.s8.ld.incp",  int_riscv_esp_cmul_s8_ld_incp,
                                           /*uni=*/1, riscv_esp_cmul_s8_ld_incp_pie22_m>;
defm ESP_CMUL_S16_LD_INCP : ESP_CmulLdIncp<0b11, "esp.cmul.s16.ld.incp", int_riscv_esp_cmul_s16_ld_incp,
                                           /*uni=*/1, riscv_esp_cmul_s16_ld_incp_pie22_m>;
defm ESP_CMUL_U8_LD_INCP  : ESP_CmulLdIncp<0b00, "esp.cmul.u8.ld.incp",  riscv_esp_cmul_u8_ld_incp_m>;
defm ESP_CMUL_U16_LD_INCP : ESP_CmulLdIncp<0b10, "esp.cmul.u16.ld.incp", riscv_esp_cmul_u16_ld_incp_m>;

defm ESP_CMUL_S8_ST_INCP  : ESP_CmulStIncp<0b01, "esp.cmul.s8.st.incp",  int_riscv_esp_cmul_s8_st_incp,
                                           /*uni=*/1, riscv_esp_cmul_s8_st_incp_pie22_m>;
defm ESP_CMUL_S16_ST_INCP : ESP_CmulStIncp<0b11, "esp.cmul.s16.st.incp", int_riscv_esp_cmul_s16_st_incp,
                                           /*uni=*/1, riscv_esp_cmul_s16_st_incp_pie22_m>;
defm ESP_CMUL_U8_ST_INCP  : ESP_CmulStIncp<0b00, "esp.cmul.u8.st.incp",  riscv_esp_cmul_u8_st_incp_m>;
defm ESP_CMUL_U16_ST_INCP : ESP_CmulStIncp<0b10, "esp.cmul.u16.st.incp", riscv_esp_cmul_u16_st_incp_m>;


let usesCustomInserter = 1 in 
def ESP_CMUL_U16_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, select_4:$sel4, imm8:$qz),
				"!esp_cmul_u16_p $qz, $qx, $qy, $sel4",
			[(int_riscv_esp_cmul_u16 timm:$qx, timm:$qy, timm:$sel4, timm:$qz)]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U16_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, select_4:$sel4, imm8:$qz, imm8:$qu),
				"!esp_cmul_u16_ld_incp_p $qu, $rs1, $qz, $qx, $qy, $sel4",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u16_ld_incp timm:$qx, timm:$qy, GPRPIE:$rs1, timm:$sel4, timm:$qz, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U16_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, select_4:$sel4, imm8:$qz),
				"!esp_cmul_u16_st_incp_p $qu, $rs1, $qz, $qx, $qy, $sel4",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u16_st_incp timm:$qx, timm:$qy, timm:$qu, GPRPIE:$rs1, timm:$sel4, timm:$qz))]>;

let usesCustomInserter = 1 in 
def ESP_CMUL_U8_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, select_4:$sel4, imm8:$qz),
				"!esp_cmul_u8_p $qz, $qx, $qy, $sel4",
			[(int_riscv_esp_cmul_u8 timm:$qx, timm:$qy, timm:$sel4, timm:$qz)]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U8_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, select_4:$sel4, imm8:$qz, imm8:$qu),
				"!esp_cmul_u8_ld_incp_p $qu, $rs1, $qz, $qx, $qy, $sel4",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u8_ld_incp timm:$qx, timm:$qy, GPRPIE:$rs1, timm:$sel4, timm:$qz, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U8_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, select_4:$sel4, imm8:$qz),
				"!esp_cmul_u8_st_incp_p $qu, $rs1, $qz, $qx, $qy, $sel4",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u8_st_incp timm:$qx, timm:$qy, timm:$qu, GPRPIE:$rs1, timm:$sel4, timm:$qz))]>;

// esp.max/min.<type>.a horizontal reductions. A 3-bit type blob tv (S16=0b110,
// S32=0b101, S8=0b010, U16=0b100, U32=0b001, U8=0b000) plus a min flag mn,
// identical values in both versions but at different positions: 2.1 puts
// tv at {23,22,21} and mn at {20}; 2.2 moves them to {31,30,29} and {28}.
// No sat operand; the versions differ otherwise only in fixed opcode bits.
class ESP_MaxMinA_Base<bits<3> tv, bit mn, string asmstr, bit v22>
    : EspBase<(outs GPRPIE:$rd), (ins QR:$qw), asmstr, [],
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qw;
  bits<5> rd;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31} = !if(v22, tv{2}, 1);
  let Inst{30} = !if(v22, tv{1}, 0);
  let Inst{29} = !if(v22, tv{0}, 0);
  let Inst{28} = !if(v22, mn, 1);
  let Inst{27-26} = 0b00;
  let Inst{25-24} = qw{1-0};
  let Inst{23} = !if(v22, 0, tv{2});
  let Inst{22} = !if(v22, 0, tv{1});
  let Inst{21} = !if(v22, 0, tv{0});
  let Inst{20} = !if(v22, 0, mn);
  let Inst{19} = qw{2};
  let Inst{18-15} = 0b0000;
  let Inst{14} = !if(v22, 0, 1);
  let Inst{13} = v22;
  let Inst{12} = !if(v22, 0, 1);
  let Inst{11} = 0;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011011;
}

class ESP_MaxMinA_3P0<bits<4> opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rd),
                    (ins QR:$qw),
                    mnemonic # "\t $qw, $rd", []> {
  bits<3> qw;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-26} = 0b001000;
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0000;
  let Inst{19} = qw{2};
  let Inst{18-17} = 0b00;
  let Inst{16-15} = opc{3-2};
  let Inst{14-13} = 0b11;
  let Inst{12-11} = opc{1-0};
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_MaxMinA<bits<3> tv, bit mn, bits<4> op3, string mnemonic> {
  // v22 = 0: ESPV 2.1 encoding.
  def "" : ESP_MaxMinA_Base<tv, mn, mnemonic # "\t $qw, $rd", /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (type/min moved to {31-28}).
  def _2P2 : ESP_MaxMinA_Base<tv, mn, mnemonic # "\t $qw, $rd", /*v22=*/1>;
  // ESPV 3.0 encoding (irregular type code op3).
  def _3P0 : ESP_MaxMinA_3P0<op3, mnemonic>;
}

defm ESP_MAX_S8_A  : ESP_MaxMinA<0b010, 0, /*op3=*/0b0001, "esp.max.s8.a">;
defm ESP_MAX_S16_A : ESP_MaxMinA<0b110, 0, /*op3=*/0b0011, "esp.max.s16.a">;
defm ESP_MAX_S32_A : ESP_MaxMinA<0b101, 0, /*op3=*/0b1010, "esp.max.s32.a">;
defm ESP_MAX_U8_A  : ESP_MaxMinA<0b000, 0, /*op3=*/0b0000, "esp.max.u8.a">;
defm ESP_MAX_U16_A : ESP_MaxMinA<0b100, 0, /*op3=*/0b0010, "esp.max.u16.a">;
defm ESP_MAX_U32_A : ESP_MaxMinA<0b001, 0, /*op3=*/0b1000, "esp.max.u32.a">;
defm ESP_MIN_S8_A  : ESP_MaxMinA<0b010, 1, /*op3=*/0b0101, "esp.min.s8.a">;
defm ESP_MIN_S16_A : ESP_MaxMinA<0b110, 1, /*op3=*/0b0111, "esp.min.s16.a">;
defm ESP_MIN_S32_A : ESP_MaxMinA<0b101, 1, /*op3=*/0b1011, "esp.min.s32.a">;
defm ESP_MIN_U8_A  : ESP_MaxMinA<0b000, 1, /*op3=*/0b0100, "esp.min.u8.a">;
defm ESP_MIN_U16_A : ESP_MaxMinA<0b100, 1, /*op3=*/0b0110, "esp.min.u16.a">;
defm ESP_MIN_U32_A : ESP_MaxMinA<0b001, 1, /*op3=*/0b1001, "esp.min.u32.a">;


class EspVectorReduceSmaxDirectPat<ValueType vt, ValueType result_vt, Instruction Inst>
    : Pat<(result_vt (vecreduce_smax (vt QR:$qw))),
          (Inst QR:$qw)>;

class EspVectorReduceUmaxDirectPat<ValueType vt, ValueType result_vt, Instruction Inst>
    : Pat<(result_vt (vecreduce_umax (vt QR:$qw))),
          (Inst QR:$qw)>;

class EspVectorReduceSminDirectPat<ValueType vt, ValueType result_vt, Instruction Inst>
    : Pat<(result_vt (vecreduce_smin (vt QR:$qw))),
          (Inst QR:$qw)>;

class EspVectorReduceUminDirectPat<ValueType vt, ValueType result_vt, Instruction Inst>
    : Pat<(result_vt (vecreduce_umin (vt QR:$qw))),
          (Inst QR:$qw)>;


def ESP_VABS_16: EspVInst<(outs QR:$qv), (ins QR:$qy),
                   "esp.vabs.16\t $qv, $qy", 
                   [(set QR:$qv, (int_riscv_esp_vabs_16 QR:$qy))]> 
{
  bits<3> qy;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b000;
  let Inst{22-20} = qv{2-0};
  let Inst{19-0} = 0b00000001000001011011;
}

def ESP_VABS_32: EspVInst<(outs QR:$qv), (ins QR:$qy),
                   "esp.vabs.32\t $qv, $qy", 
                   [(set QR:$qv, (int_riscv_esp_vabs_32 QR:$qy))]> 
{
  bits<3> qy;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b000;
  let Inst{22-20} = qv{2-0};
  let Inst{19-0} = 0b00000000100001011011;
}

def ESP_VABS_8: EspVInst<(outs QR:$qv), (ins QR:$qy),
                   "esp.vabs.8\t $qv, $qy", 
                   [(set QR:$qv, (int_riscv_esp_vabs_8 QR:$qy))]> 
{
  bits<3> qy;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b000;
  let Inst{22-20} = qv{2-0};
  let Inst{19-0} = 0b00000000000001011011;
}

// esp.vadd/vsub (plain, no memory operand). Six element types share one format;
// {7}=add/sub. In 2.1 the type is a 3-bit code at {18,9,8}. In 2.2 the sat bit
// floats by width: for 8/16-bit types it sits at {16} with the type in {18,17};
// for 32-bit types it sits at {17} with the type in {18} and {15}=1. Hence one
// 2.1 base but two 2.2 bases (narrow/wide), wrapped by two multiclasses.
// 2.1 selects through the unified intrinsic with its sat operand pinned to 0;
// 2.2 selects through the op22 node, which carries sat.
class ESP_VAddSub_21_Base<bits<3> tc, bits<1> as, string asmstr,
                          SDPatternOperator op>
    : EspVInst<(outs QR:$qv), (ins QR:$qx, QR:$qy), asmstr,
               [(set QR:$qv, (op QR:$qx, QR:$qy, (i32 0)))]> {
  bits<3> qx;
  bits<3> qy;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;

  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18} = tc{2};
  let Inst{17-10} = 0b00000001;
  let Inst{9} = tc{1};
  let Inst{8} = tc{0};
  let Inst{7} = as;
  let Inst{6-0} = 0b1011111;
}

class ESP_VAddSub_22_Common<string asmstr, SDPatternOperator op22>
    : Esp32V2P2Inst<(outs QR:$qv), (ins QR:$qx, QR:$qy, sat:$sat), asmstr,
                    [(set QR:$qv, (op22 QR:$qx, QR:$qy, timm:$sat))]> {
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;

  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{14-11} = 0b0100;
  let Inst{9-0} = 0b1100011011;
}

// 8/16-bit types: sat at {16}, 2-bit type field in {18,17}.
class ESP_VAddSub_22N_Base<bits<2> tf, bits<1> as, string asmstr,
                           SDPatternOperator op22>
    : ESP_VAddSub_22_Common<asmstr, op22> {
  let Inst{18} = tf{1};
  let Inst{17} = tf{0};
  let Inst{16} = sat{0};
  let Inst{15} = 0;
  let Inst{10} = as;
}

// 32-bit types: sat at {17}, 1-bit type field in {18}, {15}=1.
class ESP_VAddSub_22W_Base<bits<1> tf, bits<1> as, string asmstr,
                           SDPatternOperator op22>
    : ESP_VAddSub_22_Common<asmstr, op22> {
  let Inst{18} = tf{0};
  let Inst{17} = sat{0};
  let Inst{16-15} = 0b01;
  let Inst{10} = as;
}

class ESP_VAddSub_3P0<bits<3> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qv),
                    (ins QR:$qx, QR:$qy, sat:$sat),
                    mnemonic # "\t $qv, $qx, $qy$sat", []> {
  bits<3> qv;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b01;
  let Inst{23} = opc{2};
  let Inst{22-20} = qv{2-0};
  let Inst{19-10} = 0b1000110001;
  let Inst{9} = opc{1};
  let Inst{8} = sat{0};
  let Inst{7} = opc{0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VAddSubN<bits<3> tc, bits<2> tf, bits<1> as, string mnemonic,
                        SDPatternOperator op, SDPatternOperator op22,
                        bit comm = 0> {
  let isCommutable = comm in
  def "" : ESP_VAddSub_21_Base<tc, as, mnemonic # "\t $qv, $qx, $qy", op>;
  let isCommutable = comm in
  def _2P2 : ESP_VAddSub_22N_Base<tf, as, mnemonic # "\t $qv, $qx, $qy$sat", op22>;
  // ESPV 3.0 encoding.
  let isCommutable = comm in
  def _3P0 : ESP_VAddSub_3P0<{tc{2-1}, as}, mnemonic>;
}
class ESP_VAddSub32_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qv),
                    (ins QR:$qx, QR:$qy, sat:$sat),
                    mnemonic # "\t $qv, $qx, $qy$sat", []> {
  bits<3> qv;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b01;
  let Inst{23} = opc{1};
  let Inst{22-20} = qv{2-0};
  let Inst{19-10} = 0b1000110101;
  let Inst{9} = sat{0};
  let Inst{8} = 0;
  let Inst{7} = opc{0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VAddSubW<bits<3> tc, bits<1> tf, bits<1> as, string mnemonic,
                        SDPatternOperator op, SDPatternOperator op22,
                        bit comm = 0> {
  let isCommutable = comm in
  def "" : ESP_VAddSub_21_Base<tc, as, mnemonic # "\t $qv, $qx, $qy", op>;
  let isCommutable = comm in
  def _2P2 : ESP_VAddSub_22W_Base<tf, as, mnemonic # "\t $qv, $qx, $qy$sat", op22>;
  // ESPV 3.0 encoding.
  let isCommutable = comm in
  def _3P0 : ESP_VAddSub32_3P0<{tc{2}, as}, mnemonic>;
}

defm ESP_VADD_S8  : ESP_VAddSubN<0b010, 0b01, 0, "esp.vadd.s8",  int_riscv_esp_vadd_s8,
                                 riscv_esp_vadd_s8_pie22_m, /*comm=*/1>;
defm ESP_VADD_S16 : ESP_VAddSubN<0b110, 0b11, 0, "esp.vadd.s16", int_riscv_esp_vadd_s16,
                                 riscv_esp_vadd_s16_pie22_m, /*comm=*/1>;
defm ESP_VADD_U8  : ESP_VAddSubN<0b000, 0b00, 0, "esp.vadd.u8",  int_riscv_esp_vadd_u8,
                                 riscv_esp_vadd_u8_pie22_m, /*comm=*/1>;
defm ESP_VADD_U16 : ESP_VAddSubN<0b100, 0b10, 0, "esp.vadd.u16", int_riscv_esp_vadd_u16,
                                 riscv_esp_vadd_u16_pie22_m, /*comm=*/1>;
defm ESP_VADD_S32 : ESP_VAddSubW<0b101, 0b1,  0, "esp.vadd.s32", int_riscv_esp_vadd_s32,
                                 riscv_esp_vadd_s32_pie22_m, /*comm=*/1>;
defm ESP_VADD_U32 : ESP_VAddSubW<0b001, 0b0,  0, "esp.vadd.u32", int_riscv_esp_vadd_u32,
                                 riscv_esp_vadd_u32_pie22_m, /*comm=*/1>;
defm ESP_VSUB_S8  : ESP_VAddSubN<0b010, 0b01, 1, "esp.vsub.s8",  int_riscv_esp_vsub_s8,
                                 riscv_esp_vsub_s8_pie22_m>;
defm ESP_VSUB_S16 : ESP_VAddSubN<0b110, 0b11, 1, "esp.vsub.s16", int_riscv_esp_vsub_s16,
                                 riscv_esp_vsub_s16_pie22_m>;
defm ESP_VSUB_U8  : ESP_VAddSubN<0b000, 0b00, 1, "esp.vsub.u8",  int_riscv_esp_vsub_u8,
                                 riscv_esp_vsub_u8_pie22_m>;
defm ESP_VSUB_U16 : ESP_VAddSubN<0b100, 0b10, 1, "esp.vsub.u16", int_riscv_esp_vsub_u16,
                                 riscv_esp_vsub_u16_pie22_m>;
defm ESP_VSUB_S32 : ESP_VAddSubW<0b101, 0b1,  1, "esp.vsub.s32", int_riscv_esp_vsub_s32,
                                 riscv_esp_vsub_s32_pie22_m>;
defm ESP_VSUB_U32 : ESP_VAddSubW<0b001, 0b0,  1, "esp.vsub.u32", int_riscv_esp_vsub_u32,
                                 riscv_esp_vsub_u32_pie22_m>;

def ESP_VADD_S16_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vadd_s16_p $qv, $qx, $qy",
			[]>;

// esp.vadd/vsub .ld.incp/.st.incp. For every op/type the ST encoding equals
// the LD encoding except {25} (0=ld, 1=st); LD and ST differ otherwise only in
// operand direction of $qu and mayLoad/mayStore. The per-op/type variation is
// irregular, so it is passed as a 5-bit blob: tv21 = 2.1 bits {24,23,19,9,8};
// tv22 = 2.2 bits {24,23,9,8,7} (in 2.2, {19} carries sat instead). Each defm
// emits the patterned 2.1 record and the sat-carrying 2.2 record.
class ESP_VAddSubMem_Base<bits<5> tv21, bits<5> tv22, bit st, dag outs,
                          dag ins, string asmstr, list<dag> pat, bit v22>
    : EspBase<outs, ins, asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<3> qv;
  bits<3> qu;
  bits<5> rs1r;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let hasSideEffects = v22;

  let Constraints = "$rs1r = $rs1";

  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = st;
  let Inst{24} = !if(v22, tv22{4}, tv21{4});
  let Inst{23} = !if(v22, tv22{3}, tv21{3});
  let Inst{22-20} = qv{2-0};
  let Inst{19} = !if(v22, sat{0}, tv21{2});
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = 1;
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12-10} = qu{2-0};
  let Inst{9} = !if(v22, tv22{2}, tv21{1});
  let Inst{8} = !if(v22, tv22{1}, tv21{0});
  let Inst{7} = !if(v22, tv22{0}, 0);
  let Inst{6} = 0;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-3} = 0b11;
  let Inst{2} = v22;
  let Inst{1-0} = 0b11;
}

class ESP_VAddSub32LdStIncp_3P0<bits<2> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qv)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, QR:$qy, sat:$sat)),
                    mnemonic # "\t $qu, $rs1, $qv, $qx, $qy$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qv;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = st;
  let Inst{24} = opc{1};
  let Inst{23} = sat{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = opc{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1100111111;
}

class ESP_VAddSubLdStIncp_3P0<bits<4> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qv)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, QR:$qy, sat:$sat)),
                    mnemonic # "\t $qu, $rs1, $qv, $qx, $qy$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qv;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = st;
  let Inst{24-23} = opc{3-2};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = sat{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = 0;
  let Inst{8-7} = opc{1-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VAddSubLdIncp<bits<5> tv21, bits<5> tv22, bits<4> op3, bit w32,
                             string mnemonic, SDPatternOperator op,
                             SDPatternOperator op22, bit comm = 0> {
  // v22 = 0: ESPV 2.1 encoding (patterned; blob tv21).
  let isCommutable = comm in
  def "" : ESP_VAddSubMem_Base<tv21, tv22, 0,
             (outs QR:$qv, QR:$qu, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, GPRPIE:$rs1),
             mnemonic # "\t $qu, $rs1, $qv, $qx, $qy",
             [(set QR:$qv, QR:$qu, GPRPIE:$rs1r,
                (op QR:$qx, QR:$qy, GPRPIE:$rs1))], /*v22=*/0> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand; blob tv22).
  let isCommutable = comm in
  def _2P2 : ESP_VAddSubMem_Base<tv21, tv22, 0,
             (outs QR:$qv, QR:$qu, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat),
             mnemonic # "\t $qu, $rs1, $qv, $qx, $qy$sat",
             [(set QR:$qv, QR:$qu, GPRPIE:$rs1r,
                (op22 QR:$qx, QR:$qy, GPRPIE:$rs1, timm:$sat))], /*v22=*/1> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // ESPV 3.0 encoding (irregular type code op3; the 32-bit forms have their
  // own format). The _3P0 mem forms put $rs1 before $qx/$qy, so the generic
  // commutation pair would be wrong: leave them unmarked.
  if w32 then
    def _3P0 : ESP_VAddSub32LdStIncp_3P0<op3{1-0}, /*st=*/0, mnemonic>;
  else
    def _3P0 : ESP_VAddSubLdStIncp_3P0<op3, /*st=*/0, mnemonic>;
}

multiclass ESP_VAddSubStIncp<bits<5> tv21, bits<5> tv22, bits<4> op3, bit w32,
                             string mnemonic, SDPatternOperator op, bit comm = 0> {
  // v22 = 0: ESPV 2.1 encoding (patterned; blob tv21).
  let isCommutable = comm in
  def "" : ESP_VAddSubMem_Base<tv21, tv22, 1,
             (outs QR:$qv, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1),
             mnemonic # "\t $qu, $rs1, $qv, $qx, $qy",
             [(set QR:$qv, GPRPIE:$rs1r,
                (op QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1))], /*v22=*/0> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat operand; blob tv22).
  let isCommutable = comm in
  def _2P2 : ESP_VAddSubMem_Base<tv21, tv22, 1,
             (outs QR:$qv, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, sat:$sat),
             mnemonic # "\t $qu, $rs1, $qv, $qx, $qy$sat", [], /*v22=*/1> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // ESPV 3.0 encoding (irregular type code op3; the 32-bit forms have their
  // own format).
  if w32 then
    def _3P0 : ESP_VAddSub32LdStIncp_3P0<op3{1-0}, /*st=*/1, mnemonic>;
  else
    def _3P0 : ESP_VAddSubLdStIncp_3P0<op3, /*st=*/1, mnemonic>;
}

defm ESP_VADD_S8_LD_INCP  : ESP_VAddSubLdIncp<0b00100, 0b01010, /*op3=*/0b0101, /*w32=*/0, "esp.vadd.s8.ld.incp",  riscv_esp_vadd_s8_ld_incp_m,
                                              riscv_esp_vadd_s8_ld_incp_pie22_m, /*comm=*/1>;
defm ESP_VADD_S16_LD_INCP : ESP_VAddSubLdIncp<0b10100, 0b11010, /*op3=*/0b1101, /*w32=*/0, "esp.vadd.s16.ld.incp", riscv_esp_vadd_s16_ld_incp_m,
                                              riscv_esp_vadd_s16_ld_incp_pie22_m, /*comm=*/1>;
defm ESP_VADD_S32_LD_INCP : ESP_VAddSubLdIncp<0b10001, 0b10001, /*op3=*/0b0010, /*w32=*/1, "esp.vadd.s32.ld.incp", riscv_esp_vadd_s32_ld_incp_m,
                                              riscv_esp_vadd_s32_ld_incp_pie22_m, /*comm=*/1>;
defm ESP_VADD_U8_LD_INCP  : ESP_VAddSubLdIncp<0b00000, 0b00010, /*op3=*/0b0001, /*w32=*/0, "esp.vadd.u8.ld.incp",  riscv_esp_vadd_u8_ld_incp_m,
                                              riscv_esp_vadd_u8_ld_incp_pie22_m, /*comm=*/1>;
defm ESP_VADD_U16_LD_INCP : ESP_VAddSubLdIncp<0b10000, 0b10010, /*op3=*/0b1001, /*w32=*/0, "esp.vadd.u16.ld.incp", riscv_esp_vadd_u16_ld_incp_m,
                                              riscv_esp_vadd_u16_ld_incp_pie22_m, /*comm=*/1>;
defm ESP_VADD_U32_LD_INCP : ESP_VAddSubLdIncp<0b00001, 0b00001, /*op3=*/0b0000, /*w32=*/1, "esp.vadd.u32.ld.incp", riscv_esp_vadd_u32_ld_incp_m,
                                              riscv_esp_vadd_u32_ld_incp_pie22_m, /*comm=*/1>;
defm ESP_VSUB_S8_LD_INCP  : ESP_VAddSubLdIncp<0b01101, 0b01101, /*op3=*/0b0110, /*w32=*/0, "esp.vsub.s8.ld.incp",  riscv_esp_vsub_s8_ld_incp_m,
                                              riscv_esp_vsub_s8_ld_incp_pie22_m>;
defm ESP_VSUB_S16_LD_INCP : ESP_VAddSubLdIncp<0b11101, 0b11101, /*op3=*/0b1110, /*w32=*/0, "esp.vsub.s16.ld.incp", riscv_esp_vsub_s16_ld_incp_m,
                                              riscv_esp_vsub_s16_ld_incp_pie22_m>;
defm ESP_VSUB_S32_LD_INCP : ESP_VAddSubLdIncp<0b10011, 0b10011, /*op3=*/0b0011, /*w32=*/1, "esp.vsub.s32.ld.incp", riscv_esp_vsub_s32_ld_incp_m,
                                              riscv_esp_vsub_s32_ld_incp_pie22_m>;
defm ESP_VSUB_U8_LD_INCP  : ESP_VAddSubLdIncp<0b01001, 0b00101, /*op3=*/0b0010, /*w32=*/0, "esp.vsub.u8.ld.incp",  riscv_esp_vsub_u8_ld_incp_m,
                                              riscv_esp_vsub_u8_ld_incp_pie22_m>;
defm ESP_VSUB_U16_LD_INCP : ESP_VAddSubLdIncp<0b11001, 0b10101, /*op3=*/0b1010, /*w32=*/0, "esp.vsub.u16.ld.incp", riscv_esp_vsub_u16_ld_incp_m,
                                              riscv_esp_vsub_u16_ld_incp_pie22_m>;
defm ESP_VSUB_U32_LD_INCP : ESP_VAddSubLdIncp<0b00011, 0b00011, /*op3=*/0b0001, /*w32=*/1, "esp.vsub.u32.ld.incp", riscv_esp_vsub_u32_ld_incp_m,
                                              riscv_esp_vsub_u32_ld_incp_pie22_m>;

defm ESP_VADD_S8_ST_INCP  : ESP_VAddSubStIncp<0b00100, 0b01010, /*op3=*/0b0101, /*w32=*/0, "esp.vadd.s8.st.incp",  riscv_esp_vadd_s8_st_incp_m, /*comm=*/1>;
defm ESP_VADD_S16_ST_INCP : ESP_VAddSubStIncp<0b10100, 0b11010, /*op3=*/0b1101, /*w32=*/0, "esp.vadd.s16.st.incp", riscv_esp_vadd_s16_st_incp_m, /*comm=*/1>;
defm ESP_VADD_S32_ST_INCP : ESP_VAddSubStIncp<0b10001, 0b10001, /*op3=*/0b0010, /*w32=*/1, "esp.vadd.s32.st.incp", riscv_esp_vadd_s32_st_incp_m, /*comm=*/1>;
defm ESP_VADD_U8_ST_INCP  : ESP_VAddSubStIncp<0b00000, 0b00010, /*op3=*/0b0001, /*w32=*/0, "esp.vadd.u8.st.incp",  riscv_esp_vadd_u8_st_incp_m, /*comm=*/1>;
defm ESP_VADD_U16_ST_INCP : ESP_VAddSubStIncp<0b10000, 0b10010, /*op3=*/0b1001, /*w32=*/0, "esp.vadd.u16.st.incp", riscv_esp_vadd_u16_st_incp_m, /*comm=*/1>;
defm ESP_VADD_U32_ST_INCP : ESP_VAddSubStIncp<0b00001, 0b00001, /*op3=*/0b0000, /*w32=*/1, "esp.vadd.u32.st.incp", riscv_esp_vadd_u32_st_incp_m, /*comm=*/1>;
defm ESP_VSUB_S8_ST_INCP  : ESP_VAddSubStIncp<0b01101, 0b01101, /*op3=*/0b0110, /*w32=*/0, "esp.vsub.s8.st.incp",  riscv_esp_vsub_s8_st_incp_m>;
defm ESP_VSUB_S16_ST_INCP : ESP_VAddSubStIncp<0b11101, 0b11101, /*op3=*/0b1110, /*w32=*/0, "esp.vsub.s16.st.incp", riscv_esp_vsub_s16_st_incp_m>;
defm ESP_VSUB_S32_ST_INCP : ESP_VAddSubStIncp<0b10011, 0b10011, /*op3=*/0b0011, /*w32=*/1, "esp.vsub.s32.st.incp", riscv_esp_vsub_s32_st_incp_m>;
defm ESP_VSUB_U8_ST_INCP  : ESP_VAddSubStIncp<0b01001, 0b00101, /*op3=*/0b0010, /*w32=*/0, "esp.vsub.u8.st.incp",  riscv_esp_vsub_u8_st_incp_m>;
defm ESP_VSUB_U16_ST_INCP : ESP_VAddSubStIncp<0b11001, 0b10101, /*op3=*/0b1010, /*w32=*/0, "esp.vsub.u16.st.incp", riscv_esp_vsub_u16_st_incp_m>;
defm ESP_VSUB_U32_ST_INCP : ESP_VAddSubStIncp<0b00011, 0b00011, /*op3=*/0b0001, /*w32=*/1, "esp.vsub.u32.st.incp", riscv_esp_vsub_u32_st_incp_m>;

def ESP_VADD_S16_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vadd_s16_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VADD_S16_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vadd_s16_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VADD_S32_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vadd_s32_p $qv, $qx, $qy",
			[]>;

def ESP_VADD_S32_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vadd_s32_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VADD_S32_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vadd_s32_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VADD_S8_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vadd_s8_p $qv, $qx, $qy",
			[]>;


def ESP_VADD_S8_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vadd_s8_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VADD_S8_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vadd_s8_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VADD_U16_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vadd_u16_p $qv, $qx, $qy",
			[]>;

def ESP_VADD_U16_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vadd_u16_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VADD_U16_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vadd_u16_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VADD_U32_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vadd_u32_p $qv, $qx, $qy",
			[]>;

def ESP_VADD_U32_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vadd_u32_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VADD_U32_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vadd_u32_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VADD_U8_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vadd_u8_p $qv, $qx, $qy",
			[]>;

def ESP_VADD_U8_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vadd_u8_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VADD_U8_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vadd_u8_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VCLAMP_S16: EspVInst<(outs QR:$qz), (ins QR:$qx, select_16:$sel16),
                   "esp.vclamp.s16\t $qz, $qx, $sel16", 
                   [(set QR:$qz, (int_riscv_esp_vclamp_s16 QR:$qx, timm:$sel16))]> 
{
  bits<3> qx;
  bits<4> sel16;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = 0b000;
  let Inst{25-24} = sel16{3-2};
  let Inst{23-20} = 0b0000;
  let Inst{19-18} = sel16{1-0};
  let Inst{17-10} = 0b00010100;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011011;
}


// esp.vmax/vmin. Highly regular: the element type is a 3-bit code tc, encoded
// at {18,17,16} in the plain forms and {22,21,20} in the ld/st.incp forms, and
// the code is identical in 2.1 and 2.2 (S16=0b110, S32=0b101, S8=0b010,
// U16=0b100, U32=0b001, U8=0b000). Max vs min: plain 2.1 uses {15,12} (mm,
// 0b10=max, 0b01=min); plain 2.2 uses {15}; mem 2.1 uses {24}; mem 2.2 uses
// {25} (mn, 0=max, 1=min). ST equals LD except {23} (0=ld, 1=st) in both
// versions. 2.2 has no sat operand here; it differs from 2.1 only in fixed
// opcode bits and hasSideEffects.
class ESP_VMaxMin_Base<bits<3> tc, bit mn, bits<2> mm, string asmstr,
                       list<dag> pat, bit v22>
    : EspBase<(outs QR:$qz), (ins QR:$qx, QR:$qy), asmstr, pat,
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = v22;
  let Inst{24} = v22;
  let Inst{23} = 0;
  let Inst{22} = v22;
  let Inst{21-19} = 0b000;
  let Inst{18} = tc{2};
  let Inst{17} = tc{1};
  let Inst{16} = tc{0};
  let Inst{15} = !if(v22, mn, mm{1});
  let Inst{14} = 0;
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12} = !if(v22, 1, mm{0});
  let Inst{11} = 1;
  let Inst{10} = !if(v22, 0, 1);
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011111;
}

class ESP_VMaxMinMem_Base<bits<3> tc, bit mn, bit st, dag outs, dag ins,
                          string asmstr, list<dag> pat, bit v22>
    : EspBase<outs, ins, asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<3> qz;
  bits<3> qu;
  bits<5> rs1r;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let hasSideEffects = v22;

  let Constraints = "$rs1r = $rs1";

  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = !if(v22, mn, 0);
  let Inst{24} = !if(v22, 0, mn);
  let Inst{23} = st;
  let Inst{22} = tc{2};
  let Inst{21} = tc{1};
  let Inst{20} = tc{0};
  let Inst{19} = !if(v22, 0, 1);
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = !if(v22, 0, 1);
  let Inst{13} = 0;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6} = v22;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-0} = 0b11111;
}

class ESP_VBinary_3P0<bits<6> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, QR:$qy),
                    mnemonic # "\t $qz, $qx, $qy", []> {
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0101110;
  let Inst{18-16} = opc{5-3};
  let Inst{15-13} = 0b110;
  let Inst{12-10} = opc{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VMaxMinP<bits<3> tc, bit mn, bits<2> mm21, bits<6> op3,
                        string mnemonic, SDPatternOperator op> {
  // Both versions select through the same intrinsic.
  defvar pat = [(set QR:$qz, (op QR:$qx, QR:$qy))];
  // v22 = 0: ESPV 2.1 encoding (max/min in the 2-bit mm field).
  let isCommutable = 1 in
  def "" : ESP_VMaxMin_Base<tc, mn, mm21, mnemonic # "\t $qz, $qx, $qy",
             pat, /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (max/min in the single mn bit).
  let isCommutable = 1 in
  def _2P2 : ESP_VMaxMin_Base<tc, mn, mm21, mnemonic # "\t $qz, $qx, $qy",
               pat, /*v22=*/1>;
  // ESPV 3.0 encoding (irregular type code op3).
  let isCommutable = 1 in
  def _3P0 : ESP_VBinary_3P0<op3, mnemonic>;
}

class ESP_VBinaryLdStIncp_3P0<bits<8> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qz)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, QR:$qy)),
                    mnemonic # "\t $qu, $rs1, $qz, $qx, $qy", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = opc{7-1};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = opc{0};
  let Inst{13} = 0;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VMaxMinLdIncp<bits<3> tc, bit mn, bits<8> op3, string mnemonic,
                             SDPatternOperator op> {
  // Both versions select through the same node.
  defvar pat = [(set QR:$qz, QR:$qu, GPRPIE:$rs1r,
                  (op QR:$qx, QR:$qy, GPRPIE:$rs1))];
  // v22 = 0: ESPV 2.1 encoding.
  let isCommutable = 1 in
  def "" : ESP_VMaxMinMem_Base<tc, mn, 0,
             (outs QR:$qz, QR:$qu, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, GPRPIE:$rs1),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy", pat, /*v22=*/0> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // v22 = 1: ESPV 2.2 encoding.
  let isCommutable = 1 in
  def _2P2 : ESP_VMaxMinMem_Base<tc, mn, 0,
             (outs QR:$qz, QR:$qu, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, GPRPIE:$rs1),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy", pat, /*v22=*/1> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // ESPV 3.0 encoding (irregular type code op3).
  // _3P0 mem form puts $rs1 first: leave unmarked (see ESP_VAddSubLdIncp).
  def _3P0 : ESP_VBinaryLdStIncp_3P0<op3, /*st=*/0, mnemonic>;
}

multiclass ESP_VMaxMinStIncp<bits<3> tc, bit mn, bits<8> op3, string mnemonic,
                             SDPatternOperator op> {
  // Both versions select through the same node.
  defvar pat = [(set QR:$qz, GPRPIE:$rs1r,
                  (op QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1))];
  // v22 = 0: ESPV 2.1 encoding.
  let isCommutable = 1 in
  def "" : ESP_VMaxMinMem_Base<tc, mn, 1,
             (outs QR:$qz, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy", pat, /*v22=*/0> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // v22 = 1: ESPV 2.2 encoding.
  let isCommutable = 1 in
  def _2P2 : ESP_VMaxMinMem_Base<tc, mn, 1,
             (outs QR:$qz, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy", pat, /*v22=*/1> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // ESPV 3.0 encoding (irregular type code op3).
  def _3P0 : ESP_VBinaryLdStIncp_3P0<op3, /*st=*/1, mnemonic>;
}

defm ESP_VMAX_S8  : ESP_VMaxMinP<0b010, 0, 0b10, /*op3=*/0b101011, "esp.vmax.s8",  int_riscv_esp_vmax_s8>;
defm ESP_VMAX_S16 : ESP_VMaxMinP<0b110, 0, 0b10, /*op3=*/0b101111, "esp.vmax.s16", int_riscv_esp_vmax_s16>;
defm ESP_VMAX_S32 : ESP_VMaxMinP<0b101, 0, 0b10, /*op3=*/0b010111, "esp.vmax.s32", int_riscv_esp_vmax_s32>;
defm ESP_VMAX_U8  : ESP_VMaxMinP<0b000, 0, 0b10, /*op3=*/0b101001, "esp.vmax.u8",  int_riscv_esp_vmax_u8>;
defm ESP_VMAX_U16 : ESP_VMaxMinP<0b100, 0, 0b10, /*op3=*/0b101101, "esp.vmax.u16", int_riscv_esp_vmax_u16>;
defm ESP_VMAX_U32 : ESP_VMaxMinP<0b001, 0, 0b10, /*op3=*/0b010011, "esp.vmax.u32", int_riscv_esp_vmax_u32>;
defm ESP_VMIN_S8  : ESP_VMaxMinP<0b010, 1, 0b01, /*op3=*/0b010010, "esp.vmin.s8",  int_riscv_esp_vmin_s8>;
defm ESP_VMIN_S16 : ESP_VMaxMinP<0b110, 1, 0b01, /*op3=*/0b010110, "esp.vmin.s16", int_riscv_esp_vmin_s16>;
defm ESP_VMIN_S32 : ESP_VMaxMinP<0b101, 1, 0b01, /*op3=*/0b110100, "esp.vmin.s32", int_riscv_esp_vmin_s32>;
defm ESP_VMIN_U8  : ESP_VMaxMinP<0b000, 1, 0b01, /*op3=*/0b010000, "esp.vmin.u8",  int_riscv_esp_vmin_u8>;
defm ESP_VMIN_U16 : ESP_VMaxMinP<0b100, 1, 0b01, /*op3=*/0b010100, "esp.vmin.u16", int_riscv_esp_vmin_u16>;
defm ESP_VMIN_U32 : ESP_VMaxMinP<0b001, 1, 0b01, /*op3=*/0b110000, "esp.vmin.u32", int_riscv_esp_vmin_u32>;

defm ESP_VMAX_S8_LD_INCP  : ESP_VMaxMinLdIncp<0b010, 0, /*op3=*/0b00001110, "esp.vmax.s8.ld.incp",  riscv_esp_vmax_s8_ld_incp_m>;
defm ESP_VMAX_S16_LD_INCP : ESP_VMaxMinLdIncp<0b110, 0, /*op3=*/0b01001110, "esp.vmax.s16.ld.incp", riscv_esp_vmax_s16_ld_incp_m>;
defm ESP_VMAX_S32_LD_INCP : ESP_VMaxMinLdIncp<0b101, 0, /*op3=*/0b01101110, "esp.vmax.s32.ld.incp", riscv_esp_vmax_s32_ld_incp_m>;
defm ESP_VMAX_U8_LD_INCP  : ESP_VMaxMinLdIncp<0b000, 0, /*op3=*/0b00001100, "esp.vmax.u8.ld.incp",  riscv_esp_vmax_u8_ld_incp_m>;
defm ESP_VMAX_U16_LD_INCP : ESP_VMaxMinLdIncp<0b100, 0, /*op3=*/0b01001100, "esp.vmax.u16.ld.incp", riscv_esp_vmax_u16_ld_incp_m>;
defm ESP_VMAX_U32_LD_INCP : ESP_VMaxMinLdIncp<0b001, 0, /*op3=*/0b00101110, "esp.vmax.u32.ld.incp", riscv_esp_vmax_u32_ld_incp_m>;
defm ESP_VMIN_S8_LD_INCP  : ESP_VMaxMinLdIncp<0b010, 1, /*op3=*/0b00011110, "esp.vmin.s8.ld.incp",  riscv_esp_vmin_s8_ld_incp_m>;
defm ESP_VMIN_S16_LD_INCP : ESP_VMaxMinLdIncp<0b110, 1, /*op3=*/0b01011110, "esp.vmin.s16.ld.incp", riscv_esp_vmin_s16_ld_incp_m>;
defm ESP_VMIN_S32_LD_INCP : ESP_VMaxMinLdIncp<0b101, 1, /*op3=*/0b01111100, "esp.vmin.s32.ld.incp", riscv_esp_vmin_s32_ld_incp_m>;
defm ESP_VMIN_U8_LD_INCP  : ESP_VMaxMinLdIncp<0b000, 1, /*op3=*/0b00011100, "esp.vmin.u8.ld.incp",  riscv_esp_vmin_u8_ld_incp_m>;
defm ESP_VMIN_U16_LD_INCP : ESP_VMaxMinLdIncp<0b100, 1, /*op3=*/0b01011100, "esp.vmin.u16.ld.incp", riscv_esp_vmin_u16_ld_incp_m>;
defm ESP_VMIN_U32_LD_INCP : ESP_VMaxMinLdIncp<0b001, 1, /*op3=*/0b00111100, "esp.vmin.u32.ld.incp", riscv_esp_vmin_u32_ld_incp_m>;

defm ESP_VMAX_S8_ST_INCP  : ESP_VMaxMinStIncp<0b010, 0, /*op3=*/0b10001110, "esp.vmax.s8.st.incp",  riscv_esp_vmax_s8_st_incp_m>;
defm ESP_VMAX_S16_ST_INCP : ESP_VMaxMinStIncp<0b110, 0, /*op3=*/0b11001110, "esp.vmax.s16.st.incp", riscv_esp_vmax_s16_st_incp_m>;
defm ESP_VMAX_S32_ST_INCP : ESP_VMaxMinStIncp<0b101, 0, /*op3=*/0b11101110, "esp.vmax.s32.st.incp", riscv_esp_vmax_s32_st_incp_m>;
defm ESP_VMAX_U8_ST_INCP  : ESP_VMaxMinStIncp<0b000, 0, /*op3=*/0b10001100, "esp.vmax.u8.st.incp",  riscv_esp_vmax_u8_st_incp_m>;
defm ESP_VMAX_U16_ST_INCP : ESP_VMaxMinStIncp<0b100, 0, /*op3=*/0b11001100, "esp.vmax.u16.st.incp", riscv_esp_vmax_u16_st_incp_m>;
defm ESP_VMAX_U32_ST_INCP : ESP_VMaxMinStIncp<0b001, 0, /*op3=*/0b10101110, "esp.vmax.u32.st.incp", riscv_esp_vmax_u32_st_incp_m>;
defm ESP_VMIN_S8_ST_INCP  : ESP_VMaxMinStIncp<0b010, 1, /*op3=*/0b10011110, "esp.vmin.s8.st.incp",  riscv_esp_vmin_s8_st_incp_m>;
defm ESP_VMIN_S16_ST_INCP : ESP_VMaxMinStIncp<0b110, 1, /*op3=*/0b11011110, "esp.vmin.s16.st.incp", riscv_esp_vmin_s16_st_incp_m>;
defm ESP_VMIN_S32_ST_INCP : ESP_VMaxMinStIncp<0b101, 1, /*op3=*/0b11111100, "esp.vmin.s32.st.incp", riscv_esp_vmin_s32_st_incp_m>;
defm ESP_VMIN_U8_ST_INCP  : ESP_VMaxMinStIncp<0b000, 1, /*op3=*/0b10011100, "esp.vmin.u8.st.incp",  riscv_esp_vmin_u8_st_incp_m>;
defm ESP_VMIN_U16_ST_INCP : ESP_VMaxMinStIncp<0b100, 1, /*op3=*/0b11011100, "esp.vmin.u16.st.incp", riscv_esp_vmin_u16_st_incp_m>;
defm ESP_VMIN_U32_ST_INCP : ESP_VMaxMinStIncp<0b001, 1, /*op3=*/0b10111100, "esp.vmin.u32.st.incp", riscv_esp_vmin_u32_st_incp_m>;


// esp.vmul (S8/S16/U8/U16; the widening S16_S8XS8 / S32_S16XS16 forms below
// stay hand-written). One 2-bit type code tc (S16=0b11, U16=0b10, S8=0b01,
// U8=0b00) at {18,17} (plain), {22,21} (mem 2.1) or {24,23} (mem 2.2). ST
// equals LD except {23} in 2.1 and {25} in 2.2. 2.1 takes SAR as an explicit
// input (the hardware extracts SAR[5:0]); 2.2 replaces it with sat+rm
// immediates. The plain and .ld.incp 2.1 forms select through the unified
// intrinsics with sat/rm pinned to 0/7; .st.incp keeps its _m node. Most
// patterns take SAR as i32:$sar_in (LLVM inserts a COPY to SARReg); the plain
// 8-bit forms use SARReg:$sar_in directly (sar_rc = 1). op22 is the 2.2 node.
class ESP_VMul_Base<bits<2> tc, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qz),
              !if(v22, (ins QR:$qx, QR:$qy, sat:$sat, rm:$rm),
                       (ins QR:$qx, QR:$qy, SARReg:$sar_in)),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  bits<3> rm;
  bits<3> qz;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = v22;
  let Inst{24} = v22;
  let Inst{23} = v22;
  let Inst{22} = v22;
  let Inst{21-19} = 0b000;
  let Inst{18} = tc{1};
  let Inst{17} = tc{0};
  let Inst{16} = !if(v22, sat{0}, 0);
  let Inst{15} = !if(v22, rm{2}, 1);
  let Inst{14} = 0;
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12} = !if(v22, rm{1}, 1);
  let Inst{11} = !if(v22, rm{0}, 1);
  let Inst{10} = !if(v22, 0, 1);
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011111;
}

class ESP_VMulMem_Base<bits<2> tc, bit st, dag outs, dag ins, string asmstr,
                       list<dag> pat, bit v22>
    : EspBase<outs, ins, asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<3> rm;
  bits<3> qz;
  bits<3> qu;
  bits<5> rs1r;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let hasSideEffects = v22;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = !if(v22, st, 1);
  let Inst{24} = !if(v22, tc{1}, 1);
  let Inst{23} = !if(v22, tc{0}, st);
  let Inst{22} = !if(v22, sat{0}, tc{1});
  let Inst{21} = !if(v22, rm{2}, tc{0});
  let Inst{20} = !if(v22, rm{1}, 0);
  let Inst{19} = !if(v22, rm{0}, 1);
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = !if(v22, 0, 1);
  let Inst{13} = v22;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6} = v22;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-0} = 0b11111;
}

class ESP_VMul_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, QR:$qy, sat:$sat, rm:$rm),
                    mnemonic # "\t $qz, $qx, $qy$sat$rm", []> {
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0101110;
  let Inst{18-17} = opc{1-0};
  let Inst{16} = sat{0};
  let Inst{15-13} = 0b010;
  let Inst{12-10} = rm{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VMulP<bits<2> tc, string mnemonic, SDPatternOperator op,
                     SDPatternOperator op22, bit sar_rc> {
  // v22 = 0: ESPV 2.1 encoding (SAR input, patterned).
  let isCommutable = 1 in
  def "" : ESP_VMul_Base<tc, mnemonic # "\t $qz, $qx, $qy",
             [(set QR:$qz, !if(sar_rc,
                 (op QR:$qx, QR:$qy, (i32 0), (i32 7), SARReg:$sar_in),
                 (op QR:$qx, QR:$qy, (i32 0), (i32 7), i32:$sar_in)))],
             /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (sat + rm instead of SAR).
  let isCommutable = 1 in
  def _2P2 : ESP_VMul_Base<tc, mnemonic # "\t $qz, $qx, $qy$sat$rm",
               [(set QR:$qz, (op22 QR:$qx, QR:$qy, timm:$sat, timm:$rm))],
               /*v22=*/1>;
  // ESPV 3.0 encoding.
  let isCommutable = 1 in
  def _3P0 : ESP_VMul_3P0<tc, mnemonic>;
}

class ESP_VMulLdStIncp_3P0<bits<2> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qz)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, QR:$qy, sat:$sat, rm:$rm)),
                    mnemonic # "\t $qu, $rs1, $qz, $qx, $qy$sat$rm", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  bits<3> rm;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = st;
  let Inst{24-23} = opc{1-0};
  let Inst{22} = sat{0};
  let Inst{21-19} = rm{2-0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

multiclass ESP_VMulLdIncp<bits<2> tc, string mnemonic, SDPatternOperator op,
                          SDPatternOperator op22> {
  // v22 = 0: ESPV 2.1 encoding (SAR input, patterned).
  let isCommutable = 1 in
  def "" : ESP_VMulMem_Base<tc, 0,
             (outs QR:$qz, QR:$qu, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, GPRPIE:$rs1, SARReg:$sar_in),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy",
             [(set QR:$qz, QR:$qu, GPRPIE:$rs1r,
                (op QR:$qx, QR:$qy, GPRPIE:$rs1, (i32 0), (i32 7),
                    i32:$sar_in))], /*v22=*/0> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // v22 = 1: ESPV 2.2 encoding (sat + rm instead of SAR).
  let isCommutable = 1 in
  def _2P2 : ESP_VMulMem_Base<tc, 0,
             (outs QR:$qz, QR:$qu, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat, rm:$rm),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy$sat$rm",
             [(set QR:$qz, QR:$qu, GPRPIE:$rs1r,
                (op22 QR:$qx, QR:$qy, GPRPIE:$rs1, timm:$sat, timm:$rm))],
             /*v22=*/1> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // ESPV 3.0 encoding.
  // _3P0 mem form puts $rs1 first: leave unmarked (see ESP_VAddSubLdIncp).
  def _3P0 : ESP_VMulLdStIncp_3P0<tc, /*st=*/0, mnemonic>;
}

multiclass ESP_VMulStIncp<bits<2> tc, string mnemonic, SDPatternOperator op,
                          SDPatternOperator op22> {
  // v22 = 0: ESPV 2.1 encoding (SAR input, patterned).
  let isCommutable = 1 in
  def "" : ESP_VMulMem_Base<tc, 1,
             (outs QR:$qz, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, SARReg:$sar_in),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy",
             [(set QR:$qz, GPRPIE:$rs1r,
                (op QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, i32:$sar_in))], /*v22=*/0> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat + rm instead of SAR).
  let isCommutable = 1 in
  def _2P2 : ESP_VMulMem_Base<tc, 1,
             (outs QR:$qz, GPRPIE:$rs1r),
             (ins QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, sat:$sat, rm:$rm),
             mnemonic # "\t $qu, $rs1, $qz, $qx, $qy$sat$rm",
             [(set QR:$qz, GPRPIE:$rs1r,
                (op22 QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, timm:$sat, timm:$rm))],
             /*v22=*/1> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VMulLdStIncp_3P0<tc, /*st=*/1, mnemonic>;
}

defm ESP_VMUL_S8  : ESP_VMulP<0b01, "esp.vmul.s8",  int_riscv_esp_vmul_s8,
                              riscv_esp_vmul_s8_pie22_m_node,  /*sar_rc=*/1>;
defm ESP_VMUL_S16 : ESP_VMulP<0b11, "esp.vmul.s16", int_riscv_esp_vmul_s16,
                              riscv_esp_vmul_s16_pie22_m_node, /*sar_rc=*/0>;
defm ESP_VMUL_U8  : ESP_VMulP<0b00, "esp.vmul.u8",  int_riscv_esp_vmul_u8,
                              riscv_esp_vmul_u8_pie22_m_node,  /*sar_rc=*/1>;
defm ESP_VMUL_U16 : ESP_VMulP<0b10, "esp.vmul.u16", int_riscv_esp_vmul_u16,
                              riscv_esp_vmul_u16_pie22_m_node, /*sar_rc=*/0>;

defm ESP_VMUL_S8_LD_INCP  : ESP_VMulLdIncp<0b01, "esp.vmul.s8.ld.incp",  int_riscv_esp_vmul_s8_ld_incp,
                                           riscv_esp_vmul_s8_ld_incp_pie22_m>;
defm ESP_VMUL_S16_LD_INCP : ESP_VMulLdIncp<0b11, "esp.vmul.s16.ld.incp", int_riscv_esp_vmul_s16_ld_incp,
                                           riscv_esp_vmul_s16_ld_incp_pie22_m>;
defm ESP_VMUL_U8_LD_INCP  : ESP_VMulLdIncp<0b00, "esp.vmul.u8.ld.incp",  int_riscv_esp_vmul_u8_ld_incp,
                                           riscv_esp_vmul_u8_ld_incp_pie22_m>;
defm ESP_VMUL_U16_LD_INCP : ESP_VMulLdIncp<0b10, "esp.vmul.u16.ld.incp", int_riscv_esp_vmul_u16_ld_incp,
                                           riscv_esp_vmul_u16_ld_incp_pie22_m>;

defm ESP_VMUL_S8_ST_INCP  : ESP_VMulStIncp<0b01, "esp.vmul.s8.st.incp",  riscv_esp_vmul_s8_st_incp_m,
                                           riscv_esp_vmul_s8_st_incp_pie22_m>;
defm ESP_VMUL_S16_ST_INCP : ESP_VMulStIncp<0b11, "esp.vmul.s16.st.incp", riscv_esp_vmul_s16_st_incp_m,
                                           riscv_esp_vmul_s16_st_incp_pie22_m>;
defm ESP_VMUL_U8_ST_INCP  : ESP_VMulStIncp<0b00, "esp.vmul.u8.st.incp",  riscv_esp_vmul_u8_st_incp_m,
                                           riscv_esp_vmul_u8_st_incp_pie22_m>;
defm ESP_VMUL_U16_ST_INCP : ESP_VMulStIncp<0b10, "esp.vmul.u16.st.incp", riscv_esp_vmul_u16_st_incp_m,
                                           riscv_esp_vmul_u16_st_incp_pie22_m>;


def ESP_VMUL_S16_S8XS8: EspVInst<(outs QR:$qz, QR:$qv), (ins QR:$qx, QR:$qy, SARReg:$sar_in),
                   "esp.vmul.s16.s8xs8\t $qz, $qv, $qx, $qy", 
                   // SAR is explicit in intrinsic (SAR is input parameter, i32)
                   // Hardware automatically extracts SAR[5:0] for shift amount
                   // Pattern: use i32 instead of SARReg to match SDNode operand type
                   // LLVM will insert COPY instruction to convert GPR to SARReg
                   [(set QR:$qz, QR:$qv, (int_riscv_esp_vmul_s16_s8xs8 QR:$qx, QR:$qy, (i32 0), (i32 7), i32:$sar_in))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19-10} = 0b0011000001;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}


def ESP_VMUL_S32_S16XS16: EspVInst<(outs QR:$qz, QR:$qv), (ins QR:$qx, QR:$qy, SARReg:$sar_in),
                   "esp.vmul.s32.s16xs16\t $qz, $qv, $qx, $qy", 
                   // SAR is explicit in intrinsic (SAR is input parameter, i32)
                   // Hardware automatically extracts SAR[5:0] for shift amount
                   // Pattern: use i32 instead of SARReg to match SDNode operand type
                   // LLVM will insert COPY instruction to convert GPR to SARReg
                   [(set QR:$qz, QR:$qv, (int_riscv_esp_vmul_s32_s16xs16 QR:$qx, QR:$qy, (i32 0), (i32 7), i32:$sar_in))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19-10} = 0b0111000001;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}


// esp.vprelu (size bit {23} both versions), esp.vrelu (size bit {10} in 2.1,
// {25} in 2.2), esp.vsr (sign bit {9} in 2.1, {25} in 2.2) and the
// esp.vldbc.<w>.xp broadcasts (width code {28,27} in 2.1, {25,24} in 2.2:
// 8=0b00, 16=0b10, 32=0b01). 2.2 adds sat+rm for vprelu/vrelu, rm only for
// vsr, nothing for vldbc.xp. The vldbc.<w>.ip forms stay hand-written: their
// offset placement differs per width in 2.1.
class ESP_Vprelu_Base<bit tb, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qz),
              !if(v22, (ins GPRPIE:$rs1, QR:$qx, QR:$qy, sat:$sat, rm:$rm),
                       (ins GPRPIE:$rs1, QR:$qx, QR:$qy)),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<5> rs1;
  bits<3> qx;
  bits<3> qy;
  bits<1> sat;
  bits<3> rm;
  bits<3> qz;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = 1;
  let Inst{24} = v22;
  let Inst{23} = tb;
  let Inst{22} = !if(v22, sat{0}, 0);
  let Inst{21} = 1;
  let Inst{20} = v22;
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = !if(v22, 0, 1);
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12} = !if(v22, rm{2}, 0);
  let Inst{11} = !if(v22, rm{1}, 0);
  let Inst{10} = !if(v22, rm{0}, 0);
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011111;
}

class ESP_VPrelu_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qy, QR:$qx, GPRPIE:$rs1, sat:$sat, rm:$rm),
                    mnemonic # "\t $qz, $qy, $qx, $rs1$sat$rm", []> {
  bits<3> qz;
  bits<3> qy;
  bits<3> qx;
  bits<5> rs1;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = opc;
  let Inst{24} = sat{0};
  let Inst{23-19} = 0b11111;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = rm{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_Vprelu<bit tb, string mnemonic, SDPatternOperator op,
                      SDPatternOperator op22> {
  // v22 = 0: ESPV 2.1 encoding (unified intrinsic, sat/rm pinned to 0/7).
  def "" : ESP_Vprelu_Base<tb, mnemonic # "\t $qz, $qy, $qx, $rs1",
             [(set QR:$qz, (op QR:$qx, QR:$qy, GPRPIE:$rs1, (i32 0), (i32 7)))],
             /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (adds sat + rm operands).
  def _2P2 : ESP_Vprelu_Base<tb, mnemonic # "\t $qz, $qy, $qx, $rs1$sat$rm",
               [(set QR:$qz, (op22 QR:$qx, QR:$qy, GPRPIE:$rs1, timm:$sat,
                                   timm:$rm))], /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VPrelu_3P0<tb, mnemonic>;
}

class ESP_Vrelu_Base<bit tb, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qyr),
              !if(v22, (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qy, sat:$sat, rm:$rm),
                       (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qy)),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<5> rs1;
  bits<5> rs2;
  bits<3> qy;
  bits<1> sat;
  bits<3> rm;
  bits<3> qyr;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Constraints = "$qyr = $qy";
  let Inst{31} = 1;
  let Inst{30} = v22;
  let Inst{29} = 0;
  let Inst{28-26} = qy{2-0};
  let Inst{25} = !if(v22, tb, 1);
  let Inst{24} = !if(v22, sat{0}, 0);
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = 1;
  let Inst{13} = v22;
  let Inst{12} = !if(v22, rm{2}, 1);
  let Inst{11} = !if(v22, rm{1}, 1);
  let Inst{10} = !if(v22, rm{0}, tb);
  let Inst{9-7} = 0b000;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011011;
}

class ESP_VRelu_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qyr),
                    (ins QR:$qy, GPRPIE:$rs2, GPRPIE:$rs1, sat:$sat, rm:$rm),
                    mnemonic # "\t $qy, $rs2, $rs1$sat$rm", []> {
  bits<3> qy;
  bits<3> qyr;
  bits<5> rs2;
  bits<5> rs1;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qyr = $qy";
  let Inst{31-29} = 0b111;
  let Inst{28-26} = qy{2-0};
  let Inst{25} = opc;
  let Inst{24} = sat{0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = rm{2-0};
  let Inst{9-0} = 0b0110111111;
}

multiclass ESP_Vrelu<bit tb, string mnemonic, SDPatternOperator op,
                     SDPatternOperator op22> {
  // v22 = 0: ESPV 2.1 encoding (unified intrinsic, sat/rm pinned to 0/7).
  def "" : ESP_Vrelu_Base<tb, mnemonic # "\t $qy, $rs2, $rs1",
             [(set QR:$qyr, (op QR:$qy, GPRPIE:$rs1, GPRPIE:$rs2, (i32 0),
                                (i32 7)))], /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (adds sat + rm operands).
  def _2P2 : ESP_Vrelu_Base<tb, mnemonic # "\t $qy, $rs2, $rs1$sat$rm",
               [(set QR:$qyr, (op22 QR:$qy, GPRPIE:$rs1, GPRPIE:$rs2, timm:$sat,
                                    timm:$rm))], /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VRelu_3P0<tb, mnemonic>;
}

class ESP_Vsr_Base<bit tb, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qu),
              !if(v22, (ins QR:$qy, rm:$rm), (ins QR:$qy, SARReg:$sar_in)),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qy;
  bits<3> rm;
  bits<3> qu;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25} = !if(v22, tb, 0);
  let Inst{24} = !if(v22, rm{2}, 0);
  let Inst{23} = 0;
  let Inst{22} = !if(v22, rm{1}, 0);
  let Inst{21} = !if(v22, rm{0}, 0);
  let Inst{20} = v22;
  let Inst{19} = 0;
  let Inst{18} = 1;
  let Inst{17-14} = 0b0000;
  let Inst{13} = v22;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = !if(v22, 0, tb);
  let Inst{8} = !if(v22, 0, 1);
  let Inst{7} = 0;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-0} = 0b11011;
}

class ESP_VSr32_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu),
                    (ins QR:$qy, rm:$rm),
                    mnemonic # "\t $qu, $qy$rm", []> {
  bits<3> qu;
  bits<3> qy;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b011;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0111001;
  let Inst{18} = opc;
  let Inst{17-15} = rm{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_Vsr<bit tb, string mnemonic, SDPatternOperator op,
                   SDPatternOperator op22> {
  // v22 = 0: ESPV 2.1 encoding (explicit SAR input; unified intrinsic with rm
  // pinned to 7).
  def "" : ESP_Vsr_Base<tb, mnemonic # "\t $qu, $qy",
             [(set QR:$qu, (op QR:$qy, SARReg:$sar_in, (i32 7)))], /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (rm operand instead of SAR).
  def _2P2 : ESP_Vsr_Base<tb, mnemonic # "\t $qu, $qy$rm",
               [(set QR:$qu, (op22 QR:$qy, timm:$rm))], /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VSr32_3P0<tb, mnemonic>;
}

class ESP_VldbcXp_Base<bits<2> wc, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<5> rs2;
  bits<5> rs1;
  bits<3> qu;
  bits<5> rs1r;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = v22;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = !if(v22, 0, 1);
  let Inst{30} = v22;
  let Inst{29} = 0;
  let Inst{28} = !if(v22, 0, wc{1});
  let Inst{27} = !if(v22, 0, wc{0});
  let Inst{26} = !if(v22, 0, 1);
  let Inst{25} = !if(v22, wc{1}, 1);
  let Inst{24} = !if(v22, wc{0}, 0);
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = v22;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = 1;
  let Inst{13} = v22;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = v22;
  let Inst{8-7} = 0b00;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

class ESP_VLdStXp_3P0<bits<4> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, GPRPIE:$rs2)),
                    mnemonic # "\t $qu, $rs1, $rs2", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = 0b00;
  let Inst{29} = opc{3};
  let Inst{28-24} = 0b11100;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = opc{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VldbcXp<bits<2> wc, string mnemonic, SDPatternOperator op> {
  // v22 = 0: ESPV 2.1 encoding (patterned; width code at {28,27}).
  def "" : ESP_VldbcXp_Base<wc, mnemonic # "\t $qu, $rs1, $rs2",
             [(set QR:$qu, GPRPIE:$rs1r, (op GPRPIE:$rs1, GPRPIE:$rs2))],
             /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (width code at {25,24}).
  def _2P2 : ESP_VldbcXp_Base<wc, mnemonic # "\t $qu, $rs1, $rs2", [],
               /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VLdStXp_3P0<{1, wc, 0}, /*st=*/0, mnemonic>;
}

defm ESP_VPRELU_S8  : ESP_Vprelu<0, "esp.vprelu.s8",  int_riscv_esp_vprelu_s8,
                                 riscv_esp_vprelu_s8_pie22_m>;
defm ESP_VPRELU_S16 : ESP_Vprelu<1, "esp.vprelu.s16", int_riscv_esp_vprelu_s16,
                                 riscv_esp_vprelu_s16_pie22_m>;
defm ESP_VRELU_S8   : ESP_Vrelu<0, "esp.vrelu.s8",  int_riscv_esp_vrelu_s8,
                                riscv_esp_vrelu_s8_pie22_m>;
defm ESP_VRELU_S16  : ESP_Vrelu<1, "esp.vrelu.s16", int_riscv_esp_vrelu_s16,
                                riscv_esp_vrelu_s16_pie22_m>;
defm ESP_VSR_S32    : ESP_Vsr<1, "esp.vsr.s32", int_riscv_esp_vsr_s32,
                              riscv_esp_vsr_s32_pie22_m>;
defm ESP_VSR_U32    : ESP_Vsr<0, "esp.vsr.u32", int_riscv_esp_vsr_u32,
                              riscv_esp_vsr_u32_pie22_m>;
defm ESP_VLDBC_8_XP  : ESP_VldbcXp<0b00, "esp.vldbc.8.xp",  riscv_esp_vldbc_8_xp_m>;
defm ESP_VLDBC_16_XP : ESP_VldbcXp<0b10, "esp.vldbc.16.xp", riscv_esp_vldbc_16_xp_m>;
defm ESP_VLDBC_32_XP : ESP_VldbcXp<0b01, "esp.vldbc.32.xp", riscv_esp_vldbc_32_xp_m>;

// esp.v{s,ss}adds/ssubs saturating vector add/sub. The four size/sign variants
// and the add-vs-sub choice are all one format: in 2.1 {28}=size (1=16,0=8),
// {27}=sign (1=signed), {26}=add/sub (0=add,1=sub). In 2.2 {26} becomes the sat
// bit and add/sub moves to {10}; the opcode tail also changes. One multiclass
// emits both the 2.1 (patterned) and 2.2 (sat, side-effecting) records.
class ESP_VSaddSub_Base<bits<1> sz, bits<1> sgn, bits<1> as, string asmstr,
                        list<dag> pat, bit v22>
    : EspBase<(outs QR:$qv),
              !if(v22, (ins GPRPIE:$rs1, QR:$qx, sat:$sat),
                       (ins GPRPIE:$rs1, QR:$qx)),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<5> rs1;
  bits<3> qx;
  bits<1> sat;
  bits<3> qv;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31-29} = qx{2-0};
  let Inst{28} = sz;
  let Inst{27} = sgn;
  let Inst{26} = !if(v22, sat{0}, as);
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = 0;
  let Inst{13} = v22;
  let Inst{12-11} = 0b00;
  let Inst{10} = !if(v22, as, 0);
  let Inst{9} = !if(v22, 0, 1);
  let Inst{8} = v22;
  let Inst{7} = 0;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

class ESP_VSaddsSsubs_3P0<bits<3> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qv),
                    (ins QR:$qx, GPRPIE:$rs1, sat:$sat),
                    mnemonic # "\t $qv, $qx, $rs1$sat", []> {
  bits<3> qv;
  bits<3> qx;
  bits<5> rs1;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-24} = 0b01100;
  let Inst{23} = opc{2};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-10} = 0b10011;
  let Inst{9} = opc{1};
  let Inst{8} = sat{0};
  let Inst{7} = opc{0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VSaddSub<bits<1> sz, bits<1> sgn, bits<1> as, string mnemonic,
                        SDPatternOperator op, SDPatternOperator op22> {
  // v22 = 0: ESPV 2.1 encoding (add/sub in {26}; unified intrinsic, sat
  // pinned to 0).
  def "" : ESP_VSaddSub_Base<sz, sgn, as, mnemonic # "\t $qv, $qx, $rs1",
             [(set QR:$qv, (op QR:$qx, GPRPIE:$rs1, (i32 0)))], /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (sat in {26}, add/sub moved to {10}).
  def _2P2 : ESP_VSaddSub_Base<sz, sgn, as,
               mnemonic # "\t $qv, $qx, $rs1$sat",
               [(set QR:$qv, (op22 QR:$qx, GPRPIE:$rs1, timm:$sat))], /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VSaddsSsubs_3P0<{sz, sgn, as}, mnemonic>;
}

defm ESP_VSADDS_S16 : ESP_VSaddSub<1, 1, 0, "esp.vsadds.s16", int_riscv_esp_vsadds_s16,
                                   riscv_esp_vsadds_s16_pie22_m>;
defm ESP_VSADDS_S8  : ESP_VSaddSub<0, 1, 0, "esp.vsadds.s8",  int_riscv_esp_vsadds_s8,
                                   riscv_esp_vsadds_s8_pie22_m>;
defm ESP_VSADDS_U16 : ESP_VSaddSub<1, 0, 0, "esp.vsadds.u16", int_riscv_esp_vsadds_u16,
                                   riscv_esp_vsadds_u16_pie22_m>;
defm ESP_VSADDS_U8  : ESP_VSaddSub<0, 0, 0, "esp.vsadds.u8",  int_riscv_esp_vsadds_u8,
                                   riscv_esp_vsadds_u8_pie22_m>;
defm ESP_VSSUBS_S16 : ESP_VSaddSub<1, 1, 1, "esp.vssubs.s16", int_riscv_esp_vssubs_s16,
                                   riscv_esp_vssubs_s16_pie22_m>;
defm ESP_VSSUBS_S8  : ESP_VSaddSub<0, 1, 1, "esp.vssubs.s8",  int_riscv_esp_vssubs_s8,
                                   riscv_esp_vssubs_s8_pie22_m>;
defm ESP_VSSUBS_U16 : ESP_VSaddSub<1, 0, 1, "esp.vssubs.u16", int_riscv_esp_vssubs_u16,
                                   riscv_esp_vssubs_u16_pie22_m>;
defm ESP_VSSUBS_U8  : ESP_VSaddSub<0, 0, 1, "esp.vssubs.u8",  int_riscv_esp_vssubs_u8,
                                   riscv_esp_vssubs_u8_pie22_m>;

let usesCustomInserter = 1 in 
def ESP_VSADDS_S16_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vsadds_s16_p $qv, $qx, $rs1",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSADDS_S8_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vsadds_s8_p $qv, $qx, $rs1",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSADDS_U16_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vsadds_u16_p $qv, $qx, $rs1",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSADDS_U8_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vsadds_u8_p $qv, $qx, $rs1",
			[]>;

// esp.vsat.<type>. The same 3-bit type blob as esp.max/min.a (S16=0b110,
// S32=0b101, S8=0b010, U16=0b100, U32=0b001, U8=0b000), at {12,11,10} in 2.1
// and {28,27,26} in 2.2. No sat operand; versions differ otherwise only in
// fixed opcode bits and hasSideEffects.
class ESP_Vsat_Base<bits<3> tv, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qz), (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qx), asmstr,
              pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<5> rs1;
  bits<5> rs2;
  bits<3> qx;
  bits<3> qz;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31-29} = qx{2-0};
  let Inst{28} = !if(v22, tv{2}, 1);
  let Inst{27} = !if(v22, tv{1}, 1);
  let Inst{26} = !if(v22, tv{0}, 0);
  let Inst{25} = v22;
  let Inst{24} = 0;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = !if(v22, 0, 1);
  let Inst{13} = 0;
  let Inst{12} = !if(v22, 1, tv{2});
  let Inst{11} = !if(v22, 0, tv{1});
  let Inst{10} = !if(v22, 0, tv{0});
  let Inst{9-7} = qz{2-0};
  let Inst{6} = 0;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-3} = 0b11;
  let Inst{2} = v22;
  let Inst{1-0} = 0b11;
}

class ESP_VSat_3P0<bits<3> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, GPRPIE:$rs1, GPRPIE:$rs2),
                    mnemonic # "\t $qz, $qx, $rs1, $rs2", []> {
  bits<3> qz;
  bits<3> qx;
  bits<5> rs1;
  bits<5> rs2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-24} = 0b01100;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = opc{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_Vsat<bits<3> tv, string mnemonic, SDPatternOperator op> {
  // Both versions select through the same intrinsic.
  defvar pat = [(set QR:$qz, (op QR:$qx, GPRPIE:$rs1, GPRPIE:$rs2))];
  // v22 = 0: ESPV 2.1 encoding.
  def "" : ESP_Vsat_Base<tv, mnemonic # "\t $qz, $qx, $rs1, $rs2", pat,
             /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding.
  def _2P2 : ESP_Vsat_Base<tv, mnemonic # "\t $qz, $qx, $rs1, $rs2", pat,
               /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VSat_3P0<tv, mnemonic>;
}

defm ESP_VSAT_S8  : ESP_Vsat<0b010, "esp.vsat.s8",  int_riscv_esp_vsat_s8>;
defm ESP_VSAT_S16 : ESP_Vsat<0b110, "esp.vsat.s16", int_riscv_esp_vsat_s16>;
defm ESP_VSAT_S32 : ESP_Vsat<0b101, "esp.vsat.s32", int_riscv_esp_vsat_s32>;
defm ESP_VSAT_U8  : ESP_Vsat<0b000, "esp.vsat.u8",  int_riscv_esp_vsat_u8>;
defm ESP_VSAT_U16 : ESP_Vsat<0b100, "esp.vsat.u16", int_riscv_esp_vsat_u16>;
defm ESP_VSAT_U32 : ESP_Vsat<0b001, "esp.vsat.u32", int_riscv_esp_vsat_u32>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_S16_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vssubs_s16_p $qv, $qx, $rs1",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_S8_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vssubs_s8_p $qv, $qx, $rs1",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_U16_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vssubs_u16_p $qv, $qx, $rs1",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_U8_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, imm8:$qv),
				"!esp_vssubs_u8_p $qv, $qx, $rs1",
			[]>;

def ESP_VSUB_S16_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vsub_s16_p $qv, $qx, $qy",
			[]>;

def ESP_VSUB_S16_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vsub_s16_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VSUB_S16_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vsub_s16_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VSUB_S32_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vsub_s32_p $qv, $qx, $qy",
			[]>;

def ESP_VSUB_S32_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vsub_s32_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VSUB_S32_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vsub_s32_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VSUB_S8_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vsub_s8_p $qv, $qx, $qy",
			[]>;

def ESP_VSUB_S8_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vsub_s8_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VSUB_S8_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vsub_s8_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VSUB_U16_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vsub_u16_p $qv, $qx, $qy",
			[]>;

def ESP_VSUB_U16_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vsub_u16_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VSUB_U16_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vsub_u16_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VSUB_U32_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vsub_u32_p $qv, $qx, $qy",
			[]>;

def ESP_VSUB_U32_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vsub_u32_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VSUB_U32_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vsub_u32_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


def ESP_VSUB_U8_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qv),
				"!esp_vsub_u8_p $qv, $qx, $qy",
			[]>;

def ESP_VSUB_U8_LD_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, imm8:$qv, imm8:$qu),
				"!esp_vsub_u8_ld_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;

def ESP_VSUB_U8_ST_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, imm8:$qv),
				"!esp_vsub_u8_st_incp_p $qu, $rs1, $qv, $qx, $qy",
			[]>;


// Shared encoding for the esp.{add,sub}x{2,4} shift-add/sub shifters. All four
// share one 32-bit format and differ only in the {30,27,26} opcode selector,
// passed as `op`. The 2.1 and 2.2 forms of each differ only in the
// DecoderNamespace/predicate (DecoderNS + Requires on each def) and
// hasSideEffects, so everything else lives here once.
class ESP_ShiftAddSub_Base<bits<3> op, string asmstr, string DecoderNS>
    : EspBase<(outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2), asmstr, [], DecoderNS> {
  bits<5> rs1;
  bits<5> rs2;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;

  let Inst{31} = 0;
  let Inst{30} = op{2};
  let Inst{29-28} = 0b00;
  let Inst{27} = op{1};
  let Inst{26} = op{0};
  let Inst{25} = 0;
  let Inst{24-20} = rs2{4-0};
  let Inst{19-15} = rs1{4-0};
  let Inst{14-12} = 0b000;
  let Inst{11-7} = rd{4-0};
  let Inst{6-0} = 0b0110011;
}

// One `defm` emits both the 2.1 (ESP_<NAME>) and 2.2 (ESP_<NAME>_2P2) records.
// They share the encoding above and differ only in DecoderNamespace/predicate
// and hasSideEffects. The 2.2 intrinsic isel goes through the separate
// ESP_<NAME>_2P2_P pseudos defined further below.
class ESP_AddxSubx_3P0<bits<3> opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPR:$rd),
                    (ins GPR:$rs1, GPR:$rs2),
                    mnemonic # "\t $rd, $rs1, $rs2", []> {
  bits<5> rd;
  bits<5> rs1;
  bits<5> rs2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31} = 0;
  let Inst{30} = opc{2};
  let Inst{29-28} = 0b00;
  let Inst{27-26} = opc{1-0};
  let Inst{25} = 0;
  let Inst{24-20} = rs2{4-0};
  let Inst{19-15} = rs1{4-0};
  let Inst{14-12} = 0b000;
  let Inst{11-7} = rd{4-0};
  let Inst{6-0} = 0b0110011;
}

multiclass ESP_ShiftAddSub<bits<3> op, string mnemonic> {
  def "" : ESP_ShiftAddSub_Base<op, mnemonic # "\t $rd, $rs1, $rs2", "ESPV2P1">,
           Requires<[HasVendorXespv2p1]> {
    let hasSideEffects = 0;
  }
  def _2P2 : ESP_ShiftAddSub_Base<op, mnemonic # "\t $rd, $rs1, $rs2", "ESPV2P2">,
             Requires<[HasVendorXespv2p2]> {
    let hasSideEffects = 1;
  }
  // ESPV 3.0 encoding.
  def _3P0 : ESP_AddxSubx_3P0<op, mnemonic>;
}

defm ESP_ADDX2 : ESP_ShiftAddSub<0b001, "esp.addx2">;
defm ESP_ADDX4 : ESP_ShiftAddSub<0b010, "esp.addx4">;
defm ESP_SUBX2 : ESP_ShiftAddSub<0b101, "esp.subx2">;
defm ESP_SUBX4 : ESP_ShiftAddSub<0b110, "esp.subx4">;

def ESP_SAT: EspVInst<(outs GPR:$rsdr), (ins GPR:$rs0, GPR:$rs1, GPR:$rsd),
                   "esp.sat\t $rsd, $rs0, $rs1", []>
{
  bits<5> rs0;
  bits<5> rs1;
  bits<5> rsd;
  bits<5> rsdr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  // esp.sat belongs to ESP-DSP as well as ESPV 2.1; make it assemble under
  // either extension (overrides the EspVInst default of xespv2p1-only).
  let Predicates = [HasVendorEspSAT];

  let Constraints = "$rsdr = $rsd";
  
  let Inst{31-25} = 0b0100000;
  let Inst{24-20} = rsd{4-0};
  let Inst{19-15} = rs1{4-0};
  let Inst{14-12} = 0b010;
  let Inst{11-7} = rs0{4-0};
  let Inst{6-0} = 0b0110011;
}

def ESP_ANDQ: EspVInst<(outs QR:$qz), (ins QR:$qx, QR:$qy),
                   "esp.andq\t $qz, $qx, $qy", 
                   [(set QR:$qz, (int_riscv_esp_andq QR:$qx, QR:$qy))]> 
{
  let isCommutable = 1;
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-10} = 0b0000000100001000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_NOTQ: EspVInst<(outs QR:$qz), (ins QR:$qx),
                   "esp.notq\t $qz, $qx", 
                   [(set QR:$qz, (int_riscv_esp_notq QR:$qx))]> 
{
  bits<3> qx;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-10} = 0b0000000000110001000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_ORQ: EspVInst<(outs QR:$qz), (ins QR:$qx, QR:$qy),
                   "esp.orq\t $qz, $qx, $qy", 
                   [(set QR:$qz, (int_riscv_esp_orq QR:$qx, QR:$qy))]> 
{
  let isCommutable = 1;
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-10} = 0b0000000000001000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_XORQ: EspVInst<(outs QR:$qz), (ins QR:$qx, QR:$qy),
                   "esp.xorq\t $qz, $qx, $qy", 
                   [(set QR:$qz, (int_riscv_esp_xorq QR:$qx, QR:$qy))]> 
{
  let isCommutable = 1;
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-10} = 0b0000000010001000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}

// esp.vcmp.{eq,gt,lt}. Plain-only family. The comparison is a 2-bit code cc at
// {18,17} (EQ=0b00, GT=0b10, LT=0b01), identical in 2.1 and 2.2. The element
// type is a 4-bit blob tv = bits {16,15,12,11}; 2.2 reuses the same blob but
// bit {12} is fixed 0 there (tv{1} unused). 2.2 carries no sat operand and
// differs from 2.1 only in fixed opcode bits and hasSideEffects.
class ESP_VCmp_Base<bits<2> cc, bits<4> tv, string asmstr, list<dag> pat,
                    bit v22>
    : EspBase<(outs QR:$qz), (ins QR:$qx, QR:$qy), asmstr, pat,
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = v22;
  let Inst{24} = v22;
  let Inst{23} = 0;
  let Inst{22} = v22;
  let Inst{21-19} = 0b000;
  let Inst{18} = cc{1};
  let Inst{17} = cc{0};
  let Inst{16} = tv{3};
  let Inst{15} = tv{2};
  let Inst{14} = 0;
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12} = !if(v22, 0, tv{1});
  let Inst{11} = tv{0};
  let Inst{10} = !if(v22, 0, 1);
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011111;
}

// pat22 = 1: the 2.2 form selects through the same intrinsic as 2.1 (the
// eq/gt unsigned forms keep a 2.1-only _m intrinsic).
multiclass ESP_VCmp<bits<2> cc, bits<4> tv, bits<6> op3, string mnemonic,
                    SDPatternOperator op, bit pat22 = 0, bit comm = 0> {
  defvar pat = [(set QR:$qz, (op QR:$qx, QR:$qy))];
  // v22 = 0: ESPV 2.1 encoding (patterned).
  let isCommutable = comm in
  def "" : ESP_VCmp_Base<cc, tv, mnemonic # "\t $qz, $qx, $qy", pat,
             /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding.
  let isCommutable = comm in
  def _2P2 : ESP_VCmp_Base<cc, tv, mnemonic # "\t $qz, $qx, $qy",
               !if(pat22, pat, []), /*v22=*/1>;
  // ESPV 3.0 encoding (irregular type code op3).
  let isCommutable = comm in
  def _3P0 : ESP_VBinary_3P0<op3, mnemonic>;
}

defm ESP_VCMP_EQ_S8  : ESP_VCmp<0b00, 0b0110, /*op3=*/0b000001, "esp.vcmp.eq.s8",  int_riscv_esp_vcmp_eq_s8, /*pat22=*/1, /*comm=*/1>;
defm ESP_VCMP_EQ_S16 : ESP_VCmp<0b00, 0b1110, /*op3=*/0b000011, "esp.vcmp.eq.s16", int_riscv_esp_vcmp_eq_s16, /*pat22=*/1, /*comm=*/1>;
defm ESP_VCMP_EQ_S32 : ESP_VCmp<0b00, 0b1001, /*op3=*/0b001001, "esp.vcmp.eq.s32", int_riscv_esp_vcmp_eq_s32, /*pat22=*/1, /*comm=*/1>;
defm ESP_VCMP_EQ_U8  : ESP_VCmp<0b00, 0b0010, /*op3=*/0b000000, "esp.vcmp.eq.u8",  int_riscv_esp_vcmp_eq_u8_m, /*pat22=*/0, /*comm=*/1>;
defm ESP_VCMP_EQ_U16 : ESP_VCmp<0b00, 0b1010, /*op3=*/0b000010, "esp.vcmp.eq.u16", int_riscv_esp_vcmp_eq_u16_m, /*pat22=*/0, /*comm=*/1>;
defm ESP_VCMP_EQ_U32 : ESP_VCmp<0b00, 0b0001, /*op3=*/0b001000, "esp.vcmp.eq.u32", int_riscv_esp_vcmp_eq_u32_m, /*pat22=*/0, /*comm=*/1>;
defm ESP_VCMP_GT_S8  : ESP_VCmp<0b10, 0b0110, /*op3=*/0b100001, "esp.vcmp.gt.s8",  int_riscv_esp_vcmp_gt_s8, /*pat22=*/1>;
defm ESP_VCMP_GT_S16 : ESP_VCmp<0b10, 0b1110, /*op3=*/0b100011, "esp.vcmp.gt.s16", int_riscv_esp_vcmp_gt_s16, /*pat22=*/1>;
defm ESP_VCMP_GT_S32 : ESP_VCmp<0b10, 0b1001, /*op3=*/0b001101, "esp.vcmp.gt.s32", int_riscv_esp_vcmp_gt_s32, /*pat22=*/1>;
defm ESP_VCMP_GT_U8  : ESP_VCmp<0b10, 0b0010, /*op3=*/0b100000, "esp.vcmp.gt.u8",  int_riscv_esp_vcmp_gt_u8_m>;
defm ESP_VCMP_GT_U16 : ESP_VCmp<0b10, 0b1010, /*op3=*/0b100010, "esp.vcmp.gt.u16", int_riscv_esp_vcmp_gt_u16_m>;
defm ESP_VCMP_GT_U32 : ESP_VCmp<0b10, 0b0001, /*op3=*/0b001100, "esp.vcmp.gt.u32", int_riscv_esp_vcmp_gt_u32_m>;
defm ESP_VCMP_LT_S8  : ESP_VCmp<0b01, 0b0110, /*op3=*/0b000101, "esp.vcmp.lt.s8",  int_riscv_esp_vcmp_lt_s8, /*pat22=*/1>;
defm ESP_VCMP_LT_S16 : ESP_VCmp<0b01, 0b1110, /*op3=*/0b000111, "esp.vcmp.lt.s16", int_riscv_esp_vcmp_lt_s16, /*pat22=*/1>;
defm ESP_VCMP_LT_S32 : ESP_VCmp<0b01, 0b1001, /*op3=*/0b001011, "esp.vcmp.lt.s32", int_riscv_esp_vcmp_lt_s32, /*pat22=*/1>;
defm ESP_VCMP_LT_U8  : ESP_VCmp<0b01, 0b0010, /*op3=*/0b000100, "esp.vcmp.lt.u8",  int_riscv_esp_vcmp_lt_u8, /*pat22=*/1>;
defm ESP_VCMP_LT_U16 : ESP_VCmp<0b01, 0b1010, /*op3=*/0b000110, "esp.vcmp.lt.u16", int_riscv_esp_vcmp_lt_u16, /*pat22=*/1>;
defm ESP_VCMP_LT_U32 : ESP_VCmp<0b01, 0b0001, /*op3=*/0b001010, "esp.vcmp.lt.u32", int_riscv_esp_vcmp_lt_u32, /*pat22=*/1>;

let usesCustomInserter = 1 in 
def ESP_VCMP_EQ_U16_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qz),
				"!esp_vcmp_eq_u16_p $qz, $qx, $qy",
			[(int_riscv_esp_vcmp_eq_u16 timm:$qx, timm:$qy, timm:$qz)]>;

let usesCustomInserter = 1 in 
def ESP_VCMP_EQ_U32_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qz),
				"!esp_vcmp_eq_u32_p $qz, $qx, $qy",
			[(int_riscv_esp_vcmp_eq_u32 timm:$qx, timm:$qy, timm:$qz)]>;

let usesCustomInserter = 1 in 
def ESP_VCMP_EQ_U8_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qz),
				"!esp_vcmp_eq_u8_p $qz, $qx, $qy",
			[(int_riscv_esp_vcmp_eq_u8 timm:$qx, timm:$qy, timm:$qz)]>;

let usesCustomInserter = 1 in 
def ESP_VCMP_GT_U16_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qz),
				"!esp_vcmp_gt_u16_p $qz, $qx, $qy",
			[(int_riscv_esp_vcmp_gt_u16 timm:$qx, timm:$qy, timm:$qz)]>;

let usesCustomInserter = 1 in 
def ESP_VCMP_GT_U32_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qz),
				"!esp_vcmp_gt_u32_p $qz, $qx, $qy",
			[(int_riscv_esp_vcmp_gt_u32 timm:$qx, timm:$qy, timm:$qz)]>;

let usesCustomInserter = 1 in 
def ESP_VCMP_GT_U8_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, imm8:$qz),
				"!esp_vcmp_gt_u8_p $qz, $qx, $qy",
			[(int_riscv_esp_vcmp_gt_u8 timm:$qx, timm:$qy, timm:$qz)]>;

// esp.mov.<type>.qacc. A 2-bit {size,sign} code at {22,21} in 2.1 but {9,8}
// in 2.2. Each defm emits the isCodeGenOnly codegen record (phantom QACC half
// outs, untied), the assembly-only _MC record, and the _2P2 record.
class ESP_MovQacc_Base<bits<2> tc, dag outs, string asmstr, bit v22>
    : EspBase<outs, (ins QR:$qu), asmstr, [],
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qu;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31} = v22;
  let Inst{30-29} = 0b00;
  let Inst{28} = !if(v22, 0, 1);
  let Inst{27-23} = 0b00000;
  let Inst{22} = !if(v22, 0, tc{1});
  let Inst{21} = !if(v22, 0, tc{0});
  let Inst{20-13} = 0b00000000;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = !if(v22, tc{1}, 0);
  let Inst{8} = !if(v22, tc{0}, 0);
  let Inst{7} = 0;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011011;
}

class ESP_MovQacc_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs),
                    (ins QR:$qu),
                    mnemonic # "\t $qu", []> {
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-19} = 0b1010010111001;
  let Inst{18-17} = opc{1-0};
  let Inst{16-13} = 0b0001;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_MovQacc<bits<2> tc, string mnemonic> {
  // v22 = 0: ESPV 2.1 encoding (codegen form with phantom QACC outs).
  def "" : ESP_MovQacc_Base<tc, VMulasQaccOuts, mnemonic # "\t $qu",
             /*v22=*/0> {
    let isCodeGenOnly = 1;
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_MovQacc_Base<tc, (outs), mnemonic # "\t $qu", /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (type code moved to {9,8}).
  def _2P2 : ESP_MovQacc_Base<tc, (outs), mnemonic # "\t $qu", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_MovQacc_3P0<tc, mnemonic>;
}

defm ESP_MOV_S8_QACC  : ESP_MovQacc<0b01, "esp.mov.s8.qacc">;
defm ESP_MOV_S16_QACC : ESP_MovQacc<0b11, "esp.mov.s16.qacc">;
defm ESP_MOV_U8_QACC  : ESP_MovQacc<0b00, "esp.mov.u8.qacc">;
defm ESP_MOV_U16_QACC : ESP_MovQacc<0b10, "esp.mov.u16.qacc">;


def ESP_MOVI_16_A: EspVInst<(outs GPRPIE:$rd), (ins QR:$qy, select_16:$sel16),
                   "esp.movi.16.a\t $qy, $rd, $sel16", 
                   [(set i32:$rd, (int_riscv_esp_movi_16_a QR:$qy, (i32 imm:$sel16)))]> 
{
  bits<3> qy;
  bits<4> sel16;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0011000;
  let Inst{18-15} = sel16{3-0};
  let Inst{14-11} = 0b0000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_MOVI_16_Q: EspVInst<(outs QR:$qy), (ins QR:$qy_in, GPRPIE:$rs1, select_16:$sel16),
                   "esp.movi.16.q\t $qy, $rs1, $sel16", 
                   // Intrinsic signature: (v8i16 qy_in, i32 sel16, i32 rs1) -> v8i16
                   // Instruction: ESP.MOVI.16.Q qy, rs1, sel16
                   // Parameter order in pattern: (qy_in, sel16, rs1) matches intrinsic signature
                   // Instruction uses: (qy_in, rs1, sel16) - note: rs1 and sel16 are swapped in instruction
                   [(set v8i16:$qy, (int_riscv_esp_movi_16_q QR:$qy_in, (i32 imm:$sel16), GPRPIE:$rs1))]> 
{
  bits<5> rs1;
  bits<4> sel16;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  // Add constraint: output register is the same as the input register
  let Constraints = "$qy = $qy_in";
  
  // Keep existing bit encoding
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0011100;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0000;
  let Inst{10-7} = sel16{3-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_MOVI_32_A: EspVInst<(outs GPRPIE:$rd), (ins QR:$qy, select_4:$sel4),
                   "esp.movi.32.a\t $qy, $rd, $sel4", 
                   [(set i32:$rd, (int_riscv_esp_movi_32_a QR:$qy, (i32 imm:$sel4)))]> 
{
  bits<3> qy;
  bits<2> sel4;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b001;
  let Inst{22} = sel4{1};
  let Inst{21-19} = 0b000;
  let Inst{18} = sel4{0};
  let Inst{17-11} = 0b0000000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_MOVI_32_Q: EspVInst<(outs QR:$qy), (ins QR:$qy_in, GPRPIE:$rs1, select_4:$sel4),
                   "esp.movi.32.q\t $qy, $rs1, $sel4", 
                   // Intrinsic signature: (v4i32 qy_in, i32 sel4, i32 rs1) -> v4i32
                   // Instruction: ESP.MOVI.32.Q qy, rs1, sel4
                   // Parameter order in pattern: (qy_in, sel4, rs1) matches intrinsic signature
                   // Instruction uses: (qy_in, rs1, sel4) - note: rs1 and sel4 are swapped in instruction
                   [(set v4i32:$qy, (int_riscv_esp_movi_32_q QR:$qy_in, (i32 imm:$sel4), GPRPIE:$rs1))]> 
{
  bits<5> rs1;
  bits<2> sel4;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qy = $qy_in";
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0010010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0000;
  let Inst{10-9} = sel4{1-0};
  let Inst{8-0} = 0b001011111;
}


def ESP_MOVI_8_A: EspVInst<(outs GPRPIE:$rd), (ins QR:$qy, select_16:$sel16),
                   "esp.movi.8.a\t $qy, $rd, $sel16", 
                   [(set i32:$rd, (int_riscv_esp_movi_8_a QR:$qy, (i32 imm:$sel16)))]> 
{
  bits<3> qy;
  bits<4> sel16;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0010000;
  let Inst{18-15} = sel16{3-0};
  let Inst{14-11} = 0b0000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}


def ESP_MOVI_8_Q: EspVInst<(outs QR:$qy), (ins QR:$qy_in, GPRPIE:$rs1, select_16:$sel16),
                   "esp.movi.8.q\t $qy, $rs1, $sel16", 
                   // Intrinsic signature: (v16i8 qy_in, i32 sel16, i32 rs1) -> v16i8
                   // Instruction: ESP.MOVI.8.Q qy, rs1, sel16
                   // Parameter order in pattern: (qy_in, sel16, rs1) matches intrinsic signature
                   // Instruction uses: (qy_in, rs1, sel16) - note: rs1 and sel16 are swapped in instruction
                   [(set v16i8:$qy, (int_riscv_esp_movi_8_q QR:$qy_in, (i32 imm:$sel16), GPRPIE:$rs1))]> 
{
  bits<5> rs1;
  bits<4> sel16;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qy = $qy_in";
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0010100;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0000;
  let Inst{10-7} = sel16{3-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_MOVX_R_CFG: EspVInst<(outs GPRPIE:$rd), (ins), // 
                   "esp.movx.r.cfg\t $rd",
                   // Pattern: set rd = intrinsic()
                   [(set GPRPIE:$rd, (int_riscv_esp_movx_r_cfg))]>
{
  bits<5> rd;
  let hasSideEffects = 1;  
  let mayLoad = 0;
  let mayStore = 0;
  
  let Inst{31-11} = 0b100000001101000000000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_MOVX_R_FFT_BIT_WIDTH: EspVInst<(outs GPRPIE:$rd), (ins FFT_BIT_WIDTHReg:$fft_bit_width_in),
                   "esp.movx.r.fft.bit.width\t $rd", 
                   // FFT_BIT_WIDTH is 32-bit, but instruction outputs only 32-bit rd
                   // Hardware automatically extracts FFT_BIT_WIDTH[3:0] and zero-extends to 32-bit
                   // Intrinsic returns i32 directly, no trunc needed
                   [(set GPRPIE:$rd, (int_riscv_esp_movx_r_fft_bit_width FFT_BIT_WIDTHReg:$fft_bit_width_in))]> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-11} = 0b100001001101000000000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

let Uses = [PERF] in
def ESP_MOVX_R_PERF: EspVInst<(outs GPRPIE:$rd), (ins PerfOp:$perf_in, GPRPIE:$rs1),
                   "esp.movx.r.perf\t $rd, $rs1",
                   // PERF is explicit in intrinsic and instruction (explicit state passing)
                   [(set GPRPIE:$rd, (int_riscv_esp_movx_r_perf PerfOp:$perf_in, GPRPIE:$rs1))]>
{
  bits<0> perf_in;

  bits<5> rs1;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-19} = 0b1000110011010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_MOVX_R_SAR: EspVInst<(outs GPRPIE:$rd), (ins SARReg:$sar_in),
                   "esp.movx.r.sar\t $rd", 
                   // SAR is 64-bit, but instruction outputs only 32-bit rd
                   // Hardware automatically extracts SAR[5:0] and zero-extends to 32-bit
                   // Intrinsic returns i32 directly, no trunc needed
                   [(set GPRPIE:$rd, (int_riscv_esp_movx_r_sar SARReg:$sar_in))]> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-11} = 0b100000001011000000000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_MOVX_R_SAR_BYTES: EspVInst<(outs GPRPIE:$rd), (ins SAR_BYTESReg:$sar_bytes_in),
                   "esp.movx.r.sar.bytes\t $rd", 
                   // SAR_BYTES is 64-bit, but instruction outputs only 32-bit rd
                   // Hardware automatically extracts SAR_BYTES[3:0] and zero-extends to 32-bit
                   // Intrinsic returns i32 directly, no trunc needed
                   [(set GPRPIE:$rd, (int_riscv_esp_movx_r_sar_bytes SAR_BYTESReg:$sar_bytes_in))]> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-11} = 0b100010001011000000000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

class ESP_MOVX_R_XACC_H_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.movx.r.xacc.h\t $rd", pat> {
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;  // Explicit state passing, no side effects
  let Inst{31-11} = 0b100011001011000000000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

let isCodeGenOnly = 1 in
def ESP_MOVX_R_XACC_H: ESP_MOVX_R_XACC_H_Base<(outs GPRPIE:$rd), (ins XACC_HIGH:$xacc_h_in),
                   // Subregister model: reads from XACC[39:32] (high 8 bits)
                   // Return value: XACC[39:32] (i32, zero-extended from 8-bit)
                   // Input: xacc_h_in (passthru for explicit state passing, XACC_HIGH type to match ESP_MOVX_W_XACC_H output)
                   // Hardware reads directly from XACC register, but xacc_h_in maintains data flow dependency
                   [(set GPRPIE:$rd, (int_riscv_esp_movx_r_xacc_h XACC_HIGH:$xacc_h_in))]>;

def ESP_MOVX_R_XACC_H_MC: ESP_MOVX_R_XACC_H_Base<(outs GPRPIE:$rd), (ins), []> {
  let hasSideEffects = 1;
}


class ESP_MOVX_R_XACC_L_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.movx.r.xacc.l\t $rd", pat> {
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;  // Explicit state passing, no side effects
  let Inst{31-11} = 0b100001001011000000000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

let isCodeGenOnly = 1 in
def ESP_MOVX_R_XACC_L: ESP_MOVX_R_XACC_L_Base<(outs GPRPIE:$rd), (ins XACC_LOW:$xacc_l_in),
                   // Subregister model: reads from XACC[31:0] (low 32 bits)
                   // Return value: XACC[31:0] (i32)
                   // Input: xacc_l_in (passthru for explicit state passing, XACC_LOW type to match ESP_MOVX_W_XACC_L output)
                   // Hardware reads directly from XACC register, but xacc_l_in maintains data flow dependency
                   [(set GPRPIE:$rd, (int_riscv_esp_movx_r_xacc_l XACC_LOW:$xacc_l_in))]>;

def ESP_MOVX_R_XACC_L_MC: ESP_MOVX_R_XACC_L_Base<(outs GPRPIE:$rd), (ins), []> {
  let hasSideEffects = 1;
}


def ESP_MOVX_W_CFG: EspVInst<(outs), (ins GPRPIE:$rs1), 
                   "esp.movx.w.cfg\t $rs1",
                   // Pattern: intrinsic(rs1)
                   [(int_riscv_esp_movx_w_cfg GPRPIE:$rs1)]>
{
  bits<5> rs1;
  let hasSideEffects = 1; // Must be enabled to prevent write operations from being deleted or reordered
  let mayLoad = 0;
  let mayStore = 0;
  
  let Inst{31-19} = 0b1001000011010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000000001011111;
}

def ESP_MOVX_W_FFT_BIT_WIDTH: EspVInst<(outs FftBitWidthOp:$fft_bit_width_out), (ins GPRPIE:$rs1),
                   "esp.movx.w.fft.bit.width\t $rs1", 
                   // Note: FFT_BIT_WIDTH is explicit in intrinsic (returns FFT_BIT_WIDTH value, 32-bit)
                   // Instruction: FFT_BIT_WIDTH[3:0] = rs1[3:0] (hardware automatically uses only low 4 bits of rs1)
                   // Return value: FFT_BIT_WIDTH (32-bit, zero-extended from rs1[3:0])
                   // Hardware automatically handles the 4-bit copy, no compiler masking needed
                   [(set FftBitWidthOp:$fft_bit_width_out, (int_riscv_esp_movx_w_fft_bit_width GPRPIE:$rs1))]>
{
  bits<0> fft_bit_width_out;

  // Return value is FFT_BIT_WIDTH (32-bit), zero-extended from rs1[3:0]
  // Hardware automatically writes FFT_BIT_WIDTH[3:0] = rs1[3:0] (only low 4 bits are used)
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-19} = 0b1001010011010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000000001011111;
}

let Defs = [PERF] in
def ESP_MOVX_W_PERF: EspVInst<(outs PerfOp:$perf_out), (ins PerfOp:$perf_in, GPRPIE:$rs1),
                   "esp.movx.w.perf\t $rs1",
                   // PERF is explicit in intrinsic and instruction (explicit state passing)
                   [(set PerfOp:$perf_out, (int_riscv_esp_movx_w_perf PerfOp:$perf_in, GPRPIE:$rs1))]>
{
  bits<0> perf_in;

  bits<0> perf_out;

  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-19} = 0b1001110011010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000000001011111;
}

def ESP_MOVX_W_SAR: EspVInst<(outs SarOp:$sar_out), (ins GPRPIE:$rs1),
                   "esp.movx.w.sar\t $rs1", 
                   // Note: SAR is explicit in intrinsic (returns SAR value, 32-bit)
                   // Instruction: SAR[5:0] = rs1[5:0] (hardware automatically uses only low 6 bits of rs1)
                   // Return value: SAR (32-bit, zero-extended from rs1[5:0])
                   // Hardware automatically handles the 6-bit copy, no compiler masking needed
                   // Note: SarOp:$sar_out is explicit output for state passing, SARReg (phantom) defines physical SAR for instructions using let Uses = [SAR]
                   [(set SarOp:$sar_out, (int_riscv_esp_movx_w_sar GPRPIE:$rs1))]>
{
  bits<0> sar_out;

  // Return value is SAR (64-bit), zero-extended from rs1[5:0]
  // Hardware automatically writes SAR[5:0] = rs1[5:0] (only low 6 bits are used)
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-19} = 0b1001000010110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000000001011111;
}

def ESP_MOVX_W_SAR_BYTES: EspVInst<(outs SarBytesOp:$sar_bytes_out), (ins GPRPIE:$rs1),
                   "esp.movx.w.sar.bytes\t $rs1", 
                   // Note: SAR_BYTES is explicit in intrinsic (returns SAR value, 64-bit)
                   // Instruction: SAR_BYTES[3:0] = rs1[3:0] (hardware automatically uses only low 4 bits of rs1)
                   // Return value: SAR_BYTES (64-bit, zero-extended from rs1[3:0])
                   // Hardware automatically handles the 4-bit copy, no compiler masking needed
                   [(set SarBytesOp:$sar_bytes_out, (int_riscv_esp_movx_w_sar_bytes GPRPIE:$rs1))]>
{
  bits<0> sar_bytes_out;

  // Return value is SAR_BYTES (64-bit), zero-extended from rs1[3:0]
  // Hardware automatically writes SAR_BYTES[3:0] = rs1[3:0] (only low 4 bits are used)
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-19} = 0b1001100010110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000000001011111;
}

class ESP_MOVX_W_XACC_H_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.movx.w.xacc.h\t $rs1", pat> {
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;  // Explicit state passing, no side effects
  let Inst{31-19} = 0b1001110010110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000000001011111;
}

let isCodeGenOnly = 1 in
def ESP_MOVX_W_XACC_H: ESP_MOVX_W_XACC_H_Base<(outs XACC_HIGH:$xacc_out), (ins GPRPIE:$rs1),
                   // Subregister model: writes to XACC[39:32] (high 8 bits)
                   // Instruction writes XACC[39:32] = rs1[7:0], XACC[31:0] remains unchanged (hardware passthru)
                   // Returns XACC_HIGH register (matches ESP_MOVX_R_XACC_H input type)
                   [(set XACC_HIGH:$xacc_out, (int_riscv_esp_movx_w_xacc_h GPRPIE:$rs1))]>;

def ESP_MOVX_W_XACC_H_MC: ESP_MOVX_W_XACC_H_Base<(outs), (ins GPRPIE:$rs1), []> {
  let hasSideEffects = 1;
}


class ESP_MOVX_W_XACC_L_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.movx.w.xacc.l\t $rs1", pat> {
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;  // Explicit state passing, no side effects
  let Inst{31-19} = 0b1001010010110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000000001011111;
}

let isCodeGenOnly = 1 in
def ESP_MOVX_W_XACC_L: ESP_MOVX_W_XACC_L_Base<(outs XACC_LOW:$xacc_out), (ins GPRPIE:$rs1),
                   // Subregister model: writes to XACC[31:0] (low 32 bits)
                   // Instruction writes XACC[31:0] = rs1[31:0], XACC[39:32] remains unchanged (hardware passthru)
                   // Returns XACC[31:0] (i32)
                   [(set XACC_LOW:$xacc_out, (int_riscv_esp_movx_w_xacc_l GPRPIE:$rs1))]>;

def ESP_MOVX_W_XACC_L_MC: ESP_MOVX_W_XACC_L_Base<(outs), (ins GPRPIE:$rs1), []> {
  let hasSideEffects = 1;
}


// esp.vext.<type> widening extract. A 2-bit {size,sign} code at {28,27},
// identical in both versions; no sat operand.
class ESP_Vext_Base<bits<2> tc, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qz, QR:$qv), (ins QR:$qw), asmstr, pat,
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qw;
  bits<3> qz;
  bits<3> qv;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31-29} = 0b000;
  let Inst{28} = tc{1};
  let Inst{27} = tc{0};
  let Inst{26} = 0;
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 0;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = v22;
  let Inst{17-15} = 0b000;
  let Inst{14} = !if(v22, 0, 1);
  let Inst{13} = v22;
  let Inst{12} = !if(v22, 0, 1);
  let Inst{11} = !if(v22, 0, 1);
  let Inst{10} = 0;
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011011;
}

class ESP_VExt_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz, QR:$qv),
                    (ins QR:$qw),
                    mnemonic # "\t $qz, $qv, $qw", []> {
  bits<3> qz;
  bits<3> qv;
  bits<3> qw;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-26} = 0b000000;
  let Inst{25-24} = qw{1-0};
  let Inst{23} = opc{1};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = opc{0};
  let Inst{17-10} = 0b00011001;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_Vext<bits<2> tc, string mnemonic, SDPatternOperator op> {
  // v22 = 0: ESPV 2.1 encoding (patterned).
  def "" : ESP_Vext_Base<tc, mnemonic # "\t $qz, $qv, $qw",
             [(set QR:$qz, QR:$qv, (op QR:$qw))], /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding.
  def _2P2 : ESP_Vext_Base<tc, mnemonic # "\t $qz, $qv, $qw", [], /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VExt_3P0<tc, mnemonic>;
}

defm ESP_VEXT_S8  : ESP_Vext<0b01, "esp.vext.s8",  int_riscv_esp_vext_s8>;
defm ESP_VEXT_S16 : ESP_Vext<0b11, "esp.vext.s16", int_riscv_esp_vext_s16>;
defm ESP_VEXT_U8  : ESP_Vext<0b00, "esp.vext.u8",  int_riscv_esp_vext_u8>;
defm ESP_VEXT_U16 : ESP_Vext<0b10, "esp.vext.u16", int_riscv_esp_vext_u16>;

def ESP_VUNZIP_16: EspVInst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vunzip.16\t $qx, $qy",
                   [(set QR:$qxr, QR:$qyr, (int_riscv_esp_vunzip_16 QR:$qx, QR:$qy))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100001100000000001011111;
}

def ESP_VUNZIP_32: EspVInst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vunzip.32\t $qx, $qy",
                   [(set QR:$qxr, QR:$qyr, (int_riscv_esp_vunzip_32 QR:$qx, QR:$qy))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100001001000000001011111;
}

def ESP_VUNZIP_8: EspVInst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vunzip.8\t $qx, $qy", 
                   [(set QR:$qxr, QR:$qyr, (int_riscv_esp_vunzip_8 QR:$qx, QR:$qy))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100001000000000001011111;
}

def ESP_VUNZIPT_16: EspVInst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vunzipt.16\t $qx, $qy, $qw",
                   [(set QR:$qxr, QR:$qyr, QR:$qwr,
                      (int_riscv_esp_vunzipt_16 QR:$qx, QR:$qy, QR:$qw))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b1100;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000100110001011011;
}

def ESP_VUNZIPT_8: EspVInst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vunzipt.8\t $qx, $qy, $qw",
                   [(set QR:$qxr, QR:$qyr, QR:$qwr,
                      (int_riscv_esp_vunzipt_8 QR:$qx, QR:$qy, QR:$qw))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b1000;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000100110001011011;
}

def ESP_VZIP_16: EspVInst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vzip.16\t $qx, $qy", 
                   [(set QR:$qxr, QR:$qyr, (int_riscv_esp_vzip_16 QR:$qx, QR:$qy))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100000100000000001011111;
}

def ESP_VZIP_32: EspVInst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vzip.32\t $qx, $qy", 
                   [(set QR:$qxr, QR:$qyr, (int_riscv_esp_vzip_32 QR:$qx, QR:$qy))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100000001000000001011111;
}

def ESP_VZIP_8: EspVInst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vzip.8\t $qx, $qy", 
                   [(set QR:$qxr, QR:$qyr, (int_riscv_esp_vzip_8 QR:$qx, QR:$qy))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100000000000000001011111;
}

def ESP_VZIPT_16: EspVInst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vzipt.16\t $qx, $qy, $qw",
                   [(set QR:$qxr, QR:$qyr, QR:$qwr,
                      (int_riscv_esp_vzipt_16 QR:$qx, QR:$qy, QR:$qw))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000100110001011011;
}

def ESP_VZIPT_8: EspVInst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vzipt.8\t $qx, $qy, $qw", 
                   [(set QR:$qxr, QR:$qyr, QR:$qwr, (int_riscv_esp_vzipt_8 QR:$qx, QR:$qy, QR:$qw))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0000;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000100110001011011;
}

def ESP_ZERO_Q: EspVInst<(outs QR:$qz), (ins),
                   "esp.zero.q\t $qz", 
                   [(set QR:$qz, (int_riscv_esp_zero_q))]> 
{
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-10} = 0b0000000001000000000000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011011;
}

class ESP_ZERO_QACC_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.zero.qacc\t", pat> {
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31-0} = 0b00000000000000000000001001011011;
}

let isCodeGenOnly = 1 in
def ESP_ZERO_QACC: ESP_ZERO_QACC_Base<(outs QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h, QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h), (ins),
                   [(set QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h, QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h, (int_riscv_esp_zero_qacc))]>;

def ESP_ZERO_QACC_MC: ESP_ZERO_QACC_Base<(outs), (ins), []> {
  let hasSideEffects = 1;
}


class ESP_ZERO_XACC_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.zero.xacc\t", pat> {
  let mayStore = 0;
  let mayLoad = 0;
  let Inst{31-0} = 0b00000000000000000000000001011011;
}

let isCodeGenOnly = 1 in
def ESP_ZERO_XACC: ESP_ZERO_XACC_Base<(outs XACC_LOW:$xacc_low, XACC_HIGH:$xacc_high), (ins),
                   []> {
  // Outs already model XACC via subregs; Defs=[XACC] + outs fights RA
  // ("Some interferences are not with virtual registers").
  let hasSideEffects = 1;
}

def ESP_ZERO_XACC_MC: ESP_ZERO_XACC_Base<(outs), (ins), []> {
  let hasSideEffects = 1;
}


def ESP_FFT_AMS_S16_LD_INCP: EspVInst<(outs QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r), (ins QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, select_2:$sel2, SARReg:$sar_in),
                   "esp.fft.ams.s16.ld.incp\t $qu, $rs1, $qz, $qv, $qx, $qw, $qy, $sel2", 
                   [(set QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r, (int_riscv_esp_fft_ams_s16_ld_incp QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, timm:$sel2, (i32 0), SARReg:$sar_in))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<1> sel2;
  bits<3> qu;
  bits<3> qz;
  bits<3> qv;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1111011;
}

def ESP_FFT_AMS_S16_LD_INCP_UAUP: EspVInst<(outs QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r, UaStateOp:$ua_state_out), 
                                            (ins QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, select_2:$sel2, UaStateOp:$ua_state_in, SAR_BYTESReg:$sar_bytes_in, SARReg:$sar_in),
                   "esp.fft.ams.s16.ld.incp.uaup\t $qu, $rs1, $qz, $qv, $qx, $qw, $qy, $sel2", 
                   [(set QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r, UaStateOp:$ua_state_out,
                       (int_riscv_esp_fft_ams_s16_ld_incp_uaup QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, timm:$sel2, (i32 0), UaStateOp:$ua_state_in, SAR_BYTESReg:$sar_bytes_in, SARReg:$sar_in))]> 
{
  bits<0> ua_state_out;
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<1> sel2;
  bits<3> qu;
  bits<3> qz;
  bits<3> qv;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  // Tied constraints: rs1r = rs1 (pointer update)
  // UA_STATE tied constraints: Input and output must use same physical register
  // This is critical for singleton register classes (only one physical register)
  let Constraints = "$rs1r = $rs1, $ua_state_out = $ua_state_in";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1111011;
}

def ESP_FFT_AMS_S16_LD_R32_DECP: EspVInst<(outs QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r), (ins QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, select_2:$sel2, SARReg:$sar_in),
                   "esp.fft.ams.s16.ld.r32.decp\t $qu, $rs1, $qz, $qv, $qx, $qw, $qy, $sel2",
                   [(set QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r, (int_riscv_esp_fft_ams_s16_ld_r32_decp QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, timm:$sel2, (i32 0), SARReg:$sar_in))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<1> sel2;
  bits<3> qu;
  bits<3> qz;
  bits<3> qv;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1111011;
}

def ESP_FFT_AMS_S16_ST_INCP: EspVInst<(outs QR:$qz, GPRPIE:$rs1r, GPRPIE:$rs2r), (ins QR:$qx, QR:$qy, QR:$qw, QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2, select_2:$sel2, SARReg:$sar_in),
                   "esp.fft.ams.s16.st.incp\t $qu, $qz, $rs2, $rs1, $qx, $qw, $qy, $sel2",
                   [(set QR:$qz, GPRPIE:$rs1r, (int_riscv_esp_fft_ams_s16_st_incp QR:$qx, QR:$qy, QR:$qw, QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2, timm:$sel2, (i32 0), SARReg:$sar_in)),
                    (set GPRPIE:$rs2r, GPRPIE:$rs2)]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs2;
  bits<1> sel2;
  bits<3> qz;
  bits<5> rs1r;
  bits<5> rs2r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1, $rs2r = $rs2";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sel2{0};
  let Inst{13} = 1;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_FFT_BITREV: EspVInst<(outs GPRPIE:$rs1r, QR:$qvr), (ins GPRPIE:$rs1, FFT_BIT_WIDTHReg:$fft_bit_width_in),
                   "esp.fft.bitrev\t $qvr, $rs1",
                   // Note: FFT_BIT_WIDTH is explicit in intrinsic (passed as i32 parameter)
                   // Instruction uses FFT_BIT_WIDTH[3:0] for bit reversal operation
                   // Pattern: use i32 instead of FFT_BIT_WIDTHReg to match SDNode operand type
                   // LLVM will insert COPY instruction to convert GPR to FFT_BIT_WIDTHReg
                   [(set GPRPIE:$rs1r, QR:$qvr, (riscv_esp_fft_bitrev_m GPRPIE:$rs1, i32:$fft_bit_width_in))]> 
{
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qvr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-23} = 0b000100000;
  let Inst{22-20} = qvr{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b000001001011011;
}

def ESP_FFT_CMUL_S16_LD_XP: EspVInst<(outs QR:$qz, QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qx, QR:$qy, GPRPIE:$rs1, select_8:$sel8, SARReg:$sar_in),
                   "esp.fft.cmul.s16.ld.xp\t $qu, $rs1, $rs2, $qz, $qy, $qx, $sel8",
                   [(set QR:$qz, QR:$qu, GPRPIE:$rs1r, (int_riscv_esp_fft_cmul_s16_ld_xp QR:$qx, QR:$qy, GPRPIE:$rs1, GPRPIE:$rs2, timm:$sel8, (i32 0), SARReg:$sar_in))]> 
{
  bits<5> rs2;
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<3> sel8;
  bits<3> qz;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = sel8{2-1};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = sel8{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_FFT_CMUL_S16_ST_XP: EspVInst<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, select_4:$sel4, select_4:$upd4, select_8:$sel8, SARReg:$sar_in),
                   "esp.fft.cmul.s16.st.xp\t $qy, $qx, $qu, $rs1, $rs2, $sel8, $upd4, $sel4",
                   [(set GPRPIE:$rs1r, (int_riscv_esp_fft_cmul_s16_st_xp QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2, timm:$sel8, timm:$upd4, timm:$sel4, (i32 0), SARReg:$sar_in))]> 
{
  bits<5> rs2;
  bits<3> qx;
  bits<3> qy;
  bits<3> qu;
  bits<5> rs1;
  bits<2> sel4;
  bits<2> upd4;
  bits<3> sel8;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = sel4{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = upd4{1};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = upd4{0};
  let Inst{13} = 0;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = sel8{2-0};
  let Inst{6-0} = 0b1111111;
}

def ESP_FFT_R2BF_S16: EspVInst<(outs QR:$qz, QR:$qv), (ins QR:$qx, QR:$qy, select_2:$sel2),
                   "esp.fft.r2bf.s16\t $qz, $qv, $qx, $qy, $sel2",
                   [(set QR:$qz, QR:$qv, (int_riscv_esp_fft_r2bf_s16 QR:$qx, QR:$qy, timm:$sel2, (i32 0)))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<1> sel2;
  bits<3> qz;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18} = sel2{0};
  let Inst{17-10} = 0b01000001;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_FFT_R2BF_S16_ST_INCP: EspVInst<(outs QR:$qz, GPRPIE:$rs1r), (ins QR:$qx, QR:$qy, GPRPIE:$rs1, select_4:$sel4),
                   "esp.fft.r2bf.s16.st.incp\t $qz, $qx, $qy, $rs1, $sel4",
                   [(set QR:$qz, GPRPIE:$rs1r, (int_riscv_esp_fft_r2bf_s16_st_incp QR:$qx, QR:$qy, GPRPIE:$rs1, timm:$sel4, (i32 0)))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<2> sel4;
  bits<3> qz;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b10;
  let Inst{23-22} = sel4{1-0};
  let Inst{21-19} = 0b000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-10} = 0b11000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011111;
}

def ESP_FFT_VST_R32_DECP: EspVInst<(outs GPRPIE:$rs1r), (ins QR:$qu, GPRPIE:$rs1, select_2:$sel2),
                   "esp.fft.vst.r32.decp\t $qu, $rs1, $sel2",
                   [(set GPRPIE:$rs1r, (riscv_esp_fft_vst_r32_decp_m QR:$qu, GPRPIE:$rs1, select_2:$sel2))]> 
{
  bits<3> qu;
  bits<5> rs1;
  bits<1> sel2;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31} = sel2{0};
  let Inst{30-19} = 0b000000000000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0000111011;
}

def ESP_LD_128_USAR_IP: EspVInst<(outs QR:$qu, GPRPIE:$rs1r, SarBytesOp:$sar_bytes_out), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                   "esp.ld.128.usar.ip\t $qu, $rs1, $off25616", 
                   // Note: SAR_BYTES[3:0] = rs1[3:0] (hardware automatically extracts only low 4 bits from rs1)
                   [(set QR:$qu, GPRPIE:$rs1r, SarBytesOp:$sar_bytes_out, (riscv_esp_ld_128_usar_ip_m GPRPIE:$rs1, offset_256_16:$off25616))]> 
{
  bits<0> sar_bytes_out;

  bits<5> rs1;
  bits<8> off25616;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = off25616{7-5};
  let Inst{28-24} = 0b01000;
  let Inst{23-20} = off25616{4-1};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off25616{0};
  let Inst{8-0} = 0b000111011;
}

def ESP_LD_128_USAR_XP: EspVInst<(outs QR:$qu, GPRPIE:$rs1r, SarBytesOp:$sar_bytes_out), (ins GPRPIE:$rs2, GPRPIE:$rs1),
                   "esp.ld.128.usar.xp\t $qu, $rs1, $rs2", 
                   // Note: SAR_BYTES[3:0] = rs1[3:0] (hardware automatically extracts only low 4 bits from rs1)
                   [(set QR:$qu, GPRPIE:$rs1r, SarBytesOp:$sar_bytes_out, (riscv_esp_ld_128_usar_xp_m GPRPIE:$rs1, GPRPIE:$rs2))]> 
{
  bits<0> sar_bytes_out;

  bits<5> rs2;
  bits<5> rs1;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-24} = 0b10000000;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}

class ESP_LD_XACC_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.ld.xacc.ip\t $rs1, $off2568", pat> {
  bits<5> rs1;
  bits<8> off2568;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  let Inst{31} = off2568{7};
  let Inst{30-24} = 0b0100000;
  let Inst{23-20} = off2568{6-3};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = off2568{2-0};
  let Inst{9-0} = 0b1100111011;
}

let isCodeGenOnly = 1 in
def ESP_LD_XACC_IP: ESP_LD_XACC_IP_Base<(outs GPRPIE:$rs1r, XACC_LOW:$xacc_low, XACC_HIGH:$xacc_high), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1, offset_256_8:$off2568),
                   []> {
  let Constraints = "$rs1r = $rs1, $xacc_low = $xacc_low_in, $xacc_high = $xacc_high_in";
}

def ESP_LD_XACC_IP_MC: ESP_LD_XACC_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


// esp.ldqa.<type>.128.<ip|xp> accumulator loads. A 2-bit {size,sign} code at
// {31,30} (ip 2.1), {28,27} (ip 2.2), {9,8} (xp 2.1) or {31,30} (xp 2.2).
// Each defm emits the isCodeGenOnly codegen record (QACC phantom half outs,
// untied), the assembly-only _MC record, and the _2P2 record (the ip 2.2 form
// re-splits off25616 across {26,23-21,12-9}). No sat operand.
class ESP_LdqaIp_21_Base<bits<2> tc, dag outs, string asmstr>
    : EspVInst<outs, (ins GPRPIE:$rs1, offset_256_16:$off25616), asmstr, []> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = tc{1};
  let Inst{30} = tc{0};
  let Inst{29-24} = 0b100000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b010111011;
}

class ESP_LdqaIp_22_Base<bits<2> tc, string asmstr>
    : Esp32V2P2Inst<(outs GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_16:$off25616), asmstr, []> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b000;
  let Inst{28} = tc{1};
  let Inst{27} = tc{0};
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b010011111;
}

class ESP_LdqaXp_Base<bits<2> tc, dag outs, string asmstr, bit v22>
    : EspBase<outs, (ins GPRPIE:$rs2, GPRPIE:$rs1), asmstr, [],
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  bits<5> rs2;
  bits<5> rs1;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = v22;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = !if(v22, tc{1}, 0);
  let Inst{30} = !if(v22, tc{0}, 0);
  let Inst{29-26} = 0b0100;
  let Inst{25} = !if(v22, 0, 1);
  let Inst{24} = !if(v22, 0, 1);
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-10} = 0b10100;
  let Inst{9} = !if(v22, 0, tc{1});
  let Inst{8} = !if(v22, 0, tc{0});
  let Inst{7} = 0;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = 0;
  let Inst{1-0} = 0b11;
}

class ESP_LdStQacc128Ip_3P0<bits<8> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_16:$off25616),
                    mnemonic # "\t $rs1, $off25616", []> {
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off25616;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-28} = opc{7-4};
  let Inst{27-24} = off25616{7-4};
  let Inst{23-20} = opc{3-0};
  let Inst{19} = off25616{3};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = off25616{2-0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_LdqaIp<bits<2> tc, string mnemonic> {
  def "" : ESP_LdqaIp_21_Base<tc, !con(VMulasQaccOuts, (outs GPRPIE:$rs1r)),
             mnemonic # "\t $rs1, $off25616"> {
    let isCodeGenOnly = 1;
  }
  def _MC : ESP_LdqaIp_21_Base<tc, (outs GPRPIE:$rs1r),
              mnemonic # "\t $rs1, $off25616"> {
    let hasSideEffects = 1;
  }
  def _2P2 : ESP_LdqaIp_22_Base<tc, mnemonic # "\t $rs1, $off25616">;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_LdStQacc128Ip_3P0<{tc{1}, 0b00, tc{0}, 0b0100}, /*st=*/0, mnemonic>;
}

class ESP_LdqaXp_3P0<bits<3> opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, GPRPIE:$rs2),
                    mnemonic # "\t $rs1, $rs2", []> {
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-24} = 0b00001100;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-10} = 0b10111;
  let Inst{9-7} = opc{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_LdqaXp<bits<2> tc, string mnemonic> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom QACC outs).
  def "" : ESP_LdqaXp_Base<tc, !con(VMulasQaccOuts, (outs GPRPIE:$rs1r)),
             mnemonic # "\t $rs1, $rs2", /*v22=*/0> {
    let isCodeGenOnly = 1;
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_LdqaXp_Base<tc, (outs GPRPIE:$rs1r),
              mnemonic # "\t $rs1, $rs2", /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (type code moved to {31,30}).
  def _2P2 : ESP_LdqaXp_Base<tc, (outs GPRPIE:$rs1r),
               mnemonic # "\t $rs1, $rs2", /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_LdqaXp_3P0<{tc, 0}, mnemonic>;
}

defm ESP_LDQA_S8_128_IP  : ESP_LdqaIp<0b01, "esp.ldqa.s8.128.ip">;
defm ESP_LDQA_S16_128_IP : ESP_LdqaIp<0b11, "esp.ldqa.s16.128.ip">;
defm ESP_LDQA_U8_128_IP  : ESP_LdqaIp<0b00, "esp.ldqa.u8.128.ip">;
defm ESP_LDQA_U16_128_IP : ESP_LdqaIp<0b10, "esp.ldqa.u16.128.ip">;
defm ESP_LDQA_S8_128_XP  : ESP_LdqaXp<0b01, "esp.ldqa.s8.128.xp">;
defm ESP_LDQA_S16_128_XP : ESP_LdqaXp<0b11, "esp.ldqa.s16.128.xp">;
defm ESP_LDQA_U8_128_XP  : ESP_LdqaXp<0b00, "esp.ldqa.u8.128.xp">;
defm ESP_LDQA_U16_128_XP : ESP_LdqaXp<0b10, "esp.ldqa.u16.128.xp">;


def ESP_VLDBC_16_IP: EspVInst<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_2:$off2564),
                   "esp.vldbc.16.ip\t $qu, $rs1, $off2564", 
                   [(set QR:$qu, GPRPIE:$rs1r, (riscv_esp_vldbc_16_ip_m GPRPIE:$rs1, offset_256_2:$off2564))]> 
{
  bits<5> rs1;
  bits<8> off2564;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31} = 1;
  let Inst{30-28} = off2564{7-5};
  let Inst{27-24} = 0b0110;
  let Inst{23-20} = off2564{4-1};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off2564{0};
  let Inst{8-0} = 0b000111011;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_16_IP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_2:$off2564, imm8:$qu),
				"!esp_vldbc_16_ip_p $qu, $rs1, $off2564",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_16_ip GPRPIE:$rs1, timm:$off2564, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_16_XP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu),
				"!esp_vldbc_16_xp_p $qu, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_16_xp GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu))]>;

def ESP_VLDBC_32_IP: EspVInst<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_4:$off2564),
                   "esp.vldbc.32.ip\t $qu, $rs1, $off2564", 
                   [(set QR:$qu, GPRPIE:$rs1r, (riscv_esp_vldbc_32_ip_m GPRPIE:$rs1, offset_256_4:$off2564))]> 
{
  bits<5> rs1;
  bits<8> off2564;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = off2564{7-5};
  let Inst{28-24} = 0b01110;
  let Inst{23-20} = off2564{4-1};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off2564{0};
  let Inst{8-0} = 0b000111011;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_32_IP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_4:$off2564, imm8:$qu),
				"!esp_vldbc_32_ip_p $qu, $rs1, $off2564",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_32_ip GPRPIE:$rs1, timm:$off2564, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_32_XP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu),
				"!esp_vldbc_32_xp_p $qu, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_32_xp GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu))]>;

def ESP_VLDBC_8_IP: EspVInst<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, imm8:$off2564),
                   "esp.vldbc.8.ip\t $qu, $rs1, $off2564", 
                   [(set QR:$qu, GPRPIE:$rs1r, (riscv_esp_vldbc_8_ip_m GPRPIE:$rs1, imm8:$off2564))]> 
{
  bits<5> rs1;
  bits<8> off2564;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31} = 0;
  let Inst{30-28} = off2564{7-5};
  let Inst{27-24} = 0b0110;
  let Inst{23-20} = off2564{4-1};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off2564{0};
  let Inst{8-0} = 0b000111011;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_8_IP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, imm8:$off2564, imm8:$qu),
				"!esp_vldbc_8_ip_p $qu, $rs1, $off2564",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_8_ip GPRPIE:$rs1, timm:$off2564, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_8_XP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu),
				"!esp_vldbc_8_xp_p $qu, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_8_xp GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu))]>;

// esp.vldext.<type>.<ip|xp> widening loads. A 2-bit {size,sign} code at
// {31,30} (2.1 both modes), {28,27} (ip 2.2) or {25,24} (xp 2.2). The ip 2.2
// form re-splits off1616 across {26,23-21}. Two records per defm (patterned
// 2.1 + _2P2); no MC form and no sat operand in this family.
class ESP_VldextIp_21_Base<bits<2> tc, string asmstr, SDPatternOperator op>
    : EspVInst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r),
               (ins GPRPIE:$rs1, offset_16_16:$off1616), asmstr,
               [(set QR:$qu, QR:$qz, GPRPIE:$rs1r,
                  (op GPRPIE:$rs1, offset_16_16:$off1616))]> {
  bits<5> rs1;
  bits<4> off1616;
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;

  let Constraints = "$rs1r = $rs1";

  let Inst{31} = tc{1};
  let Inst{30} = tc{0};
  let Inst{29-24} = 0b001000;
  let Inst{23-20} = off1616{3-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111011;
}

class ESP_VldextIp_22_Base<bits<2> tc, string asmstr>
    : Esp32V2P2Inst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_16_16:$off1616), asmstr, []> {
  bits<5> rs1;
  bits<4> off1616;
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;

  let Constraints = "$rs1r = $rs1";

  let Inst{31-29} = 0b100;
  let Inst{28} = tc{1};
  let Inst{27} = tc{0};
  let Inst{26} = off1616{3};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off1616{2-0};
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

class ESP_VldextXp_Base<bits<2> tc, string asmstr, list<dag> pat, bit v22>
    : EspBase<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r),
              (ins GPRPIE:$rs2, GPRPIE:$rs1), asmstr, pat,
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  bits<5> rs2;
  bits<5> rs1;
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = v22;

  let Constraints = "$rs1r = $rs1";

  let Inst{31} = !if(v22, 0, tc{1});
  let Inst{30} = !if(v22, 1, tc{0});
  let Inst{29} = !if(v22, 0, 1);
  let Inst{28} = 1;
  let Inst{27-26} = 0b00;
  let Inst{25} = !if(v22, tc{1}, 0);
  let Inst{24} = !if(v22, tc{0}, 0);
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

class ESP_VLdextIp_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_16_16:$off1616),
                    mnemonic # "\t $qu, $qz, $rs1, $off1616", []> {
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1;
  bits<5> rs1r;
  bits<4> off1616;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = opc{1-0};
  let Inst{29-24} = 0b001000;
  let Inst{23-20} = off1616{3-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VldextIp<bits<2> tc, string mnemonic, SDPatternOperator op> {
  def "" : ESP_VldextIp_21_Base<tc, mnemonic # "\t $qu, $qz, $rs1, $off1616", op>;
  def _2P2 : ESP_VldextIp_22_Base<tc, mnemonic # "\t $qu, $qz, $rs1, $off1616">;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VLdextIp_3P0<tc, mnemonic>;
}

class ESP_VLdextXp_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, GPRPIE:$rs2),
                    mnemonic # "\t $qu, $qz, $rs1, $rs2", []> {
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = opc{1-0};
  let Inst{29-24} = 0b101000;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

multiclass ESP_VldextXp<bits<2> tc, string mnemonic, SDPatternOperator op> {
  // v22 = 0: ESPV 2.1 encoding (patterned; type code at {31,30}).
  def "" : ESP_VldextXp_Base<tc, mnemonic # "\t $qu, $qz, $rs1, $rs2",
             [(set QR:$qu, QR:$qz, GPRPIE:$rs1r,
                (op GPRPIE:$rs1, GPRPIE:$rs2))], /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding (type code at {25,24}).
  def _2P2 : ESP_VldextXp_Base<tc, mnemonic # "\t $qu, $qz, $rs1, $rs2", [],
               /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_VLdextXp_3P0<tc, mnemonic>;
}

defm ESP_VLDEXT_S8_IP  : ESP_VldextIp<0b01, "esp.vldext.s8.ip",  riscv_esp_vldext_s8_ip_m>;
defm ESP_VLDEXT_S16_IP : ESP_VldextIp<0b11, "esp.vldext.s16.ip", riscv_esp_vldext_s16_ip_m>;
defm ESP_VLDEXT_U8_IP  : ESP_VldextIp<0b00, "esp.vldext.u8.ip",  riscv_esp_vldext_u8_ip_m>;
defm ESP_VLDEXT_U16_IP : ESP_VldextIp<0b10, "esp.vldext.u16.ip", riscv_esp_vldext_u16_ip_m>;
defm ESP_VLDEXT_S8_XP  : ESP_VldextXp<0b01, "esp.vldext.s8.xp",  riscv_esp_vldext_s8_xp_m>;
defm ESP_VLDEXT_S16_XP : ESP_VldextXp<0b11, "esp.vldext.s16.xp", riscv_esp_vldext_s16_xp_m>;
defm ESP_VLDEXT_U8_XP  : ESP_VldextXp<0b00, "esp.vldext.u8.xp",  riscv_esp_vldext_u8_xp_m>;
defm ESP_VLDEXT_U16_XP : ESP_VldextXp<0b10, "esp.vldext.u16.xp", riscv_esp_vldext_u16_xp_m>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S16_IP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_s16_ip_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s16_ip GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S16_XP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_s16_xp_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s16_xp GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S8_IP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_s8_ip_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s8_ip GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S8_XP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_s8_xp_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s8_xp GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U16_IP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_u16_ip_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u16_ip GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U16_XP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_u16_xp_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u16_xp GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U8_IP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_u8_ip_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u8_ip GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U8_XP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_u8_xp_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u8_xp GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

def ESP_VLDHBC_16_INCP: EspVInst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r), (ins GPRPIE:$rs1),
                   "esp.vldhbc.16.incp\t $qu, $qz, $rs1", 
                   [(set QR:$qu, QR:$qz, GPRPIE:$rs1r, (int_riscv_esp_vldhbc_16_incp_m GPRPIE:$rs1))]> 
{
  bits<5> rs1;
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-19} = 0b0010100000000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111011;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDHBC_16_INCP_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldhbc_16_incp_p $qu, $qz, $rs1",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldhbc_16_incp GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

class ESP_LD_QACC_H_H_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.ld.qacc.h.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b01000000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let isCodeGenOnly = 1 in
def ESP_LD_QACC_H_H_128_IP: ESP_LD_QACC_H_H_128_IP_Base<(outs QACC_H_HIGH:$qacc_h_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set QACC_H_HIGH:$qacc_h_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_h_h_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_LD_QACC_H_H_128_IP_MC: ESP_LD_QACC_H_H_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


class ESP_LD_QACC_H_L_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.ld.qacc.h.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b01100000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let isCodeGenOnly = 1 in
def ESP_LD_QACC_H_L_128_IP: ESP_LD_QACC_H_L_128_IP_Base<(outs QACC_H_LOW:$qacc_h_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set QACC_H_LOW:$qacc_h_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_h_l_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_LD_QACC_H_L_128_IP_MC: ESP_LD_QACC_H_L_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


class ESP_LD_QACC_L_H_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.ld.qacc.l.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b00000000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let isCodeGenOnly = 1 in
def ESP_LD_QACC_L_H_128_IP: ESP_LD_QACC_L_H_128_IP_Base<(outs QACC_L_HIGH:$qacc_l_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set QACC_L_HIGH:$qacc_l_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_l_h_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_LD_QACC_L_H_128_IP_MC: ESP_LD_QACC_L_H_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


class ESP_LD_QACC_L_L_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.ld.qacc.l.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b00100000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let isCodeGenOnly = 1 in
def ESP_LD_QACC_L_L_128_IP: ESP_LD_QACC_L_L_128_IP_Base<(outs QACC_L_LOW:$qacc_l_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set QACC_L_LOW:$qacc_l_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_l_l_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_LD_QACC_L_L_128_IP_MC: ESP_LD_QACC_L_L_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


def ESP_LD_UA_STATE_IP: EspVInst<(outs UaStateOp:$ua_state_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616, UaStateOp:$ua_state_in),
                   "esp.ld.ua.state.ip\t $rs1, $off25616", 
                   [(set UaStateOp:$ua_state_out, GPRPIE:$rs1r, (riscv_esp_ld_ua_state_ip_m GPRPIE:$rs1, offset_256_16:$off25616, UaStateOp:$ua_state_in))]> 
{
  bits<0> ua_state_out;

  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  // Tied constraints: rs1r = rs1 (pointer update)
  // UA_STATE tied constraints: Input and output must use same physical register
  // This is critical for singleton register classes (only one physical register)
  let Constraints = "$rs1r = $rs1, $ua_state_out = $ua_state_in";
  
  let Inst{31} = 0;
  let Inst{30} = off25616{7};
  let Inst{29-24} = 0b100000;
  let Inst{23-20} = off25616{6-3};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = off25616{2-0};
  let Inst{9-0} = 0b0100111011;
}

def ESP_LDXQ_32: EspVInst<(outs QR:$qu), (ins GPRPIE:$rs1, QR:$qw, select_4:$sel4, select_8:$sel8),
                   "esp.ldxq.32\t $qu, $qw, $rs1, $sel4, $sel8", 
                   []> 
{
  bits<5> rs1;
  bits<3> qw;
  bits<2> sel4;
  bits<3> sel8;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Inst{31} = 0;
  let Inst{30-29} = sel4{1-0};
  let Inst{28-26} = sel8{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b1000;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}


class ESP_ST_QACC_H_H_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.st.qacc.h.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b11000000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let Uses = []<Register> , isCodeGenOnly = 1 in
def ESP_ST_QACC_H_H_128_IP: ESP_ST_QACC_H_H_128_IP_Base<(outs GPRPIE:$rs1r), (ins QACC_H_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_h_h_128_ip_m QACC_H_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_ST_QACC_H_H_128_IP_MC: ESP_ST_QACC_H_H_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


class ESP_ST_QACC_H_L_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.st.qacc.h.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b11100000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let Uses = []<Register> , isCodeGenOnly = 1 in
def ESP_ST_QACC_H_L_128_IP: ESP_ST_QACC_H_L_128_IP_Base<(outs GPRPIE:$rs1r), (ins QACC_H_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_h_l_128_ip_m QACC_H_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_ST_QACC_H_L_128_IP_MC: ESP_ST_QACC_H_L_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


class ESP_ST_QACC_L_H_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.st.qacc.l.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b10000000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let Uses = []<Register> , isCodeGenOnly = 1 in
def ESP_ST_QACC_L_H_128_IP: ESP_ST_QACC_L_H_128_IP_Base<(outs GPRPIE:$rs1r), (ins QACC_L_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_l_h_128_ip_m QACC_L_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_ST_QACC_L_H_128_IP_MC: ESP_ST_QACC_L_H_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


class ESP_ST_QACC_L_L_128_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.st.qacc.l.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31-24} = 0b10100000;
  let Inst{23-20} = off25616{7-4};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000111011;
}

let Uses = []<Register> , isCodeGenOnly = 1 in
def ESP_ST_QACC_L_L_128_IP: ESP_ST_QACC_L_L_128_IP_Base<(outs GPRPIE:$rs1r), (ins QACC_L_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616),
                   [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_l_l_128_ip_m QACC_L_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616))]> {
  let Constraints = "$rs1r = $rs1";
}

def ESP_ST_QACC_L_L_128_IP_MC: ESP_ST_QACC_L_L_128_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


def ESP_ST_UA_STATE_IP: EspVInst<(outs UaStateOp:$ua_state_out, GPRPIE:$rs1r), (ins UaStateOp:$ua_state_in, GPRPIE:$rs1, offset_256_16:$off25616),
                   "esp.st.ua.state.ip\t $rs1, $off25616", 
                   [(set UaStateOp:$ua_state_out, GPRPIE:$rs1r, (riscv_esp_st_ua_state_ip_m UaStateOp:$ua_state_in, GPRPIE:$rs1, offset_256_16:$off25616))]> 
{
  bits<0> ua_state_out;

  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  // Tied constraints: rs1r = rs1 (pointer update)
  // UA_STATE tied constraints: Output equals input (passthru), must use same physical register
  // This is critical for singleton register classes (only one physical register)
  let Constraints = "$rs1r = $rs1, $ua_state_out = $ua_state_in";
  
  let Inst{31} = 1;
  let Inst{30} = off25616{7};
  let Inst{29-24} = 0b100000;
  let Inst{23-20} = off25616{6-3};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = off25616{2-0};
  let Inst{9-0} = 0b0100111011;
}

def ESP_STXQ_32: EspVInst<(outs), (ins GPRPIE:$rs1, QR:$qw, QR:$qu, select_4:$sel4, select_8:$sel8),
                   "esp.stxq.32\t $qu, $qw, $rs1, $sel4, $sel8", 
                   [(int_riscv_esp_stxq_32 GPRPIE:$rs1, QR:$qw, QR:$qu, timm:$sel4, timm:$sel8)]> 
{
  bits<5> rs1;
  bits<3> qw;
  bits<3> qu;
  bits<2> sel4;
  bits<3> sel8;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31} = 1;
  let Inst{30-29} = sel4{1-0};
  let Inst{28-26} = sel8{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b1000;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}

// esp.vld/vst.128.<ip|xp> and esp.vld/vst.<h|l>.64.<ip|xp>. Within each mode
// LD and ST share one format: the st bit sits at {31} (.ip, both versions and
// both families), {28} (.xp 2.1) or {25} (.xp 2.2); the 64-bit family adds an
// h/l bit at {30} (.ip), {27} (.xp 2.1) or {24} (.xp 2.2). The .ip 2.2 forms
// re-split their offsets. The .128.ip 2.1 asm prints $rs1r where 2.2 prints
// $rs1 (as in the original). One defm per instruction group emits the
// _IP/_IP_2P2/_XP/_XP_2P2 records. The 64-bit forms constrain $qu to the
// matching half (rc = QR_64_HI or QR_64_LO) in both versions; those registers
// are named Qn_D0/Qn_D1, so each defm also emits isAsmParserOnly _2P2_ASM
// copies with a plain QR operand to accept "qN" in 2.2 assembly.
class ESP_VldSt128Ip_21_Base<bit st, dag outs, dag ins, string asmstr,
                             list<dag> pat>
    : EspVInst<outs, ins, asmstr, pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = 0;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = st;
  let Inst{30-28} = off25616{7-5};
  let Inst{27-24} = 0b0010;
  let Inst{23-20} = off25616{4-1};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off25616{0};
  let Inst{8-0} = 0b000111011;
}

class ESP_VldSt128Ip_22_Base<bit st, dag outs, dag ins, string asmstr>
    : Esp32V2P2Inst<outs, ins, asmstr, []> {
  bits<5> rs1;
  bits<8> off25616;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = st;
  let Inst{30-26} = off25616{7-3};
  let Inst{25-19} = 0b1100010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = off25616{2-0};
  let Inst{6-0} = 0b0011111;
}

class ESP_VldSt128Xp_Base<bit st, dag outs, dag ins, string asmstr,
                          list<dag> pat, bit v22>
    : EspBase<outs, ins, asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  bits<5> rs2;
  bits<5> rs1;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = v22;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = !if(v22, 0, 1);
  let Inst{30} = v22;
  let Inst{29} = 0;
  let Inst{28} = !if(v22, 0, st);
  let Inst{27-26} = 0b00;
  let Inst{25} = !if(v22, st, 1);
  let Inst{24} = 0;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = 1;
  let Inst{13} = v22;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = v22;
  let Inst{8-7} = 0b00;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

class ESP_VldSt64Ip_21_Base<bit st, bit hl, dag outs, dag ins, string asmstr,
                            list<dag> pat>
    : EspVInst<outs, ins, asmstr, pat> {
  bits<5> rs1;
  bits<8> off2568;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = 0;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = st;
  let Inst{30} = hl;
  let Inst{29-27} = off2568{7-5};
  let Inst{26-24} = 0b100;
  let Inst{23-20} = off2568{4-1};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off2568{0};
  let Inst{8-0} = 0b000111011;
}

class ESP_VldSt64Ip_22_Base<bit st, bit hl, dag outs, dag ins, string asmstr>
    : Esp32V2P2Inst<outs, ins, asmstr, []> {
  bits<5> rs1;
  bits<8> off2568;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = st;
  let Inst{30} = hl;
  let Inst{29-26} = off2568{7-4};
  let Inst{25-24} = 0b11;
  let Inst{23} = off2568{3};
  let Inst{22-19} = 0b1100;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = off2568{2-0};
  let Inst{6-0} = 0b0011111;
}

class ESP_VldSt64Xp_Base<bit st, bit hl, dag outs, dag ins, string asmstr,
                         list<dag> pat, bit v22>
    : EspBase<outs, ins, asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  bits<5> rs2;
  bits<5> rs1;
  bits<3> qu;
  bits<5> rs1r;
  let hasSideEffects = v22;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = !if(v22, 0, 1);
  let Inst{30} = v22;
  let Inst{29} = 0;
  let Inst{28} = !if(v22, 0, st);
  let Inst{27} = !if(v22, 0, hl);
  let Inst{26} = !if(v22, 0, 1);
  let Inst{25} = !if(v22, st, 0);
  let Inst{24} = !if(v22, hl, 0);
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = v22;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = 1;
  let Inst{13} = v22;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = 0b000;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = !if(v22, 0, 1);
  let Inst{1-0} = 0b11;
}

class ESP_VLdSt128Ip_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, offset_256_16:$off25616)),
                    mnemonic # "\t $qu, $rs1, $off25616", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off25616;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b011;
  let Inst{28} = st;
  let Inst{27-20} = off25616{7-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

multiclass ESP_Vld128<SDPatternOperator ipop, SDPatternOperator xpop> {
  def _IP : ESP_VldSt128Ip_21_Base<0,
              (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
              "esp.vld.128.ip\t $qu, $rs1r, $off25616",
              [(set QR:$qu, GPRPIE:$rs1r, (ipop GPRPIE:$rs1, offset_256_16:$off25616))]> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  def _IP_2P2 : ESP_VldSt128Ip_22_Base<0,
                  (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                  "esp.vld.128.ip\t $qu, $rs1, $off25616"> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  def _XP : ESP_VldSt128Xp_Base<0,
              (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
              "esp.vld.128.xp\t $qu, $rs1, $rs2",
              [(set QR:$qu, GPRPIE:$rs1r, (xpop GPRPIE:$rs1, GPRPIE:$rs2))], /*v22=*/0> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  def _XP_2P2 : ESP_VldSt128Xp_Base<0,
                  (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
                  "esp.vld.128.xp\t $qu, $rs1, $rs2", [], /*v22=*/1> {
    let mayLoad = 1;
    let mayStore = 0;
  }
  // ESPV 3.0 encoding.
  def _IP_3P0 : ESP_VLdSt128Ip_3P0</*st=*/0, "esp.vld.128.ip">;
  // ESPV 3.0 encoding.
  def _XP_3P0 : ESP_VLdStXp_3P0<0b0001, /*st=*/0, "esp.vld.128.xp">;
}

multiclass ESP_Vst128<SDPatternOperator ipop, SDPatternOperator xpop> {
  def _IP : ESP_VldSt128Ip_21_Base<1,
              (outs GPRPIE:$rs1r), (ins QR:$qu, GPRPIE:$rs1, offset_256_16:$off25616),
              "esp.vst.128.ip\t $qu, $rs1r, $off25616",
              [(set GPRPIE:$rs1r, (ipop QR:$qu, GPRPIE:$rs1, offset_256_16:$off25616))]> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  def _IP_2P2 : ESP_VldSt128Ip_22_Base<1,
                  (outs GPRPIE:$rs1r), (ins QR:$qu, GPRPIE:$rs1, offset_256_16:$off25616),
                  "esp.vst.128.ip\t $qu, $rs1, $off25616"> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  def _XP : ESP_VldSt128Xp_Base<1,
              (outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qu, GPRPIE:$rs1),
              "esp.vst.128.xp\t $qu, $rs1, $rs2",
              [(set GPRPIE:$rs1r, (xpop QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2))], /*v22=*/0> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  def _XP_2P2 : ESP_VldSt128Xp_Base<1,
                  (outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qu, GPRPIE:$rs1),
                  "esp.vst.128.xp\t $qu, $rs1, $rs2",
                  [(set GPRPIE:$rs1r, (xpop QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2))],
                  /*v22=*/1> {
    let mayLoad = 0;
    let mayStore = 1;
  }
  // ESPV 3.0 encoding.
  def _IP_3P0 : ESP_VLdSt128Ip_3P0</*st=*/1, "esp.vst.128.ip">;
  // ESPV 3.0 encoding.
  def _XP_3P0 : ESP_VLdStXp_3P0<0b0101, /*st=*/1, "esp.vst.128.xp">;
}

class ESP_VLdSt64Ip_3P0<bit opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, offset_256_8:$off2568)),
                    mnemonic # "\t $qu, $rs1, $off2568", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off2568;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b110;
  let Inst{28} = st;
  let Inst{27} = opc;
  let Inst{26-19} = off2568{7-0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

multiclass ESP_Vld64<bit hl, RegisterClass rc, string mnemonic,
                     SDPatternOperator ipop, SDPatternOperator xpop> {
  let mayLoad = 1, mayStore = 0 in {
  def _IP : ESP_VldSt64Ip_21_Base<0, hl,
              (outs rc:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568),
              mnemonic # ".ip\t $qu, $rs1, $off2568",
              [(set rc:$qu, GPRPIE:$rs1r, (ipop GPRPIE:$rs1, offset_256_8:$off2568))]>;
  def _XP : ESP_VldSt64Xp_Base<0, hl,
              (outs rc:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
              mnemonic # ".xp\t $qu, $rs1, $rs2",
              [(set rc:$qu, GPRPIE:$rs1r, (xpop GPRPIE:$rs1, GPRPIE:$rs2))], /*v22=*/0>;
  def _IP_2P2 : ESP_VldSt64Ip_22_Base<0, hl,
                  (outs rc:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568),
                  mnemonic # ".ip\t $qu, $rs1, $off2568">;
  def _XP_2P2 : ESP_VldSt64Xp_Base<0, hl,
                  (outs rc:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
                  mnemonic # ".xp\t $qu, $rs1, $rs2", [], /*v22=*/1>;
  let isAsmParserOnly = 1 in {
  def _IP_2P2_ASM : ESP_VldSt64Ip_22_Base<0, hl,
                      (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568),
                      mnemonic # ".ip\t $qu, $rs1, $off2568">;
  def _XP_2P2_ASM : ESP_VldSt64Xp_Base<0, hl,
                      (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
                      mnemonic # ".xp\t $qu, $rs1, $rs2", [], /*v22=*/1>;
  }
  }
  // ESPV 3.0 encoding.
  def _IP_3P0 : ESP_VLdSt64Ip_3P0<hl, /*st=*/0, mnemonic # ".ip">;
  // ESPV 3.0 encoding.
  def _XP_3P0 : ESP_VLdStXp_3P0<{0b00, hl, 0}, /*st=*/0, mnemonic # ".xp">;
}

multiclass ESP_Vst64<bit hl, RegisterClass rc, string mnemonic,
                     SDPatternOperator ipop, SDPatternOperator xpop> {
  let mayLoad = 0, mayStore = 1 in {
  def _IP : ESP_VldSt64Ip_21_Base<1, hl,
              (outs GPRPIE:$rs1r), (ins rc:$qu, GPRPIE:$rs1, offset_256_8:$off2568),
              mnemonic # ".ip\t $qu, $rs1, $off2568",
              [(set GPRPIE:$rs1r, (ipop rc:$qu, GPRPIE:$rs1, offset_256_8:$off2568))]>;
  def _XP : ESP_VldSt64Xp_Base<1, hl,
              (outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, rc:$qu, GPRPIE:$rs1),
              mnemonic # ".xp\t $qu, $rs1, $rs2",
              [(set GPRPIE:$rs1r, (xpop rc:$qu, GPRPIE:$rs1, GPRPIE:$rs2))], /*v22=*/0>;
  def _IP_2P2 : ESP_VldSt64Ip_22_Base<1, hl,
                  (outs GPRPIE:$rs1r), (ins rc:$qu, GPRPIE:$rs1, offset_256_8:$off2568),
                  mnemonic # ".ip\t $qu, $rs1, $off2568">;
  def _XP_2P2 : ESP_VldSt64Xp_Base<1, hl,
                  (outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, rc:$qu, GPRPIE:$rs1),
                  mnemonic # ".xp\t $qu, $rs1, $rs2", [], /*v22=*/1>;
  let isAsmParserOnly = 1 in {
  def _IP_2P2_ASM : ESP_VldSt64Ip_22_Base<1, hl,
                      (outs GPRPIE:$rs1r), (ins QR:$qu, GPRPIE:$rs1, offset_256_8:$off2568),
                      mnemonic # ".ip\t $qu, $rs1, $off2568">;
  def _XP_2P2_ASM : ESP_VldSt64Xp_Base<1, hl,
                      (outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qu, GPRPIE:$rs1),
                      mnemonic # ".xp\t $qu, $rs1, $rs2", [], /*v22=*/1>;
  }
  }
  // ESPV 3.0 encoding.
  def _IP_3P0 : ESP_VLdSt64Ip_3P0<hl, /*st=*/1, mnemonic # ".ip">;
  // ESPV 3.0 encoding.
  def _XP_3P0 : ESP_VLdStXp_3P0<{0b01, hl, 0}, /*st=*/1, mnemonic # ".xp">;
}

defm ESP_VLD_128 : ESP_Vld128<riscv_esp_vld_128_ip_m, riscv_esp_vld_128_xp_m>;
defm ESP_VST_128 : ESP_Vst128<riscv_esp_vst_128_ip_m, riscv_esp_vst_128_xp_m>;
defm ESP_VLD_H_64 : ESP_Vld64<1, QR_64_HI, "esp.vld.h.64", riscv_esp_vld_h_64_ip_m, riscv_esp_vld_h_64_xp_m>;
defm ESP_VLD_L_64 : ESP_Vld64<0, QR_64_LO, "esp.vld.l.64", riscv_esp_vld_l_64_ip_m, riscv_esp_vld_l_64_xp_m>;
defm ESP_VST_H_64 : ESP_Vst64<1, QR_64_HI, "esp.vst.h.64", riscv_esp_vst_h_64_ip_m, riscv_esp_vst_h_64_xp_m>;
defm ESP_VST_L_64 : ESP_Vst64<0, QR_64_LO, "esp.vst.l.64", riscv_esp_vst_l_64_ip_m, riscv_esp_vst_l_64_xp_m>;


let isAsmParserOnly = 1, hasSideEffects = 0 in {

  // 1. esp.vld.h.64.ip
  def ESP_VLD_H_64_IP_ASM : EspVInst<
      (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568),
      "esp.vld.h.64.ip\t $qu, $rs1, $off2568", [], NoItinerary> {
    bits<5> rs1;
    bits<8> off2568;
    bits<3> qu;
    bits<5> rs1r;
    let mayLoad = 1; let mayStore = 0;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VLD_H_64_IP
    let Inst{31-30} = 0b01;
    let Inst{29-27} = off2568{7-5};
    let Inst{26-24} = 0b100;
    let Inst{23-20} = off2568{4-1};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b01;
    let Inst{12-10} = qu{2-0};
    let Inst{9} = off2568{0};
    let Inst{8-0} = 0b000111011;
  }

  // 2. esp.vld.h.64.xp
  def ESP_VLD_H_64_XP_ASM : EspVInst<
      (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
      "esp.vld.h.64.xp\t $qu, $rs1, $rs2", [], NoItinerary> {
    bits<5> rs2;
    bits<5> rs1;
    bits<3> qu;
    bits<5> rs1r;
    let mayLoad = 1; let mayStore = 0;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VLD_H_64_XP
    let Inst{31-24} = 0b10001100;
    let Inst{23} = rs2{4};
    let Inst{22-20} = rs2{2-0};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b10;
    let Inst{12-10} = qu{2-0};
    let Inst{9-0} = 0b0001011111;
  }

  // 3. esp.vld.l.64.ip
  def ESP_VLD_L_64_IP_ASM : EspVInst<
      (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568),
      "esp.vld.l.64.ip\t $qu, $rs1, $off2568", [], NoItinerary> {
    bits<5> rs1;
    bits<8> off2568;
    bits<3> qu;
    bits<5> rs1r;
    let mayLoad = 1; let mayStore = 0;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VLD_L_64_IP
    let Inst{31-30} = 0b00;
    let Inst{29-27} = off2568{7-5};
    let Inst{26-24} = 0b100;
    let Inst{23-20} = off2568{4-1};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b01;
    let Inst{12-10} = qu{2-0};
    let Inst{9} = off2568{0};
    let Inst{8-0} = 0b000111011;
  }

  // 4. esp.vld.l.64.xp
  def ESP_VLD_L_64_XP_ASM : EspVInst<
      (outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1),
      "esp.vld.l.64.xp\t $qu, $rs1, $rs2", [], NoItinerary> {
    bits<5> rs2;
    bits<5> rs1;
    bits<3> qu;
    bits<5> rs1r;
    let mayLoad = 1; let mayStore = 0;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VLD_L_64_XP
    let Inst{31-24} = 0b10000100;
    let Inst{23} = rs2{4};
    let Inst{22-20} = rs2{2-0};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b10;
    let Inst{12-10} = qu{2-0};
    let Inst{9-0} = 0b0001011111;
  }

  // 5. esp.vst.h.64.ip
  def ESP_VST_H_64_IP_ASM : EspVInst<
      (outs GPRPIE:$rs1r), (ins QR:$qu, GPRPIE:$rs1, offset_256_8:$off2568),
      "esp.vst.h.64.ip\t $qu, $rs1, $off2568", [], NoItinerary> {
    bits<3> qu;
    bits<5> rs1;
    bits<8> off2568;
    bits<5> rs1r;
    let mayLoad = 0; let mayStore = 1;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VST_H_64_IP
    let Inst{31-30} = 0b11;
    let Inst{29-27} = off2568{7-5};
    let Inst{26-24} = 0b100;
    let Inst{23-20} = off2568{4-1};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b01;
    let Inst{12-10} = qu{2-0};
    let Inst{9} = off2568{0};
    let Inst{8-0} = 0b000111011;
  }

  // 6. esp.vst.h.64.xp
  def ESP_VST_H_64_XP_ASM : EspVInst<
      (outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qu, GPRPIE:$rs1),
      "esp.vst.h.64.xp\t $qu, $rs1, $rs2", [], NoItinerary> {
    bits<5> rs2;
    bits<3> qu;
    bits<5> rs1;
    bits<5> rs1r;
    let mayLoad = 0; let mayStore = 1;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VST_H_64_XP
    let Inst{31-24} = 0b10011100;
    let Inst{23} = rs2{4};
    let Inst{22-20} = rs2{2-0};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b10;
    let Inst{12-10} = qu{2-0};
    let Inst{9-0} = 0b0001011111;
  }

  // 7. esp.vst.l.64.ip
  def ESP_VST_L_64_IP_ASM : EspVInst<
      (outs GPRPIE:$rs1r), (ins QR:$qu, GPRPIE:$rs1, offset_256_8:$off2568),
      "esp.vst.l.64.ip\t $qu, $rs1, $off2568", [], NoItinerary> {
    bits<3> qu;
    bits<5> rs1;
    bits<8> off2568;
    bits<5> rs1r;
    let mayLoad = 0; let mayStore = 1;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VST_L_64_IP
    let Inst{31-30} = 0b10;
    let Inst{29-27} = off2568{7-5};
    let Inst{26-24} = 0b100;
    let Inst{23-20} = off2568{4-1};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b01;
    let Inst{12-10} = qu{2-0};
    let Inst{9} = off2568{0};
    let Inst{8-0} = 0b000111011;
  }

  // 8. esp.vst.l.64.xp
  def ESP_VST_L_64_XP_ASM : EspVInst<
      (outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qu, GPRPIE:$rs1),
      "esp.vst.l.64.xp\t $qu, $rs1, $rs2", [], NoItinerary> {
    bits<5> rs2;
    bits<3> qu;
    bits<5> rs1;
    bits<5> rs1r;
    let mayLoad = 0; let mayStore = 1;
    let Constraints = "$rs1r = $rs1";

    // copy from ESP_VST_L_64_XP
    let Inst{31-24} = 0b10010100;
    let Inst{23} = rs2{4};
    let Inst{22-20} = rs2{2-0};
    let Inst{19} = 0;
    let Inst{18} = rs1{4};
    let Inst{17-15} = rs1{2-0};
    let Inst{14-13} = 0b10;
    let Inst{12-10} = qu{2-0};
    let Inst{9-0} = 0b0001011111;
  }
}

def ESP_SLCI_2Q: EspVInst<(outs QR:$qyr, QR:$qwr), (ins QR:$qy, QR:$qw, select_16:$sel16),
                   "esp.slci.2q\t $qy, $qw, $sel16",
                   [(set QR:$qyr, QR:$qwr,
                      (int_riscv_esp_slci_2q QR:$qy, QR:$qw, timm:$sel16))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<4> sel16;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 0;
  let Inst{22} = sel16{3};
  let Inst{21-20} = 0b00;
  let Inst{19} = qw{2};
  let Inst{18-10} = 0b000010010;
  let Inst{9-7} = sel16{2-0};
  let Inst{6-0} = 0b1011011;
}

def ESP_SLCXXP_2Q: EspVInst<(outs QR:$qyr, QR:$qwr, GPRPIE:$rs1r), (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qy, QR:$qw),
                   "esp.slcxxp.2q\t $qy, $qw, $rs1, $rs2", 
                   [(set QR:$qyr, QR:$qwr, GPRPIE:$rs1r, (riscv_esp_slcxxp_2q_m QR:$qy, QR:$qw, GPRPIE:$rs1, GPRPIE:$rs2))]>
{
  bits<5> rs1;
  bits<5> rs2;
  bits<3> qy;
  bits<3> qw;
  bits<3> qyr;
  bits<3> qwr;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;  // Explicit state passing: all outputs visible in IR
  
  // Tied constraints: input and output registers use same physical register
  // This models hardware's in-place update behavior
  let Constraints = "$qyr = $qy, $qwr = $qw, $rs1r = $rs1";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b100000001011111;
}

// esp.src.q and esp.src.q.qup: one format, qup selected by {12} in 2.1 and
// {18} in 2.2; the .qup form adds a tied $qwr out. 2.1 takes SAR_BYTES
// explicitly (shift amount is SAR_BYTES[3:0] << 3); 2.2 drops it. The .ld.ip
// and .ld.xp forms have distinct formats and stay hand-written.
// One base for both versions: v22 selects the predicate/decoder namespace and
// flips the five bits that differ ({21}, {18}, {14}, {12}, {6}); qup sits at
// {12} in 2.1 but {18} in 2.2. sar models the SAR_BYTES input explicitly: the
// 2.2 encoding has no such operand, so 2.2 gets a codegen-only record that
// keeps it (and shares the 2.1 pattern) plus an _MC record without it.
class ESP_SrcQ_Base<bit qup, dag outs, string asmstr, list<dag> pat, bit v22,
                    bit sar = !not(v22)>
    : EspBase<outs,
              !if(sar, (ins SarBytesOp:$sar_bytes_in, QR:$qy, QR:$qw),
                       (ins QR:$qy, QR:$qw)),
              asmstr, pat, !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<3> qy;
  bits<3> qw;
  bits<3> qz;
  bits<0> sar_bytes_in;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;

  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-22} = 0b00;
  let Inst{21} = !if(v22, 0, 1);
  let Inst{20} = 0;
  let Inst{19} = qw{2};
  let Inst{18} = !if(v22, qup, 1);
  let Inst{17-15} = 0b000;
  let Inst{14} = v22;
  let Inst{13} = 0;
  let Inst{12} = !if(v22, 0, qup);
  let Inst{11-10} = 0b00;
  let Inst{9-7} = qz{2-0};
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5-0} = 0b011011;
}

multiclass ESP_SrcQ {
  defvar pat = [(set QR:$qz, (int_riscv_esp_src_q SarBytesOp:$sar_bytes_in,
                                 QR:$qy, QR:$qw))];
  // v22 = 0: ESPV 2.1 encoding (explicit SAR_BYTES input).
  def "" : ESP_SrcQ_Base<0, (outs QR:$qz), "esp.src.q\t $qz, $qw, $qy", pat,
             /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding. Codegen form (SAR_BYTES modeled) and MC form.
  let isCodeGenOnly = 1, hasSideEffects = 0 in
  def _2P2 : ESP_SrcQ_Base<0, (outs QR:$qz), "esp.src.q\t $qz, $qw, $qy", pat,
               /*v22=*/1, /*sar=*/1>;
  def _2P2_MC : ESP_SrcQ_Base<0, (outs QR:$qz), "esp.src.q\t $qz, $qw, $qy",
                  [], /*v22=*/1>;
}

multiclass ESP_SrcQQup {
  defvar pat = [(set QR:$qz, QR:$qwr,
                  (int_riscv_esp_src_q_qup SarBytesOp:$sar_bytes_in, QR:$qy,
                                           QR:$qw))];
  let Constraints = "$qwr = $qw" in {
  // v22 = 0: ESPV 2.1 encoding (explicit SAR_BYTES input).
  def "" : ESP_SrcQ_Base<1, (outs QR:$qz, QR:$qwr),
             "esp.src.q.qup\t $qz, $qw, $qy", pat, /*v22=*/0>;
  // v22 = 1: ESPV 2.2 encoding. Codegen form (SAR_BYTES modeled) and MC form.
  let isCodeGenOnly = 1, hasSideEffects = 0 in
  def _2P2 : ESP_SrcQ_Base<1, (outs QR:$qz, QR:$qwr),
               "esp.src.q.qup\t $qz, $qw, $qy", pat, /*v22=*/1, /*sar=*/1>;
  def _2P2_MC : ESP_SrcQ_Base<1, (outs QR:$qz, QR:$qwr),
                  "esp.src.q.qup\t $qz, $qw, $qy", [], /*v22=*/1>;
  }
}

defm ESP_SRC_Q : ESP_SrcQ;
defm ESP_SRC_Q_QUP : ESP_SrcQQup;

def ESP_SRC_Q_LD_IP: EspVInst<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins SarBytesOp:$sar_bytes_in, QR:$qy, GPRPIE:$rs1, QR:$qw, offset_256_16:$off25616),
                   "esp.src.q.ld.ip\t $qu, $rs1, $off25616, $qw, $qy", 
                   // Note: Shift amount is SAR_BYTES[3:0] << 3 (hardware automatically uses only low 4 bits)
                   [(set QR:$qu, GPRPIE:$rs1r, QR:$qwr, (riscv_esp_src_q_ld_ip_m SarBytesOp:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1, offset_256_16:$off25616))]>
{
  bits<0> sar_bytes_in;

  bits<3> qy;
  bits<5> rs1;
  bits<3> qw;
  bits<8> off25616;
  bits<3> qu;
  bits<5> rs1r;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1, $qwr = $qw";
  
  let Inst{31-29} = off25616{7-5};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = off25616{4-1};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off25616{0};
  let Inst{8-0} = 0b100111011;
}

def ESP_SRC_Q_LD_XP: EspVInst<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins SarBytesOp:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1, GPRPIE:$rs2),
                   "esp.src.q.ld.xp\t $qu, $rs1, $rs2, $qw, $qy", 
                   // Note: Shift amount is SAR_BYTES[3:0] << 3 (hardware automatically uses only low 4 bits)
                   // SDNode operand order matches SDTypeProfile: SAR_BYTES, qy, qw, ptr, offset_reg
                   [(set QR:$qu, GPRPIE:$rs1r, QR:$qwr, (riscv_esp_src_q_ld_xp_m SarBytesOp:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1, GPRPIE:$rs2))]> 
{
  bits<0> sar_bytes_in;

  bits<5> rs2;
  bits<3> qy;
  bits<5> rs1;
  bits<3> qw;
  bits<3> qu;
  bits<5> rs1r;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1, $qwr = $qw";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0000111011;
}


def ESP_SRCI_2Q: EspVInst<(outs QR:$qyr, QR:$qwr), (ins QR:$qy, QR:$qw, select_16:$sel16),
                   "esp.srci.2q\t $qy, $qw, $sel16",
                   [(set QR:$qyr, QR:$qwr,
                      (int_riscv_esp_srci_2q QR:$qy, QR:$qw, timm:$sel16))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<4> sel16;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 1;
  let Inst{22} = sel16{3};
  let Inst{21-20} = 0b00;
  let Inst{19} = qw{2};
  let Inst{18-10} = 0b000010010;
  let Inst{9-7} = sel16{2-0};
  let Inst{6-0} = 0b1011011;
}


// esp.srcmb.<type>.qacc and .q.qacc accumulator shift-right-concat. A 2-bit
// {size,sign} code at {31,30} (.qacc) or {28,27} (.q.qacc), identical in both
// versions. 2.1 takes sel2 ({29} resp. {26}); 2.2 replaces it with sat at the
// same bit plus rm ({28-26} resp. {22-20}). Each defm emits the isCodeGenOnly
// codegen record (phantom QACC half INS, consumed by the pattern), the
// assembly-only _MC record, and the _2P2 record, which selects through the
// op22 _pie22_m node. The .qacc forms are hasSideEffects even in 2.1 (as in
// the original, except s8, which has no 2.1 pattern); .q.qacc codegen is not.
defvar SrcmbQaccIns = (ins QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h,
                           QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h);

class ESP_SrcmbQacc_Base<bits<2> tc, dag ins, string asmstr, list<dag> pat,
                         bit v22>
    : EspBase<(outs QR:$qu), ins, asmstr, pat,
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<1> sat;
  bits<3> rm;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  bits<5> rs1;
  bits<1> sel2;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31} = tc{1};
  let Inst{30} = tc{0};
  let Inst{29} = !if(v22, sat{0}, sel2{0});
  let Inst{28} = !if(v22, rm{2}, 1);
  let Inst{27} = !if(v22, rm{1}, 1);
  let Inst{26} = !if(v22, rm{0}, 0);
  let Inst{25} = v22;
  let Inst{24} = v22;
  let Inst{23} = v22;
  let Inst{22} = 0;
  let Inst{21} = v22;
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = 0;
  let Inst{13} = !if(v22, 0, 1);
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = 0b00;
  let Inst{7} = v22;
  let Inst{6} = 0;
  let Inst{5} = !if(v22, 0, 1);
  let Inst{4-3} = 0b11;
  let Inst{2} = v22;
  let Inst{1-0} = 0b11;
}

class ESP_SrcmbQQacc_Base<bits<2> tc, dag ins, string asmstr, list<dag> pat,
                          bit v22>
    : EspBase<(outs QR:$qu), ins, asmstr, pat,
              !if(v22, "ESPV2P2", "ESPV2P1")> {
  bits<1> sat;
  bits<3> rm;
  let Predicates = !if(v22, [HasVendorXespv2p2], [HasVendorXespv2p1]);
  bits<3> qw;
  bits<1> sel2;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = v22;
  let Inst{31-29} = 0b100;
  let Inst{28} = tc{1};
  let Inst{27} = tc{0};
  let Inst{26} = !if(v22, sat{0}, sel2{0});
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 0;
  let Inst{22} = !if(v22, rm{2}, 1);
  let Inst{21} = !if(v22, rm{1}, 1);
  let Inst{20} = !if(v22, rm{0}, 0);
  let Inst{19} = qw{2};
  let Inst{18} = 1;
  let Inst{17-14} = 0b0000;
  let Inst{13} = v22;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = v22;
  let Inst{8-7} = 0b00;
  let Inst{6} = !if(v22, 0, 1);
  let Inst{5} = 0;
  let Inst{4-3} = 0b11;
  let Inst{2} = 0;
  let Inst{1-0} = 0b11;
}

class ESP_SrcmbQacc_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu),
                    (ins GPRPIE:$rs1, sat:$sat, rm:$rm),
                    mnemonic # "\t $qu, $rs1$sat$rm", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-30} = opc{1-0};
  let Inst{29} = sat{0};
  let Inst{28-26} = rm{2-0};
  let Inst{25-19} = 0b0011000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_SrcmbQacc<bits<2> tc, string mnemonic, SDPatternOperator op,
                         SDPatternOperator op22, bit cgse = 1> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom QACC ins).
  def "" : ESP_SrcmbQacc_Base<tc,
             !con(SrcmbQaccIns, (ins GPRPIE:$rs1, select_2:$sel2)),
             mnemonic # "\t $qu, $rs1, $sel2",
             [(set QR:$qu, (op QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h,
                               QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h,
                               GPRPIE:$rs1, select_2:$sel2))], /*v22=*/0> {
    let isCodeGenOnly = 1;
    let hasSideEffects = cgse;
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_SrcmbQacc_Base<tc, (ins GPRPIE:$rs1, select_2:$sel2),
              mnemonic # "\t $qu, $rs1, $sel2", [], /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat + rm instead of sel2).
  def _2P2 : ESP_SrcmbQacc_Base<tc, (ins GPRPIE:$rs1, sat:$sat, rm:$rm),
               mnemonic # "\t $qu, $rs1$sat$rm",
               [(set QR:$qu, (op22 GPRPIE:$rs1, timm:$sat, timm:$rm))],
               /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_SrcmbQacc_3P0<tc, mnemonic>;
}

class ESP_SrcmbQQacc_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu),
                    (ins QR:$qw, sat:$sat, rm:$rm),
                    mnemonic # "\t $qu, $qw$sat$rm", []> {
  bits<3> qu;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b000;
  let Inst{28-27} = opc{1-0};
  let Inst{26} = 0;
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0101;
  let Inst{19} = qw{2};
  let Inst{18} = sat{0};
  let Inst{17-15} = rm{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

multiclass ESP_SrcmbQQacc<bits<2> tc, string mnemonic, SDPatternOperator op,
                          SDPatternOperator op22> {
  // v22 = 0: ESPV 2.1 encoding (codegen form, phantom QACC ins).
  def "" : ESP_SrcmbQQacc_Base<tc,
             !con(SrcmbQaccIns, (ins QR:$qw, select_2:$sel2)),
             mnemonic # "\t $qu, $qw, $sel2",
             [(set QR:$qu, (op QACC_L_LOW:$qacc_l_l, QACC_L_HIGH:$qacc_l_h,
                               QACC_H_LOW:$qacc_h_l, QACC_H_HIGH:$qacc_h_h,
                               QR:$qw, select_2:$sel2))], /*v22=*/0> {
    let isCodeGenOnly = 1;
  }
  // v22 = 0: ESPV 2.1 encoding (assembly-only form).
  def _MC : ESP_SrcmbQQacc_Base<tc, (ins QR:$qw, select_2:$sel2),
              mnemonic # "\t $qu, $qw, $sel2", [], /*v22=*/0> {
    let hasSideEffects = 1;
  }
  // v22 = 1: ESPV 2.2 encoding (sat + rm instead of sel2).
  def _2P2 : ESP_SrcmbQQacc_Base<tc, (ins QR:$qw, sat:$sat, rm:$rm),
               mnemonic # "\t $qu, $qw$sat$rm",
               [(set QR:$qu, (op22 QR:$qw, timm:$sat, timm:$rm))], /*v22=*/1>;
  // ESPV 3.0 encoding.
  def _3P0 : ESP_SrcmbQQacc_3P0<tc, mnemonic>;
}

defm ESP_SRCMB_S8_QACC  : ESP_SrcmbQacc<0b01, "esp.srcmb.s8.qacc",  null_frag,
                                         riscv_esp_srcmb_s8_qacc_pie22_m, 0>;
defm ESP_SRCMB_S16_QACC : ESP_SrcmbQacc<0b11, "esp.srcmb.s16.qacc", riscv_esp_srcmb_s16_qacc_m,
                                         riscv_esp_srcmb_s16_qacc_pie22_m>;
defm ESP_SRCMB_U8_QACC  : ESP_SrcmbQacc<0b00, "esp.srcmb.u8.qacc",  riscv_esp_srcmb_u8_qacc_m,
                                         riscv_esp_srcmb_u8_qacc_pie22_m>;
defm ESP_SRCMB_U16_QACC : ESP_SrcmbQacc<0b10, "esp.srcmb.u16.qacc", riscv_esp_srcmb_u16_qacc_m,
                                         riscv_esp_srcmb_u16_qacc_pie22_m>;
defm ESP_SRCMB_S8_Q_QACC  : ESP_SrcmbQQacc<0b01, "esp.srcmb.s8.q.qacc",  riscv_esp_srcmb_s8_q_qacc_m,
                                           riscv_esp_srcmb_s8_q_qacc_pie22_m>;
defm ESP_SRCMB_S16_Q_QACC : ESP_SrcmbQQacc<0b11, "esp.srcmb.s16.q.qacc", riscv_esp_srcmb_s16_q_qacc_m,
                                           riscv_esp_srcmb_s16_q_qacc_pie22_m>;
defm ESP_SRCMB_U8_Q_QACC  : ESP_SrcmbQQacc<0b00, "esp.srcmb.u8.q.qacc",  riscv_esp_srcmb_u8_q_qacc_m,
                                           riscv_esp_srcmb_u8_q_qacc_pie22_m>;
defm ESP_SRCMB_U16_Q_QACC : ESP_SrcmbQQacc<0b10, "esp.srcmb.u16.q.qacc", riscv_esp_srcmb_u16_q_qacc_m,
                                           riscv_esp_srcmb_u16_q_qacc_pie22_m>;


def ESP_SRCQ_128_ST_INCP: EspVInst<(outs GPRPIE:$rs1r), (ins SarBytesOp:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1),
                   "esp.srcq.128.st.incp\t $qw, $qy, $rs1", 
                   // Note: Shift amount is SAR_BYTES[3:0] << 3 (hardware automatically uses only low 4 bits)
                   [(set GPRPIE:$rs1r, (riscv_esp_srcq_128_st_incp_m SarBytesOp:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1))]> 
{
  bits<0> sar_bytes_in;

  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0000;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b100000001011011;
}

def ESP_SRCXXP_2Q: EspVInst<(outs QR:$qyr, QR:$qwr, GPRPIE:$rs1r), (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qy, QR:$qw),
                   "esp.srcxxp.2q\t $qy, $qw, $rs1, $rs2", 
                   [(set QR:$qyr, QR:$qwr, GPRPIE:$rs1r, (riscv_esp_srcxxp_2q_m QR:$qy, QR:$qw, GPRPIE:$rs1, GPRPIE:$rs2))]> 
{
  bits<5> rs1;
  bits<5> rs2;
  bits<3> qy;
  bits<3> qw;
  bits<3> qyr;
  bits<3> qwr;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;  // Explicit state passing: all outputs visible in IR
  
  // Tied constraints: input and output registers use same physical register
  // This models hardware's in-place update behavior
  let Constraints = "$qyr = $qy, $qwr = $qw, $rs1r = $rs1";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b100010001011111;
}

class ESP_SRS_S_XACC_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.srs.s.xacc\t $rd, $rs1", pat> {
  bits<5> rs1;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31-19} = 0b1001010011110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

let isCodeGenOnly = 1 in
def ESP_SRS_S_XACC: ESP_SRS_S_XACC_Base<(outs GPRPIE:$rd, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1),
                   // Mixed model: XACC as {i32 low, i32 high}
                   // XACC is explicit in intrinsic (takes XACC as {i32 low, i32 high} input, returns new XACC as {i32 low, i32 high})
                   // Instruction performs arithmetic right shift on XACC, saturates to 32-bit signed, writes back to XACC
                   // Return value: saturated 32-bit signed value + new XACC {i32 low, i32 high}
                   // Pattern matches SDNode which returns {i32, i32, i32} to instruction outputs {GPRPIE:$rd, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out}
                   []>;

def ESP_SRS_S_XACC_MC: ESP_SRS_S_XACC_Base<(outs GPRPIE:$rd), (ins GPRPIE:$rs1), []> {
  let hasSideEffects = 1;
}


class ESP_SRS_U_XACC_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.srs.u.xacc\t $rd, $rs1", pat> {
  bits<5> rs1;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31-19} = 0b1000010011110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b1011111;
}

let isCodeGenOnly = 1 in
def ESP_SRS_U_XACC: ESP_SRS_U_XACC_Base<(outs GPRPIE:$rd, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1),
                   // Mixed model: XACC as {i32 low, i32 high}
                   // XACC is explicit in intrinsic (takes XACC as {i32 low, i32 high} input, returns new XACC as {i32 low, i32 high})
                   // Instruction performs arithmetic right shift on XACC, saturates to 32-bit unsigned, writes back to XACC
                   // Return value: saturated 32-bit unsigned value + new XACC {i32 low, i32 high}
                   // Pattern matches SDNode which returns {i32, i32, i32} to instruction outputs {GPRPIE:$rd, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out}
                   []>;

def ESP_SRS_U_XACC_MC: ESP_SRS_U_XACC_Base<(outs GPRPIE:$rd), (ins GPRPIE:$rs1), []> {
  let hasSideEffects = 1;
}


def ESP_VSL_32: EspVInst<(outs QR:$qu), (ins QR:$qy, SARReg:$sar_in),
                   "esp.vsl.32\t $qu, $qy", 
                   // SAR is explicit in intrinsic (SAR is input parameter, i32)
                   // Hardware automatically extracts SAR[5:0] for shift amount
                   [(set QR:$qu, (int_riscv_esp_vsl_32 QR:$qy, (i32 0), SARReg:$sar_in))]> 
{
  bits<3> qy;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-13} = 0b0000000100000;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011011;
}

def ESP_VSLD_16: EspVInst<(outs QR:$qu), (ins QR:$qy, QR:$qw),
                   "esp.vsld.16\t $qu, $qy, $qw", 
                   [(set QR:$qu, (int_riscv_esp_vsld_16 QR:$qy, QR:$qw, (i32 0), (i32 7)))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0010;
  let Inst{19} = qw{2};
  let Inst{18-13} = 0b000000;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}

def ESP_VSLD_32: EspVInst<(outs QR:$qu), (ins QR:$qy, QR:$qw),
                   "esp.vsld.32\t $qu, $qy, $qw", 
                   [(set QR:$qu, (int_riscv_esp_vsld_32 QR:$qy, QR:$qw, (i32 0), (i32 7)))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0001;
  let Inst{19} = qw{2};
  let Inst{18-13} = 0b000000;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}

def ESP_VSLD_8: EspVInst<(outs QR:$qu), (ins QR:$qy, QR:$qw),
                   "esp.vsld.8\t $qu, $qy, $qw", 
                   [(set QR:$qu, (int_riscv_esp_vsld_8 QR:$qy, QR:$qw, (i32 0), (i32 7)))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0000;
  let Inst{19} = qw{2};
  let Inst{18-13} = 0b000000;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}


def ESP_VSRD_16: EspVInst<(outs QR:$qu), (ins QR:$qy, QR:$qw),
                   "esp.vsrd.16\t $qu, $qy, $qw", 
                   [(set QR:$qu, (int_riscv_esp_vsrd_16 QR:$qy, QR:$qw, (i32 0), (i32 7)))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0110;
  let Inst{19} = qw{2};
  let Inst{18-13} = 0b000000;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}

def ESP_VSRD_32: EspVInst<(outs QR:$qu), (ins QR:$qy, QR:$qw),
                   "esp.vsrd.32\t $qu, $qy, $qw", 
                   [(set QR:$qu, (int_riscv_esp_vsrd_32 QR:$qy, QR:$qw, (i32 0), (i32 7)))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0101;
  let Inst{19} = qw{2};
  let Inst{18-13} = 0b000000;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}

def ESP_VSRD_8: EspVInst<(outs QR:$qu), (ins QR:$qy, QR:$qw),
                   "esp.vsrd.8\t $qu, $qy, $qw", 
                   [(set QR:$qu, (int_riscv_esp_vsrd_8 QR:$qy, QR:$qw, (i32 0), (i32 7)))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-13} = 0b000000;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0001011111;
}

class ESP_ST_S_XACC_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.st.s.xacc.ip\t $rs1, $off2568", pat> {
  bits<5> rs1;
  bits<8> off2568;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31} = 1;
  let Inst{30} = off2568{7};
  let Inst{29-24} = 0b100000;
  let Inst{23-20} = off2568{6-3};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = off2568{2-0};
  let Inst{9-0} = 0b0110111011;
}

let isCodeGenOnly = 1 in
def ESP_ST_S_XACC_IP: ESP_ST_S_XACC_IP_Base<(outs GPRPIE:$rs1r, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1, offset_256_8:$off2568),
                   []> {
  let Constraints = "$rs1r = $rs1, $xacc_low_out = $xacc_low_in, $xacc_high_out = $xacc_high_in";
}

def ESP_ST_S_XACC_IP_MC: ESP_ST_S_XACC_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}


class ESP_ST_U_XACC_IP_Base<dag outs, dag ins, list<dag> pat>
    : EspVInst<outs, ins, "esp.st.u.xacc.ip\t $rs1, $off2568", pat> {
  bits<5> rs1;
  bits<8> off2568;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  let Inst{31} = 0;
  let Inst{30} = off2568{7};
  let Inst{29-24} = 0b100000;
  let Inst{23-20} = off2568{6-3};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = off2568{2-0};
  let Inst{9-0} = 0b0110111011;
}

let isCodeGenOnly = 1 in
def ESP_ST_U_XACC_IP: ESP_ST_U_XACC_IP_Base<(outs GPRPIE:$rs1r, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1, offset_256_8:$off2568),
                   []> {
  let Constraints = "$rs1r = $rs1, $xacc_low_out = $xacc_low_in, $xacc_high_out = $xacc_high_in";
}

def ESP_ST_U_XACC_IP_MC: ESP_ST_U_XACC_IP_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568), []> {
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}

let usesCustomInserter = 1 in 
def ESP_CMUL_U16_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, select_4:$sel4, rm:$rm, imm8:$qz),
				"!esp_cmul_u16_2p2_p $qz, $qx, $qy, $sel4$sat$rm",
			[(int_riscv_esp_cmul_u16_2p2 timm:$qx, timm:$qy, timm:$sat, timm:$sel4, timm:$rm, timm:$qz)]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U16_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, select_4:$sel4, rm:$rm, imm8:$qz, imm8:$qu),
				"!esp_cmul_u16_ld_incp_2p2_p $qu, $rs1, $qz, $qx, $qy, $sel4$sat$rm",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u16_ld_incp_2p2 timm:$qx, timm:$qy, GPRPIE:$rs1, timm:$sat, timm:$sel4, timm:$rm, timm:$qz, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U16_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, select_4:$sel4, rm:$rm, imm8:$qz),
				"!esp_cmul_u16_st_incp_2p2_p $qu, $rs1, $qz, $qx, $qy, $sel4$sat$rm",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u16_st_incp_2p2 timm:$qx, timm:$qy, timm:$qu, GPRPIE:$rs1, timm:$sat, timm:$sel4, timm:$rm, timm:$qz))]>;

let usesCustomInserter = 1 in 
def ESP_CMUL_U8_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, select_4:$sel4, rm:$rm, imm8:$qz),
				"!esp_cmul_u8_2p2_p $qz, $qx, $qy, $sel4$sat$rm",
			[(int_riscv_esp_cmul_u8_2p2 timm:$qx, timm:$qy, timm:$sat, timm:$sel4, timm:$rm, timm:$qz)]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U8_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, select_4:$sel4, rm:$rm, imm8:$qz, imm8:$qu),
				"!esp_cmul_u8_ld_incp_2p2_p $qu, $rs1, $qz, $qx, $qy, $sel4$sat$rm",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u8_ld_incp_2p2 timm:$qx, timm:$qy, GPRPIE:$rs1, timm:$sat, timm:$sel4, timm:$rm, timm:$qz, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_CMUL_U8_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, select_4:$sel4, rm:$rm, imm8:$qz),
				"!esp_cmul_u8_st_incp_2p2_p $qu, $rs1, $qz, $qx, $qy, $sel4$sat$rm",
			[(set GPRPIE:$rs1r, (int_riscv_esp_cmul_u8_st_incp_2p2 timm:$qx, timm:$qy, timm:$qu, GPRPIE:$rs1, timm:$sat, timm:$sel4, timm:$rm, timm:$qz))]>;

def ESP_VABS_16_2P2: Esp32V2P2Inst<(outs QR:$qv), (ins QR:$qy),
                   "esp.vabs.16\t $qv, $qy", [(set QR:$qv, (int_riscv_esp_vabs_16 QR:$qy))]> 
{
  bits<3> qy;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b000;
  let Inst{22-20} = qv{2-0};
  let Inst{19-0} = 0b01000100001000011011;
}

def ESP_VABS_32_2P2: Esp32V2P2Inst<(outs QR:$qv), (ins QR:$qy),
                   "esp.vabs.32\t $qv, $qy", [(set QR:$qv, (int_riscv_esp_vabs_32 QR:$qy))]> 
{
  bits<3> qy;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b000;
  let Inst{22-20} = qv{2-0};
  let Inst{19-0} = 0b00100100001000011011;
}

def ESP_VABS_8_2P2: Esp32V2P2Inst<(outs QR:$qv), (ins QR:$qy),
                   "esp.vabs.8\t $qv, $qy", [(set QR:$qv, (int_riscv_esp_vabs_8 QR:$qy))]> 
{
  bits<3> qy;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b000;
  let Inst{22-20} = qv{2-0};
  let Inst{19-0} = 0b00000100001000011011;
}

def ESP_VADD_S16_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vadd_s16_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S16_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vadd_s16_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S16_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vadd_s16_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S32_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vadd_s32_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S32_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vadd_s32_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S32_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vadd_s32_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S8_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vadd_s8_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S8_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vadd_s8_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_S8_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vadd_s8_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U16_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vadd_u16_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U16_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vadd_u16_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U16_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vadd_u16_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U32_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vadd_u32_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U32_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vadd_u32_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U32_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vadd_u32_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U8_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vadd_u8_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U8_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vadd_u8_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VADD_U8_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vadd_u8_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VCLAMP_S16_2P2: Esp32V2P2Inst<(outs QR:$qz), (ins QR:$qx, select_16:$sel16),
                   "esp.vclamp.s16\t $qz, $qx, $sel16", [(set QR:$qz, (int_riscv_esp_vclamp_s16 QR:$qx, timm:$sel16))]> 
{
  bits<3> qx;
  bits<4> sel16;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-19} = 0b0000000000;
  let Inst{18-15} = sel16{3-0};
  let Inst{14-10} = 0b10100;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_VMUL_S16_S8XS8_2P2: Esp32V2P2Inst<(outs QR:$qz, QR:$qv), (ins QR:$qx, QR:$qy, rm:$rm),
                   "esp.vmul.s16.s8xs8\t $qz, $qv, $qx, $qy$rm", [(set QR:$qz, QR:$qv, (riscv_esp_vmul_s16_s8xs8_pie22_m QR:$qx, QR:$qy, (i32 0), timm:$rm))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> rm;
  bits<3> qz;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18-16} = rm{2-0};
  let Inst{15-10} = 0b000000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_VMUL_S32_S16XS16_2P2: Esp32V2P2Inst<(outs QR:$qz, QR:$qv), (ins QR:$qx, QR:$qy, rm:$rm),
                   "esp.vmul.s32.s16xs16\t $qz, $qv, $qx, $qy$rm", [(set QR:$qz, QR:$qv, (riscv_esp_vmul_s32_s16xs16_pie22_m QR:$qx, QR:$qy, (i32 0), timm:$rm))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> rm;
  bits<3> qz;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b101;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18-16} = rm{2-0};
  let Inst{15-10} = 0b100000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

let usesCustomInserter = 1 in 
def ESP_VSADDS_S16_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vsadds_s16_2p2_p $qv, $qx, $rs1$sat",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSADDS_S8_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vsadds_s8_2p2_p $qv, $qx, $rs1$sat",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSADDS_U16_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vsadds_u16_2p2_p $qv, $qx, $rs1$sat",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSADDS_U8_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vsadds_u8_2p2_p $qv, $qx, $rs1$sat",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_S16_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vssubs_s16_2p2_p $qv, $qx, $rs1$sat",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_S8_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vssubs_s8_2p2_p $qv, $qx, $rs1$sat",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_U16_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vssubs_u16_2p2_p $qv, $qx, $rs1$sat",
			[]>;

let usesCustomInserter = 1 in 
def ESP_VSSUBS_U8_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, imm8:$qx, sat:$sat, imm8:$qv),
				"!esp_vssubs_u8_2p2_p $qv, $qx, $rs1$sat",
			[]>;

def ESP_VSUB_S16_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vsub_s16_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S16_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vsub_s16_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S16_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vsub_s16_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S32_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vsub_s32_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S32_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vsub_s32_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S32_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vsub_s32_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S8_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vsub_s8_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S8_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vsub_s8_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_S8_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vsub_s8_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U16_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vsub_u16_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U16_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vsub_u16_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U16_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vsub_u16_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U32_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vsub_u32_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U32_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vsub_u32_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U32_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vsub_u32_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U8_2P2_P : PseudoEsp<(outs), (ins imm8:$qx, imm8:$qy, sat:$sat, imm8:$qv),
				"!esp_vsub_u8_2p2_p $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U8_LD_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, GPRPIE:$rs1, sat:$sat, imm8:$qv, imm8:$qu),
				"!esp_vsub_u8_ld_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

def ESP_VSUB_U8_ST_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins imm8:$qx, imm8:$qy, imm8:$qu, GPRPIE:$rs1, sat:$sat, imm8:$qv),
				"!esp_vsub_u8_st_incp_2p2_p $qu, $rs1, $qv, $qx, $qy$sat",
			[]>;

let usesCustomInserter = 1 in
def ESP_ADDX2_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd),
				"!esp_addx2_2p2_p $rd, $rs1, $rs2",
			[(int_riscv_esp_addx2_2p2 GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd)]>;

let usesCustomInserter = 1 in
def ESP_ADDX4_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd),
				"!esp_addx4_2p2_p $rd, $rs1, $rs2",
			[(int_riscv_esp_addx4_2p2 GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd)]>;

def ESP_SAT_2P2: Esp32V2P2Inst<(outs GPR:$rs2r), (ins GPR:$rd, GPR:$rs1, GPR:$rs2),
                   "esp.sat\t $rs2, $rd, $rs1", []> 
{
  bits<5> rd;
  bits<5> rs1;
  bits<5> rs2;
  bits<5> rs2r;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$rs2r = $rs2";
  
  let Inst{31-25} = 0b0100000;
  let Inst{24-20} = rs2{4-0};
  let Inst{19-15} = rs1{4-0};
  let Inst{14-12} = 0b010;
  let Inst{11-7} = rd{4-0};
  let Inst{6-0} = 0b0110011;
}

let usesCustomInserter = 1, Constraints = "$rs2r = $rs2" in 
def ESP_SAT_2P2_P : PseudoEsp<(outs GPRPIE:$rs2r), (ins GPRPIE:$rd, GPRPIE:$rs1, GPRPIE:$rs2),
				"!esp_sat_2p2_p $rs2, $rd, $rs1",
			[(set GPRPIE:$rs2r, (int_riscv_esp_sat_2p2 GPRPIE:$rd, GPRPIE:$rs1, GPRPIE:$rs2))]>;

let usesCustomInserter = 1 in
def ESP_SUBX2_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd),
				"!esp_subx2_2p2_p $rd, $rs1, $rs2",
			[(int_riscv_esp_subx2_2p2 GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd)]>;

let usesCustomInserter = 1 in
def ESP_SUBX4_2P2_P : PseudoEsp<(outs), (ins GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd),
				"!esp_subx4_2p2_p $rd, $rs1, $rs2",
			[(int_riscv_esp_subx4_2p2 GPRPIE:$rs1, GPRPIE:$rs2, GPRPIE:$rd)]>;

def ESP_ANDQ_2P2: Esp32V2P2Inst<(outs QR:$qz), (ins QR:$qx, QR:$qy),
                   "esp.andq\t $qz, $qx, $qy",
                   [(set QR:$qz, (int_riscv_esp_andq QR:$qx, QR:$qy))]> 
{
  let isCommutable = 1;
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-10} = 0b0110000000000000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_NOTQ_2P2: Esp32V2P2Inst<(outs QR:$qz), (ins QR:$qx),
                   "esp.notq\t $qz, $qx",
                   [(set QR:$qz, (int_riscv_esp_notq QR:$qx))]> 
{
  bits<3> qx;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-10} = 0b0000110000100000000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_ORQ_2P2: Esp32V2P2Inst<(outs QR:$qz), (ins QR:$qx, QR:$qy),
                   "esp.orq\t $qz, $qx, $qy",
                   [(set QR:$qz, (int_riscv_esp_orq QR:$qx, QR:$qy))]> 
{
  let isCommutable = 1;
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-10} = 0b0100000000000000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_XORQ_2P2: Esp32V2P2Inst<(outs QR:$qz), (ins QR:$qx, QR:$qy),
                   "esp.xorq\t $qz, $qx, $qy",
                   [(set QR:$qz, (int_riscv_esp_xorq QR:$qx, QR:$qy))]> 
{
  let isCommutable = 1;
  bits<3> qx;
  bits<3> qy;
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-10} = 0b0100000100000000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_MOVI_16_A_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins QR:$qy, select_16:$sel16),
                   "esp.movi.16.a\t $qy, $rd, $sel16", []> 
{
  bits<3> qy;
  bits<4> sel16;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0011000;
  let Inst{18-15} = sel16{3-0};
  let Inst{14-11} = 0b0100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVI_16_Q_2P2: Esp32V2P2Inst<(outs QR:$qy), (ins GPRPIE:$rs1, select_16:$sel16),
                   "esp.movi.16.q\t $qy, $rs1, $sel16", []> 
{
  bits<5> rs1;
  bits<4> sel16;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0011010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0100;
  let Inst{10-7} = sel16{3-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVI_32_A_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins QR:$qy, select_4:$sel4),
                   "esp.movi.32.a\t $qy, $rd, $sel4", []> 
{
  bits<3> qy;
  bits<2> sel4;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b001;
  let Inst{22} = sel4{1};
  let Inst{21-19} = 0b100;
  let Inst{18} = sel4{0};
  let Inst{17-11} = 0b0000100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVI_32_Q_2P2: Esp32V2P2Inst<(outs QR:$qy), (ins GPRPIE:$rs1, select_4:$sel4),
                   "esp.movi.32.q\t $qy, $rs1, $sel4", []> 
{
  bits<5> rs1;
  bits<2> sel4;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0010110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0100;
  let Inst{10-9} = sel4{1-0};
  let Inst{8-0} = 0b000011011;
}

def ESP_MOVI_8_A_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins QR:$qy, select_16:$sel16),
                   "esp.movi.8.a\t $qy, $rd, $sel16", []> 
{
  bits<3> qy;
  bits<4> sel16;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0010000;
  let Inst{18-15} = sel16{3-0};
  let Inst{14-11} = 0b0100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVI_8_Q_2P2: Esp32V2P2Inst<(outs QR:$qy), (ins GPRPIE:$rs1, select_16:$sel16),
                   "esp.movi.8.q\t $qy, $rs1, $sel16", []> 
{
  bits<5> rs1;
  bits<4> sel16;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0010010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0100;
  let Inst{10-7} = sel16{3-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVX_R_CFG_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins),
                   "esp.movx.r.cfg\t $rd", [(set GPRPIE:$rd, (int_riscv_esp_movx_r_cfg))]> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-11} = 0b100000001000000000100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVX_R_FFT_BIT_WIDTH_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins),
                   "esp.movx.r.fft.bit.width\t $rd", []> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-11} = 0b100001001000000000100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

let Predicates = [HasESPV2P2Instructions] in
def ESP_MOVX_R_FFT_BIT_WIDTH_M_2P2_P : PseudoEsp<(outs GPRPIE:$rd), (ins GPRPIE:$token),
				"!esp_movx_r_fft_bit_width_m_2p2_p $rd, $token",
			[(set GPRPIE:$rd, (int_riscv_esp_movx_r_fft_bit_width GPRPIE:$token))]>
{
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
}

def ESP_MOVX_R_PERF_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins GPRPIE:$rs1),
                   "esp.movx.r.perf\t $rd, $rs1", []> 
{
  bits<5> rs1;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-19} = 0b1000110010000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVX_R_SAR_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins),
                   "esp.movx.r.sar\t $rd", []> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-11} = 0b100000001100000000100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

class ESP_MOVX_R_SAR_BYTES_2P2_Base<dag outs, dag ins, list<dag> pat>
    : Esp32V2P2Inst<outs, ins, "esp.movx.r.sar.bytes\t $rd", pat> {
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-11} = 0b100010001100000000100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_MOVX_R_SAR_BYTES_2P2
    : ESP_MOVX_R_SAR_BYTES_2P2_Base<(outs GPRPIE:$rd), (ins SAR_BYTESReg:$sar_bytes_in), [(set GPRPIE:$rd, (int_riscv_esp_movx_r_sar_bytes SAR_BYTESReg:$sar_bytes_in))]>;

def ESP_MOVX_R_SAR_BYTES_2P2_MC
    : ESP_MOVX_R_SAR_BYTES_2P2_Base<(outs GPRPIE:$rd), (ins), []> {
  let hasSideEffects = 1;
}

def ESP_MOVX_R_XACC_H_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins),
                   "esp.movx.r.xacc.h\t $rd", []> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-11} = 0b100011001100000000100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVX_R_XACC_L_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins),
                   "esp.movx.r.xacc.l\t $rd", []> 
{
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-11} = 0b100001001100000000100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_MOVX_W_CFG_2P2: Esp32V2P2Inst<(outs), (ins GPRPIE:$rs1),
                   "esp.movx.w.cfg\t $rs1", []> 
{
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-19} = 0b1001000010000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b010000000011011;
}

def ESP_MOVX_W_FFT_BIT_WIDTH_2P2: Esp32V2P2Inst<(outs), (ins GPRPIE:$rs1),
                   "esp.movx.w.fft.bit.width\t $rs1", []> 
{
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-19} = 0b1001010010000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b010000000011011;
}

let Predicates = [HasESPV2P2Instructions], usesCustomInserter = 1,
    Constraints = "$rd = $rs1" in
def ESP_MOVX_W_FFT_BIT_WIDTH_M_2P2_P : PseudoEsp<(outs GPRPIE:$rd), (ins GPRPIE:$rs1),
				"!esp_movx_w_fft_bit_width_m_2p2_p $rd, $rs1",
			[(set GPRPIE:$rd, (int_riscv_esp_movx_w_fft_bit_width GPRPIE:$rs1))]>
{
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
}

def ESP_MOVX_W_PERF_2P2: Esp32V2P2Inst<(outs), (ins GPRPIE:$rs1),
                   "esp.movx.w.perf\t $rs1", []> 
{
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-19} = 0b1001110010000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b010000000011011;
}

def ESP_MOVX_W_SAR_2P2: Esp32V2P2Inst<(outs), (ins GPRPIE:$rs1),
                   "esp.movx.w.sar\t $rs1", []> 
{
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-19} = 0b1001000011000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b010000000011011;
}

class ESP_MOVX_W_SAR_BYTES_2P2_Base<dag outs, dag ins, list<dag> pat>
    : Esp32V2P2Inst<outs, ins, "esp.movx.w.sar.bytes\t $rs1", pat> {
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-19} = 0b1001100011000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b010000000011011;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_MOVX_W_SAR_BYTES_2P2
    : ESP_MOVX_W_SAR_BYTES_2P2_Base<(outs SAR_BYTESReg:$sar_bytes_out), (ins GPRPIE:$rs1), [(set SAR_BYTESReg:$sar_bytes_out, (int_riscv_esp_movx_w_sar_bytes GPRPIE:$rs1))]>;

def ESP_MOVX_W_SAR_BYTES_2P2_MC
    : ESP_MOVX_W_SAR_BYTES_2P2_Base<(outs), (ins GPRPIE:$rs1), []> {
  let hasSideEffects = 1;
}

def ESP_MOVX_W_XACC_H_2P2: Esp32V2P2Inst<(outs), (ins GPRPIE:$rs1),
                   "esp.movx.w.xacc.h\t $rs1", []> 
{
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-19} = 0b1001110011000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b010000000011011;
}

def ESP_MOVX_W_XACC_L_2P2: Esp32V2P2Inst<(outs), (ins GPRPIE:$rs1),
                   "esp.movx.w.xacc.l\t $rs1", []> 
{
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-19} = 0b1001010011000;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b010000000011011;
}

def ESP_VUNZIP_16_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vunzip.16\t $qx, $qy", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100001100010000000011011;
}

def ESP_VUNZIP_32_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vunzip.32\t $qx, $qy", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100001010010000000011011;
}

def ESP_VUNZIP_8_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vunzip.8\t $qx, $qy", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100001000010000000011011;
}

def ESP_VUNZIPT_16_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vunzipt.16\t $qx, $qy, $qw", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000010011100011011;
}

def ESP_VUNZIPT_8_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vunzipt.8\t $qx, $qy, $qw", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000010010100011011;
}

def ESP_VZIP_16_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vzip.16\t $qx, $qy", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100000100010000000011011;
}

def ESP_VZIP_32_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vzip.32\t $qx, $qy", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100000010010000000011011;
}

def ESP_VZIP_8_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr), (ins QR:$qx, QR:$qy),
                   "esp.vzip.8\t $qx, $qy", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qxr;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-0} = 0b10100000000010000000011011;
}

def ESP_VZIPT_16_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vzipt.16\t $qx, $qy, $qw", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000010001100011011;
}

def ESP_VZIPT_8_2P2: Esp32V2P2Inst<(outs QR:$qxr, QR:$qyr, QR:$qwr), (ins QR:$qx, QR:$qy, QR:$qw),
                   "esp.vzipt.8\t $qx, $qy, $qw", []> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qxr;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000010000100011011;
}

def ESP_ZERO_Q_2P2: Esp32V2P2Inst<(outs QR:$qz), (ins),
                   "esp.zero.q\t $qz", []> 
{
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-10} = 0b0000000000000000000100;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_ZERO_QACC_2P2: Esp32V2P2Inst<(outs QACCLLowOp:$qacc_l_l, QACCLHighOp:$qacc_l_h, QACCHLowOp:$qacc_h_l, QACCHHighOp:$qacc_h_h), (ins),
                   "esp.zero.qacc\t", []>
{
  bits<0> qacc_l_l;
  bits<0> qacc_l_h;
  bits<0> qacc_h_l;
  bits<0> qacc_h_h;

  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-0} = 0b00000000000000000000001000011011;
}

def ESP_ZERO_XACC_2P2: Esp32V2P2Inst<(outs XACCLowOp:$xacc_low, XACCHighOp:$xacc_high), (ins),
                   "esp.zero.xacc\t", []>
{
  bits<0> xacc_low;
  bits<0> xacc_high;

  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  let Inst{31-0} = 0b00000000000000000000000000011011;
}

def ESP_FFT_AMS_S16_LD_INCP_2P2: Esp32V2P2Inst<(outs QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r), (ins QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, select_2:$sel2, sat:$sat),
                   "esp.fft.ams.s16.ld.incp\t $qu, $rs1, $qz, $qv, $qx, $qw, $qy, $sel2$sat", [(set QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r, (riscv_esp_fft_ams_s16_ld_incp_pie22_m QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, timm:$sel2, timm:$sat))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<1> sel2;
  bits<1> sat;
  bits<3> qu;
  bits<3> qz;
  bits<3> qv;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sat{0};
  let Inst{13} = 0;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011011;
}

def ESP_FFT_AMS_S16_LD_INCP_UAUP_2P2: Esp32V2P2Inst<(outs QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r), (ins QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, select_2:$sel2, sat:$sat),
                   "esp.fft.ams.s16.ld.incp.uaup\t $qu, $rs1, $qz, $qv, $qx, $qw, $qy, $sel2$sat", [(set QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r, (riscv_esp_fft_ams_s16_ld_incp_uaup_pie22_m QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, timm:$sel2, timm:$sat))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<1> sel2;
  bits<1> sat;
  bits<3> qu;
  bits<3> qz;
  bits<3> qv;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sat{0};
  let Inst{13} = 0;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111011;
}

def ESP_FFT_AMS_S16_LD_R32_DECP_2P2: Esp32V2P2Inst<(outs QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r), (ins QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, select_2:$sel2, sat:$sat),
                   "esp.fft.ams.s16.ld.r32.decp\t $qu, $rs1, $qz, $qv, $qx, $qw, $qy, $sel2$sat", [(set QR:$qu, QR:$qz, QR:$qv, GPRPIE:$rs1r, (riscv_esp_fft_ams_s16_ld_r32_decp_pie22_m QR:$qx, QR:$qy, QR:$qw, GPRPIE:$rs1, timm:$sel2, timm:$sat))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<1> sel2;
  bits<1> sat;
  bits<3> qu;
  bits<3> qz;
  bits<3> qv;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sat{0};
  let Inst{13} = 1;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111011;
}

def ESP_FFT_AMS_S16_ST_INCP_2P2: Esp32V2P2Inst<(outs QR:$qz, GPRPIE:$rs1r, GPRPIE:$rs2r), (ins QR:$qx, QR:$qy, QR:$qw, QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2, select_2:$sel2, sat:$sat),
                   "esp.fft.ams.s16.st.incp\t $qu, $qz, $rs2, $rs1, $qx, $qw, $qy, $sel2$sat", [(set QR:$qz, GPRPIE:$rs1r, GPRPIE:$rs2r, (riscv_esp_fft_ams_s16_st_incp_pie22_m QR:$qx, QR:$qy, QR:$qw, QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2, timm:$sel2, timm:$sat))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<3> qw;
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs2;
  bits<1> sel2;
  bits<1> sat;
  bits<3> qz;
  bits<5> rs1r;
  bits<5> rs2r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1, $rs2r = $rs2";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sel2{0};
  let Inst{13} = sat{0};
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_FFT_BITREV_2P2: Esp32V2P2Inst<(outs GPRPIE:$rs1r, QR:$qvr), (ins GPRPIE:$rs1, QR:$qv),
                   "esp.fft.bitrev\t $qv, $rs1", []> 
{
  bits<5> rs1;
  bits<3> qv;
  bits<5> rs1r;
  bits<3> qvr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1, $qvr = $qv";
  
  let Inst{31-23} = 0b000000000;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b100000000011011;
}

let Predicates = [HasESPV2P2Instructions] in
def ESP_FFT_BITREV_2P2_M_P : PseudoEsp<(outs GPRPIE:$rs1r, QR:$qvr),
				(ins GPRPIE:$rs1, GPRPIE:$bit_width),
				"!esp_fft_bitrev_2p2_m_p $rs1, $bit_width",
			[(set GPRPIE:$rs1r, QR:$qvr,
			  (riscv_esp_fft_bitrev_m GPRPIE:$rs1, i32:$bit_width))]>
{
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
}

def ESP_FFT_CMUL_S16_LD_XP_2P2: Esp32V2P2Inst<(outs QR:$qz, QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat, select_8:$sel8),
                   "esp.fft.cmul.s16.ld.xp\t $qu, $rs1, $rs2, $qz, $qy, $qx, $sel8$sat", [(set QR:$qz, QR:$qu, GPRPIE:$rs1r, (riscv_esp_fft_cmul_s16_ld_xp_pie22_m QR:$qx, QR:$qy, GPRPIE:$rs2, GPRPIE:$rs1, timm:$sat, timm:$sel8))]> 
{
  bits<5> rs2;
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<3> sel8;
  bits<3> qz;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = sat{0};
  let Inst{24} = sel8{2};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = sel8{1};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sel8{0};
  let Inst{13} = 1;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b1011011;
}

def ESP_FFT_CMUL_S16_ST_XP_2P2: Esp32V2P2Inst<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, sat:$sat, select_4:$sel4, select_4:$upd4, select_8:$sel8),
                   "esp.fft.cmul.s16.st.xp\t $qy, $qx, $qu, $rs1, $rs2, $sel8, $upd4, $sel4$sat", [(set GPRPIE:$rs1r, (riscv_esp_fft_cmul_s16_st_xp_pie22_m QR:$qx, QR:$qy, QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2, timm:$sat, timm:$sel8, timm:$upd4, timm:$sel4))]> 
{
  bits<5> rs2;
  bits<3> qx;
  bits<3> qy;
  bits<3> qu;
  bits<5> rs1;
  bits<1> sat;
  bits<2> sel4;
  bits<2> upd4;
  bits<3> sel8;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = sat{0};
  let Inst{24} = sel4{1};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = sel4{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = upd4{1-0};
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = sel8{2-0};
  let Inst{6-0} = 0b1111111;
}

def ESP_FFT_R2BF_S16_2P2: Esp32V2P2Inst<(outs QR:$qz, QR:$qv), (ins QR:$qx, QR:$qy, select_2:$sel2, sat:$sat),
                   "esp.fft.r2bf.s16\t $qz, $qv, $qx, $qy, $sel2$sat", [(set QR:$qz, QR:$qv, (riscv_esp_fft_r2bf_s16_pie22_m QR:$qx, QR:$qy, timm:$sel2, timm:$sat))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<1> sel2;
  bits<1> sat;
  bits<3> qz;
  bits<3> qv;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-23} = 0b100;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18} = sel2{0};
  let Inst{17} = sat{0};
  let Inst{16-10} = 0b0000000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_FFT_R2BF_S16_ST_INCP_2P2: Esp32V2P2Inst<(outs QR:$qz, GPRPIE:$rs1r), (ins QR:$qx, QR:$qy, GPRPIE:$rs1, sat:$sat, select_4:$sel4),
                   "esp.fft.r2bf.s16.st.incp\t $qz, $qx, $qy, $rs1, $sel4$sat", [(set QR:$qz, GPRPIE:$rs1r, (riscv_esp_fft_r2bf_s16_st_incp_pie22_m QR:$qx, QR:$qy, GPRPIE:$rs1, timm:$sat, timm:$sel4))]> 
{
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<1> sat;
  bits<2> sel4;
  bits<3> qz;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b1111010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12} = sat{0};
  let Inst{11-10} = sel4{1-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_FFT_VST_R32_DECP_2P2: Esp32V2P2Inst<(outs GPRPIE:$rs1r), (ins QR:$qu, GPRPIE:$rs1, select_2:$sel2),
                   "esp.fft.vst.r32.decp\t $qu, $rs1, $sel2",
                   [(set GPRPIE:$rs1r, (riscv_esp_fft_vst_r32_decp_m QR:$qu, GPRPIE:$rs1, select_2:$sel2))]> 
{
  bits<3> qu;
  bits<5> rs1;
  bits<1> sel2;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31} = sel2{0};
  let Inst{30-19} = 0b000001100100;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0000011111;
}

class ESP_LD_128_USAR_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.ld.128.usar.ip\t $qu, $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-26} = off25616{7-2};
  let Inst{25-19} = 0b1110100;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = off25616{1-0};
  let Inst{7-0} = 0b00011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_LD_128_USAR_IP_2P2
    : ESP_LD_128_USAR_IP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r, SAR_BYTESReg:$sar_bytes_out), (ins GPRPIE:$rs1, offset_256_16:$off25616),
        [(set QR:$qu, GPRPIE:$rs1r, SAR_BYTESReg:$sar_bytes_out, (riscv_esp_ld_128_usar_ip_m GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_LD_128_USAR_IP_2P2_MC
    : ESP_LD_128_USAR_IP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_LD_128_USAR_XP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.ld.128.usar.xp\t $qu, $rs1, $rs2", pat> {
  bits<5> rs2;
  bits<5> rs1;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-24} = 0b01000000;
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0000011011;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_LD_128_USAR_XP_2P2
    : ESP_LD_128_USAR_XP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r, SAR_BYTESReg:$sar_bytes_out), (ins GPRPIE:$rs2, GPRPIE:$rs1),
        [(set QR:$qu, GPRPIE:$rs1r, SAR_BYTESReg:$sar_bytes_out, (riscv_esp_ld_128_usar_xp_m GPRPIE:$rs1, GPRPIE:$rs2))], "$rs1r = $rs1">;

def ESP_LD_128_USAR_XP_2P2_MC
    : ESP_LD_128_USAR_XP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_LD_XACC_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.ld.xacc.ip\t $rs1, $off2568", pat> {
  bits<5> rs1;
  bits<8> off2568;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = off2568{7-5};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off2568{4-2};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-11} = off2568{1-0};
  let Inst{10-0} = 0b01100011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_LD_XACC_IP_2P2
    : ESP_LD_XACC_IP_2P2_Base<(outs GPRPIE:$rs1r, XACC_LOW:$xacc_low, XACC_HIGH:$xacc_high), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1, offset_256_8:$off2568),
        [], "$rs1r = $rs1, $xacc_low = $xacc_low_in, $xacc_high = $xacc_high_in">;

def ESP_LD_XACC_IP_2P2_MC
    : ESP_LD_XACC_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

def ESP_VLDBC_16_IP_2P2: Esp32V2P2Inst<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_2:$offset_256_2),
                   "esp.vldbc.16.ip\t $qu, $rs1, $offset_256_2", []> 
{
  bits<5> rs1;
  bits<8> offset_256_2;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-26} = offset_256_2{7-2};
  let Inst{25-19} = 0b1110010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = offset_256_2{1-0};
  let Inst{7-0} = 0b00011111;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_16_IP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_2:$offset_256_2, imm8:$qu),
				"!esp_vldbc_16_ip_2p2_p $qu, $rs1, $offset_256_2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_16_ip_2p2 GPRPIE:$rs1, timm:$offset_256_2, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_16_XP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu),
				"!esp_vldbc_16_xp_2p2_p $qu, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_16_xp_2p2 GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu))]>;

def ESP_VLDBC_32_IP_2P2: Esp32V2P2Inst<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_4:$off2564),
                   "esp.vldbc.32.ip\t $qu, $rs1, $off2564", []> 
{
  bits<5> rs1;
  bits<8> off2564;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-26} = off2564{7-2};
  let Inst{25-19} = 0b1101010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = off2564{1-0};
  let Inst{7-0} = 0b00011111;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_32_IP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_4:$off2564, imm8:$qu),
				"!esp_vldbc_32_ip_2p2_p $qu, $rs1, $off2564",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_32_ip_2p2 GPRPIE:$rs1, timm:$off2564, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_32_XP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu),
				"!esp_vldbc_32_xp_2p2_p $qu, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_32_xp_2p2 GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu))]>;

def ESP_VLDBC_8_IP_2P2: Esp32V2P2Inst<(outs QR:$qu, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_1:$offset_256_1),
                   "esp.vldbc.8.ip\t $qu, $rs1, $offset_256_1", []> 
{
  bits<5> rs1;
  bits<8> offset_256_1;
  bits<3> qu;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-26} = offset_256_1{7-2};
  let Inst{25-19} = 0b1101010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = offset_256_1{1-0};
  let Inst{7-0} = 0b10011111;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_8_IP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_1:$offset_256_1, imm8:$qu),
				"!esp_vldbc_8_ip_2p2_p $qu, $rs1, $offset_256_1",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_8_ip_2p2 GPRPIE:$rs1, timm:$offset_256_1, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDBC_8_XP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu),
				"!esp_vldbc_8_xp_2p2_p $qu, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldbc_8_xp_2p2 GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S16_IP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_s16_ip_2p2_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s16_ip_2p2 GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S16_XP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_s16_xp_2p2_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s16_xp_2p2 GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S8_IP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_s8_ip_2p2_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s8_ip_2p2 GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_S8_XP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_s8_xp_2p2_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_s8_xp_2p2 GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U16_IP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_u16_ip_2p2_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u16_ip_2p2 GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U16_XP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_u16_xp_2p2_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u16_xp_2p2 GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U8_IP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_16_16:$off1616, imm8:$qu, imm8:$qz),
				"!esp_vldext_u8_ip_2p2_p $qu, $qz, $rs1, $off1616",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u8_ip_2p2 GPRPIE:$rs1, timm:$off1616, timm:$qu, timm:$qz))]>;

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDEXT_U8_XP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs2, GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldext_u8_xp_2p2_p $qu, $qz, $rs1, $rs2",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldext_u8_xp_2p2 GPRPIE:$rs2, GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

def ESP_VLDHBC_16_INCP_2P2: Esp32V2P2Inst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r), (ins GPRPIE:$rs1),
                   "esp.vldhbc.16.incp\t $qu, $qz, $rs1", []> 
{
  bits<5> rs1;
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-19} = 0b1000000000010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

let usesCustomInserter = 1, Constraints = "$rs1r = $rs1" in 
def ESP_VLDHBC_16_INCP_2P2_P : PseudoEsp<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, imm8:$qu, imm8:$qz),
				"!esp_vldhbc_16_incp_2p2_p $qu, $qz, $rs1",
			[(set GPRPIE:$rs1r, (int_riscv_esp_vldhbc_16_incp_2p2 GPRPIE:$rs1, timm:$qu, timm:$qz))]>;

class ESP_LD_QACC_H_H_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.ld.qacc.h.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00001;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_LD_QACC_H_H_128_IP_2P2
    : ESP_LD_QACC_H_H_128_IP_2P2_Base<(outs QACC_H_HIGH:$qacc_h_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
        [(set QACC_H_HIGH:$qacc_h_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_h_h_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_LD_QACC_H_H_128_IP_2P2_MC
    : ESP_LD_QACC_H_H_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_LD_QACC_H_L_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.ld.qacc.h.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00001;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_LD_QACC_H_L_128_IP_2P2
    : ESP_LD_QACC_H_L_128_IP_2P2_Base<(outs QACC_H_LOW:$qacc_h_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
        [(set QACC_H_LOW:$qacc_h_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_h_l_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_LD_QACC_H_L_128_IP_2P2_MC
    : ESP_LD_QACC_H_L_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_LD_QACC_L_H_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.ld.qacc.l.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00000;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_LD_QACC_L_H_128_IP_2P2
    : ESP_LD_QACC_L_H_128_IP_2P2_Base<(outs QACC_L_HIGH:$qacc_l_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
        [(set QACC_L_HIGH:$qacc_l_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_l_h_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_LD_QACC_L_H_128_IP_2P2_MC
    : ESP_LD_QACC_L_H_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_LD_QACC_L_L_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.ld.qacc.l.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00000;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_LD_QACC_L_L_128_IP_2P2
    : ESP_LD_QACC_L_L_128_IP_2P2_Base<(outs QACC_L_LOW:$qacc_l_out, GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
        [(set QACC_L_LOW:$qacc_l_out, GPRPIE:$rs1r, (riscv_esp_ld_qacc_l_l_128_ip_m GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_LD_QACC_L_L_128_IP_2P2_MC
    : ESP_LD_QACC_L_L_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

def ESP_LD_UA_STATE_IP_2P2: Esp32V2P2Inst<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                   "esp.ld.ua.state.ip\t $rs1, $off25616", []> 
{
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-28} = 0b0000;
  let Inst{27-26} = off25616{7-6};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{5-3};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = off25616{2-0};
  let Inst{9-0} = 0b0100011111;
}

def ESP_LDXQ_32_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins GPRPIE:$rs1, QR:$qw, select_4:$sel4, select_8:$sel8),
                   "esp.ldxq.32\t $qu, $qw, $rs1, $sel4, $sel8", []> 
{
  bits<5> rs1;
  bits<3> qw;
  bits<2> sel4;
  bits<3> sel8;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  
  let Inst{31-26} = 0b010000;
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 0;
  let Inst{22-21} = sel4{1-0};
  let Inst{20} = sel8{2};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = sel8{1-0};
  let Inst{7-0} = 0b10011011;
}

class ESP_ST_QACC_H_H_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.st.qacc.h.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00011;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_ST_QACC_H_H_128_IP_2P2
    : ESP_ST_QACC_H_H_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins QACC_H_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616),
        [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_h_h_128_ip_m QACC_H_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_ST_QACC_H_H_128_IP_2P2_MC
    : ESP_ST_QACC_H_H_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_ST_QACC_H_L_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.st.qacc.h.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00011;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_ST_QACC_H_L_128_IP_2P2
    : ESP_ST_QACC_H_L_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins QACC_H_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616),
        [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_h_l_128_ip_m QACC_H_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_ST_QACC_H_L_128_IP_2P2_MC
    : ESP_ST_QACC_H_L_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_ST_QACC_L_H_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.st.qacc.l.h.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00010;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_ST_QACC_L_H_128_IP_2P2
    : ESP_ST_QACC_L_H_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins QACC_L_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616),
        [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_l_h_128_ip_m QACC_L_HIGH:$src, GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_ST_QACC_L_H_128_IP_2P2_MC
    : ESP_ST_QACC_L_H_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_ST_QACC_L_L_128_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.st.qacc.l.l.128.ip\t $rs1, $off25616", pat> {
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  
  let Inst{31-27} = 0b00010;
  let Inst{26} = off25616{7};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{6-4};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-9} = off25616{3-0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_ST_QACC_L_L_128_IP_2P2
    : ESP_ST_QACC_L_L_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins QACC_L_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616),
        [(set GPRPIE:$rs1r, (riscv_esp_st_qacc_l_l_128_ip_m QACC_L_LOW:$src, GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1">;

def ESP_ST_QACC_L_L_128_IP_2P2_MC
    : ESP_ST_QACC_L_L_128_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

def ESP_ST_UA_STATE_IP_2P2: Esp32V2P2Inst<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_16:$off25616),
                   "esp.st.ua.state.ip\t $rs1, $off25616", []> 
{
  bits<5> rs1;
  bits<8> off25616;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$rs1r = $rs1";
  
  let Inst{31-28} = 0b0001;
  let Inst{27-26} = off25616{7-6};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off25616{5-3};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = off25616{2-0};
  let Inst{9-0} = 0b0100011111;
}

def ESP_STXQ_32_2P2: Esp32V2P2Inst<(outs), (ins GPRPIE:$rs1, QR:$qw, QR:$qu, select_4:$sel4, select_8:$sel8),
                   "esp.stxq.32\t $qu, $qw, $rs1, $sel4, $sel8", []> 
{
  bits<5> rs1;
  bits<3> qw;
  bits<3> qu;
  bits<2> sel4;
  bits<3> sel8;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-26} = 0b010000;
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 1;
  let Inst{22-21} = sel4{1-0};
  let Inst{20} = sel8{2};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-8} = sel8{1-0};
  let Inst{7-0} = 0b10011011;
}

def ESP_SLCI_2Q_2P2: Esp32V2P2Inst<(outs QR:$qyr, QR:$qwr), (ins QR:$qy, QR:$qw, select_16:$sel16),
                   "esp.slci.2q\t $qy, $qw, $sel16", []> 
{
  bits<3> qy;
  bits<3> qw;
  bits<4> sel16;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qyr = $qy, $qwr = $qw";
  
  let Inst{31} = 0;
  let Inst{30-29} = sel16{3-2};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-11} = 0b00000100;
  let Inst{10-9} = sel16{1-0};
  let Inst{8-0} = 0b000011011;
}

def ESP_SLCXXP_2Q_2P2: Esp32V2P2Inst<(outs QR:$qyr, QR:$qwr), (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qy, QR:$qw),
                   "esp.slcxxp.2q\t $qy, $qw, $rs1, $rs2", []> 
{
  bits<5> rs1;
  bits<5> rs2;
  bits<3> qy;
  bits<3> qw;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b110000000011011;
}

class ESP_SRC_Q_LD_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.src.q.ld.ip\t $qu, $rs1, $off25616, $qw, $qy", pat> {
  bits<3> qy;
  bits<5> rs1;
  bits<3> qw;
  bits<8> off25616;
  bits<3> qu;
  bits<5> rs1r;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-29} = off25616{7-5};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = off25616{4-1};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = off25616{0};
  let Inst{8-0} = 0b000011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_SRC_Q_LD_IP_2P2
    : ESP_SRC_Q_LD_IP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins SAR_BYTESReg:$sar_bytes_in, QR:$qy, GPRPIE:$rs1, QR:$qw, offset_256_16:$off25616),
        [(set QR:$qu, GPRPIE:$rs1r, QR:$qwr, (riscv_esp_src_q_ld_ip_m SAR_BYTESReg:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1, offset_256_16:$off25616))], "$rs1r = $rs1, $qwr = $qw">;

def ESP_SRC_Q_LD_IP_2P2_MC
    : ESP_SRC_Q_LD_IP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins QR:$qy, GPRPIE:$rs1, QR:$qw, offset_256_16:$off25616), [], "$rs1r = $rs1, $qwr = $qw"> {
  let hasSideEffects = 1;
}

class ESP_SRC_Q_LD_XP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.src.q.ld.xp\t $qu, $rs1, $rs2, $qw, $qy", pat> {
  bits<5> rs2;
  bits<3> qy;
  bits<5> rs1;
  bits<3> qw;
  bits<3> qu;
  bits<5> rs1r;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 0;
  
  
  let Inst{31-29} = 0b110;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b11;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1100011011;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_SRC_Q_LD_XP_2P2
    : ESP_SRC_Q_LD_XP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins SAR_BYTESReg:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1, GPRPIE:$rs2),
        [(set QR:$qu, GPRPIE:$rs1r, QR:$qwr, (riscv_esp_src_q_ld_xp_m SAR_BYTESReg:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1, GPRPIE:$rs2))], "$rs1r = $rs1, $qwr = $qw">;

def ESP_SRC_Q_LD_XP_2P2_MC
    : ESP_SRC_Q_LD_XP_2P2_Base<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins GPRPIE:$rs2, QR:$qy, GPRPIE:$rs1, QR:$qw), [], "$rs1r = $rs1, $qwr = $qw"> {
  let hasSideEffects = 1;
}

def ESP_SRCI_2Q_2P2: Esp32V2P2Inst<(outs QR:$qyr, QR:$qwr), (ins QR:$qy, QR:$qw, select_16:$sel16),
                   "esp.srci.2q\t $qy, $qw, $sel16", []> 
{
  bits<3> qy;
  bits<3> qw;
  bits<4> sel16;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qyr = $qy, $qwr = $qw";
  
  let Inst{31} = 1;
  let Inst{30-29} = sel16{3-2};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18-11} = 0b00000100;
  let Inst{10-9} = sel16{1-0};
  let Inst{8-0} = 0b000011011;
}

class ESP_SRCQ_128_ST_INCP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.srcq.128.st.incp\t $qw, $qy, $rs1", pat> {
  bits<3> qy;
  bits<3> qw;
  bits<5> rs1;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0100;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b100000000011011;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_SRCQ_128_ST_INCP_2P2
    : ESP_SRCQ_128_ST_INCP_2P2_Base<(outs GPRPIE:$rs1r), (ins SAR_BYTESReg:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1),
        [(set GPRPIE:$rs1r, (riscv_esp_srcq_128_st_incp_m SAR_BYTESReg:$sar_bytes_in, QR:$qy, QR:$qw, GPRPIE:$rs1))], "$rs1r = $rs1">;

def ESP_SRCQ_128_ST_INCP_2P2_MC
    : ESP_SRCQ_128_ST_INCP_2P2_Base<(outs GPRPIE:$rs1r), (ins QR:$qy, QR:$qw, GPRPIE:$rs1), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

def ESP_SRCXXP_2Q_2P2: Esp32V2P2Inst<(outs QR:$qyr, QR:$qwr), (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qy, QR:$qw),
                   "esp.srcxxp.2q\t $qy, $qw, $rs1, $rs2", []> 
{
  bits<5> rs1;
  bits<5> rs2;
  bits<3> qy;
  bits<3> qw;
  bits<3> qyr;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Constraints = "$qyr = $qy, $qwr = $qw";
  
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b110010000011011;
}

def ESP_SRS_S_XACC_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins GPRPIE:$rs1, sat:$sat, rm:$rm),
                   "esp.srs.s.xacc\t $rd, $rs1$sat$rm", []> 
{
  bits<5> rs1;
  bits<1> sat;
  bits<3> rm;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-28} = 0b1001;
  let Inst{27} = sat{0};
  let Inst{26} = rm{2};
  let Inst{25-23} = 0b001;
  let Inst{22-21} = rm{1-0};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_SRS_U_XACC_2P2: Esp32V2P2Inst<(outs GPRPIE:$rd), (ins GPRPIE:$rs1, sat:$sat, rm:$rm),
                   "esp.srs.u.xacc\t $rd, $rs1$sat$rm", []> 
{
  bits<5> rs1;
  bits<1> sat;
  bits<3> rm;
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-28} = 0b1000;
  let Inst{27} = sat{0};
  let Inst{26} = rm{2};
  let Inst{25-23} = 0b001;
  let Inst{22-21} = rm{1-0};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0100;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_VSL_S32_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, sat:$sat),
                   "esp.vsl.s32\t $qu, $qy$sat", [(set QR:$qu, (riscv_esp_vsl_32_pie22_m QR:$qy, timm:$sat))]> 
{
  bits<3> qy;
  bits<1> sat;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25} = 1;
  let Inst{24} = sat{0};
  let Inst{23-13} = 0b00000100001;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0000011011;
}

def ESP_VSL_U32_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, sat:$sat),
                   "esp.vsl.u32\t $qu, $qy$sat", []> 
{
  bits<3> qy;
  bits<1> sat;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b100;
  let Inst{28-26} = qy{2-0};
  let Inst{25} = 0;
  let Inst{24} = sat{0};
  let Inst{23-13} = 0b00000100001;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0000011011;
}

let usesCustomInserter = 1 in 
def ESP_VSL_U32_2P2_P : PseudoEsp<(outs), (ins imm8:$qy, sat:$sat, imm8:$qu),
				"!esp_vsl_u32_2p2_p $qu, $qy$sat",
			[(int_riscv_esp_vsl_u32_2p2 timm:$qy, timm:$sat, timm:$qu)]>;

// esp.vsl.32 was renamed to esp.vsl.u32 in ESPV 2.2; keep the old mnemonic as
// an alias. Gated on 2.2: under 2.1-only this is inactive, so the real 2.1
// esp.vsl.32 instruction is used instead.
def : MnemonicAlias<"esp.vsl.32", "esp.vsl.u32">,
      Requires<[HasVendorXespv2p2]>;

def ESP_VSLD_16_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, QR:$qw, sat:$sat, rm:$rm),
                   "esp.vsld.16\t $qu, $qy, $qw$sat$rm", [(set QR:$qu, (riscv_esp_vsld_16_pie22_m QR:$qy, QR:$qw, timm:$sat, timm:$rm))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b110;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-22} = 0b01;
  let Inst{21} = sat{0};
  let Inst{20} = rm{2};
  let Inst{19} = qw{2};
  let Inst{18-17} = rm{1-0};
  let Inst{16-13} = 0b0011;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0100011011;
}

def ESP_VSLD_32_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, QR:$qw, sat:$sat, rm:$rm),
                   "esp.vsld.32\t $qu, $qy, $qw$sat$rm", [(set QR:$qu, (riscv_esp_vsld_32_pie22_m QR:$qy, QR:$qw, timm:$sat, timm:$rm))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b110;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 0;
  let Inst{22} = sat{0};
  let Inst{21-20} = rm{2-1};
  let Inst{19} = qw{2};
  let Inst{18} = rm{0};
  let Inst{17-13} = 0b01011;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0100011011;
}

def ESP_VSLD_8_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, QR:$qw, sat:$sat, rm:$rm),
                   "esp.vsld.8\t $qu, $qy, $qw$sat$rm", [(set QR:$qu, (riscv_esp_vsld_8_pie22_m QR:$qy, QR:$qw, timm:$sat, timm:$rm))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b110;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-22} = 0b00;
  let Inst{21} = sat{0};
  let Inst{20} = rm{2};
  let Inst{19} = qw{2};
  let Inst{18-17} = rm{1-0};
  let Inst{16-13} = 0b0011;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0100011011;
}

def ESP_VSRD_16_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, QR:$qw, sat:$sat, rm:$rm),
                   "esp.vsrd.16\t $qu, $qy, $qw$sat$rm", [(set QR:$qu, (riscv_esp_vsrd_16_pie22_m QR:$qy, QR:$qw, timm:$sat, timm:$rm))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b110;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-22} = 0b11;
  let Inst{21} = sat{0};
  let Inst{20} = rm{2};
  let Inst{19} = qw{2};
  let Inst{18-17} = rm{1-0};
  let Inst{16-13} = 0b0011;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0100011011;
}

def ESP_VSRD_32_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, QR:$qw, sat:$sat, rm:$rm),
                   "esp.vsrd.32\t $qu, $qy, $qw$sat$rm", [(set QR:$qu, (riscv_esp_vsrd_32_pie22_m QR:$qy, QR:$qw, timm:$sat, timm:$rm))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b110;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 1;
  let Inst{22} = sat{0};
  let Inst{21-20} = rm{2-1};
  let Inst{19} = qw{2};
  let Inst{18} = rm{0};
  let Inst{17-13} = 0b01011;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0100011011;
}

def ESP_VSRD_8_2P2: Esp32V2P2Inst<(outs QR:$qu), (ins QR:$qy, QR:$qw, sat:$sat, rm:$rm),
                   "esp.vsrd.8\t $qu, $qy, $qw$sat$rm", [(set QR:$qu, (riscv_esp_vsrd_8_pie22_m QR:$qy, QR:$qw, timm:$sat, timm:$rm))]> 
{
  bits<3> qy;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  bits<3> qu;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  
  let Inst{31-29} = 0b110;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-22} = 0b10;
  let Inst{21} = sat{0};
  let Inst{20} = rm{2};
  let Inst{19} = qw{2};
  let Inst{18-17} = rm{1-0};
  let Inst{16-13} = 0b0011;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0100011011;
}

class ESP_ST_S_XACC_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.st.s.xacc.ip\t $rs1, $off2568", pat> {
  bits<5> rs1;
  bits<8> off2568;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  
  let Inst{31-28} = 0b0001;
  let Inst{27-26} = off2568{7-6};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off2568{5-3};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = off2568{2-0};
  let Inst{9-0} = 0b0110011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_ST_S_XACC_IP_2P2
    : ESP_ST_S_XACC_IP_2P2_Base<(outs GPRPIE:$rs1r, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1, offset_256_8:$off2568),
        [], "$rs1r = $rs1, $xacc_low_out = $xacc_low_in, $xacc_high_out = $xacc_high_in">;

def ESP_ST_S_XACC_IP_2P2_MC
    : ESP_ST_S_XACC_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

class ESP_ST_U_XACC_IP_2P2_Base<dag outs, dag ins, list<dag> pat, string cstr>
    : Esp32V2P2Inst<outs, ins, "esp.st.u.xacc.ip\t $rs1, $off2568", pat> {
  bits<5> rs1;
  bits<8> off2568;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 0;
  
  
  let Inst{31-28} = 0b0000;
  let Inst{27-26} = off2568{7-6};
  let Inst{25-24} = 0b00;
  let Inst{23-21} = off2568{5-3};
  let Inst{20-19} = 0b10;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = off2568{2-0};
  let Inst{9-0} = 0b0110011111;
  let Constraints = cstr;
}

let Defs = []<Register>, isCodeGenOnly = 1 in
def ESP_ST_U_XACC_IP_2P2
    : ESP_ST_U_XACC_IP_2P2_Base<(outs GPRPIE:$rs1r, XACC_LOW:$xacc_low_out, XACC_HIGH:$xacc_high_out), (ins XACC_LOW:$xacc_low_in, XACC_HIGH:$xacc_high_in, GPRPIE:$rs1, offset_256_8:$off2568),
        [], "$rs1r = $rs1, $xacc_low_out = $xacc_low_in, $xacc_high_out = $xacc_high_in">;

def ESP_ST_U_XACC_IP_2P2_MC
    : ESP_ST_U_XACC_IP_2P2_Base<(outs GPRPIE:$rs1r), (ins GPRPIE:$rs1, offset_256_8:$off2568), [], "$rs1r = $rs1"> {
  let hasSideEffects = 1;
}

// pie-unify: Pats restored from tip during release-first merge
def : Pat<(int_riscv_esp_src_q i32:$sar_bytes, v16i8:$qy, v16i8:$qw),
          (ESP_SRC_Q SAR_BYTESReg:$sar_bytes, QR:$qy, QR:$qw)>, Requires<[HasVendorXespv]>;

def : Pat<(int_riscv_esp_src_q_qup i32:$sar_bytes, v16i8:$qy, v16i8:$qw),
          (ESP_SRC_Q_QUP SAR_BYTESReg:$sar_bytes, QR:$qy, QR:$qw)>, Requires<[HasVendorXespv]>;

// Dropped during release-first merge; restores PseudoESP_VSPILL/VRELOAD + ESPV SDNodes/Pats.
include "RISCVInstrInfoESPVPatterns.td"

// ESPV 3.0 instructions. ESPV 3.0 reuses the 2.x mnemonics with different
// encodings, so these are separate records gated on xespv3p0.

def ESP_VSMULAS_S16_QACC_LDEXT_INCP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, QR:$qx, QR:$qy, select_16:$sel16, sat:$sat),
                    "esp.vsmulas.s16.qacc.ldext.incp\t $qu, $qz, $rs1, $qx, $qy, $sel16$sat", []> {
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qx;
  bits<3> qy;
  bits<4> sel16;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = sat{0};
  let Inst{24-22} = sel16{3-1};
  let Inst{21-20} = 0b01;
  let Inst{19} = sel16{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_VAbs_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qv),
                    (ins QR:$qy),
                    mnemonic # "\t $qv, $qy", []> {
  bits<3> qv;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b101;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b00;
  let Inst{23} = opc{1};
  let Inst{22-20} = qv{2-0};
  let Inst{19-8} = 0b100011011100;
  let Inst{7} = opc{0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VABS_16_3P0 : ESP_VAbs_3P0<0b10, "esp.vabs.16">;
def ESP_VABS_32_3P0 : ESP_VAbs_3P0<0b01, "esp.vabs.32">;
def ESP_VABS_8_3P0  : ESP_VAbs_3P0<0b00, "esp.vabs.8">;

def ESP_VCLAMP_S16_3P0
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, select_16:$sel16),
                    "esp.vclamp.s16\t $qz, $qx, $sel16", []> {
  bits<3> qz;
  bits<3> qx;
  bits<4> sel16;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-19} = 0b1100001010;
  let Inst{18} = sel16{3};
  let Inst{17-13} = 0b00010;
  let Inst{12-10} = sel16{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

let isCommutable = 1 in
def ESP_ANDQ_3P0          : ESP_VBinary_3P0<0b101100, "esp.andq">;
let isCommutable = 1 in
def ESP_ORQ_3P0           : ESP_VBinary_3P0<0b101000, "esp.orq">;
let isCommutable = 1 in
def ESP_XORQ_3P0          : ESP_VBinary_3P0<0b101010, "esp.xorq">;
def ESP_VFADD_F32_3P0     : ESP_VBinary_3P0<0b110001, "esp.vfadd.f32">;
def ESP_VFCMUL_S1_F32_3P0 : ESP_VBinary_3P0<0b110101, "esp.vfcmul.s1.f32">;
def ESP_VFEQ_F32_3P0      : ESP_VBinary_3P0<0b110010, "esp.vfeq.f32">;
def ESP_VFLE_F32_3P0      : ESP_VBinary_3P0<0b110110, "esp.vfle.f32">;
def ESP_VFLT_F32_3P0      : ESP_VBinary_3P0<0b110011, "esp.vflt.f32">;
def ESP_VFMAX_F32_3P0     : ESP_VBinary_3P0<0b110111, "esp.vfmax.f32">;
def ESP_VFMIN_F32_3P0     : ESP_VBinary_3P0<0b011000, "esp.vfmin.f32">;
def ESP_VFMUL_F32_3P0     : ESP_VBinary_3P0<0b011001, "esp.vfmul.f32">;
def ESP_VFSUB_F32_3P0     : ESP_VBinary_3P0<0b011010, "esp.vfsub.f32">;

def ESP_VFADD_F32_LD_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01000001, /*st=*/0, "esp.vfadd.f32.ld.incp">;
def ESP_VFADD_F32_ST_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01100001, /*st=*/1, "esp.vfadd.f32.st.incp">;
def ESP_VFCMUL_S1_F32_LD_INCP_3P0 : ESP_VBinaryLdStIncp_3P0<0b01000101, /*st=*/0, "esp.vfcmul.s1.f32.ld.incp">;
def ESP_VFCMUL_S1_F32_ST_INCP_3P0 : ESP_VBinaryLdStIncp_3P0<0b01100101, /*st=*/1, "esp.vfcmul.s1.f32.st.incp">;
def ESP_VFMAX_F32_LD_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01001001, /*st=*/0, "esp.vfmax.f32.ld.incp">;
def ESP_VFMAX_F32_ST_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01101001, /*st=*/1, "esp.vfmax.f32.st.incp">;
def ESP_VFMIN_F32_LD_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01001101, /*st=*/0, "esp.vfmin.f32.ld.incp">;
def ESP_VFMIN_F32_ST_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01101101, /*st=*/1, "esp.vfmin.f32.st.incp">;
def ESP_VFMUL_F32_LD_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01010001, /*st=*/0, "esp.vfmul.f32.ld.incp">;
def ESP_VFMUL_F32_ST_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01110001, /*st=*/1, "esp.vfmul.f32.st.incp">;
def ESP_VFSUB_F32_LD_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01010101, /*st=*/0, "esp.vfsub.f32.ld.incp">;
def ESP_VFSUB_F32_ST_INCP_3P0     : ESP_VBinaryLdStIncp_3P0<0b01110101, /*st=*/1, "esp.vfsub.f32.st.incp">;

class ESP_VMulWiden_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz, QR:$qv),
                    (ins QR:$qx, QR:$qy, rm:$rm),
                    mnemonic # "\t $qz, $qv, $qx, $qy$rm", []> {
  bits<3> qz;
  bits<3> qv;
  bits<3> qx;
  bits<3> qy;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b01;
  let Inst{23} = rm{2};
  let Inst{22-20} = qv{2-0};
  let Inst{19-13} = 0b1000010;
  let Inst{12-11} = rm{1-0};
  let Inst{10} = opc;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VMUL_S16_S8XS8_3P0   : ESP_VMulWiden_3P0<0, "esp.vmul.s16.s8xs8">;
def ESP_VMUL_S32_S16XS16_3P0 : ESP_VMulWiden_3P0<1, "esp.vmul.s32.s16xs16">;

def ESP_SAT_3P0
    : Esp32V3P0Inst<(outs GPR:$rs2r),
                    (ins GPR:$rs2, GPR:$rd, GPR:$rs1),
                    "esp.sat\t $rs2, $rd, $rs1", []> {
  bits<5> rs2;
  bits<5> rs2r;
  bits<5> rd;
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs2r = $rs2";
  let Inst{31-25} = 0b0100000;
  let Inst{24-20} = rs2{4-0};
  let Inst{19-15} = rs1{4-0};
  let Inst{14-12} = 0b010;
  let Inst{11-7} = rd{4-0};
  let Inst{6-0} = 0b0110011;
}

def ESP_NOTQ_3P0
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx),
                    "esp.notq\t $qz, $qx", []> {
  bits<3> qz;
  bits<3> qx;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-10} = 0b0000101110101110110;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_MoviA_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rd),
                    (ins QR:$qy, select_32:$sel32),
                    mnemonic # "\t $qy, $rd, $sel32", []> {
  bits<3> qy;
  bits<5> rd;
  bits<5> sel32;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b001;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0000001;
  let Inst{18} = opc;
  let Inst{17-15} = sel32{4-2};
  let Inst{14-13} = 0b10;
  let Inst{12-11} = sel32{1-0};
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_MOVI_16_A_3P0 : ESP_MoviA_3P0<1, "esp.movi.16.a">;
def ESP_MOVI_8_A_3P0  : ESP_MoviA_3P0<0, "esp.movi.8.a">;

class ESP_MoviQ_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qy),
                    (ins GPRPIE:$rs1, select_32:$sel32),
                    mnemonic # "\t $qy, $rs1, $sel32", []> {
  bits<3> qy;
  bits<5> rs1;
  bits<5> sel32;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b111;
  let Inst{28-26} = qy{2-0};
  let Inst{25} = opc;
  let Inst{24} = sel32{4};
  let Inst{23-20} = 0b0100;
  let Inst{19} = sel32{3};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = sel32{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_MOVI_16_Q_3P0 : ESP_MoviQ_3P0<1, "esp.movi.16.q">;
def ESP_MOVI_8_Q_3P0  : ESP_MoviQ_3P0<0, "esp.movi.8.q">;

def ESP_MOVI_32_A_3P0
    : Esp32V3P0Inst<(outs GPRPIE:$rd),
                    (ins QR:$qy, select_8:$sel8),
                    "esp.movi.32.a\t $qy, $rd, $sel8", []> {
  bits<3> qy;
  bits<5> rd;
  bits<3> sel8;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b001;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0000011;
  let Inst{18} = sel8{2};
  let Inst{17-13} = 0b00010;
  let Inst{12-11} = sel8{1-0};
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_MOVI_32_F_3P0
    : Esp32V3P0Inst<(outs FPR32PIE:$fd),
                    (ins QR:$qy, select_8:$sel8),
                    "esp.movi.32.f\t $qy, $fd, $sel8", []> {
  bits<3> qy;
  bits<5> fd;
  bits<3> sel8;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b001;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0000011;
  let Inst{18} = sel8{2};
  let Inst{17-13} = 0b00110;
  let Inst{12-11} = sel8{1-0};
  let Inst{10} = fd{4};
  let Inst{9-7} = fd{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_MOVI_32_Q_3P0
    : Esp32V3P0Inst<(outs QR:$qy),
                    (ins GPRPIE:$rs1, select_8:$sel8),
                    "esp.movi.32.q\t $qy, $rs1, $sel8", []> {
  bits<3> qy;
  bits<5> rs1;
  bits<3> sel8;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b001;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0111001;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = sel8{2-0};
  let Inst{9-0} = 0b1110111111;
}

class ESP_MovxR_3P0<bits<4> opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rd),
                    (ins),
                    mnemonic # "\t $rd", []> {
  bits<5> rd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = opc{3-1};
  let Inst{28-12} = 0b11000001100000100;
  let Inst{11} = opc{0};
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_MOVX_R_CFG_3P0           : ESP_MovxR_3P0<0b0100, "esp.movx.r.cfg">;
def ESP_MOVX_R_FFT_BIT_WIDTH_3P0 : ESP_MovxR_3P0<0b0101, "esp.movx.r.fft.bit.width">;
def ESP_MOVX_R_SAR_3P0           : ESP_MovxR_3P0<0b0111, "esp.movx.r.sar">;
def ESP_MOVX_R_SAR_BYTES_3P0     : ESP_MovxR_3P0<0b1000, "esp.movx.r.sar.bytes">;
def ESP_MOVX_R_XACC_H_3P0        : ESP_MovxR_3P0<0b0001, "esp.movx.r.xacc.h">;
def ESP_MOVX_R_XACC_L_3P0        : ESP_MovxR_3P0<0b0000, "esp.movx.r.xacc.l">;

def ESP_MOVX_R_PERF_3P0
    : Esp32V3P0Inst<(outs GPRPIE:$rd),
                    (ins GPRPIE:$rs1),
                    "esp.movx.r.perf\t $rd, $rs1", []> {
  bits<5> rd;
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-19} = 0b0111100000110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b1000;
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_MovxW_3P0<bits<4> opc, string mnemonic>
    : Esp32V3P0Inst<(outs),
                    (ins GPRPIE:$rs1),
                    mnemonic # "\t $rs1", []> {
  bits<5> rs1;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = opc{3-1};
  let Inst{28-19} = 0b1100000110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-12} = 0b101;
  let Inst{11} = opc{0};
  let Inst{10-0} = 0b00000111111;
}

def ESP_MOVX_W_CFG_3P0           : ESP_MovxW_3P0<0b0100, "esp.movx.w.cfg">;
def ESP_MOVX_W_FFT_BIT_WIDTH_3P0 : ESP_MovxW_3P0<0b0101, "esp.movx.w.fft.bit.width">;
def ESP_MOVX_W_PERF_3P0          : ESP_MovxW_3P0<0b0110, "esp.movx.w.perf">;
def ESP_MOVX_W_SAR_3P0           : ESP_MovxW_3P0<0b0111, "esp.movx.w.sar">;
def ESP_MOVX_W_SAR_BYTES_3P0     : ESP_MovxW_3P0<0b1000, "esp.movx.w.sar.bytes">;
def ESP_MOVX_W_XACC_H_3P0        : ESP_MovxW_3P0<0b0001, "esp.movx.w.xacc.h">;
def ESP_MOVX_W_XACC_L_3P0        : ESP_MovxW_3P0<0b0000, "esp.movx.w.xacc.l">;

class ESP_VZip_3P0<bits<3> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qxr, QR:$qyr),
                    (ins QR:$qx, QR:$qy),
                    mnemonic # "\t $qx, $qy", []> {
  bits<3> qx;
  bits<3> qxr;
  bits<3> qy;
  bits<3> qyr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qxr = $qx, $qyr = $qy";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-13} = 0b1011000100101;
  let Inst{12-10} = opc{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VUNZIP_16_3P0 : ESP_VZip_3P0<0b110, "esp.vunzip.16">;
def ESP_VUNZIP_32_3P0 : ESP_VZip_3P0<0b101, "esp.vunzip.32">;
def ESP_VUNZIP_8_3P0  : ESP_VZip_3P0<0b100, "esp.vunzip.8">;
def ESP_VZIP_16_3P0   : ESP_VZip_3P0<0b010, "esp.vzip.16">;
def ESP_VZIP_32_3P0   : ESP_VZip_3P0<0b001, "esp.vzip.32">;
def ESP_VZIP_8_3P0    : ESP_VZip_3P0<0b000, "esp.vzip.8">;

class ESP_VZipt_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qxr, QR:$qyr, QR:$qwr),
                    (ins QR:$qx, QR:$qy, QR:$qw),
                    mnemonic # "\t $qx, $qy, $qw", []> {
  bits<3> qx;
  bits<3> qxr;
  bits<3> qy;
  bits<3> qyr;
  bits<3> qw;
  bits<3> qwr;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qxr = $qx, $qyr = $qy, $qwr = $qw";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b1101;
  let Inst{19} = qw{2};
  let Inst{18-13} = 0b000001;
  let Inst{12-11} = opc{1-0};
  let Inst{10-0} = 0b01110111111;
}

def ESP_VUNZIPT_16_3P0 : ESP_VZipt_3P0<0b11, "esp.vunzipt.16">;
def ESP_VUNZIPT_8_3P0  : ESP_VZipt_3P0<0b10, "esp.vunzipt.8">;
def ESP_VZIPT_16_3P0   : ESP_VZipt_3P0<0b01, "esp.vzipt.16">;
def ESP_VZIPT_8_3P0    : ESP_VZipt_3P0<0b00, "esp.vzipt.8">;

def ESP_ZERO_Q_3P0
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins),
                    "esp.zero.q\t $qz", []> {
  bits<3> qz;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-10} = 0b1011100000110000010000;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_ZeroAcc_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs),
                    (ins),
                    mnemonic # "\t ", []> {
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-13} = 0b1010010111001000101;
  let Inst{12} = opc;
  let Inst{11-0} = 0b001110111111;
}

def ESP_ZERO_QACC_3P0 : ESP_ZeroAcc_3P0<1, "esp.zero.qacc">;
def ESP_ZERO_XACC_3P0 : ESP_ZeroAcc_3P0<0, "esp.zero.xacc">;

class ESP_FftAmsLd_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r, QR:$qz, QR:$qv),
                    (ins GPRPIE:$rs1, QR:$qx, QR:$qw, QR:$qy, select_2:$sel2, sat:$sat),
                    mnemonic # "\t $qu, $rs1, $qz, $qv, $qx, $qw, $qy, $sel2$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qv;
  bits<3> qx;
  bits<3> qw;
  bits<3> qy;
  bits<1> sel2;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sat{0};
  let Inst{13} = opc{1};
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6} = 1;
  let Inst{5} = opc{0};
  let Inst{4-0} = 0b11011;
}

def ESP_FFT_AMS_S16_LD_INCP_3P0      : ESP_FftAmsLd_3P0<0b10, "esp.fft.ams.s16.ld.incp">;
def ESP_FFT_AMS_S16_LD_INCP_UAUP_3P0 : ESP_FftAmsLd_3P0<0b01, "esp.fft.ams.s16.ld.incp.uaup">;
def ESP_FFT_AMS_S16_LD_R32_DECP_3P0  : ESP_FftAmsLd_3P0<0b11, "esp.fft.ams.s16.ld.r32.decp">;

def ESP_FFT_AMS_S16_ST_INCP_3P0
    : Esp32V3P0Inst<(outs QR:$qz, GPRPIE:$rs2r, GPRPIE:$rs1r),
                    (ins QR:$qu, GPRPIE:$rs2, GPRPIE:$rs1, QR:$qx, QR:$qw, QR:$qy, select_2:$sel2, sat:$sat),
                    "esp.fft.ams.s16.st.incp\t $qu, $qz, $rs2, $rs1, $qx, $qw, $qy, $sel2$sat", []> {
  bits<3> qu;
  bits<3> qz;
  bits<5> rs2;
  bits<5> rs2r;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qx;
  bits<3> qw;
  bits<3> qy;
  bits<1> sel2;
  bits<1> sat;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs2r = $rs2, $rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sel2{0};
  let Inst{13} = sat{0};
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011011;
}

def ESP_FFT_BITREV_3P0
    : Esp32V3P0Inst<(outs QR:$qvr, GPRPIE:$rs1r),
                    (ins QR:$qv, GPRPIE:$rs1),
                    "esp.fft.bitrev\t $qv, $rs1", []> {
  bits<3> qv;
  bits<3> qvr;
  bits<5> rs1;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qvr = $qv, $rs1r = $rs1";
  let Inst{31-23} = 0b001011000;
  let Inst{22-20} = qv{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-0} = 0b101110000111111;
}

def ESP_FFT_CMUL_S16_LD_XP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r, QR:$qz),
                    (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qy, QR:$qx, select_8:$sel8, sat:$sat),
                    "esp.fft.cmul.s16.ld.xp\t $qu, $rs1, $rs2, $qz, $qy, $qx, $sel8$sat", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  bits<3> qz;
  bits<3> qy;
  bits<3> qx;
  bits<3> sel8;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = sat{0};
  let Inst{24} = sel8{2};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = sel8{1};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14} = sel8{0};
  let Inst{13} = 0;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0011111;
}

def ESP_FFT_CMUL_S16_ST_XP_3P0
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins QR:$qy, QR:$qx, QR:$qu, GPRPIE:$rs1, GPRPIE:$rs2, select_8:$sel8, select_4:$upd4, select_4:$sel4, sat:$sat),
                    "esp.fft.cmul.s16.st.xp\t $qy, $qx, $qu, $rs1, $rs2, $sel8, $upd4, $sel4$sat", []> {
  bits<3> qy;
  bits<3> qx;
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  bits<3> sel8;
  bits<2> upd4;
  bits<2> sel4;
  bits<1> sat;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = sat{0};
  let Inst{24} = sel4{1};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = sel4{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = upd4{1-0};
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = sel8{2-0};
  let Inst{6-0} = 0b0111011;
}

def ESP_FFT_R2BF_S16_3P0
    : Esp32V3P0Inst<(outs QR:$qz, QR:$qv),
                    (ins QR:$qx, QR:$qy, select_2:$sel2, sat:$sat),
                    "esp.fft.r2bf.s16\t $qz, $qv, $qx, $qy, $sel2$sat", []> {
  bits<3> qz;
  bits<3> qv;
  bits<3> qx;
  bits<3> qy;
  bits<1> sel2;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b01;
  let Inst{23} = sel2{0};
  let Inst{22-20} = qv{2-0};
  let Inst{19-13} = 0b1000110;
  let Inst{12} = sat{0};
  let Inst{11-10} = 0b00;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_FFT_R2BF_S16_ST_INCP_3P0
    : Esp32V3P0Inst<(outs QR:$qz, GPRPIE:$rs1r),
                    (ins QR:$qx, QR:$qy, GPRPIE:$rs1, select_4:$sel4, sat:$sat),
                    "esp.fft.r2bf.s16.st.incp\t $qz, $qx, $qy, $rs1, $sel4$sat", []> {
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  bits<5> rs1;
  bits<5> rs1r;
  bits<2> sel4;
  bits<1> sat;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0111100;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12} = sat{0};
  let Inst{11-10} = sel4{1-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_FFT_VST_R32_DECP_3P0
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins QR:$qu, GPRPIE:$rs1, select_2:$sel2),
                    "esp.fft.vst.r32.decp\t $qu, $rs1, $sel2", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<1> sel2;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b101;
  let Inst{28} = sel2{0};
  let Inst{27-19} = 0b000111001;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_QACC_8_RSF_3P0
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, select_4:$sel4),
                    "esp.qacc.8.rsf\t $qz, $qx, $sel4", []> {
  bits<3> qz;
  bits<3> qx;
  bits<2> sel4;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-13} = 0b1100001010000110;
  let Inst{12-11} = sel4{1-0};
  let Inst{10} = 0;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_Qacc8RsfLdStIncp_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qz)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, select_4:$sel4)),
                    mnemonic # "\t $qu, $rs1, $qz, $qx, $sel4", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qx;
  bits<2> sel4;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-24} = 0b11000;
  let Inst{23} = st;
  let Inst{22-21} = sel4{1-0};
  let Inst{20-19} = 0b00;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_QACC_8_RSF_LD_INCP_3P0 : ESP_Qacc8RsfLdStIncp_3P0</*st=*/0, "esp.qacc.8.rsf.ld.incp">;
def ESP_QACC_8_RSF_ST_INCP_3P0 : ESP_Qacc8RsfLdStIncp_3P0</*st=*/1, "esp.qacc.8.rsf.st.incp">;

class ESP_VFAddSubVf_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, FPR32PIE:$frs2),
                    mnemonic # "\t $qz, $qx, $frs2", []> {
  bits<3> qz;
  bits<3> qx;
  bits<5> frs2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-27} = 0b00;
  let Inst{26} = opc;
  let Inst{25-24} = 0b01;
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19-10} = 0b1000110010;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VFADD_F32_VF_3P0 : ESP_VFAddSubVf_3P0<0, "esp.vfadd.f32.vf">;
def ESP_VFSUB_F32_VF_3P0 : ESP_VFAddSubVf_3P0<1, "esp.vfsub.f32.vf">;

class ESP_VFAddSubVfLdStIncp_3P0<bit opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qz)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, FPR32PIE:$frs2)),
                    mnemonic # "\t $qu, $rs1, $qz, $qx, $frs2", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qx;
  bits<5> frs2;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28} = st;
  let Inst{27} = 0;
  let Inst{26} = opc;
  let Inst{25-24} = 0b00;
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19} = 0;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VFADD_F32_VF_LD_INCP_3P0 : ESP_VFAddSubVfLdStIncp_3P0<0, /*st=*/0, "esp.vfadd.f32.vf.ld.incp">;
def ESP_VFADD_F32_VF_ST_INCP_3P0 : ESP_VFAddSubVfLdStIncp_3P0<0, /*st=*/1, "esp.vfadd.f32.vf.st.incp">;
def ESP_VFSUB_F32_VF_LD_INCP_3P0 : ESP_VFAddSubVfLdStIncp_3P0<1, /*st=*/0, "esp.vfsub.f32.vf.ld.incp">;
def ESP_VFSUB_F32_VF_ST_INCP_3P0 : ESP_VFAddSubVfLdStIncp_3P0<1, /*st=*/1, "esp.vfsub.f32.vf.st.incp">;

def ESP_VFCMUL_RVF_3P0
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qx, QR:$qy, select_2:$sel2),
                    "esp.vfcmul.rvf\t $qz, $qx, $qy, $sel2", []> {
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  bits<1> sel2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-13} = 0b0101110010110;
  let Inst{12} = sel2{0};
  let Inst{11-10} = 0b01;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_VFCmulRvfLdStIncp_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qz)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qx, QR:$qy, select_2:$sel2)),
                    mnemonic # "\t $qu, $rs1, $qz, $qx, $qy, $sel2", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qx;
  bits<3> qy;
  bits<1> sel2;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25} = st;
  let Inst{24} = sel2{0};
  let Inst{23-19} = 0b10110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VFCMUL_RVF_LD_INCP_3P0 : ESP_VFCmulRvfLdStIncp_3P0</*st=*/0, "esp.vfcmul.rvf.ld.incp">;
def ESP_VFCMUL_RVF_ST_INCP_3P0 : ESP_VFCmulRvfLdStIncp_3P0</*st=*/1, "esp.vfcmul.rvf.st.incp">;

class ESP_VFMacc_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qwr),
                    (ins QR:$qw, QR:$qx, QR:$qy),
                    mnemonic # "\t $qw, $qx, $qy", []> {
  bits<3> qw;
  bits<3> qwr;
  bits<3> qx;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qwr = $qw";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b1101;
  let Inst{19} = qw{2};
  let Inst{18-12} = 0b0000010;
  let Inst{11} = opc;
  let Inst{10-0} = 0b11110111111;
}

def ESP_VFCMUL_S2_F32_3P0 : ESP_VFMacc_3P0<0, "esp.vfcmul.s2.f32">;
def ESP_VFMACC_F32_3P0    : ESP_VFMacc_3P0<1, "esp.vfmacc.f32">;

class ESP_VFMaccLdStIncp_3P0<bit opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qwr)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qw, QR:$qx, QR:$qy)),
                    mnemonic # "\t $qu, $rs1, $qw, $qx, $qy", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qw;
  bits<3> qwr;
  bits<3> qx;
  bits<3> qy;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1, $qwr = $qw";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = st;
  let Inst{22-21} = 0b00;
  let Inst{20} = opc;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VFCMUL_S2_F32_LD_INCP_3P0 : ESP_VFMaccLdStIncp_3P0<0, /*st=*/0, "esp.vfcmul.s2.f32.ld.incp">;
def ESP_VFCMUL_S2_F32_ST_INCP_3P0 : ESP_VFMaccLdStIncp_3P0<0, /*st=*/1, "esp.vfcmul.s2.f32.st.incp">;
def ESP_VFMACC_F32_LD_INCP_3P0    : ESP_VFMaccLdStIncp_3P0<1, /*st=*/0, "esp.vfmacc.f32.ld.incp">;
def ESP_VFMACC_F32_ST_INCP_3P0    : ESP_VFMaccLdStIncp_3P0<1, /*st=*/1, "esp.vfmacc.f32.st.incp">;

class ESP_VFMaccLdStXp_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qwr)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qw, QR:$qx, QR:$qy)),
                    mnemonic # "\t $qu, $rs1, $rs2, $qw, $qx, $qy", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  bits<3> qw;
  bits<3> qwr;
  bits<3> qx;
  bits<3> qy;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1, $qwr = $qw";
  let Inst{31-29} = qx{2-0};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9} = st;
  let Inst{8-0} = 0b000111111;
}

def ESP_VFMACC_F32_LD_XP_3P0 : ESP_VFMaccLdStXp_3P0</*st=*/0, "esp.vfmacc.f32.ld.xp">;
def ESP_VFMACC_F32_ST_XP_3P0 : ESP_VFMaccLdStXp_3P0</*st=*/1, "esp.vfmacc.f32.st.xp">;

def ESP_VFMACC_F32_VF_3P0
    : Esp32V3P0Inst<(outs QR:$qwr),
                    (ins QR:$qw, QR:$qy, FPR32PIE:$frs2),
                    "esp.vfmacc.f32.vf\t $qw, $qy, $frs2", []> {
  bits<3> qw;
  bits<3> qwr;
  bits<3> qy;
  bits<5> frs2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qwr = $qw";
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18-0} = 0b0000110000010111111;
}

class ESP_VFMaccVfLdStIncp_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qwr)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qw, QR:$qy, FPR32PIE:$frs2)),
                    mnemonic # "\t $qu, $rs1, $qw, $qy, $frs2", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qw;
  bits<3> qwr;
  bits<3> qy;
  bits<5> frs2;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1, $qwr = $qw";
  let Inst{31} = st;
  let Inst{30-29} = 0b01;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

def ESP_VFMACC_F32_VF_LD_INCP_3P0 : ESP_VFMaccVfLdStIncp_3P0</*st=*/0, "esp.vfmacc.f32.vf.ld.incp">;
def ESP_VFMACC_F32_VF_ST_INCP_3P0 : ESP_VFMaccVfLdStIncp_3P0</*st=*/1, "esp.vfmacc.f32.vf.st.incp">;

class ESP_VFMul32Vf_3P0<bits<2> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qy, FPR32PIE:$frs2),
                    mnemonic # "\t $qz, $qy, $frs2", []> {
  bits<3> qz;
  bits<3> qy;
  bits<5> frs2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b101;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b00;
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19-13} = 0b1000110;
  let Inst{12} = opc{1};
  let Inst{11} = 1;
  let Inst{10} = opc{0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VFMUL_F32_VF_3P0 : ESP_VFMul32Vf_3P0<0b00, "esp.vfmul.f32.vf">;
def ESP_VFMUL_VF_32_3P0  : ESP_VFMul32Vf_3P0<0b10, "esp.vfmul.vf.32">;
def ESP_VFMUL_VR_32_3P0  : ESP_VFMul32Vf_3P0<0b01, "esp.vfmul.vr.32">;

class ESP_VFMulVfLdStIncp_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r, QR:$qz)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, QR:$qy, FPR32PIE:$frs2)),
                    mnemonic # "\t $qu, $rs1, $qz, $qy, $frs2", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<3> qz;
  bits<3> qy;
  bits<5> frs2;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = st;
  let Inst{30-29} = 0b00;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b00;
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19} = 1;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VFMUL_F32_VF_LD_INCP_3P0 : ESP_VFMulVfLdStIncp_3P0</*st=*/0, "esp.vfmul.f32.vf.ld.incp">;
def ESP_VFMUL_F32_VF_ST_INCP_3P0 : ESP_VFMulVfLdStIncp_3P0</*st=*/1, "esp.vfmul.f32.vf.st.incp">;

class ESP_VFMul16Vf_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qy, FPR32PIE:$frs2, select_2:$sel2),
                    mnemonic # "\t $qz, $qy, $frs2, $sel2", []> {
  bits<3> qz;
  bits<3> qy;
  bits<5> frs2;
  bits<1> sel2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b101;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b00;
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19-13} = 0b1000110;
  let Inst{12} = sel2{0};
  let Inst{11} = 0;
  let Inst{10} = opc;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VFMUL_VF_16_3P0 : ESP_VFMul16Vf_3P0<0, "esp.vfmul.vf.16">;
def ESP_VFMUL_VR_16_3P0 : ESP_VFMul16Vf_3P0<1, "esp.vfmul.vr.16">;

class ESP_VFMul8Vf_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qy, FPR32PIE:$frs2, select_4:$sel4),
                    mnemonic # "\t $qz, $qy, $frs2, $sel4", []> {
  bits<3> qz;
  bits<3> qy;
  bits<5> frs2;
  bits<2> sel4;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b101;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = 0b00;
  let Inst{23} = frs2{4};
  let Inst{22-20} = frs2{2-0};
  let Inst{19-13} = 0b1000010;
  let Inst{12-11} = sel4{1-0};
  let Inst{10} = opc;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_VFMUL_VF_8_3P0 : ESP_VFMul8Vf_3P0<0, "esp.vfmul.vf.8">;
def ESP_VFMUL_VR_8_3P0 : ESP_VFMul8Vf_3P0<1, "esp.vfmul.vr.8">;

class ESP_XaccFcvt_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs FPR32PIE:$fd),
                    (ins),
                    mnemonic # "\t $fd", []> {
  bits<5> fd;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-19} = 0b1001100000110;
  let Inst{18} = opc;
  let Inst{17-11} = 0b0001001;
  let Inst{10} = fd{4};
  let Inst{9-7} = fd{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_XACC_S_FCVT_3P0 : ESP_XaccFcvt_3P0<1, "esp.xacc.s.fcvt">;
def ESP_XACC_U_FCVT_3P0 : ESP_XaccFcvt_3P0<0, "esp.xacc.u.fcvt">;

def ESP_LD_128_USAR_IP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_16:$off25616),
                    "esp.ld.128.usar.ip\t $qu, $rs1, $off25616", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off25616;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b111;
  let Inst{28-25} = off25616{7-4};
  let Inst{24} = 0;
  let Inst{23-20} = off25616{3-0};
  let Inst{19} = 1;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

def ESP_LD_128_USAR_XP_3P0 : ESP_VLdStXp_3P0<0b1001, /*st=*/0, "esp.ld.128.usar.xp">;
def ESP_LD_USAR_XP_3P0     : ESP_VLdStXp_3P0<0b1101, /*st=*/0, "esp.ld.usar.xp">;
def ESP_VLD_XP_3P0         : ESP_VLdStXp_3P0<0b0011, /*st=*/0, "esp.vld.xp">;
def ESP_VST_XP_3P0         : ESP_VLdStXp_3P0<0b0111, /*st=*/1, "esp.vst.xp">;

def ESP_LD_USAR_IP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_32:$off25632),
                    "esp.ld.usar.ip\t $qu, $rs1, $off25632", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off25632;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b111;
  let Inst{28-25} = off25632{7-4};
  let Inst{24} = 1;
  let Inst{23-20} = off25632{3-0};
  let Inst{19} = 1;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

def ESP_LD_XACC_IP_3P0
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_8:$off2568),
                    "esp.ld.xacc.ip\t $rs1, $off2568", []> {
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off2568;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = off2568{7-6};
  let Inst{29} = 0;
  let Inst{28-26} = off2568{5-3};
  let Inst{25-19} = 0b0111001;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = off2568{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_LD_QACC_H_H_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b00011011, /*st=*/0, "esp.ld.qacc.h.h.128.ip">;
def ESP_LD_QACC_H_L_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b01011011, /*st=*/0, "esp.ld.qacc.h.l.128.ip">;
def ESP_LD_QACC_L_H_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b00001011, /*st=*/0, "esp.ld.qacc.l.h.128.ip">;
def ESP_LD_QACC_L_L_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b01001011, /*st=*/0, "esp.ld.qacc.l.l.128.ip">;
def ESP_LD_UA_STATE_IP_3P0     : ESP_LdStQacc128Ip_3P0<0b01100100, /*st=*/0, "esp.ld.ua.state.ip">;
def ESP_ST_QACC_H_H_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b10011011, /*st=*/1, "esp.st.qacc.h.h.128.ip">;
def ESP_ST_QACC_H_L_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b11011011, /*st=*/1, "esp.st.qacc.h.l.128.ip">;
def ESP_ST_QACC_L_H_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b10001011, /*st=*/1, "esp.st.qacc.l.h.128.ip">;
def ESP_ST_QACC_L_L_128_IP_3P0 : ESP_LdStQacc128Ip_3P0<0b11001011, /*st=*/1, "esp.st.qacc.l.l.128.ip">;
def ESP_ST_UA_STATE_IP_3P0     : ESP_LdStQacc128Ip_3P0<0b01110100, /*st=*/1, "esp.st.ua.state.ip">;

def ESP_LDQA_S16_XP_3P0 : ESP_LdqaXp_3P0<0b111, "esp.ldqa.s16.xp">;
def ESP_LDQA_S8_XP_3P0  : ESP_LdqaXp_3P0<0b011, "esp.ldqa.s8.xp">;
def ESP_LDQA_U16_XP_3P0 : ESP_LdqaXp_3P0<0b101, "esp.ldqa.u16.xp">;
def ESP_LDQA_U8_XP_3P0  : ESP_LdqaXp_3P0<0b001, "esp.ldqa.u8.xp">;

class ESP_LdStQaccIp_3P0<bits<7> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_32:$off25632),
                    mnemonic # "\t $rs1, $off25632", []> {
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off25632;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = opc{6-5};
  let Inst{29} = 1;
  let Inst{28} = opc{4};
  let Inst{27-24} = off25632{7-4};
  let Inst{23-20} = opc{3-0};
  let Inst{19} = off25632{3};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = off25632{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_LDQA_S16_IP_3P0    : ESP_LdStQaccIp_3P0<0b1010100, /*st=*/0, "esp.ldqa.s16.ip">;
def ESP_LDQA_S8_IP_3P0     : ESP_LdStQaccIp_3P0<0b0010100, /*st=*/0, "esp.ldqa.s8.ip">;
def ESP_LDQA_U16_IP_3P0    : ESP_LdStQaccIp_3P0<0b1000100, /*st=*/0, "esp.ldqa.u16.ip">;
def ESP_LDQA_U8_IP_3P0     : ESP_LdStQaccIp_3P0<0b0000100, /*st=*/0, "esp.ldqa.u8.ip">;
def ESP_LD_QACC_H_H_IP_3P0 : ESP_LdStQaccIp_3P0<0b0011011, /*st=*/0, "esp.ld.qacc.h.h.ip">;
def ESP_LD_QACC_H_L_IP_3P0 : ESP_LdStQaccIp_3P0<0b0111011, /*st=*/0, "esp.ld.qacc.h.l.ip">;
def ESP_LD_QACC_L_H_IP_3P0 : ESP_LdStQaccIp_3P0<0b0001011, /*st=*/0, "esp.ld.qacc.l.h.ip">;
def ESP_LD_QACC_L_L_IP_3P0 : ESP_LdStQaccIp_3P0<0b0101011, /*st=*/0, "esp.ld.qacc.l.l.ip">;
def ESP_ST_QACC_H_H_IP_3P0 : ESP_LdStQaccIp_3P0<0b1011011, /*st=*/1, "esp.st.qacc.h.h.ip">;
def ESP_ST_QACC_H_L_IP_3P0 : ESP_LdStQaccIp_3P0<0b1111011, /*st=*/1, "esp.st.qacc.h.l.ip">;
def ESP_ST_QACC_L_H_IP_3P0 : ESP_LdStQaccIp_3P0<0b1001011, /*st=*/1, "esp.st.qacc.l.h.ip">;
def ESP_ST_QACC_L_L_IP_3P0 : ESP_LdStQaccIp_3P0<0b1101011, /*st=*/1, "esp.st.qacc.l.l.ip">;

def ESP_VLDBC_16_IP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_2:$offset_256_2),
                    "esp.vldbc.16.ip\t $qu, $rs1, $offset_256_2", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> offset_256_2;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = offset_256_2{7-6};
  let Inst{29} = 0;
  let Inst{28-24} = offset_256_2{5-1};
  let Inst{23-20} = 0b1010;
  let Inst{19} = offset_256_2{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VLDBC_32_IP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_4:$off2564),
                    "esp.vldbc.32.ip\t $qu, $rs1, $off2564", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off2564;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = off2564{7-6};
  let Inst{29} = 1;
  let Inst{28-24} = off2564{5-1};
  let Inst{23-20} = 0b1010;
  let Inst{19} = off2564{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VLDBC_8_IP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_1:$offset_256_1),
                    "esp.vldbc.8.ip\t $qu, $rs1, $offset_256_1", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> offset_256_1;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-30} = offset_256_1{7-6};
  let Inst{29} = 0;
  let Inst{28-24} = offset_256_1{5-1};
  let Inst{23-20} = 0b0011;
  let Inst{19} = offset_256_1{0};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VLDHBC_16_INCP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, QR:$qz, GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1),
                    "esp.vldhbc.16.incp\t $qu, $qz, $rs1", []> {
  bits<3> qu;
  bits<3> qz;
  bits<5> rs1;
  bits<5> rs1r;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-19} = 0b0011100000110;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_LdStXq32_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins QR:$qw, GPRPIE:$rs1, select_8:$sel8, select_16:$sel16)),
                    mnemonic # "\t $qu, $qw, $rs1, $sel8, $sel16", []> {
  bits<3> qu;
  bits<3> qw;
  bits<5> rs1;
  bits<3> sel8;
  bits<4> sel16;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Inst{31} = st;
  let Inst{30-29} = 0b00;
  let Inst{28-26} = sel8{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = sel16{3-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

def ESP_LDXQ_32_3P0 : ESP_LdStXq32_3P0</*st=*/0, "esp.ldxq.32">;
def ESP_STXQ_32_3P0 : ESP_LdStXq32_3P0</*st=*/1, "esp.stxq.32">;

class ESP_VLdStIdx_3P0<bits<3> opc, bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins QR:$qw, GPRPIE:$rs1)),
                    mnemonic # "\t $qu, $qw, $rs1", []> {
  bits<3> qu;
  bits<3> qw;
  bits<5> rs1;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Inst{31} = 0;
  let Inst{30} = opc{2};
  let Inst{29} = 0;
  let Inst{28} = st;
  let Inst{27-26} = opc{1-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0101;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VLD_16_IDX_3P0 : ESP_VLdStIdx_3P0<0b011, /*st=*/0, "esp.vld.16.idx">;
def ESP_VLD_32_IDX_3P0 : ESP_VLdStIdx_3P0<0b100, /*st=*/0, "esp.vld.32.idx">;
def ESP_VLD_8_IDX_3P0  : ESP_VLdStIdx_3P0<0b001, /*st=*/0, "esp.vld.8.idx">;
def ESP_VST_16_IDX_3P0 : ESP_VLdStIdx_3P0<0b011, /*st=*/1, "esp.vst.16.idx">;
def ESP_VST_32_IDX_3P0 : ESP_VLdStIdx_3P0<0b100, /*st=*/1, "esp.vst.32.idx">;
def ESP_VST_8_IDX_3P0  : ESP_VLdStIdx_3P0<0b001, /*st=*/1, "esp.vst.8.idx">;

class ESP_VLdStIp_3P0<bit st, string mnemonic>
    : Esp32V3P0Inst<!con(!if(st, (outs), (outs QR:$qu)),
                         (outs GPRPIE:$rs1r)),
                    !con(!if(st, (ins QR:$qu), (ins)),
                         (ins GPRPIE:$rs1, offset_256_32:$off25632)),
                    mnemonic # "\t $qu, $rs1, $off25632", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off25632;
  let mayStore = st;
  let mayLoad = !not(st);
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b011;
  let Inst{28} = st;
  let Inst{27-20} = off25632{7-0};
  let Inst{19} = 1;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

def ESP_VLD_IP_3P0 : ESP_VLdStIp_3P0</*st=*/0, "esp.vld.ip">;
def ESP_VST_IP_3P0 : ESP_VLdStIp_3P0</*st=*/1, "esp.vst.ip">;

class ESP_SlciSrci_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qyr, QR:$qwr),
                    (ins QR:$qy, QR:$qw, select_32:$sel32),
                    mnemonic # "\t $qy, $qw, $sel32", []> {
  bits<3> qy;
  bits<3> qyr;
  bits<3> qw;
  bits<3> qwr;
  bits<5> sel32;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qyr = $qy, $qwr = $qw";
  let Inst{31-29} = 0b001;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0101;
  let Inst{19} = qw{2};
  let Inst{18} = opc;
  let Inst{17-16} = sel32{4-3};
  let Inst{15-13} = 0b001;
  let Inst{12-10} = sel32{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_SLCI_2Q_3P0 : ESP_SlciSrci_3P0<0, "esp.slci.2q">;
def ESP_SRCI_2Q_3P0 : ESP_SlciSrci_3P0<1, "esp.srci.2q">;

class ESP_SlcxxpSrcxxp_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qyr, QR:$qwr),
                    (ins QR:$qy, QR:$qw, GPRPIE:$rs1, GPRPIE:$rs2),
                    mnemonic # "\t $qy, $qw, $rs1, $rs2", []> {
  bits<3> qy;
  bits<3> qyr;
  bits<3> qw;
  bits<3> qwr;
  bits<5> rs1;
  bits<5> rs2;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qyr = $qy, $qwr = $qw";
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-10} = 0b11000;
  let Inst{9} = opc;
  let Inst{8-0} = 0b000111111;
}

def ESP_SLCXXP_2Q_3P0 : ESP_SlcxxpSrcxxp_3P0<0, "esp.slcxxp.2q">;
def ESP_SRCXXP_2Q_3P0 : ESP_SlcxxpSrcxxp_3P0<1, "esp.srcxxp.2q">;

def ESP_SRC_Q_3P0
    : Esp32V3P0Inst<(outs QR:$qz),
                    (ins QR:$qw, QR:$qy),
                    "esp.src.q\t $qz, $qw, $qy", []> {
  bits<3> qz;
  bits<3> qw;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0000;
  let Inst{19} = qw{2};
  let Inst{18-10} = 0b000011010;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_SRC_Q_LD_IP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr),
                    (ins GPRPIE:$rs1, offset_256_16:$off25616, QR:$qw, QR:$qy),
                    "esp.src.q.ld.ip\t $qu, $rs1, $off25616, $qw, $qy", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off25616;
  bits<3> qw;
  bits<3> qwr;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1, $qwr = $qw";
  let Inst{31-29} = off25616{7-5};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-22} = off25616{4-3};
  let Inst{21-20} = 0b00;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b00;
  let Inst{12-10} = qu{2-0};
  let Inst{9-7} = off25616{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_SRC_Q_LD_XP_3P0
    : Esp32V3P0Inst<(outs QR:$qu, GPRPIE:$rs1r, QR:$qwr),
                    (ins GPRPIE:$rs1, GPRPIE:$rs2, QR:$qw, QR:$qy),
                    "esp.src.q.ld.xp\t $qu, $rs1, $rs2, $qw, $qy", []> {
  bits<3> qu;
  bits<5> rs1;
  bits<5> rs1r;
  bits<5> rs2;
  bits<3> qw;
  bits<3> qwr;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 1;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1, $qwr = $qw";
  let Inst{31-29} = 0b010;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = rs2{4};
  let Inst{22-20} = rs2{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b0110111111;
}

def ESP_SRC_Q_QUP_3P0
    : Esp32V3P0Inst<(outs QR:$qz, QR:$qwr),
                    (ins QR:$qw, QR:$qy),
                    "esp.src.q.qup\t $qz, $qw, $qy", []> {
  bits<3> qz;
  bits<3> qw;
  bits<3> qwr;
  bits<3> qy;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$qwr = $qw";
  let Inst{31-29} = 0b000;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0000;
  let Inst{19} = qw{2};
  let Inst{18-10} = 0b000111010;
  let Inst{9-7} = qz{2-0};
  let Inst{6-0} = 0b0111111;
}

class ESP_SrcqStIncp_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins QR:$qw, QR:$qy, GPRPIE:$rs1),
                    mnemonic # "\t $qw, $qy, $rs1", []> {
  bits<3> qw;
  bits<3> qy;
  bits<5> rs1;
  bits<5> rs1r;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31-29} = 0b011;
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23-20} = 0b0101;
  let Inst{19} = qw{2};
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-11} = 0b0100;
  let Inst{10} = opc;
  let Inst{9-0} = 0b1110111111;
}

def ESP_SRCQ_128_ST_INCP_3P0 : ESP_SrcqStIncp_3P0<0, "esp.srcq.128.st.incp">;
def ESP_SRCQ_ST_INCP_3P0     : ESP_SrcqStIncp_3P0<1, "esp.srcq.st.incp">;

class ESP_SrsXacc_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rd),
                    (ins GPRPIE:$rs1, sat:$sat, rm:$rm),
                    mnemonic # "\t $rd, $rs1$sat$rm", []> {
  bits<5> rd;
  bits<5> rs1;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31} = opc;
  let Inst{30} = sat{0};
  let Inst{29} = rm{2};
  let Inst{28-19} = 0b1100000010;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b10;
  let Inst{12-11} = rm{1-0};
  let Inst{10} = rd{4};
  let Inst{9-7} = rd{2-0};
  let Inst{6-0} = 0b0111111;
}

def ESP_SRS_S_XACC_3P0 : ESP_SrsXacc_3P0<1, "esp.srs.s.xacc">;
def ESP_SRS_U_XACC_3P0 : ESP_SrsXacc_3P0<0, "esp.srs.u.xacc">;

class ESP_VSl32_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu),
                    (ins QR:$qy, sat:$sat),
                    mnemonic # "\t $qu, $qy$sat", []> {
  bits<3> qu;
  bits<3> qy;
  bits<1> sat;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = 0b111;
  let Inst{28-26} = qy{2-0};
  let Inst{25-19} = 0b0111001;
  let Inst{18} = opc;
  let Inst{17} = sat{0};
  let Inst{16-13} = 0b0001;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VSL_S32_3P0 : ESP_VSl32_3P0<1, "esp.vsl.s32">;
def ESP_VSL_U32_3P0 : ESP_VSl32_3P0<0, "esp.vsl.u32">;

class ESP_VSldSrd_3P0<bits<6> opc, string mnemonic>
    : Esp32V3P0Inst<(outs QR:$qu),
                    (ins QR:$qy, QR:$qw, sat:$sat, rm:$rm),
                    mnemonic # "\t $qu, $qy, $qw$sat$rm", []> {
  bits<3> qu;
  bits<3> qy;
  bits<3> qw;
  bits<1> sat;
  bits<3> rm;
  let mayStore = 0;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Inst{31-29} = opc{5-3};
  let Inst{28-26} = qy{2-0};
  let Inst{25-24} = qw{1-0};
  let Inst{23} = 0;
  let Inst{22-20} = opc{2-0};
  let Inst{19} = qw{2};
  let Inst{18} = sat{0};
  let Inst{17-15} = rm{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = qu{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_VSLD_16_3P0 : ESP_VSldSrd_3P0<0b011011, "esp.vsld.16">;
def ESP_VSLD_32_3P0 : ESP_VSldSrd_3P0<0b010100, "esp.vsld.32">;
def ESP_VSLD_8_3P0  : ESP_VSldSrd_3P0<0b001011, "esp.vsld.8">;
def ESP_VSRD_16_3P0 : ESP_VSldSrd_3P0<0b111011, "esp.vsrd.16">;
def ESP_VSRD_32_3P0 : ESP_VSldSrd_3P0<0b110100, "esp.vsrd.32">;
def ESP_VSRD_8_3P0  : ESP_VSldSrd_3P0<0b101011, "esp.vsrd.8">;

class ESP_StXaccIp_3P0<bit opc, string mnemonic>
    : Esp32V3P0Inst<(outs GPRPIE:$rs1r),
                    (ins GPRPIE:$rs1, offset_256_8:$off2568),
                    mnemonic # "\t $rs1, $off2568", []> {
  bits<5> rs1;
  bits<5> rs1r;
  bits<8> off2568;
  let mayStore = 1;
  let mayLoad = 0;
  let hasSideEffects = 1;
  let Constraints = "$rs1r = $rs1";
  let Inst{31} = opc;
  let Inst{30-26} = off2568{7-3};
  let Inst{25-19} = 0b0011001;
  let Inst{18} = rs1{4};
  let Inst{17-15} = rs1{2-0};
  let Inst{14-13} = 0b01;
  let Inst{12-10} = off2568{2-0};
  let Inst{9-0} = 0b1110111111;
}

def ESP_ST_S_XACC_IP_3P0 : ESP_StXaccIp_3P0<1, "esp.st.s.xacc.ip">;
def ESP_ST_U_XACC_IP_3P0 : ESP_StXaccIp_3P0<0, "esp.st.u.xacc.ip">;
