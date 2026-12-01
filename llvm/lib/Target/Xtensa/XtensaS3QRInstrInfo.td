//===- XtensaS3QRInstrInfo.td - Xtensa Target Description -*- tablegen -*-===//
//
//                     The LLVM Compiler Infrastructure
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the ISel patterns for ESP32-S3 Q-register vector
// lowering. The vector types are legal only with the esp-lowering subtarget
// feature, so the patterns need no predicate.
//
//===----------------------------------------------------------------------===//

defvar QRVTs = [v16i8, v8i16, v4i32];

foreach VT = QRVTs in {
  def : Pat<(VT (load AR:$addr)), (LD_QR AR:$addr, 0)>;

  def : Pat<(store (VT QR:$val), AR:$addr), (ST_QR QR:$val, AR:$addr, 0)>;

  def : Pat<(VT (xor QR:$a, QR:$b)), (EE_XORQ QR:$a, QR:$b)>;

  def : Pat<(VT (and QR:$a, QR:$b)), (EE_ANDQ QR:$a, QR:$b)>;

  def : Pat<(VT (or QR:$a, QR:$b)), (EE_ORQ QR:$a, QR:$b)>;

  // Avoid repeating matching types
  foreach SrcVT = QRVTs in {
    if !ne(VT, SrcVT) then
      def : Pat<(VT (bitconvert (SrcVT QR:$a))), (VT QR:$a)>;
  }
}
