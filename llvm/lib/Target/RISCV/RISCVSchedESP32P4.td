//===-- RISCVSchedESP32P4.td - ESP32P4 Scheduling Definitions -*- tablegen -*-===//

// ESP32P4 pipeline: F -> D -> E -> W -> LSU (0->1->2->3->4)
def ESP32P4Model : SchedMachineModel {
  let IssueWidth = 1;           // Single issue
  let MicroOpBufferSize = 0;    // Micro-op buffer
  let LoadLatency = 2;          // Base load latency (measured: lw->lw 2 cycles)
  let MispredictPenalty = 3;    // Branch mispredict penalty
  let CompleteModel = 0;
  let UnsupportedFeatures = [HasStdExtZbkb, HasStdExtZbkc, HasStdExtZbkx,
                             HasStdExtZknd, HasStdExtZkne, HasStdExtZknh,
                             HasStdExtZksed, HasStdExtZksh, HasStdExtZkr];
}

// Address Unit: Address generation (sequential execution). Address generation can be pipelined, but not out-of-order reservation station
def P4_AddrUnit : ProcResource<1> { let BufferSize = 1; }

// LSU (Load/Store Unit): Unified memory access unit. Load and Store share the same hardware resource and must be time-multiplexed
// One memory access corresponds to 1cy throughput. Address generation can be pipelined, but not out-of-order reservation station
def P4_LSU : ProcResource<1> { let BufferSize = 1; }
def P4_FPU : ProcResource<1> { let BufferSize = 1; } // Floating-point unit (FPU, single precision)

// Vector arithmetic unit
def P4_VectorALU : ProcResource<1> { let BufferSize = 1; } // add/sub/shift

// MAC Unit: Unified multiply-accumulate unit. mac_8i16 and mac_16i8 share the same physical hardware resource and must be time-multiplexed
// This is a "transformer" machine: can reconfigure internal circuitry to implement 16x8-bit or 8x16-bit mode
def P4_MACUnit : ProcResource<1> { let BufferSize = 1; }

// XACC is a special long accumulator (may have long writeback occupancy)

// Define general execution units
def ReadQX          : SchedRead;
def ReadQY          : SchedRead;
def ReadQW          : SchedRead;
def ReadQACC_H      : SchedRead;
def ReadQACC_L      : SchedRead;
def ReadXACC        : SchedRead;
def ReadXACC_MAC    : SchedRead; // accumulating MAC reads of XACC (forwarded)
def ReadSAR         : SchedRead;
def ReadRS0         : SchedRead;
def ReadRS1         : SchedRead;
def ReadRS2         : SchedRead;
def ReadRSD         : SchedRead;
def ReadCFG         : SchedRead;
def ReadFFT_BIT_WIDTH : SchedRead;
def ReadPERF        : SchedRead;
def ReadSAR_BYTES   : SchedRead;
def ReadUA_STATE    : SchedRead;

// Scheduling model
let SchedModel = ESP32P4Model in {
  // QX/QY advances are 0: board-measured vld->vadd/vmulas pair = 3, vmul->vadd
  // pair = 3, dependent vmul chain = 2 (no early-read forwarding on P4 rev v3.0).
  // QW (store data) is read one stage late: vmul->vst pair = 2 (measured).
  def ReadQXAdvance : ReadAdvance<ReadQX, 0>;
  def ReadQYAdvance : ReadAdvance<ReadQY, 0>;
  def ReadQWAdvance : ReadAdvance<ReadQW, 1>;
  def ReadQACC_HAdvance : ReadAdvance<ReadQACC_H, 1>;
  def ReadQACC_LAdvance : ReadAdvance<ReadQACC_L, 0>;
  def ReadXACCAdvance : ReadAdvance<ReadXACC, 0>;
  // vmulas.xacc -> vmulas.xacc chain = 1 cycle, but vmulas.xacc -> movx.r.xacc = 2
  // (measured), so the write latency is 2 and MAC accumulate reads get advance 1.
  def ReadXACC_MACAdvance : ReadAdvance<ReadXACC_MAC, 1>;
  def ReadSARAdvance : ReadAdvance<ReadSAR, 1>;
  def ReadRS0Advance : ReadAdvance<ReadRS0, 1>;
  def ReadRS1Advance : ReadAdvance<ReadRS1, 1>;
  def ReadRS2Advance : ReadAdvance<ReadRS2, 1>;
  def ReadFFT_BIT_WIDTHAdvance : ReadAdvance<ReadFFT_BIT_WIDTH, 1>;
  def ReadPERFAdvance : ReadAdvance<ReadPERF, 1>;
  def ReadSAR_BYTESAdvance : ReadAdvance<ReadSAR_BYTES, 1>;
  def ReadUA_STATEAdvance : ReadAdvance<ReadUA_STATE, 1>;
  def ReadRSDAdvance : ReadAdvance<ReadRSD, 1>;
  def ReadCFGAdvance : ReadAdvance<ReadCFG, 1>;

  // // 3) MAC (multiply-accumulate) write QACC (e.g., esp.vcmulas.s16.qacc.h)
  def WriteQACC_16i8_VCMULAS : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def WriteQACC_8i16_VCMULAS : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def WriteXACC_16i8_VCMULAS : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def WriteXACC_8i16_VCMULAS : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write XACC for ST.IP instructions: actual RAW latency = 1 (measured)
  // Pipeline stage = 3, but forwarding/bypass reduces visible latency to 1
  def WriteXACC_16i8_ST_IP : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def WriteXACC_8i16_ST_IP : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write XACC for LD.IP instructions: actual RAW latency = 2 (measured)
  // Pipeline stage = 3, but forwarding/bypass reduces visible latency to 2
  // Throughput = 1 (measured): resource released at cycle 1
  def WriteXACC_16i8_LD_IP : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def WriteXACC_8i16_LD_IP : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write XACC from load64 operation: latency = 1 (measured, overall instruction latency is 1)
  // Loads 64-bit data from memory and writes low 40 bits to XACC special register
  def WriteXACC_LD_IP : SchedWriteRes<[P4_LSU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write QACC for LDBC.INCP instructions: actual RAW latency = 2 (measured)
  // Throughput = 1 (measured): resource released at cycle 1
  def WriteQACC_16i8_LDBC_INCP : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def WriteQACC_8i16_LDBC_INCP : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write QACC from LDQA load operation: latency = 1 (measured, overall instruction latency is 1)
  // Loads 16-byte data, sign-extends to 64-bit, and writes to QACC_H and QACC_L
  def WriteQACC_LDQA : SchedWriteRes<[P4_LSU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write QACC from 128-bit load operation: latency = 1 (measured, overall instruction latency is 1)
  // Loads 16-byte data and writes to QACC_H or QACC_L specific parts
  def WriteQACC_128_IP : SchedWriteRes<[P4_LSU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write UA_STATE special register from load operation: latency = 1 (measured, overall instruction latency is 1)
  // Loads 16-byte data from memory and writes to UA_STATE[127:0] special register
  def WriteUA_STATE_LD_IP : SchedWriteRes<[P4_LSU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_8i16_CMUL : SchedWriteRes<[P4_MACUnit,P4_VectorALU]> {
    let Latency = 2;             // MAC at cycle 0, ALU at cycle 1, result available at cycle 2
    let AcquireAtCycles = [0,0]; // Both resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1]; // Both resources released at cycle 1 for throughput = 1
  }
  def Write_16i8_CMUL : SchedWriteRes<[P4_MACUnit,P4_VectorALU]> {
    let Latency = 2;
    let AcquireAtCycles = [0,0]; // Both resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1]; // Both resources released at cycle 1 for throughput = 1
  }
  def Write_MAX_MIN_A : SchedWriteRes<[P4_VectorALU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VABS : SchedWriteRes<[P4_VectorALU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VADD : SchedWriteRes<[P4_VectorALU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VCLAMP_S16 : SchedWriteRes<[P4_VectorALU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VMAX_MIN : SchedWriteRes<[P4_VectorALU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write VMUL result to QR register (qz): MAC unit + QR register writeback
  // Latency = 2 (MAC unit completes at cycle 1, QR writeback at cycle 2)
  // Throughput = 1 for base instructions (measured)
  def Write_VMUL_8i16_QZ : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VMUL_16i8_QZ : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write for VMUL S8XS8/S16XS16: writes both qz and qv
  // Uses single MAC unit resource for 1-cycle throughput (measured)
  // This avoids double-counting resource usage when both QZ and QV writes are used
  def Write_VMUL_8i16_QZQV : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1]; // Resource released at cycle 1 for throughput = 1
  }
  def Write_VMUL_16i8_QZQV : SchedWriteRes<[P4_MACUnit]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1]; // Resource released at cycle 1 for throughput = 1
  }

  def Write_VPRELU_S16 : SchedWriteRes<[P4_MACUnit,P4_VectorALU]>{
    let Latency = 2;
    let AcquireAtCycles = [0,0]; // Both resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1]; // Both resources released at cycle 1 for throughput = 1
  }

  def Write_VPRELU_S8 : SchedWriteRes<[P4_MACUnit,P4_VectorALU]>{
    let Latency = 2;
    let AcquireAtCycles = [0,0]; // Both resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1]; // Both resources released at cycle 1 for throughput = 1
  }
  def Write_VRELU_S16 : SchedWriteRes<[P4_MACUnit,P4_VectorALU]>{
    let Latency = 2;
    let AcquireAtCycles = [0,0]; // Both resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1]; // Both resources released at cycle 1 for throughput = 1
  }

  def Write_VRELU_S8 : SchedWriteRes<[P4_MACUnit,P4_VectorALU]>{
    let Latency = 2;
    let AcquireAtCycles = [0,0]; // Both resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1]; // Both resources released at cycle 1 for throughput = 1
  }
  def Write_VSADDS_VSSUBS : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VSAT : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VSUB : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write VSUB result for LD.INCP instructions: latency = 2 (measured)
  // Throughput = 1 (measured): resource released at cycle 1
  def Write_VSUB_LD_INCP : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VADDX_SUBX : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_SAT : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_BITWISE : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_VCMP : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }



  def Write_MOV_1 : SchedWriteRes<[]>{
    let Latency = 1;
  }
  def Write_MOV_2 : SchedWriteRes<[]>{
    let Latency = 2;
  }
  // Write for simple store operations: uses LSU, latency = 1 (measured)
  def Write_ST_Simple : SchedWriteRes<[P4_LSU]> {
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write SAR_BYTES special register: latency = 1 (measured)
  def Write_SAR_BYTES : SchedWriteRes<[]>{
    let Latency = 1;
  }
  // MOVI.A: Extract from QR to GPR (latency 2, GPR writeback requires additional cycle)
  def Write_MOVI_A : SchedWriteRes<[]>{
    let Latency = 2;
  }
  // MOVI.Q: Insert from GPR to QR (latency 1, QR writeback is faster)
  def Write_MOVI_Q : SchedWriteRes<[]>{
    let Latency = 1;
  }

  def Write_VEXT : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VUNZIP : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VZIP : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_ZERO : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_ZERO_QACC : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_ZERO_XACC : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_BITREV : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_FFT_R2BF_S16 : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write FFT.VST result: VectorALU (shift) + LSU, latency = 1 (measured)
  // Performs arithmetic right shift on vector data and stores to memory
  // Result is used directly for store, not written to register
  def Write_FFT_VST_R32 : SchedWriteRes<[P4_VectorALU,P4_LSU]> {
    let Latency = 1;             // Shift and store complete in cycle 1
    let AcquireAtCycles = [0,0]; // VectorALU and LSU both acquired at cycle 0 (parallel)
    let ReleaseAtCycles = [1,1]; // Both released at cycle 1
  }
  // Write for FFT.AMS ST.INCP instructions: writes qz and rs2
  // Uses single set of resources (MAC unit + VectorALU + LSU) for 1-cycle throughput (measured)
  def Write_FFT_AMS_S16_ST_INCP_RS2 : SchedWriteRes<[P4_MACUnit,P4_VectorALU,P4_LSU]> {
    let Latency = 3;
    let AcquireAtCycles = [0,0,0]; // All resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1,1]; // All resources released at cycle 1 for throughput = 1
  }

  def Write_SLCI_2Q : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_SLCXXP_2Q : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_SRCXXP_2Q : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_SRC_Q : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write SRCQ result for store operation: VectorALU (shift) + LSU, latency = 1 (measured)
  // Performs arithmetic right shift on concatenated qy and qw, stores low 128-bit result to memory
  // Shift result is forwarded directly to store unit via bypass, no register writeback needed
  // VectorALU performs shift at cycle 0, LSU uses result at cycle 0 (via bypass), completes at cycle 1
  def Write_SRCQ_128_ST : SchedWriteRes<[P4_VectorALU,P4_LSU]> {
    let Latency = 1;             // Shift and store complete in cycle 1 (via bypass)
    let AcquireAtCycles = [0,0]; // VectorALU and LSU both acquired at cycle 0
    let ReleaseAtCycles = [1,1]; // Both released at cycle 1
  }
  // Write XACC extension result for store operation: VectorALU (sign/zero extend) + LSU, latency = 1 (measured)
  // Performs sign extension (ST.S) or zero extension (ST.U) on XACC to 64-bit, stores result to memory
  // Extension result is forwarded directly to store unit via bypass, no register writeback needed
  // VectorALU performs extension at cycle 0, LSU uses result at cycle 0 (via bypass), completes at cycle 1
  def Write_ST_XACC : SchedWriteRes<[P4_VectorALU,P4_LSU]> {
    let Latency = 1;             // Extension and store complete in cycle 1 (via bypass)
    let AcquireAtCycles = [0,0]; // VectorALU and LSU both acquired at cycle 0
    let ReleaseAtCycles = [1,1]; // Both released at cycle 1
  }

  def Write_SRCI_2Q : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  // Write qu from SRCMB operations: latency = 2 (measured)
  // Performs arithmetic right shift and saturation, writes to qu register
  // Throughput = 2 cycles per instruction (measured) - resource is busy for 2 cycles
  def Write_SRCMB : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [2];  // Resource released at cycle 2, allowing next instruction to start at cycle 2
  }
  // Write for SRCMB QACC instructions: writes both qu and QACC_H/QACC_L
  // Uses single P4_VectorALU resource for 2-cycle throughput (measured)
  def Write_SRCMB_QACC : SchedWriteRes<[P4_VectorALU]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [2];  // Resource released at cycle 2 for throughput = 2
  }

  def Write_SRS_XACC : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [2];
  }

  // Write qu (QR register) from load128 operation
  // Latency = 2 based on pipeline stage: write at stage 2
  // ReleaseAtCycles = 1: resource is busy for 1 cycle (throughput = 1)
  def WriteQu_LD_IP : SchedWriteRes<[P4_LSU]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write qu (QR register) from load128 operation with USAR
  // Latency = 2 (measured), throughput = 1 (measured)
  def WriteQu_LD_USAR : SchedWriteRes<[P4_LSU]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write qu (QR register) from VLD load operations: latency = 2 (re-measured on
  // ESP32-P4 rev v3.0, L1D hit: vld.128.ip -> vadd/vmulas pair = 3 cycles; the
  // earlier "1" was the issue interval, not the load-to-use latency).
  def WriteQu_VLD : SchedWriteRes<[P4_LSU]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write qu and qz (QR registers) from VLDEXT load operations: latency = 2
  // Loads 128-bit data and sign/zero-extends, writes to both qu and qz registers
  // Both registers share the same LSU resource, so use a single Write definition
  // Throughput = 1 (measured): resource released at cycle 1
  def WriteQuQz_VLDEXT : SchedWriteRes<[P4_LSU]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write qu and qz (QR registers) from VLDHBC load operations: latency = 2
  // Loads 16-byte data and expands to 256-bit, writes to both qu and qz registers
  // Both registers share the same LSU resource, so use a single Write definition
  // Throughput = 1 (measured): resource released at cycle 1
  def WriteQuQz_VLDHBC : SchedWriteRes<[P4_LSU]> {
    let Latency = 2;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  // Write qz and qv (QR registers) from FFT.AMS operations: latency = 2
  // Performs FFT add-multiply-subtract, writes to both qz and qv registers
  // Both registers share the same resources (MAC unit + VectorALU), so use a single Write definition
  // Throughput = 1 (measured): both resources released at cycle 1
  def WriteQzQv_FFT_AMS : SchedWriteRes<[P4_MACUnit,P4_VectorALU]> {
    let Latency = 2;
    let AcquireAtCycles = [0,0]; // Both resources acquired at cycle 0 (parallel) for throughput = 1
    let ReleaseAtCycles = [1,1]; // Both resources released at cycle 1 for throughput = 1
  }


  // Write rs1 (address register post-increment)
  // Latency = 1 based on pipeline stage: write at stage 1
  // NumMicroOps = 0: address update doesn't consume micro-op slot
  def WriteRS1_AddrUpdate : SchedWriteRes<[P4_AddrUnit]> {
    let Latency = 1;
    let NumMicroOps = 0;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }
  def Write_VSLR : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def Write_VSLRD : SchedWriteRes<[P4_VectorALU]>{
    let Latency = 1;
    let AcquireAtCycles = [0];
    let ReleaseAtCycles = [1];
  }

  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_16i8_VCMULAS], (instrs ESP_VMULAS_S16_QACC, ESP_VMULAS_S16_QACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_16i8_VCMULAS], (instrs ESP_VMULAS_U16_QACC, ESP_VMULAS_U16_QACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_8i16_VCMULAS], (instrs ESP_VMULAS_S8_QACC, ESP_VMULAS_S8_QACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_8i16_VCMULAS], (instrs ESP_VMULAS_U8_QACC, ESP_VMULAS_U8_QACC_MC)>;

  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_16i8_VCMULAS], (instrs ESP_VSMULAS_S16_QACC, ESP_VSMULAS_S16_QACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_16i8_VCMULAS], (instrs ESP_VSMULAS_U16_QACC, ESP_VSMULAS_U16_QACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_8i16_VCMULAS], (instrs ESP_VSMULAS_S8_QACC, ESP_VSMULAS_S8_QACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,ReadQACC_L,WriteQACC_8i16_VCMULAS], (instrs ESP_VSMULAS_U8_QACC, ESP_VSMULAS_U8_QACC_MC)>;

  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,WriteQACC_16i8_VCMULAS], (instrs ESP_VCMULAS_S16_QACC_H, ESP_VCMULAS_S16_QACC_H_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_L,WriteQACC_16i8_VCMULAS], (instrs ESP_VCMULAS_S16_QACC_L, ESP_VCMULAS_S16_QACC_L_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_H,WriteQACC_8i16_VCMULAS], (instrs ESP_VCMULAS_S8_QACC_H, ESP_VCMULAS_S8_QACC_H_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadQACC_L,WriteQACC_8i16_VCMULAS], (instrs ESP_VCMULAS_S8_QACC_L, ESP_VCMULAS_S8_QACC_L_MC)>;

  // ESP.VCMULAS.S16.QACC.H.LD.IP: reads qx, qy, rs1; writes qu, rs1r, QACC_H
  // Order: reads first, then writes (QACC_H, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S16_QACC_H_LD_IP, ESP_VCMULAS_S16_QACC_H_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_L, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S16_QACC_L_LD_IP, ESP_VCMULAS_S16_QACC_L_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S8_QACC_H_LD_IP, ESP_VCMULAS_S8_QACC_H_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_L, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S8_QACC_L_LD_IP, ESP_VCMULAS_S8_QACC_L_LD_IP_MC)>;

  // ESP.VCMULAS.S16.QACC.H.LD.XP: reads qx, qy, rs1, rs2; writes qu, rs1r, QACC_H
  // Same latency as LD.IP, but uses rs2 instead of immediate for address update
  // Order: reads first, then writes (QACC_H, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_H, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S16_QACC_H_LD_XP, ESP_VCMULAS_S16_QACC_H_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_L, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S16_QACC_L_LD_XP, ESP_VCMULAS_S16_QACC_L_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_H, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S8_QACC_H_LD_XP, ESP_VCMULAS_S8_QACC_H_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_L, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VCMULAS_S8_QACC_L_LD_XP, ESP_VCMULAS_S8_QACC_L_LD_XP_MC)>;

  // ESP.VMULAS.S16.QACC.LD.IP: reads qx, qy, rs1; writes qu, rs1r, QACC_H, QACC_L
  // Updates both QACC_H and QACC_L simultaneously, same latency as VCMULAS versions
  // Order: reads first, then writes (QACC_H/L, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_QACC_LD_IP, ESP_VMULAS_S16_QACC_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_QACC_LD_IP, ESP_VMULAS_U16_QACC_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_QACC_LD_IP, ESP_VMULAS_S8_QACC_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_QACC_LD_IP, ESP_VMULAS_U8_QACC_LD_IP_MC)>;

  // ESP.VMULAS.S16.QACC.LD.XP: reads qx, qy, rs1, rs2; writes qu, rs1r, QACC_H, QACC_L
  // Same as LD.IP but uses rs2 instead of immediate for address update
  // Updates both QACC_H and QACC_L simultaneously, same latency as VCMULAS versions
  // Order: reads first, then writes (QACC_H/L, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_QACC_LD_XP, ESP_VMULAS_S16_QACC_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_QACC_LD_XP, ESP_VMULAS_U16_QACC_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_QACC_LD_XP, ESP_VMULAS_S8_QACC_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_QACC_LD_XP, ESP_VMULAS_U8_QACC_LD_XP_MC)>;

  // ESP.VMULAS.S16.QACC.LDBC.INCP: reads qx, qy, rs1; writes qu, rs1r, QACC_H, QACC_L
  // Loads 2-byte data and broadcasts to qu register (qu is written, latency = 2)
  // Updates both QACC_H and QACC_L simultaneously with latency = 2 (measured)
  // Order: reads first (qx, qy, rs1, QACC_H, QACC_L), then writes (QACC_H/L, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_QACC_LDBC_INCP, ESP_VMULAS_S16_QACC_LDBC_INCP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_QACC_LDBC_INCP, ESP_VMULAS_U16_QACC_LDBC_INCP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_QACC_LDBC_INCP, ESP_VMULAS_S8_QACC_LDBC_INCP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_QACC_LDBC_INCP, ESP_VMULAS_U8_QACC_LDBC_INCP_MC)>;

  // ESP.VSMULAS.S16.QACC.LD.INCP: reads qx, qy, rs1, sel16; writes qu, rs1r, QACC_H, QACC_L
  // Loads 16-byte data to qu register (qu is written, latency = 2)
  // Selects one 16-bit segment from qy based on sel16 immediate
  // Updates both QACC_H and QACC_L simultaneously with latency = 2 (measured)
  // Order: reads first (qx, qy, rs1, QACC_H, QACC_L), then writes (QACC_H/L, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSMULAS_S16_QACC_LD_INCP, ESP_VSMULAS_S16_QACC_LD_INCP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSMULAS_U16_QACC_LD_INCP, ESP_VSMULAS_U16_QACC_LD_INCP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSMULAS_S8_QACC_LD_INCP, ESP_VSMULAS_S8_QACC_LD_INCP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_LDBC_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSMULAS_U8_QACC_LD_INCP, ESP_VSMULAS_U8_QACC_LD_INCP_MC)>;

  // ESP.VMULAS.S16.QACC.ST.IP: reads qx, qy, qu, rs1; writes rs1r, QACC_H, QACC_L
  // Stores qu register to memory (qu is read, not written)
  // Updates both QACC_H and QACC_L simultaneously, same latency as LD.IP versions
  // Order: reads first (qx, qy, qu, rs1, QACC_H, QACC_L), then writes (QACC_H/L, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_QACC_ST_IP, ESP_VMULAS_S16_QACC_ST_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_QACC_ST_IP, ESP_VMULAS_U16_QACC_ST_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_QACC_ST_IP, ESP_VMULAS_S8_QACC_ST_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_QACC_ST_IP, ESP_VMULAS_U8_QACC_ST_IP_MC)>;

  // ESP.VMULAS.S16.QACC.ST.XP: reads qx, qy, qu, rs1, rs2; writes rs1r, QACC_H, QACC_L
  // Same as ST.IP but uses rs2 instead of immediate for address update
  // Stores qu register to memory (qu is read, not written)
  // Updates both QACC_H and QACC_L simultaneously, same latency as ST.IP versions
  // Order: reads first (qx, qy, qu, rs1, rs2, QACC_H, QACC_L), then writes (QACC_H/L, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_QACC_ST_XP, ESP_VMULAS_S16_QACC_ST_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_16i8_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_QACC_ST_XP, ESP_VMULAS_U16_QACC_ST_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_QACC_ST_XP, ESP_VMULAS_S8_QACC_ST_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadQACC_H, ReadQACC_L, WriteQACC_8i16_VCMULAS, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_QACC_ST_XP, ESP_VMULAS_U8_QACC_ST_XP_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadXACC_MAC,WriteXACC_16i8_VCMULAS], (instrs ESP_VMULAS_S16_XACC, ESP_VMULAS_S16_XACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadXACC_MAC,WriteXACC_16i8_VCMULAS], (instrs ESP_VMULAS_U16_XACC, ESP_VMULAS_U16_XACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadXACC_MAC,WriteXACC_8i16_VCMULAS], (instrs ESP_VMULAS_S8_XACC, ESP_VMULAS_S8_XACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,ReadXACC_MAC,WriteXACC_8i16_VCMULAS], (instrs ESP_VMULAS_U8_XACC, ESP_VMULAS_U8_XACC_MC)>;

  // ESP.VMULAS.S16.XACC.ST.IP: reads qx, qy, qu, rs1; writes rs1r, XACC
  // Stores qu register to memory (qu is read, not written)
  // Updates XACC with latency 1 (actual RAW latency, measured)
  // Order: reads first (qx, qy, qu, rs1, XACC), then writes (XACC, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadXACC, WriteXACC_16i8_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_XACC_ST_IP, ESP_VMULAS_S16_XACC_ST_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadXACC, WriteXACC_16i8_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_XACC_ST_IP, ESP_VMULAS_U16_XACC_ST_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadXACC, WriteXACC_8i16_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_XACC_ST_IP, ESP_VMULAS_S8_XACC_ST_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadXACC, WriteXACC_8i16_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_XACC_ST_IP, ESP_VMULAS_U8_XACC_ST_IP_MC)>;

  // ESP.VMULAS.S16.XACC.LD.IP: reads qx, qy, rs1; writes qu, rs1r, XACC
  // Loads 128-bit data to qu register (qu is written, latency = 2)
  // Updates XACC with actual RAW latency = 2 (measured, not pipeline stage 3)
  // Pipeline stage = 3, but forwarding/bypass reduces visible latency to 2
  // Order: reads first (qx, qy, rs1, XACC), then writes (XACC, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadXACC, WriteXACC_16i8_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_XACC_LD_IP, ESP_VMULAS_S16_XACC_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadXACC, WriteXACC_16i8_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_XACC_LD_IP, ESP_VMULAS_U16_XACC_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadXACC, WriteXACC_8i16_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_XACC_LD_IP, ESP_VMULAS_S8_XACC_LD_IP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadXACC, WriteXACC_8i16_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_XACC_LD_IP, ESP_VMULAS_U8_XACC_LD_IP_MC)>;

  // ESP.VMULAS.S16.XACC.LD.XP: reads qx, qy, rs1, rs2; writes qu, rs1r, XACC
  // Same as LD.IP but uses rs2 instead of immediate for address update
  // Loads 128-bit data to qu register (qu is written, latency = 2)
  // Updates XACC with actual RAW latency = 2 (measured, not pipeline stage 3)
  // Order: reads first (qx, qy, rs1, rs2, XACC), then writes (XACC, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadXACC, WriteXACC_16i8_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_XACC_LD_XP, ESP_VMULAS_S16_XACC_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadXACC, WriteXACC_16i8_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_XACC_LD_XP, ESP_VMULAS_U16_XACC_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadXACC, WriteXACC_8i16_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_XACC_LD_XP, ESP_VMULAS_S8_XACC_LD_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadXACC, WriteXACC_8i16_LD_IP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_XACC_LD_XP, ESP_VMULAS_U8_XACC_LD_XP_MC)>;

  // ESP.VMULAS.S16.XACC.ST.XP: reads qx, qy, qu, rs1, rs2; writes rs1r, XACC
  // Same as ST.IP but uses rs2 instead of immediate for address update
  // Stores qu register to memory (qu is read, not written)
  // Updates XACC with latency 1 (actual RAW latency, measured)
  // Order: reads first (qx, qy, qu, rs1, rs2, XACC), then writes (XACC, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadXACC, WriteXACC_16i8_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S16_XACC_ST_XP, ESP_VMULAS_S16_XACC_ST_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadXACC, WriteXACC_16i8_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U16_XACC_ST_XP, ESP_VMULAS_U16_XACC_ST_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadXACC, WriteXACC_8i16_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_S8_XACC_ST_XP, ESP_VMULAS_S8_XACC_ST_XP_MC)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadXACC, WriteXACC_8i16_ST_IP, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMULAS_U8_XACC_ST_XP, ESP_VMULAS_U8_XACC_ST_XP_MC)>;

  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_8i16_CMUL], (instrs ESP_CMUL_S16)>;
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_8i16_CMUL], (instrs ESP_CMUL_U16)>;
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_16i8_CMUL], (instrs ESP_CMUL_S8)>;
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_16i8_CMUL], (instrs ESP_CMUL_U8)>;

  // ESP.CMUL.S16.LD.INCP: reads qx, qy, rs1, sel4, SAR; writes qz, qu, rs1r
  // Performs complex multiplication and loads 16-byte data to qu register
  // qz latency = 2 (complex multiply result), qu latency = 2 (load result)
  // Order: reads first (qx, qy, rs1, SAR), then writes (qz, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_8i16_CMUL, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_S16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_8i16_CMUL, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_U16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_16i8_CMUL, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_S8_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_16i8_CMUL, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_U8_LD_INCP)>;

  // ESP.FFT.CMUL.S16.LD.XP: reads qx, qy, rs1, rs2, SAR; writes qz, qu, rs1r
  // Performs complex multiplication (qx and qy order reversed) and loads 16-byte data to qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qz latency = 2 (complex multiply result), qu latency = 2 (load result)
  // Order: reads first (qx, qy, rs1, rs2, SAR), then writes (qz, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadRS2, ReadSAR, Write_8i16_CMUL, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_CMUL_S16_LD_XP)>;

  // ESP.FFT.CMUL.S16.ST.XP: reads qx, qy, qu, rs1, rs2, SAR; writes rs1r
  // Performs complex multiplication (qx and qy order reversed) and stores result to memory
  // Complex multiply result is used directly for store, not written to register (latency = 1)
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // Order: reads first (qx, qy, qu, rs1, rs2, SAR), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadSAR, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_CMUL_S16_ST_XP)>;

  // ESP.CMUL.S16.ST.INCP: reads qx, qy, qu, rs1, sel4, SAR; writes qz, rs1r
  // Performs complex multiplication and stores qu register to memory
  // qz latency = 2 (complex multiply result), qu is read (not written)
  // Order: reads first (qx, qy, qu, rs1, SAR), then writes (qz, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_8i16_CMUL, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_S16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_8i16_CMUL, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_U16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_16i8_CMUL, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_S8_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_16i8_CMUL, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_CMUL_U8_ST_INCP)>;

  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MAX_S16_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MAX_U16_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MAX_S32_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MAX_U32_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MAX_S8_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MAX_U8_A)>;

  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MIN_S16_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MIN_U16_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MIN_S32_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MIN_U32_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MIN_S8_A)>;
  def : InstRW<[ReadQW,Write_MAX_MIN_A],(instrs ESP_MIN_U8_A)>;

  def : InstRW<[ReadQW,Write_VABS],(instrs ESP_VABS_16)>;
  def : InstRW<[ReadQW,Write_VABS],(instrs ESP_VABS_32)>;
  def : InstRW<[ReadQW,Write_VABS],(instrs ESP_VABS_8)>;

  def : InstRW<[ReadQX,ReadQY,Write_VADD], (instrs ESP_VADD_S16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VADD], (instrs ESP_VADD_U16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VADD], (instrs ESP_VADD_S32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VADD], (instrs ESP_VADD_U32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VADD], (instrs ESP_VADD_S8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VADD], (instrs ESP_VADD_U8)>;

  // ESP.VADD.S16.LD.INCP: reads qx, qy, rs1; writes qv, qu, rs1r
  // Performs vector addition and loads 16-byte data to qu register
  // qv latency = 1 (vector add result), qu latency = 2 (load result)
  // Order: reads first (qx, qy, rs1), then writes (qv, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VADD, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_S16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VADD, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_U16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VADD, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_S32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VADD, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_U32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VADD, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_S8_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VADD, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_U8_LD_INCP)>;

  // ESP.VADD.S16.ST.INCP: reads qx, qy, qu, rs1; writes qv, rs1r
  // Performs vector addition and stores qu register to memory
  // qv latency = 1 (vector add result), qu is read (not written)
  // Order: reads first (qx, qy, qu, rs1), then writes (qv, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VADD, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_S16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VADD, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_U16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VADD, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_S32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VADD, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_U32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VADD, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_S8_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VADD, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VADD_U8_ST_INCP)>;

  def : InstRW<[ReadQX,ReadQY,Write_VCLAMP_S16], (instrs ESP_VCLAMP_S16)>;

  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMAX_S16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMAX_U16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMAX_S32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMAX_U32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMAX_S8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMAX_U8)>;

  // ESP.VMAX.S16.LD.INCP: reads qx, qy, rs1; writes qz, qu, rs1r
  // Performs vector maximum comparison and loads 16-byte data to qu register
  // qz latency = 1 (vector max result), qu latency = 2 (load result)
  // Order: reads first (qx, qy, rs1), then writes (qz, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_S16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_U16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_S32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_U32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_S8_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_U8_LD_INCP)>;

  // ESP.VMAX.S16.ST.INCP: reads qx, qy, qu, rs1; writes qz, rs1r
  // Performs vector maximum comparison and stores qu register to memory
  // qz latency = 1 (vector max result), qu is read (not written)
  // Order: reads first (qx, qy, qu, rs1), then writes (qz, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_S16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_U16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_S32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_U32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_S8_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMAX_U8_ST_INCP)>;

  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMIN_S16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMIN_U16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMIN_S32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMIN_U32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMIN_S8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VMAX_MIN], (instrs ESP_VMIN_U8)>;

  // ESP.VMIN.S16.LD.INCP: reads qx, qy, rs1; writes qz, qu, rs1r
  // Performs vector minimum comparison and loads 16-byte data to qu register
  // qz latency = 1 (vector min result), qu latency = 2 (load result)
  // Order: reads first (qx, qy, rs1), then writes (qz, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_S16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_U16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_S32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_U32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_S8_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VMAX_MIN, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_U8_LD_INCP)>;

  // ESP.VMIN.S16.ST.INCP: reads qx, qy, qu, rs1; writes qz, rs1r
  // Performs vector minimum comparison and stores qu register to memory
  // qz latency = 1 (vector min result), qu is read (not written)
  // Order: reads first (qx, qy, qu, rs1), then writes (qz, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_S16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_U16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_S32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_U32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_S8_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VMAX_MIN, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMIN_U8_ST_INCP)>;

  // ESP.VMUL.S16/U16: writes qz (QR register), latency = 2 (QR register writeback)
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_VMUL_8i16_QZ], (instrs ESP_VMUL_S16)>;
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_VMUL_8i16_QZ], (instrs ESP_VMUL_U16)>;
  // ESP.VMUL.S32.S16XS16: writes qz and qv, latency = 2 (QR register writeback)
  // Use Write_VMUL_8i16_QZQV to avoid double-counting P4_MACUnit resource usage
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_VMUL_8i16_QZQV], (instrs ESP_VMUL_S32_S16XS16)>;
  // ESP.VMUL.S8/U8: writes qz (QR register), latency = 2 (QR register writeback)
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_VMUL_16i8_QZ], (instrs ESP_VMUL_S8)>;
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_VMUL_16i8_QZ], (instrs ESP_VMUL_U8)>;
  // ESP.VMUL.S16.S8XS8: writes qz and qv, latency = 2 (QR register writeback)
  // Use Write_VMUL_16i8_QZQV to avoid double-counting P4_MACUnit resource usage
  def : InstRW<[ReadQX,ReadQY,ReadSAR,Write_VMUL_16i8_QZQV], (instrs ESP_VMUL_S16_S8XS8)>;

  // ESP.VMUL.S16.LD.INCP: reads qx, qy, rs1, SAR; writes qz, qu, rs1r
  // Performs vector multiplication and loads 16-byte data to qu register
  // Write_VMUL_8i16_QZ latency = 2 (MAC unit + QR register writeback)
  // Order: reads first (qx, qy, rs1, SAR), then writes (qz, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_VMUL_8i16_QZ, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_S16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_VMUL_8i16_QZ, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_U16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_VMUL_16i8_QZ, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_S8_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, ReadSAR, Write_VMUL_16i8_QZ, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_U8_LD_INCP)>;

  // ESP.VMUL.S16.ST.INCP: reads qx, qy, qu, rs1, SAR; writes qz, rs1r
  // Performs vector multiplication and stores qu register to memory
  // Write_VMUL_8i16_QZ latency = 2 (MAC unit + QR register writeback)
  // Order: reads first (qx, qy, qu, rs1, SAR), then writes (qz, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_VMUL_8i16_QZ, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_S16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_VMUL_8i16_QZ, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_U16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_VMUL_16i8_QZ, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_S8_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, ReadSAR, Write_VMUL_16i8_QZ, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VMUL_U8_ST_INCP)>;

  def : InstRW<[ReadQX,ReadQY,ReadRS1,Write_VPRELU_S16], (instrs ESP_VPRELU_S16)>;
  def : InstRW<[ReadQX,ReadQY,ReadRS1,Write_VPRELU_S8], (instrs ESP_VPRELU_S8)>;
  def : InstRW<[ReadQX,ReadQY,ReadRS1,Write_VRELU_S16], (instrs ESP_VRELU_S16)>;
  def : InstRW<[ReadQX,ReadQY,ReadRS1,Write_VRELU_S8], (instrs ESP_VRELU_S8)>;

  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSADDS_S16)>;
  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSADDS_U16)>;
  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSADDS_S8)>;
  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSADDS_U8)>;

  def : InstRW<[ReadQX,ReadRS1,ReadRS2,Write_VSAT], (instrs ESP_VSAT_S16)>;
  def : InstRW<[ReadQX,ReadRS1,ReadRS2,Write_VSAT], (instrs ESP_VSAT_U16)>;
  def : InstRW<[ReadQX,ReadRS1,ReadRS2,Write_VSAT], (instrs ESP_VSAT_S32)>;
  def : InstRW<[ReadQX,ReadRS1,ReadRS2,Write_VSAT], (instrs ESP_VSAT_U32)>;
  def : InstRW<[ReadQX,ReadRS1,ReadRS2,Write_VSAT], (instrs ESP_VSAT_S8)>;
  def : InstRW<[ReadQX,ReadRS1,ReadRS2,Write_VSAT], (instrs ESP_VSAT_U8)>;

  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSSUBS_S16)>;
  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSSUBS_U16)>;
  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSSUBS_S8)>;
  def : InstRW<[ReadQX,ReadRS1,Write_VSADDS_VSSUBS], (instrs ESP_VSSUBS_U8)>;

  def : InstRW<[ReadQX,ReadQY,Write_VSUB], (instrs ESP_VSUB_S16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VSUB], (instrs ESP_VSUB_U16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VSUB], (instrs ESP_VSUB_S32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VSUB], (instrs ESP_VSUB_U32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VSUB], (instrs ESP_VSUB_S8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VSUB], (instrs ESP_VSUB_U8)>;

  // ESP.VSUB.S16.LD.INCP: reads qx, qy, rs1; writes qv, qu, rs1r
  // Performs vector subtraction and loads 16-byte data to qu register
  // qv latency = 2 (vector sub result, measured), qu latency = 2 (load result)
  // Order: reads first (qx, qy, rs1), then writes (qv, qu, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VSUB_LD_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_S16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VSUB_LD_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_U16_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VSUB_LD_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_S32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VSUB_LD_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_U32_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VSUB_LD_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_S8_LD_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_VSUB_LD_INCP, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_U8_LD_INCP)>;

  // ESP.VSUB.S16.ST.INCP: reads qx, qy, qu, rs1; writes qv, rs1r
  // Performs vector subtraction and stores qu register to memory
  // qv latency = 1 (vector sub result, measured), qu is read (not written)
  // Order: reads first (qx, qy, qu, rs1), then writes (qv, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VSUB, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_S16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VSUB, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_U16_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VSUB, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_S32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VSUB, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_U32_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VSUB, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_S8_ST_INCP)>;
  def : InstRW<[ReadQX, ReadQY, ReadQW, ReadRS1, Write_VSUB, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VSUB_U8_ST_INCP)>;

  def : InstRW<[ReadRS1,ReadRS2,Write_VADDX_SUBX], (instrs ESP_ADDX2)>;
  def : InstRW<[ReadRS1,ReadRS2,Write_VADDX_SUBX], (instrs ESP_ADDX4)>;
  def : InstRW<[ReadRS1,ReadRS2,Write_VADDX_SUBX], (instrs ESP_SUBX2)>;
  def : InstRW<[ReadRS1,ReadRS2,Write_VADDX_SUBX], (instrs ESP_SUBX4)>;

  def : InstRW<[ReadRS1,ReadRS0,ReadRSD,Write_SAT], (instrs ESP_SAT)>;

  def : InstRW<[ReadQX,ReadQY,Write_BITWISE], (instrs ESP_ANDQ)>;
  def : InstRW<[ReadQX,ReadQY,Write_BITWISE], (instrs ESP_NOTQ)>;
  def : InstRW<[ReadQX,ReadQY,Write_BITWISE], (instrs ESP_ORQ)>;
  def : InstRW<[ReadQX,ReadQY,Write_BITWISE], (instrs ESP_XORQ)>;

  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_EQ_S16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_EQ_U16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_EQ_S32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_EQ_U32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_EQ_S8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_EQ_U8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_GT_S16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_GT_U16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_GT_S32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_GT_U32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_GT_S8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_GT_U8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_LT_S16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_LT_U16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_LT_S32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_LT_U32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_LT_S8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VCMP], (instrs ESP_VCMP_LT_U8)>;


  def : InstRW<[ReadQY,Write_MOVI_A], (instrs ESP_MOVI_16_A)>;
  def : InstRW<[ReadQY,Write_MOVI_A], (instrs ESP_MOVI_8_A)>;
  def : InstRW<[ReadQY,Write_MOVI_A], (instrs ESP_MOVI_32_A)>;
  def : InstRW<[ReadQY,ReadRS1,Write_MOVI_Q], (instrs ESP_MOVI_16_Q)>;
  def : InstRW<[ReadQY,ReadRS1,Write_MOVI_Q], (instrs ESP_MOVI_32_Q)>;
  def : InstRW<[ReadQY,ReadRS1,Write_MOVI_Q], (instrs ESP_MOVI_8_Q)>;
  def : InstRW<[ReadQY,Write_MOV_1], (instrs ESP_MOV_S16_QACC, ESP_MOV_S16_QACC_MC, ESP_MOV_S16_QACC_2P2)>;
  def : InstRW<[ReadQY,Write_MOV_1], (instrs ESP_MOV_U16_QACC, ESP_MOV_U16_QACC_MC, ESP_MOV_U16_QACC_2P2)>;
  def : InstRW<[ReadQY,Write_MOV_1], (instrs ESP_MOV_S8_QACC, ESP_MOV_S8_QACC_MC, ESP_MOV_S8_QACC_2P2)>;
  def : InstRW<[ReadQY,Write_MOV_1], (instrs ESP_MOV_U8_QACC, ESP_MOV_U8_QACC_MC, ESP_MOV_U8_QACC_2P2)>;
  def : InstRW<[ReadFFT_BIT_WIDTH,Write_MOV_2], (instrs ESP_MOVX_R_FFT_BIT_WIDTH)>;
  def : InstRW<[ReadPERF,Write_MOV_2], (instrs ESP_MOVX_R_PERF)>;
  def : InstRW<[ReadSAR ,Write_MOV_2], (instrs ESP_MOVX_R_SAR)>;
  def : InstRW<[ReadCFG ,Write_MOV_2], (instrs ESP_MOVX_R_CFG)>;
  def : InstRW<[ReadSAR_BYTES ,Write_MOV_2], (instrs ESP_MOVX_R_SAR_BYTES)>;
  def : InstRW<[ReadXACC,Write_MOV_2], (instrs ESP_MOVX_R_XACC_H, ESP_MOVX_R_XACC_H_MC)>;
  def : InstRW<[ReadXACC,Write_MOV_2], (instrs ESP_MOVX_R_XACC_L, ESP_MOVX_R_XACC_L_MC)>;

  def : InstRW<[ReadRS1,Write_MOV_1], (instrs ESP_MOVX_W_FFT_BIT_WIDTH)>;
  def : InstRW<[ReadRS1,Write_MOV_1], (instrs ESP_MOVX_W_PERF)>;
  def : InstRW<[ReadRS1 ,Write_MOV_1], (instrs ESP_MOVX_W_SAR)>;
  def : InstRW<[ReadRS1 ,Write_MOV_1], (instrs ESP_MOVX_W_CFG)>;
  def : InstRW<[ReadRS1 ,Write_MOV_1], (instrs ESP_MOVX_W_SAR_BYTES)>;
  def : InstRW<[ReadRS1,Write_MOV_1], (instrs ESP_MOVX_W_XACC_H, ESP_MOVX_W_XACC_H_MC)>;
  def : InstRW<[ReadRS1,Write_MOV_1], (instrs ESP_MOVX_W_XACC_L, ESP_MOVX_W_XACC_L_MC)>;

  def : InstRW<[ReadQW,Write_VEXT], (instrs ESP_VEXT_S16)>;
  def : InstRW<[ReadQW,Write_VEXT], (instrs ESP_VEXT_S8)>;
  def : InstRW<[ReadQW,Write_VEXT], (instrs ESP_VEXT_U16)>;
  def : InstRW<[ReadQW,Write_VEXT], (instrs ESP_VEXT_U8)>;

  def : InstRW<[ReadQX,ReadQY,Write_VUNZIP], (instrs ESP_VUNZIP_16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VZIP], (instrs ESP_VZIP_16)>;
  def : InstRW<[ReadQX,ReadQY,Write_VUNZIP], (instrs ESP_VUNZIP_32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VZIP], (instrs ESP_VZIP_32)>;
  def : InstRW<[ReadQX,ReadQY,Write_VUNZIP], (instrs ESP_VUNZIP_8)>;
  def : InstRW<[ReadQX,ReadQY,Write_VZIP], (instrs ESP_VZIP_8)>;
  def : InstRW<[ReadQX,ReadQY,ReadQW,Write_VUNZIP], (instrs ESP_VUNZIPT_16)>;
  def : InstRW<[ReadQX,ReadQY,ReadQW,Write_VZIP], (instrs ESP_VZIPT_16)>;
  def : InstRW<[ReadQX,ReadQY,ReadQW,Write_VUNZIP], (instrs ESP_VUNZIPT_8)>;
  def : InstRW<[ReadQX,ReadQY,ReadQW,Write_VZIP], (instrs ESP_VZIPT_8)>;

  def : InstRW<[ReadQX,ReadQY,Write_ZERO], (instrs ESP_ZERO_Q)>;
  def : InstRW<[ReadQX,ReadQY,Write_ZERO_QACC], (instrs ESP_ZERO_QACC, ESP_ZERO_QACC_MC)>;
  def : InstRW<[ReadQX,ReadQY,Write_ZERO_XACC], (instrs ESP_ZERO_XACC, ESP_ZERO_XACC_MC)>;
  def : InstRW<[ReadRS1,Write_BITREV], (instrs ESP_FFT_BITREV)>;
  def : InstRW<[ReadQX,ReadQY,Write_FFT_R2BF_S16], (instrs ESP_FFT_R2BF_S16)>;

  // ESP.FFT.R2BF.S16.ST.INCP: reads qx, qy, rs1; writes qz, rs1r
  // Performs radix-2 butterfly operation and stores some results to memory
  // qz latency = 1 (butterfly result), store result is used directly (not written to register)
  // Order: reads first (qx, qy, rs1), then writes (qz, rs1r)
  def : InstRW<[ReadQX, ReadQY, ReadRS1, Write_FFT_R2BF_S16, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_R2BF_S16_ST_INCP)>;

  // ESP.FFT.VST.R32.DECP: reads qu, rs1; writes rs1r
  // Performs FFT vector store with arithmetic right shift (using VectorALU) and stores to memory in big-endian word order
  // Address is decremented by 16 after access (DECP)
  // Shift operation uses VectorALU, store uses StoreUnit, latency = 1
  // Order: reads first (qu, rs1), then writes (rs1r)
  def : InstRW<[ReadQW, ReadRS1, Write_FFT_VST_R32, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_VST_R32_DECP)>;

  // ESP.LD.128.USAR.IP: reads rs1; writes qu, rs1r, SAR_BYTES
  // Loads 16-byte data to qu register and saves rs1[3:0] to SAR_BYTES special register
  // Overall instruction latency = 2 (measured)
  // qu latency = 2 (load result), SAR_BYTES latency = 1 (special register write), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, SAR_BYTES, rs1r)
  def : InstRW<[ReadRS1, WriteQu_LD_USAR, Write_SAR_BYTES, WriteRS1_AddrUpdate],
               (instrs ESP_LD_128_USAR_IP)>;

  // ESP.LD.128.USAR.XP: reads rs1, rs2; writes qu, rs1r, SAR_BYTES
  // Loads 16-byte data to qu register and saves rs1[3:0] to SAR_BYTES special register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // Overall instruction latency = 2 (measured)
  // qu latency = 2 (load result), SAR_BYTES latency = 1 (special register write), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, SAR_BYTES, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_LD_USAR, Write_SAR_BYTES, WriteRS1_AddrUpdate],
               (instrs ESP_LD_128_USAR_XP)>;

  // ESP.LD.XACC.IP: reads rs1; writes XACC, rs1r
  // Loads 64-bit data from memory and writes low 40 bits to XACC special register
  // Overall instruction latency = 1 (measured)
  // XACC latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (XACC, rs1r)
  def : InstRW<[ReadRS1, WriteXACC_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_LD_XACC_IP, ESP_LD_XACC_IP_MC)>;

  // ESP.LDQA.S16.128.IP: reads rs1; writes QACC_H, QACC_L, rs1r
  // Loads 16-byte data, sign-extends each 16-bit segment to 64-bit, and writes to QACC_H and QACC_L
  // Overall instruction latency = 1 (measured)
  // QACC_H latency = 1 (load result), QACC_L latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (QACC_H, QACC_L, rs1r)
  // Note: WriteQACC_LDQA already represents writing to both QACC_H and QACC_L, so use it only once
  def : InstRW<[ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_S16_128_IP, ESP_LDQA_S16_128_IP_MC)>;
  def : InstRW<[ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_U16_128_IP, ESP_LDQA_U16_128_IP_MC)>;
  def : InstRW<[ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_S8_128_IP, ESP_LDQA_S8_128_IP_MC)>;
  def : InstRW<[ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_U8_128_IP, ESP_LDQA_U8_128_IP_MC)>;

  // ESP.LDQA.S16.128.XP: reads rs2, rs1; writes QACC_H, QACC_L, rs1r
  // Loads 16-byte data, sign-extends each 16-bit segment to 64-bit, and writes to QACC_H and QACC_L
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // Overall instruction latency = 1 (measured), throughput = 1
  // QACC_H latency = 1 (load result), QACC_L latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs2, rs1), then writes (QACC_H, QACC_L, rs1r)
  // Note: WriteQACC_LDQA already represents writing to both QACC_H and QACC_L, so use it only once
  // Instruction definition: (ins GPRPIE:$rs2, GPRPIE:$rs1)
  def : InstRW<[ReadRS2, ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_S16_128_XP, ESP_LDQA_S16_128_XP_MC)>;
  def : InstRW<[ReadRS2, ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_U16_128_XP, ESP_LDQA_U16_128_XP_MC)>;
  def : InstRW<[ReadRS2, ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_S8_128_XP, ESP_LDQA_S8_128_XP_MC)>;
  def : InstRW<[ReadRS2, ReadRS1, WriteQACC_LDQA, WriteRS1_AddrUpdate],
               (instrs ESP_LDQA_U8_128_XP, ESP_LDQA_U8_128_XP_MC)>;

  // ESP.VLDBC.16.IP: reads rs1; writes qu, rs1r
  // Loads 16-bit data from memory and broadcasts it to 128-bit qu register
  // qu latency = 2 (load and broadcast result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VLDBC_16_IP)>;

  // ESP.VLDBC.16.XP: reads rs1, rs2; writes qu, rs1r
  // Loads 16-bit data from memory and broadcasts it to 128-bit qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load and broadcast result), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VLDBC_16_XP)>;

  // ESP.VLDBC.32.IP: reads rs1; writes qu, rs1r
  // Loads 32-bit data from memory and broadcasts it to 128-bit qu register
  // qu latency = 2 (load and broadcast result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VLDBC_32_IP)>;

  // ESP.VLDBC.32.XP: reads rs1, rs2; writes qu, rs1r
  // Loads 32-bit data from memory and broadcasts it to 128-bit qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load and broadcast result), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VLDBC_32_XP)>;

  // ESP.VLDBC.8.IP: reads rs1; writes qu, rs1r
  // Loads 8-bit data from memory and broadcasts it to 128-bit qu register
  // qu latency = 2 (load and broadcast result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VLDBC_8_IP)>;

  // ESP.VLDBC.8.XP: reads rs1, rs2; writes qu, rs1r
  // Loads 8-bit data from memory and broadcasts it to 128-bit qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load and broadcast result), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_VLDBC_8_XP)>;

  // ESP.VLDEXT.S16.IP: reads rs1; writes qu, qz, rs1r
  // Loads 128-bit data from memory and sign-extends 16-bit segments to 32-bit
  // qu latency = 2 (load and sign-extend result), qz latency = 2 (load and sign-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_S16_IP)>;

  // ESP.VLDEXT.S16.XP: reads rs1, rs2; writes qu, qz, rs1r
  // Loads 128-bit data from memory and sign-extends 16-bit segments to 32-bit
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load and sign-extend result), qz latency = 2 (load and sign-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_S16_XP)>;

  // ESP.VLDEXT.S8.IP: reads rs1; writes qu, qz, rs1r
  // Loads 128-bit data from memory and sign-extends 8-bit segments to 32-bit
  // qu latency = 2 (load and sign-extend result), qz latency = 2 (load and sign-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_S8_IP)>;

  // ESP.VLDEXT.S8.XP: reads rs1, rs2; writes qu, qz, rs1r
  // Loads 128-bit data from memory and sign-extends 8-bit segments to 32-bit
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load and sign-extend result), qz latency = 2 (load and sign-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_S8_XP)>;

  // ESP.VLDEXT.U16.IP: reads rs1; writes qu, qz, rs1r
  // Loads 128-bit data from memory and zero-extends 16-bit segments to 32-bit
  // qu latency = 2 (load and zero-extend result), qz latency = 2 (load and zero-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_U16_IP)>;

  // ESP.VLDEXT.U16.XP: reads rs1, rs2; writes qu, qz, rs1r
  // Loads 128-bit data from memory and zero-extends 16-bit segments to 32-bit
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load and zero-extend result), qz latency = 2 (load and zero-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_U16_XP)>;

  // ESP.VLDEXT.U8.IP: reads rs1; writes qu, qz, rs1r
  // Loads 128-bit data from memory and zero-extends 8-bit segments to 32-bit
  // qu latency = 2 (load and zero-extend result), qz latency = 2 (load and zero-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_U8_IP)>;

  // ESP.VLDEXT.U8.XP: reads rs1, rs2; writes qu, qz, rs1r
  // Loads 128-bit data from memory and zero-extends 8-bit segments to 32-bit
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load and zero-extend result), qz latency = 2 (load and zero-extend result), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQuQz_VLDEXT, WriteRS1_AddrUpdate],
               (instrs ESP_VLDEXT_U8_XP)>;

  // ESP.VLDHBC.16.INCP: reads rs1; writes qu, qz, rs1r
  // Loads 16-byte data from memory and expands it to 256-bit, writing to qu and qz registers
  // qu latency = 2 (load and expand result), qz latency = 2 (load and expand result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, qz, rs1r)
  def : InstRW<[ReadRS1, WriteQuQz_VLDHBC, WriteRS1_AddrUpdate],
               (instrs ESP_VLDHBC_16_INCP)>;

  // ESP.LD.QACC.H.H.128.IP: reads rs1; writes QACC_H[255:128], rs1r
  // Loads 16-byte data from memory and writes to QACC_H[255:128]
  // QACC_H latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (QACC_H, rs1r)
  def : InstRW<[ReadRS1, WriteQACC_128_IP, WriteRS1_AddrUpdate],
               (instrs ESP_LD_QACC_H_H_128_IP, ESP_LD_QACC_H_H_128_IP_MC)>;

  // ESP.LD.QACC.H.L.128.IP: reads rs1; writes QACC_H[127:0], rs1r
  // Loads 16-byte data from memory and writes to QACC_H[127:0]
  // QACC_H latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (QACC_H, rs1r)
  def : InstRW<[ReadRS1, WriteQACC_128_IP, WriteRS1_AddrUpdate],
               (instrs ESP_LD_QACC_H_L_128_IP, ESP_LD_QACC_H_L_128_IP_MC)>;

  // ESP.LD.QACC.L.H.128.IP: reads rs1; writes QACC_L[255:128], rs1r
  // Loads 16-byte data from memory and writes to QACC_L[255:128]
  // QACC_L latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (QACC_L, rs1r)
  def : InstRW<[ReadRS1, WriteQACC_128_IP, WriteRS1_AddrUpdate],
               (instrs ESP_LD_QACC_L_H_128_IP, ESP_LD_QACC_L_H_128_IP_MC)>;

  // ESP.LD.QACC.L.L.128.IP: reads rs1; writes QACC_L[127:0], rs1r
  // Loads 16-byte data from memory and writes to QACC_L[127:0]
  // QACC_L latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (QACC_L, rs1r)
  def : InstRW<[ReadRS1, WriteQACC_128_IP, WriteRS1_AddrUpdate],
               (instrs ESP_LD_QACC_L_L_128_IP, ESP_LD_QACC_L_L_128_IP_MC)>;

  // ESP.ST.QACC.H.H.128.IP: reads rs1, QACC_H[255:128]; writes rs1r
  // Stores QACC_H[255:128] to memory (16-byte store)
  // rs1 latency = 1 (address update)
  // Order: reads first (rs1, QACC_H), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadRS1, ReadQACC_H, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_ST_QACC_H_H_128_IP, ESP_ST_QACC_H_H_128_IP_MC)>;

  // ESP.ST.QACC.H.L.128.IP: reads rs1, QACC_H[127:0]; writes rs1r
  // Stores QACC_H[127:0] to memory (16-byte store)
  // rs1 latency = 1 (address update)
  // Order: reads first (rs1, QACC_H), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadRS1, ReadQACC_H, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_ST_QACC_H_L_128_IP, ESP_ST_QACC_H_L_128_IP_MC)>;

  // ESP.ST.QACC.L.H.128.IP: reads rs1, QACC_L[255:128]; writes rs1r
  // Stores QACC_L[255:128] to memory (16-byte store)
  // rs1 latency = 1 (address update)
  // Order: reads first (rs1, QACC_L), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadRS1, ReadQACC_L, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_ST_QACC_L_H_128_IP, ESP_ST_QACC_L_H_128_IP_MC)>;

  // ESP.ST.QACC.L.L.128.IP: reads rs1, QACC_L[127:0]; writes rs1r
  // Stores QACC_L[127:0] to memory (16-byte store)
  // rs1 latency = 1 (address update)
  // Order: reads first (rs1, QACC_L), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadRS1, ReadQACC_L, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_ST_QACC_L_L_128_IP, ESP_ST_QACC_L_L_128_IP_MC)>;

  // ESP.LD.UA.STATE.IP: reads rs1; writes UA_STATE[127:0], rs1r
  // Loads 16-byte data from memory and writes to UA_STATE[127:0] special register
  // UA_STATE latency = 1 (load result), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (UA_STATE, rs1r)
  def : InstRW<[ReadRS1, WriteUA_STATE_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_LD_UA_STATE_IP)>;

  // ESP.ST.UA.STATE.IP: reads rs1, UA_STATE[127:0]; writes rs1r
  // Stores UA_STATE[127:0] special register to memory (16-byte store)
  // rs1 latency = 1 (address update)
  // Order: reads first (rs1, UA_STATE), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadRS1, ReadUA_STATE, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_ST_UA_STATE_IP)>;

  // ESP.LDXQ.32: reads qw, rs1; writes qu
  // Selects one 16-bit segment from qw based on sel8, shifts left by 2, adds to rs1 to compute address
  // Loads 32-bit data from computed address and stores to specific 32-bit segment in qu based on sel4
  // qu latency = 2 (load result, measured), qw read latency = 0 (read at stage 0), rs1 read latency = 1 (read at stage 1)
  // Order: reads first (qw, rs1), then writes (qu)
  def : InstRW<[ReadQW, ReadRS1, WriteQu_LD_IP],
               (instrs ESP_LDXQ_32)>;

  // ESP.STXQ.32: reads rs1, qw, qu; writes (store operation)
  // Selects one 32-bit segment from qu based on sel4, selects one 16-bit segment from qw based on sel8
  // Shifts qw segment left by 2, adds to rs1 to compute address, stores qu segment to memory
  // rs1 read latency = 1 (read at stage 1), qw read latency = 0 (read at stage 0), qu read latency = 2 (read at stage 2)
  // Overall instruction latency = 1 (measured), throughput = 1
  // Order: reads first (rs1, qw, qu), then writes (store operation)
  // Note: Both qu and qw are QR registers, both use ReadQW. sel4 and sel8 are immediates, no Read needed.
  // Instruction definition: (ins GPRPIE:$rs1, QR:$qw, QR:$qu, select_4:$sel4, select_8:$sel8)
  def : InstRW<[ReadRS1, ReadQW, ReadQW, Write_ST_Simple],
               (instrs ESP_STXQ_32)>;

  // ESP.VLD.128.IP: reads rs1; writes qu, rs1r
  // Loads 128-bit data from memory and writes to qu register
  // qu latency = 2 (load result, measured), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_128_IP)>;

  // ESP.VLD.128.XP: reads rs1, rs2; writes qu, rs1r
  // Loads 128-bit data from memory and writes to qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load result, measured), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_128_XP)>;

  // ESP.VLD.H.64.IP: reads rs1; writes qu[127:64], rs1r
  // Loads 64-bit data from memory and writes to upper 64-bit segment of qu register
  // qu latency = 2 (load result, measured), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_H_64_IP, ESP_VLD_H_64_IP_2P2)>;

  // ESP.VLD.H.64.XP: reads rs1, rs2; writes qu[127:64], rs1r
  // Loads 64-bit data from memory and writes to upper 64-bit segment of qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load result, measured), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_H_64_XP, ESP_VLD_H_64_XP_2P2)>;

  // ESP.VLD.L.64.IP: reads rs1; writes qu[63:0], rs1r
  // Loads 64-bit data from memory and writes to lower 64-bit segment of qu register
  // qu latency = 2 (load result, measured), rs1 latency = 1 (address update)
  // Order: reads first (rs1), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_L_64_IP, ESP_VLD_L_64_IP_2P2)>;

  // ESP.VLD.L.64.XP: reads rs1, rs2; writes qu[63:0], rs1r
  // Loads 64-bit data from memory and writes to lower 64-bit segment of qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu latency = 2 (load result, measured), rs1 latency = 1 (address update)
  // Order: reads first (rs1, rs2), then writes (qu, rs1r)
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_L_64_XP, ESP_VLD_L_64_XP_2P2)>;

  // ESP.VST.128.IP: reads qu, rs1; writes rs1r
  // Stores 128-bit data from qu register to memory
  // qu read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Overall instruction latency = 1 (measured), throughput = 1
  // Order: reads first (qu, rs1), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadQW, ReadRS1, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_128_IP)>;

  // ESP.VST.128.XP: reads qu, rs1, rs2; writes rs1r
  // Stores 128-bit data from qu register to memory
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Overall instruction latency = 1 (measured), throughput = 1
  // Order: reads first (qu, rs1, rs2), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadQW, ReadRS1, ReadRS2, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_128_XP)>;

  // ESP.VST.H.64.IP: reads qu, rs1; writes rs1r
  // Stores upper 64-bit segment (qu[127:64]) to memory
  // qu read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Overall instruction latency = 1 (measured), throughput = 1
  // Order: reads first (qu, rs1), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadQW, ReadRS1, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_H_64_IP, ESP_VST_H_64_IP_2P2)>;

  // ESP.VST.H.64.XP: reads qu, rs1, rs2; writes rs1r
  // Stores upper 64-bit segment (qu[127:64]) to memory
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Overall instruction latency = 1 (measured), throughput = 1
  // Order: reads first (qu, rs1, rs2), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadQW, ReadRS1, ReadRS2, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_H_64_XP, ESP_VST_H_64_XP_2P2)>;

  // ESP.VST.L.64.IP: reads qu, rs1; writes rs1r
  // Stores lower 64-bit segment (qu[63:0]) to memory
  // qu read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Overall instruction latency = 1 (measured), throughput = 1
  // Order: reads first (qu, rs1), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadQW, ReadRS1, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_L_64_IP, ESP_VST_L_64_IP_2P2)>;

  // ESP.VST.L.64.XP: reads qu, rs1, rs2; writes rs1r
  // Stores lower 64-bit segment (qu[63:0]) to memory
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // qu read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Overall instruction latency = 1 (measured), throughput = 1
  // Order: reads first (qu, rs1, rs2), then writes (store operation, rs1r)
  // Note: Write_ST_Simple represents the store operation (uses StoreUnit), even though no register is written
  def : InstRW<[ReadQW, ReadRS1, ReadRS2, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_L_64_XP, ESP_VST_L_64_XP_2P2)>;

  // Asm-parser-only aliases use QR (full 128b) in the MC operand list; mirror the
  // scheduling of the codegen instructions so llvm-mca can resolve variants.
  def : InstRW<[ReadRS1, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_H_64_IP_ASM, ESP_VLD_L_64_IP_ASM)>;
  def : InstRW<[ReadRS1, ReadRS2, WriteQu_VLD, WriteRS1_AddrUpdate],
               (instrs ESP_VLD_H_64_XP_ASM, ESP_VLD_L_64_XP_ASM)>;
  def : InstRW<[ReadQW, ReadRS1, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_H_64_IP_ASM, ESP_VST_L_64_IP_ASM)>;
  def : InstRW<[ReadQW, ReadRS1, ReadRS2, Write_ST_Simple, WriteRS1_AddrUpdate],
               (instrs ESP_VST_H_64_XP_ASM, ESP_VST_L_64_XP_ASM)>;

  // ESP.FFT.AMS.S16.LD.INCP: reads qx, qw, qy, SAR, rs1; writes qu, qz, qv, rs1r
  // Performs FFT add-multiply-subtract operations and loads 16-byte data to qu register
  // qz latency = 2 (FFT result), qv latency = 2 (FFT result), qu latency = 2 (load result)
  // Order: reads first (qx, qw, qy, SAR, rs1), then writes (qz, qv, qu, rs1r)
  def : InstRW<[ReadQX, ReadQW, ReadQY, ReadSAR, ReadRS1, WriteQzQv_FFT_AMS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_AMS_S16_LD_INCP)>;

  // ESP.FFT.AMS.S16.LD.INCP.UAUP: reads qx, qw, qy, SAR, SAR_BYTES, rs1; writes qu, qz, qv, rs1r
  // Performs FFT add-multiply-subtract operations and loads 16-byte data to qu register with UA_STATE update
  // qz latency = 2 (FFT result), qv latency = 2 (FFT result), qu latency = 2 (load result with UA_STATE)
  // Order: reads first (qx, qw, qy, SAR, SAR_BYTES, rs1), then writes (qz, qv, qu, rs1r)
  def : InstRW<[ReadQX, ReadQW, ReadQY, ReadSAR, ReadSAR_BYTES, ReadRS1, WriteQzQv_FFT_AMS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_AMS_S16_LD_INCP_UAUP)>;

  // ESP.FFT.AMS.S16.LD.R32.DECP: reads qx, qw, qy, SAR, rs1; writes qu, qz, qv, rs1r
  // Performs FFT add-multiply-subtract operations and loads 16-byte data to qu register in big-endian word order
  // Address is decremented by 16 after access (DECP)
  // qz latency = 2 (FFT result), qv latency = 2 (FFT result), qu latency = 2 (load result)
  // Order: reads first (qx, qw, qy, SAR, rs1), then writes (qz, qv, qu, rs1r)
  def : InstRW<[ReadQX, ReadQW, ReadQY, ReadSAR, ReadRS1, WriteQzQv_FFT_AMS, WriteQu_LD_IP, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_AMS_S16_LD_R32_DECP)>;

  // ESP.FFT.AMS.S16.ST.INCP: reads qx, qw, qy, qu, rs1, rs2, SAR; writes qz, rs1r, rs2r
  // Performs FFT add-multiply-subtract operations and stores qu register to memory
  // qz latency = 3 (FFT result + store operation, measured), rs2 latency = 3 (computed from FFT result)
  // Order: reads first (qx, qw, qy, qu, rs1, rs2, SAR), then writes (qz, rs1r, rs2r)
  // Use Write_FFT_AMS_S16_ST_INCP_RS2 to avoid double-counting P4_VectorALU resource usage
  def : InstRW<[ReadQX, ReadQW, ReadQY, ReadQW, ReadRS1, ReadRS2, ReadSAR, Write_FFT_AMS_S16_ST_INCP_RS2, WriteRS1_AddrUpdate],
               (instrs ESP_FFT_AMS_S16_ST_INCP)>;

  def : InstRW<[ReadQY,ReadQW,Write_SLCI_2Q], (instrs ESP_SLCI_2Q)>;
  def : InstRW<[ReadQY,ReadQW,ReadRS1,ReadRS2,Write_SLCXXP_2Q], (instrs ESP_SLCXXP_2Q)>;
  def : InstRW<[ReadQY,ReadQW,ReadRS1,ReadRS2,Write_SRCXXP_2Q], (instrs ESP_SRCXXP_2Q)>;
  def : InstRW<[ReadQW,ReadQY,ReadRS1,ReadSAR_BYTES,Write_SRC_Q], (instrs ESP_SRC_Q)>;

  // ESP.SRC.Q.QUP: reads qy, qw, SAR_BYTES; writes qz, qwr
  // Performs arithmetic right shift on concatenated {qy[127:0], qw[127:0]} and writes result to qz
  // Also updates qw with qy value (qwr = qy)
  // Overall instruction latency = 1 (measured), throughput = 1
  // qz latency = 1 (SRC result), qwr latency = 1 (qy value copy)
  // Order: reads first (qy, qw, SAR_BYTES), then writes (qz, qwr)
  // Instruction definition: (outs QR:$qz, QR:$qwr), (ins QR:$qy, QR:$qw)
  // Write order must match output operand order: qz (Write_SRC_Q), qwr (Write_MOV_1 for register copy)
  def : InstRW<[ReadQY, ReadQW, ReadSAR_BYTES, Write_SRC_Q, Write_MOV_1],
               (instrs ESP_SRC_Q_QUP)>;

  // ESP.SRC.Q.LD.IP: reads qy, rs1, qw, SAR_BYTES; writes qu, rs1r, qwr
  // Performs arithmetic right shift on concatenated {qy[127:0], qw[127:0]} and loads 128-bit data to qu register
  // SRC operation writes result to qwr, load operation writes data to qu, address is updated to rs1r
  // Overall instruction latency = 2 (measured), throughput = 1
  // qu latency = 2 (load result), rs1r latency = 1 (address update), qwr latency = 1 (SRC result)
  // Order: reads first (qy, rs1, qw, SAR_BYTES), then writes (qu, rs1r, qwr)
  // Instruction definition: (outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins QR:$qy, GPRPIE:$rs1, QR:$qw, offset_256_16:$off25616)
  // Write order must match output operand order: qu (WriteQu_LD_IP), rs1r (WriteRS1_AddrUpdate), qwr (Write_SRC_Q)
  def : InstRW<[ReadQY, ReadRS1, ReadQW, ReadSAR_BYTES, WriteQu_LD_IP, WriteRS1_AddrUpdate, Write_SRC_Q],
               (instrs ESP_SRC_Q_LD_IP)>;

  // ESP.SRC.Q.LD.XP: reads rs2, qy, rs1, qw, SAR_BYTES; writes qu, rs1r, qwr
  // Performs arithmetic right shift on concatenated {qy[127:0], qw[127:0]} and loads 128-bit data to qu register
  // Address is updated by adding rs2 value (XP uses register instead of immediate)
  // SRC operation writes result to qwr, load operation writes data to qu, address is updated to rs1r
  // Overall instruction latency = 2 (measured), throughput = 1
  // qu latency = 2 (load result), rs1r latency = 1 (address update), qwr latency = 1 (SRC result)
  // Order: reads first (rs2, qy, rs1, qw, SAR_BYTES), then writes (qu, rs1r, qwr)
  // Instruction definition: (outs QR:$qu, GPRPIE:$rs1r, QR:$qwr), (ins GPRPIE:$rs2, QR:$qy, GPRPIE:$rs1, QR:$qw)
  // Write order must match output operand order: qu (WriteQu_LD_IP), rs1r (WriteRS1_AddrUpdate), qwr (Write_SRC_Q)
  def : InstRW<[ReadRS2, ReadQY, ReadRS1, ReadQW, ReadSAR_BYTES, WriteQu_LD_IP, WriteRS1_AddrUpdate, Write_SRC_Q],
               (instrs ESP_SRC_Q_LD_XP)>;

  // ESP.SRCQ.128.ST.INCP: reads qw, qy, rs1, SAR_BYTES; writes rs1r
  // Performs arithmetic right shift on concatenated {qy[127:0], qw[127:0]} and stores low 128-bit result to memory
  // Shift operation uses VectorALU, store uses StoreUnit, latency = 1 (measured)
  // Order: reads first (qw, qy, rs1, SAR_BYTES), then writes (rs1r)
  def : InstRW<[ReadQW, ReadQY, ReadRS1, ReadSAR_BYTES, Write_SRCQ_128_ST, WriteRS1_AddrUpdate],
               (instrs ESP_SRCQ_128_ST_INCP)>;

  // ESP.ST.S.XACC.IP: reads rs1, XACC; writes rs1r
  // Performs sign extension on XACC[39:0] to 64-bit and stores result to memory
  // Extension operation uses VectorALU, store uses StoreUnit, latency = 1 (measured)
  // XACC read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Order: reads first (rs1, XACC), then writes (rs1r)
  def : InstRW<[ReadRS1, ReadXACC, Write_ST_XACC, WriteRS1_AddrUpdate],
               (instrs ESP_ST_S_XACC_IP, ESP_ST_S_XACC_IP_MC)>;

  // ESP.ST.U.XACC.IP: reads rs1, XACC; writes rs1r
  // Performs zero extension on XACC[39:0] to 64-bit and stores result to memory
  // Extension operation uses VectorALU, store uses StoreUnit, latency = 1 (measured)
  // XACC read latency = 2 (read at stage 2), rs1 latency = 1 (address update)
  // Order: reads first (rs1, XACC), then writes (rs1r)
  def : InstRW<[ReadRS1, ReadXACC, Write_ST_XACC, WriteRS1_AddrUpdate],
               (instrs ESP_ST_U_XACC_IP, ESP_ST_U_XACC_IP_MC)>;

  def : InstRW<[ReadQY,ReadQW,Write_SRCI_2Q], (instrs ESP_SRCI_2Q)>;

  def : InstRW<[ReadRS1, ReadQACC_H,ReadQACC_L,Write_SRCMB], (instrs ESP_SRCMB_S16_Q_QACC, ESP_SRCMB_S16_Q_QACC_MC)>;
  def : InstRW<[ReadRS1, ReadQACC_H,ReadQACC_L,Write_SRCMB], (instrs ESP_SRCMB_U16_Q_QACC, ESP_SRCMB_U16_Q_QACC_MC)>;
  def : InstRW<[ReadRS1, ReadQACC_H,ReadQACC_L,Write_SRCMB], (instrs ESP_SRCMB_S8_Q_QACC, ESP_SRCMB_S8_Q_QACC_MC)>;
  def : InstRW<[ReadRS1, ReadQACC_H,ReadQACC_L,Write_SRCMB], (instrs ESP_SRCMB_U8_Q_QACC, ESP_SRCMB_U8_Q_QACC_MC)>;
  // ESP.SRCMB.S16.QACC: reads rs1, QACC_H, QACC_L; writes qu, QACC_H, QACC_L
  // Performs arithmetic right shift on QACC_H and QACC_L, saturates to 16-bit signed, writes to qu
  // Also updates QACC_H and QACC_L with shifted results
  // Overall instruction latency = 2 (measured), throughput = 2 cycles per instruction (measured)
  // qu latency = 2 (SRCMB result), QACC_H latency = 2 (shift result), QACC_L latency = 2 (shift result)
  // Order: reads first (rs1, QACC_H, QACC_L), then writes (qu, QACC_H, QACC_L)
  // Instruction definition: (outs QR:$qu), (ins GPRPIE:$rs1, select_2:$sel2)
  // Use Write_SRCMB_QACC to avoid double-counting P4_VectorALU resource usage
  def : InstRW<[ReadRS1, ReadQACC_H, ReadQACC_L, Write_SRCMB_QACC],
               (instrs ESP_SRCMB_S16_QACC, ESP_SRCMB_S16_QACC_MC)>;
  def : InstRW<[ReadRS1, ReadQACC_H, ReadQACC_L, Write_SRCMB_QACC],
               (instrs ESP_SRCMB_U16_QACC, ESP_SRCMB_U16_QACC_MC)>;
  // ESP.SRCMB.S8.QACC: reads rs1, QACC_H, QACC_L; writes qu, QACC_H, QACC_L
  // Performs arithmetic right shift on QACC_H and QACC_L, saturates to 8-bit signed, writes to qu
  // Also updates QACC_H and QACC_L with shifted results
  // Overall instruction latency = 2 (measured), throughput = 2 cycles per instruction (measured)
  // qu latency = 2 (SRCMB result), QACC_H latency = 2 (shift result), QACC_L latency = 2 (shift result)
  // Order: reads first (rs1, QACC_H, QACC_L), then writes (qu, QACC_H, QACC_L)
  // Instruction definition: (outs QR:$qu), (ins GPRPIE:$rs1, select_2:$sel2)
  // Use Write_SRCMB_QACC to avoid double-counting P4_VectorALU resource usage
  def : InstRW<[ReadRS1, ReadQACC_H, ReadQACC_L, Write_SRCMB_QACC],
               (instrs ESP_SRCMB_S8_QACC, ESP_SRCMB_S8_QACC_MC)>;
  def : InstRW<[ReadRS1, ReadQACC_H, ReadQACC_L, Write_SRCMB_QACC],
               (instrs ESP_SRCMB_U8_QACC, ESP_SRCMB_U8_QACC_MC)>;
  def : InstRW<[ReadRS1, ReadXACC,Write_SRS_XACC], (instrs ESP_SRS_S_XACC, ESP_SRS_S_XACC_MC)>;
  def : InstRW<[ReadRS1, ReadXACC,Write_SRS_XACC], (instrs ESP_SRS_U_XACC, ESP_SRS_U_XACC_MC)>;

  def : InstRW<[ReadQY,ReadSAR,Write_VSLR], (instrs ESP_VSL_32)>;
  def : InstRW<[ReadQY,ReadSAR,Write_VSLR], (instrs ESP_VSR_S32)>;
  def : InstRW<[ReadQY,ReadSAR,Write_VSLR], (instrs ESP_VSR_U32)>;

  def : InstRW<[ReadQY,ReadQW,Write_VSLRD], (instrs ESP_VSLD_16)>;
  def : InstRW<[ReadQY,ReadQW,Write_VSLRD], (instrs ESP_VSLD_32)>;
  def : InstRW<[ReadQY,ReadQW,Write_VSLRD], (instrs ESP_VSLD_8)>;
  def : InstRW<[ReadQY,ReadQW,Write_VSLRD], (instrs ESP_VSRD_16)>;
  def : InstRW<[ReadQY,ReadQW,Write_VSLRD], (instrs ESP_VSRD_32)>;
  def : InstRW<[ReadQY,ReadQW,Write_VSLRD], (instrs ESP_VSRD_8)>;



//===----------------------------------------------------------------------===//
// Execution unit definitions
//===----------------------------------------------------------------------===//
def ESP32P4_ALU    : ProcResource<1>;  // ALU execution unit
def ESP32P4_MUL    : ProcResource<1>;  // Multiply unit
def ESP32P4_DIV    : ProcResource<1>;  // Divide unit
def ESP32P4_CFU    : ProcResource<1>;  // Control flow unit

//===----------------------------------------------------------------------===//
// Basic RISC-V instruction scheduling definitions (only define supported instructions)
//===----------------------------------------------------------------------===//

// Branch instructions
def : WriteRes<WriteJmp, [ESP32P4_CFU]>;
def : WriteRes<WriteJal, [ESP32P4_CFU]>;
def : WriteRes<WriteJalr, [ESP32P4_CFU]>;

// Integer arithmetic and logic operations
def : WriteRes<WriteIALU32, [ESP32P4_ALU]>;
def : WriteRes<WriteIALU, [ESP32P4_ALU]>;
def : WriteRes<WriteShiftImm32, [ESP32P4_ALU]>;
def : WriteRes<WriteShiftImm, [ESP32P4_ALU]>;
def : WriteRes<WriteShiftReg32, [ESP32P4_ALU]>;
def : WriteRes<WriteShiftReg, [ESP32P4_ALU]>;

// Integer multiplication
// Measured on ESP32-P4 rev v3.0 @ 400 MHz (mcycle, dependent mul->add chains):
// mul/mulh/mulhu/mulhsu result latency is 2 cycles; independent muls issue 1/cycle.
let Latency = 2 in {
def : WriteRes<WriteIMul, [ESP32P4_MUL]>;
def : WriteRes<WriteIMul32, [ESP32P4_MUL]>;
}

// Integer division and remainder
// Measured on ESP32-P4 rev v3.0: latency is operand dependent, ~2 cycles for
// small quotients up to 18 cycles for a full-width quotient (e.g. 0x7fffffff/3);
// the divider is not pipelined. The model has a single value, so use a typical
// mid-range value (measured 11..15 for 16-24 bit quotients).
let Latency = 12, ReleaseAtCycles = [12] in {
def : WriteRes<WriteIDiv32, [ESP32P4_DIV]>;
def : WriteRes<WriteIDiv, [ESP32P4_DIV]>;
def : WriteRes<WriteIRem32, [ESP32P4_DIV]>;
def : WriteRes<WriteIRem, [ESP32P4_DIV]>;
}

// Memory operations
def : WriteRes<WriteSTB, [P4_LSU]>;
def : WriteRes<WriteSTH, [P4_LSU]>;
def : WriteRes<WriteSTW, [P4_LSU]>;
def : WriteRes<WriteSTD, [P4_LSU]>;

let Latency = 2 in {
def : WriteRes<WriteLDB, [P4_LSU]>;
def : WriteRes<WriteLDH, [P4_LSU]>;
def : WriteRes<WriteLDW, [P4_LSU]>;
def : WriteRes<WriteLDD, [P4_LSU]>;
}


// Other instructions
def : WriteRes<WriteCSR, []>;
def : WriteRes<WriteNop, []>;


//===----------------------------------------------------------------------===//
// ESP32P4-specific instruction scheduling definitions
//===----------------------------------------------------------------------===//


//===----------------------------------------------------------------------===//
// Instruction mapping
//===----------------------------------------------------------------------===//

// ESP32P4-specific instruction mapping



//===----------------------------------------------------------------------===//
// Read latency definitions (basic bypass)
//===----------------------------------------------------------------------===//

def : ReadAdvance<ReadJmp, 0>;
def : ReadAdvance<ReadJalr, 0>;
def : ReadAdvance<ReadCSR, 0>;
def : ReadAdvance<ReadStoreData, 0>;
def : ReadAdvance<ReadMemBase, 0>;
def : ReadAdvance<ReadIALU, 0>;
def : ReadAdvance<ReadIALU32, 0>;
def : ReadAdvance<ReadShiftImm, 0>;
def : ReadAdvance<ReadShiftImm32, 0>;
def : ReadAdvance<ReadShiftReg, 0>;
def : ReadAdvance<ReadShiftReg32, 0>;
def : ReadAdvance<ReadIDiv, 0>;
def : ReadAdvance<ReadIDiv32, 0>;
def : ReadAdvance<ReadIRem, 0>;
def : ReadAdvance<ReadIRem32, 0>;
def : ReadAdvance<ReadIMul, 0>;
def : ReadAdvance<ReadIMul32, 0>;

//===----------------------------------------------------------------------===//
// Atomic, floating-point and bit-manipulation scheduling
//
// Latencies below are conservative estimates modeled on the generic RISC-V
// scheduling classes (pending board measurement on ESP32-P4); resources
// follow the physical units: atomics and FP loads/stores use the LSU, FP
// arithmetic uses the FPU, carry-less multiply uses the multiply unit, and
// the remaining bit-manipulation ops use the ALU.
//===----------------------------------------------------------------------===//

// Atomics (A extension): memory operations on the LSU.
let Latency = 2 in {
def : WriteRes<WriteAtomicLDW, [P4_LSU]>;
def : WriteRes<WriteAtomicLDD, [P4_LSU]>;
}
def : WriteRes<WriteAtomicW, [P4_LSU]>;
def : WriteRes<WriteAtomicD, [P4_LSU]>;
def : WriteRes<WriteAtomicSTW, [P4_LSU]>;
def : WriteRes<WriteAtomicSTD, [P4_LSU]>;
def : ReadAdvance<ReadAtomicWA, 0>;
def : ReadAdvance<ReadAtomicWD, 0>;
def : ReadAdvance<ReadAtomicDA, 0>;
def : ReadAdvance<ReadAtomicDD, 0>;
def : ReadAdvance<ReadAtomicLDW, 0>;
def : ReadAdvance<ReadAtomicLDD, 0>;
def : ReadAdvance<ReadAtomicSTW, 0>;
def : ReadAdvance<ReadAtomicSTD, 0>;

// Single-precision floating point (F extension).
let Latency = 2 in {
def : WriteRes<WriteFLD32, [P4_LSU]>;
}
def : WriteRes<WriteFST32, [P4_LSU]>;
let Latency = 3 in {
def : WriteRes<WriteFAdd32, [P4_FPU]>;
def : WriteRes<WriteFSGNJ32, [P4_FPU]>;
def : WriteRes<WriteFMinMax32, [P4_FPU]>;
def : WriteRes<WriteFCvtI32ToF32, [P4_FPU]>;
def : WriteRes<WriteFCvtI64ToF32, [P4_FPU]>;
def : WriteRes<WriteFCvtF32ToI32, [P4_FPU]>;
def : WriteRes<WriteFCvtF32ToI64, [P4_FPU]>;
def : WriteRes<WriteFClass32, [P4_FPU]>;
def : WriteRes<WriteFCmp32, [P4_FPU]>;
def : WriteRes<WriteFMovF32ToI32, [P4_FPU]>;
def : WriteRes<WriteFMovI32ToF32, [P4_FPU]>;
def : WriteRes<WriteFMul32, [P4_FPU]>;
def : WriteRes<WriteFMA32, [P4_FPU]>;
}
// FP division and square root are not pipelined (generic-model basis).
let Latency = 20, ReleaseAtCycles = [20] in {
def : WriteRes<WriteFDiv32, [P4_FPU]>;
def : WriteRes<WriteFSqrt32, [P4_FPU]>;
}
def : ReadAdvance<ReadFAdd32, 0>;
def : ReadAdvance<ReadFMul32, 0>;
def : ReadAdvance<ReadFMA32, 0>;
def : ReadAdvance<ReadFMA32Addend, 0>;
def : ReadAdvance<ReadFDiv32, 0>;
def : ReadAdvance<ReadFSqrt32, 0>;
def : ReadAdvance<ReadFCmp32, 0>;
def : ReadAdvance<ReadFSGNJ32, 0>;
def : ReadAdvance<ReadFMinMax32, 0>;
def : ReadAdvance<ReadFCvtF32ToI32, 0>;
def : ReadAdvance<ReadFCvtF32ToI64, 0>;
def : ReadAdvance<ReadFCvtI32ToF32, 0>;
def : ReadAdvance<ReadFCvtI64ToF32, 0>;
def : ReadAdvance<ReadFMovF32ToI32, 0>;
def : ReadAdvance<ReadFMovI32ToF32, 0>;
def : ReadAdvance<ReadFClass32, 0>;
def : ReadAdvance<ReadFStoreData, 0>;
def : ReadAdvance<ReadFMemBase, 0>;

// Bit manipulation (B extension, esp32p4 only; classes are unused on
// esp32p4eco4 which has no B instructions).
def : WriteRes<WriteSHXADD, [ESP32P4_ALU]>;
def : WriteRes<WriteSHXADD32, [ESP32P4_ALU]>;
def : WriteRes<WriteRotateImm, [ESP32P4_ALU]>;
def : WriteRes<WriteRotateImm32, [ESP32P4_ALU]>;
def : WriteRes<WriteRotateReg, [ESP32P4_ALU]>;
def : WriteRes<WriteRotateReg32, [ESP32P4_ALU]>;
def : WriteRes<WriteCLZ, [ESP32P4_ALU]>;
def : WriteRes<WriteCLZ32, [ESP32P4_ALU]>;
def : WriteRes<WriteCTZ, [ESP32P4_ALU]>;
def : WriteRes<WriteCTZ32, [ESP32P4_ALU]>;
def : WriteRes<WriteCPOP, [ESP32P4_ALU]>;
def : WriteRes<WriteCPOP32, [ESP32P4_ALU]>;
def : WriteRes<WriteREV8, [ESP32P4_ALU]>;
def : WriteRes<WriteORCB, [ESP32P4_ALU]>;
def : WriteRes<WriteIMinMax, [ESP32P4_ALU]>;
def : WriteRes<WriteSingleBit, [ESP32P4_ALU]>;
def : WriteRes<WriteSingleBitImm, [ESP32P4_ALU]>;
def : WriteRes<WriteBEXT, [ESP32P4_ALU]>;
def : WriteRes<WriteBEXTI, [ESP32P4_ALU]>;
def : WriteRes<WriteCLMUL, [ESP32P4_MUL]>;
def : ReadAdvance<ReadSHXADD, 0>;
def : ReadAdvance<ReadSHXADD32, 0>;
def : ReadAdvance<ReadRotateImm, 0>;
def : ReadAdvance<ReadRotateImm32, 0>;
def : ReadAdvance<ReadRotateReg, 0>;
def : ReadAdvance<ReadRotateReg32, 0>;
def : ReadAdvance<ReadCLZ, 0>;
def : ReadAdvance<ReadCLZ32, 0>;
def : ReadAdvance<ReadCTZ, 0>;
def : ReadAdvance<ReadCTZ32, 0>;
def : ReadAdvance<ReadCPOP, 0>;
def : ReadAdvance<ReadCPOP32, 0>;
def : ReadAdvance<ReadREV8, 0>;
def : ReadAdvance<ReadORCB, 0>;
def : ReadAdvance<ReadIMinMax, 0>;
def : ReadAdvance<ReadSingleBit, 0>;
def : ReadAdvance<ReadSingleBitImm, 0>;
def : ReadAdvance<ReadCLMUL, 0>;

//===----------------------------------------------------------------------===//
// Unsupported extensions (using RISC-V provided multiclass)
//===----------------------------------------------------------------------===//

defm : UnsupportedSchedD;        // Double-precision floating-point extension (not implemented)
defm : UnsupportedSchedZfhmin;   // Half-precision floating-point (not implemented)
defm : UnsupportedSchedSFB;      // Short forward branch
defm : UnsupportedSchedV;        // Vector extension
defm : UnsupportedSchedZabha;    // Atomic operations byte/halfword
defm : UnsupportedSchedZbkb;     // Bit manipulation cryptography
defm : UnsupportedSchedZbkx;     // Crossbar permutation
defm : UnsupportedSchedZfa;      // Floating-point additions
defm : UnsupportedSchedXsf;      // SiFive XSf vector ops (VCIX, VFNRClip, VQMACC, ...)
defm : UnsupportedSchedZvk;      // Vector cryptography


}
