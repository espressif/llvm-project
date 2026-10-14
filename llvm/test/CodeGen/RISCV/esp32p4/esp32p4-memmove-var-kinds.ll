; UTC_EXEMPT: focused hand-written checks for memmove alignment kinds.
; RUN: opt -S -mtriple=riscv32-esp-unknown-elf -mcpu=esp32p4 -mattr=+espv-lowering -passes=riscv-esp32-p4-memmove -riscv-esp32-p4-memmove=true < %s | FileCheck %s
target datalayout = "e-m:e-p:32:32-i64:64-n32-S128"
target triple = "riscv32-esp-unknown-elf"

; These CHECKs lock distinct SIMD shapes per align kind (not unalign.*).

; dst16/src8: vld.l.64 + vst.128
define void @test_var_dst16_src8(ptr align 16 %a, ptr align 8 %b, i32 %size) {
;
; CHECK-LABEL: define void @test_var_dst16_src8(
; CHECK-SAME: ptr align 16 [[A:%.*]], ptr align 8 [[B:%.*]], i32 [[SIZE:%.*]]) #[[ATTR0:[0-9]+]] {
; CHECK-NEXT:  [[ENTRY:.*:]]
; CHECK-NEXT:    [[IS_SMALL:%.*]] = icmp ult i32 [[SIZE]], 16
; CHECK-NEXT:    br i1 [[IS_SMALL]], label %[[SMALL_DIRECT:.*]], label %[[LARGE_DISPATCH:.*]]
; CHECK:       [[SMALL_DIRECT]]:
; CHECK-NEXT:    call void @llvm.memmove.p0.p0.i32(ptr align 16 [[A]], ptr align 8 [[B]], i32 [[SIZE]], i1 false), !riscv.esp32p4.memmove.no_reprocess [[META0:![0-9]+]]
; CHECK-NEXT:    br label %[[MEMMOVE_REST:.*]]
; CHECK:       [[LARGE_DISPATCH]]:
; CHECK-NEXT:    [[TMP0:%.*]] = ptrtoint ptr [[A]] to i32
; CHECK-NEXT:    [[TMP1:%.*]] = ptrtoint ptr [[B]] to i32
; CHECK-NEXT:    [[DST_LT_SRC:%.*]] = icmp ult i32 [[TMP0]], [[TMP1]]
; CHECK-NEXT:    br i1 [[DST_LT_SRC]], label %[[FORWARD_COPY:.*]], label %[[BACKWARD_COPY:.*]]
; CHECK:       [[FORWARD_COPY]]:
; CHECK-NEXT:    call void @llvm.memmove.p0.p0.i32(ptr align 16 [[A]], ptr align 8 [[B]], i32 [[SIZE]], i1 false), !riscv.esp32p4.memmove.no_reprocess [[META0]]
; CHECK-NEXT:    br label %[[MEMMOVE_REST]]
; CHECK:       [[BACKWARD_COPY]]:
; CHECK-NEXT:    [[IS_MEDIUM:%.*]] = icmp ult i32 [[SIZE]], 128
; CHECK-NEXT:    br i1 [[IS_MEDIUM]], label %[[MEDIUM_BACKWARD:.*]], label %[[LARGE_BACKWARD:.*]]
; CHECK:       [[MEMMOVE_REST]]:
; CHECK-NEXT:    ret void
; CHECK:       [[MEDIUM_BACKWARD]]:
; CHECK-NEXT:    [[REMAINDER16:%.*]] = urem i32 [[SIZE]], 16
; CHECK-NEXT:    [[BLOCKS16:%.*]] = udiv i32 [[SIZE]], 16
; CHECK-NEXT:    [[SRC_END:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[SIZE]]
; CHECK-NEXT:    [[DST_END:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[SIZE]]
; CHECK-NEXT:    [[HAS_REMAINDER:%.*]] = icmp ne i32 [[REMAINDER16]], 0
; CHECK-NEXT:    br i1 [[HAS_REMAINDER]], label %[[MEDIUM_REMAINDER:.*]], label %[[MEDIUM_BLOCKS16:.*]]
; CHECK:       [[LARGE_BACKWARD]]:
; CHECK-NEXT:    [[BLOCKS128:%.*]] = udiv i32 [[SIZE]], 128
; CHECK-NEXT:    [[REM128:%.*]] = urem i32 [[SIZE]], 128
; CHECK-NEXT:    [[BLOCKS16290:%.*]] = udiv i32 [[REM128]], 16
; CHECK-NEXT:    [[REMAINDER:%.*]] = urem i32 [[REM128]], 16
; CHECK-NEXT:    [[HAS_REMAINDER291:%.*]] = icmp ne i32 [[REMAINDER]], 0
; CHECK-NEXT:    br i1 [[HAS_REMAINDER291]], label %[[STEP1_REMAINDER:.*]], label %[[STEP2_BLOCKS16:.*]]
; CHECK:       [[BACKWARD_EXIT:.*]]:
; CHECK-NEXT:    br label %[[MEMMOVE_REST]]
; CHECK:       [[MEDIUM_REMAINDER]]:
; CHECK-NEXT:    [[TMP2:%.*]] = sub i32 0, [[REMAINDER16]]
; CHECK-NEXT:    [[REMAINDER_SRC:%.*]] = getelementptr inbounds i8, ptr [[SRC_END]], i32 [[TMP2]]
; CHECK-NEXT:    [[TMP3:%.*]] = sub i32 0, [[REMAINDER16]]
; CHECK-NEXT:    [[REMAINDER_DST:%.*]] = getelementptr inbounds i8, ptr [[DST_END]], i32 [[TMP3]]
; CHECK-NEXT:    switch i32 [[REMAINDER16]], label %[[SMALL_BACK_DEFAULT:.*]] [
; CHECK-NEXT:      i32 0, label %[[SMALL_BACK_CASE_0:.*]]
; CHECK-NEXT:      i32 1, label %[[SMALL_BACK_CASE_1:.*]]
; CHECK-NEXT:      i32 2, label %[[SMALL_BACK_CASE_2:.*]]
; CHECK-NEXT:      i32 3, label %[[SMALL_BACK_CASE_3:.*]]
; CHECK-NEXT:      i32 4, label %[[SMALL_BACK_CASE_4:.*]]
; CHECK-NEXT:      i32 5, label %[[SMALL_BACK_CASE_5:.*]]
; CHECK-NEXT:      i32 6, label %[[SMALL_BACK_CASE_6:.*]]
; CHECK-NEXT:      i32 7, label %[[SMALL_BACK_CASE_7:.*]]
; CHECK-NEXT:      i32 8, label %[[SMALL_BACK_CASE_8:.*]]
; CHECK-NEXT:      i32 9, label %[[SMALL_BACK_CASE_9:.*]]
; CHECK-NEXT:      i32 10, label %[[SMALL_BACK_CASE_10:.*]]
; CHECK-NEXT:      i32 11, label %[[SMALL_BACK_CASE_11:.*]]
; CHECK-NEXT:      i32 12, label %[[SMALL_BACK_CASE_12:.*]]
; CHECK-NEXT:      i32 13, label %[[SMALL_BACK_CASE_13:.*]]
; CHECK-NEXT:      i32 14, label %[[SMALL_BACK_CASE_14:.*]]
; CHECK-NEXT:      i32 15, label %[[SMALL_BACK_CASE_15:.*]]
; CHECK-NEXT:    ]
; CHECK:       [[MEDIUM_BLOCKS16]]:
; CHECK-NEXT:    [[HAS_BLOCKS16:%.*]] = icmp ne i32 [[BLOCKS16]], 0
; CHECK-NEXT:    [[BLOCKS_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS16]], 16
; CHECK-NEXT:    [[LAST_BLOCK_START:%.*]] = sub i32 [[BLOCKS_TOTAL_SIZE]], 16
; CHECK-NEXT:    [[TMP4:%.*]] = add i32 [[LAST_BLOCK_START]], 8
; CHECK-NEXT:    [[TMP5:%.*]] = add i32 [[LAST_BLOCK_START]], 0
; CHECK-NEXT:    [[INITIAL_SRC_ADDR:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[TMP4]]
; CHECK-NEXT:    [[INITIAL_DST_ADDR:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[TMP5]]
; CHECK-NEXT:    br i1 [[HAS_BLOCKS16]], label %[[SIMD_LOOP:.*]], label %[[BACKWARD_EXIT]]
; CHECK:       [[SMALL_BACK_EXIT:.*]]:
; CHECK-NEXT:    br label %[[MEDIUM_BLOCKS16]]
; CHECK:       [[SMALL_BACK_DEFAULT]]:
; CHECK-NEXT:    unreachable
; CHECK:       [[SMALL_BACK_CASE_0]]:
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_1]]:
; CHECK-NEXT:    [[SRC_END1:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 1
; CHECK-NEXT:    [[DST_END2:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 1
; CHECK-NEXT:    [[SRC_BACK1:%.*]] = getelementptr inbounds i8, ptr [[SRC_END1]], i64 -1
; CHECK-NEXT:    [[DST_BACK1:%.*]] = getelementptr inbounds i8, ptr [[DST_END2]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE:%.*]] = load i8, ptr [[SRC_BACK1]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE]], ptr [[DST_BACK1]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_2]]:
; CHECK-NEXT:    [[SRC_END3:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 2
; CHECK-NEXT:    [[DST_END4:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 2
; CHECK-NEXT:    [[SRC_BACK2:%.*]] = getelementptr inbounds i8, ptr [[SRC_END3]], i64 -2
; CHECK-NEXT:    [[DST_BACK2:%.*]] = getelementptr inbounds i8, ptr [[DST_END4]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES:%.*]] = load i16, ptr [[SRC_BACK2]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES]], ptr [[DST_BACK2]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_3]]:
; CHECK-NEXT:    [[SRC_END5:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 3
; CHECK-NEXT:    [[DST_END6:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 3
; CHECK-NEXT:    [[SRC_BACK27:%.*]] = getelementptr inbounds i8, ptr [[SRC_END5]], i64 -2
; CHECK-NEXT:    [[DST_BACK28:%.*]] = getelementptr inbounds i8, ptr [[DST_END6]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 0
; CHECK-NEXT:    [[LOAD_2B:%.*]] = load i8, ptr [[SRC_BACK2_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B]], ptr [[DST_BACK2_B]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B9:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B10:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 1
; CHECK-NEXT:    [[LOAD_2B11:%.*]] = load i8, ptr [[SRC_BACK2_B9]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B11]], ptr [[DST_BACK2_B10]], align 1
; CHECK-NEXT:    [[SRC_BACK112:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 -1
; CHECK-NEXT:    [[DST_BACK113:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE14:%.*]] = load i8, ptr [[SRC_BACK112]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE14]], ptr [[DST_BACK113]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_4]]:
; CHECK-NEXT:    [[SRC_END15:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 4
; CHECK-NEXT:    [[DST_END16:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 4
; CHECK-NEXT:    [[SRC_BACK4:%.*]] = getelementptr inbounds i8, ptr [[SRC_END15]], i64 -4
; CHECK-NEXT:    [[DST_BACK4:%.*]] = getelementptr inbounds i8, ptr [[DST_END16]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES:%.*]] = load i32, ptr [[SRC_BACK4]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES]], ptr [[DST_BACK4]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_5]]:
; CHECK-NEXT:    [[SRC_END17:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 5
; CHECK-NEXT:    [[DST_END18:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 5
; CHECK-NEXT:    [[SRC_BACK419:%.*]] = getelementptr inbounds i8, ptr [[SRC_END17]], i64 -4
; CHECK-NEXT:    [[DST_BACK420:%.*]] = getelementptr inbounds i8, ptr [[DST_END18]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 0
; CHECK-NEXT:    [[LOAD_4B:%.*]] = load i8, ptr [[SRC_BACK4_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B]], ptr [[DST_BACK4_B]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B21:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B22:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 1
; CHECK-NEXT:    [[LOAD_4B23:%.*]] = load i8, ptr [[SRC_BACK4_B21]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B23]], ptr [[DST_BACK4_B22]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B24:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B25:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 2
; CHECK-NEXT:    [[LOAD_4B26:%.*]] = load i8, ptr [[SRC_BACK4_B24]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B26]], ptr [[DST_BACK4_B25]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B27:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B28:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 3
; CHECK-NEXT:    [[LOAD_4B29:%.*]] = load i8, ptr [[SRC_BACK4_B27]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B29]], ptr [[DST_BACK4_B28]], align 1
; CHECK-NEXT:    [[SRC_BACK130:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 -1
; CHECK-NEXT:    [[DST_BACK131:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE32:%.*]] = load i8, ptr [[SRC_BACK130]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE32]], ptr [[DST_BACK131]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_6]]:
; CHECK-NEXT:    [[SRC_END33:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 6
; CHECK-NEXT:    [[DST_END34:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 6
; CHECK-NEXT:    [[SRC_BACK435:%.*]] = getelementptr inbounds i8, ptr [[SRC_END33]], i64 -4
; CHECK-NEXT:    [[DST_BACK436:%.*]] = getelementptr inbounds i8, ptr [[DST_END34]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 0
; CHECK-NEXT:    [[LOAD_2H4:%.*]] = load i16, ptr [[SRC_BACK4_H]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4]], ptr [[DST_BACK4_H]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H37:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H38:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 2
; CHECK-NEXT:    [[LOAD_2H439:%.*]] = load i16, ptr [[SRC_BACK4_H37]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H439]], ptr [[DST_BACK4_H38]], align 2
; CHECK-NEXT:    [[SRC_BACK240:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 -2
; CHECK-NEXT:    [[DST_BACK241:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES42:%.*]] = load i16, ptr [[SRC_BACK240]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES42]], ptr [[DST_BACK241]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_7]]:
; CHECK-NEXT:    [[SRC_END43:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 7
; CHECK-NEXT:    [[DST_END44:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 7
; CHECK-NEXT:    [[SRC_BACK445:%.*]] = getelementptr inbounds i8, ptr [[SRC_END43]], i64 -4
; CHECK-NEXT:    [[DST_BACK446:%.*]] = getelementptr inbounds i8, ptr [[DST_END44]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B47:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B48:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 0
; CHECK-NEXT:    [[LOAD_4B49:%.*]] = load i8, ptr [[SRC_BACK4_B47]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B49]], ptr [[DST_BACK4_B48]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B50:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B51:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 1
; CHECK-NEXT:    [[LOAD_4B52:%.*]] = load i8, ptr [[SRC_BACK4_B50]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B52]], ptr [[DST_BACK4_B51]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B53:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B54:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 2
; CHECK-NEXT:    [[LOAD_4B55:%.*]] = load i8, ptr [[SRC_BACK4_B53]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B55]], ptr [[DST_BACK4_B54]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B56:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B57:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 3
; CHECK-NEXT:    [[LOAD_4B58:%.*]] = load i8, ptr [[SRC_BACK4_B56]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B58]], ptr [[DST_BACK4_B57]], align 1
; CHECK-NEXT:    [[SRC_BACK259:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 -2
; CHECK-NEXT:    [[DST_BACK260:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B61:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B62:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 0
; CHECK-NEXT:    [[LOAD_2B63:%.*]] = load i8, ptr [[SRC_BACK2_B61]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B63]], ptr [[DST_BACK2_B62]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B64:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B65:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 1
; CHECK-NEXT:    [[LOAD_2B66:%.*]] = load i8, ptr [[SRC_BACK2_B64]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B66]], ptr [[DST_BACK2_B65]], align 1
; CHECK-NEXT:    [[SRC_BACK167:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 -1
; CHECK-NEXT:    [[DST_BACK168:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE69:%.*]] = load i8, ptr [[SRC_BACK167]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE69]], ptr [[DST_BACK168]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_8]]:
; CHECK-NEXT:    [[SRC_END70:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 8
; CHECK-NEXT:    [[DST_END71:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 8
; CHECK-NEXT:    [[SRC_BACK8:%.*]] = getelementptr inbounds i8, ptr [[SRC_END70]], i64 -8
; CHECK-NEXT:    [[DST_BACK8:%.*]] = getelementptr inbounds i8, ptr [[DST_END71]], i64 -8
; CHECK-NEXT:    [[LOAD_8BYTES:%.*]] = load i64, ptr [[SRC_BACK8]], align 8
; CHECK-NEXT:    store i64 [[LOAD_8BYTES]], ptr [[DST_BACK8]], align 8
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_9]]:
; CHECK-NEXT:    [[SRC_END72:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 9
; CHECK-NEXT:    [[DST_END73:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 9
; CHECK-NEXT:    [[SRC_BACK874:%.*]] = getelementptr inbounds i8, ptr [[SRC_END72]], i64 -8
; CHECK-NEXT:    [[DST_BACK875:%.*]] = getelementptr inbounds i8, ptr [[DST_END73]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 0
; CHECK-NEXT:    [[LOAD_8B:%.*]] = load i8, ptr [[SRC_BACK8_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B]], ptr [[DST_BACK8_B]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B76:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B77:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 1
; CHECK-NEXT:    [[LOAD_8B78:%.*]] = load i8, ptr [[SRC_BACK8_B76]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B78]], ptr [[DST_BACK8_B77]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B79:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B80:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 2
; CHECK-NEXT:    [[LOAD_8B81:%.*]] = load i8, ptr [[SRC_BACK8_B79]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B81]], ptr [[DST_BACK8_B80]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B82:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B83:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 3
; CHECK-NEXT:    [[LOAD_8B84:%.*]] = load i8, ptr [[SRC_BACK8_B82]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B84]], ptr [[DST_BACK8_B83]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B85:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B86:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 4
; CHECK-NEXT:    [[LOAD_8B87:%.*]] = load i8, ptr [[SRC_BACK8_B85]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B87]], ptr [[DST_BACK8_B86]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B88:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B89:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 5
; CHECK-NEXT:    [[LOAD_8B90:%.*]] = load i8, ptr [[SRC_BACK8_B88]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B90]], ptr [[DST_BACK8_B89]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B91:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B92:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 6
; CHECK-NEXT:    [[LOAD_8B93:%.*]] = load i8, ptr [[SRC_BACK8_B91]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B93]], ptr [[DST_BACK8_B92]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B94:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B95:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 7
; CHECK-NEXT:    [[LOAD_8B96:%.*]] = load i8, ptr [[SRC_BACK8_B94]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B96]], ptr [[DST_BACK8_B95]], align 1
; CHECK-NEXT:    [[SRC_BACK197:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 -1
; CHECK-NEXT:    [[DST_BACK198:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE99:%.*]] = load i8, ptr [[SRC_BACK197]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE99]], ptr [[DST_BACK198]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_10]]:
; CHECK-NEXT:    [[SRC_END100:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 10
; CHECK-NEXT:    [[DST_END101:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 10
; CHECK-NEXT:    [[SRC_BACK8102:%.*]] = getelementptr inbounds i8, ptr [[SRC_END100]], i64 -8
; CHECK-NEXT:    [[DST_BACK8103:%.*]] = getelementptr inbounds i8, ptr [[DST_END101]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 0
; CHECK-NEXT:    [[LOAD_2H:%.*]] = load i16, ptr [[SRC_BACK8_H]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H]], ptr [[DST_BACK8_H]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H104:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H105:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 2
; CHECK-NEXT:    [[LOAD_2H106:%.*]] = load i16, ptr [[SRC_BACK8_H104]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H106]], ptr [[DST_BACK8_H105]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H107:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H108:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 4
; CHECK-NEXT:    [[LOAD_2H109:%.*]] = load i16, ptr [[SRC_BACK8_H107]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H109]], ptr [[DST_BACK8_H108]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H110:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H111:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 6
; CHECK-NEXT:    [[LOAD_2H112:%.*]] = load i16, ptr [[SRC_BACK8_H110]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H112]], ptr [[DST_BACK8_H111]], align 2
; CHECK-NEXT:    [[SRC_BACK2113:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 -2
; CHECK-NEXT:    [[DST_BACK2114:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES115:%.*]] = load i16, ptr [[SRC_BACK2113]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES115]], ptr [[DST_BACK2114]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_11]]:
; CHECK-NEXT:    [[SRC_END116:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 11
; CHECK-NEXT:    [[DST_END117:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 11
; CHECK-NEXT:    [[SRC_BACK8118:%.*]] = getelementptr inbounds i8, ptr [[SRC_END116]], i64 -8
; CHECK-NEXT:    [[DST_BACK8119:%.*]] = getelementptr inbounds i8, ptr [[DST_END117]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B120:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B121:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 0
; CHECK-NEXT:    [[LOAD_8B122:%.*]] = load i8, ptr [[SRC_BACK8_B120]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B122]], ptr [[DST_BACK8_B121]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B123:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B124:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 1
; CHECK-NEXT:    [[LOAD_8B125:%.*]] = load i8, ptr [[SRC_BACK8_B123]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B125]], ptr [[DST_BACK8_B124]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B126:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B127:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 2
; CHECK-NEXT:    [[LOAD_8B128:%.*]] = load i8, ptr [[SRC_BACK8_B126]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B128]], ptr [[DST_BACK8_B127]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B129:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B130:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 3
; CHECK-NEXT:    [[LOAD_8B131:%.*]] = load i8, ptr [[SRC_BACK8_B129]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B131]], ptr [[DST_BACK8_B130]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B132:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B133:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 4
; CHECK-NEXT:    [[LOAD_8B134:%.*]] = load i8, ptr [[SRC_BACK8_B132]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B134]], ptr [[DST_BACK8_B133]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B135:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B136:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 5
; CHECK-NEXT:    [[LOAD_8B137:%.*]] = load i8, ptr [[SRC_BACK8_B135]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B137]], ptr [[DST_BACK8_B136]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B138:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B139:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 6
; CHECK-NEXT:    [[LOAD_8B140:%.*]] = load i8, ptr [[SRC_BACK8_B138]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B140]], ptr [[DST_BACK8_B139]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B141:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B142:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 7
; CHECK-NEXT:    [[LOAD_8B143:%.*]] = load i8, ptr [[SRC_BACK8_B141]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B143]], ptr [[DST_BACK8_B142]], align 1
; CHECK-NEXT:    [[SRC_BACK2144:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 -2
; CHECK-NEXT:    [[DST_BACK2145:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B146:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B147:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 0
; CHECK-NEXT:    [[LOAD_2B148:%.*]] = load i8, ptr [[SRC_BACK2_B146]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B148]], ptr [[DST_BACK2_B147]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B149:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B150:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 1
; CHECK-NEXT:    [[LOAD_2B151:%.*]] = load i8, ptr [[SRC_BACK2_B149]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B151]], ptr [[DST_BACK2_B150]], align 1
; CHECK-NEXT:    [[SRC_BACK1152:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 -1
; CHECK-NEXT:    [[DST_BACK1153:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE154:%.*]] = load i8, ptr [[SRC_BACK1152]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE154]], ptr [[DST_BACK1153]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_12]]:
; CHECK-NEXT:    [[SRC_END155:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 12
; CHECK-NEXT:    [[DST_END156:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 12
; CHECK-NEXT:    [[SRC_BACK8157:%.*]] = getelementptr inbounds i8, ptr [[SRC_END155]], i64 -8
; CHECK-NEXT:    [[DST_BACK8158:%.*]] = getelementptr inbounds i8, ptr [[DST_END156]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_W:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 0
; CHECK-NEXT:    [[DST_BACK8_W:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 0
; CHECK-NEXT:    [[LOAD_4W:%.*]] = load i32, ptr [[SRC_BACK8_W]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W]], ptr [[DST_BACK8_W]], align 4
; CHECK-NEXT:    [[SRC_BACK8_W159:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 4
; CHECK-NEXT:    [[DST_BACK8_W160:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 4
; CHECK-NEXT:    [[LOAD_4W161:%.*]] = load i32, ptr [[SRC_BACK8_W159]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W161]], ptr [[DST_BACK8_W160]], align 4
; CHECK-NEXT:    [[SRC_BACK4162:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 -4
; CHECK-NEXT:    [[DST_BACK4163:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES164:%.*]] = load i32, ptr [[SRC_BACK4162]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES164]], ptr [[DST_BACK4163]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_13]]:
; CHECK-NEXT:    [[SRC_END165:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 13
; CHECK-NEXT:    [[DST_END166:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 13
; CHECK-NEXT:    [[SRC_BACK8167:%.*]] = getelementptr inbounds i8, ptr [[SRC_END165]], i64 -8
; CHECK-NEXT:    [[DST_BACK8168:%.*]] = getelementptr inbounds i8, ptr [[DST_END166]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B169:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B170:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 0
; CHECK-NEXT:    [[LOAD_8B171:%.*]] = load i8, ptr [[SRC_BACK8_B169]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B171]], ptr [[DST_BACK8_B170]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B172:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B173:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 1
; CHECK-NEXT:    [[LOAD_8B174:%.*]] = load i8, ptr [[SRC_BACK8_B172]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B174]], ptr [[DST_BACK8_B173]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B175:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B176:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 2
; CHECK-NEXT:    [[LOAD_8B177:%.*]] = load i8, ptr [[SRC_BACK8_B175]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B177]], ptr [[DST_BACK8_B176]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B178:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B179:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 3
; CHECK-NEXT:    [[LOAD_8B180:%.*]] = load i8, ptr [[SRC_BACK8_B178]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B180]], ptr [[DST_BACK8_B179]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B181:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B182:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 4
; CHECK-NEXT:    [[LOAD_8B183:%.*]] = load i8, ptr [[SRC_BACK8_B181]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B183]], ptr [[DST_BACK8_B182]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B184:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B185:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 5
; CHECK-NEXT:    [[LOAD_8B186:%.*]] = load i8, ptr [[SRC_BACK8_B184]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B186]], ptr [[DST_BACK8_B185]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B187:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B188:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 6
; CHECK-NEXT:    [[LOAD_8B189:%.*]] = load i8, ptr [[SRC_BACK8_B187]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B189]], ptr [[DST_BACK8_B188]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B190:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B191:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 7
; CHECK-NEXT:    [[LOAD_8B192:%.*]] = load i8, ptr [[SRC_BACK8_B190]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B192]], ptr [[DST_BACK8_B191]], align 1
; CHECK-NEXT:    [[SRC_BACK4193:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 -4
; CHECK-NEXT:    [[DST_BACK4194:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B195:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B196:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 0
; CHECK-NEXT:    [[LOAD_4B197:%.*]] = load i8, ptr [[SRC_BACK4_B195]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B197]], ptr [[DST_BACK4_B196]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B198:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B199:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 1
; CHECK-NEXT:    [[LOAD_4B200:%.*]] = load i8, ptr [[SRC_BACK4_B198]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B200]], ptr [[DST_BACK4_B199]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B201:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B202:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 2
; CHECK-NEXT:    [[LOAD_4B203:%.*]] = load i8, ptr [[SRC_BACK4_B201]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B203]], ptr [[DST_BACK4_B202]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B204:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B205:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 3
; CHECK-NEXT:    [[LOAD_4B206:%.*]] = load i8, ptr [[SRC_BACK4_B204]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B206]], ptr [[DST_BACK4_B205]], align 1
; CHECK-NEXT:    [[SRC_BACK1207:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 -1
; CHECK-NEXT:    [[DST_BACK1208:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE209:%.*]] = load i8, ptr [[SRC_BACK1207]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE209]], ptr [[DST_BACK1208]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_14]]:
; CHECK-NEXT:    [[SRC_END210:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 14
; CHECK-NEXT:    [[DST_END211:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 14
; CHECK-NEXT:    [[SRC_BACK8212:%.*]] = getelementptr inbounds i8, ptr [[SRC_END210]], i64 -8
; CHECK-NEXT:    [[DST_BACK8213:%.*]] = getelementptr inbounds i8, ptr [[DST_END211]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H214:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H215:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 0
; CHECK-NEXT:    [[LOAD_2H216:%.*]] = load i16, ptr [[SRC_BACK8_H214]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H216]], ptr [[DST_BACK8_H215]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H217:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H218:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 2
; CHECK-NEXT:    [[LOAD_2H219:%.*]] = load i16, ptr [[SRC_BACK8_H217]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H219]], ptr [[DST_BACK8_H218]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H220:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H221:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 4
; CHECK-NEXT:    [[LOAD_2H222:%.*]] = load i16, ptr [[SRC_BACK8_H220]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H222]], ptr [[DST_BACK8_H221]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H223:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H224:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 6
; CHECK-NEXT:    [[LOAD_2H225:%.*]] = load i16, ptr [[SRC_BACK8_H223]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H225]], ptr [[DST_BACK8_H224]], align 2
; CHECK-NEXT:    [[SRC_BACK4226:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 -4
; CHECK-NEXT:    [[DST_BACK4227:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H228:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H229:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 0
; CHECK-NEXT:    [[LOAD_2H4230:%.*]] = load i16, ptr [[SRC_BACK4_H228]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4230]], ptr [[DST_BACK4_H229]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H231:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H232:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 2
; CHECK-NEXT:    [[LOAD_2H4233:%.*]] = load i16, ptr [[SRC_BACK4_H231]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4233]], ptr [[DST_BACK4_H232]], align 2
; CHECK-NEXT:    [[SRC_BACK2234:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 -2
; CHECK-NEXT:    [[DST_BACK2235:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES236:%.*]] = load i16, ptr [[SRC_BACK2234]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES236]], ptr [[DST_BACK2235]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_15]]:
; CHECK-NEXT:    [[SRC_END237:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 15
; CHECK-NEXT:    [[DST_END238:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 15
; CHECK-NEXT:    [[SRC_BACK8239:%.*]] = getelementptr inbounds i8, ptr [[SRC_END237]], i64 -8
; CHECK-NEXT:    [[DST_BACK8240:%.*]] = getelementptr inbounds i8, ptr [[DST_END238]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B241:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B242:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 0
; CHECK-NEXT:    [[LOAD_8B243:%.*]] = load i8, ptr [[SRC_BACK8_B241]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B243]], ptr [[DST_BACK8_B242]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B244:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B245:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 1
; CHECK-NEXT:    [[LOAD_8B246:%.*]] = load i8, ptr [[SRC_BACK8_B244]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B246]], ptr [[DST_BACK8_B245]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B247:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B248:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 2
; CHECK-NEXT:    [[LOAD_8B249:%.*]] = load i8, ptr [[SRC_BACK8_B247]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B249]], ptr [[DST_BACK8_B248]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B250:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B251:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 3
; CHECK-NEXT:    [[LOAD_8B252:%.*]] = load i8, ptr [[SRC_BACK8_B250]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B252]], ptr [[DST_BACK8_B251]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B253:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B254:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 4
; CHECK-NEXT:    [[LOAD_8B255:%.*]] = load i8, ptr [[SRC_BACK8_B253]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B255]], ptr [[DST_BACK8_B254]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B256:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B257:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 5
; CHECK-NEXT:    [[LOAD_8B258:%.*]] = load i8, ptr [[SRC_BACK8_B256]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B258]], ptr [[DST_BACK8_B257]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B259:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B260:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 6
; CHECK-NEXT:    [[LOAD_8B261:%.*]] = load i8, ptr [[SRC_BACK8_B259]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B261]], ptr [[DST_BACK8_B260]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B262:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B263:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 7
; CHECK-NEXT:    [[LOAD_8B264:%.*]] = load i8, ptr [[SRC_BACK8_B262]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B264]], ptr [[DST_BACK8_B263]], align 1
; CHECK-NEXT:    [[SRC_BACK4265:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 -4
; CHECK-NEXT:    [[DST_BACK4266:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B267:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B268:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 0
; CHECK-NEXT:    [[LOAD_4B269:%.*]] = load i8, ptr [[SRC_BACK4_B267]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B269]], ptr [[DST_BACK4_B268]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B270:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B271:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 1
; CHECK-NEXT:    [[LOAD_4B272:%.*]] = load i8, ptr [[SRC_BACK4_B270]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B272]], ptr [[DST_BACK4_B271]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B273:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B274:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 2
; CHECK-NEXT:    [[LOAD_4B275:%.*]] = load i8, ptr [[SRC_BACK4_B273]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B275]], ptr [[DST_BACK4_B274]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B276:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B277:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 3
; CHECK-NEXT:    [[LOAD_4B278:%.*]] = load i8, ptr [[SRC_BACK4_B276]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B278]], ptr [[DST_BACK4_B277]], align 1
; CHECK-NEXT:    [[SRC_BACK2279:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 -2
; CHECK-NEXT:    [[DST_BACK2280:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B281:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B282:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 0
; CHECK-NEXT:    [[LOAD_2B283:%.*]] = load i8, ptr [[SRC_BACK2_B281]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B283]], ptr [[DST_BACK2_B282]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B284:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B285:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 1
; CHECK-NEXT:    [[LOAD_2B286:%.*]] = load i8, ptr [[SRC_BACK2_B284]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B286]], ptr [[DST_BACK2_B285]], align 1
; CHECK-NEXT:    [[SRC_BACK1287:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 -1
; CHECK-NEXT:    [[DST_BACK1288:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE289:%.*]] = load i8, ptr [[SRC_BACK1287]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE289]], ptr [[DST_BACK1288]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SIMD_LOOP]]:
; CHECK-NEXT:    [[BLOCK_COUNTER:%.*]] = phi i32 [ [[BLOCKS16]], %[[MEDIUM_BLOCKS16]] ], [ [[NEW_COUNTER:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[CURRENT_SRC_ADDR:%.*]] = phi ptr [ [[INITIAL_SRC_ADDR]], %[[MEDIUM_BLOCKS16]] ], [ [[VLDL64IP_M_NEXTPTR:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[CURRENT_DST_ADDR:%.*]] = phi ptr [ [[INITIAL_DST_ADDR]], %[[MEDIUM_BLOCKS16]] ], [ [[VST128IP_M:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[VLDH64IP_M:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[CURRENT_SRC_ADDR]], i32 -8) #[[ATTR4:[0-9]+]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M]], 1
; CHECK-NEXT:    [[VLDL64IP_M:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M]], 1
; CHECK-NEXT:    [[TMP6:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC]], <8 x i8> [[VLDH64IP_M_VEC]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP6]], ptr [[CURRENT_DST_ADDR]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[NEW_COUNTER]] = sub i32 [[BLOCK_COUNTER]], 1
; CHECK-NEXT:    [[CONTINUE:%.*]] = icmp ne i32 [[NEW_COUNTER]], 0
; CHECK-NEXT:    br i1 [[CONTINUE]], label %[[SIMD_LOOP]], label %[[BACKWARD_EXIT]]
; CHECK:       [[STEP1_REMAINDER]]:
; CHECK-NEXT:    [[SRC_END292:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[SIZE]]
; CHECK-NEXT:    [[DST_END293:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[SIZE]]
; CHECK-NEXT:    [[TMP7:%.*]] = sub i32 0, [[REMAINDER]]
; CHECK-NEXT:    [[REMAINDER_SRC294:%.*]] = getelementptr inbounds i8, ptr [[SRC_END292]], i32 [[TMP7]]
; CHECK-NEXT:    [[TMP8:%.*]] = sub i32 0, [[REMAINDER]]
; CHECK-NEXT:    [[REMAINDER_DST295:%.*]] = getelementptr inbounds i8, ptr [[DST_END293]], i32 [[TMP8]]
; CHECK-NEXT:    switch i32 [[REMAINDER]], label %[[SMALL_BACK_DEFAULT297:.*]] [
; CHECK-NEXT:      i32 0, label %[[SMALL_BACK_CASE_0298:.*]]
; CHECK-NEXT:      i32 1, label %[[SMALL_BACK_CASE_1299:.*]]
; CHECK-NEXT:      i32 2, label %[[SMALL_BACK_CASE_2300:.*]]
; CHECK-NEXT:      i32 3, label %[[SMALL_BACK_CASE_3301:.*]]
; CHECK-NEXT:      i32 4, label %[[SMALL_BACK_CASE_4302:.*]]
; CHECK-NEXT:      i32 5, label %[[SMALL_BACK_CASE_5303:.*]]
; CHECK-NEXT:      i32 6, label %[[SMALL_BACK_CASE_6304:.*]]
; CHECK-NEXT:      i32 7, label %[[SMALL_BACK_CASE_7305:.*]]
; CHECK-NEXT:      i32 8, label %[[SMALL_BACK_CASE_8306:.*]]
; CHECK-NEXT:      i32 9, label %[[SMALL_BACK_CASE_9307:.*]]
; CHECK-NEXT:      i32 10, label %[[SMALL_BACK_CASE_10308:.*]]
; CHECK-NEXT:      i32 11, label %[[SMALL_BACK_CASE_11309:.*]]
; CHECK-NEXT:      i32 12, label %[[SMALL_BACK_CASE_12310:.*]]
; CHECK-NEXT:      i32 13, label %[[SMALL_BACK_CASE_13311:.*]]
; CHECK-NEXT:      i32 14, label %[[SMALL_BACK_CASE_14312:.*]]
; CHECK-NEXT:      i32 15, label %[[SMALL_BACK_CASE_15313:.*]]
; CHECK-NEXT:    ]
; CHECK:       [[STEP2_BLOCKS16]]:
; CHECK-NEXT:    [[HAS_BLOCKS16633:%.*]] = icmp ne i32 [[BLOCKS16290]], 0
; CHECK-NEXT:    br i1 [[HAS_BLOCKS16633]], label %[[PROCESS_BLOCKS16:.*]], label %[[STEP3_BLOCKS128:.*]]
; CHECK:       [[STEP3_BLOCKS128]]:
; CHECK-NEXT:    [[HAS_BLOCKS128:%.*]] = icmp ne i32 [[BLOCKS128]], 0
; CHECK-NEXT:    br i1 [[HAS_BLOCKS128]], label %[[PROCESS_BLOCKS128:.*]], label %[[LARGE_EXIT:.*]]
; CHECK:       [[LARGE_EXIT]]:
; CHECK-NEXT:    br label %[[BACKWARD_EXIT]]
; CHECK:       [[SMALL_BACK_EXIT296:.*]]:
; CHECK-NEXT:    br label %[[STEP2_BLOCKS16]]
; CHECK:       [[SMALL_BACK_DEFAULT297]]:
; CHECK-NEXT:    unreachable
; CHECK:       [[SMALL_BACK_CASE_0298]]:
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_1299]]:
; CHECK-NEXT:    [[SRC_END314:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 1
; CHECK-NEXT:    [[DST_END315:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 1
; CHECK-NEXT:    [[SRC_BACK1316:%.*]] = getelementptr inbounds i8, ptr [[SRC_END314]], i64 -1
; CHECK-NEXT:    [[DST_BACK1317:%.*]] = getelementptr inbounds i8, ptr [[DST_END315]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE318:%.*]] = load i8, ptr [[SRC_BACK1316]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE318]], ptr [[DST_BACK1317]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_2300]]:
; CHECK-NEXT:    [[SRC_END319:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 2
; CHECK-NEXT:    [[DST_END320:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 2
; CHECK-NEXT:    [[SRC_BACK2321:%.*]] = getelementptr inbounds i8, ptr [[SRC_END319]], i64 -2
; CHECK-NEXT:    [[DST_BACK2322:%.*]] = getelementptr inbounds i8, ptr [[DST_END320]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES323:%.*]] = load i16, ptr [[SRC_BACK2321]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES323]], ptr [[DST_BACK2322]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_3301]]:
; CHECK-NEXT:    [[SRC_END324:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 3
; CHECK-NEXT:    [[DST_END325:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 3
; CHECK-NEXT:    [[SRC_BACK2326:%.*]] = getelementptr inbounds i8, ptr [[SRC_END324]], i64 -2
; CHECK-NEXT:    [[DST_BACK2327:%.*]] = getelementptr inbounds i8, ptr [[DST_END325]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B328:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B329:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 0
; CHECK-NEXT:    [[LOAD_2B330:%.*]] = load i8, ptr [[SRC_BACK2_B328]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B330]], ptr [[DST_BACK2_B329]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B331:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B332:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 1
; CHECK-NEXT:    [[LOAD_2B333:%.*]] = load i8, ptr [[SRC_BACK2_B331]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B333]], ptr [[DST_BACK2_B332]], align 1
; CHECK-NEXT:    [[SRC_BACK1334:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 -1
; CHECK-NEXT:    [[DST_BACK1335:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE336:%.*]] = load i8, ptr [[SRC_BACK1334]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE336]], ptr [[DST_BACK1335]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_4302]]:
; CHECK-NEXT:    [[SRC_END337:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 4
; CHECK-NEXT:    [[DST_END338:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 4
; CHECK-NEXT:    [[SRC_BACK4339:%.*]] = getelementptr inbounds i8, ptr [[SRC_END337]], i64 -4
; CHECK-NEXT:    [[DST_BACK4340:%.*]] = getelementptr inbounds i8, ptr [[DST_END338]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES341:%.*]] = load i32, ptr [[SRC_BACK4339]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES341]], ptr [[DST_BACK4340]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_5303]]:
; CHECK-NEXT:    [[SRC_END342:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 5
; CHECK-NEXT:    [[DST_END343:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 5
; CHECK-NEXT:    [[SRC_BACK4344:%.*]] = getelementptr inbounds i8, ptr [[SRC_END342]], i64 -4
; CHECK-NEXT:    [[DST_BACK4345:%.*]] = getelementptr inbounds i8, ptr [[DST_END343]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B346:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B347:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 0
; CHECK-NEXT:    [[LOAD_4B348:%.*]] = load i8, ptr [[SRC_BACK4_B346]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B348]], ptr [[DST_BACK4_B347]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B349:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B350:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 1
; CHECK-NEXT:    [[LOAD_4B351:%.*]] = load i8, ptr [[SRC_BACK4_B349]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B351]], ptr [[DST_BACK4_B350]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B352:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B353:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 2
; CHECK-NEXT:    [[LOAD_4B354:%.*]] = load i8, ptr [[SRC_BACK4_B352]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B354]], ptr [[DST_BACK4_B353]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B355:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B356:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 3
; CHECK-NEXT:    [[LOAD_4B357:%.*]] = load i8, ptr [[SRC_BACK4_B355]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B357]], ptr [[DST_BACK4_B356]], align 1
; CHECK-NEXT:    [[SRC_BACK1358:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 -1
; CHECK-NEXT:    [[DST_BACK1359:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE360:%.*]] = load i8, ptr [[SRC_BACK1358]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE360]], ptr [[DST_BACK1359]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_6304]]:
; CHECK-NEXT:    [[SRC_END361:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 6
; CHECK-NEXT:    [[DST_END362:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 6
; CHECK-NEXT:    [[SRC_BACK4363:%.*]] = getelementptr inbounds i8, ptr [[SRC_END361]], i64 -4
; CHECK-NEXT:    [[DST_BACK4364:%.*]] = getelementptr inbounds i8, ptr [[DST_END362]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H365:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H366:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 0
; CHECK-NEXT:    [[LOAD_2H4367:%.*]] = load i16, ptr [[SRC_BACK4_H365]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4367]], ptr [[DST_BACK4_H366]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H368:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H369:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 2
; CHECK-NEXT:    [[LOAD_2H4370:%.*]] = load i16, ptr [[SRC_BACK4_H368]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4370]], ptr [[DST_BACK4_H369]], align 2
; CHECK-NEXT:    [[SRC_BACK2371:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 -2
; CHECK-NEXT:    [[DST_BACK2372:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES373:%.*]] = load i16, ptr [[SRC_BACK2371]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES373]], ptr [[DST_BACK2372]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_7305]]:
; CHECK-NEXT:    [[SRC_END374:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 7
; CHECK-NEXT:    [[DST_END375:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 7
; CHECK-NEXT:    [[SRC_BACK4376:%.*]] = getelementptr inbounds i8, ptr [[SRC_END374]], i64 -4
; CHECK-NEXT:    [[DST_BACK4377:%.*]] = getelementptr inbounds i8, ptr [[DST_END375]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B378:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B379:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 0
; CHECK-NEXT:    [[LOAD_4B380:%.*]] = load i8, ptr [[SRC_BACK4_B378]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B380]], ptr [[DST_BACK4_B379]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B381:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B382:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 1
; CHECK-NEXT:    [[LOAD_4B383:%.*]] = load i8, ptr [[SRC_BACK4_B381]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B383]], ptr [[DST_BACK4_B382]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B384:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B385:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 2
; CHECK-NEXT:    [[LOAD_4B386:%.*]] = load i8, ptr [[SRC_BACK4_B384]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B386]], ptr [[DST_BACK4_B385]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B387:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B388:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 3
; CHECK-NEXT:    [[LOAD_4B389:%.*]] = load i8, ptr [[SRC_BACK4_B387]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B389]], ptr [[DST_BACK4_B388]], align 1
; CHECK-NEXT:    [[SRC_BACK2390:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 -2
; CHECK-NEXT:    [[DST_BACK2391:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B392:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B393:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 0
; CHECK-NEXT:    [[LOAD_2B394:%.*]] = load i8, ptr [[SRC_BACK2_B392]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B394]], ptr [[DST_BACK2_B393]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B395:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B396:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 1
; CHECK-NEXT:    [[LOAD_2B397:%.*]] = load i8, ptr [[SRC_BACK2_B395]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B397]], ptr [[DST_BACK2_B396]], align 1
; CHECK-NEXT:    [[SRC_BACK1398:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 -1
; CHECK-NEXT:    [[DST_BACK1399:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE400:%.*]] = load i8, ptr [[SRC_BACK1398]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE400]], ptr [[DST_BACK1399]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_8306]]:
; CHECK-NEXT:    [[SRC_END401:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 8
; CHECK-NEXT:    [[DST_END402:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 8
; CHECK-NEXT:    [[SRC_BACK8403:%.*]] = getelementptr inbounds i8, ptr [[SRC_END401]], i64 -8
; CHECK-NEXT:    [[DST_BACK8404:%.*]] = getelementptr inbounds i8, ptr [[DST_END402]], i64 -8
; CHECK-NEXT:    [[LOAD_8BYTES405:%.*]] = load i64, ptr [[SRC_BACK8403]], align 8
; CHECK-NEXT:    store i64 [[LOAD_8BYTES405]], ptr [[DST_BACK8404]], align 8
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_9307]]:
; CHECK-NEXT:    [[SRC_END406:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 9
; CHECK-NEXT:    [[DST_END407:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 9
; CHECK-NEXT:    [[SRC_BACK8408:%.*]] = getelementptr inbounds i8, ptr [[SRC_END406]], i64 -8
; CHECK-NEXT:    [[DST_BACK8409:%.*]] = getelementptr inbounds i8, ptr [[DST_END407]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B410:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B411:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 0
; CHECK-NEXT:    [[LOAD_8B412:%.*]] = load i8, ptr [[SRC_BACK8_B410]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B412]], ptr [[DST_BACK8_B411]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B413:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B414:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 1
; CHECK-NEXT:    [[LOAD_8B415:%.*]] = load i8, ptr [[SRC_BACK8_B413]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B415]], ptr [[DST_BACK8_B414]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B416:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B417:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 2
; CHECK-NEXT:    [[LOAD_8B418:%.*]] = load i8, ptr [[SRC_BACK8_B416]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B418]], ptr [[DST_BACK8_B417]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B419:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B420:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 3
; CHECK-NEXT:    [[LOAD_8B421:%.*]] = load i8, ptr [[SRC_BACK8_B419]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B421]], ptr [[DST_BACK8_B420]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B422:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B423:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 4
; CHECK-NEXT:    [[LOAD_8B424:%.*]] = load i8, ptr [[SRC_BACK8_B422]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B424]], ptr [[DST_BACK8_B423]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B425:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B426:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 5
; CHECK-NEXT:    [[LOAD_8B427:%.*]] = load i8, ptr [[SRC_BACK8_B425]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B427]], ptr [[DST_BACK8_B426]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B428:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B429:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 6
; CHECK-NEXT:    [[LOAD_8B430:%.*]] = load i8, ptr [[SRC_BACK8_B428]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B430]], ptr [[DST_BACK8_B429]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B431:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B432:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 7
; CHECK-NEXT:    [[LOAD_8B433:%.*]] = load i8, ptr [[SRC_BACK8_B431]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B433]], ptr [[DST_BACK8_B432]], align 1
; CHECK-NEXT:    [[SRC_BACK1434:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 -1
; CHECK-NEXT:    [[DST_BACK1435:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE436:%.*]] = load i8, ptr [[SRC_BACK1434]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE436]], ptr [[DST_BACK1435]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_10308]]:
; CHECK-NEXT:    [[SRC_END437:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 10
; CHECK-NEXT:    [[DST_END438:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 10
; CHECK-NEXT:    [[SRC_BACK8439:%.*]] = getelementptr inbounds i8, ptr [[SRC_END437]], i64 -8
; CHECK-NEXT:    [[DST_BACK8440:%.*]] = getelementptr inbounds i8, ptr [[DST_END438]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H441:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H442:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 0
; CHECK-NEXT:    [[LOAD_2H443:%.*]] = load i16, ptr [[SRC_BACK8_H441]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H443]], ptr [[DST_BACK8_H442]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H444:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H445:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 2
; CHECK-NEXT:    [[LOAD_2H446:%.*]] = load i16, ptr [[SRC_BACK8_H444]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H446]], ptr [[DST_BACK8_H445]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H447:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H448:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 4
; CHECK-NEXT:    [[LOAD_2H449:%.*]] = load i16, ptr [[SRC_BACK8_H447]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H449]], ptr [[DST_BACK8_H448]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H450:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H451:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 6
; CHECK-NEXT:    [[LOAD_2H452:%.*]] = load i16, ptr [[SRC_BACK8_H450]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H452]], ptr [[DST_BACK8_H451]], align 2
; CHECK-NEXT:    [[SRC_BACK2453:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 -2
; CHECK-NEXT:    [[DST_BACK2454:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES455:%.*]] = load i16, ptr [[SRC_BACK2453]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES455]], ptr [[DST_BACK2454]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_11309]]:
; CHECK-NEXT:    [[SRC_END456:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 11
; CHECK-NEXT:    [[DST_END457:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 11
; CHECK-NEXT:    [[SRC_BACK8458:%.*]] = getelementptr inbounds i8, ptr [[SRC_END456]], i64 -8
; CHECK-NEXT:    [[DST_BACK8459:%.*]] = getelementptr inbounds i8, ptr [[DST_END457]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B460:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B461:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 0
; CHECK-NEXT:    [[LOAD_8B462:%.*]] = load i8, ptr [[SRC_BACK8_B460]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B462]], ptr [[DST_BACK8_B461]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B463:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B464:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 1
; CHECK-NEXT:    [[LOAD_8B465:%.*]] = load i8, ptr [[SRC_BACK8_B463]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B465]], ptr [[DST_BACK8_B464]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B466:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B467:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 2
; CHECK-NEXT:    [[LOAD_8B468:%.*]] = load i8, ptr [[SRC_BACK8_B466]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B468]], ptr [[DST_BACK8_B467]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B469:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B470:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 3
; CHECK-NEXT:    [[LOAD_8B471:%.*]] = load i8, ptr [[SRC_BACK8_B469]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B471]], ptr [[DST_BACK8_B470]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B472:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B473:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 4
; CHECK-NEXT:    [[LOAD_8B474:%.*]] = load i8, ptr [[SRC_BACK8_B472]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B474]], ptr [[DST_BACK8_B473]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B475:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B476:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 5
; CHECK-NEXT:    [[LOAD_8B477:%.*]] = load i8, ptr [[SRC_BACK8_B475]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B477]], ptr [[DST_BACK8_B476]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B478:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B479:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 6
; CHECK-NEXT:    [[LOAD_8B480:%.*]] = load i8, ptr [[SRC_BACK8_B478]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B480]], ptr [[DST_BACK8_B479]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B481:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B482:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 7
; CHECK-NEXT:    [[LOAD_8B483:%.*]] = load i8, ptr [[SRC_BACK8_B481]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B483]], ptr [[DST_BACK8_B482]], align 1
; CHECK-NEXT:    [[SRC_BACK2484:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 -2
; CHECK-NEXT:    [[DST_BACK2485:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B486:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B487:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 0
; CHECK-NEXT:    [[LOAD_2B488:%.*]] = load i8, ptr [[SRC_BACK2_B486]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B488]], ptr [[DST_BACK2_B487]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B489:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B490:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 1
; CHECK-NEXT:    [[LOAD_2B491:%.*]] = load i8, ptr [[SRC_BACK2_B489]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B491]], ptr [[DST_BACK2_B490]], align 1
; CHECK-NEXT:    [[SRC_BACK1492:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 -1
; CHECK-NEXT:    [[DST_BACK1493:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE494:%.*]] = load i8, ptr [[SRC_BACK1492]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE494]], ptr [[DST_BACK1493]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_12310]]:
; CHECK-NEXT:    [[SRC_END495:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 12
; CHECK-NEXT:    [[DST_END496:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 12
; CHECK-NEXT:    [[SRC_BACK8497:%.*]] = getelementptr inbounds i8, ptr [[SRC_END495]], i64 -8
; CHECK-NEXT:    [[DST_BACK8498:%.*]] = getelementptr inbounds i8, ptr [[DST_END496]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_W499:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 0
; CHECK-NEXT:    [[DST_BACK8_W500:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 0
; CHECK-NEXT:    [[LOAD_4W501:%.*]] = load i32, ptr [[SRC_BACK8_W499]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W501]], ptr [[DST_BACK8_W500]], align 4
; CHECK-NEXT:    [[SRC_BACK8_W502:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 4
; CHECK-NEXT:    [[DST_BACK8_W503:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 4
; CHECK-NEXT:    [[LOAD_4W504:%.*]] = load i32, ptr [[SRC_BACK8_W502]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W504]], ptr [[DST_BACK8_W503]], align 4
; CHECK-NEXT:    [[SRC_BACK4505:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 -4
; CHECK-NEXT:    [[DST_BACK4506:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES507:%.*]] = load i32, ptr [[SRC_BACK4505]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES507]], ptr [[DST_BACK4506]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_13311]]:
; CHECK-NEXT:    [[SRC_END508:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 13
; CHECK-NEXT:    [[DST_END509:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 13
; CHECK-NEXT:    [[SRC_BACK8510:%.*]] = getelementptr inbounds i8, ptr [[SRC_END508]], i64 -8
; CHECK-NEXT:    [[DST_BACK8511:%.*]] = getelementptr inbounds i8, ptr [[DST_END509]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B512:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B513:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 0
; CHECK-NEXT:    [[LOAD_8B514:%.*]] = load i8, ptr [[SRC_BACK8_B512]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B514]], ptr [[DST_BACK8_B513]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B515:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B516:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 1
; CHECK-NEXT:    [[LOAD_8B517:%.*]] = load i8, ptr [[SRC_BACK8_B515]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B517]], ptr [[DST_BACK8_B516]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B518:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B519:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 2
; CHECK-NEXT:    [[LOAD_8B520:%.*]] = load i8, ptr [[SRC_BACK8_B518]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B520]], ptr [[DST_BACK8_B519]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B521:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B522:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 3
; CHECK-NEXT:    [[LOAD_8B523:%.*]] = load i8, ptr [[SRC_BACK8_B521]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B523]], ptr [[DST_BACK8_B522]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B524:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B525:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 4
; CHECK-NEXT:    [[LOAD_8B526:%.*]] = load i8, ptr [[SRC_BACK8_B524]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B526]], ptr [[DST_BACK8_B525]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B527:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B528:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 5
; CHECK-NEXT:    [[LOAD_8B529:%.*]] = load i8, ptr [[SRC_BACK8_B527]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B529]], ptr [[DST_BACK8_B528]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B530:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B531:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 6
; CHECK-NEXT:    [[LOAD_8B532:%.*]] = load i8, ptr [[SRC_BACK8_B530]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B532]], ptr [[DST_BACK8_B531]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B533:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B534:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 7
; CHECK-NEXT:    [[LOAD_8B535:%.*]] = load i8, ptr [[SRC_BACK8_B533]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B535]], ptr [[DST_BACK8_B534]], align 1
; CHECK-NEXT:    [[SRC_BACK4536:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 -4
; CHECK-NEXT:    [[DST_BACK4537:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B538:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B539:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 0
; CHECK-NEXT:    [[LOAD_4B540:%.*]] = load i8, ptr [[SRC_BACK4_B538]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B540]], ptr [[DST_BACK4_B539]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B541:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B542:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 1
; CHECK-NEXT:    [[LOAD_4B543:%.*]] = load i8, ptr [[SRC_BACK4_B541]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B543]], ptr [[DST_BACK4_B542]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B544:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B545:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 2
; CHECK-NEXT:    [[LOAD_4B546:%.*]] = load i8, ptr [[SRC_BACK4_B544]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B546]], ptr [[DST_BACK4_B545]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B547:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B548:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 3
; CHECK-NEXT:    [[LOAD_4B549:%.*]] = load i8, ptr [[SRC_BACK4_B547]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B549]], ptr [[DST_BACK4_B548]], align 1
; CHECK-NEXT:    [[SRC_BACK1550:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 -1
; CHECK-NEXT:    [[DST_BACK1551:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE552:%.*]] = load i8, ptr [[SRC_BACK1550]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE552]], ptr [[DST_BACK1551]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_14312]]:
; CHECK-NEXT:    [[SRC_END553:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 14
; CHECK-NEXT:    [[DST_END554:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 14
; CHECK-NEXT:    [[SRC_BACK8555:%.*]] = getelementptr inbounds i8, ptr [[SRC_END553]], i64 -8
; CHECK-NEXT:    [[DST_BACK8556:%.*]] = getelementptr inbounds i8, ptr [[DST_END554]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H557:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H558:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 0
; CHECK-NEXT:    [[LOAD_2H559:%.*]] = load i16, ptr [[SRC_BACK8_H557]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H559]], ptr [[DST_BACK8_H558]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H560:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H561:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 2
; CHECK-NEXT:    [[LOAD_2H562:%.*]] = load i16, ptr [[SRC_BACK8_H560]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H562]], ptr [[DST_BACK8_H561]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H563:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H564:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 4
; CHECK-NEXT:    [[LOAD_2H565:%.*]] = load i16, ptr [[SRC_BACK8_H563]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H565]], ptr [[DST_BACK8_H564]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H566:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H567:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 6
; CHECK-NEXT:    [[LOAD_2H568:%.*]] = load i16, ptr [[SRC_BACK8_H566]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H568]], ptr [[DST_BACK8_H567]], align 2
; CHECK-NEXT:    [[SRC_BACK4569:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 -4
; CHECK-NEXT:    [[DST_BACK4570:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H571:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H572:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 0
; CHECK-NEXT:    [[LOAD_2H4573:%.*]] = load i16, ptr [[SRC_BACK4_H571]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4573]], ptr [[DST_BACK4_H572]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H574:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H575:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 2
; CHECK-NEXT:    [[LOAD_2H4576:%.*]] = load i16, ptr [[SRC_BACK4_H574]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4576]], ptr [[DST_BACK4_H575]], align 2
; CHECK-NEXT:    [[SRC_BACK2577:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 -2
; CHECK-NEXT:    [[DST_BACK2578:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES579:%.*]] = load i16, ptr [[SRC_BACK2577]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES579]], ptr [[DST_BACK2578]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_15313]]:
; CHECK-NEXT:    [[SRC_END580:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 15
; CHECK-NEXT:    [[DST_END581:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 15
; CHECK-NEXT:    [[SRC_BACK8582:%.*]] = getelementptr inbounds i8, ptr [[SRC_END580]], i64 -8
; CHECK-NEXT:    [[DST_BACK8583:%.*]] = getelementptr inbounds i8, ptr [[DST_END581]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B584:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B585:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 0
; CHECK-NEXT:    [[LOAD_8B586:%.*]] = load i8, ptr [[SRC_BACK8_B584]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B586]], ptr [[DST_BACK8_B585]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B587:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B588:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 1
; CHECK-NEXT:    [[LOAD_8B589:%.*]] = load i8, ptr [[SRC_BACK8_B587]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B589]], ptr [[DST_BACK8_B588]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B590:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B591:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 2
; CHECK-NEXT:    [[LOAD_8B592:%.*]] = load i8, ptr [[SRC_BACK8_B590]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B592]], ptr [[DST_BACK8_B591]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B593:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B594:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 3
; CHECK-NEXT:    [[LOAD_8B595:%.*]] = load i8, ptr [[SRC_BACK8_B593]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B595]], ptr [[DST_BACK8_B594]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B596:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B597:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 4
; CHECK-NEXT:    [[LOAD_8B598:%.*]] = load i8, ptr [[SRC_BACK8_B596]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B598]], ptr [[DST_BACK8_B597]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B599:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B600:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 5
; CHECK-NEXT:    [[LOAD_8B601:%.*]] = load i8, ptr [[SRC_BACK8_B599]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B601]], ptr [[DST_BACK8_B600]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B602:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B603:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 6
; CHECK-NEXT:    [[LOAD_8B604:%.*]] = load i8, ptr [[SRC_BACK8_B602]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B604]], ptr [[DST_BACK8_B603]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B605:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B606:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 7
; CHECK-NEXT:    [[LOAD_8B607:%.*]] = load i8, ptr [[SRC_BACK8_B605]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B607]], ptr [[DST_BACK8_B606]], align 1
; CHECK-NEXT:    [[SRC_BACK4608:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 -4
; CHECK-NEXT:    [[DST_BACK4609:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B610:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B611:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 0
; CHECK-NEXT:    [[LOAD_4B612:%.*]] = load i8, ptr [[SRC_BACK4_B610]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B612]], ptr [[DST_BACK4_B611]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B613:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B614:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 1
; CHECK-NEXT:    [[LOAD_4B615:%.*]] = load i8, ptr [[SRC_BACK4_B613]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B615]], ptr [[DST_BACK4_B614]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B616:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B617:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 2
; CHECK-NEXT:    [[LOAD_4B618:%.*]] = load i8, ptr [[SRC_BACK4_B616]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B618]], ptr [[DST_BACK4_B617]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B619:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B620:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 3
; CHECK-NEXT:    [[LOAD_4B621:%.*]] = load i8, ptr [[SRC_BACK4_B619]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B621]], ptr [[DST_BACK4_B620]], align 1
; CHECK-NEXT:    [[SRC_BACK2622:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 -2
; CHECK-NEXT:    [[DST_BACK2623:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B624:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B625:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 0
; CHECK-NEXT:    [[LOAD_2B626:%.*]] = load i8, ptr [[SRC_BACK2_B624]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B626]], ptr [[DST_BACK2_B625]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B627:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B628:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 1
; CHECK-NEXT:    [[LOAD_2B629:%.*]] = load i8, ptr [[SRC_BACK2_B627]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B629]], ptr [[DST_BACK2_B628]], align 1
; CHECK-NEXT:    [[SRC_BACK1630:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 -1
; CHECK-NEXT:    [[DST_BACK1631:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE632:%.*]] = load i8, ptr [[SRC_BACK1630]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE632]], ptr [[DST_BACK1631]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[PROCESS_BLOCKS16]]:
; CHECK-NEXT:    [[BLOCKS16_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS16290]], 16
; CHECK-NEXT:    [[SIZE_MINUS_REMAINDER:%.*]] = sub i32 [[SIZE]], [[REMAINDER]]
; CHECK-NEXT:    [[BLOCKS16_REGION_START:%.*]] = sub i32 [[SIZE_MINUS_REMAINDER]], [[BLOCKS16_TOTAL_SIZE]]
; CHECK-NEXT:    br label %[[BLOCKS16_HEADER:.*]]
; CHECK:       [[BLOCKS16_HEADER]]:
; CHECK-NEXT:    [[CURRENT_BLOCKS16:%.*]] = phi i32 [ [[BLOCKS16290]], %[[PROCESS_BLOCKS16]] ], [ [[NEW_BLOCKS16:%.*]], %[[BLOCKS16_BODY:.*]] ]
; CHECK-NEXT:    [[HAS_MORE_BLOCKS16:%.*]] = icmp ne i32 [[CURRENT_BLOCKS16]], 0
; CHECK-NEXT:    br i1 [[HAS_MORE_BLOCKS16]], label %[[BLOCKS16_BODY]], label %[[BLOCKS16_EXIT:.*]]
; CHECK:       [[BLOCKS16_BODY]]:
; CHECK-NEXT:    [[BLOCK_INDEX:%.*]] = sub i32 [[CURRENT_BLOCKS16]], 1
; CHECK-NEXT:    [[BLOCK_OFFSET:%.*]] = mul i32 [[BLOCK_INDEX]], 16
; CHECK-NEXT:    [[CURRENT_BLOCK_START:%.*]] = add i32 [[BLOCKS16_REGION_START]], [[BLOCK_OFFSET]]
; CHECK-NEXT:    [[CURRENT_SRC_OFFSET:%.*]] = add i32 [[CURRENT_BLOCK_START]], 8
; CHECK-NEXT:    [[CURRENT_DST_OFFSET:%.*]] = add i32 [[CURRENT_BLOCK_START]], 0
; CHECK-NEXT:    [[CURRENT_SRC:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[CURRENT_SRC_OFFSET]]
; CHECK-NEXT:    [[CURRENT_DST:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[CURRENT_DST_OFFSET]]
; CHECK-NEXT:    [[VLDH64IP_M634:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[CURRENT_SRC]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC635:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M634]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR636:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M634]], 1
; CHECK-NEXT:    [[VLDL64IP_M637:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR636]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC638:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M637]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR639:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M637]], 1
; CHECK-NEXT:    [[TMP9:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC638]], <8 x i8> [[VLDH64IP_M_VEC635]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M640:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP9]], ptr [[CURRENT_DST]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[NEW_BLOCKS16]] = sub i32 [[CURRENT_BLOCKS16]], 1
; CHECK-NEXT:    br label %[[BLOCKS16_HEADER]]
; CHECK:       [[BLOCKS16_EXIT]]:
; CHECK-NEXT:    br label %[[STEP3_BLOCKS128]]
; CHECK:       [[PROCESS_BLOCKS128]]:
; CHECK-NEXT:    [[BLOCKS16_TOTAL_SIZE641:%.*]] = mul i32 [[BLOCKS16290]], 16
; CHECK-NEXT:    [[BLOCKS128_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS128]], 128
; CHECK-NEXT:    [[SIZE_MINUS_REMAINDER642:%.*]] = sub i32 [[SIZE]], [[REMAINDER]]
; CHECK-NEXT:    [[MINUS_BLOCKS16:%.*]] = sub i32 [[SIZE_MINUS_REMAINDER642]], [[BLOCKS16_TOTAL_SIZE641]]
; CHECK-NEXT:    [[BLOCKS128_REGION_START:%.*]] = sub i32 [[MINUS_BLOCKS16]], [[BLOCKS128_TOTAL_SIZE]]
; CHECK-NEXT:    br label %[[BLOCKS128_HEADER:.*]]
; CHECK:       [[BLOCKS128_HEADER]]:
; CHECK-NEXT:    [[CURRENT_BLOCKS128:%.*]] = phi i32 [ [[BLOCKS128]], %[[PROCESS_BLOCKS128]] ], [ [[NEW_BLOCKS128:%.*]], %[[BLOCKS128_BODY:.*]] ]
; CHECK-NEXT:    [[HAS_MORE_BLOCKS128:%.*]] = icmp ne i32 [[CURRENT_BLOCKS128]], 0
; CHECK-NEXT:    br i1 [[HAS_MORE_BLOCKS128]], label %[[BLOCKS128_BODY]], label %[[BLOCKS128_EXIT:.*]]
; CHECK:       [[BLOCKS128_BODY]]:
; CHECK-NEXT:    [[BLOCK_INDEX643:%.*]] = sub i32 [[CURRENT_BLOCKS128]], 1
; CHECK-NEXT:    [[BLOCK_OFFSET644:%.*]] = mul i32 [[BLOCK_INDEX643]], 128
; CHECK-NEXT:    [[CURRENT_BLOCK_START645:%.*]] = add i32 [[BLOCKS128_REGION_START]], [[BLOCK_OFFSET644]]
; CHECK-NEXT:    [[CURRENT_BLOCK_SRC_END8:%.*]] = add i32 [[CURRENT_BLOCK_START645]], 120
; CHECK-NEXT:    [[CURRENT_BLOCK_DST_END16:%.*]] = add i32 [[CURRENT_BLOCK_START645]], 112
; CHECK-NEXT:    [[BLOCK128_SRC_END:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[CURRENT_BLOCK_SRC_END8]]
; CHECK-NEXT:    [[BLOCK128_DST_END:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[CURRENT_BLOCK_DST_END16]]
; CHECK-NEXT:    [[VLDH64IP_M646:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[BLOCK128_SRC_END]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC647:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M646]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR648:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M646]], 1
; CHECK-NEXT:    [[VLDL64IP_M649:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR648]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC650:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M649]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR651:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M649]], 1
; CHECK-NEXT:    [[TMP10:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC650]], <8 x i8> [[VLDH64IP_M_VEC647]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M652:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP10]], ptr [[BLOCK128_DST_END]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M653:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR651]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC654:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M653]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR655:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M653]], 1
; CHECK-NEXT:    [[VLDL64IP_M656:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR655]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC657:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M656]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR658:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M656]], 1
; CHECK-NEXT:    [[TMP11:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC657]], <8 x i8> [[VLDH64IP_M_VEC654]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M659:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP11]], ptr [[VST128IP_M652]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M660:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR658]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC661:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M660]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR662:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M660]], 1
; CHECK-NEXT:    [[VLDL64IP_M663:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR662]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC664:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M663]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR665:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M663]], 1
; CHECK-NEXT:    [[TMP12:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC664]], <8 x i8> [[VLDH64IP_M_VEC661]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M666:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP12]], ptr [[VST128IP_M659]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M667:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR665]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC668:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M667]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR669:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M667]], 1
; CHECK-NEXT:    [[VLDL64IP_M670:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR669]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC671:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M670]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR672:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M670]], 1
; CHECK-NEXT:    [[TMP13:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC671]], <8 x i8> [[VLDH64IP_M_VEC668]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M673:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP13]], ptr [[VST128IP_M666]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M674:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR672]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC675:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M674]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR676:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M674]], 1
; CHECK-NEXT:    [[VLDL64IP_M677:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR676]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC678:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M677]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR679:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M677]], 1
; CHECK-NEXT:    [[TMP14:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC678]], <8 x i8> [[VLDH64IP_M_VEC675]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M680:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP14]], ptr [[VST128IP_M673]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M681:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR679]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC682:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M681]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR683:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M681]], 1
; CHECK-NEXT:    [[VLDL64IP_M684:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR683]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC685:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M684]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR686:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M684]], 1
; CHECK-NEXT:    [[TMP15:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC685]], <8 x i8> [[VLDH64IP_M_VEC682]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M687:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP15]], ptr [[VST128IP_M680]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M688:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR686]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC689:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M688]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR690:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M688]], 1
; CHECK-NEXT:    [[VLDL64IP_M691:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR690]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC692:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M691]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR693:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M691]], 1
; CHECK-NEXT:    [[TMP16:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC692]], <8 x i8> [[VLDH64IP_M_VEC689]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M694:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP16]], ptr [[VST128IP_M687]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M695:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR693]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC696:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M695]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR697:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M695]], 1
; CHECK-NEXT:    [[VLDL64IP_M698:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR697]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC699:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M698]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR700:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M698]], 1
; CHECK-NEXT:    [[TMP17:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC699]], <8 x i8> [[VLDH64IP_M_VEC696]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[VST128IP_M701:%.*]] = call ptr @llvm.riscv.esp.vst.128.ip(<16 x i8> [[TMP17]], ptr [[VST128IP_M694]], i32 -16) #[[ATTR4]]
; CHECK-NEXT:    [[NEW_BLOCKS128]] = sub i32 [[CURRENT_BLOCKS128]], 1
; CHECK-NEXT:    br label %[[BLOCKS128_HEADER]]
; CHECK:       [[BLOCKS128_EXIT]]:
; CHECK-NEXT:    br label %[[LARGE_EXIT]]
;
entry:
  tail call void @llvm.memmove.p0.p0.i32(ptr align 16 %a, ptr align 8 %b, i32 %size, i1 false)
  ret void
}

; dst8/src16: dst is only Align(8), so every store is vst.h.64/vst.l.64; a
; vst.128 to dst is misaligned and wrong with CFG.mis_st = 0.
; Also lock the +8 dst high-half offset (medium) and +120 end8 (128-block).
define void @test_var_dst8_src16(ptr align 8 %a, ptr align 16 %b, i32 %size) {
;
; CHECK-LABEL: define void @test_var_dst8_src16(
; CHECK-SAME: ptr align 8 [[A:%.*]], ptr align 16 [[B:%.*]], i32 [[SIZE:%.*]]) #[[ATTR0]] {
; CHECK-NEXT:  [[ENTRY:.*:]]
; CHECK-NEXT:    [[IS_SMALL:%.*]] = icmp ult i32 [[SIZE]], 16
; CHECK-NEXT:    br i1 [[IS_SMALL]], label %[[SMALL_DIRECT:.*]], label %[[LARGE_DISPATCH:.*]]
; CHECK:       [[SMALL_DIRECT]]:
; CHECK-NEXT:    call void @llvm.memmove.p0.p0.i32(ptr align 8 [[A]], ptr align 16 [[B]], i32 [[SIZE]], i1 false), !riscv.esp32p4.memmove.no_reprocess [[META0]]
; CHECK-NEXT:    br label %[[MEMMOVE_REST:.*]]
; CHECK:       [[LARGE_DISPATCH]]:
; CHECK-NEXT:    [[TMP0:%.*]] = ptrtoint ptr [[A]] to i32
; CHECK-NEXT:    [[TMP1:%.*]] = ptrtoint ptr [[B]] to i32
; CHECK-NEXT:    [[DST_LT_SRC:%.*]] = icmp ult i32 [[TMP0]], [[TMP1]]
; CHECK-NEXT:    br i1 [[DST_LT_SRC]], label %[[FORWARD_COPY:.*]], label %[[BACKWARD_COPY:.*]]
; CHECK:       [[FORWARD_COPY]]:
; CHECK-NEXT:    call void @llvm.memmove.p0.p0.i32(ptr align 8 [[A]], ptr align 16 [[B]], i32 [[SIZE]], i1 false), !riscv.esp32p4.memmove.no_reprocess [[META0]]
; CHECK-NEXT:    br label %[[MEMMOVE_REST]]
; CHECK:       [[BACKWARD_COPY]]:
; CHECK-NEXT:    [[IS_MEDIUM:%.*]] = icmp ult i32 [[SIZE]], 128
; CHECK-NEXT:    br i1 [[IS_MEDIUM]], label %[[MEDIUM_BACKWARD:.*]], label %[[LARGE_BACKWARD:.*]]
; CHECK:       [[MEMMOVE_REST]]:
; CHECK-NEXT:    ret void
; CHECK:       [[MEDIUM_BACKWARD]]:
; CHECK-NEXT:    [[REMAINDER16:%.*]] = urem i32 [[SIZE]], 16
; CHECK-NEXT:    [[BLOCKS16:%.*]] = udiv i32 [[SIZE]], 16
; CHECK-NEXT:    [[SRC_END:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[SIZE]]
; CHECK-NEXT:    [[DST_END:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[SIZE]]
; CHECK-NEXT:    [[HAS_REMAINDER:%.*]] = icmp ne i32 [[REMAINDER16]], 0
; CHECK-NEXT:    br i1 [[HAS_REMAINDER]], label %[[MEDIUM_REMAINDER:.*]], label %[[MEDIUM_BLOCKS16:.*]]
; CHECK:       [[LARGE_BACKWARD]]:
; CHECK-NEXT:    [[BLOCKS128:%.*]] = udiv i32 [[SIZE]], 128
; CHECK-NEXT:    [[REM128:%.*]] = urem i32 [[SIZE]], 128
; CHECK-NEXT:    [[BLOCKS16290:%.*]] = udiv i32 [[REM128]], 16
; CHECK-NEXT:    [[REMAINDER:%.*]] = urem i32 [[REM128]], 16
; CHECK-NEXT:    [[HAS_REMAINDER291:%.*]] = icmp ne i32 [[REMAINDER]], 0
; CHECK-NEXT:    br i1 [[HAS_REMAINDER291]], label %[[STEP1_REMAINDER:.*]], label %[[STEP2_BLOCKS16:.*]]
; CHECK:       [[BACKWARD_EXIT:.*]]:
; CHECK-NEXT:    br label %[[MEMMOVE_REST]]
; CHECK:       [[MEDIUM_REMAINDER]]:
; CHECK-NEXT:    [[TMP2:%.*]] = sub i32 0, [[REMAINDER16]]
; CHECK-NEXT:    [[REMAINDER_SRC:%.*]] = getelementptr inbounds i8, ptr [[SRC_END]], i32 [[TMP2]]
; CHECK-NEXT:    [[TMP3:%.*]] = sub i32 0, [[REMAINDER16]]
; CHECK-NEXT:    [[REMAINDER_DST:%.*]] = getelementptr inbounds i8, ptr [[DST_END]], i32 [[TMP3]]
; CHECK-NEXT:    switch i32 [[REMAINDER16]], label %[[SMALL_BACK_DEFAULT:.*]] [
; CHECK-NEXT:      i32 0, label %[[SMALL_BACK_CASE_0:.*]]
; CHECK-NEXT:      i32 1, label %[[SMALL_BACK_CASE_1:.*]]
; CHECK-NEXT:      i32 2, label %[[SMALL_BACK_CASE_2:.*]]
; CHECK-NEXT:      i32 3, label %[[SMALL_BACK_CASE_3:.*]]
; CHECK-NEXT:      i32 4, label %[[SMALL_BACK_CASE_4:.*]]
; CHECK-NEXT:      i32 5, label %[[SMALL_BACK_CASE_5:.*]]
; CHECK-NEXT:      i32 6, label %[[SMALL_BACK_CASE_6:.*]]
; CHECK-NEXT:      i32 7, label %[[SMALL_BACK_CASE_7:.*]]
; CHECK-NEXT:      i32 8, label %[[SMALL_BACK_CASE_8:.*]]
; CHECK-NEXT:      i32 9, label %[[SMALL_BACK_CASE_9:.*]]
; CHECK-NEXT:      i32 10, label %[[SMALL_BACK_CASE_10:.*]]
; CHECK-NEXT:      i32 11, label %[[SMALL_BACK_CASE_11:.*]]
; CHECK-NEXT:      i32 12, label %[[SMALL_BACK_CASE_12:.*]]
; CHECK-NEXT:      i32 13, label %[[SMALL_BACK_CASE_13:.*]]
; CHECK-NEXT:      i32 14, label %[[SMALL_BACK_CASE_14:.*]]
; CHECK-NEXT:      i32 15, label %[[SMALL_BACK_CASE_15:.*]]
; CHECK-NEXT:    ]
; CHECK:       [[MEDIUM_BLOCKS16]]:
; CHECK-NEXT:    [[HAS_BLOCKS16:%.*]] = icmp ne i32 [[BLOCKS16]], 0
; CHECK-NEXT:    [[BLOCKS_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS16]], 16
; CHECK-NEXT:    [[LAST_BLOCK_START:%.*]] = sub i32 [[BLOCKS_TOTAL_SIZE]], 16
; CHECK-NEXT:    [[TMP8:%.*]] = add i32 [[LAST_BLOCK_START]], 0
; CHECK-NEXT:    [[TMP5:%.*]] = add i32 [[LAST_BLOCK_START]], 8
; CHECK-NEXT:    [[INITIAL_SRC_ADDR:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[TMP8]]
; CHECK-NEXT:    [[INITIAL_DST_ADDR:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[TMP5]]
; CHECK-NEXT:    br i1 [[HAS_BLOCKS16]], label %[[SIMD_LOOP:.*]], label %[[BACKWARD_EXIT]]
; CHECK:       [[SMALL_BACK_EXIT:.*]]:
; CHECK-NEXT:    br label %[[MEDIUM_BLOCKS16]]
; CHECK:       [[SMALL_BACK_DEFAULT]]:
; CHECK-NEXT:    unreachable
; CHECK:       [[SMALL_BACK_CASE_0]]:
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_1]]:
; CHECK-NEXT:    [[SRC_END1:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 1
; CHECK-NEXT:    [[DST_END2:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 1
; CHECK-NEXT:    [[SRC_BACK1:%.*]] = getelementptr inbounds i8, ptr [[SRC_END1]], i64 -1
; CHECK-NEXT:    [[DST_BACK1:%.*]] = getelementptr inbounds i8, ptr [[DST_END2]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE:%.*]] = load i8, ptr [[SRC_BACK1]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE]], ptr [[DST_BACK1]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_2]]:
; CHECK-NEXT:    [[SRC_END3:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 2
; CHECK-NEXT:    [[DST_END4:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 2
; CHECK-NEXT:    [[SRC_BACK2:%.*]] = getelementptr inbounds i8, ptr [[SRC_END3]], i64 -2
; CHECK-NEXT:    [[DST_BACK2:%.*]] = getelementptr inbounds i8, ptr [[DST_END4]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES:%.*]] = load i16, ptr [[SRC_BACK2]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES]], ptr [[DST_BACK2]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_3]]:
; CHECK-NEXT:    [[SRC_END5:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 3
; CHECK-NEXT:    [[DST_END6:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 3
; CHECK-NEXT:    [[SRC_BACK27:%.*]] = getelementptr inbounds i8, ptr [[SRC_END5]], i64 -2
; CHECK-NEXT:    [[DST_BACK28:%.*]] = getelementptr inbounds i8, ptr [[DST_END6]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 0
; CHECK-NEXT:    [[LOAD_2B:%.*]] = load i8, ptr [[SRC_BACK2_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B]], ptr [[DST_BACK2_B]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B9:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B10:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 1
; CHECK-NEXT:    [[LOAD_2B11:%.*]] = load i8, ptr [[SRC_BACK2_B9]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B11]], ptr [[DST_BACK2_B10]], align 1
; CHECK-NEXT:    [[SRC_BACK112:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 -1
; CHECK-NEXT:    [[DST_BACK113:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE14:%.*]] = load i8, ptr [[SRC_BACK112]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE14]], ptr [[DST_BACK113]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_4]]:
; CHECK-NEXT:    [[SRC_END15:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 4
; CHECK-NEXT:    [[DST_END16:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 4
; CHECK-NEXT:    [[SRC_BACK4:%.*]] = getelementptr inbounds i8, ptr [[SRC_END15]], i64 -4
; CHECK-NEXT:    [[DST_BACK4:%.*]] = getelementptr inbounds i8, ptr [[DST_END16]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES:%.*]] = load i32, ptr [[SRC_BACK4]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES]], ptr [[DST_BACK4]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_5]]:
; CHECK-NEXT:    [[SRC_END17:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 5
; CHECK-NEXT:    [[DST_END18:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 5
; CHECK-NEXT:    [[SRC_BACK419:%.*]] = getelementptr inbounds i8, ptr [[SRC_END17]], i64 -4
; CHECK-NEXT:    [[DST_BACK420:%.*]] = getelementptr inbounds i8, ptr [[DST_END18]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 0
; CHECK-NEXT:    [[LOAD_4B:%.*]] = load i8, ptr [[SRC_BACK4_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B]], ptr [[DST_BACK4_B]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B21:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B22:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 1
; CHECK-NEXT:    [[LOAD_4B23:%.*]] = load i8, ptr [[SRC_BACK4_B21]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B23]], ptr [[DST_BACK4_B22]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B24:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B25:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 2
; CHECK-NEXT:    [[LOAD_4B26:%.*]] = load i8, ptr [[SRC_BACK4_B24]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B26]], ptr [[DST_BACK4_B25]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B27:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B28:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 3
; CHECK-NEXT:    [[LOAD_4B29:%.*]] = load i8, ptr [[SRC_BACK4_B27]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B29]], ptr [[DST_BACK4_B28]], align 1
; CHECK-NEXT:    [[SRC_BACK130:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 -1
; CHECK-NEXT:    [[DST_BACK131:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE32:%.*]] = load i8, ptr [[SRC_BACK130]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE32]], ptr [[DST_BACK131]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_6]]:
; CHECK-NEXT:    [[SRC_END33:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 6
; CHECK-NEXT:    [[DST_END34:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 6
; CHECK-NEXT:    [[SRC_BACK435:%.*]] = getelementptr inbounds i8, ptr [[SRC_END33]], i64 -4
; CHECK-NEXT:    [[DST_BACK436:%.*]] = getelementptr inbounds i8, ptr [[DST_END34]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 0
; CHECK-NEXT:    [[LOAD_2H4:%.*]] = load i16, ptr [[SRC_BACK4_H]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4]], ptr [[DST_BACK4_H]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H37:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H38:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 2
; CHECK-NEXT:    [[LOAD_2H439:%.*]] = load i16, ptr [[SRC_BACK4_H37]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H439]], ptr [[DST_BACK4_H38]], align 2
; CHECK-NEXT:    [[SRC_BACK240:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 -2
; CHECK-NEXT:    [[DST_BACK241:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES42:%.*]] = load i16, ptr [[SRC_BACK240]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES42]], ptr [[DST_BACK241]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_7]]:
; CHECK-NEXT:    [[SRC_END43:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 7
; CHECK-NEXT:    [[DST_END44:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 7
; CHECK-NEXT:    [[SRC_BACK445:%.*]] = getelementptr inbounds i8, ptr [[SRC_END43]], i64 -4
; CHECK-NEXT:    [[DST_BACK446:%.*]] = getelementptr inbounds i8, ptr [[DST_END44]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B47:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B48:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 0
; CHECK-NEXT:    [[LOAD_4B49:%.*]] = load i8, ptr [[SRC_BACK4_B47]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B49]], ptr [[DST_BACK4_B48]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B50:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B51:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 1
; CHECK-NEXT:    [[LOAD_4B52:%.*]] = load i8, ptr [[SRC_BACK4_B50]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B52]], ptr [[DST_BACK4_B51]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B53:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B54:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 2
; CHECK-NEXT:    [[LOAD_4B55:%.*]] = load i8, ptr [[SRC_BACK4_B53]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B55]], ptr [[DST_BACK4_B54]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B56:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B57:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 3
; CHECK-NEXT:    [[LOAD_4B58:%.*]] = load i8, ptr [[SRC_BACK4_B56]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B58]], ptr [[DST_BACK4_B57]], align 1
; CHECK-NEXT:    [[SRC_BACK259:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 -2
; CHECK-NEXT:    [[DST_BACK260:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B61:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B62:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 0
; CHECK-NEXT:    [[LOAD_2B63:%.*]] = load i8, ptr [[SRC_BACK2_B61]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B63]], ptr [[DST_BACK2_B62]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B64:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B65:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 1
; CHECK-NEXT:    [[LOAD_2B66:%.*]] = load i8, ptr [[SRC_BACK2_B64]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B66]], ptr [[DST_BACK2_B65]], align 1
; CHECK-NEXT:    [[SRC_BACK167:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 -1
; CHECK-NEXT:    [[DST_BACK168:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE69:%.*]] = load i8, ptr [[SRC_BACK167]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE69]], ptr [[DST_BACK168]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_8]]:
; CHECK-NEXT:    [[SRC_END70:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 8
; CHECK-NEXT:    [[DST_END71:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 8
; CHECK-NEXT:    [[SRC_BACK8:%.*]] = getelementptr inbounds i8, ptr [[SRC_END70]], i64 -8
; CHECK-NEXT:    [[DST_BACK8:%.*]] = getelementptr inbounds i8, ptr [[DST_END71]], i64 -8
; CHECK-NEXT:    [[LOAD_8BYTES:%.*]] = load i64, ptr [[SRC_BACK8]], align 8
; CHECK-NEXT:    store i64 [[LOAD_8BYTES]], ptr [[DST_BACK8]], align 8
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_9]]:
; CHECK-NEXT:    [[SRC_END72:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 9
; CHECK-NEXT:    [[DST_END73:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 9
; CHECK-NEXT:    [[SRC_BACK874:%.*]] = getelementptr inbounds i8, ptr [[SRC_END72]], i64 -8
; CHECK-NEXT:    [[DST_BACK875:%.*]] = getelementptr inbounds i8, ptr [[DST_END73]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 0
; CHECK-NEXT:    [[LOAD_8B:%.*]] = load i8, ptr [[SRC_BACK8_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B]], ptr [[DST_BACK8_B]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B76:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B77:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 1
; CHECK-NEXT:    [[LOAD_8B78:%.*]] = load i8, ptr [[SRC_BACK8_B76]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B78]], ptr [[DST_BACK8_B77]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B79:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B80:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 2
; CHECK-NEXT:    [[LOAD_8B81:%.*]] = load i8, ptr [[SRC_BACK8_B79]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B81]], ptr [[DST_BACK8_B80]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B82:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B83:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 3
; CHECK-NEXT:    [[LOAD_8B84:%.*]] = load i8, ptr [[SRC_BACK8_B82]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B84]], ptr [[DST_BACK8_B83]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B85:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B86:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 4
; CHECK-NEXT:    [[LOAD_8B87:%.*]] = load i8, ptr [[SRC_BACK8_B85]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B87]], ptr [[DST_BACK8_B86]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B88:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B89:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 5
; CHECK-NEXT:    [[LOAD_8B90:%.*]] = load i8, ptr [[SRC_BACK8_B88]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B90]], ptr [[DST_BACK8_B89]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B91:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B92:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 6
; CHECK-NEXT:    [[LOAD_8B93:%.*]] = load i8, ptr [[SRC_BACK8_B91]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B93]], ptr [[DST_BACK8_B92]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B94:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B95:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 7
; CHECK-NEXT:    [[LOAD_8B96:%.*]] = load i8, ptr [[SRC_BACK8_B94]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B96]], ptr [[DST_BACK8_B95]], align 1
; CHECK-NEXT:    [[SRC_BACK197:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 -1
; CHECK-NEXT:    [[DST_BACK198:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE99:%.*]] = load i8, ptr [[SRC_BACK197]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE99]], ptr [[DST_BACK198]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_10]]:
; CHECK-NEXT:    [[SRC_END100:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 10
; CHECK-NEXT:    [[DST_END101:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 10
; CHECK-NEXT:    [[SRC_BACK8102:%.*]] = getelementptr inbounds i8, ptr [[SRC_END100]], i64 -8
; CHECK-NEXT:    [[DST_BACK8103:%.*]] = getelementptr inbounds i8, ptr [[DST_END101]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 0
; CHECK-NEXT:    [[LOAD_2H:%.*]] = load i16, ptr [[SRC_BACK8_H]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H]], ptr [[DST_BACK8_H]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H104:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H105:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 2
; CHECK-NEXT:    [[LOAD_2H106:%.*]] = load i16, ptr [[SRC_BACK8_H104]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H106]], ptr [[DST_BACK8_H105]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H107:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H108:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 4
; CHECK-NEXT:    [[LOAD_2H109:%.*]] = load i16, ptr [[SRC_BACK8_H107]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H109]], ptr [[DST_BACK8_H108]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H110:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H111:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 6
; CHECK-NEXT:    [[LOAD_2H112:%.*]] = load i16, ptr [[SRC_BACK8_H110]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H112]], ptr [[DST_BACK8_H111]], align 2
; CHECK-NEXT:    [[SRC_BACK2113:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 -2
; CHECK-NEXT:    [[DST_BACK2114:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES115:%.*]] = load i16, ptr [[SRC_BACK2113]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES115]], ptr [[DST_BACK2114]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_11]]:
; CHECK-NEXT:    [[SRC_END116:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 11
; CHECK-NEXT:    [[DST_END117:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 11
; CHECK-NEXT:    [[SRC_BACK8118:%.*]] = getelementptr inbounds i8, ptr [[SRC_END116]], i64 -8
; CHECK-NEXT:    [[DST_BACK8119:%.*]] = getelementptr inbounds i8, ptr [[DST_END117]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B120:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B121:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 0
; CHECK-NEXT:    [[LOAD_8B122:%.*]] = load i8, ptr [[SRC_BACK8_B120]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B122]], ptr [[DST_BACK8_B121]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B123:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B124:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 1
; CHECK-NEXT:    [[LOAD_8B125:%.*]] = load i8, ptr [[SRC_BACK8_B123]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B125]], ptr [[DST_BACK8_B124]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B126:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B127:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 2
; CHECK-NEXT:    [[LOAD_8B128:%.*]] = load i8, ptr [[SRC_BACK8_B126]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B128]], ptr [[DST_BACK8_B127]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B129:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B130:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 3
; CHECK-NEXT:    [[LOAD_8B131:%.*]] = load i8, ptr [[SRC_BACK8_B129]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B131]], ptr [[DST_BACK8_B130]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B132:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B133:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 4
; CHECK-NEXT:    [[LOAD_8B134:%.*]] = load i8, ptr [[SRC_BACK8_B132]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B134]], ptr [[DST_BACK8_B133]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B135:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B136:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 5
; CHECK-NEXT:    [[LOAD_8B137:%.*]] = load i8, ptr [[SRC_BACK8_B135]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B137]], ptr [[DST_BACK8_B136]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B138:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B139:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 6
; CHECK-NEXT:    [[LOAD_8B140:%.*]] = load i8, ptr [[SRC_BACK8_B138]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B140]], ptr [[DST_BACK8_B139]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B141:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B142:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 7
; CHECK-NEXT:    [[LOAD_8B143:%.*]] = load i8, ptr [[SRC_BACK8_B141]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B143]], ptr [[DST_BACK8_B142]], align 1
; CHECK-NEXT:    [[SRC_BACK2144:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 -2
; CHECK-NEXT:    [[DST_BACK2145:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B146:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B147:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 0
; CHECK-NEXT:    [[LOAD_2B148:%.*]] = load i8, ptr [[SRC_BACK2_B146]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B148]], ptr [[DST_BACK2_B147]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B149:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B150:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 1
; CHECK-NEXT:    [[LOAD_2B151:%.*]] = load i8, ptr [[SRC_BACK2_B149]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B151]], ptr [[DST_BACK2_B150]], align 1
; CHECK-NEXT:    [[SRC_BACK1152:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 -1
; CHECK-NEXT:    [[DST_BACK1153:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE154:%.*]] = load i8, ptr [[SRC_BACK1152]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE154]], ptr [[DST_BACK1153]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_12]]:
; CHECK-NEXT:    [[SRC_END155:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 12
; CHECK-NEXT:    [[DST_END156:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 12
; CHECK-NEXT:    [[SRC_BACK8157:%.*]] = getelementptr inbounds i8, ptr [[SRC_END155]], i64 -8
; CHECK-NEXT:    [[DST_BACK8158:%.*]] = getelementptr inbounds i8, ptr [[DST_END156]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_W:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 0
; CHECK-NEXT:    [[DST_BACK8_W:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 0
; CHECK-NEXT:    [[LOAD_4W:%.*]] = load i32, ptr [[SRC_BACK8_W]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W]], ptr [[DST_BACK8_W]], align 4
; CHECK-NEXT:    [[SRC_BACK8_W159:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 4
; CHECK-NEXT:    [[DST_BACK8_W160:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 4
; CHECK-NEXT:    [[LOAD_4W161:%.*]] = load i32, ptr [[SRC_BACK8_W159]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W161]], ptr [[DST_BACK8_W160]], align 4
; CHECK-NEXT:    [[SRC_BACK4162:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 -4
; CHECK-NEXT:    [[DST_BACK4163:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES164:%.*]] = load i32, ptr [[SRC_BACK4162]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES164]], ptr [[DST_BACK4163]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_13]]:
; CHECK-NEXT:    [[SRC_END165:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 13
; CHECK-NEXT:    [[DST_END166:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 13
; CHECK-NEXT:    [[SRC_BACK8167:%.*]] = getelementptr inbounds i8, ptr [[SRC_END165]], i64 -8
; CHECK-NEXT:    [[DST_BACK8168:%.*]] = getelementptr inbounds i8, ptr [[DST_END166]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B169:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B170:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 0
; CHECK-NEXT:    [[LOAD_8B171:%.*]] = load i8, ptr [[SRC_BACK8_B169]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B171]], ptr [[DST_BACK8_B170]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B172:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B173:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 1
; CHECK-NEXT:    [[LOAD_8B174:%.*]] = load i8, ptr [[SRC_BACK8_B172]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B174]], ptr [[DST_BACK8_B173]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B175:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B176:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 2
; CHECK-NEXT:    [[LOAD_8B177:%.*]] = load i8, ptr [[SRC_BACK8_B175]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B177]], ptr [[DST_BACK8_B176]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B178:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B179:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 3
; CHECK-NEXT:    [[LOAD_8B180:%.*]] = load i8, ptr [[SRC_BACK8_B178]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B180]], ptr [[DST_BACK8_B179]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B181:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B182:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 4
; CHECK-NEXT:    [[LOAD_8B183:%.*]] = load i8, ptr [[SRC_BACK8_B181]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B183]], ptr [[DST_BACK8_B182]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B184:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B185:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 5
; CHECK-NEXT:    [[LOAD_8B186:%.*]] = load i8, ptr [[SRC_BACK8_B184]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B186]], ptr [[DST_BACK8_B185]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B187:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B188:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 6
; CHECK-NEXT:    [[LOAD_8B189:%.*]] = load i8, ptr [[SRC_BACK8_B187]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B189]], ptr [[DST_BACK8_B188]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B190:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B191:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 7
; CHECK-NEXT:    [[LOAD_8B192:%.*]] = load i8, ptr [[SRC_BACK8_B190]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B192]], ptr [[DST_BACK8_B191]], align 1
; CHECK-NEXT:    [[SRC_BACK4193:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 -4
; CHECK-NEXT:    [[DST_BACK4194:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B195:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B196:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 0
; CHECK-NEXT:    [[LOAD_4B197:%.*]] = load i8, ptr [[SRC_BACK4_B195]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B197]], ptr [[DST_BACK4_B196]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B198:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B199:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 1
; CHECK-NEXT:    [[LOAD_4B200:%.*]] = load i8, ptr [[SRC_BACK4_B198]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B200]], ptr [[DST_BACK4_B199]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B201:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B202:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 2
; CHECK-NEXT:    [[LOAD_4B203:%.*]] = load i8, ptr [[SRC_BACK4_B201]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B203]], ptr [[DST_BACK4_B202]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B204:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B205:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 3
; CHECK-NEXT:    [[LOAD_4B206:%.*]] = load i8, ptr [[SRC_BACK4_B204]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B206]], ptr [[DST_BACK4_B205]], align 1
; CHECK-NEXT:    [[SRC_BACK1207:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 -1
; CHECK-NEXT:    [[DST_BACK1208:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE209:%.*]] = load i8, ptr [[SRC_BACK1207]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE209]], ptr [[DST_BACK1208]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_14]]:
; CHECK-NEXT:    [[SRC_END210:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 14
; CHECK-NEXT:    [[DST_END211:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 14
; CHECK-NEXT:    [[SRC_BACK8212:%.*]] = getelementptr inbounds i8, ptr [[SRC_END210]], i64 -8
; CHECK-NEXT:    [[DST_BACK8213:%.*]] = getelementptr inbounds i8, ptr [[DST_END211]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H214:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H215:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 0
; CHECK-NEXT:    [[LOAD_2H216:%.*]] = load i16, ptr [[SRC_BACK8_H214]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H216]], ptr [[DST_BACK8_H215]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H217:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H218:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 2
; CHECK-NEXT:    [[LOAD_2H219:%.*]] = load i16, ptr [[SRC_BACK8_H217]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H219]], ptr [[DST_BACK8_H218]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H220:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H221:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 4
; CHECK-NEXT:    [[LOAD_2H222:%.*]] = load i16, ptr [[SRC_BACK8_H220]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H222]], ptr [[DST_BACK8_H221]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H223:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H224:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 6
; CHECK-NEXT:    [[LOAD_2H225:%.*]] = load i16, ptr [[SRC_BACK8_H223]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H225]], ptr [[DST_BACK8_H224]], align 2
; CHECK-NEXT:    [[SRC_BACK4226:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 -4
; CHECK-NEXT:    [[DST_BACK4227:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H228:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H229:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 0
; CHECK-NEXT:    [[LOAD_2H4230:%.*]] = load i16, ptr [[SRC_BACK4_H228]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4230]], ptr [[DST_BACK4_H229]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H231:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H232:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 2
; CHECK-NEXT:    [[LOAD_2H4233:%.*]] = load i16, ptr [[SRC_BACK4_H231]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4233]], ptr [[DST_BACK4_H232]], align 2
; CHECK-NEXT:    [[SRC_BACK2234:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 -2
; CHECK-NEXT:    [[DST_BACK2235:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES236:%.*]] = load i16, ptr [[SRC_BACK2234]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES236]], ptr [[DST_BACK2235]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_15]]:
; CHECK-NEXT:    [[SRC_END237:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 15
; CHECK-NEXT:    [[DST_END238:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 15
; CHECK-NEXT:    [[SRC_BACK8239:%.*]] = getelementptr inbounds i8, ptr [[SRC_END237]], i64 -8
; CHECK-NEXT:    [[DST_BACK8240:%.*]] = getelementptr inbounds i8, ptr [[DST_END238]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B241:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B242:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 0
; CHECK-NEXT:    [[LOAD_8B243:%.*]] = load i8, ptr [[SRC_BACK8_B241]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B243]], ptr [[DST_BACK8_B242]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B244:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B245:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 1
; CHECK-NEXT:    [[LOAD_8B246:%.*]] = load i8, ptr [[SRC_BACK8_B244]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B246]], ptr [[DST_BACK8_B245]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B247:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B248:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 2
; CHECK-NEXT:    [[LOAD_8B249:%.*]] = load i8, ptr [[SRC_BACK8_B247]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B249]], ptr [[DST_BACK8_B248]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B250:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B251:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 3
; CHECK-NEXT:    [[LOAD_8B252:%.*]] = load i8, ptr [[SRC_BACK8_B250]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B252]], ptr [[DST_BACK8_B251]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B253:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B254:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 4
; CHECK-NEXT:    [[LOAD_8B255:%.*]] = load i8, ptr [[SRC_BACK8_B253]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B255]], ptr [[DST_BACK8_B254]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B256:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B257:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 5
; CHECK-NEXT:    [[LOAD_8B258:%.*]] = load i8, ptr [[SRC_BACK8_B256]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B258]], ptr [[DST_BACK8_B257]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B259:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B260:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 6
; CHECK-NEXT:    [[LOAD_8B261:%.*]] = load i8, ptr [[SRC_BACK8_B259]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B261]], ptr [[DST_BACK8_B260]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B262:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B263:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 7
; CHECK-NEXT:    [[LOAD_8B264:%.*]] = load i8, ptr [[SRC_BACK8_B262]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B264]], ptr [[DST_BACK8_B263]], align 1
; CHECK-NEXT:    [[SRC_BACK4265:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 -4
; CHECK-NEXT:    [[DST_BACK4266:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B267:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B268:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 0
; CHECK-NEXT:    [[LOAD_4B269:%.*]] = load i8, ptr [[SRC_BACK4_B267]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B269]], ptr [[DST_BACK4_B268]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B270:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B271:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 1
; CHECK-NEXT:    [[LOAD_4B272:%.*]] = load i8, ptr [[SRC_BACK4_B270]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B272]], ptr [[DST_BACK4_B271]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B273:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B274:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 2
; CHECK-NEXT:    [[LOAD_4B275:%.*]] = load i8, ptr [[SRC_BACK4_B273]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B275]], ptr [[DST_BACK4_B274]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B276:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B277:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 3
; CHECK-NEXT:    [[LOAD_4B278:%.*]] = load i8, ptr [[SRC_BACK4_B276]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B278]], ptr [[DST_BACK4_B277]], align 1
; CHECK-NEXT:    [[SRC_BACK2279:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 -2
; CHECK-NEXT:    [[DST_BACK2280:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B281:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B282:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 0
; CHECK-NEXT:    [[LOAD_2B283:%.*]] = load i8, ptr [[SRC_BACK2_B281]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B283]], ptr [[DST_BACK2_B282]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B284:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B285:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 1
; CHECK-NEXT:    [[LOAD_2B286:%.*]] = load i8, ptr [[SRC_BACK2_B284]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B286]], ptr [[DST_BACK2_B285]], align 1
; CHECK-NEXT:    [[SRC_BACK1287:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 -1
; CHECK-NEXT:    [[DST_BACK1288:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE289:%.*]] = load i8, ptr [[SRC_BACK1287]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE289]], ptr [[DST_BACK1288]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SIMD_LOOP]]:
; CHECK-NEXT:    [[BLOCK_COUNTER:%.*]] = phi i32 [ [[BLOCKS16]], %[[MEDIUM_BLOCKS16]] ], [ [[NEW_COUNTER:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[CURRENT_SRC_ADDR:%.*]] = phi ptr [ [[INITIAL_SRC_ADDR]], %[[MEDIUM_BLOCKS16]] ], [ [[SRC16_PREV:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[CURRENT_DST_ADDR:%.*]] = phi ptr [ [[INITIAL_DST_ADDR]], %[[MEDIUM_BLOCKS16]] ], [ [[VSTL64IP_M:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[SRC16_HIGH:%.*]] = getelementptr inbounds i8, ptr [[CURRENT_SRC_ADDR]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M]], 1
; CHECK-NEXT:    [[VLDL64IP_M:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M]], 1
; CHECK-NEXT:    [[VSTH64IP_M:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC]], ptr [[CURRENT_DST_ADDR]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC]], ptr [[VSTH64IP_M]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV]] = getelementptr inbounds i8, ptr [[CURRENT_SRC_ADDR]], i64 -16
; CHECK-NEXT:    [[NEW_COUNTER]] = sub i32 [[BLOCK_COUNTER]], 1
; CHECK-NEXT:    [[CONTINUE:%.*]] = icmp ne i32 [[NEW_COUNTER]], 0
; CHECK-NEXT:    br i1 [[CONTINUE]], label %[[SIMD_LOOP]], label %[[BACKWARD_EXIT]]
; CHECK:       [[STEP1_REMAINDER]]:
; CHECK-NEXT:    [[SRC_END292:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[SIZE]]
; CHECK-NEXT:    [[DST_END293:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[SIZE]]
; CHECK-NEXT:    [[TMP6:%.*]] = sub i32 0, [[REMAINDER]]
; CHECK-NEXT:    [[REMAINDER_SRC294:%.*]] = getelementptr inbounds i8, ptr [[SRC_END292]], i32 [[TMP6]]
; CHECK-NEXT:    [[TMP7:%.*]] = sub i32 0, [[REMAINDER]]
; CHECK-NEXT:    [[REMAINDER_DST295:%.*]] = getelementptr inbounds i8, ptr [[DST_END293]], i32 [[TMP7]]
; CHECK-NEXT:    switch i32 [[REMAINDER]], label %[[SMALL_BACK_DEFAULT297:.*]] [
; CHECK-NEXT:      i32 0, label %[[SMALL_BACK_CASE_0298:.*]]
; CHECK-NEXT:      i32 1, label %[[SMALL_BACK_CASE_1299:.*]]
; CHECK-NEXT:      i32 2, label %[[SMALL_BACK_CASE_2300:.*]]
; CHECK-NEXT:      i32 3, label %[[SMALL_BACK_CASE_3301:.*]]
; CHECK-NEXT:      i32 4, label %[[SMALL_BACK_CASE_4302:.*]]
; CHECK-NEXT:      i32 5, label %[[SMALL_BACK_CASE_5303:.*]]
; CHECK-NEXT:      i32 6, label %[[SMALL_BACK_CASE_6304:.*]]
; CHECK-NEXT:      i32 7, label %[[SMALL_BACK_CASE_7305:.*]]
; CHECK-NEXT:      i32 8, label %[[SMALL_BACK_CASE_8306:.*]]
; CHECK-NEXT:      i32 9, label %[[SMALL_BACK_CASE_9307:.*]]
; CHECK-NEXT:      i32 10, label %[[SMALL_BACK_CASE_10308:.*]]
; CHECK-NEXT:      i32 11, label %[[SMALL_BACK_CASE_11309:.*]]
; CHECK-NEXT:      i32 12, label %[[SMALL_BACK_CASE_12310:.*]]
; CHECK-NEXT:      i32 13, label %[[SMALL_BACK_CASE_13311:.*]]
; CHECK-NEXT:      i32 14, label %[[SMALL_BACK_CASE_14312:.*]]
; CHECK-NEXT:      i32 15, label %[[SMALL_BACK_CASE_15313:.*]]
; CHECK-NEXT:    ]
; CHECK:       [[STEP2_BLOCKS16]]:
; CHECK-NEXT:    [[HAS_BLOCKS16633:%.*]] = icmp ne i32 [[BLOCKS16290]], 0
; CHECK-NEXT:    br i1 [[HAS_BLOCKS16633]], label %[[PROCESS_BLOCKS16:.*]], label %[[STEP3_BLOCKS128:.*]]
; CHECK:       [[STEP3_BLOCKS128]]:
; CHECK-NEXT:    [[HAS_BLOCKS128:%.*]] = icmp ne i32 [[BLOCKS128]], 0
; CHECK-NEXT:    br i1 [[HAS_BLOCKS128]], label %[[PROCESS_BLOCKS128:.*]], label %[[LARGE_EXIT:.*]]
; CHECK:       [[LARGE_EXIT]]:
; CHECK-NEXT:    br label %[[BACKWARD_EXIT]]
; CHECK:       [[SMALL_BACK_EXIT296:.*]]:
; CHECK-NEXT:    br label %[[STEP2_BLOCKS16]]
; CHECK:       [[SMALL_BACK_DEFAULT297]]:
; CHECK-NEXT:    unreachable
; CHECK:       [[SMALL_BACK_CASE_0298]]:
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_1299]]:
; CHECK-NEXT:    [[SRC_END314:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 1
; CHECK-NEXT:    [[DST_END315:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 1
; CHECK-NEXT:    [[SRC_BACK1316:%.*]] = getelementptr inbounds i8, ptr [[SRC_END314]], i64 -1
; CHECK-NEXT:    [[DST_BACK1317:%.*]] = getelementptr inbounds i8, ptr [[DST_END315]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE318:%.*]] = load i8, ptr [[SRC_BACK1316]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE318]], ptr [[DST_BACK1317]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_2300]]:
; CHECK-NEXT:    [[SRC_END319:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 2
; CHECK-NEXT:    [[DST_END320:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 2
; CHECK-NEXT:    [[SRC_BACK2321:%.*]] = getelementptr inbounds i8, ptr [[SRC_END319]], i64 -2
; CHECK-NEXT:    [[DST_BACK2322:%.*]] = getelementptr inbounds i8, ptr [[DST_END320]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES323:%.*]] = load i16, ptr [[SRC_BACK2321]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES323]], ptr [[DST_BACK2322]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_3301]]:
; CHECK-NEXT:    [[SRC_END324:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 3
; CHECK-NEXT:    [[DST_END325:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 3
; CHECK-NEXT:    [[SRC_BACK2326:%.*]] = getelementptr inbounds i8, ptr [[SRC_END324]], i64 -2
; CHECK-NEXT:    [[DST_BACK2327:%.*]] = getelementptr inbounds i8, ptr [[DST_END325]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B328:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B329:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 0
; CHECK-NEXT:    [[LOAD_2B330:%.*]] = load i8, ptr [[SRC_BACK2_B328]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B330]], ptr [[DST_BACK2_B329]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B331:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B332:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 1
; CHECK-NEXT:    [[LOAD_2B333:%.*]] = load i8, ptr [[SRC_BACK2_B331]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B333]], ptr [[DST_BACK2_B332]], align 1
; CHECK-NEXT:    [[SRC_BACK1334:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 -1
; CHECK-NEXT:    [[DST_BACK1335:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE336:%.*]] = load i8, ptr [[SRC_BACK1334]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE336]], ptr [[DST_BACK1335]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_4302]]:
; CHECK-NEXT:    [[SRC_END337:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 4
; CHECK-NEXT:    [[DST_END338:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 4
; CHECK-NEXT:    [[SRC_BACK4339:%.*]] = getelementptr inbounds i8, ptr [[SRC_END337]], i64 -4
; CHECK-NEXT:    [[DST_BACK4340:%.*]] = getelementptr inbounds i8, ptr [[DST_END338]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES341:%.*]] = load i32, ptr [[SRC_BACK4339]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES341]], ptr [[DST_BACK4340]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_5303]]:
; CHECK-NEXT:    [[SRC_END342:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 5
; CHECK-NEXT:    [[DST_END343:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 5
; CHECK-NEXT:    [[SRC_BACK4344:%.*]] = getelementptr inbounds i8, ptr [[SRC_END342]], i64 -4
; CHECK-NEXT:    [[DST_BACK4345:%.*]] = getelementptr inbounds i8, ptr [[DST_END343]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B346:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B347:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 0
; CHECK-NEXT:    [[LOAD_4B348:%.*]] = load i8, ptr [[SRC_BACK4_B346]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B348]], ptr [[DST_BACK4_B347]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B349:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B350:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 1
; CHECK-NEXT:    [[LOAD_4B351:%.*]] = load i8, ptr [[SRC_BACK4_B349]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B351]], ptr [[DST_BACK4_B350]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B352:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B353:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 2
; CHECK-NEXT:    [[LOAD_4B354:%.*]] = load i8, ptr [[SRC_BACK4_B352]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B354]], ptr [[DST_BACK4_B353]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B355:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B356:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 3
; CHECK-NEXT:    [[LOAD_4B357:%.*]] = load i8, ptr [[SRC_BACK4_B355]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B357]], ptr [[DST_BACK4_B356]], align 1
; CHECK-NEXT:    [[SRC_BACK1358:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 -1
; CHECK-NEXT:    [[DST_BACK1359:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE360:%.*]] = load i8, ptr [[SRC_BACK1358]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE360]], ptr [[DST_BACK1359]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_6304]]:
; CHECK-NEXT:    [[SRC_END361:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 6
; CHECK-NEXT:    [[DST_END362:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 6
; CHECK-NEXT:    [[SRC_BACK4363:%.*]] = getelementptr inbounds i8, ptr [[SRC_END361]], i64 -4
; CHECK-NEXT:    [[DST_BACK4364:%.*]] = getelementptr inbounds i8, ptr [[DST_END362]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H365:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H366:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 0
; CHECK-NEXT:    [[LOAD_2H4367:%.*]] = load i16, ptr [[SRC_BACK4_H365]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4367]], ptr [[DST_BACK4_H366]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H368:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H369:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 2
; CHECK-NEXT:    [[LOAD_2H4370:%.*]] = load i16, ptr [[SRC_BACK4_H368]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4370]], ptr [[DST_BACK4_H369]], align 2
; CHECK-NEXT:    [[SRC_BACK2371:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 -2
; CHECK-NEXT:    [[DST_BACK2372:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES373:%.*]] = load i16, ptr [[SRC_BACK2371]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES373]], ptr [[DST_BACK2372]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_7305]]:
; CHECK-NEXT:    [[SRC_END374:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 7
; CHECK-NEXT:    [[DST_END375:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 7
; CHECK-NEXT:    [[SRC_BACK4376:%.*]] = getelementptr inbounds i8, ptr [[SRC_END374]], i64 -4
; CHECK-NEXT:    [[DST_BACK4377:%.*]] = getelementptr inbounds i8, ptr [[DST_END375]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B378:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B379:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 0
; CHECK-NEXT:    [[LOAD_4B380:%.*]] = load i8, ptr [[SRC_BACK4_B378]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B380]], ptr [[DST_BACK4_B379]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B381:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B382:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 1
; CHECK-NEXT:    [[LOAD_4B383:%.*]] = load i8, ptr [[SRC_BACK4_B381]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B383]], ptr [[DST_BACK4_B382]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B384:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B385:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 2
; CHECK-NEXT:    [[LOAD_4B386:%.*]] = load i8, ptr [[SRC_BACK4_B384]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B386]], ptr [[DST_BACK4_B385]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B387:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B388:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 3
; CHECK-NEXT:    [[LOAD_4B389:%.*]] = load i8, ptr [[SRC_BACK4_B387]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B389]], ptr [[DST_BACK4_B388]], align 1
; CHECK-NEXT:    [[SRC_BACK2390:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 -2
; CHECK-NEXT:    [[DST_BACK2391:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B392:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B393:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 0
; CHECK-NEXT:    [[LOAD_2B394:%.*]] = load i8, ptr [[SRC_BACK2_B392]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B394]], ptr [[DST_BACK2_B393]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B395:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B396:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 1
; CHECK-NEXT:    [[LOAD_2B397:%.*]] = load i8, ptr [[SRC_BACK2_B395]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B397]], ptr [[DST_BACK2_B396]], align 1
; CHECK-NEXT:    [[SRC_BACK1398:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 -1
; CHECK-NEXT:    [[DST_BACK1399:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE400:%.*]] = load i8, ptr [[SRC_BACK1398]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE400]], ptr [[DST_BACK1399]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_8306]]:
; CHECK-NEXT:    [[SRC_END401:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 8
; CHECK-NEXT:    [[DST_END402:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 8
; CHECK-NEXT:    [[SRC_BACK8403:%.*]] = getelementptr inbounds i8, ptr [[SRC_END401]], i64 -8
; CHECK-NEXT:    [[DST_BACK8404:%.*]] = getelementptr inbounds i8, ptr [[DST_END402]], i64 -8
; CHECK-NEXT:    [[LOAD_8BYTES405:%.*]] = load i64, ptr [[SRC_BACK8403]], align 8
; CHECK-NEXT:    store i64 [[LOAD_8BYTES405]], ptr [[DST_BACK8404]], align 8
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_9307]]:
; CHECK-NEXT:    [[SRC_END406:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 9
; CHECK-NEXT:    [[DST_END407:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 9
; CHECK-NEXT:    [[SRC_BACK8408:%.*]] = getelementptr inbounds i8, ptr [[SRC_END406]], i64 -8
; CHECK-NEXT:    [[DST_BACK8409:%.*]] = getelementptr inbounds i8, ptr [[DST_END407]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B410:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B411:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 0
; CHECK-NEXT:    [[LOAD_8B412:%.*]] = load i8, ptr [[SRC_BACK8_B410]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B412]], ptr [[DST_BACK8_B411]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B413:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B414:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 1
; CHECK-NEXT:    [[LOAD_8B415:%.*]] = load i8, ptr [[SRC_BACK8_B413]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B415]], ptr [[DST_BACK8_B414]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B416:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B417:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 2
; CHECK-NEXT:    [[LOAD_8B418:%.*]] = load i8, ptr [[SRC_BACK8_B416]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B418]], ptr [[DST_BACK8_B417]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B419:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B420:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 3
; CHECK-NEXT:    [[LOAD_8B421:%.*]] = load i8, ptr [[SRC_BACK8_B419]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B421]], ptr [[DST_BACK8_B420]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B422:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B423:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 4
; CHECK-NEXT:    [[LOAD_8B424:%.*]] = load i8, ptr [[SRC_BACK8_B422]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B424]], ptr [[DST_BACK8_B423]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B425:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B426:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 5
; CHECK-NEXT:    [[LOAD_8B427:%.*]] = load i8, ptr [[SRC_BACK8_B425]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B427]], ptr [[DST_BACK8_B426]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B428:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B429:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 6
; CHECK-NEXT:    [[LOAD_8B430:%.*]] = load i8, ptr [[SRC_BACK8_B428]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B430]], ptr [[DST_BACK8_B429]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B431:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B432:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 7
; CHECK-NEXT:    [[LOAD_8B433:%.*]] = load i8, ptr [[SRC_BACK8_B431]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B433]], ptr [[DST_BACK8_B432]], align 1
; CHECK-NEXT:    [[SRC_BACK1434:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 -1
; CHECK-NEXT:    [[DST_BACK1435:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE436:%.*]] = load i8, ptr [[SRC_BACK1434]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE436]], ptr [[DST_BACK1435]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_10308]]:
; CHECK-NEXT:    [[SRC_END437:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 10
; CHECK-NEXT:    [[DST_END438:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 10
; CHECK-NEXT:    [[SRC_BACK8439:%.*]] = getelementptr inbounds i8, ptr [[SRC_END437]], i64 -8
; CHECK-NEXT:    [[DST_BACK8440:%.*]] = getelementptr inbounds i8, ptr [[DST_END438]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H441:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H442:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 0
; CHECK-NEXT:    [[LOAD_2H443:%.*]] = load i16, ptr [[SRC_BACK8_H441]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H443]], ptr [[DST_BACK8_H442]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H444:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H445:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 2
; CHECK-NEXT:    [[LOAD_2H446:%.*]] = load i16, ptr [[SRC_BACK8_H444]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H446]], ptr [[DST_BACK8_H445]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H447:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H448:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 4
; CHECK-NEXT:    [[LOAD_2H449:%.*]] = load i16, ptr [[SRC_BACK8_H447]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H449]], ptr [[DST_BACK8_H448]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H450:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H451:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 6
; CHECK-NEXT:    [[LOAD_2H452:%.*]] = load i16, ptr [[SRC_BACK8_H450]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H452]], ptr [[DST_BACK8_H451]], align 2
; CHECK-NEXT:    [[SRC_BACK2453:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 -2
; CHECK-NEXT:    [[DST_BACK2454:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES455:%.*]] = load i16, ptr [[SRC_BACK2453]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES455]], ptr [[DST_BACK2454]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_11309]]:
; CHECK-NEXT:    [[SRC_END456:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 11
; CHECK-NEXT:    [[DST_END457:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 11
; CHECK-NEXT:    [[SRC_BACK8458:%.*]] = getelementptr inbounds i8, ptr [[SRC_END456]], i64 -8
; CHECK-NEXT:    [[DST_BACK8459:%.*]] = getelementptr inbounds i8, ptr [[DST_END457]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B460:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B461:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 0
; CHECK-NEXT:    [[LOAD_8B462:%.*]] = load i8, ptr [[SRC_BACK8_B460]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B462]], ptr [[DST_BACK8_B461]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B463:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B464:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 1
; CHECK-NEXT:    [[LOAD_8B465:%.*]] = load i8, ptr [[SRC_BACK8_B463]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B465]], ptr [[DST_BACK8_B464]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B466:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B467:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 2
; CHECK-NEXT:    [[LOAD_8B468:%.*]] = load i8, ptr [[SRC_BACK8_B466]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B468]], ptr [[DST_BACK8_B467]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B469:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B470:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 3
; CHECK-NEXT:    [[LOAD_8B471:%.*]] = load i8, ptr [[SRC_BACK8_B469]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B471]], ptr [[DST_BACK8_B470]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B472:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B473:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 4
; CHECK-NEXT:    [[LOAD_8B474:%.*]] = load i8, ptr [[SRC_BACK8_B472]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B474]], ptr [[DST_BACK8_B473]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B475:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B476:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 5
; CHECK-NEXT:    [[LOAD_8B477:%.*]] = load i8, ptr [[SRC_BACK8_B475]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B477]], ptr [[DST_BACK8_B476]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B478:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B479:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 6
; CHECK-NEXT:    [[LOAD_8B480:%.*]] = load i8, ptr [[SRC_BACK8_B478]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B480]], ptr [[DST_BACK8_B479]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B481:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B482:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 7
; CHECK-NEXT:    [[LOAD_8B483:%.*]] = load i8, ptr [[SRC_BACK8_B481]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B483]], ptr [[DST_BACK8_B482]], align 1
; CHECK-NEXT:    [[SRC_BACK2484:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 -2
; CHECK-NEXT:    [[DST_BACK2485:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B486:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B487:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 0
; CHECK-NEXT:    [[LOAD_2B488:%.*]] = load i8, ptr [[SRC_BACK2_B486]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B488]], ptr [[DST_BACK2_B487]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B489:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B490:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 1
; CHECK-NEXT:    [[LOAD_2B491:%.*]] = load i8, ptr [[SRC_BACK2_B489]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B491]], ptr [[DST_BACK2_B490]], align 1
; CHECK-NEXT:    [[SRC_BACK1492:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 -1
; CHECK-NEXT:    [[DST_BACK1493:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE494:%.*]] = load i8, ptr [[SRC_BACK1492]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE494]], ptr [[DST_BACK1493]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_12310]]:
; CHECK-NEXT:    [[SRC_END495:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 12
; CHECK-NEXT:    [[DST_END496:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 12
; CHECK-NEXT:    [[SRC_BACK8497:%.*]] = getelementptr inbounds i8, ptr [[SRC_END495]], i64 -8
; CHECK-NEXT:    [[DST_BACK8498:%.*]] = getelementptr inbounds i8, ptr [[DST_END496]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_W499:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 0
; CHECK-NEXT:    [[DST_BACK8_W500:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 0
; CHECK-NEXT:    [[LOAD_4W501:%.*]] = load i32, ptr [[SRC_BACK8_W499]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W501]], ptr [[DST_BACK8_W500]], align 4
; CHECK-NEXT:    [[SRC_BACK8_W502:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 4
; CHECK-NEXT:    [[DST_BACK8_W503:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 4
; CHECK-NEXT:    [[LOAD_4W504:%.*]] = load i32, ptr [[SRC_BACK8_W502]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W504]], ptr [[DST_BACK8_W503]], align 4
; CHECK-NEXT:    [[SRC_BACK4505:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 -4
; CHECK-NEXT:    [[DST_BACK4506:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES507:%.*]] = load i32, ptr [[SRC_BACK4505]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES507]], ptr [[DST_BACK4506]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_13311]]:
; CHECK-NEXT:    [[SRC_END508:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 13
; CHECK-NEXT:    [[DST_END509:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 13
; CHECK-NEXT:    [[SRC_BACK8510:%.*]] = getelementptr inbounds i8, ptr [[SRC_END508]], i64 -8
; CHECK-NEXT:    [[DST_BACK8511:%.*]] = getelementptr inbounds i8, ptr [[DST_END509]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B512:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B513:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 0
; CHECK-NEXT:    [[LOAD_8B514:%.*]] = load i8, ptr [[SRC_BACK8_B512]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B514]], ptr [[DST_BACK8_B513]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B515:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B516:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 1
; CHECK-NEXT:    [[LOAD_8B517:%.*]] = load i8, ptr [[SRC_BACK8_B515]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B517]], ptr [[DST_BACK8_B516]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B518:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B519:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 2
; CHECK-NEXT:    [[LOAD_8B520:%.*]] = load i8, ptr [[SRC_BACK8_B518]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B520]], ptr [[DST_BACK8_B519]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B521:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B522:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 3
; CHECK-NEXT:    [[LOAD_8B523:%.*]] = load i8, ptr [[SRC_BACK8_B521]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B523]], ptr [[DST_BACK8_B522]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B524:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B525:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 4
; CHECK-NEXT:    [[LOAD_8B526:%.*]] = load i8, ptr [[SRC_BACK8_B524]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B526]], ptr [[DST_BACK8_B525]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B527:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B528:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 5
; CHECK-NEXT:    [[LOAD_8B529:%.*]] = load i8, ptr [[SRC_BACK8_B527]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B529]], ptr [[DST_BACK8_B528]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B530:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B531:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 6
; CHECK-NEXT:    [[LOAD_8B532:%.*]] = load i8, ptr [[SRC_BACK8_B530]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B532]], ptr [[DST_BACK8_B531]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B533:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B534:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 7
; CHECK-NEXT:    [[LOAD_8B535:%.*]] = load i8, ptr [[SRC_BACK8_B533]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B535]], ptr [[DST_BACK8_B534]], align 1
; CHECK-NEXT:    [[SRC_BACK4536:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 -4
; CHECK-NEXT:    [[DST_BACK4537:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B538:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B539:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 0
; CHECK-NEXT:    [[LOAD_4B540:%.*]] = load i8, ptr [[SRC_BACK4_B538]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B540]], ptr [[DST_BACK4_B539]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B541:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B542:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 1
; CHECK-NEXT:    [[LOAD_4B543:%.*]] = load i8, ptr [[SRC_BACK4_B541]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B543]], ptr [[DST_BACK4_B542]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B544:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B545:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 2
; CHECK-NEXT:    [[LOAD_4B546:%.*]] = load i8, ptr [[SRC_BACK4_B544]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B546]], ptr [[DST_BACK4_B545]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B547:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B548:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 3
; CHECK-NEXT:    [[LOAD_4B549:%.*]] = load i8, ptr [[SRC_BACK4_B547]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B549]], ptr [[DST_BACK4_B548]], align 1
; CHECK-NEXT:    [[SRC_BACK1550:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 -1
; CHECK-NEXT:    [[DST_BACK1551:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE552:%.*]] = load i8, ptr [[SRC_BACK1550]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE552]], ptr [[DST_BACK1551]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_14312]]:
; CHECK-NEXT:    [[SRC_END553:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 14
; CHECK-NEXT:    [[DST_END554:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 14
; CHECK-NEXT:    [[SRC_BACK8555:%.*]] = getelementptr inbounds i8, ptr [[SRC_END553]], i64 -8
; CHECK-NEXT:    [[DST_BACK8556:%.*]] = getelementptr inbounds i8, ptr [[DST_END554]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H557:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H558:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 0
; CHECK-NEXT:    [[LOAD_2H559:%.*]] = load i16, ptr [[SRC_BACK8_H557]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H559]], ptr [[DST_BACK8_H558]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H560:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H561:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 2
; CHECK-NEXT:    [[LOAD_2H562:%.*]] = load i16, ptr [[SRC_BACK8_H560]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H562]], ptr [[DST_BACK8_H561]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H563:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H564:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 4
; CHECK-NEXT:    [[LOAD_2H565:%.*]] = load i16, ptr [[SRC_BACK8_H563]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H565]], ptr [[DST_BACK8_H564]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H566:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H567:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 6
; CHECK-NEXT:    [[LOAD_2H568:%.*]] = load i16, ptr [[SRC_BACK8_H566]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H568]], ptr [[DST_BACK8_H567]], align 2
; CHECK-NEXT:    [[SRC_BACK4569:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 -4
; CHECK-NEXT:    [[DST_BACK4570:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H571:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H572:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 0
; CHECK-NEXT:    [[LOAD_2H4573:%.*]] = load i16, ptr [[SRC_BACK4_H571]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4573]], ptr [[DST_BACK4_H572]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H574:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H575:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 2
; CHECK-NEXT:    [[LOAD_2H4576:%.*]] = load i16, ptr [[SRC_BACK4_H574]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4576]], ptr [[DST_BACK4_H575]], align 2
; CHECK-NEXT:    [[SRC_BACK2577:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 -2
; CHECK-NEXT:    [[DST_BACK2578:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES579:%.*]] = load i16, ptr [[SRC_BACK2577]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES579]], ptr [[DST_BACK2578]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_15313]]:
; CHECK-NEXT:    [[SRC_END580:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 15
; CHECK-NEXT:    [[DST_END581:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 15
; CHECK-NEXT:    [[SRC_BACK8582:%.*]] = getelementptr inbounds i8, ptr [[SRC_END580]], i64 -8
; CHECK-NEXT:    [[DST_BACK8583:%.*]] = getelementptr inbounds i8, ptr [[DST_END581]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B584:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B585:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 0
; CHECK-NEXT:    [[LOAD_8B586:%.*]] = load i8, ptr [[SRC_BACK8_B584]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B586]], ptr [[DST_BACK8_B585]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B587:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B588:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 1
; CHECK-NEXT:    [[LOAD_8B589:%.*]] = load i8, ptr [[SRC_BACK8_B587]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B589]], ptr [[DST_BACK8_B588]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B590:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B591:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 2
; CHECK-NEXT:    [[LOAD_8B592:%.*]] = load i8, ptr [[SRC_BACK8_B590]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B592]], ptr [[DST_BACK8_B591]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B593:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B594:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 3
; CHECK-NEXT:    [[LOAD_8B595:%.*]] = load i8, ptr [[SRC_BACK8_B593]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B595]], ptr [[DST_BACK8_B594]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B596:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B597:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 4
; CHECK-NEXT:    [[LOAD_8B598:%.*]] = load i8, ptr [[SRC_BACK8_B596]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B598]], ptr [[DST_BACK8_B597]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B599:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B600:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 5
; CHECK-NEXT:    [[LOAD_8B601:%.*]] = load i8, ptr [[SRC_BACK8_B599]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B601]], ptr [[DST_BACK8_B600]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B602:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B603:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 6
; CHECK-NEXT:    [[LOAD_8B604:%.*]] = load i8, ptr [[SRC_BACK8_B602]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B604]], ptr [[DST_BACK8_B603]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B605:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B606:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 7
; CHECK-NEXT:    [[LOAD_8B607:%.*]] = load i8, ptr [[SRC_BACK8_B605]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B607]], ptr [[DST_BACK8_B606]], align 1
; CHECK-NEXT:    [[SRC_BACK4608:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 -4
; CHECK-NEXT:    [[DST_BACK4609:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B610:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B611:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 0
; CHECK-NEXT:    [[LOAD_4B612:%.*]] = load i8, ptr [[SRC_BACK4_B610]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B612]], ptr [[DST_BACK4_B611]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B613:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B614:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 1
; CHECK-NEXT:    [[LOAD_4B615:%.*]] = load i8, ptr [[SRC_BACK4_B613]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B615]], ptr [[DST_BACK4_B614]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B616:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B617:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 2
; CHECK-NEXT:    [[LOAD_4B618:%.*]] = load i8, ptr [[SRC_BACK4_B616]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B618]], ptr [[DST_BACK4_B617]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B619:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B620:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 3
; CHECK-NEXT:    [[LOAD_4B621:%.*]] = load i8, ptr [[SRC_BACK4_B619]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B621]], ptr [[DST_BACK4_B620]], align 1
; CHECK-NEXT:    [[SRC_BACK2622:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 -2
; CHECK-NEXT:    [[DST_BACK2623:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B624:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B625:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 0
; CHECK-NEXT:    [[LOAD_2B626:%.*]] = load i8, ptr [[SRC_BACK2_B624]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B626]], ptr [[DST_BACK2_B625]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B627:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B628:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 1
; CHECK-NEXT:    [[LOAD_2B629:%.*]] = load i8, ptr [[SRC_BACK2_B627]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B629]], ptr [[DST_BACK2_B628]], align 1
; CHECK-NEXT:    [[SRC_BACK1630:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 -1
; CHECK-NEXT:    [[DST_BACK1631:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE632:%.*]] = load i8, ptr [[SRC_BACK1630]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE632]], ptr [[DST_BACK1631]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[PROCESS_BLOCKS16]]:
; CHECK-NEXT:    [[BLOCKS16_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS16290]], 16
; CHECK-NEXT:    [[SIZE_MINUS_REMAINDER:%.*]] = sub i32 [[SIZE]], [[REMAINDER]]
; CHECK-NEXT:    [[BLOCKS16_REGION_START:%.*]] = sub i32 [[SIZE_MINUS_REMAINDER]], [[BLOCKS16_TOTAL_SIZE]]
; CHECK-NEXT:    br label %[[BLOCKS16_HEADER:.*]]
; CHECK:       [[BLOCKS16_HEADER]]:
; CHECK-NEXT:    [[CURRENT_BLOCKS16:%.*]] = phi i32 [ [[BLOCKS16290]], %[[PROCESS_BLOCKS16]] ], [ [[NEW_BLOCKS16:%.*]], %[[BLOCKS16_BODY:.*]] ]
; CHECK-NEXT:    [[HAS_MORE_BLOCKS16:%.*]] = icmp ne i32 [[CURRENT_BLOCKS16]], 0
; CHECK-NEXT:    br i1 [[HAS_MORE_BLOCKS16]], label %[[BLOCKS16_BODY]], label %[[BLOCKS16_EXIT:.*]]
; CHECK:       [[BLOCKS16_BODY]]:
; CHECK-NEXT:    [[BLOCK_INDEX:%.*]] = sub i32 [[CURRENT_BLOCKS16]], 1
; CHECK-NEXT:    [[BLOCK_OFFSET:%.*]] = mul i32 [[BLOCK_INDEX]], 16
; CHECK-NEXT:    [[CURRENT_BLOCK_START:%.*]] = add i32 [[BLOCKS16_REGION_START]], [[BLOCK_OFFSET]]
; CHECK-NEXT:    [[CURRENT_DST_OFFSET1:%.*]] = add i32 [[CURRENT_BLOCK_START]], 0
; CHECK-NEXT:    [[CURRENT_DST_OFFSET:%.*]] = add i32 [[CURRENT_BLOCK_START]], 8
; CHECK-NEXT:    [[CURRENT_SRC:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[CURRENT_DST_OFFSET1]]
; CHECK-NEXT:    [[CURRENT_DST:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[CURRENT_DST_OFFSET]]
; CHECK-NEXT:    [[SRC16_HIGH634:%.*]] = getelementptr inbounds i8, ptr [[CURRENT_SRC]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M635:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH634]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC636:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M635]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR637:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M635]], 1
; CHECK-NEXT:    [[VLDL64IP_M638:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR637]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC639:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M638]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR640:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M638]], 1
; CHECK-NEXT:    [[VSTH64IP_M641:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC636]], ptr [[CURRENT_DST]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M642:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC639]], ptr [[VSTH64IP_M641]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV643:%.*]] = getelementptr inbounds i8, ptr [[CURRENT_SRC]], i64 -16
; CHECK-NEXT:    [[NEW_BLOCKS16]] = sub i32 [[CURRENT_BLOCKS16]], 1
; CHECK-NEXT:    br label %[[BLOCKS16_HEADER]]
; CHECK:       [[BLOCKS16_EXIT]]:
; CHECK-NEXT:    br label %[[STEP3_BLOCKS128]]
; CHECK:       [[PROCESS_BLOCKS128]]:
; CHECK-NEXT:    [[BLOCKS16_TOTAL_SIZE638:%.*]] = mul i32 [[BLOCKS16290]], 16
; CHECK-NEXT:    [[BLOCKS128_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS128]], 128
; CHECK-NEXT:    [[SIZE_MINUS_REMAINDER639:%.*]] = sub i32 [[SIZE]], [[REMAINDER]]
; CHECK-NEXT:    [[MINUS_BLOCKS16:%.*]] = sub i32 [[SIZE_MINUS_REMAINDER639]], [[BLOCKS16_TOTAL_SIZE638]]
; CHECK-NEXT:    [[BLOCKS128_REGION_START:%.*]] = sub i32 [[MINUS_BLOCKS16]], [[BLOCKS128_TOTAL_SIZE]]
; CHECK-NEXT:    br label %[[BLOCKS128_HEADER:.*]]
; CHECK:       [[BLOCKS128_HEADER]]:
; CHECK-NEXT:    [[CURRENT_BLOCKS128:%.*]] = phi i32 [ [[BLOCKS128]], %[[PROCESS_BLOCKS128]] ], [ [[NEW_BLOCKS128:%.*]], %[[BLOCKS128_BODY:.*]] ]
; CHECK-NEXT:    [[HAS_MORE_BLOCKS128:%.*]] = icmp ne i32 [[CURRENT_BLOCKS128]], 0
; CHECK-NEXT:    br i1 [[HAS_MORE_BLOCKS128]], label %[[BLOCKS128_BODY]], label %[[BLOCKS128_EXIT:.*]]
; CHECK:       [[BLOCKS128_BODY]]:
; CHECK-NEXT:    [[BLOCK_INDEX640:%.*]] = sub i32 [[CURRENT_BLOCKS128]], 1
; CHECK-NEXT:    [[BLOCK_OFFSET641:%.*]] = mul i32 [[BLOCK_INDEX640]], 128
; CHECK-NEXT:    [[CURRENT_BLOCK_START642:%.*]] = add i32 [[BLOCKS128_REGION_START]], [[BLOCK_OFFSET641]]
; CHECK-NEXT:    [[CURRENT_BLOCK_DST_END8:%.*]] = add i32 [[CURRENT_BLOCK_START642]], 112
; CHECK-NEXT:    [[CURRENT_BLOCK_DST_END9:%.*]] = add i32 [[CURRENT_BLOCK_START642]], 120
; CHECK-NEXT:    [[BLOCK128_SRC_END:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[CURRENT_BLOCK_DST_END8]]
; CHECK-NEXT:    [[BLOCK128_DST_END:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[CURRENT_BLOCK_DST_END9]]
; CHECK-NEXT:    [[SRC16_HIGH649:%.*]] = getelementptr inbounds i8, ptr [[BLOCK128_SRC_END]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M650:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH649]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC651:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M650]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR652:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M650]], 1
; CHECK-NEXT:    [[VLDL64IP_M653:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR652]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC654:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M653]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR655:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M653]], 1
; CHECK-NEXT:    [[VSTH64IP_M656:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC651]], ptr [[BLOCK128_DST_END]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M657:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC654]], ptr [[VSTH64IP_M656]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV658:%.*]] = getelementptr inbounds i8, ptr [[BLOCK128_SRC_END]], i64 -16
; CHECK-NEXT:    [[SRC16_HIGH659:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV658]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M660:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH659]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC661:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M660]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR662:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M660]], 1
; CHECK-NEXT:    [[VLDL64IP_M663:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR662]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC664:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M663]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR665:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M663]], 1
; CHECK-NEXT:    [[VSTH64IP_M666:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC661]], ptr [[VSTL64IP_M657]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M667:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC664]], ptr [[VSTH64IP_M666]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV668:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV658]], i64 -16
; CHECK-NEXT:    [[SRC16_HIGH669:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV668]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M670:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH669]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC671:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M670]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR672:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M670]], 1
; CHECK-NEXT:    [[VLDL64IP_M673:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR672]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC674:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M673]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR675:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M673]], 1
; CHECK-NEXT:    [[VSTH64IP_M676:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC671]], ptr [[VSTL64IP_M667]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M677:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC674]], ptr [[VSTH64IP_M676]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV678:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV668]], i64 -16
; CHECK-NEXT:    [[SRC16_HIGH679:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV678]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M680:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH679]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC681:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M680]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR682:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M680]], 1
; CHECK-NEXT:    [[VLDL64IP_M683:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR682]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC684:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M683]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR685:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M683]], 1
; CHECK-NEXT:    [[VSTH64IP_M686:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC681]], ptr [[VSTL64IP_M677]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M687:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC684]], ptr [[VSTH64IP_M686]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV688:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV678]], i64 -16
; CHECK-NEXT:    [[SRC16_HIGH689:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV688]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M690:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH689]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC691:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M690]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR692:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M690]], 1
; CHECK-NEXT:    [[VLDL64IP_M693:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR692]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC694:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M693]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR695:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M693]], 1
; CHECK-NEXT:    [[VSTH64IP_M696:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC691]], ptr [[VSTL64IP_M687]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M697:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC694]], ptr [[VSTH64IP_M696]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV698:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV688]], i64 -16
; CHECK-NEXT:    [[SRC16_HIGH699:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV698]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M700:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH699]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC701:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M700]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR702:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M700]], 1
; CHECK-NEXT:    [[VLDL64IP_M703:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR702]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC704:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M703]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR705:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M703]], 1
; CHECK-NEXT:    [[VSTH64IP_M706:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC701]], ptr [[VSTL64IP_M697]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M707:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC704]], ptr [[VSTH64IP_M706]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV708:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV698]], i64 -16
; CHECK-NEXT:    [[SRC16_HIGH709:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV708]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M710:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH709]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC711:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M710]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR712:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M710]], 1
; CHECK-NEXT:    [[VLDL64IP_M713:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR712]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC714:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M713]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR715:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M713]], 1
; CHECK-NEXT:    [[VSTH64IP_M716:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC711]], ptr [[VSTL64IP_M707]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M717:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC714]], ptr [[VSTH64IP_M716]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV718:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV708]], i64 -16
; CHECK-NEXT:    [[SRC16_HIGH719:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV718]], i64 8
; CHECK-NEXT:    [[VLDH64IP_M720:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[SRC16_HIGH719]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC721:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M720]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR722:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M720]], 1
; CHECK-NEXT:    [[VLDL64IP_M723:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR722]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC724:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M723]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR725:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M723]], 1
; CHECK-NEXT:    [[VSTH64IP_M726:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[VLDH64IP_M_VEC721]], ptr [[VSTL64IP_M717]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M727:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[VLDL64IP_M_VEC724]], ptr [[VSTH64IP_M726]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[SRC16_PREV728:%.*]] = getelementptr inbounds i8, ptr [[SRC16_PREV718]], i64 -16
; CHECK-NEXT:    [[NEW_BLOCKS128]] = sub i32 [[CURRENT_BLOCKS128]], 1
; CHECK-NEXT:    br label %[[BLOCKS128_HEADER]]
; CHECK:       [[BLOCKS128_EXIT]]:
; CHECK-NEXT:    br label %[[LARGE_EXIT]]
;
entry:
  tail call void @llvm.memmove.p0.p0.i32(ptr align 8 %a, ptr align 16 %b, i32 %size, i1 false)
  ret void
}

; dst8/src8: paired 64-bit vld/vst
define void @test_var_dst8_src8(ptr align 8 %a, ptr align 8 %b, i32 %size) {
;
; CHECK-LABEL: define void @test_var_dst8_src8(
; CHECK-SAME: ptr align 8 [[A:%.*]], ptr align 8 [[B:%.*]], i32 [[SIZE:%.*]]) #[[ATTR0]] {
; CHECK-NEXT:  [[ENTRY:.*:]]
; CHECK-NEXT:    [[IS_SMALL:%.*]] = icmp ult i32 [[SIZE]], 16
; CHECK-NEXT:    br i1 [[IS_SMALL]], label %[[SMALL_DIRECT:.*]], label %[[LARGE_DISPATCH:.*]]
; CHECK:       [[SMALL_DIRECT]]:
; CHECK-NEXT:    call void @llvm.memmove.p0.p0.i32(ptr align 8 [[A]], ptr align 8 [[B]], i32 [[SIZE]], i1 false), !riscv.esp32p4.memmove.no_reprocess [[META0]]
; CHECK-NEXT:    br label %[[MEMMOVE_REST:.*]]
; CHECK:       [[LARGE_DISPATCH]]:
; CHECK-NEXT:    [[TMP0:%.*]] = ptrtoint ptr [[A]] to i32
; CHECK-NEXT:    [[TMP1:%.*]] = ptrtoint ptr [[B]] to i32
; CHECK-NEXT:    [[DST_LT_SRC:%.*]] = icmp ult i32 [[TMP0]], [[TMP1]]
; CHECK-NEXT:    br i1 [[DST_LT_SRC]], label %[[FORWARD_COPY:.*]], label %[[BACKWARD_COPY:.*]]
; CHECK:       [[FORWARD_COPY]]:
; CHECK-NEXT:    call void @llvm.memmove.p0.p0.i32(ptr align 8 [[A]], ptr align 8 [[B]], i32 [[SIZE]], i1 false), !riscv.esp32p4.memmove.no_reprocess [[META0]]
; CHECK-NEXT:    br label %[[MEMMOVE_REST]]
; CHECK:       [[BACKWARD_COPY]]:
; CHECK-NEXT:    [[IS_MEDIUM:%.*]] = icmp ult i32 [[SIZE]], 128
; CHECK-NEXT:    br i1 [[IS_MEDIUM]], label %[[MEDIUM_BACKWARD:.*]], label %[[LARGE_BACKWARD:.*]]
; CHECK:       [[MEMMOVE_REST]]:
; CHECK-NEXT:    ret void
; CHECK:       [[MEDIUM_BACKWARD]]:
; CHECK-NEXT:    [[REMAINDER16:%.*]] = urem i32 [[SIZE]], 16
; CHECK-NEXT:    [[BLOCKS16:%.*]] = udiv i32 [[SIZE]], 16
; CHECK-NEXT:    [[SRC_END:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[SIZE]]
; CHECK-NEXT:    [[DST_END:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[SIZE]]
; CHECK-NEXT:    [[HAS_REMAINDER:%.*]] = icmp ne i32 [[REMAINDER16]], 0
; CHECK-NEXT:    br i1 [[HAS_REMAINDER]], label %[[MEDIUM_REMAINDER:.*]], label %[[MEDIUM_BLOCKS16:.*]]
; CHECK:       [[LARGE_BACKWARD]]:
; CHECK-NEXT:    [[BLOCKS128:%.*]] = udiv i32 [[SIZE]], 128
; CHECK-NEXT:    [[REM128:%.*]] = urem i32 [[SIZE]], 128
; CHECK-NEXT:    [[BLOCKS16290:%.*]] = udiv i32 [[REM128]], 16
; CHECK-NEXT:    [[REMAINDER:%.*]] = urem i32 [[REM128]], 16
; CHECK-NEXT:    [[HAS_REMAINDER291:%.*]] = icmp ne i32 [[REMAINDER]], 0
; CHECK-NEXT:    br i1 [[HAS_REMAINDER291]], label %[[STEP1_REMAINDER:.*]], label %[[STEP2_BLOCKS16:.*]]
; CHECK:       [[BACKWARD_EXIT:.*]]:
; CHECK-NEXT:    br label %[[MEMMOVE_REST]]
; CHECK:       [[MEDIUM_REMAINDER]]:
; CHECK-NEXT:    [[TMP2:%.*]] = sub i32 0, [[REMAINDER16]]
; CHECK-NEXT:    [[REMAINDER_SRC:%.*]] = getelementptr inbounds i8, ptr [[SRC_END]], i32 [[TMP2]]
; CHECK-NEXT:    [[TMP3:%.*]] = sub i32 0, [[REMAINDER16]]
; CHECK-NEXT:    [[REMAINDER_DST:%.*]] = getelementptr inbounds i8, ptr [[DST_END]], i32 [[TMP3]]
; CHECK-NEXT:    switch i32 [[REMAINDER16]], label %[[SMALL_BACK_DEFAULT:.*]] [
; CHECK-NEXT:      i32 0, label %[[SMALL_BACK_CASE_0:.*]]
; CHECK-NEXT:      i32 1, label %[[SMALL_BACK_CASE_1:.*]]
; CHECK-NEXT:      i32 2, label %[[SMALL_BACK_CASE_2:.*]]
; CHECK-NEXT:      i32 3, label %[[SMALL_BACK_CASE_3:.*]]
; CHECK-NEXT:      i32 4, label %[[SMALL_BACK_CASE_4:.*]]
; CHECK-NEXT:      i32 5, label %[[SMALL_BACK_CASE_5:.*]]
; CHECK-NEXT:      i32 6, label %[[SMALL_BACK_CASE_6:.*]]
; CHECK-NEXT:      i32 7, label %[[SMALL_BACK_CASE_7:.*]]
; CHECK-NEXT:      i32 8, label %[[SMALL_BACK_CASE_8:.*]]
; CHECK-NEXT:      i32 9, label %[[SMALL_BACK_CASE_9:.*]]
; CHECK-NEXT:      i32 10, label %[[SMALL_BACK_CASE_10:.*]]
; CHECK-NEXT:      i32 11, label %[[SMALL_BACK_CASE_11:.*]]
; CHECK-NEXT:      i32 12, label %[[SMALL_BACK_CASE_12:.*]]
; CHECK-NEXT:      i32 13, label %[[SMALL_BACK_CASE_13:.*]]
; CHECK-NEXT:      i32 14, label %[[SMALL_BACK_CASE_14:.*]]
; CHECK-NEXT:      i32 15, label %[[SMALL_BACK_CASE_15:.*]]
; CHECK-NEXT:    ]
; CHECK:       [[MEDIUM_BLOCKS16]]:
; CHECK-NEXT:    [[HAS_BLOCKS16:%.*]] = icmp ne i32 [[BLOCKS16]], 0
; CHECK-NEXT:    [[BLOCKS_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS16]], 16
; CHECK-NEXT:    [[LAST_BLOCK_START:%.*]] = sub i32 [[BLOCKS_TOTAL_SIZE]], 16
; CHECK-NEXT:    [[TMP4:%.*]] = add i32 [[LAST_BLOCK_START]], 8
; CHECK-NEXT:    [[TMP5:%.*]] = add i32 [[LAST_BLOCK_START]], 8
; CHECK-NEXT:    [[INITIAL_SRC_ADDR:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[TMP4]]
; CHECK-NEXT:    [[INITIAL_DST_ADDR:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[TMP5]]
; CHECK-NEXT:    br i1 [[HAS_BLOCKS16]], label %[[SIMD_LOOP:.*]], label %[[BACKWARD_EXIT]]
; CHECK:       [[SMALL_BACK_EXIT:.*]]:
; CHECK-NEXT:    br label %[[MEDIUM_BLOCKS16]]
; CHECK:       [[SMALL_BACK_DEFAULT]]:
; CHECK-NEXT:    unreachable
; CHECK:       [[SMALL_BACK_CASE_0]]:
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_1]]:
; CHECK-NEXT:    [[SRC_END1:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 1
; CHECK-NEXT:    [[DST_END2:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 1
; CHECK-NEXT:    [[SRC_BACK1:%.*]] = getelementptr inbounds i8, ptr [[SRC_END1]], i64 -1
; CHECK-NEXT:    [[DST_BACK1:%.*]] = getelementptr inbounds i8, ptr [[DST_END2]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE:%.*]] = load i8, ptr [[SRC_BACK1]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE]], ptr [[DST_BACK1]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_2]]:
; CHECK-NEXT:    [[SRC_END3:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 2
; CHECK-NEXT:    [[DST_END4:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 2
; CHECK-NEXT:    [[SRC_BACK2:%.*]] = getelementptr inbounds i8, ptr [[SRC_END3]], i64 -2
; CHECK-NEXT:    [[DST_BACK2:%.*]] = getelementptr inbounds i8, ptr [[DST_END4]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES:%.*]] = load i16, ptr [[SRC_BACK2]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES]], ptr [[DST_BACK2]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_3]]:
; CHECK-NEXT:    [[SRC_END5:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 3
; CHECK-NEXT:    [[DST_END6:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 3
; CHECK-NEXT:    [[SRC_BACK27:%.*]] = getelementptr inbounds i8, ptr [[SRC_END5]], i64 -2
; CHECK-NEXT:    [[DST_BACK28:%.*]] = getelementptr inbounds i8, ptr [[DST_END6]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 0
; CHECK-NEXT:    [[LOAD_2B:%.*]] = load i8, ptr [[SRC_BACK2_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B]], ptr [[DST_BACK2_B]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B9:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B10:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 1
; CHECK-NEXT:    [[LOAD_2B11:%.*]] = load i8, ptr [[SRC_BACK2_B9]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B11]], ptr [[DST_BACK2_B10]], align 1
; CHECK-NEXT:    [[SRC_BACK112:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK27]], i64 -1
; CHECK-NEXT:    [[DST_BACK113:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK28]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE14:%.*]] = load i8, ptr [[SRC_BACK112]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE14]], ptr [[DST_BACK113]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_4]]:
; CHECK-NEXT:    [[SRC_END15:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 4
; CHECK-NEXT:    [[DST_END16:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 4
; CHECK-NEXT:    [[SRC_BACK4:%.*]] = getelementptr inbounds i8, ptr [[SRC_END15]], i64 -4
; CHECK-NEXT:    [[DST_BACK4:%.*]] = getelementptr inbounds i8, ptr [[DST_END16]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES:%.*]] = load i32, ptr [[SRC_BACK4]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES]], ptr [[DST_BACK4]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_5]]:
; CHECK-NEXT:    [[SRC_END17:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 5
; CHECK-NEXT:    [[DST_END18:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 5
; CHECK-NEXT:    [[SRC_BACK419:%.*]] = getelementptr inbounds i8, ptr [[SRC_END17]], i64 -4
; CHECK-NEXT:    [[DST_BACK420:%.*]] = getelementptr inbounds i8, ptr [[DST_END18]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 0
; CHECK-NEXT:    [[LOAD_4B:%.*]] = load i8, ptr [[SRC_BACK4_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B]], ptr [[DST_BACK4_B]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B21:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B22:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 1
; CHECK-NEXT:    [[LOAD_4B23:%.*]] = load i8, ptr [[SRC_BACK4_B21]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B23]], ptr [[DST_BACK4_B22]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B24:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B25:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 2
; CHECK-NEXT:    [[LOAD_4B26:%.*]] = load i8, ptr [[SRC_BACK4_B24]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B26]], ptr [[DST_BACK4_B25]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B27:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B28:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 3
; CHECK-NEXT:    [[LOAD_4B29:%.*]] = load i8, ptr [[SRC_BACK4_B27]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B29]], ptr [[DST_BACK4_B28]], align 1
; CHECK-NEXT:    [[SRC_BACK130:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK419]], i64 -1
; CHECK-NEXT:    [[DST_BACK131:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK420]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE32:%.*]] = load i8, ptr [[SRC_BACK130]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE32]], ptr [[DST_BACK131]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_6]]:
; CHECK-NEXT:    [[SRC_END33:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 6
; CHECK-NEXT:    [[DST_END34:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 6
; CHECK-NEXT:    [[SRC_BACK435:%.*]] = getelementptr inbounds i8, ptr [[SRC_END33]], i64 -4
; CHECK-NEXT:    [[DST_BACK436:%.*]] = getelementptr inbounds i8, ptr [[DST_END34]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 0
; CHECK-NEXT:    [[LOAD_2H4:%.*]] = load i16, ptr [[SRC_BACK4_H]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4]], ptr [[DST_BACK4_H]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H37:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H38:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 2
; CHECK-NEXT:    [[LOAD_2H439:%.*]] = load i16, ptr [[SRC_BACK4_H37]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H439]], ptr [[DST_BACK4_H38]], align 2
; CHECK-NEXT:    [[SRC_BACK240:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK435]], i64 -2
; CHECK-NEXT:    [[DST_BACK241:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK436]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES42:%.*]] = load i16, ptr [[SRC_BACK240]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES42]], ptr [[DST_BACK241]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_7]]:
; CHECK-NEXT:    [[SRC_END43:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 7
; CHECK-NEXT:    [[DST_END44:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 7
; CHECK-NEXT:    [[SRC_BACK445:%.*]] = getelementptr inbounds i8, ptr [[SRC_END43]], i64 -4
; CHECK-NEXT:    [[DST_BACK446:%.*]] = getelementptr inbounds i8, ptr [[DST_END44]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B47:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B48:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 0
; CHECK-NEXT:    [[LOAD_4B49:%.*]] = load i8, ptr [[SRC_BACK4_B47]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B49]], ptr [[DST_BACK4_B48]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B50:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B51:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 1
; CHECK-NEXT:    [[LOAD_4B52:%.*]] = load i8, ptr [[SRC_BACK4_B50]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B52]], ptr [[DST_BACK4_B51]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B53:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B54:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 2
; CHECK-NEXT:    [[LOAD_4B55:%.*]] = load i8, ptr [[SRC_BACK4_B53]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B55]], ptr [[DST_BACK4_B54]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B56:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B57:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 3
; CHECK-NEXT:    [[LOAD_4B58:%.*]] = load i8, ptr [[SRC_BACK4_B56]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B58]], ptr [[DST_BACK4_B57]], align 1
; CHECK-NEXT:    [[SRC_BACK259:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK445]], i64 -2
; CHECK-NEXT:    [[DST_BACK260:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK446]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B61:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B62:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 0
; CHECK-NEXT:    [[LOAD_2B63:%.*]] = load i8, ptr [[SRC_BACK2_B61]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B63]], ptr [[DST_BACK2_B62]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B64:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B65:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 1
; CHECK-NEXT:    [[LOAD_2B66:%.*]] = load i8, ptr [[SRC_BACK2_B64]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B66]], ptr [[DST_BACK2_B65]], align 1
; CHECK-NEXT:    [[SRC_BACK167:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK259]], i64 -1
; CHECK-NEXT:    [[DST_BACK168:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK260]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE69:%.*]] = load i8, ptr [[SRC_BACK167]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE69]], ptr [[DST_BACK168]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_8]]:
; CHECK-NEXT:    [[SRC_END70:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 8
; CHECK-NEXT:    [[DST_END71:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 8
; CHECK-NEXT:    [[SRC_BACK8:%.*]] = getelementptr inbounds i8, ptr [[SRC_END70]], i64 -8
; CHECK-NEXT:    [[DST_BACK8:%.*]] = getelementptr inbounds i8, ptr [[DST_END71]], i64 -8
; CHECK-NEXT:    [[LOAD_8BYTES:%.*]] = load i64, ptr [[SRC_BACK8]], align 8
; CHECK-NEXT:    store i64 [[LOAD_8BYTES]], ptr [[DST_BACK8]], align 8
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_9]]:
; CHECK-NEXT:    [[SRC_END72:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 9
; CHECK-NEXT:    [[DST_END73:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 9
; CHECK-NEXT:    [[SRC_BACK874:%.*]] = getelementptr inbounds i8, ptr [[SRC_END72]], i64 -8
; CHECK-NEXT:    [[DST_BACK875:%.*]] = getelementptr inbounds i8, ptr [[DST_END73]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 0
; CHECK-NEXT:    [[LOAD_8B:%.*]] = load i8, ptr [[SRC_BACK8_B]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B]], ptr [[DST_BACK8_B]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B76:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B77:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 1
; CHECK-NEXT:    [[LOAD_8B78:%.*]] = load i8, ptr [[SRC_BACK8_B76]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B78]], ptr [[DST_BACK8_B77]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B79:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B80:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 2
; CHECK-NEXT:    [[LOAD_8B81:%.*]] = load i8, ptr [[SRC_BACK8_B79]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B81]], ptr [[DST_BACK8_B80]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B82:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B83:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 3
; CHECK-NEXT:    [[LOAD_8B84:%.*]] = load i8, ptr [[SRC_BACK8_B82]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B84]], ptr [[DST_BACK8_B83]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B85:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B86:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 4
; CHECK-NEXT:    [[LOAD_8B87:%.*]] = load i8, ptr [[SRC_BACK8_B85]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B87]], ptr [[DST_BACK8_B86]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B88:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B89:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 5
; CHECK-NEXT:    [[LOAD_8B90:%.*]] = load i8, ptr [[SRC_BACK8_B88]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B90]], ptr [[DST_BACK8_B89]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B91:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B92:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 6
; CHECK-NEXT:    [[LOAD_8B93:%.*]] = load i8, ptr [[SRC_BACK8_B91]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B93]], ptr [[DST_BACK8_B92]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B94:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B95:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 7
; CHECK-NEXT:    [[LOAD_8B96:%.*]] = load i8, ptr [[SRC_BACK8_B94]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B96]], ptr [[DST_BACK8_B95]], align 1
; CHECK-NEXT:    [[SRC_BACK197:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK874]], i64 -1
; CHECK-NEXT:    [[DST_BACK198:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK875]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE99:%.*]] = load i8, ptr [[SRC_BACK197]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE99]], ptr [[DST_BACK198]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_10]]:
; CHECK-NEXT:    [[SRC_END100:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 10
; CHECK-NEXT:    [[DST_END101:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 10
; CHECK-NEXT:    [[SRC_BACK8102:%.*]] = getelementptr inbounds i8, ptr [[SRC_END100]], i64 -8
; CHECK-NEXT:    [[DST_BACK8103:%.*]] = getelementptr inbounds i8, ptr [[DST_END101]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 0
; CHECK-NEXT:    [[LOAD_2H:%.*]] = load i16, ptr [[SRC_BACK8_H]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H]], ptr [[DST_BACK8_H]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H104:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H105:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 2
; CHECK-NEXT:    [[LOAD_2H106:%.*]] = load i16, ptr [[SRC_BACK8_H104]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H106]], ptr [[DST_BACK8_H105]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H107:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H108:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 4
; CHECK-NEXT:    [[LOAD_2H109:%.*]] = load i16, ptr [[SRC_BACK8_H107]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H109]], ptr [[DST_BACK8_H108]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H110:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H111:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 6
; CHECK-NEXT:    [[LOAD_2H112:%.*]] = load i16, ptr [[SRC_BACK8_H110]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H112]], ptr [[DST_BACK8_H111]], align 2
; CHECK-NEXT:    [[SRC_BACK2113:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8102]], i64 -2
; CHECK-NEXT:    [[DST_BACK2114:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8103]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES115:%.*]] = load i16, ptr [[SRC_BACK2113]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES115]], ptr [[DST_BACK2114]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_11]]:
; CHECK-NEXT:    [[SRC_END116:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 11
; CHECK-NEXT:    [[DST_END117:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 11
; CHECK-NEXT:    [[SRC_BACK8118:%.*]] = getelementptr inbounds i8, ptr [[SRC_END116]], i64 -8
; CHECK-NEXT:    [[DST_BACK8119:%.*]] = getelementptr inbounds i8, ptr [[DST_END117]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B120:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B121:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 0
; CHECK-NEXT:    [[LOAD_8B122:%.*]] = load i8, ptr [[SRC_BACK8_B120]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B122]], ptr [[DST_BACK8_B121]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B123:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B124:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 1
; CHECK-NEXT:    [[LOAD_8B125:%.*]] = load i8, ptr [[SRC_BACK8_B123]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B125]], ptr [[DST_BACK8_B124]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B126:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B127:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 2
; CHECK-NEXT:    [[LOAD_8B128:%.*]] = load i8, ptr [[SRC_BACK8_B126]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B128]], ptr [[DST_BACK8_B127]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B129:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B130:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 3
; CHECK-NEXT:    [[LOAD_8B131:%.*]] = load i8, ptr [[SRC_BACK8_B129]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B131]], ptr [[DST_BACK8_B130]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B132:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B133:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 4
; CHECK-NEXT:    [[LOAD_8B134:%.*]] = load i8, ptr [[SRC_BACK8_B132]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B134]], ptr [[DST_BACK8_B133]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B135:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B136:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 5
; CHECK-NEXT:    [[LOAD_8B137:%.*]] = load i8, ptr [[SRC_BACK8_B135]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B137]], ptr [[DST_BACK8_B136]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B138:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B139:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 6
; CHECK-NEXT:    [[LOAD_8B140:%.*]] = load i8, ptr [[SRC_BACK8_B138]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B140]], ptr [[DST_BACK8_B139]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B141:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B142:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 7
; CHECK-NEXT:    [[LOAD_8B143:%.*]] = load i8, ptr [[SRC_BACK8_B141]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B143]], ptr [[DST_BACK8_B142]], align 1
; CHECK-NEXT:    [[SRC_BACK2144:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8118]], i64 -2
; CHECK-NEXT:    [[DST_BACK2145:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8119]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B146:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B147:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 0
; CHECK-NEXT:    [[LOAD_2B148:%.*]] = load i8, ptr [[SRC_BACK2_B146]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B148]], ptr [[DST_BACK2_B147]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B149:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B150:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 1
; CHECK-NEXT:    [[LOAD_2B151:%.*]] = load i8, ptr [[SRC_BACK2_B149]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B151]], ptr [[DST_BACK2_B150]], align 1
; CHECK-NEXT:    [[SRC_BACK1152:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2144]], i64 -1
; CHECK-NEXT:    [[DST_BACK1153:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2145]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE154:%.*]] = load i8, ptr [[SRC_BACK1152]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE154]], ptr [[DST_BACK1153]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_12]]:
; CHECK-NEXT:    [[SRC_END155:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 12
; CHECK-NEXT:    [[DST_END156:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 12
; CHECK-NEXT:    [[SRC_BACK8157:%.*]] = getelementptr inbounds i8, ptr [[SRC_END155]], i64 -8
; CHECK-NEXT:    [[DST_BACK8158:%.*]] = getelementptr inbounds i8, ptr [[DST_END156]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_W:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 0
; CHECK-NEXT:    [[DST_BACK8_W:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 0
; CHECK-NEXT:    [[LOAD_4W:%.*]] = load i32, ptr [[SRC_BACK8_W]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W]], ptr [[DST_BACK8_W]], align 4
; CHECK-NEXT:    [[SRC_BACK8_W159:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 4
; CHECK-NEXT:    [[DST_BACK8_W160:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 4
; CHECK-NEXT:    [[LOAD_4W161:%.*]] = load i32, ptr [[SRC_BACK8_W159]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W161]], ptr [[DST_BACK8_W160]], align 4
; CHECK-NEXT:    [[SRC_BACK4162:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8157]], i64 -4
; CHECK-NEXT:    [[DST_BACK4163:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8158]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES164:%.*]] = load i32, ptr [[SRC_BACK4162]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES164]], ptr [[DST_BACK4163]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_13]]:
; CHECK-NEXT:    [[SRC_END165:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 13
; CHECK-NEXT:    [[DST_END166:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 13
; CHECK-NEXT:    [[SRC_BACK8167:%.*]] = getelementptr inbounds i8, ptr [[SRC_END165]], i64 -8
; CHECK-NEXT:    [[DST_BACK8168:%.*]] = getelementptr inbounds i8, ptr [[DST_END166]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B169:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B170:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 0
; CHECK-NEXT:    [[LOAD_8B171:%.*]] = load i8, ptr [[SRC_BACK8_B169]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B171]], ptr [[DST_BACK8_B170]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B172:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B173:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 1
; CHECK-NEXT:    [[LOAD_8B174:%.*]] = load i8, ptr [[SRC_BACK8_B172]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B174]], ptr [[DST_BACK8_B173]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B175:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B176:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 2
; CHECK-NEXT:    [[LOAD_8B177:%.*]] = load i8, ptr [[SRC_BACK8_B175]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B177]], ptr [[DST_BACK8_B176]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B178:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B179:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 3
; CHECK-NEXT:    [[LOAD_8B180:%.*]] = load i8, ptr [[SRC_BACK8_B178]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B180]], ptr [[DST_BACK8_B179]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B181:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B182:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 4
; CHECK-NEXT:    [[LOAD_8B183:%.*]] = load i8, ptr [[SRC_BACK8_B181]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B183]], ptr [[DST_BACK8_B182]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B184:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B185:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 5
; CHECK-NEXT:    [[LOAD_8B186:%.*]] = load i8, ptr [[SRC_BACK8_B184]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B186]], ptr [[DST_BACK8_B185]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B187:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B188:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 6
; CHECK-NEXT:    [[LOAD_8B189:%.*]] = load i8, ptr [[SRC_BACK8_B187]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B189]], ptr [[DST_BACK8_B188]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B190:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B191:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 7
; CHECK-NEXT:    [[LOAD_8B192:%.*]] = load i8, ptr [[SRC_BACK8_B190]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B192]], ptr [[DST_BACK8_B191]], align 1
; CHECK-NEXT:    [[SRC_BACK4193:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8167]], i64 -4
; CHECK-NEXT:    [[DST_BACK4194:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8168]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B195:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B196:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 0
; CHECK-NEXT:    [[LOAD_4B197:%.*]] = load i8, ptr [[SRC_BACK4_B195]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B197]], ptr [[DST_BACK4_B196]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B198:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B199:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 1
; CHECK-NEXT:    [[LOAD_4B200:%.*]] = load i8, ptr [[SRC_BACK4_B198]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B200]], ptr [[DST_BACK4_B199]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B201:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B202:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 2
; CHECK-NEXT:    [[LOAD_4B203:%.*]] = load i8, ptr [[SRC_BACK4_B201]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B203]], ptr [[DST_BACK4_B202]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B204:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B205:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 3
; CHECK-NEXT:    [[LOAD_4B206:%.*]] = load i8, ptr [[SRC_BACK4_B204]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B206]], ptr [[DST_BACK4_B205]], align 1
; CHECK-NEXT:    [[SRC_BACK1207:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4193]], i64 -1
; CHECK-NEXT:    [[DST_BACK1208:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4194]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE209:%.*]] = load i8, ptr [[SRC_BACK1207]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE209]], ptr [[DST_BACK1208]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_14]]:
; CHECK-NEXT:    [[SRC_END210:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 14
; CHECK-NEXT:    [[DST_END211:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 14
; CHECK-NEXT:    [[SRC_BACK8212:%.*]] = getelementptr inbounds i8, ptr [[SRC_END210]], i64 -8
; CHECK-NEXT:    [[DST_BACK8213:%.*]] = getelementptr inbounds i8, ptr [[DST_END211]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H214:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H215:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 0
; CHECK-NEXT:    [[LOAD_2H216:%.*]] = load i16, ptr [[SRC_BACK8_H214]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H216]], ptr [[DST_BACK8_H215]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H217:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H218:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 2
; CHECK-NEXT:    [[LOAD_2H219:%.*]] = load i16, ptr [[SRC_BACK8_H217]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H219]], ptr [[DST_BACK8_H218]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H220:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H221:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 4
; CHECK-NEXT:    [[LOAD_2H222:%.*]] = load i16, ptr [[SRC_BACK8_H220]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H222]], ptr [[DST_BACK8_H221]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H223:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H224:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 6
; CHECK-NEXT:    [[LOAD_2H225:%.*]] = load i16, ptr [[SRC_BACK8_H223]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H225]], ptr [[DST_BACK8_H224]], align 2
; CHECK-NEXT:    [[SRC_BACK4226:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8212]], i64 -4
; CHECK-NEXT:    [[DST_BACK4227:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8213]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H228:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H229:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 0
; CHECK-NEXT:    [[LOAD_2H4230:%.*]] = load i16, ptr [[SRC_BACK4_H228]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4230]], ptr [[DST_BACK4_H229]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H231:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H232:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 2
; CHECK-NEXT:    [[LOAD_2H4233:%.*]] = load i16, ptr [[SRC_BACK4_H231]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4233]], ptr [[DST_BACK4_H232]], align 2
; CHECK-NEXT:    [[SRC_BACK2234:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4226]], i64 -2
; CHECK-NEXT:    [[DST_BACK2235:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4227]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES236:%.*]] = load i16, ptr [[SRC_BACK2234]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES236]], ptr [[DST_BACK2235]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SMALL_BACK_CASE_15]]:
; CHECK-NEXT:    [[SRC_END237:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC]], i64 15
; CHECK-NEXT:    [[DST_END238:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST]], i64 15
; CHECK-NEXT:    [[SRC_BACK8239:%.*]] = getelementptr inbounds i8, ptr [[SRC_END237]], i64 -8
; CHECK-NEXT:    [[DST_BACK8240:%.*]] = getelementptr inbounds i8, ptr [[DST_END238]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B241:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B242:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 0
; CHECK-NEXT:    [[LOAD_8B243:%.*]] = load i8, ptr [[SRC_BACK8_B241]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B243]], ptr [[DST_BACK8_B242]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B244:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B245:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 1
; CHECK-NEXT:    [[LOAD_8B246:%.*]] = load i8, ptr [[SRC_BACK8_B244]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B246]], ptr [[DST_BACK8_B245]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B247:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B248:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 2
; CHECK-NEXT:    [[LOAD_8B249:%.*]] = load i8, ptr [[SRC_BACK8_B247]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B249]], ptr [[DST_BACK8_B248]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B250:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B251:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 3
; CHECK-NEXT:    [[LOAD_8B252:%.*]] = load i8, ptr [[SRC_BACK8_B250]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B252]], ptr [[DST_BACK8_B251]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B253:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B254:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 4
; CHECK-NEXT:    [[LOAD_8B255:%.*]] = load i8, ptr [[SRC_BACK8_B253]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B255]], ptr [[DST_BACK8_B254]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B256:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B257:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 5
; CHECK-NEXT:    [[LOAD_8B258:%.*]] = load i8, ptr [[SRC_BACK8_B256]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B258]], ptr [[DST_BACK8_B257]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B259:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B260:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 6
; CHECK-NEXT:    [[LOAD_8B261:%.*]] = load i8, ptr [[SRC_BACK8_B259]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B261]], ptr [[DST_BACK8_B260]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B262:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B263:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 7
; CHECK-NEXT:    [[LOAD_8B264:%.*]] = load i8, ptr [[SRC_BACK8_B262]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B264]], ptr [[DST_BACK8_B263]], align 1
; CHECK-NEXT:    [[SRC_BACK4265:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8239]], i64 -4
; CHECK-NEXT:    [[DST_BACK4266:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8240]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B267:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B268:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 0
; CHECK-NEXT:    [[LOAD_4B269:%.*]] = load i8, ptr [[SRC_BACK4_B267]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B269]], ptr [[DST_BACK4_B268]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B270:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B271:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 1
; CHECK-NEXT:    [[LOAD_4B272:%.*]] = load i8, ptr [[SRC_BACK4_B270]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B272]], ptr [[DST_BACK4_B271]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B273:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B274:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 2
; CHECK-NEXT:    [[LOAD_4B275:%.*]] = load i8, ptr [[SRC_BACK4_B273]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B275]], ptr [[DST_BACK4_B274]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B276:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B277:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 3
; CHECK-NEXT:    [[LOAD_4B278:%.*]] = load i8, ptr [[SRC_BACK4_B276]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B278]], ptr [[DST_BACK4_B277]], align 1
; CHECK-NEXT:    [[SRC_BACK2279:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4265]], i64 -2
; CHECK-NEXT:    [[DST_BACK2280:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4266]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B281:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B282:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 0
; CHECK-NEXT:    [[LOAD_2B283:%.*]] = load i8, ptr [[SRC_BACK2_B281]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B283]], ptr [[DST_BACK2_B282]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B284:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B285:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 1
; CHECK-NEXT:    [[LOAD_2B286:%.*]] = load i8, ptr [[SRC_BACK2_B284]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B286]], ptr [[DST_BACK2_B285]], align 1
; CHECK-NEXT:    [[SRC_BACK1287:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2279]], i64 -1
; CHECK-NEXT:    [[DST_BACK1288:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2280]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE289:%.*]] = load i8, ptr [[SRC_BACK1287]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE289]], ptr [[DST_BACK1288]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT]]
; CHECK:       [[SIMD_LOOP]]:
; CHECK-NEXT:    [[BLOCK_COUNTER:%.*]] = phi i32 [ [[BLOCKS16]], %[[MEDIUM_BLOCKS16]] ], [ [[NEW_COUNTER:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[CURRENT_SRC_ADDR:%.*]] = phi ptr [ [[INITIAL_SRC_ADDR]], %[[MEDIUM_BLOCKS16]] ], [ [[VLDL64IP_M_NEXTPTR:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[CURRENT_DST_ADDR:%.*]] = phi ptr [ [[INITIAL_DST_ADDR]], %[[MEDIUM_BLOCKS16]] ], [ [[VSTL64IP_M:%.*]], %[[SIMD_LOOP]] ]
; CHECK-NEXT:    [[VLDH64IP_M:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[CURRENT_SRC_ADDR]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M]], 1
; CHECK-NEXT:    [[VLDL64IP_M:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M]], 1
; CHECK-NEXT:    [[TMP6:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC]], <8 x i8> [[VLDH64IP_M_VEC]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP7:%.*]] = shufflevector <16 x i8> [[TMP6]], <16 x i8> [[TMP6]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP8:%.*]] = shufflevector <16 x i8> [[TMP6]], <16 x i8> [[TMP6]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP7]], ptr [[CURRENT_DST_ADDR]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP8]], ptr [[VSTH64IP_M]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[NEW_COUNTER]] = sub i32 [[BLOCK_COUNTER]], 1
; CHECK-NEXT:    [[CONTINUE:%.*]] = icmp ne i32 [[NEW_COUNTER]], 0
; CHECK-NEXT:    br i1 [[CONTINUE]], label %[[SIMD_LOOP]], label %[[BACKWARD_EXIT]]
; CHECK:       [[STEP1_REMAINDER]]:
; CHECK-NEXT:    [[SRC_END292:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[SIZE]]
; CHECK-NEXT:    [[DST_END293:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[SIZE]]
; CHECK-NEXT:    [[TMP9:%.*]] = sub i32 0, [[REMAINDER]]
; CHECK-NEXT:    [[REMAINDER_SRC294:%.*]] = getelementptr inbounds i8, ptr [[SRC_END292]], i32 [[TMP9]]
; CHECK-NEXT:    [[TMP10:%.*]] = sub i32 0, [[REMAINDER]]
; CHECK-NEXT:    [[REMAINDER_DST295:%.*]] = getelementptr inbounds i8, ptr [[DST_END293]], i32 [[TMP10]]
; CHECK-NEXT:    switch i32 [[REMAINDER]], label %[[SMALL_BACK_DEFAULT297:.*]] [
; CHECK-NEXT:      i32 0, label %[[SMALL_BACK_CASE_0298:.*]]
; CHECK-NEXT:      i32 1, label %[[SMALL_BACK_CASE_1299:.*]]
; CHECK-NEXT:      i32 2, label %[[SMALL_BACK_CASE_2300:.*]]
; CHECK-NEXT:      i32 3, label %[[SMALL_BACK_CASE_3301:.*]]
; CHECK-NEXT:      i32 4, label %[[SMALL_BACK_CASE_4302:.*]]
; CHECK-NEXT:      i32 5, label %[[SMALL_BACK_CASE_5303:.*]]
; CHECK-NEXT:      i32 6, label %[[SMALL_BACK_CASE_6304:.*]]
; CHECK-NEXT:      i32 7, label %[[SMALL_BACK_CASE_7305:.*]]
; CHECK-NEXT:      i32 8, label %[[SMALL_BACK_CASE_8306:.*]]
; CHECK-NEXT:      i32 9, label %[[SMALL_BACK_CASE_9307:.*]]
; CHECK-NEXT:      i32 10, label %[[SMALL_BACK_CASE_10308:.*]]
; CHECK-NEXT:      i32 11, label %[[SMALL_BACK_CASE_11309:.*]]
; CHECK-NEXT:      i32 12, label %[[SMALL_BACK_CASE_12310:.*]]
; CHECK-NEXT:      i32 13, label %[[SMALL_BACK_CASE_13311:.*]]
; CHECK-NEXT:      i32 14, label %[[SMALL_BACK_CASE_14312:.*]]
; CHECK-NEXT:      i32 15, label %[[SMALL_BACK_CASE_15313:.*]]
; CHECK-NEXT:    ]
; CHECK:       [[STEP2_BLOCKS16]]:
; CHECK-NEXT:    [[HAS_BLOCKS16633:%.*]] = icmp ne i32 [[BLOCKS16290]], 0
; CHECK-NEXT:    br i1 [[HAS_BLOCKS16633]], label %[[PROCESS_BLOCKS16:.*]], label %[[STEP3_BLOCKS128:.*]]
; CHECK:       [[STEP3_BLOCKS128]]:
; CHECK-NEXT:    [[HAS_BLOCKS128:%.*]] = icmp ne i32 [[BLOCKS128]], 0
; CHECK-NEXT:    br i1 [[HAS_BLOCKS128]], label %[[PROCESS_BLOCKS128:.*]], label %[[LARGE_EXIT:.*]]
; CHECK:       [[LARGE_EXIT]]:
; CHECK-NEXT:    br label %[[BACKWARD_EXIT]]
; CHECK:       [[SMALL_BACK_EXIT296:.*]]:
; CHECK-NEXT:    br label %[[STEP2_BLOCKS16]]
; CHECK:       [[SMALL_BACK_DEFAULT297]]:
; CHECK-NEXT:    unreachable
; CHECK:       [[SMALL_BACK_CASE_0298]]:
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_1299]]:
; CHECK-NEXT:    [[SRC_END314:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 1
; CHECK-NEXT:    [[DST_END315:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 1
; CHECK-NEXT:    [[SRC_BACK1316:%.*]] = getelementptr inbounds i8, ptr [[SRC_END314]], i64 -1
; CHECK-NEXT:    [[DST_BACK1317:%.*]] = getelementptr inbounds i8, ptr [[DST_END315]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE318:%.*]] = load i8, ptr [[SRC_BACK1316]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE318]], ptr [[DST_BACK1317]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_2300]]:
; CHECK-NEXT:    [[SRC_END319:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 2
; CHECK-NEXT:    [[DST_END320:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 2
; CHECK-NEXT:    [[SRC_BACK2321:%.*]] = getelementptr inbounds i8, ptr [[SRC_END319]], i64 -2
; CHECK-NEXT:    [[DST_BACK2322:%.*]] = getelementptr inbounds i8, ptr [[DST_END320]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES323:%.*]] = load i16, ptr [[SRC_BACK2321]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES323]], ptr [[DST_BACK2322]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_3301]]:
; CHECK-NEXT:    [[SRC_END324:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 3
; CHECK-NEXT:    [[DST_END325:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 3
; CHECK-NEXT:    [[SRC_BACK2326:%.*]] = getelementptr inbounds i8, ptr [[SRC_END324]], i64 -2
; CHECK-NEXT:    [[DST_BACK2327:%.*]] = getelementptr inbounds i8, ptr [[DST_END325]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B328:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B329:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 0
; CHECK-NEXT:    [[LOAD_2B330:%.*]] = load i8, ptr [[SRC_BACK2_B328]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B330]], ptr [[DST_BACK2_B329]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B331:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B332:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 1
; CHECK-NEXT:    [[LOAD_2B333:%.*]] = load i8, ptr [[SRC_BACK2_B331]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B333]], ptr [[DST_BACK2_B332]], align 1
; CHECK-NEXT:    [[SRC_BACK1334:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2326]], i64 -1
; CHECK-NEXT:    [[DST_BACK1335:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2327]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE336:%.*]] = load i8, ptr [[SRC_BACK1334]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE336]], ptr [[DST_BACK1335]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_4302]]:
; CHECK-NEXT:    [[SRC_END337:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 4
; CHECK-NEXT:    [[DST_END338:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 4
; CHECK-NEXT:    [[SRC_BACK4339:%.*]] = getelementptr inbounds i8, ptr [[SRC_END337]], i64 -4
; CHECK-NEXT:    [[DST_BACK4340:%.*]] = getelementptr inbounds i8, ptr [[DST_END338]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES341:%.*]] = load i32, ptr [[SRC_BACK4339]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES341]], ptr [[DST_BACK4340]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_5303]]:
; CHECK-NEXT:    [[SRC_END342:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 5
; CHECK-NEXT:    [[DST_END343:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 5
; CHECK-NEXT:    [[SRC_BACK4344:%.*]] = getelementptr inbounds i8, ptr [[SRC_END342]], i64 -4
; CHECK-NEXT:    [[DST_BACK4345:%.*]] = getelementptr inbounds i8, ptr [[DST_END343]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B346:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B347:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 0
; CHECK-NEXT:    [[LOAD_4B348:%.*]] = load i8, ptr [[SRC_BACK4_B346]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B348]], ptr [[DST_BACK4_B347]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B349:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B350:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 1
; CHECK-NEXT:    [[LOAD_4B351:%.*]] = load i8, ptr [[SRC_BACK4_B349]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B351]], ptr [[DST_BACK4_B350]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B352:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B353:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 2
; CHECK-NEXT:    [[LOAD_4B354:%.*]] = load i8, ptr [[SRC_BACK4_B352]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B354]], ptr [[DST_BACK4_B353]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B355:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B356:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 3
; CHECK-NEXT:    [[LOAD_4B357:%.*]] = load i8, ptr [[SRC_BACK4_B355]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B357]], ptr [[DST_BACK4_B356]], align 1
; CHECK-NEXT:    [[SRC_BACK1358:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4344]], i64 -1
; CHECK-NEXT:    [[DST_BACK1359:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4345]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE360:%.*]] = load i8, ptr [[SRC_BACK1358]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE360]], ptr [[DST_BACK1359]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_6304]]:
; CHECK-NEXT:    [[SRC_END361:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 6
; CHECK-NEXT:    [[DST_END362:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 6
; CHECK-NEXT:    [[SRC_BACK4363:%.*]] = getelementptr inbounds i8, ptr [[SRC_END361]], i64 -4
; CHECK-NEXT:    [[DST_BACK4364:%.*]] = getelementptr inbounds i8, ptr [[DST_END362]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H365:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H366:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 0
; CHECK-NEXT:    [[LOAD_2H4367:%.*]] = load i16, ptr [[SRC_BACK4_H365]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4367]], ptr [[DST_BACK4_H366]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H368:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H369:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 2
; CHECK-NEXT:    [[LOAD_2H4370:%.*]] = load i16, ptr [[SRC_BACK4_H368]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4370]], ptr [[DST_BACK4_H369]], align 2
; CHECK-NEXT:    [[SRC_BACK2371:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4363]], i64 -2
; CHECK-NEXT:    [[DST_BACK2372:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4364]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES373:%.*]] = load i16, ptr [[SRC_BACK2371]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES373]], ptr [[DST_BACK2372]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_7305]]:
; CHECK-NEXT:    [[SRC_END374:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 7
; CHECK-NEXT:    [[DST_END375:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 7
; CHECK-NEXT:    [[SRC_BACK4376:%.*]] = getelementptr inbounds i8, ptr [[SRC_END374]], i64 -4
; CHECK-NEXT:    [[DST_BACK4377:%.*]] = getelementptr inbounds i8, ptr [[DST_END375]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B378:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B379:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 0
; CHECK-NEXT:    [[LOAD_4B380:%.*]] = load i8, ptr [[SRC_BACK4_B378]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B380]], ptr [[DST_BACK4_B379]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B381:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B382:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 1
; CHECK-NEXT:    [[LOAD_4B383:%.*]] = load i8, ptr [[SRC_BACK4_B381]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B383]], ptr [[DST_BACK4_B382]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B384:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B385:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 2
; CHECK-NEXT:    [[LOAD_4B386:%.*]] = load i8, ptr [[SRC_BACK4_B384]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B386]], ptr [[DST_BACK4_B385]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B387:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B388:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 3
; CHECK-NEXT:    [[LOAD_4B389:%.*]] = load i8, ptr [[SRC_BACK4_B387]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B389]], ptr [[DST_BACK4_B388]], align 1
; CHECK-NEXT:    [[SRC_BACK2390:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4376]], i64 -2
; CHECK-NEXT:    [[DST_BACK2391:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4377]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B392:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B393:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 0
; CHECK-NEXT:    [[LOAD_2B394:%.*]] = load i8, ptr [[SRC_BACK2_B392]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B394]], ptr [[DST_BACK2_B393]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B395:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B396:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 1
; CHECK-NEXT:    [[LOAD_2B397:%.*]] = load i8, ptr [[SRC_BACK2_B395]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B397]], ptr [[DST_BACK2_B396]], align 1
; CHECK-NEXT:    [[SRC_BACK1398:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2390]], i64 -1
; CHECK-NEXT:    [[DST_BACK1399:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2391]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE400:%.*]] = load i8, ptr [[SRC_BACK1398]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE400]], ptr [[DST_BACK1399]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_8306]]:
; CHECK-NEXT:    [[SRC_END401:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 8
; CHECK-NEXT:    [[DST_END402:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 8
; CHECK-NEXT:    [[SRC_BACK8403:%.*]] = getelementptr inbounds i8, ptr [[SRC_END401]], i64 -8
; CHECK-NEXT:    [[DST_BACK8404:%.*]] = getelementptr inbounds i8, ptr [[DST_END402]], i64 -8
; CHECK-NEXT:    [[LOAD_8BYTES405:%.*]] = load i64, ptr [[SRC_BACK8403]], align 8
; CHECK-NEXT:    store i64 [[LOAD_8BYTES405]], ptr [[DST_BACK8404]], align 8
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_9307]]:
; CHECK-NEXT:    [[SRC_END406:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 9
; CHECK-NEXT:    [[DST_END407:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 9
; CHECK-NEXT:    [[SRC_BACK8408:%.*]] = getelementptr inbounds i8, ptr [[SRC_END406]], i64 -8
; CHECK-NEXT:    [[DST_BACK8409:%.*]] = getelementptr inbounds i8, ptr [[DST_END407]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B410:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B411:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 0
; CHECK-NEXT:    [[LOAD_8B412:%.*]] = load i8, ptr [[SRC_BACK8_B410]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B412]], ptr [[DST_BACK8_B411]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B413:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B414:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 1
; CHECK-NEXT:    [[LOAD_8B415:%.*]] = load i8, ptr [[SRC_BACK8_B413]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B415]], ptr [[DST_BACK8_B414]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B416:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B417:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 2
; CHECK-NEXT:    [[LOAD_8B418:%.*]] = load i8, ptr [[SRC_BACK8_B416]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B418]], ptr [[DST_BACK8_B417]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B419:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B420:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 3
; CHECK-NEXT:    [[LOAD_8B421:%.*]] = load i8, ptr [[SRC_BACK8_B419]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B421]], ptr [[DST_BACK8_B420]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B422:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B423:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 4
; CHECK-NEXT:    [[LOAD_8B424:%.*]] = load i8, ptr [[SRC_BACK8_B422]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B424]], ptr [[DST_BACK8_B423]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B425:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B426:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 5
; CHECK-NEXT:    [[LOAD_8B427:%.*]] = load i8, ptr [[SRC_BACK8_B425]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B427]], ptr [[DST_BACK8_B426]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B428:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B429:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 6
; CHECK-NEXT:    [[LOAD_8B430:%.*]] = load i8, ptr [[SRC_BACK8_B428]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B430]], ptr [[DST_BACK8_B429]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B431:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B432:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 7
; CHECK-NEXT:    [[LOAD_8B433:%.*]] = load i8, ptr [[SRC_BACK8_B431]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B433]], ptr [[DST_BACK8_B432]], align 1
; CHECK-NEXT:    [[SRC_BACK1434:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8408]], i64 -1
; CHECK-NEXT:    [[DST_BACK1435:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8409]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE436:%.*]] = load i8, ptr [[SRC_BACK1434]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE436]], ptr [[DST_BACK1435]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_10308]]:
; CHECK-NEXT:    [[SRC_END437:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 10
; CHECK-NEXT:    [[DST_END438:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 10
; CHECK-NEXT:    [[SRC_BACK8439:%.*]] = getelementptr inbounds i8, ptr [[SRC_END437]], i64 -8
; CHECK-NEXT:    [[DST_BACK8440:%.*]] = getelementptr inbounds i8, ptr [[DST_END438]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H441:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H442:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 0
; CHECK-NEXT:    [[LOAD_2H443:%.*]] = load i16, ptr [[SRC_BACK8_H441]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H443]], ptr [[DST_BACK8_H442]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H444:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H445:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 2
; CHECK-NEXT:    [[LOAD_2H446:%.*]] = load i16, ptr [[SRC_BACK8_H444]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H446]], ptr [[DST_BACK8_H445]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H447:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H448:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 4
; CHECK-NEXT:    [[LOAD_2H449:%.*]] = load i16, ptr [[SRC_BACK8_H447]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H449]], ptr [[DST_BACK8_H448]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H450:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H451:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 6
; CHECK-NEXT:    [[LOAD_2H452:%.*]] = load i16, ptr [[SRC_BACK8_H450]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H452]], ptr [[DST_BACK8_H451]], align 2
; CHECK-NEXT:    [[SRC_BACK2453:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8439]], i64 -2
; CHECK-NEXT:    [[DST_BACK2454:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8440]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES455:%.*]] = load i16, ptr [[SRC_BACK2453]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES455]], ptr [[DST_BACK2454]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_11309]]:
; CHECK-NEXT:    [[SRC_END456:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 11
; CHECK-NEXT:    [[DST_END457:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 11
; CHECK-NEXT:    [[SRC_BACK8458:%.*]] = getelementptr inbounds i8, ptr [[SRC_END456]], i64 -8
; CHECK-NEXT:    [[DST_BACK8459:%.*]] = getelementptr inbounds i8, ptr [[DST_END457]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B460:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B461:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 0
; CHECK-NEXT:    [[LOAD_8B462:%.*]] = load i8, ptr [[SRC_BACK8_B460]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B462]], ptr [[DST_BACK8_B461]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B463:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B464:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 1
; CHECK-NEXT:    [[LOAD_8B465:%.*]] = load i8, ptr [[SRC_BACK8_B463]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B465]], ptr [[DST_BACK8_B464]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B466:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B467:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 2
; CHECK-NEXT:    [[LOAD_8B468:%.*]] = load i8, ptr [[SRC_BACK8_B466]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B468]], ptr [[DST_BACK8_B467]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B469:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B470:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 3
; CHECK-NEXT:    [[LOAD_8B471:%.*]] = load i8, ptr [[SRC_BACK8_B469]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B471]], ptr [[DST_BACK8_B470]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B472:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B473:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 4
; CHECK-NEXT:    [[LOAD_8B474:%.*]] = load i8, ptr [[SRC_BACK8_B472]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B474]], ptr [[DST_BACK8_B473]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B475:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B476:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 5
; CHECK-NEXT:    [[LOAD_8B477:%.*]] = load i8, ptr [[SRC_BACK8_B475]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B477]], ptr [[DST_BACK8_B476]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B478:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B479:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 6
; CHECK-NEXT:    [[LOAD_8B480:%.*]] = load i8, ptr [[SRC_BACK8_B478]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B480]], ptr [[DST_BACK8_B479]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B481:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B482:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 7
; CHECK-NEXT:    [[LOAD_8B483:%.*]] = load i8, ptr [[SRC_BACK8_B481]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B483]], ptr [[DST_BACK8_B482]], align 1
; CHECK-NEXT:    [[SRC_BACK2484:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8458]], i64 -2
; CHECK-NEXT:    [[DST_BACK2485:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8459]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B486:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B487:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 0
; CHECK-NEXT:    [[LOAD_2B488:%.*]] = load i8, ptr [[SRC_BACK2_B486]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B488]], ptr [[DST_BACK2_B487]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B489:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B490:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 1
; CHECK-NEXT:    [[LOAD_2B491:%.*]] = load i8, ptr [[SRC_BACK2_B489]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B491]], ptr [[DST_BACK2_B490]], align 1
; CHECK-NEXT:    [[SRC_BACK1492:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2484]], i64 -1
; CHECK-NEXT:    [[DST_BACK1493:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2485]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE494:%.*]] = load i8, ptr [[SRC_BACK1492]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE494]], ptr [[DST_BACK1493]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_12310]]:
; CHECK-NEXT:    [[SRC_END495:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 12
; CHECK-NEXT:    [[DST_END496:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 12
; CHECK-NEXT:    [[SRC_BACK8497:%.*]] = getelementptr inbounds i8, ptr [[SRC_END495]], i64 -8
; CHECK-NEXT:    [[DST_BACK8498:%.*]] = getelementptr inbounds i8, ptr [[DST_END496]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_W499:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 0
; CHECK-NEXT:    [[DST_BACK8_W500:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 0
; CHECK-NEXT:    [[LOAD_4W501:%.*]] = load i32, ptr [[SRC_BACK8_W499]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W501]], ptr [[DST_BACK8_W500]], align 4
; CHECK-NEXT:    [[SRC_BACK8_W502:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 4
; CHECK-NEXT:    [[DST_BACK8_W503:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 4
; CHECK-NEXT:    [[LOAD_4W504:%.*]] = load i32, ptr [[SRC_BACK8_W502]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4W504]], ptr [[DST_BACK8_W503]], align 4
; CHECK-NEXT:    [[SRC_BACK4505:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8497]], i64 -4
; CHECK-NEXT:    [[DST_BACK4506:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8498]], i64 -4
; CHECK-NEXT:    [[LOAD_4BYTES507:%.*]] = load i32, ptr [[SRC_BACK4505]], align 4
; CHECK-NEXT:    store i32 [[LOAD_4BYTES507]], ptr [[DST_BACK4506]], align 4
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_13311]]:
; CHECK-NEXT:    [[SRC_END508:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 13
; CHECK-NEXT:    [[DST_END509:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 13
; CHECK-NEXT:    [[SRC_BACK8510:%.*]] = getelementptr inbounds i8, ptr [[SRC_END508]], i64 -8
; CHECK-NEXT:    [[DST_BACK8511:%.*]] = getelementptr inbounds i8, ptr [[DST_END509]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B512:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B513:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 0
; CHECK-NEXT:    [[LOAD_8B514:%.*]] = load i8, ptr [[SRC_BACK8_B512]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B514]], ptr [[DST_BACK8_B513]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B515:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B516:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 1
; CHECK-NEXT:    [[LOAD_8B517:%.*]] = load i8, ptr [[SRC_BACK8_B515]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B517]], ptr [[DST_BACK8_B516]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B518:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B519:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 2
; CHECK-NEXT:    [[LOAD_8B520:%.*]] = load i8, ptr [[SRC_BACK8_B518]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B520]], ptr [[DST_BACK8_B519]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B521:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B522:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 3
; CHECK-NEXT:    [[LOAD_8B523:%.*]] = load i8, ptr [[SRC_BACK8_B521]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B523]], ptr [[DST_BACK8_B522]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B524:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B525:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 4
; CHECK-NEXT:    [[LOAD_8B526:%.*]] = load i8, ptr [[SRC_BACK8_B524]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B526]], ptr [[DST_BACK8_B525]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B527:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B528:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 5
; CHECK-NEXT:    [[LOAD_8B529:%.*]] = load i8, ptr [[SRC_BACK8_B527]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B529]], ptr [[DST_BACK8_B528]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B530:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B531:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 6
; CHECK-NEXT:    [[LOAD_8B532:%.*]] = load i8, ptr [[SRC_BACK8_B530]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B532]], ptr [[DST_BACK8_B531]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B533:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B534:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 7
; CHECK-NEXT:    [[LOAD_8B535:%.*]] = load i8, ptr [[SRC_BACK8_B533]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B535]], ptr [[DST_BACK8_B534]], align 1
; CHECK-NEXT:    [[SRC_BACK4536:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8510]], i64 -4
; CHECK-NEXT:    [[DST_BACK4537:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8511]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B538:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B539:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 0
; CHECK-NEXT:    [[LOAD_4B540:%.*]] = load i8, ptr [[SRC_BACK4_B538]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B540]], ptr [[DST_BACK4_B539]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B541:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B542:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 1
; CHECK-NEXT:    [[LOAD_4B543:%.*]] = load i8, ptr [[SRC_BACK4_B541]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B543]], ptr [[DST_BACK4_B542]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B544:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B545:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 2
; CHECK-NEXT:    [[LOAD_4B546:%.*]] = load i8, ptr [[SRC_BACK4_B544]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B546]], ptr [[DST_BACK4_B545]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B547:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B548:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 3
; CHECK-NEXT:    [[LOAD_4B549:%.*]] = load i8, ptr [[SRC_BACK4_B547]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B549]], ptr [[DST_BACK4_B548]], align 1
; CHECK-NEXT:    [[SRC_BACK1550:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4536]], i64 -1
; CHECK-NEXT:    [[DST_BACK1551:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4537]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE552:%.*]] = load i8, ptr [[SRC_BACK1550]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE552]], ptr [[DST_BACK1551]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_14312]]:
; CHECK-NEXT:    [[SRC_END553:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 14
; CHECK-NEXT:    [[DST_END554:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 14
; CHECK-NEXT:    [[SRC_BACK8555:%.*]] = getelementptr inbounds i8, ptr [[SRC_END553]], i64 -8
; CHECK-NEXT:    [[DST_BACK8556:%.*]] = getelementptr inbounds i8, ptr [[DST_END554]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_H557:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 0
; CHECK-NEXT:    [[DST_BACK8_H558:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 0
; CHECK-NEXT:    [[LOAD_2H559:%.*]] = load i16, ptr [[SRC_BACK8_H557]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H559]], ptr [[DST_BACK8_H558]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H560:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 2
; CHECK-NEXT:    [[DST_BACK8_H561:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 2
; CHECK-NEXT:    [[LOAD_2H562:%.*]] = load i16, ptr [[SRC_BACK8_H560]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H562]], ptr [[DST_BACK8_H561]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H563:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 4
; CHECK-NEXT:    [[DST_BACK8_H564:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 4
; CHECK-NEXT:    [[LOAD_2H565:%.*]] = load i16, ptr [[SRC_BACK8_H563]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H565]], ptr [[DST_BACK8_H564]], align 2
; CHECK-NEXT:    [[SRC_BACK8_H566:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 6
; CHECK-NEXT:    [[DST_BACK8_H567:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 6
; CHECK-NEXT:    [[LOAD_2H568:%.*]] = load i16, ptr [[SRC_BACK8_H566]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H568]], ptr [[DST_BACK8_H567]], align 2
; CHECK-NEXT:    [[SRC_BACK4569:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8555]], i64 -4
; CHECK-NEXT:    [[DST_BACK4570:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8556]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_H571:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 0
; CHECK-NEXT:    [[DST_BACK4_H572:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 0
; CHECK-NEXT:    [[LOAD_2H4573:%.*]] = load i16, ptr [[SRC_BACK4_H571]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4573]], ptr [[DST_BACK4_H572]], align 2
; CHECK-NEXT:    [[SRC_BACK4_H574:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 2
; CHECK-NEXT:    [[DST_BACK4_H575:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 2
; CHECK-NEXT:    [[LOAD_2H4576:%.*]] = load i16, ptr [[SRC_BACK4_H574]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2H4576]], ptr [[DST_BACK4_H575]], align 2
; CHECK-NEXT:    [[SRC_BACK2577:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4569]], i64 -2
; CHECK-NEXT:    [[DST_BACK2578:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4570]], i64 -2
; CHECK-NEXT:    [[LOAD_2BYTES579:%.*]] = load i16, ptr [[SRC_BACK2577]], align 2
; CHECK-NEXT:    store i16 [[LOAD_2BYTES579]], ptr [[DST_BACK2578]], align 2
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[SMALL_BACK_CASE_15313]]:
; CHECK-NEXT:    [[SRC_END580:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_SRC294]], i64 15
; CHECK-NEXT:    [[DST_END581:%.*]] = getelementptr inbounds i8, ptr [[REMAINDER_DST295]], i64 15
; CHECK-NEXT:    [[SRC_BACK8582:%.*]] = getelementptr inbounds i8, ptr [[SRC_END580]], i64 -8
; CHECK-NEXT:    [[DST_BACK8583:%.*]] = getelementptr inbounds i8, ptr [[DST_END581]], i64 -8
; CHECK-NEXT:    [[SRC_BACK8_B584:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 0
; CHECK-NEXT:    [[DST_BACK8_B585:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 0
; CHECK-NEXT:    [[LOAD_8B586:%.*]] = load i8, ptr [[SRC_BACK8_B584]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B586]], ptr [[DST_BACK8_B585]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B587:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 1
; CHECK-NEXT:    [[DST_BACK8_B588:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 1
; CHECK-NEXT:    [[LOAD_8B589:%.*]] = load i8, ptr [[SRC_BACK8_B587]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B589]], ptr [[DST_BACK8_B588]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B590:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 2
; CHECK-NEXT:    [[DST_BACK8_B591:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 2
; CHECK-NEXT:    [[LOAD_8B592:%.*]] = load i8, ptr [[SRC_BACK8_B590]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B592]], ptr [[DST_BACK8_B591]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B593:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 3
; CHECK-NEXT:    [[DST_BACK8_B594:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 3
; CHECK-NEXT:    [[LOAD_8B595:%.*]] = load i8, ptr [[SRC_BACK8_B593]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B595]], ptr [[DST_BACK8_B594]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B596:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 4
; CHECK-NEXT:    [[DST_BACK8_B597:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 4
; CHECK-NEXT:    [[LOAD_8B598:%.*]] = load i8, ptr [[SRC_BACK8_B596]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B598]], ptr [[DST_BACK8_B597]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B599:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 5
; CHECK-NEXT:    [[DST_BACK8_B600:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 5
; CHECK-NEXT:    [[LOAD_8B601:%.*]] = load i8, ptr [[SRC_BACK8_B599]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B601]], ptr [[DST_BACK8_B600]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B602:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 6
; CHECK-NEXT:    [[DST_BACK8_B603:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 6
; CHECK-NEXT:    [[LOAD_8B604:%.*]] = load i8, ptr [[SRC_BACK8_B602]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B604]], ptr [[DST_BACK8_B603]], align 1
; CHECK-NEXT:    [[SRC_BACK8_B605:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 7
; CHECK-NEXT:    [[DST_BACK8_B606:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 7
; CHECK-NEXT:    [[LOAD_8B607:%.*]] = load i8, ptr [[SRC_BACK8_B605]], align 1
; CHECK-NEXT:    store i8 [[LOAD_8B607]], ptr [[DST_BACK8_B606]], align 1
; CHECK-NEXT:    [[SRC_BACK4608:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK8582]], i64 -4
; CHECK-NEXT:    [[DST_BACK4609:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK8583]], i64 -4
; CHECK-NEXT:    [[SRC_BACK4_B610:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 0
; CHECK-NEXT:    [[DST_BACK4_B611:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 0
; CHECK-NEXT:    [[LOAD_4B612:%.*]] = load i8, ptr [[SRC_BACK4_B610]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B612]], ptr [[DST_BACK4_B611]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B613:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 1
; CHECK-NEXT:    [[DST_BACK4_B614:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 1
; CHECK-NEXT:    [[LOAD_4B615:%.*]] = load i8, ptr [[SRC_BACK4_B613]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B615]], ptr [[DST_BACK4_B614]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B616:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 2
; CHECK-NEXT:    [[DST_BACK4_B617:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 2
; CHECK-NEXT:    [[LOAD_4B618:%.*]] = load i8, ptr [[SRC_BACK4_B616]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B618]], ptr [[DST_BACK4_B617]], align 1
; CHECK-NEXT:    [[SRC_BACK4_B619:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 3
; CHECK-NEXT:    [[DST_BACK4_B620:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 3
; CHECK-NEXT:    [[LOAD_4B621:%.*]] = load i8, ptr [[SRC_BACK4_B619]], align 1
; CHECK-NEXT:    store i8 [[LOAD_4B621]], ptr [[DST_BACK4_B620]], align 1
; CHECK-NEXT:    [[SRC_BACK2622:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK4608]], i64 -2
; CHECK-NEXT:    [[DST_BACK2623:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK4609]], i64 -2
; CHECK-NEXT:    [[SRC_BACK2_B624:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 0
; CHECK-NEXT:    [[DST_BACK2_B625:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 0
; CHECK-NEXT:    [[LOAD_2B626:%.*]] = load i8, ptr [[SRC_BACK2_B624]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B626]], ptr [[DST_BACK2_B625]], align 1
; CHECK-NEXT:    [[SRC_BACK2_B627:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 1
; CHECK-NEXT:    [[DST_BACK2_B628:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 1
; CHECK-NEXT:    [[LOAD_2B629:%.*]] = load i8, ptr [[SRC_BACK2_B627]], align 1
; CHECK-NEXT:    store i8 [[LOAD_2B629]], ptr [[DST_BACK2_B628]], align 1
; CHECK-NEXT:    [[SRC_BACK1630:%.*]] = getelementptr inbounds i8, ptr [[SRC_BACK2622]], i64 -1
; CHECK-NEXT:    [[DST_BACK1631:%.*]] = getelementptr inbounds i8, ptr [[DST_BACK2623]], i64 -1
; CHECK-NEXT:    [[LOAD_1BYTE632:%.*]] = load i8, ptr [[SRC_BACK1630]], align 1
; CHECK-NEXT:    store i8 [[LOAD_1BYTE632]], ptr [[DST_BACK1631]], align 1
; CHECK-NEXT:    br label %[[SMALL_BACK_EXIT296]]
; CHECK:       [[PROCESS_BLOCKS16]]:
; CHECK-NEXT:    [[BLOCKS16_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS16290]], 16
; CHECK-NEXT:    [[SIZE_MINUS_REMAINDER:%.*]] = sub i32 [[SIZE]], [[REMAINDER]]
; CHECK-NEXT:    [[BLOCKS16_REGION_START:%.*]] = sub i32 [[SIZE_MINUS_REMAINDER]], [[BLOCKS16_TOTAL_SIZE]]
; CHECK-NEXT:    br label %[[BLOCKS16_HEADER:.*]]
; CHECK:       [[BLOCKS16_HEADER]]:
; CHECK-NEXT:    [[CURRENT_BLOCKS16:%.*]] = phi i32 [ [[BLOCKS16290]], %[[PROCESS_BLOCKS16]] ], [ [[NEW_BLOCKS16:%.*]], %[[BLOCKS16_BODY:.*]] ]
; CHECK-NEXT:    [[HAS_MORE_BLOCKS16:%.*]] = icmp ne i32 [[CURRENT_BLOCKS16]], 0
; CHECK-NEXT:    br i1 [[HAS_MORE_BLOCKS16]], label %[[BLOCKS16_BODY]], label %[[BLOCKS16_EXIT:.*]]
; CHECK:       [[BLOCKS16_BODY]]:
; CHECK-NEXT:    [[BLOCK_INDEX:%.*]] = sub i32 [[CURRENT_BLOCKS16]], 1
; CHECK-NEXT:    [[BLOCK_OFFSET:%.*]] = mul i32 [[BLOCK_INDEX]], 16
; CHECK-NEXT:    [[CURRENT_BLOCK_START:%.*]] = add i32 [[BLOCKS16_REGION_START]], [[BLOCK_OFFSET]]
; CHECK-NEXT:    [[CURRENT_SRC_OFFSET:%.*]] = add i32 [[CURRENT_BLOCK_START]], 8
; CHECK-NEXT:    [[CURRENT_DST_OFFSET:%.*]] = add i32 [[CURRENT_BLOCK_START]], 8
; CHECK-NEXT:    [[CURRENT_SRC:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[CURRENT_SRC_OFFSET]]
; CHECK-NEXT:    [[CURRENT_DST:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[CURRENT_DST_OFFSET]]
; CHECK-NEXT:    [[VLDH64IP_M634:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[CURRENT_SRC]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC635:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M634]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR636:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M634]], 1
; CHECK-NEXT:    [[VLDL64IP_M637:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR636]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC638:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M637]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR639:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M637]], 1
; CHECK-NEXT:    [[TMP11:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC638]], <8 x i8> [[VLDH64IP_M_VEC635]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP12:%.*]] = shufflevector <16 x i8> [[TMP11]], <16 x i8> [[TMP11]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP13:%.*]] = shufflevector <16 x i8> [[TMP11]], <16 x i8> [[TMP11]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M640:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP12]], ptr [[CURRENT_DST]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M641:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP13]], ptr [[VSTH64IP_M640]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[NEW_BLOCKS16]] = sub i32 [[CURRENT_BLOCKS16]], 1
; CHECK-NEXT:    br label %[[BLOCKS16_HEADER]]
; CHECK:       [[BLOCKS16_EXIT]]:
; CHECK-NEXT:    br label %[[STEP3_BLOCKS128]]
; CHECK:       [[PROCESS_BLOCKS128]]:
; CHECK-NEXT:    [[BLOCKS16_TOTAL_SIZE642:%.*]] = mul i32 [[BLOCKS16290]], 16
; CHECK-NEXT:    [[BLOCKS128_TOTAL_SIZE:%.*]] = mul i32 [[BLOCKS128]], 128
; CHECK-NEXT:    [[SIZE_MINUS_REMAINDER643:%.*]] = sub i32 [[SIZE]], [[REMAINDER]]
; CHECK-NEXT:    [[MINUS_BLOCKS16:%.*]] = sub i32 [[SIZE_MINUS_REMAINDER643]], [[BLOCKS16_TOTAL_SIZE642]]
; CHECK-NEXT:    [[BLOCKS128_REGION_START:%.*]] = sub i32 [[MINUS_BLOCKS16]], [[BLOCKS128_TOTAL_SIZE]]
; CHECK-NEXT:    br label %[[BLOCKS128_HEADER:.*]]
; CHECK:       [[BLOCKS128_HEADER]]:
; CHECK-NEXT:    [[CURRENT_BLOCKS128:%.*]] = phi i32 [ [[BLOCKS128]], %[[PROCESS_BLOCKS128]] ], [ [[NEW_BLOCKS128:%.*]], %[[BLOCKS128_BODY:.*]] ]
; CHECK-NEXT:    [[HAS_MORE_BLOCKS128:%.*]] = icmp ne i32 [[CURRENT_BLOCKS128]], 0
; CHECK-NEXT:    br i1 [[HAS_MORE_BLOCKS128]], label %[[BLOCKS128_BODY]], label %[[BLOCKS128_EXIT:.*]]
; CHECK:       [[BLOCKS128_BODY]]:
; CHECK-NEXT:    [[BLOCK_INDEX644:%.*]] = sub i32 [[CURRENT_BLOCKS128]], 1
; CHECK-NEXT:    [[BLOCK_OFFSET645:%.*]] = mul i32 [[BLOCK_INDEX644]], 128
; CHECK-NEXT:    [[CURRENT_BLOCK_START646:%.*]] = add i32 [[BLOCKS128_REGION_START]], [[BLOCK_OFFSET645]]
; CHECK-NEXT:    [[CURRENT_BLOCK_SRC_END8:%.*]] = add i32 [[CURRENT_BLOCK_START646]], 120
; CHECK-NEXT:    [[CURRENT_BLOCK_DST_END8:%.*]] = add i32 [[CURRENT_BLOCK_START646]], 120
; CHECK-NEXT:    [[BLOCK128_SRC_END:%.*]] = getelementptr inbounds i8, ptr [[B]], i32 [[CURRENT_BLOCK_SRC_END8]]
; CHECK-NEXT:    [[BLOCK128_DST_END:%.*]] = getelementptr inbounds i8, ptr [[A]], i32 [[CURRENT_BLOCK_DST_END8]]
; CHECK-NEXT:    [[VLDH64IP_M647:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[BLOCK128_SRC_END]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC648:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M647]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR649:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M647]], 1
; CHECK-NEXT:    [[VLDL64IP_M650:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR649]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC651:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M650]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR652:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M650]], 1
; CHECK-NEXT:    [[TMP14:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC651]], <8 x i8> [[VLDH64IP_M_VEC648]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP15:%.*]] = shufflevector <16 x i8> [[TMP14]], <16 x i8> [[TMP14]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP16:%.*]] = shufflevector <16 x i8> [[TMP14]], <16 x i8> [[TMP14]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M653:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP15]], ptr [[BLOCK128_DST_END]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M654:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP16]], ptr [[VSTH64IP_M653]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M655:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR652]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC656:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M655]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR657:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M655]], 1
; CHECK-NEXT:    [[VLDL64IP_M658:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR657]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC659:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M658]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR660:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M658]], 1
; CHECK-NEXT:    [[TMP17:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC659]], <8 x i8> [[VLDH64IP_M_VEC656]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP18:%.*]] = shufflevector <16 x i8> [[TMP17]], <16 x i8> [[TMP17]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP19:%.*]] = shufflevector <16 x i8> [[TMP17]], <16 x i8> [[TMP17]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M661:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP18]], ptr [[VSTL64IP_M654]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M662:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP19]], ptr [[VSTH64IP_M661]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M663:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR660]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC664:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M663]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR665:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M663]], 1
; CHECK-NEXT:    [[VLDL64IP_M666:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR665]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC667:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M666]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR668:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M666]], 1
; CHECK-NEXT:    [[TMP20:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC667]], <8 x i8> [[VLDH64IP_M_VEC664]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP21:%.*]] = shufflevector <16 x i8> [[TMP20]], <16 x i8> [[TMP20]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP22:%.*]] = shufflevector <16 x i8> [[TMP20]], <16 x i8> [[TMP20]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M669:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP21]], ptr [[VSTL64IP_M662]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M670:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP22]], ptr [[VSTH64IP_M669]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M671:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR668]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC672:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M671]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR673:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M671]], 1
; CHECK-NEXT:    [[VLDL64IP_M674:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR673]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC675:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M674]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR676:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M674]], 1
; CHECK-NEXT:    [[TMP23:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC675]], <8 x i8> [[VLDH64IP_M_VEC672]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP24:%.*]] = shufflevector <16 x i8> [[TMP23]], <16 x i8> [[TMP23]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP25:%.*]] = shufflevector <16 x i8> [[TMP23]], <16 x i8> [[TMP23]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M677:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP24]], ptr [[VSTL64IP_M670]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M678:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP25]], ptr [[VSTH64IP_M677]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M679:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR676]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC680:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M679]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR681:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M679]], 1
; CHECK-NEXT:    [[VLDL64IP_M682:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR681]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC683:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M682]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR684:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M682]], 1
; CHECK-NEXT:    [[TMP26:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC683]], <8 x i8> [[VLDH64IP_M_VEC680]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP27:%.*]] = shufflevector <16 x i8> [[TMP26]], <16 x i8> [[TMP26]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP28:%.*]] = shufflevector <16 x i8> [[TMP26]], <16 x i8> [[TMP26]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M685:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP27]], ptr [[VSTL64IP_M678]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M686:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP28]], ptr [[VSTH64IP_M685]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M687:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR684]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC688:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M687]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR689:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M687]], 1
; CHECK-NEXT:    [[VLDL64IP_M690:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR689]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC691:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M690]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR692:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M690]], 1
; CHECK-NEXT:    [[TMP29:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC691]], <8 x i8> [[VLDH64IP_M_VEC688]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP30:%.*]] = shufflevector <16 x i8> [[TMP29]], <16 x i8> [[TMP29]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP31:%.*]] = shufflevector <16 x i8> [[TMP29]], <16 x i8> [[TMP29]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M693:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP30]], ptr [[VSTL64IP_M686]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M694:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP31]], ptr [[VSTH64IP_M693]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M695:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR692]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC696:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M695]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR697:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M695]], 1
; CHECK-NEXT:    [[VLDL64IP_M698:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR697]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC699:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M698]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR700:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M698]], 1
; CHECK-NEXT:    [[TMP32:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC699]], <8 x i8> [[VLDH64IP_M_VEC696]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP33:%.*]] = shufflevector <16 x i8> [[TMP32]], <16 x i8> [[TMP32]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP34:%.*]] = shufflevector <16 x i8> [[TMP32]], <16 x i8> [[TMP32]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M701:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP33]], ptr [[VSTL64IP_M694]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M702:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP34]], ptr [[VSTH64IP_M701]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M703:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.h.64.ip(ptr [[VLDL64IP_M_NEXTPTR700]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDH64IP_M_VEC704:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M703]], 0
; CHECK-NEXT:    [[VLDH64IP_M_NEXTPTR705:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDH64IP_M703]], 1
; CHECK-NEXT:    [[VLDL64IP_M706:%.*]] = call { <8 x i8>, ptr } @llvm.riscv.esp.vld.l.64.ip(ptr [[VLDH64IP_M_NEXTPTR705]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VLDL64IP_M_VEC707:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M706]], 0
; CHECK-NEXT:    [[VLDL64IP_M_NEXTPTR708:%.*]] = extractvalue { <8 x i8>, ptr } [[VLDL64IP_M706]], 1
; CHECK-NEXT:    [[TMP35:%.*]] = shufflevector <8 x i8> [[VLDL64IP_M_VEC707]], <8 x i8> [[VLDH64IP_M_VEC704]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP36:%.*]] = shufflevector <16 x i8> [[TMP35]], <16 x i8> [[TMP35]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    [[TMP37:%.*]] = shufflevector <16 x i8> [[TMP35]], <16 x i8> [[TMP35]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    [[VSTH64IP_M709:%.*]] = call ptr @llvm.riscv.esp.vst.h.64.ip(<8 x i8> [[TMP36]], ptr [[VSTL64IP_M702]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[VSTL64IP_M710:%.*]] = call ptr @llvm.riscv.esp.vst.l.64.ip(<8 x i8> [[TMP37]], ptr [[VSTH64IP_M709]], i32 -8) #[[ATTR4]]
; CHECK-NEXT:    [[NEW_BLOCKS128]] = sub i32 [[CURRENT_BLOCKS128]], 1
; CHECK-NEXT:    br label %[[BLOCKS128_HEADER]]
; CHECK:       [[BLOCKS128_EXIT]]:
; CHECK-NEXT:    br label %[[LARGE_EXIT]]
;
entry:
  tail call void @llvm.memmove.p0.p0.i32(ptr align 8 %a, ptr align 8 %b, i32 %size, i1 false)
  ret void
}

; Wider variable lengths stay intrinsic because runtime offsets are i32.
define void @test_var_wide_size(ptr align 8 %a, ptr align 8 %b, i64 %size) {
;
; CHECK-LABEL: define void @test_var_wide_size(
; CHECK-SAME: ptr align 8 [[A:%.*]], ptr align 8 [[B:%.*]], i64 [[SIZE:%.*]]) #[[ATTR0]] {
; CHECK-NEXT:  [[ENTRY:.*:]]
; CHECK-NEXT:    tail call void @llvm.memmove.p0.p0.i64(ptr align 8 [[A]], ptr align 8 [[B]], i64 [[SIZE]], i1 false)
; CHECK-NEXT:    ret void
;
entry:
  tail call void @llvm.memmove.p0.p0.i64(ptr align 8 %a, ptr align 8 %b, i64 %size, i1 false)
  ret void
}

declare void @llvm.memmove.p0.p0.i32(ptr, ptr, i32, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
;.
; CHECK: [[META0]] = !{}
;.
