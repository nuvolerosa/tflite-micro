#ifndef RUNNERS_mmcupose_REGISTER_mmcupose_CUSTOM_OPS_H_
#define RUNNERS_mmcupose_REGISTER_mmcupose_CUSTOM_OPS_H_

#include "runners_mmcupose/custom_kernels/conv3d.h"
#include "runners_mmcupose/custom_kernels/range.h"
#include "runners_mmcupose/custom_kernels/reduce_prod.h"
#include "runners_mmcupose/custom_kernels/tile.h"
#include "runners_mmcupose/custom_kernels/topk_v2.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

namespace mmcupose {

// Registers built-in TFLM ops plus mmcupose custom kernels (REDUCE_PROD, TILE,
// RANGE, TOPK_V2, float Conv3D).
template <unsigned int tOpCount>
TfLiteStatus register_mmcupose_custom_ops(
    tflite::MicroMutableOpResolver<tOpCount>& op_resolver) {
  TF_LITE_ENSURE_STATUS(op_resolver.AddAdd());
  TF_LITE_ENSURE_STATUS(op_resolver.AddAveragePool2D());
  TF_LITE_ENSURE_STATUS(op_resolver.AddBatchMatMul());
  TF_LITE_ENSURE_STATUS(op_resolver.AddBatchToSpaceNd());
  TF_LITE_ENSURE_STATUS(op_resolver.AddBroadcastArgs());
  TF_LITE_ENSURE_STATUS(op_resolver.AddBroadcastTo());
  TF_LITE_ENSURE_STATUS(op_resolver.AddCast());
  TF_LITE_ENSURE_STATUS(op_resolver.AddConcatenation());
  TF_LITE_ENSURE_STATUS(op_resolver.AddConv2D());
  TF_LITE_ENSURE_STATUS(op_resolver.AddConv3D(tflite::Register_CONV_3D()));
  TF_LITE_ENSURE_STATUS(op_resolver.AddDequantize());
  TF_LITE_ENSURE_STATUS(op_resolver.AddDiv());
  TF_LITE_ENSURE_STATUS(op_resolver.AddExpandDims());
  TF_LITE_ENSURE_STATUS(op_resolver.AddFill());
  TF_LITE_ENSURE_STATUS(op_resolver.AddFloorDiv());
  TF_LITE_ENSURE_STATUS(op_resolver.AddFullyConnected());
  TF_LITE_ENSURE_STATUS(op_resolver.AddGather());
  TF_LITE_ENSURE_STATUS(op_resolver.AddGatherNd());
  TF_LITE_ENSURE_STATUS(op_resolver.AddLogistic());
  TF_LITE_ENSURE_STATUS(op_resolver.AddMaximum());
  TF_LITE_ENSURE_STATUS(op_resolver.AddMaxPool2D());
  TF_LITE_ENSURE_STATUS(op_resolver.AddMean());
  TF_LITE_ENSURE_STATUS(
      op_resolver.AddReduceProd(tflite::Register_REDUCE_PROD()));
  TF_LITE_ENSURE_STATUS(op_resolver.AddTile(tflite::Register_TILE()));
  TF_LITE_ENSURE_STATUS(op_resolver.AddRange(tflite::Register_RANGE()));
  TF_LITE_ENSURE_STATUS(op_resolver.AddTopkV2(tflite::Register_TOPK_V2()));
  TF_LITE_ENSURE_STATUS(op_resolver.AddMinimum());
  TF_LITE_ENSURE_STATUS(op_resolver.AddNeg());
  TF_LITE_ENSURE_STATUS(op_resolver.AddMul());
  TF_LITE_ENSURE_STATUS(op_resolver.AddPack());
  TF_LITE_ENSURE_STATUS(op_resolver.AddPad());
  TF_LITE_ENSURE_STATUS(op_resolver.AddQuantize());
  TF_LITE_ENSURE_STATUS(op_resolver.AddRelu());
  TF_LITE_ENSURE_STATUS(op_resolver.AddReshape());
  TF_LITE_ENSURE_STATUS(op_resolver.AddShape());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSlice());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSoftmax());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSpaceToBatchNd());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSplit());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSquare());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSqueeze());
  TF_LITE_ENSURE_STATUS(op_resolver.AddStridedSlice());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSub());
  TF_LITE_ENSURE_STATUS(op_resolver.AddSum());
  TF_LITE_ENSURE_STATUS(op_resolver.AddTanh());
  TF_LITE_ENSURE_STATUS(op_resolver.AddTranspose());
  TF_LITE_ENSURE_STATUS(op_resolver.AddUnidirectionalSequenceLSTM());
  TF_LITE_ENSURE_STATUS(op_resolver.AddUnpack());
  return kTfLiteOk;
}

}  // namespace mmcupose

#endif  // RUNNERS_mmcupose_REGISTER_mmcupose_CUSTOM_OPS_H_
