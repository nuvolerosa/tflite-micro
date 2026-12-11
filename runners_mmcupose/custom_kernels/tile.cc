/* TILE micro kernel for mmcupose (int8 + float32). Based on TFLite tile.cc. */

#include "runners_mmcupose/custom_kernels/tile.h"

#include <algorithm>
#include <cstdint>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kInputMultipliers = 1;
constexpr int kOutputTensor = 0;

template <typename T>
void CopyMultipleTimes(const T* in_data, int32_t in_size, int32_t multiplier,
                       T* out_data) {
  for (int32_t i = 0; i < multiplier; ++i) {
    const T* in_end = in_data + in_size;
    T* new_out_data = std::copy(in_data, in_end, out_data);
    in_data = out_data;
    out_data = new_out_data;
  }
}

template <typename T, typename M>
std::pair<int32_t, int32_t> TileOneDimension(const TfLiteIntArray& in_dimensions,
                                             const T* in_data,
                                             const M* multipliers, T* out_data,
                                             int dimension) {
  if (in_dimensions.size == 0) {
    *out_data = *in_data;
    return {0, 0};
  }

  const int dimension_size = in_dimensions.data[dimension];
  if (dimension == in_dimensions.size - 1) {
    CopyMultipleTimes(in_data, dimension_size, multipliers[dimension], out_data);
    return {dimension_size,
            dimension_size * static_cast<int32_t>(multipliers[dimension])};
  }

  int32_t total_stride_size = 0;
  int32_t total_tiled_stride_size = 0;
  const T* copy_from_data = in_data;
  T* copy_to_data = out_data;
  for (int i = 0; i < dimension_size; ++i) {
    int32_t stride_size = 0;
    int32_t tiled_stride_size = 0;
    std::tie(stride_size, tiled_stride_size) =
        TileOneDimension(in_dimensions, copy_from_data, multipliers,
                         copy_to_data, dimension + 1);
    copy_from_data += stride_size;
    copy_to_data += tiled_stride_size;
    total_stride_size += stride_size;
    total_tiled_stride_size += tiled_stride_size;
  }
  CopyMultipleTimes(out_data, total_tiled_stride_size,
                    multipliers[dimension] - 1,
                    out_data + total_tiled_stride_size);
  return {total_stride_size,
          total_tiled_stride_size *
              static_cast<int32_t>(multipliers[dimension])};
}

template <typename T, typename M>
void TileTensor(const TfLiteEvalTensor* input, const M* multipliers,
                TfLiteEvalTensor* output) {
  TileOneDimension<T, M>(*input->dims, micro::GetTensorData<T>(input),
                         multipliers, micro::GetTensorData<T>(output), 0);
}

TfLiteStatus ValidateTileShapes(TfLiteContext* context,
                                const TfLiteTensor* input,
                                const TfLiteTensor* multipliers,
                                const TfLiteTensor* output) {
  const int rank = NumDimensions(input);
  TF_LITE_ENSURE_EQ(context, rank, NumElements(multipliers));
  TF_LITE_ENSURE_EQ(context, rank, NumDimensions(output));

  for (int i = 0; i < rank; ++i) {
    int32_t mult = 1;
    if (multipliers->type == kTfLiteInt32) {
      mult = GetTensorData<int32_t>(multipliers)[i];
    } else if (multipliers->type == kTfLiteInt64) {
      mult = static_cast<int32_t>(GetTensorData<int64_t>(multipliers)[i]);
    } else {
      MicroPrintf("TILE: unsupported multiplier type %d", multipliers->type);
      return kTfLiteError;
    }
    TF_LITE_ENSURE_MSG(
        context, output->dims->data[i] == input->dims->data[i] * mult,
        "TILE output shape must equal input shape * multiples");
  }
  return kTfLiteOk;
}

TfLiteStatus TilePrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TfLiteTensor* multipliers =
      micro_context->AllocateTempInputTensor(node, kInputMultipliers);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);

  TF_LITE_ENSURE(context, input != nullptr && multipliers != nullptr &&
                              output != nullptr);
  TF_LITE_ENSURE_EQ(context, input->type, output->type);
  TF_LITE_ENSURE(context, multipliers->type == kTfLiteInt32 ||
                              multipliers->type == kTfLiteInt64);
  TF_LITE_ENSURE_MSG(context, IsConstantTensor(multipliers),
                     "TILE multiples tensor must be constant");

  TF_LITE_ENSURE_STATUS(
      ValidateTileShapes(context, input, multipliers, output));

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(multipliers);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus TileEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input =
      micro::GetEvalInput(context, node, kInputTensor);
  const TfLiteEvalTensor* multipliers =
      micro::GetEvalInput(context, node, kInputMultipliers);
  TfLiteEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  if (output->dims->size == 0 ||
      micro::GetTensorShape(output).FlatSize() == 0) {
    return kTfLiteOk;
  }

  switch (input->type) {
    case kTfLiteFloat32:
      if (multipliers->type == kTfLiteInt32) {
        TileTensor<float, int32_t>(
            input, micro::GetTensorData<int32_t>(multipliers), output);
      } else {
        TileTensor<float, int64_t>(
            input, micro::GetTensorData<int64_t>(multipliers), output);
      }
      break;
    case kTfLiteInt8:
      if (multipliers->type == kTfLiteInt32) {
        TileTensor<int8_t, int32_t>(
            input, micro::GetTensorData<int32_t>(multipliers), output);
      } else {
        TileTensor<int8_t, int64_t>(
            input, micro::GetTensorData<int64_t>(multipliers), output);
      }
      break;
    default:
      MicroPrintf("TILE: unsupported tensor type %d", input->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_TILE() {
  return micro::RegisterOp(nullptr, TilePrepare, TileEval);
}

}  // namespace tflite
