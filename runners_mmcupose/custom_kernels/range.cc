/* RANGE micro kernel for mmcupose (int32, int64, float32). Based on TFLite range.cc. */

#include "runners_mmcupose/custom_kernels/range.h"

#include <cmath>
#include <cstdlib>
#include <functional>
#include <type_traits>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

constexpr int kStartTensor = 0;
constexpr int kLimitTensor = 1;
constexpr int kDeltaTensor = 2;
constexpr int kOutputTensor = 0;

template <typename T>
TfLiteStatus GetRangeSize(TfLiteContext* context, T start, T limit, T delta,
                          int* size) {
  TF_LITE_ENSURE(context, !std::equal_to<T>()(delta, static_cast<T>(0)));
  TF_LITE_ENSURE(context, (start >= limit && delta < 0) ||
                              (start <= limit && delta > 0));
  if constexpr (std::is_integral_v<T>) {
    *size = static_cast<int>(
        (std::abs(static_cast<int64_t>(limit) - static_cast<int64_t>(start)) +
         std::abs(static_cast<int64_t>(delta)) - 1) /
        std::abs(static_cast<int64_t>(delta)));
  } else {
    *size = static_cast<int>(
        std::ceil(std::abs((limit - start) / delta)));
  }
  return kTfLiteOk;
}

template <typename T>
int ComputeRangeSize(TfLiteContext* context, const TfLiteTensor* start,
                     const TfLiteTensor* limit, const TfLiteTensor* delta) {
  int size = 0;
  if (GetRangeSize(context, GetTensorData<T>(start)[0],
                   GetTensorData<T>(limit)[0], GetTensorData<T>(delta)[0],
                   &size) != kTfLiteOk) {
    return -1;
  }
  return size;
}

TfLiteStatus ValidateScalarInput(TfLiteContext* context,
                                 const TfLiteTensor* tensor) {
  TF_LITE_ENSURE(context, tensor != nullptr);
  TF_LITE_ENSURE_MSG(context, NumElements(tensor) == 1,
                     "RANGE input must be a scalar tensor");
  return kTfLiteOk;
}

TfLiteStatus RangePrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 3);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* start =
      micro_context->AllocateTempInputTensor(node, kStartTensor);
  TfLiteTensor* limit =
      micro_context->AllocateTempInputTensor(node, kLimitTensor);
  TfLiteTensor* delta =
      micro_context->AllocateTempInputTensor(node, kDeltaTensor);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);

  TF_LITE_ENSURE_STATUS(ValidateScalarInput(context, start));
  TF_LITE_ENSURE_STATUS(ValidateScalarInput(context, limit));
  TF_LITE_ENSURE_STATUS(ValidateScalarInput(context, delta));

  TF_LITE_ENSURE_EQ(context, start->type, limit->type);
  TF_LITE_ENSURE_EQ(context, start->type, delta->type);
  TF_LITE_ENSURE_EQ(context, start->type, output->type);

  TF_LITE_ENSURE(context, start->type == kTfLiteFloat32 ||
                              start->type == kTfLiteInt32 ||
                              start->type == kTfLiteInt64);

  int expected_size = -1;
  switch (start->type) {
    case kTfLiteInt32:
      expected_size = ComputeRangeSize<int32_t>(context, start, limit, delta);
      break;
    case kTfLiteInt64:
      expected_size = ComputeRangeSize<int64_t>(context, start, limit, delta);
      break;
    case kTfLiteFloat32:
      expected_size = ComputeRangeSize<float>(context, start, limit, delta);
      break;
    default:
      break;
  }
  TF_LITE_ENSURE(context, expected_size >= 0);
  TF_LITE_ENSURE_EQ(context, NumDimensions(output), 1);
  TF_LITE_ENSURE_EQ(context, output->dims->data[0], expected_size);

  micro_context->DeallocateTempTfLiteTensor(start);
  micro_context->DeallocateTempTfLiteTensor(limit);
  micro_context->DeallocateTempTfLiteTensor(delta);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

template <typename T>
void CalculateRange(const TfLiteEvalTensor* start,
                    const TfLiteEvalTensor* delta, TfLiteEvalTensor* output) {
  const T start_value = micro::GetTensorData<T>(start)[0];
  const T delta_value = micro::GetTensorData<T>(delta)[0];
  T* output_data = micro::GetTensorData<T>(output);
  const int num_elements = output->dims->data[0];
  T value = start_value;
  for (int i = 0; i < num_elements; ++i) {
    output_data[i] = value;
    value += delta_value;
  }
}

TfLiteStatus RangeEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* start =
      micro::GetEvalInput(context, node, kStartTensor);
  const TfLiteEvalTensor* delta =
      micro::GetEvalInput(context, node, kDeltaTensor);
  TfLiteEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  if (output->dims->size == 0 || output->dims->data[0] == 0) {
    return kTfLiteOk;
  }

  switch (output->type) {
    case kTfLiteInt32:
      CalculateRange<int32_t>(start, delta, output);
      break;
    case kTfLiteInt64:
      CalculateRange<int64_t>(start, delta, output);
      break;
    case kTfLiteFloat32:
      CalculateRange<float>(start, delta, output);
      break;
    default:
      MicroPrintf("RANGE: unsupported output type %d", output->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_RANGE() {
  return micro::RegisterOp(nullptr, RangePrepare, RangeEval);
}

}  // namespace tflite
