/* TOPK_V2 micro kernel for mmcupose. Based on TFLite topk_v2.cc (host profiling). */

#include "runners_mmcupose/custom_kernels/topk_v2.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kInputTopK = 1;
constexpr int kOutputValues = 0;
constexpr int kOutputIndexes = 1;

template <typename T, typename Tidx>
class TopContainer {
 public:
  TopContainer(int32_t k, int32_t row_size) : k_(k) {
    container_.reserve(std::min(k, row_size) + 1);
  }

  void StartCollecting(const T* values) {
    values_ = values;
    container_.clear();
    is_heap_ = false;
  }

  void Push(Tidx index) {
    auto comparator = [this](Tidx a, Tidx b) { return Compare(a, b); };
    if (!is_heap_) {
      container_.push_back(index);
      if (static_cast<int32_t>(container_.size()) == k_ + 1) {
        std::make_heap(container_.begin(), container_.end(), comparator);
        std::pop_heap(container_.begin(), container_.end(), comparator);
        container_.pop_back();
        is_heap_ = true;
      }
    } else if (Compare(index, container_.front())) {
      std::pop_heap(container_.begin(), container_.end(), comparator);
      container_.back() = index;
      std::push_heap(container_.begin(), container_.end(), comparator);
    }
  }

  const std::vector<Tidx>& SortedResult() {
    auto comparator = [this](Tidx a, Tidx b) { return Compare(a, b); };
    if (!is_heap_) {
      std::sort(container_.begin(), container_.end(), comparator);
    } else {
      std::sort_heap(container_.begin(), container_.end(), comparator);
    }
    return container_;
  }

 private:
  bool Compare(Tidx a, Tidx b) const {
    if (values_[b] < values_[a]) {
      return true;
    }
    if (values_[b] > values_[a]) {
      return false;
    }
    return a < b;
  }

  const int32_t k_;
  std::vector<Tidx> container_;
  bool is_heap_ = false;
  const T* values_ = nullptr;
};

template <typename T, typename Tidx>
void TopKRows(int32_t row_size, int32_t num_rows, const T* data, int32_t k,
              Tidx* output_indexes, T* output_values) {
  if (k <= 0) {
    return;
  }
  TopContainer<T, Tidx> topc(k, row_size);
  for (int row = 0; row < num_rows; ++row) {
    const T* values_row = data + row * row_size;
    topc.StartCollecting(values_row);
    for (int32_t col = 0; col < row_size; ++col) {
      topc.Push(static_cast<Tidx>(col));
    }
    Tidx* indexes_row = output_indexes + row * k;
    T* values_row_out = output_values + row * k;
    const auto& top_k = topc.SortedResult();
    std::copy(top_k.begin(), top_k.end(), indexes_row);
    std::transform(top_k.begin(), top_k.end(), values_row_out,
                   [values_row](Tidx loc) { return values_row[loc]; });
  }
}

int32_t GetScalarK(const TfLiteEvalTensor* top_k_tensor) {
  if (top_k_tensor->type == kTfLiteInt32) {
    return micro::GetTensorData<int32_t>(top_k_tensor)[0];
  }
  if (top_k_tensor->type == kTfLiteInt16) {
    return static_cast<int32_t>(micro::GetTensorData<int16_t>(top_k_tensor)[0]);
  }
  return -1;
}

TfLiteStatus TopkPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 2);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TfLiteTensor* top_k =
      micro_context->AllocateTempInputTensor(node, kInputTopK);
  TfLiteTensor* output_values =
      micro_context->AllocateTempOutputTensor(node, kOutputValues);
  TfLiteTensor* output_indexes =
      micro_context->AllocateTempOutputTensor(node, kOutputIndexes);

  TF_LITE_ENSURE(context, input != nullptr && top_k != nullptr &&
                              output_values != nullptr &&
                              output_indexes != nullptr);
  TF_LITE_ENSURE_EQ(context, NumElements(top_k), 1);
  TF_LITE_ENSURE(context, top_k->type == kTfLiteInt32 ||
                              top_k->type == kTfLiteInt16);
  TF_LITE_ENSURE_EQ(context, input->type, output_values->type);
  TF_LITE_ENSURE_EQ(context, output_indexes->type, kTfLiteInt32);
  TF_LITE_ENSURE(context, input->dims->size >= 1);

  const int32_t k =
      top_k->type == kTfLiteInt32 ? GetTensorData<int32_t>(top_k)[0]
                                  : static_cast<int32_t>(
                                        GetTensorData<int16_t>(top_k)[0]);
  const int num_dims = input->dims->size;
  const int32_t last_dim = input->dims->data[num_dims - 1];
  TF_LITE_ENSURE(context, k > 0 && k <= last_dim);
  TF_LITE_ENSURE_EQ(context, NumDimensions(output_values), num_dims);
  TF_LITE_ENSURE_EQ(context, NumDimensions(output_indexes), num_dims);
  TF_LITE_ENSURE_EQ(context, output_values->dims->data[num_dims - 1], k);
  TF_LITE_ENSURE_EQ(context, output_indexes->dims->data[num_dims - 1], k);

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(top_k);
  micro_context->DeallocateTempTfLiteTensor(output_values);
  micro_context->DeallocateTempTfLiteTensor(output_indexes);
  return kTfLiteOk;
}

template <typename T>
TfLiteStatus TopkEvalTyped(TfLiteContext* context, TfLiteNode* node, int32_t k) {
  const TfLiteEvalTensor* input =
      micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output_values =
      micro::GetEvalOutput(context, node, kOutputValues);
  TfLiteEvalTensor* output_indexes =
      micro::GetEvalOutput(context, node, kOutputIndexes);

  const int num_dims = input->dims->size;
  const int32_t row_size = input->dims->data[num_dims - 1];
  int32_t num_rows = 1;
  for (int i = 0; i < num_dims - 1; ++i) {
    num_rows *= input->dims->data[i];
  }

  TopKRows<T, int32_t>(row_size, num_rows, micro::GetTensorData<T>(input), k,
                       micro::GetTensorData<int32_t>(output_indexes),
                       micro::GetTensorData<T>(output_values));
  return kTfLiteOk;
}

TfLiteStatus TopkEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* top_k =
      micro::GetEvalInput(context, node, kInputTopK);
  const int32_t k = GetScalarK(top_k);
  TF_LITE_ENSURE(context, k >= 0);

  const TfLiteEvalTensor* output_values =
      micro::GetEvalOutput(context, node, kOutputValues);

  switch (output_values->type) {
    case kTfLiteFloat32:
      return TopkEvalTyped<float>(context, node, k);
    case kTfLiteInt8:
      return TopkEvalTyped<int8_t>(context, node, k);
    case kTfLiteInt32:
      return TopkEvalTyped<int32_t>(context, node, k);
    default:
      MicroPrintf("TOPK_V2: unsupported type %d", output_values->type);
      return kTfLiteError;
  }
}

}  // namespace

TFLMRegistration Register_TOPK_V2() {
  return micro::RegisterOp(nullptr, TopkPrepare, TopkEval);
}

}  // namespace tflite
