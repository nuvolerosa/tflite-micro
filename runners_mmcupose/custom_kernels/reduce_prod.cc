/* Minimal REDUCE_PROD micro kernel for mmcupose profiling (int8 + float32). */

#include "runners_mmcupose/custom_kernels/reduce_prod.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {
namespace {

void* InitReduceProd(TfLiteContext* context, const char* buffer, size_t length) {
  void* op_data =
      context->AllocatePersistentBuffer(context, sizeof(OpDataReduce));
  return new (op_data) OpDataReduce();
}

TfLiteStatus EvalProdHelper(TfLiteContext* context, TfLiteNode* node,
                            OpDataReduce* op_data) {
  const TfLiteEvalTensor* input = micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = micro::GetEvalOutput(context, node, 0);
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);

  TfLiteReducerParams* params =
      static_cast<TfLiteReducerParams*>(node->builtin_data);
  const int num_axis = static_cast<int>(tflite::ElementCount(*axis->dims));

  int* input_iter = static_cast<int*>(context->GetScratchBuffer(
      context, op_data->scratch_input_iter_idx));
  int* resolved_axis = static_cast<int*>(context->GetScratchBuffer(
      context, op_data->scratch_resolved_axis_idx));

  switch (input->type) {
    case kTfLiteFloat32: {
      TF_LITE_ENSURE(context,
                    reference_ops::ReduceGeneric<float>(
                        micro::GetTensorData<float>(input), input->dims->data,
                        input->dims->size, micro::GetTensorData<float>(output),
                        output->dims->data, output->dims->size,
                        micro::GetTensorData<int>(axis), num_axis,
                        params->keep_dims, input_iter, resolved_axis,
                        /*init_value=*/1.f,
                        [](const float current, const float in) -> float {
                          return current * in;
                        }));
      break;
    }
    case kTfLiteInt8: {
      int32_t* temp_prod = static_cast<int32_t*>(context->GetScratchBuffer(
          context, op_data->scratch_accumulator_idx));
      const RuntimeShape input_shape = micro::GetTensorShape(input);
      const RuntimeShape output_shape = micro::GetTensorShape(output);
      TF_LITE_ENSURE(
          context,
          reference_ops::QuantizedReduceProd<int8_t>(
              micro::GetTensorData<int8_t>(input), op_data->input_zp,
              input_shape, micro::GetTensorData<int8_t>(output),
              op_data->output_zp, output_shape,
              micro::GetTensorData<int>(axis), num_axis, params->keep_dims,
              input_iter, resolved_axis, temp_prod, op_data->multiplier,
              op_data->shift));
      break;
    }
    default:
      MicroPrintf("REDUCE_PROD: type %d not supported.", input->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus EvalReduceProd(TfLiteContext* context, TfLiteNode* node) {
  return EvalProdHelper(context, node,
                        static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus PrepareReduceProd(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMeanOrSumHelper(context, node,
                                static_cast<OpDataReduce*>(node->user_data));
}

}  // namespace

TFLMRegistration Register_REDUCE_PROD() {
  return micro::RegisterOp(InitReduceProd, PrepareReduceProd, EvalReduceProd);
}

}  // namespace tflite
