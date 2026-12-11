/* Minimal float Conv3D (NDHWC) for original MmMesh voxel head profiling. */

#include "runners_mmcupose/custom_kernels/conv3d.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kWeightsTensor = 1;
constexpr int kBiasTensor = 2;
constexpr int kOutputTensor = 0;

void Conv3dFloat(const TfLiteConv3DParams& params, const float* input_data,
                 const RuntimeShape& input_shape, const float* filter_data,
                 const RuntimeShape& filter_shape, const float* bias_data,
                 float* output_data, const RuntimeShape& output_shape) {
  const int batches = input_shape.Dims(0);
  const int in_depth = input_shape.Dims(1);
  const int in_height = input_shape.Dims(2);
  const int in_width = input_shape.Dims(3);
  const int in_channels = input_shape.Dims(4);

  const int filter_depth = filter_shape.Dims(0);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int filter_in_channels = filter_shape.Dims(3);
  const int filter_out_channels = filter_shape.Dims(4);

  const int stride_depth = params.stride_depth;
  const int stride_height = params.stride_height;
  const int stride_width = params.stride_width;

  const int out_depth = output_shape.Dims(1);
  const int out_height = output_shape.Dims(2);
  const int out_width = output_shape.Dims(3);
  const int out_channels = output_shape.Dims(4);

  TFLITE_DCHECK_EQ(in_channels, filter_in_channels);

  for (int b = 0; b < batches; ++b) {
    for (int od = 0; od < out_depth; ++od) {
      for (int oh = 0; oh < out_height; ++oh) {
        for (int ow = 0; ow < out_width; ++ow) {
          for (int oc = 0; oc < out_channels; ++oc) {
            float acc = bias_data ? bias_data[oc] : 0.f;
            for (int fd = 0; fd < filter_depth; ++fd) {
              const int in_d = od * stride_depth + fd;
              if (in_d < 0 || in_d >= in_depth) {
                continue;
              }
              for (int fh = 0; fh < filter_height; ++fh) {
                const int in_h = oh * stride_height + fh;
                if (in_h < 0 || in_h >= in_height) {
                  continue;
                }
                for (int fw = 0; fw < filter_width; ++fw) {
                  const int in_w = ow * stride_width + fw;
                  if (in_w < 0 || in_w >= in_width) {
                    continue;
                  }
                  for (int ic = 0; ic < in_channels; ++ic) {
                    const int input_offset =
                        ((b * in_depth + in_d) * in_height + in_h) *
                            in_width * in_channels +
                        in_w * in_channels + ic;
                    const int filter_offset =
                        ((fd * filter_height + fh) * filter_width +
                         fw) *
                            filter_in_channels * filter_out_channels +
                        ic * filter_out_channels + oc;
                    acc += input_data[input_offset] * filter_data[filter_offset];
                  }
                }
              }
            }
            const int output_offset =
                ((b * out_depth + od) * out_height + oh) * out_width *
                    out_channels +
                ow * out_channels + oc;
            output_data[output_offset] = acc;
          }
        }
      }
    }
  }
}

TfLiteStatus Conv3DPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 3);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TfLiteTensor* filter =
      micro_context->AllocateTempInputTensor(node, kWeightsTensor);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TF_LITE_ENSURE(context, filter != nullptr);
  TF_LITE_ENSURE(context, output != nullptr);
  TF_LITE_ENSURE_EQ(context, input->type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, filter->type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, output->type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, NumDimensions(input), 5);
  TF_LITE_ENSURE_EQ(context, NumDimensions(filter), 5);
  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus Conv3DEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input =
      micro::GetEvalInput(context, node, kInputTensor);
  const TfLiteEvalTensor* filter =
      micro::GetEvalInput(context, node, kWeightsTensor);
  const TfLiteEvalTensor* bias =
      NumInputs(node) == 3 ? micro::GetEvalInput(context, node, kBiasTensor)
                           : nullptr;
  TfLiteEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  if (input->type != kTfLiteFloat32) {
    MicroPrintf("Conv3D only supports float32 (got %s).",
                TfLiteTypeGetName(input->type));
    return kTfLiteError;
  }

  const auto& params =
      *reinterpret_cast<TfLiteConv3DParams*>(node->builtin_data);
  Conv3dFloat(
      params, micro::GetTensorData<float>(input), micro::GetTensorShape(input),
      micro::GetTensorData<float>(filter), micro::GetTensorShape(filter),
      bias != nullptr ? micro::GetTensorData<float>(bias) : nullptr,
      micro::GetTensorData<float>(output), micro::GetTensorShape(output));
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_CONV_3D() {
  return tflite::micro::RegisterOp(nullptr, Conv3DPrepare, Conv3DEval);
}

}  // namespace tflite
