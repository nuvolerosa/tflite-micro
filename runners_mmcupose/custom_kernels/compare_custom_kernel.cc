/* Run one .tflite with mmcupose custom ops; write output tensor(s) to binary file(s). */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "runners_mmcupose/custom_kernels/register_mmcupose_custom_ops.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr size_t kTensorArenaSize = 256 * 1024;

std::vector<uint8_t> ReadFile(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    MicroPrintf("Failed to open %s", path);
    return {};
  }
  const auto size = f.tellg();
  f.seekg(0);
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  if (!f.read(reinterpret_cast<char*>(buf.data()), size)) {
  }
  return buf;
}

bool WriteFile(const char* path, const void* data, size_t nbytes) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    MicroPrintf("Failed to write %s", path);
    return false;
  }
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
  return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
  tflite::InitializeTarget();

  if (argc < 3) {
    MicroPrintf(
        "Usage: %s <model.tflite> <output_prefix> [input0.bin ...]\n"
        "  Writes <output_prefix>_0.bin, _1.bin, ... and prints num_outputs=N.",
        argv[0]);
    return 1;
  }

  const char* model_path = argv[1];
  const char* output_prefix = argv[2];
  const int num_input_files = argc - 3;

  std::vector<uint8_t> model_bytes = ReadFile(model_path);
  if (model_bytes.empty()) {
    return 1;
  }

  using OpResolver = tflite::MicroMutableOpResolver<60>;
  OpResolver op_resolver;
  if (mmcupose::register_mmcupose_custom_ops(op_resolver) != kTfLiteOk) {
    MicroPrintf("register_mmcupose_custom_ops failed");
    return 1;
  }

  std::vector<uint8_t> arena(kTensorArenaSize);
  tflite::MicroInterpreter interpreter(
      tflite::GetModel(model_bytes.data()), op_resolver, arena.data(),
      kTensorArenaSize);

  if (interpreter.AllocateTensors() != kTfLiteOk) {
    MicroPrintf("AllocateTensors failed");
    return 1;
  }

  if (interpreter.inputs_size() != num_input_files) {
    MicroPrintf("Expected %d input file(s), model has %d input(s)",
                num_input_files, interpreter.inputs_size());
    return 1;
  }

  for (int i = 0; i < num_input_files; ++i) {
    std::vector<uint8_t> input_bytes = ReadFile(argv[3 + i]);
    if (input_bytes.empty()) {
      return 1;
    }
    TfLiteTensor* input = interpreter.input(i);
    if (input_bytes.size() != input->bytes) {
      MicroPrintf("Input %d size mismatch: file %zu vs tensor %zu", i,
                  input_bytes.size(), input->bytes);
      return 1;
    }
    std::memcpy(input->data.raw, input_bytes.data(), input->bytes);
  }

  if (interpreter.Invoke() != kTfLiteOk) {
    MicroPrintf("Invoke failed");
    return 1;
  }

  const int num_outputs = interpreter.outputs_size();
  for (int i = 0; i < num_outputs; ++i) {
    TfLiteTensor* out = interpreter.output(i);
    char path[512];
    std::snprintf(path, sizeof(path), "%s_%d.bin", output_prefix, i);
    if (!WriteFile(path, out->data.raw, out->bytes)) {
      return 1;
    }
  }

  // Last line: output count (parsed by Python test driver).
  MicroPrintf("num_outputs=%d", num_outputs);
  return 0;
}
