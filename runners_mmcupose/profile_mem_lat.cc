/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// tflite-micro Apache License, Version 2.0, modified by @n-rosi

#include <algorithm>
#include <cerrno>
#include <fstream>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "runners_mmcupose/custom_kernels/register_mmcupose_custom_ops.h"
#include "runners_mmcupose/models_registry.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/micro/recording_micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

using OpResolver = tflite::MicroMutableOpResolver<64>;

constexpr size_t kMinArenaSize = 512 * 1024;
constexpr size_t kMaxArenaSize = 24 * 1024 * 1024;

bool PathContains(const char* haystack, const char* needle) {
  return haystack != nullptr && std::strstr(haystack, needle) != nullptr;
}

std::string JoinPath(const std::string& base, const std::string& rel) {
  if (base.empty()) {
    return rel;
  }
  if (base.back() == '/') {
    return base + rel;
  }
  return base + "/" + rel;
}

bool EnsureParentDirectory(const std::string& file_path) {
  const std::size_t slash = file_path.find_last_of('/');
  if (slash == std::string::npos) {
    return true;
  }
  const std::string dir = file_path.substr(0, slash);
  std::string partial;
  partial.reserve(dir.size());
  for (std::size_t i = 0; i < dir.size(); ++i) {
    const char ch = dir[i];
    partial.push_back(ch);
    if (ch == '/' && !partial.empty()) {
      if (mkdir(partial.c_str(), 0755) != 0 && errno != EEXIST) {
        return false;
      }
    }
  }
  if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
    return false;
  }
  return true;
}

class ScopedLogRedirect {
 public:
  explicit ScopedLogRedirect(const std::string& log_path) : active_(false) {
    if (log_path.empty()) {
      return;
    }
    if (!EnsureParentDirectory(log_path)) {
      MicroPrintf("Failed to create log directory for %s", log_path.c_str());
      return;
    }
    stderr_backup_ = dup(fileno(stderr));
    if (stderr_backup_ < 0) {
      MicroPrintf("Failed to backup stderr for %s", log_path.c_str());
      return;
    }
    if (freopen(log_path.c_str(), "w", stderr) == nullptr) {
      close(stderr_backup_);
      stderr_backup_ = -1;
      MicroPrintf("Failed to redirect stderr for %s", log_path.c_str());
      return;
    }
    active_ = true;
  }

  ~ScopedLogRedirect() {
    if (!active_) {
      return;
    }
    std::fflush(stderr);
    dup2(stderr_backup_, fileno(stderr));
    close(stderr_backup_);
  }

  bool active() const { return active_; }

 private:
  bool active_;
  int stderr_backup_ = -1;
};

size_t ResolveInitialArenaSize(const char* model_name,
                               const char* log_relpath) {
  const bool is_large_baseline =
      PathContains(model_name, "large_baseline") ||
      PathContains(log_relpath, "large_baseline");
  const bool is_int8_strategy = PathContains(model_name, "int8_strategy");

  if (is_large_baseline && !is_int8_strategy) {
    return 20 * 1024 * 1024;
  }
  if (is_large_baseline || is_int8_strategy ||
      PathContains(model_name, "original")) {
    return 5 * 1024 * 1024;
  }
  if (PathContains(model_name, "BGAF_wa") ||
      PathContains(log_relpath, "BGAF_wa")) {
    return 4 * 1024 * 1024;
  }
  if (PathContains(model_name, "int16") ||
      PathContains(log_relpath, "int16_") ||
      PathContains(log_relpath, "int8xint16")) {
    return 1024 * 1024;
  }
  return 768 * 1024;
}

bool IsRetryableAllocationFailure(const std::string& log_path) {
  if (log_path.empty()) {
    return false;
  }
  std::fflush(stderr);
  std::ifstream log_file(log_path);
  if (!log_file.is_open()) {
    return false;
  }
  std::string content((std::istreambuf_iterator<char>(log_file)),
                      std::istreambuf_iterator<char>());
  return content.find("Failed to resize buffer") != std::string::npos;
}

void FillRandomInput(TfLiteTensor* input) {
  std::random_device rd;
  std::mt19937 gen(rd());
  const int num_elements = input->bytes / static_cast<int>(sizeof(int8_t));

  if (input->type == kTfLiteInt8) {
    std::uniform_int_distribution<int> dist(-127, 127);
    int8_t* data = input->data.int8;
    for (int i = 0; i < num_elements; ++i) {
      data[i] = static_cast<int8_t>(dist(gen));
    }
    return;
  }

  if (input->type == kTfLiteInt16) {
    std::uniform_int_distribution<int> dist(-32767, 32767);
    int16_t* data = input->data.i16;
    const int int16_elements = input->bytes / static_cast<int>(sizeof(int16_t));
    for (int i = 0; i < int16_elements; ++i) {
      data[i] = static_cast<int16_t>(dist(gen));
    }
    return;
  }

  if (input->type == kTfLiteFloat32) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float* data = input->data.f;
    const int float_elements = input->bytes / static_cast<int>(sizeof(float));
    for (int i = 0; i < float_elements; ++i) {
      data[i] = dist(gen);
    }
    return;
  }

  std::memset(input->data.raw, 0, static_cast<size_t>(input->bytes));
}

TfLiteStatus ProfileMemoryAndLatency(const mmcupose::ModelRegistryEntry& model,
                                     const char* logs_root) {
  const char* model_name = model.symbol;
  std::string log_path;
  if (logs_root != nullptr && logs_root[0] != '\0') {
    log_path = JoinPath(logs_root, std::string(model.log_relpath) + ".txt");
  }

  ScopedLogRedirect log_redirect(
      log_path.empty() ? "" : log_path);
  if (!log_path.empty() && !log_redirect.active()) {
    MicroPrintf("Continuing without file logging for %s", model_name);
  }

  MicroPrintf("========== Profiling model: %s ==========", model_name);
  if (!log_path.empty() && log_redirect.active()) {
    MicroPrintf("Log file: %s", log_path.c_str());
  }

  tflite::MicroProfiler profiler;
  OpResolver op_resolver;
  if (mmcupose::register_mmcupose_custom_ops(op_resolver) != kTfLiteOk) {
    MicroPrintf("Failed to register custom ops for %s", model_name);
    return kTfLiteError;
  }

  const size_t initial_arena_size =
      ResolveInitialArenaSize(model_name, model.log_relpath);
  size_t arena_size = initial_arena_size;
  constexpr int kNumResourceVariables = 1000;

  std::vector<uint8_t> tensor_arena;
  tflite::RecordingMicroInterpreter* interpreter = nullptr;
  tflite::RecordingMicroAllocator* allocator = nullptr;
  tflite::MicroResourceVariables* resource_variables = nullptr;

  while (arena_size <= kMaxArenaSize) {
    tensor_arena.assign(arena_size, 0);
    allocator = tflite::RecordingMicroAllocator::Create(tensor_arena.data(),
                                                        arena_size);
    if (allocator == nullptr) {
      MicroPrintf("Failed to create allocator for %s (arena=%zu bytes)",
                  model_name, arena_size);
      return kTfLiteError;
    }

    resource_variables =
        tflite::MicroResourceVariables::Create(allocator, kNumResourceVariables);
    interpreter = new tflite::RecordingMicroInterpreter(
        tflite::GetModel(model.data), op_resolver, allocator,
        resource_variables, &profiler);

    if (interpreter->AllocateTensors() == kTfLiteOk) {
      break;
    }

    delete interpreter;
    interpreter = nullptr;
    allocator = nullptr;
    resource_variables = nullptr;
    tensor_arena.clear();

    if (!IsRetryableAllocationFailure(log_path)) {
      MicroPrintf("AllocateTensors failed for %s (arena=%zu bytes)", model_name,
                  arena_size);
      return kTfLiteError;
    }

    MicroPrintf(
        "Retrying %s with larger arena (current=%zu bytes)", model_name,
        arena_size);

    if (arena_size >= kMaxArenaSize) {
      MicroPrintf("AllocateTensors failed for %s after reaching max arena "
                  "size (%zu bytes)",
                  model_name, kMaxArenaSize);
      return kTfLiteError;
    }

    arena_size = std::min(arena_size * 2, kMaxArenaSize);
    if (arena_size < kMinArenaSize) {
      arena_size = kMinArenaSize;
    }
  }

  if (interpreter == nullptr) {
    MicroPrintf("AllocateTensors failed for %s", model_name);
    return kTfLiteError;
  }

  MicroPrintf("Tensor arena size: %zu bytes (initial guess: %zu bytes)",
              arena_size, initial_arena_size);
  if (interpreter->inputs_size() != 1) {
    MicroPrintf("Expected 1 input for %s, got %d", model_name,
                interpreter->inputs_size());
    delete interpreter;
    return kTfLiteError;
  }

  TfLiteTensor* input = interpreter->input(0);
  if (input == nullptr) {
    MicroPrintf("Missing input tensor for %s", model_name);
    delete interpreter;
    return kTfLiteError;
  }
  FillRandomInput(input);

  if (interpreter->Invoke() != kTfLiteOk) {
    MicroPrintf("Invoke failed for %s", model_name);
    delete interpreter;
    return kTfLiteError;
  }
  MicroPrintf("");
  profiler.LogTicksPerTagCsv();
  MicroPrintf("");
  interpreter->GetMicroAllocator().PrintAllocations();
  MicroPrintf("");

  delete interpreter;
  return kTfLiteOk;
}

}  // namespace

int main() {
  tflite::InitializeTarget();

  const char* only_model = std::getenv("TFLM_PROFILE_MODEL");
  const char* logs_root = std::getenv("TFLM_PROFILE_LOGS_ROOT");
  if (logs_root == nullptr || logs_root[0] == '\0') {
    logs_root = "logs";
  }

  const mmcupose::ModelRegistryEntry* registry = mmcupose::GetModelRegistry();
  int ok_count = 0;
  int fail_count = 0;
  for (int i = 0; i < mmcupose::kModelRegistryCount; ++i) {
    const mmcupose::ModelRegistryEntry& model = registry[i];
    if (only_model != nullptr && only_model[0] != '\0') {
      const bool match_symbol = std::strcmp(only_model, model.symbol) == 0;
      const bool match_path = std::strcmp(only_model, model.log_relpath) == 0;
      if (!match_symbol && !match_path) {
        continue;
      }
    }
    if (ProfileMemoryAndLatency(model, logs_root) == kTfLiteOk) {
      ++ok_count;
    } else {
      ++fail_count;
      MicroPrintf("Profiling failed for %s", model.symbol);
    }
  }

  MicroPrintf("Profiling done: %d succeeded, %d failed", ok_count, fail_count);
  return fail_count > 0 ? 1 : 0;
}
