cc_library(
    name = "mmcupose_models",
    srcs = glob(
        [
            "models/**/*.cpp",
            "models/**/*.c",
        ],
        allow_empty = True,
    ),
    hdrs = glob(["models/**/*.h"], allow_empty = True),
    includes = ["."],
)

cc_library(
    name = "mmcupose_custom_kernels",
    srcs = [
        "custom_kernels/conv3d.cc",
        "custom_kernels/range.cc",
        "custom_kernels/reduce_prod.cc",
        "custom_kernels/tile.cc",
        "custom_kernels/topk_v2.cc",
    ],
    hdrs = [
        "custom_kernels/conv3d.h",
        "custom_kernels/range.h",
        "custom_kernels/reduce_prod.h",
        "custom_kernels/register_mmcupose_custom_ops.h",
        "custom_kernels/tile.h",
        "custom_kernels/topk_v2.h",
    ],
    includes = ["."],
    deps = [
        "//tensorflow/lite/micro:micro_framework",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro/kernels:kernel_util",
        "//tensorflow/lite/micro/kernels:micro_ops",
    ],
)

cc_binary(
    name = "profile_mem_lat",
    srcs = [
        "profile_mem_lat.cc",
        "models_registry.h",
    ],
    deps = [
        ":mmcupose_custom_kernels",
        ":mmcupose_models",
        "//tensorflow/lite/micro:micro_framework",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:micro_profiler",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:recording_allocators",
        "//tensorflow/lite/micro:system_setup",
        "//tensorflow/lite/schema:schema_utils",
    ],
)
