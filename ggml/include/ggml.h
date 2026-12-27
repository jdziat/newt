#pragma once

#ifdef GGML_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__) && !defined(GGML_IS_DEVICE_COMPILE)
#        ifdef GGML_BUILD
#            define GGML_API __declspec(dllexport) extern
#        else
#            define GGML_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_API extern
#endif

// TODO: support for clang
#ifdef __GNUC__
#    define GGML_DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define GGML_DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define GGML_DEPRECATED(func, hint) func
#endif

#ifndef __GNUC__
#    define GGML_ATTRIBUTE_FORMAT(...)
#elif defined(__MINGW32__) && !defined(__clang__)
#    define GGML_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#    define GGML_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#    define _WIN32_WINNT 0x0A00
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define GGML_FILE_MAGIC         0x67676d6c // "ggml"
#define GGML_FILE_VERSION       2

#define GGML_QNT_VERSION        2    // bump this on quantization format changes
#define GGML_QNT_VERSION_FACTOR 1000 // do not change this

#define GGML_MAX_DIMS           4
#define GGML_MAX_PARAMS         2048
#define GGML_MAX_SRC            12
#define GGML_MAX_N_THREADS      512
#define GGML_MAX_OP_PARAMS      160

// Speculative tree verification op_params layout shared across CPU, KILN, and CUDA:
// - SSM_CONV:        [0..3] meta (n_nodes | dil<<8), [4..131] int8_t parents[128]
// - GATED_DELTA_NET: [0..15] K, n_pend, keep, meta (n_nodes | n_rep_idx<<8 | rep_stride<<16 | half_v<<20),
//                    [16..143] int8_t parents[128], [144..159] uint8_t rep_idx[16]
#define GGML_TREE_MAX_NODES         128
#define GGML_GDN_REP_PARAMS_OFFSET  144

#ifndef GGML_MAX_NAME
#   define GGML_MAX_NAME        128
#endif

#define GGML_DEFAULT_N_THREADS  4
#define GGML_DEFAULT_GRAPH_SIZE 2048

#if UINTPTR_MAX == 0xFFFFFFFF
    #define GGML_MEM_ALIGN 4
#elif defined(__EMSCRIPTEN__)
// emscripten uses max_align_t == 8, so we need GGML_MEM_ALIGN == 8 for 64-bit wasm.
// (for 32-bit wasm, the first conditional is true and GGML_MEM_ALIGN stays 4.)
// ref: https://github.com/ggml-org/llama.cpp/pull/18628
    #define GGML_MEM_ALIGN 8
#else
    #define GGML_MEM_ALIGN 16
#endif

#define GGML_EXIT_SUCCESS 0
#define GGML_EXIT_ABORTED 1

// TODO: convert to enum https://github.com/ggml-org/llama.cpp/pull/16187#discussion_r2388538726
#define GGML_ROPE_TYPE_NORMAL 0
#define GGML_ROPE_TYPE_NEOX   2
#define GGML_ROPE_TYPE_MROPE  8
#define GGML_ROPE_TYPE_VISION 24
#define GGML_ROPE_TYPE_IMROPE 40 // binary: 101000

#define GGML_MROPE_SECTIONS   4

#define GGML_UNUSED(x) (void)(x)
#ifdef __CUDACC__
template<typename... Args>
__host__ __device__ constexpr inline void ggml_unused_vars_impl(Args&&...) noexcept {}
#define GGML_UNUSED_VARS(...) ggml_unused_vars_impl(__VA_ARGS__)
#else
#define GGML_UNUSED_VARS(...) do { (void)sizeof((__VA_ARGS__, 0)); } while(0)
#endif // __CUDACC__

#define GGML_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))

#ifndef NDEBUG
#   define GGML_UNREACHABLE() do { fprintf(stderr, "statement should be unreachable\n"); abort(); } while(0)
#elif defined(__GNUC__)
#   define GGML_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#   define GGML_UNREACHABLE() __assume(0)
#else
#   define GGML_UNREACHABLE() ((void) 0)
#endif

#ifdef __cplusplus
#   define GGML_NORETURN [[noreturn]]
#elif defined(_MSC_VER)
#   define GGML_NORETURN __declspec(noreturn)
#else
#   define GGML_NORETURN _Noreturn
#endif

#define GGML_ABORT(...) ggml_abort(__FILE__, __LINE__, __VA_ARGS__)
#define GGML_ASSERT(x) if (!(x)) GGML_ABORT("GGML_ASSERT(%s) failed", #x)

// used to copy the number of elements and stride in bytes of tensors into local variables.
// main purpose is to reduce code duplication and improve readability.
//
// example:
//
//    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
//    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb);
//
#define GGML_TENSOR_LOCALS_1(type, prefix, pointer, array) \
    const type prefix##0 = (pointer) ? (pointer)->array[0] : 0; \
    GGML_UNUSED(prefix##0);
#define GGML_TENSOR_LOCALS_2(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_1    (type, prefix, pointer, array) \
    const type prefix##1 = (pointer) ? (pointer)->array[1] : 0; \
    GGML_UNUSED(prefix##1);
#define GGML_TENSOR_LOCALS_3(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_2    (type, prefix, pointer, array) \
    const type prefix##2 = (pointer) ? (pointer)->array[2] : 0; \
    GGML_UNUSED(prefix##2);
#define GGML_TENSOR_LOCALS(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_3  (type, prefix, pointer, array) \
    const type prefix##3 = (pointer) ? (pointer)->array[3] : 0; \
    GGML_UNUSED(prefix##3);

#define GGML_TENSOR_UNARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_BINARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_TERNARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne2, src2, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb2, src2, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_BINARY_OP_LOCALS01 \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

#ifdef  __cplusplus
extern "C" {
#endif

    // Function type used in fatal error callbacks
    typedef void (*ggml_abort_callback_t)(const char * error_message);

    // Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
    // Returns the old callback for chaining
    GGML_API ggml_abort_callback_t ggml_set_abort_callback(ggml_abort_callback_t callback);

    GGML_NORETURN GGML_ATTRIBUTE_FORMAT(3, 4)
    GGML_API void ggml_abort(const char * file, int line, const char * fmt, ...);

    enum ggml_status {
        GGML_STATUS_ALLOC_FAILED = -2,
        GGML_STATUS_FAILED = -1,
        GGML_STATUS_SUCCESS = 0,
        GGML_STATUS_ABORTED = 1,
    };

    // get ggml_status name string
    GGML_API const char * ggml_status_to_string(enum ggml_status status);

    // ieee 754-2008 half-precision float16
    // todo: make this not an integral type
    typedef uint16_t ggml_fp16_t;
    GGML_API float       ggml_fp16_to_fp32(ggml_fp16_t);
    GGML_API ggml_fp16_t ggml_fp32_to_fp16(float);
    GGML_API void        ggml_fp16_to_fp32_row(const ggml_fp16_t *, float *, int64_t);
    GGML_API void        ggml_fp32_to_fp16_row(const float *, ggml_fp16_t *, int64_t);

    // google brain half-precision bfloat16
    typedef struct { uint16_t bits; } ggml_bf16_t;
    GGML_API ggml_bf16_t ggml_fp32_to_bf16(float);
    GGML_API float       ggml_bf16_to_fp32(ggml_bf16_t);  // consider just doing << 16
    GGML_API void        ggml_bf16_to_fp32_row(const ggml_bf16_t *, float *, int64_t);
    GGML_API void        ggml_fp32_to_bf16_row_ref(const float *, ggml_bf16_t *, int64_t);
    GGML_API void        ggml_fp32_to_bf16_row(const float *, ggml_bf16_t *, int64_t);

    typedef struct { uint8_t bits; } ggml_fp8_e4m3_t;

    struct ggml_object;
    struct ggml_context;
    struct ggml_cgraph;

    // note: always add types at the end of the enum to keep backward compatibility
    enum ggml_type {
        GGML_TYPE_F32     = 0,
        GGML_TYPE_F16     = 1,
        GGML_TYPE_Q4_0    = 2,
        GGML_TYPE_Q4_1    = 3,
        // GGML_TYPE_Q4_2 = 4, support has been removed
        // GGML_TYPE_Q4_3 = 5, support has been removed
        GGML_TYPE_Q5_0    = 6,
        GGML_TYPE_Q5_1    = 7,
        GGML_TYPE_Q8_0    = 8,
        GGML_TYPE_Q8_1    = 9,
        GGML_TYPE_Q2_K    = 10,
        GGML_TYPE_Q3_K    = 11,
        GGML_TYPE_Q4_K    = 12,
        GGML_TYPE_Q5_K    = 13,
        GGML_TYPE_Q6_K    = 14,
        GGML_TYPE_Q8_K    = 15,
        GGML_TYPE_IQ2_XXS = 16,
        GGML_TYPE_IQ2_XS  = 17,
        GGML_TYPE_IQ3_XXS = 18,
        GGML_TYPE_IQ1_S   = 19,
        GGML_TYPE_IQ4_NL  = 20,
        GGML_TYPE_IQ3_S   = 21,
        GGML_TYPE_IQ2_S   = 22,
        GGML_TYPE_IQ4_XS  = 23,
        GGML_TYPE_I8      = 24,
        GGML_TYPE_I16     = 25,
        GGML_TYPE_I32     = 26,
        GGML_TYPE_I64     = 27,
        GGML_TYPE_F64     = 28,
        GGML_TYPE_IQ1_M   = 29,
        GGML_TYPE_BF16    = 30,
        // GGML_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
        // GGML_TYPE_Q4_0_4_8 = 32,
        // GGML_TYPE_Q4_0_8_8 = 33,
        GGML_TYPE_TQ1_0   = 34,
        GGML_TYPE_TQ2_0   = 35,
        // GGML_TYPE_IQ4_NL_4_4 = 36,
        // GGML_TYPE_IQ4_NL_4_8 = 37,
        // GGML_TYPE_IQ4_NL_8_8 = 38,
        GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
        GGML_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
        GGML_TYPE_Q1_0    = 41,
        GGML_TYPE_Q2_0    = 42,
        GGML_TYPE_F8_E4M3 = 43,
        GGML_TYPE_NF4     = 44, // NormalFloat4 (QLoRA non-uniform 4-bit, online quantization at training time)
        GGML_TYPE_TQ3_0   = 45, // TurboQuant 3-bit (3.5 bpw, 8-centroid Lloyd-Max scalar quantization)
        GGML_TYPE_TQ4_0   = 46, // TurboQuant 4-bit (4.5 bpw, Q4_0 + Hadamard rotation)
        GGML_TYPE_PQ5_0   = 47, // PolarQuant 5-bit (8.25 bpw INT8, L2-norm + Hadamard, block=128)
        GGML_TYPE_PQ3_0   = 48, // PolarQuant 3-bit (3.25 bpw, L2-norm + Hadamard, block=128)
        GGML_TYPE_PQ4_0   = 49, // PolarQuant 4-bit (4.25 bpw, L2-norm + Hadamard, nibble-packed, block=128)
        GGML_TYPE_PQ4_1   = 50, // PolarQuant 4-bit (4.125 bpw, QK=128, single scale)
        GGML_TYPE_OSCAR2  = 51, // OSCAR INT2 rotated KV cache (2.25 bpw, QK=128)
        GGML_TYPE_TQ2_QJL = 52, // TurboQuant 2-bit + 1-bit QJL KV cache (3.25 bpw, QK=128)
        GGML_TYPE_TQ3_QJL = 53, // TurboQuant 3-bit + 1-bit QJL KV cache (4.25 bpw, QK=128)
        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128
        GGML_TYPE_PQ4_2   = 210, // Pre-scaled Octo-16 INT8 Lloyd-Max + Rademacher FWHT-128 (4.50 bpw, QK=256, 16B-aligned)
        GGML_TYPE_COUNT   = 211,
    };

    // [TAG_GGML_PREC]
    // this enum is used to declare the allowed numerical precision/data-types types that can be used during the compute of an op
    // the declared types can be:
    //  - result accumulation type
    //  - source tensor data representation type
    //  - etc.
    // the precision parameters are stored as ggml_tensor.op_params to the respective ops
    enum ggml_prec {
        GGML_PREC_UNDEFINED = 0,
        GGML_PREC_F32       = 10,
        GGML_PREC_BF16      = 15,
        GGML_PREC_F16       = 20,
        GGML_PREC_Q8        = 30,
        GGML_PREC_Q4        = 40,
    };

    // op hint
    enum ggml_op_hint {
        GGML_HINT_NONE             = 0,
        GGML_HINT_SRC0_IS_HADAMARD = 1,
    };

    // model file types
    // [DEPRECATED] will be removed in v2 [TAG_GGML_VERSION_MAJOR_UPDATE]
    enum ggml_ftype {
        GGML_FTYPE_UNKNOWN        = -1,
        GGML_FTYPE_ALL_F32        = 0,
        GGML_FTYPE_MOSTLY_F16     = 1,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_0    = 2,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_1    = 3,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4, // tok_embeddings.weight and output.weight are F16
        GGML_FTYPE_MOSTLY_Q8_0    = 7,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_0    = 8,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_1    = 9,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q2_K    = 10, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q3_K    = 11, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_K    = 12, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_K    = 13, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q6_K    = 14, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_XXS = 15, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_XS  = 16, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ3_XXS = 17, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ1_S   = 18, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ4_NL  = 19, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ3_S   = 20, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_S   = 21, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ4_XS  = 22, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ1_M   = 23, // except 1d tensors
        GGML_FTYPE_MOSTLY_BF16    = 24, // except 1d tensors
        GGML_FTYPE_MOSTLY_MXFP4   = 25, // except 1d tensors
        GGML_FTYPE_MOSTLY_NVFP4   = 26, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q1_0    = 27, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q2_0    = 28, // except 1d tensors
        GGML_FTYPE_MOSTLY_F8_E4M3 = 29, // except 1d tensors
        GGML_FTYPE_MOSTLY_NF4     = 30, // except 1d tensors (QLoRA NormalFloat4)
        GGML_FTYPE_MOSTLY_TQ3_0   = 31, // except 1d tensors (TurboQuant 3-bit, 3.5 bpw)
        GGML_FTYPE_MOSTLY_TQ4_0   = 32, // except 1d tensors (TurboQuant 4-bit + Hadamard, 4.5 bpw)
        GGML_FTYPE_MOSTLY_PQ5_0   = 33, // except 1d tensors (PolarQuant 5-bit, 8.25 bpw)
        GGML_FTYPE_MOSTLY_PQ3_0   = 34, // except 1d tensors (PolarQuant 3-bit, 3.25 bpw)
        GGML_FTYPE_MOSTLY_PQ4_0   = 35, // except 1d tensors (PolarQuant 4-bit, 4.25 bpw)
        GGML_FTYPE_MOSTLY_PQ4_1   = 36, // except 1d tensors (PolarQuant 4-bit, 4.125 bpw, QK=128)
        GGML_FTYPE_MOSTLY_PTQ1_0  = 129, // except 1d tensors
        GGML_FTYPE_MOSTLY_PQ4_2   = 210, // except 1d tensors (PQ4_2 4.50 bpw, QK=256)
    };

    // available tensor operations:
    // note: add new entries at the end of the enum. reorder (if needed) upon major version bumps [TAG_GGML_VERSION_MAJOR_UPDATE]
    enum ggml_op {
        GGML_OP_NONE = 0,

        GGML_OP_DUP,
        GGML_OP_ADD,
        GGML_OP_ADD_ID,
        GGML_OP_ACC,
        GGML_OP_SUB,
        GGML_OP_MUL,
        GGML_OP_DIV,
        GGML_OP_SQR,
        GGML_OP_SQRT,
        GGML_OP_LOG,
        GGML_OP_SIN,
        GGML_OP_COS,
        GGML_OP_SUM,
        GGML_OP_SUM_ROWS,
        GGML_OP_CUMSUM,
        GGML_OP_MEAN,
        GGML_OP_ARGMAX,
        GGML_OP_COUNT_EQUAL,
        GGML_OP_REPEAT,
        GGML_OP_REPEAT_BACK,
        GGML_OP_CONCAT,
        GGML_OP_SILU_BACK,
        GGML_OP_GELU_BACK,
        GGML_OP_NORM, // normalize
        GGML_OP_NORM_BACK,
        GGML_OP_RMS_NORM,
        GGML_OP_RMS_NORM_BACK,
        GGML_OP_GROUP_NORM,
        GGML_OP_L2_NORM,
        GGML_OP_L2_NORM_BACK,

        GGML_OP_MUL_MAT,
        GGML_OP_MUL_MAT_ID,
        GGML_OP_OUT_PROD,
        GGML_OP_MUL_MAT_ID_BACK_W,
        GGML_OP_MUL_MAT_ID_BACK_X,

        GGML_OP_SCALE,
        GGML_OP_SET,
        GGML_OP_CPY,
        GGML_OP_CONT,
        GGML_OP_RESHAPE,
        GGML_OP_VIEW,
        GGML_OP_PERMUTE,
        GGML_OP_TRANSPOSE,
        GGML_OP_GET_ROWS,
        GGML_OP_GET_ROWS_BACK,
        GGML_OP_SET_ROWS,
        GGML_OP_DIAG,
        GGML_OP_SOFT_MAX,
        GGML_OP_SOFT_MAX_BACK,
        GGML_OP_ROPE,
        GGML_OP_ROPE_BACK,
        GGML_OP_CLAMP,
        GGML_OP_FWHT,
        GGML_OP_CONV_TRANSPOSE_1D,
        GGML_OP_IM2COL,
        GGML_OP_IM2COL_BACK,
        GGML_OP_IM2COL_3D,
        GGML_OP_COL2IM_1D,
        GGML_OP_CONV_2D,
        GGML_OP_CONV_3D,
        GGML_OP_CONV_2D_DW,
        GGML_OP_CONV_TRANSPOSE_2D,
        GGML_OP_POOL_1D,
        GGML_OP_POOL_2D,
        GGML_OP_POOL_2D_BACK,
        GGML_OP_UPSCALE,
        GGML_OP_PAD,
        GGML_OP_PAD_REFLECT_1D,
        GGML_OP_ROLL,
        GGML_OP_ARANGE,
        GGML_OP_TIMESTEP_EMBEDDING,
        GGML_OP_ARGSORT,
        GGML_OP_TOP_K,
        GGML_OP_TOP_K_MASK_INPLACE,
        GGML_OP_LEAKY_RELU,
        GGML_OP_TRI,
        GGML_OP_FILL,

        GGML_OP_FLASH_ATTN_EXT,
        GGML_OP_SPARSE_ATTN,
        GGML_OP_SKETCH_TOPK,
        GGML_OP_FLASH_ATTN_BACK,
        GGML_OP_SSM_CONV,
        GGML_OP_SSM_CONV_BACK,
        GGML_OP_SSM_SCAN,
        GGML_OP_KDA_STEP,
        GGML_OP_KDA_CONV,
        GGML_OP_WIN_PART,
        GGML_OP_WIN_UNPART,
        GGML_OP_GET_REL_POS,
        GGML_OP_ADD_REL_POS,
        GGML_OP_RWKV_WKV6,
        GGML_OP_GATED_LINEAR_ATTN,
        GGML_OP_RWKV_WKV7,
        GGML_OP_SOLVE_TRI,
        GGML_OP_GATED_DELTA_NET,
        GGML_OP_LIGHTNING_INDEXER,
        GGML_OP_DSV4_HC_COMB,
        GGML_OP_DSV4_HC_PRE,
        GGML_OP_DSV4_HC_POST,
        GGML_OP_TOP_K_MASK,

        GGML_OP_UNARY,

        GGML_OP_MAP_CUSTOM1,
        GGML_OP_MAP_CUSTOM2,
        GGML_OP_MAP_CUSTOM3,

        GGML_OP_CUSTOM,

        GGML_OP_CROSS_ENTROPY_LOSS,
        GGML_OP_CROSS_ENTROPY_LOSS_BACK,
        GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED,
        GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK,
        GGML_OP_OPT_STEP_ADAMW,
        GGML_OP_OPT_STEP_SGD,

        GGML_OP_GLU,
        GGML_OP_GLU_BACK,

        GGML_OP_MUL_MAT_LORA,

        GGML_OP_ADD_SCALED,  // dst = src0 + scale * src1

        GGML_OP_MHC_PRE,     // fused manifold hyper-connection (mHC) weights + collapse, see ggml_mhc_pre
        GGML_OP_MHC_POST,    // fused mHC expand, see ggml_mhc_post
        GGML_OP_DSA_ATTN,    // fused sparse latent attention (GLM DSA prefill), see ggml_dsa_attn
        GGML_OP_DSA_IDX_REDUCE, // fused relu / head-weighted sum of the DSA indexer scores, see ggml_dsa_idx_reduce
        GGML_OP_DSV4_ACTQ,   // DeepSeek-V4 activation quantization simulation (fp8 e4m3 / fp4 e2m1 block quant + dequant), see ggml_dsv4_actq
        GGML_OP_DSV4_MOE_WSUM, // DeepSeek-V4 routed-expert weighted sum over the expert dim, see ggml_dsv4_moe_wsum
        GGML_OP_DSV4_IDX_SCORE, // DeepSeek-V4 indexer score: sum_h relu(q_h . k_s) * w_h + mask, never materialising [n_vis, n_head, T], see ggml_dsv4_idx_score
        GGML_OP_DSV4_TOPK,   // DeepSeek-V4 sorted top-k indices of the rows (descending, ties to the LOWEST index), see ggml_dsv4_topk
        GGML_OP_LITTLEBIT_MUL_MAT, // LittleBit factored 1-bit linear Y = X W^T, W = diag(h) U diag(l) V^T diag(g), see ggml_littlebit_mul_mat
        GGML_OP_LITTLEBIT_MUL_MAT_ID, // the same with one factor set per expert, selected by ids (like MUL_MAT_ID), see ggml_littlebit_mul_mat_id
        GGML_OP_LITTLEBIT_UNPACK, // unpack packed 1-bit sign matrix I8 [ceil(r/8), rows] -> F32 [r, rows] (+1/-1) for Tier 2A scales-only QAT
        GGML_OP_TOPK_TAIL_KL,     // exact tail-preserving Top-K KL divergence on logits [V, T] against cached teacher (idx [K, T], logp [K, T])
        GGML_OP_TOPK_TAIL_KL_BACK, // backward pass of GGML_OP_TOPK_TAIL_KL w.r.t. student logits [V, T]
        GGML_OP_OPT_STEP_EX, // extended optimizer step (Lion, Adafactor, 8-bit AdamW, SGD momentum, AdamW) on F32 / BF16 / F16 parameters with stochastic rounding, see ggml_opt_step_ex
        GGML_OP_TEQUILA_MUL_MAT,       // Tequila 1.58-bit packed 5-trit/byte ternary linear Y = (alpha * W_tern) X + bias, see ggml_tequila_mul_mat
        GGML_OP_TEQUILA_MUL_MAT_ID,    // Tequila 1.58-bit expert stack (MoE), selected per (slot, token) by ids, see ggml_tequila_mul_mat_id
        GGML_OP_SPARSE_CSR_MUL_MAT,    // Sparse CSR FP16/F32 super-weight residual Y = W_csr X, see ggml_sparse_csr_mul_mat
        GGML_OP_SPARSE_CSR_MUL_MAT_ID, // Sparse CSR FP16/F32 super-weight residual per expert (MoE), see ggml_sparse_csr_mul_mat_id
        GGML_OP_SUPER_EXPERT_ROUTE,    // Super-Expert routing: maps routed expert ids to se_slot_ids (I32) or se_mask (F32), see ggml_super_expert_route_{ids,mask}
        GGML_OP_NESTQUANT_E8_MUL_MAT,     // NestQuant 8D Gosset E8 nested lattice linear (E8/q*E8) + optional fused SVDQuant FP16 L1/L2 branch
        GGML_OP_NESTQUANT_E8_MUL_MAT_ID,  // NestQuant 8D Gosset E8 expert stack (MoE), selected per (slot, token) by ids + optional SVDQuant
        GGML_OP_FLUTE_LUT_MUL_MAT,        // FLUTE pre-expanded SRAM-LUT linear (2/4-bit) + optional fused SVDQuant FP16 L1/L2 branch
        GGML_OP_FLUTE_LUT_MUL_MAT_ID,     // FLUTE pre-expanded SRAM-LUT expert stack (MoE), selected per (slot, token) by ids + optional SVDQuant
        GGML_OP_QTIP_MUL_MAT,             // QTIP bitshift trellis VQ linear (L-bit shift register, R-bit packed stream)
        GGML_OP_QTIP_MUL_MAT_ID,          // QTIP bitshift trellis VQ expert stack (MoE), selected per (slot, token) by ids
        GGML_OP_DYNAEXQ_OVERRIDE_ID,      // DynaExq post-floor hot-expert FP8/F16 override (replaces resident hot experts, keeps 1-bit floor for cold)
        GGML_OP_BITCOS_MUL_MAT,           // BITCOS zero-density ternary linear (~1.48 bpw): bitmap + compacted signs + row_nz_off + scales + optional bias, see ggml_bitcos_mul_mat
        GGML_OP_BITCOS_MUL_MAT_ID,        // BITCOS zero-density ternary expert stack (MoE), selected per (slot, token) by ids, see ggml_bitcos_mul_mat_id
        GGML_OP_TUCKER_CONTRACT,          // 3D/4D Tucker core contraction (mode 0: direct core*z_in*u_e*scale; mode 1: mode-3 reduce all_c*u_e*scale)

        GGML_OP_SLEEP,

        GGML_OP_SIGMOID_BACK,
        GGML_OP_MOE_SPEC_MASK,
        GGML_OP_KV_2KB_ENCODE,
        GGML_OP_KV_2KB_ATTN,

        GGML_OP_COUNT,
    };

    enum ggml_unary_op {
        GGML_UNARY_OP_ABS,
        GGML_UNARY_OP_SGN,
        GGML_UNARY_OP_NEG,
        GGML_UNARY_OP_STEP,
        GGML_UNARY_OP_TANH,
        GGML_UNARY_OP_ELU,
        GGML_UNARY_OP_RELU,
        GGML_UNARY_OP_SIGMOID,
        GGML_UNARY_OP_GELU,
        GGML_UNARY_OP_GELU_QUICK,
        GGML_UNARY_OP_SILU,
        GGML_UNARY_OP_HARDSWISH,
        GGML_UNARY_OP_HARDSIGMOID,
        GGML_UNARY_OP_EXP,
        GGML_UNARY_OP_EXPM1,
        GGML_UNARY_OP_SOFTPLUS,
        GGML_UNARY_OP_GELU_ERF,
        GGML_UNARY_OP_XIELU,
        GGML_UNARY_OP_FLOOR,
        GGML_UNARY_OP_CEIL,
        GGML_UNARY_OP_ROUND,
        GGML_UNARY_OP_TRUNC,
        GGML_UNARY_OP_SIGN_STE,       // forward: +1 for x >= 0 else -1 (the packing convention); backward: d/dx tanh(k x) (LittleBit SmoothSign)
        GGML_UNARY_OP_MXFP4_EDEN_STE, // forward: Quartet II MS-EDEN unbiased NVFP4 (B=16) / MXFP4 (B=32); backward: identity STE

        GGML_UNARY_OP_COUNT,
    };

    enum ggml_glu_op {
        GGML_GLU_OP_REGLU,
        GGML_GLU_OP_GEGLU,
        GGML_GLU_OP_SWIGLU,
        GGML_GLU_OP_SWIGLU_OAI,
        GGML_GLU_OP_GEGLU_ERF,
        GGML_GLU_OP_GEGLU_QUICK,
        GGML_GLU_OP_SWIGLU_LIMIT,
        GGML_GLU_OP_SWIGLU_CLAMP,

        GGML_GLU_OP_COUNT,
    };

    enum ggml_object_type {
        GGML_OBJECT_TYPE_TENSOR,
        GGML_OBJECT_TYPE_GRAPH,
        GGML_OBJECT_TYPE_WORK_BUFFER
    };

    enum ggml_log_level {
        GGML_LOG_LEVEL_NONE  = 0,
        GGML_LOG_LEVEL_DEBUG = 1,
        GGML_LOG_LEVEL_INFO  = 2,
        GGML_LOG_LEVEL_WARN  = 3,
        GGML_LOG_LEVEL_ERROR = 4,
        GGML_LOG_LEVEL_CONT  = 5, // continue previous log
    };

    // this tensor...
    enum ggml_tensor_flag {
        GGML_TENSOR_FLAG_INPUT   =  1, // ...is an input for the GGML compute graph
        GGML_TENSOR_FLAG_OUTPUT  =  2, // ...is an output for the GGML compute graph
        GGML_TENSOR_FLAG_PARAM   =  4, // ...contains trainable parameters
        GGML_TENSOR_FLAG_LOSS       =  8, // ...defines loss for numerical optimization (multiple loss tensors add up)
        GGML_TENSOR_FLAG_COMPUTE    = 16, // ...must be computed
        GGML_TENSOR_FLAG_CHECKPOINT = 32, // ...activation preserved for gradient checkpointing (others are recomputed)
    };

    enum ggml_tri_type {
        GGML_TRI_TYPE_UPPER_DIAG = 0,
        GGML_TRI_TYPE_UPPER      = 1,
        GGML_TRI_TYPE_LOWER_DIAG = 2,
        GGML_TRI_TYPE_LOWER      = 3,
    };

    struct ggml_init_params {
        // memory pool
        size_t mem_size;   // bytes
        void * mem_buffer; // if NULL, memory will be allocated internally
        bool   no_alloc;   // don't allocate memory for the tensor data
    };

    // n-dimensional tensor
    struct ggml_tensor {
        enum ggml_type type;

        struct ggml_backend_buffer * buffer;

        int64_t ne[GGML_MAX_DIMS]; // number of elements
        size_t  nb[GGML_MAX_DIMS]; // stride in bytes:
                                   // nb[0] = ggml_type_size(type)
                                   // nb[1] = nb[0]   * (ne[0] / ggml_blck_size(type)) + padding
                                   // nb[i] = nb[i-1] * ne[i-1]

        // compute data
        enum ggml_op op;

        // op params - allocated as int32_t for alignment
        int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];

        int32_t flags;

        struct ggml_tensor * src[GGML_MAX_SRC];

        // source tensor and offset for views
        struct ggml_tensor * view_src;
        size_t               view_offs;

        void * data;

        char name[GGML_MAX_NAME];

        void * extra; // extra things e.g. for ggml-cuda.cu

        char padding[8];
    };

    static const size_t GGML_TENSOR_SIZE = sizeof(struct ggml_tensor);

    typedef struct ggml_tensor * ggml_tensor_t;

    // Abort callback
    // If not NULL, called before ggml computation
    // If it returns true, the computation is aborted
    typedef bool (*ggml_abort_callback)(void * data);


    //
    // GUID
    //

    // GUID types
    typedef uint8_t ggml_guid[16];
    typedef ggml_guid * ggml_guid_t;

    GGML_API bool ggml_guid_matches(ggml_guid_t guid_a, ggml_guid_t guid_b);

    // misc

    GGML_API const char * ggml_version(void);
    GGML_API const char * ggml_commit(void);

    GGML_API void    ggml_time_init(void); // call this once at the beginning of the program
    GGML_API int64_t ggml_time_ms(void);
    GGML_API int64_t ggml_time_us(void);
    GGML_API int64_t ggml_cycles(void);
    GGML_API int64_t ggml_cycles_per_ms(void);

    // accepts a UTF-8 path, even on Windows
    GGML_API FILE *  ggml_fopen(const char * fname, const char * mode);

    GGML_API void    ggml_print_object (const struct ggml_object * obj);
    GGML_API void    ggml_print_objects(const struct ggml_context * ctx);

    GGML_API int64_t ggml_nelements (const struct ggml_tensor * tensor);
    GGML_API int64_t ggml_nrows     (const struct ggml_tensor * tensor);
    GGML_API size_t  ggml_nbytes    (const struct ggml_tensor * tensor);
    GGML_API size_t  ggml_nbytes_pad(const struct ggml_tensor * tensor); // same as ggml_nbytes() but padded to GGML_MEM_ALIGN

    GGML_API int64_t ggml_blck_size(enum ggml_type type);
    GGML_API size_t  ggml_type_size(enum ggml_type type);             // size in bytes for all elements in a block
    GGML_API size_t  ggml_row_size (enum ggml_type type, int64_t ne); // size in bytes for all elements in a row

    GGML_API const char * ggml_type_name(enum ggml_type type);
    GGML_API const char * ggml_op_name  (enum ggml_op   op);
    GGML_API const char * ggml_op_symbol(enum ggml_op   op);

    GGML_API const char * ggml_unary_op_name(enum ggml_unary_op op);
    GGML_API const char * ggml_glu_op_name(enum ggml_glu_op op);
    GGML_API const char * ggml_op_desc(const struct ggml_tensor * t); // unary or op name

    GGML_API size_t  ggml_element_size(const struct ggml_tensor * tensor);

    GGML_API bool    ggml_is_quantized(enum ggml_type type);
    GGML_API bool    ggml_needs_scale(enum ggml_type type);

    // TODO: temporary until model loading of ggml examples is refactored
    GGML_API enum ggml_type ggml_ftype_to_ggml_type(enum ggml_ftype ftype);

    GGML_API bool ggml_is_transposed(const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_permuted  (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_empty     (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_view      (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_scalar    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_vector    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_matrix    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_3d        (const struct ggml_tensor * tensor);
    GGML_API int  ggml_n_dims       (const struct ggml_tensor * tensor); // returns 1 for scalars

    // returns whether the tensor elements can be iterated over with a flattened index (no gaps, no permutation)
    GGML_API bool ggml_is_contiguous  (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_contiguous_0(const struct ggml_tensor * tensor); // same as ggml_is_contiguous()
    GGML_API bool ggml_is_contiguous_1(const struct ggml_tensor * tensor); // contiguous for dims >= 1
    GGML_API bool ggml_is_contiguous_2(const struct ggml_tensor * tensor); // contiguous for dims >= 2

    GGML_API bool ggml_is_contiguous_to_1(const struct ggml_tensor * tensor); // contiguous for dims < 1
    GGML_API bool ggml_is_contiguous_to_2(const struct ggml_tensor * tensor); // contiguous for dims < 2
    GGML_API bool ggml_is_contiguous_to_3(const struct ggml_tensor * tensor); // contiguous for dims < 3

    // returns whether the tensor elements are allocated as one contiguous block of memory (no gaps, but permutation ok)
    GGML_API bool ggml_is_contiguously_allocated(const struct ggml_tensor * tensor);

    // true for tensor that is stored in memory as CxWxHxN and has been permuted to WxHxCxN
    GGML_API bool ggml_is_contiguous_channels(const struct ggml_tensor * tensor);

    // true if the elements in dimension 0 are contiguous, or there is just 1 block of elements
    GGML_API bool ggml_is_contiguous_rows(const struct ggml_tensor * tensor);

    GGML_API bool ggml_are_same_shape (const struct ggml_tensor * t0, const struct ggml_tensor * t1);
    GGML_API bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1);

    GGML_API bool ggml_can_repeat(const struct ggml_tensor * t0, const struct ggml_tensor * t1);

    // use this to compute the memory overhead of a tensor
    GGML_API size_t ggml_tensor_overhead(void);

    GGML_API bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes);

    // main

    GGML_API struct ggml_context * ggml_init (struct ggml_init_params params);
    GGML_API void                  ggml_reset(struct ggml_context * ctx);
    GGML_API void                  ggml_free (struct ggml_context * ctx);

    GGML_API size_t  ggml_used_mem(const struct ggml_context * ctx);

    GGML_API bool    ggml_get_no_alloc(struct ggml_context * ctx);
    GGML_API void    ggml_set_no_alloc(struct ggml_context * ctx, bool no_alloc);

    GGML_API void *  ggml_get_mem_buffer     (const struct ggml_context * ctx);
    GGML_API size_t  ggml_get_mem_size       (const struct ggml_context * ctx);
    GGML_API size_t  ggml_get_max_tensor_size(const struct ggml_context * ctx);

    // type of the results of the ops that compute new activations, for now only MUL_MAT and MUL_MAT_ID
    // ggml_conv_1d, ggml_conv_2d, ggml_conv_3d and their _dw variants are built on MUL_MAT, so their results follow it too
    // GGML_TYPE_F32 (default) or GGML_TYPE_BF16; to keep one op in F32, set F32 before it and set the type back after it
    // not every backend supports a BF16 result or every op that reads one: check with ggml_backend_dev_supports_op before using BF16
    GGML_API void           ggml_set_compute_type(struct ggml_context * ctx, enum ggml_type type);
    GGML_API enum ggml_type ggml_get_compute_type(const struct ggml_context * ctx);

    // change the result type of one MUL_MAT or MUL_MAT_ID op to GGML_TYPE_F32 or GGML_TYPE_BF16, for example to keep the logits in F32 in a context whose compute type is BF16:
    //
    //   struct ggml_tensor * logits = ggml_mul_mat(ctx, output, cur); // BF16 result
    //   ggml_set_type(logits, GGML_TYPE_F32);                         // F32 result
    //
    // call it right after creating the op, before the result is used as an input: later ops take their types when they are created
    // the result must not have memory yet (no_alloc context) and must not be a view
    GGML_API void ggml_set_type(struct ggml_tensor * tensor, enum ggml_type type);

    GGML_API struct ggml_tensor * ggml_new_tensor(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int    n_dims,
            const int64_t *ne);

    GGML_API struct ggml_tensor * ggml_new_tensor_1d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0);

    GGML_API struct ggml_tensor * ggml_new_tensor_2d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1);

    GGML_API struct ggml_tensor * ggml_new_tensor_3d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2);

    GGML_API struct ggml_tensor * ggml_new_tensor_4d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2,
            int64_t ne3);

    GGML_API void * ggml_new_buffer(struct ggml_context * ctx, size_t nbytes);

    GGML_API struct ggml_tensor * ggml_dup_tensor (struct ggml_context * ctx, const struct ggml_tensor * src);
    GGML_API struct ggml_tensor * ggml_view_tensor(struct ggml_context * ctx, struct ggml_tensor * src);

    // Context tensor enumeration and lookup
    GGML_API struct ggml_tensor * ggml_get_first_tensor(const struct ggml_context * ctx);
    GGML_API struct ggml_tensor * ggml_get_next_tensor (const struct ggml_context * ctx, struct ggml_tensor * tensor);
    GGML_API struct ggml_tensor * ggml_get_tensor(struct ggml_context * ctx, const char * name);

    // Converts a flat index into coordinates
    GGML_API void ggml_unravel_index(const struct ggml_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3);

    GGML_API enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * tensor);
    GGML_API enum ggml_glu_op ggml_get_glu_op(const struct ggml_tensor * tensor);

    GGML_API void *  ggml_get_data    (const struct ggml_tensor * tensor);
    GGML_API float * ggml_get_data_f32(const struct ggml_tensor * tensor);

    GGML_API const char *         ggml_get_name   (const struct ggml_tensor * tensor);
    GGML_API struct ggml_tensor * ggml_set_name   (      struct ggml_tensor * tensor, const char * name);
    GGML_ATTRIBUTE_FORMAT(2, 3)
    GGML_API struct ggml_tensor * ggml_format_name(      struct ggml_tensor * tensor, const char * fmt, ...);

    // Tensor flags
    GGML_API void ggml_set_input(struct ggml_tensor * tensor);
    GGML_API void ggml_set_output(struct ggml_tensor * tensor);
    GGML_API void ggml_set_param(struct ggml_tensor * tensor);
    GGML_API void ggml_set_loss(struct ggml_tensor * tensor);
    GGML_API void ggml_set_checkpoint(struct ggml_tensor * tensor);

    //
    // operations on tensors with backpropagation
    //

    GGML_API struct ggml_tensor * ggml_dup(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_dup_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_add(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_add_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_add_cast(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            enum   ggml_type      type);

    // dst = a + scale * b
    GGML_API struct ggml_tensor * ggml_add_scaled(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 scale);

    // Fused manifold hyper-connection (mHC, GLM-5.3 / DeepSeek) "pre" step for hc residual streams, F32 only.
    //   x:     [n_embd, hc, n_tokens] contiguous streams
    //   z:     [(2+hc)*hc, n_tokens] = fn @ x_flat, the mixing logits of the UNNORMALISED flattened x (the RMS
    //          normalisation over hc*n_embd with rms_eps is applied inside, z is linear in x). z may be [(2+hc)*hc, n_tokens, n_part]:
    //          n_part split-K partial sums (chunks of the contraction), added here instead of by a separate op
    //   base:  [(2+hc)*hc], scale: [3]
    // pre  = sigmoid(z[0:hc]*inv_rms*scale[0] + base[0:hc]) + hc_eps
    // post = 2*sigmoid(z[hc:2hc]*inv_rms*scale[1] + base[hc:2hc])
    // C    = softmax_j(z[2hc+i*hc+j]*inv_rms*scale[2] + base[...]) + hc_eps, column-normalise, then sinkhorn_iters-1 times
    //        (row-normalise, column-normalise), every division by (sum + hc_eps)
    // u    = sum_n pre[n] * x[:, n]
    // Result: 1-D F32 of (n_embd + (2+hc)*hc) * n_tokens elements: u [n_embd, n_tokens] contiguous first, then per token
    // { pre[hc], post[hc], C[hc*hc] } with C[i][j] at i*hc + j.
    GGML_API struct ggml_tensor * ggml_mhc_pre(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * z,
            struct ggml_tensor  * base,
            struct ggml_tensor  * scale,
            float                 rms_eps,
            float                 hc_eps,
            int                   sinkhorn_iters);

    // Fused mHC expand: dst[:, j, t] = post[t][j] * a[:, t] + sum_i C[t][i][j] * x[:, i, t]
    //   x: [n_embd, hc, n_tokens] contiguous, a: [n_embd, n_tokens] (rows contiguous), w: the ggml_mhc_pre result for x's shape
    GGML_API struct ggml_tensor * ggml_mhc_post(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * a,
            struct ggml_tensor  * w);

    // Fused sparse latent attention (MLA weight absorption: K and V are both the shared latent cache row c):
    //   out[:, h, t] = sum_s p[s] * ckv[:, idx[s, t]],  p = softmax over the VALID slots s (idx[s, t] >= 0) of scale * qa[:, h, t] . ckv[:, idx[s, t]]
    // A query with no valid slot gives zeros. Nothing of size width * T * lora or N is materialised.
    //   qa:  [lora, n_head, T] F32 (absorbed queries; ne[0] contiguous), lora % 4 == 0, lora <= 512
    //   ckv: [lora, N] F32 or F16 (the cache view; ne[0] contiguous)
    //   idx: [width, T] I32 (cache cell per slot, -1 = invalid)
    //   out: [lora, n_head, T] F32
    GGML_API struct ggml_tensor * ggml_dsa_attn(
            struct ggml_context * ctx,
            struct ggml_tensor  * qa,
            struct ggml_tensor  * ckv,
            struct ggml_tensor  * idx,
            float                 scale);

    // GLM DSA indexer score reduction over the heads: out[p, t] = sum_h w[h, t] * relu(scale * s[p, h, t])
    //   s: [n_pool, H, T] F32 contiguous (the pool-key dot products), w: [H, T] F32 contiguous, out: [n_pool, T] F32
    // Replaces scale, relu, mul, cont(permute), sum_rows: five passes over the (large) score tensor become one.
    GGML_API struct ggml_tensor * ggml_dsa_idx_reduce(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * w,
            float                 scale);

    // DeepSeek-V4 activation quantization simulation (the checkpoint was trained quantization-aware: model.py applies act_quant / fp4_act_quant IN PLACE to
    // the KV nope dims, the compressed entries and the indexer q / keys; kernel.py act_quant_kernel / fp4_quant_kernel, inplace branch): per block of `block`
    // values along ne[0], s = max(amax, floor) * (1/max_val) rounded UP to a power of two (ue8m0; fast_round_scale: ceil(log2) from the float bits) when
    // round_scale, y = round_to_nearest_even_in_the_format(clamp(x / s, -max_val, max_val)) * s.
    //   GGML_DSV4_ACTQ_FP8_E4M3: max_val 448, amax floor 1e-4 (block 64 in the model; round_scale = true is the model's scale_fmt "ue8m0")
    //   GGML_DSV4_ACTQ_FP4_E2M1: max_val 6, amax floor 6 * 2^-126, scale always rounded (block 32 in the model)
    // Pure per-block function (no state, identical on every rank). Non-finite elements pass through unchanged and do not enter the block's amax (a policy of this
    // op: the kernel's behaviour on NaN / Inf is not specified). Negative zero stays negative zero.
    //   a: F32, ne[0] % block == 0, ne[0] contiguous (nb[0] == 4; rows may be strided views); result: F32, contiguous, shape of a
    enum ggml_dsv4_actq_mode {
        GGML_DSV4_ACTQ_FP8_E4M3 = 0,
        GGML_DSV4_ACTQ_FP4_E2M1 = 1,
    };
    GGML_API struct ggml_tensor * ggml_dsv4_actq(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   mode,
            int                   block,
            bool                  round_scale);

    // DeepSeek-V4 routed-expert combination: dst[e, t] = sum_i x[e, i, t] * w[0, i, t], accumulated in order i = 0, 1, ... in float32 (the plain graph's
    // mul, then one add per expert). x: F32 [n_embd, n_used, T] contiguous (the MUL_MAT_ID output), w: F32 [1, n_used, T] contiguous; result F32 [n_embd, T]
    GGML_API struct ggml_tensor * ggml_dsv4_moe_wsum(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * w);

    // DeepSeek-V4 indexer score (model.py Indexer): dst[s, t] = mask[s, t] + sum_{h = 0..n_head-1} relu(dot(q[:, h, t], k[:, s])) * w[h, t], the dot over d = 0.. and the
    // sum over h = 0.. both accumulated in order in float32 (the CPU reference; a device kernel may reorder, to float noise).
    // k: F32 [dh, n_vis] (rows may be strided, nb[0] = 4), q: F32 [dh, n_head, T] contiguous, w: F32 [n_head, T] contiguous, mask: F32 [n_vis, T] contiguous (0 / -inf);
    // result F32 [n_vis, T]. The plain graph's mul_mat + relu + mul + permute-cont + sum_rows + add chain materialises [n_vis, n_head, T] floats; this does not.
    GGML_API struct ggml_tensor * ggml_dsv4_idx_score(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * q,
            struct ggml_tensor  * w,
            struct ggml_tensor  * mask);

    // The same score for B sequences at once (Task 25B, multi-sequence batching): k F32 [dh, n_vis, n_slot] (a slab of per-sequence key arrays, rows and slabs may be
    // strided, nb[0] = 4), q F32 [dh, n_head, Tq, B], w F32 [n_head, Tq, B], mask F32 [n_vis, Tq, B] (all contiguous), slots I32 [B] (the key slab of sequence b is
    // k[:, :, slots[b]]); result F32 [n_vis, Tq, B]. Every element is computed exactly as ggml_dsv4_idx_score computes it for that sequence alone.
    GGML_API struct ggml_tensor * ggml_dsv4_idx_score_batched(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * q,
            struct ggml_tensor  * w,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * slots);

    // DeepSeek-V4 top-k: I32 [k, T] = the indices of the k largest entries of every row of a (F32 [n, T], k <= n), best first, ties between equal values resolved to the
    // LOWEST index (-0.0 == +0.0): exactly the first k columns of ggml_argsort(a, DESC) with the lowest-index tie-break of ggml-cpu, a total order that every rank
    // reproduces. NaN inputs are unsupported.
    GGML_API struct ggml_tensor * ggml_dsv4_topk(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    // LittleBit linear (arXiv 2506.13771, docs/littlebit/format.md). One factor path:
    //   dst[k, b] = h[k] * sum_j U[k, j] * l[j] * sum_i V[i, j] * g[i] * x[i, b]
    // with U, V in {-1, +1} stored one bit per entry, packed along the rank axis.
    //   u: I8 [ceil(r/8), d_out]  bit (j%8) of byte (j/8) of row k is U[k, j] (1 = +1, 0 = -1)
    //   x: F32 [d_in, n]
    //   v: I8 [ceil(r/8), d_in]
    //   h: F16 [d_out], g: F16 [d_in], l: F16 [r]
    // result F32 [d_out, n]. Padding bits past rank r in the last byte are ignored.
    // The residual path is a second call summed with ggml_add (the op has no room for 11 sources).
    // Unpack packed 1-bit sign matrix I8 [ceil(r/8), rows] -> F32 [r, rows] (+1.0f for bit 1, -1.0f for bit 0).
    GGML_API struct ggml_tensor * ggml_littlebit_unpack(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed_signs,
            int64_t               rank);

    GGML_API struct ggml_tensor * ggml_littlebit_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * u,
            struct ggml_tensor  * x,
            struct ggml_tensor  * v,
            struct ggml_tensor  * h,
            struct ggml_tensor  * g,
            struct ggml_tensor  * l);

    // Fused primary + residual LittleBit linear: Y = LB_pri(X) + LB_res(X) in one op (src[0..5] primary + x, src[6..10] residual).
    GGML_API struct ggml_tensor * ggml_littlebit_mul_mat_res(
            struct ggml_context * ctx,
            struct ggml_tensor  * u,
            struct ggml_tensor  * x,
            struct ggml_tensor  * v,
            struct ggml_tensor  * h,
            struct ggml_tensor  * g,
            struct ggml_tensor  * l,
            struct ggml_tensor  * ur,
            struct ggml_tensor  * vr,
            struct ggml_tensor  * hr,
            struct ggml_tensor  * gr,
            struct ggml_tensor  * lr);

    // Activation precision of a LittleBit linear (W1Ax, docs/littlebit/format.md "Activation bits"). bits in {16, 8, 6, 4};
    // 16 (the default of every op) leaves the activations alone. Otherwise, per path, the F32 activations are rounded to a
    // symmetric per-token (per column of x) absmax grid of 2^(bits-1)-1 levels at two points: t = x * g before the V GEMM
    // and a = (t V) * l before the U GEMM. Rounding is half to even in F32 (a row of zeros stays zero). Plain op only.
    GGML_API void ggml_littlebit_set_act_bits(struct ggml_tensor * t, int bits);
    GGML_API int  ggml_littlebit_get_act_bits(const struct ggml_tensor * t);
    // Scratch bytes of the CPU kernel of the plain op (rb = packed rank bytes, d_in inputs, n tokens; act_bits 16 = float path).
    GGML_API size_t ggml_littlebit_wsize(int64_t rb, int64_t d_in, int64_t n, int act_bits);
    // true when every int32 accumulation of the integer path (W1A8/A6/A4) provably fits: max(d_in, 8 * rb) * qmax < 2^31.
    // Always true for act_bits 16 (no integer accumulation).
    GGML_API bool ggml_littlebit_act_overflow_ok(int64_t rb, int64_t d_in, int act_bits);

    // LittleBit expert stack (MoE): ggml_littlebit_mul_mat with one factor set per expert, chosen per (slot, token) by
    // ids, as ggml_mul_mat_id does for dense experts. One factor path (the residual path is a second call plus ggml_add):
    //   dst[:, s, t] = LB_e(x[:, s % n_x, t]),  e = ids[s, t]
    //   u: I8 [ceil(r/8), d_out, n_expert]   v: I8 [ceil(r/8), d_in, n_expert]
    //   h: F16 [d_out, n_expert]   g: F16 [d_in, n_expert]   l: F16 [r, n_expert]
    //   x: F32 [d_in, n_x, n_tokens]   ids: I32 [n_used, n_tokens]   (n_used % n_x == 0)
    // result F32 [d_out, n_used, n_tokens]. Ids outside [0, n_expert) abort on the CPU.
    GGML_API struct ggml_tensor * ggml_littlebit_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * u,
            struct ggml_tensor  * x,
            struct ggml_tensor  * v,
            struct ggml_tensor  * h,
            struct ggml_tensor  * g,
            struct ggml_tensor  * l,
            struct ggml_tensor  * ids);

    // Fused primary + residual LittleBit expert stack: dst[:, s, t] = LB_pri_e(x) + LB_res_e(x) in one op (12 sources).
    GGML_API struct ggml_tensor * ggml_littlebit_mul_mat_id_res(
            struct ggml_context * ctx,
            struct ggml_tensor  * u,
            struct ggml_tensor  * x,
            struct ggml_tensor  * v,
            struct ggml_tensor  * h,
            struct ggml_tensor  * g,
            struct ggml_tensor  * l,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * ur,
            struct ggml_tensor  * vr,
            struct ggml_tensor  * hr,
            struct ggml_tensor  * gr,
            struct ggml_tensor  * lr);

    // Tequila 1.58-bit (TQ1_58) ternary linear: packed 5-trit-per-byte I8 stream (base-3 encoding
    // byte = sum_{m=0..4} (t_m + 1) * 3^m in [0, 242], t_m in {-1, 0, +1}).
    //   packed: I8 [ceil(d_in/5), d_out]
    //   scales: F16 or F32 [d_out] (per-row) or [1] (per-tensor)
    //   bias:   optional (NULL allowed), F32 or F16 [d_out]
    //   x:      F32 [d_in, n_tok]
    //   d_in:   exact input feature dimension (stored in op_params[0])
    // result F32 [d_out, n_tok].
    GGML_API struct ggml_tensor * ggml_tequila_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * bias,
            struct ggml_tensor  * x,
            int64_t               d_in);

    // Tequila 1.58-bit (TQ1_58) expert stack (MoE):
    //   packed: I8 [ceil(d_in/5), d_out, n_expert]
    //   scales: F16 or F32 [d_out, n_expert] or [1, n_expert]
    //   bias:   optional (NULL allowed), F32 or F16 [d_out, n_expert]
    //   x:      F32 [d_in, n_x, n_tok]   ids: I32 [n_used, n_tok]   (n_used % n_x == 0)
    //   d_in:   exact input feature dimension (stored in op_params[0])
    // result F32 [d_out, n_used, n_tok].
    GGML_API struct ggml_tensor * ggml_tequila_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * bias,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            int64_t               d_in);

    // Extended TQ1_58 MoE op fusing optional KBVQ channel bias (lb_bias) and inline Super-Expert bypass (se_ids/se_weights).
    GGML_API struct ggml_tensor * ggml_tequila_mul_mat_id_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * bias,
            struct ggml_tensor  * lb_bias,
            struct ggml_tensor  * se_ids,
            struct ggml_tensor  * se_weights,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            int64_t               d_in);

    // BITCOS zero-density ternary linear (~1.48 bpw): LSB-first presence bitmap + compacted sign stream.
    //   bitmap:     I8 [(d_in + 7) / 8, d_out] (LSB-first presence bit: 1 = nonzero)
    //   signs:      I8 [max(1, (total_nz + 7) / 8)] (1D LSB-first compacted sign stream: 1 = +1, 0 = -1)
    //   row_nz_off: I32 [d_out + 1] (monotonically non-decreasing prefix bit offsets into signs)
    //   scales:     F16 or F32 [d_out] (per-row) or [1] (per-tensor)
    //   bias:       optional (NULL allowed), F32 or F16 [d_out]
    //   x:          F32 [d_in, n_tok]
    //   d_in:       exact input feature dimension (stored in op_params[0]; has_bias in op_params[1])
    // result F32 [d_out, n_tok].
    GGML_API struct ggml_tensor * ggml_bitcos_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * bitmap,
            struct ggml_tensor  * signs,
            struct ggml_tensor  * row_nz_off,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * bias,
            struct ggml_tensor  * x,
            int64_t               d_in);

    // BITCOS zero-density ternary expert stack (MoE):
    //   bitmap:     I8 [(d_in + 7) / 8, d_out, n_expert]
    //   signs:      I8 [max(1, (total_nz + 7) / 8)] (1D compacted sign stream across row_idx = e * d_out + r)
    //   row_nz_off: I32 [d_out * n_expert + 1] (monotonically non-decreasing prefix bit offsets into signs)
    //   scales:     F16 or F32 [d_out, n_expert] or [1, n_expert]
    //   bias:       optional (NULL allowed), F32 or F16 [d_out, n_expert]
    //   x:          F32 [d_in, n_x, n_tok]   ids: I32 [n_used, n_tok]   (n_used % n_x == 0; ids < 0 skipped/zeroed)
    //   d_in:       exact input feature dimension (stored in op_params[0]; has_bias in op_params[1])
    // result F32 [d_out, n_used, n_tok].
    GGML_API struct ggml_tensor * ggml_bitcos_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * bitmap,
            struct ggml_tensor  * signs,
            struct ggml_tensor  * row_nz_off,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * bias,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            int64_t               d_in);

    // 3D/4D Tucker core contraction (direct mode, op_params[0] = 0):
    //   core:  F16/F32/Q8_0 [r_in, r_out, r_e]
    //   z_in:  F32          [r_in, n_x, n_tok] (n_x == 1 or n_x == n_used)
    //   ids:   I32          [n_used, n_tok]
    //   u_e:   optional F32/F16 [r_e, n_expert] (NULL -> direct core[:,:,e], n_expert = r_e)
    //   scale: optional F32/F16 [n_expert]      (NULL -> 1.0)
    //   dst:   F32          [r_out, n_used, n_tok]
    GGML_API struct ggml_tensor * ggml_tucker_core_contract(
            struct ggml_context * ctx,
            struct ggml_tensor  * core,
            struct ggml_tensor  * z_in,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * u_e,
            struct ggml_tensor  * scale);

    // 3D/4D Tucker mode-3/4 reduction (prefill mode, op_params[0] = 1):
    //   all_c: F32          [r_out * r_e, n_x, n_tok] (from MUL_MAT(core_2d, z_in))
    //   u_e:   F32/F16      [r_e, n_expert]
    //   ids:   I32          [n_used, n_tok]
    //   scale: optional F32/F16 [n_expert] (NULL -> 1.0)
    //   dst:   F32          [r_out, n_used, n_tok]
    GGML_API struct ggml_tensor * ggml_tucker_mode3_reduce(
            struct ggml_context * ctx,
            struct ggml_tensor  * all_c,
            struct ggml_tensor  * u_e,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * scale,
            int64_t               r_out);

    // Sparse CSR residual linear (SpQR / Apple Super Weights):
    //   y[r, t] = sum_{p = row_ptr[r] .. row_ptr[r+1]-1} val[p] * x[col_idx[p], t]
    //   row_ptr: I32 [d_out + 1]
    //   col_idx: I32 [nnz]
    //   val:     F16 or F32 [nnz]
    //   x:       F32 [d_in, n_tok]
    // result F32 [d_out, n_tok].
    GGML_API struct ggml_tensor * ggml_sparse_csr_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * row_ptr,
            struct ggml_tensor  * col_idx,
            struct ggml_tensor  * val,
            struct ggml_tensor  * x,
            int64_t               d_out);

    // Sparse CSR residual expert stack (MoE):
    //   For pair (slot, tok) with e = ids[slot, tok], reads global rows [e * d_out .. (e + 1) * d_out).
    //   row_ptr: I32 [d_out * n_expert + 1] (cumulative across all experts)
    //   col_idx: I32 [total_nnz]
    //   val:     F16 or F32 [total_nnz]
    //   x:       F32 [d_in, n_x, n_tok]   ids: I32 [n_used, n_tok]   (n_used % n_x == 0)
    // result F32 [d_out, n_used, n_tok].
    GGML_API struct ggml_tensor * ggml_sparse_csr_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * row_ptr,
            struct ggml_tensor  * col_idx,
            struct ggml_tensor  * val,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            int64_t               d_out);

    // Super-Expert routing helpers (CUDA-graph safe, zero host-device sync):
    //   ids:    I32 [n_used, n_tok]
    //   se_ids: I32 [n_se] (expert IDs routed to high-precision dense se_weights)
    // ggml_super_expert_route_ids  -> I32 [n_used, n_tok]: index k in [0, n_se) where se_ids[k] == ids[s, t], or -1 (skipped) if not in se_ids
    // ggml_super_expert_route_mask -> F32 [1, n_used, n_tok]: 1.0f if ids[s, t] in se_ids, else 0.0f
    GGML_API struct ggml_tensor * ggml_super_expert_route_ids(
            struct ggml_context * ctx,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * se_ids);

    GGML_API struct ggml_tensor * ggml_super_expert_route_mask(
            struct ggml_context * ctx,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * se_ids);

    // NestQuant 8D Gosset E8 nested lattice linear (E8 / q*E8, q in {2, 3, 4}) with optional fused SVDQuant FP16 low-rank branch:
    //   Y = X @ W_e8^T  (+  (X @ L2^T) @ L1^T)
    //   codes:        I8 [d_in/8, d_out] (q=2) or I16 [d_in/8, d_out] (q=3 or q=4)
    //   scales:       F16 [d_in/group_size, d_out]
    //   x:            F32 [d_in, n_tok] (assumed already in rotated basis when hadamard_dim > 0)
    //   l1, l2:       optional (both NULL or both non-NULL): l1 F16 [rank, d_out], l2 F16 [d_in, rank]
    //   op_params:    [q, group_size, rank, hadamard_dim] (4 x int32_t)
    // result F32 [d_out, n_tok].
    GGML_API struct ggml_tensor * ggml_nestquant_e8_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * codes,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * x,
            struct ggml_tensor  * l1,
            struct ggml_tensor  * l2,
            int32_t               q,
            int32_t               group_size,
            int32_t               hadamard_dim);

    // NestQuant 8D Gosset E8 expert stack (MoE) with optional fused SVDQuant FP16 low-rank branch:
    //   codes:        I8 (q=2) or I16 (q=3/4) [d_in/8, d_out, n_expert]
    //   scales:       F16 [d_in/group_size, d_out, n_expert]
    //   x:            F32 [d_in, n_x, n_tok]   ids: I32 [n_used, n_tok]   (n_used % n_x == 0)
    //   l1, l2:       optional: l1 F16 [rank, d_out, n_expert], l2 F16 [d_in, rank, n_expert]
    //   op_params:    [q, group_size, rank, hadamard_dim] (4 x int32_t)
    // result F32 [d_out, n_used, n_tok].
    GGML_API struct ggml_tensor * ggml_nestquant_e8_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * codes,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * l1,
            struct ggml_tensor  * l2,
            int32_t               q,
            int32_t               group_size,
            int32_t               hadamard_dim);

    // FLUTE pre-expanded SRAM-LUT linear (2-bit or 4-bit) with optional fused SVDQuant FP16 low-rank branch:
    //   Y = X @ W_flute^T  (+  (X @ L2^T) @ L1^T)
    //   packed:       I8 [d_in / (8/bits), d_out]
    //   scales:       F16 [d_in / group_size, d_out]
    //   vec_lut:      F32 [256 * (8/bits)] (1024 floats for bits=2, 512 floats for bits=4)
    //   x:            F32 [d_in, n_tok]
    //   l1, l2:       optional: l1 F16 [rank, d_out], l2 F16 [d_in, rank]
    //   op_params:    [bits, group_size, rank] (3 x int32_t)
    // result F32 [d_out, n_tok].
    GGML_API struct ggml_tensor * ggml_flute_lut_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * vec_lut,
            struct ggml_tensor  * x,
            struct ggml_tensor  * l1,
            struct ggml_tensor  * l2,
            int32_t               bits,
            int32_t               group_size);

    // FLUTE pre-expanded SRAM-LUT expert stack (MoE) with optional fused SVDQuant FP16 low-rank branch:
    //   packed:       I8 [d_in / (8/bits), d_out, n_expert]
    //   scales:       F16 [d_in / group_size, d_out, n_expert]
    //   vec_lut:      F32 [256 * (8/bits)]
    //   x:            F32 [d_in, n_x, n_tok]   ids: I32 [n_used, n_tok]   (n_used % n_x == 0)
    //   l1, l2:       optional: l1 F16 [rank, d_out, n_expert], l2 F16 [d_in, rank, n_expert]
    //   op_params:    [bits, group_size, rank] (3 x int32_t)
    // result F32 [d_out, n_used, n_tok].
    GGML_API struct ggml_tensor * ggml_flute_lut_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * vec_lut,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * l1,
            struct ggml_tensor  * l2,
            int32_t               bits,
            int32_t               group_size);

    // QTIP Viterbi bitshift trellis VQ linear:
    //   state_{t+1} = ((state_t << R) | sym_t) & ((1 << L) - 1), w_t = scale * codebook[state_{t+1}]
    //   packed_bits:  I8 [(d_in * R + 7) / 8, d_out]
    //   scales:       F16 [d_in / group_size, d_out]
    //   init_states:  I16 [d_in / group_size, d_out] (uint16_t initial shift-register states per group)
    //   codebook:     F32 [1 << L]
    //   x:            F32 [d_in, n_tok]
    //   op_params:    [d_in, L, R, group_size] (4 x int32_t)
    // result F32 [d_out, n_tok].
    GGML_API struct ggml_tensor * ggml_qtip_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed_bits,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * init_states,
            struct ggml_tensor  * codebook,
            struct ggml_tensor  * x,
            int32_t               d_in,
            int32_t               L,
            int32_t               R,
            int32_t               group_size);

    // QTIP Viterbi bitshift trellis VQ expert stack (MoE):
    //   packed_bits:  I8 [(d_in * R + 7) / 8, d_out, n_expert]
    //   scales:       F16 [d_in / group_size, d_out, n_expert]
    //   init_states:  I16 [d_in / group_size, d_out, n_expert]
    //   codebook:     F32 [1 << L]
    //   x:            F32 [d_in, n_x, n_tok]   ids: I32 [n_used, n_tok]   (n_used % n_x == 0)
    //   op_params:    [d_in, L, R, group_size] (4 x int32_t)
    // result F32 [d_out, n_used, n_tok].
    GGML_API struct ggml_tensor * ggml_qtip_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed_bits,
            struct ggml_tensor  * scales,
            struct ggml_tensor  * init_states,
            struct ggml_tensor  * codebook,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            int32_t               d_in,
            int32_t               L,
            int32_t               R,
            int32_t               group_size);

    // DynaExq post-floor hot-expert override:
    //   y_floor: F32 [d_out, n_used, n_tok]  (1-bit/Sub-MoE/Tequila VRAM floor output)
    //   x:       F32 [d_in,  n_x,    n_tok]  (n_used % n_x == 0)
    //   ids:     I32 [n_used, n_tok]         (routed expert IDs)
    //   op_params: packed 32-byte ggml_dynaexq_override_params (mgr, hooks, layer, hp_dtype, record_routing)
    GGML_API struct ggml_tensor * ggml_dynaexq_override_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * y_floor,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            const void          * op_params,
            size_t                op_params_bytes,
            bool                  inplace);

    // dst[i0, i1, i2] = a[i0, i1, i2] + b[i0, ids[i1, i2]]
    // an id of -1 adds nothing: dst[i0, i1, i2] = a[i0, i1, i2]
    GGML_API struct ggml_tensor * ggml_add_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids);

    // dst = a
    // view(dst, nb1, nb2, nb3, offset) += b
    // return dst
    GGML_API struct ggml_tensor * ggml_acc(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_acc_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_sub(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_sub_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_mul(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_mul_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_div(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_div_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_sqr(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqr_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqrt(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqrt_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_log(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_log_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_expm1(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_expm1_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_softplus(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_softplus_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sin(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sin_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cos_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // return scalar
    GGML_API struct ggml_tensor * ggml_sum(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // sums along rows, with input shape [a,b,c,d] return shape [1,b,c,d]
    GGML_API struct ggml_tensor * ggml_sum_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cumsum(
        struct ggml_context * ctx,
        struct ggml_tensor  * a);

    // mean along rows
    GGML_API struct ggml_tensor * ggml_mean(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // argmax along rows
    // note: on ties the returned index is implementation-dependent
    GGML_API struct ggml_tensor * ggml_argmax(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // count number of equal elements in a and b
    GGML_API struct ggml_tensor * ggml_count_equal(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // if a is the same shape as b, and a is not parameter, return a
    // otherwise, return a new tensor: repeat(a) to fit in b
    GGML_API struct ggml_tensor * ggml_repeat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // repeat a to the specified shape
    GGML_API struct ggml_tensor * ggml_repeat_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
                       int64_t    ne0,
                       int64_t    ne1,
                       int64_t    ne2,
                       int64_t    ne3);

    // sums repetitions in a into shape of b
    GGML_API struct ggml_tensor * ggml_repeat_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b); // sum up values that are adjacent in dims > 0 instead of repeated with same stride

    // concat a and b along dim
    // used in stable-diffusion
    GGML_API struct ggml_tensor * ggml_concat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   dim);

    GGML_API struct ggml_tensor * ggml_abs(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_abs_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sgn(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sgn_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_neg(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_neg_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_step(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_step_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_tanh(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_tanh_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_elu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_elu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_relu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_leaky_relu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a, float negative_slope, bool inplace);

    GGML_API struct ggml_tensor * ggml_relu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sigmoid(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sigmoid_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // GELU using erf (error function) when possible
    // some backends may fallback to approximation based on Abramowitz and Stegun formula
    GGML_API struct ggml_tensor * ggml_gelu_erf(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_erf_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_quick(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_quick_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_silu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_silu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // a - dy
    // b - x
    GGML_API struct ggml_tensor * ggml_silu_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // a - dy (incoming gradient)
    // b - x  (original input to GELU)
    GGML_API struct ggml_tensor * ggml_gelu_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // a - dy
    // b - x
    GGML_API struct ggml_tensor * ggml_sigmoid_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);
    // hardswish(x) = x * relu6(x + 3) / 6
    GGML_API struct ggml_tensor * ggml_hardswish(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // hardsigmoid(x) = relu6(x + 3) / 6
    GGML_API struct ggml_tensor * ggml_hardsigmoid(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_exp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_exp_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_floor(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_floor_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_ceil(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_ceil_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_round(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_round_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

     /**
     * Truncates the fractional part of each element in the tensor (towards zero).
     * For example: trunc(3.7) = 3.0, trunc(-2.9) = -2.0
     * Similar to std::trunc in C/C++.
     */

    // LittleBit QAT SmoothSign (arXiv 2506.13771 App. B.2): forward sign(x) with sign(0) = +1, backward k (1 - tanh(k x)^2). k > 0.
    GGML_API struct ggml_tensor * ggml_sign_ste(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 k);

    // Extended Sign STE with optional GSQ 2-class logistic noise (noise_scale > 0, counter-based seed)
    // and QuEST trust-region gradient masking (trust_radius > 0 zeros grads where |x / mean(|x|) - sign(x)| > trust_radius).
    GGML_API struct ggml_tensor * ggml_sign_ste_ex(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 k,
            float                 noise_scale,
            uint32_t              seed,
            float                 trust_radius);

    // Quartet II / MS-EDEN unbiased NVFP4 (block_size=16, E4M3) / MXFP4 (block_size=32, E8M0) STE quantizer.
    GGML_API struct ggml_tensor * ggml_mxfp4_eden_ste(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int32_t               block_size,
            uint32_t              seed,
            bool                  use_hadamard);

    GGML_API struct ggml_tensor * ggml_trunc(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_trunc_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);



    // xIELU activation function
    // x = x * (c_a(alpha_n) + c_b(alpha_p, beta) * sigmoid(beta * x)) + eps * (x > 0)
    // where c_a = softplus and c_b(a, b) = softplus(a) + b are constraining functions
    // that constrain the positive and negative source alpha values respectively
    GGML_API struct ggml_tensor * ggml_xielu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float alpha_n,
            float alpha_p,
            float beta,
            float eps);

    // gated linear unit ops
    // A: n columns, r rows,
    // result is n / 2 columns, r rows,
    // expects gate in second half of row, unless swapped is true
    GGML_API struct ggml_tensor * ggml_glu(
            struct ggml_context * ctx,
             struct ggml_tensor * a,
             enum ggml_glu_op     op,
             bool                 swapped);

    GGML_API struct ggml_tensor * ggml_reglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_reglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_swiglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_swiglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_erf(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_erf_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_quick(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_quick_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // A: n columns, r rows,
    // B: n columns, r rows,
    GGML_API struct ggml_tensor * ggml_glu_split(
            struct ggml_context * ctx,
             struct ggml_tensor * a,
             struct ggml_tensor * b,
             enum ggml_glu_op     op);

    GGML_API struct ggml_tensor * ggml_reglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_swiglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_erf_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_quick_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_swiglu_oai(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 alpha,
            float                 limit);

    // clamped SwiGLU (GLM-5.3 swiglu_limit), split form only: silu(min(a, limit)) * clamp(b, -limit, limit)
    GGML_API struct ggml_tensor * ggml_swiglu_limit(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 limit);

    GGML_API struct ggml_tensor * ggml_swiglu_clamp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 limit);

    // Fused GLU backward: computes d_gate or d_up in a single kernel.
    // Replaces the decomposed backward (4 ops) with a single fused op.
    // op_params[0] = glu_op, op_params[1] = grad_target (0=d_gate, 1=d_up)
    GGML_API struct ggml_tensor * ggml_glu_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * grad,         // upstream gradient
            struct ggml_tensor  * gate,         // gate input (src0 of forward split GLU)
            struct ggml_tensor  * up,           // up input (src1 of forward split GLU)
            enum ggml_glu_op      glu_op,       // which GLU variant
            int32_t               grad_target); // 0 = d_gate, 1 = d_up

    // Fused LoRA matmul: Y = W^T @ X + scale * B^T @ (A^T @ X)
    // Optimized backward uses rank-sized intermediates and shares computation.
    GGML_API struct ggml_tensor * ggml_mul_mat_lora(
            struct ggml_context * ctx,
            struct ggml_tensor  * w,       // [hidden_in, hidden_out] base weight (may be frozen)
            struct ggml_tensor  * x,       // [hidden_in, seq_len] input
            struct ggml_tensor  * a,       // [hidden_in, rank] LoRA A
            struct ggml_tensor  * b,       // [rank, hidden_out] LoRA B
            float                 scale);  // alpha / rank * adapter_scale
    // normalize along rows
    GGML_API struct ggml_tensor * ggml_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_rms_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_rms_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    // group normalize along ne0*ne1*n_groups
    // used in stable-diffusion
    GGML_API struct ggml_tensor * ggml_group_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   n_groups,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_group_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   n_groups,
            float                 eps);

    // l2 normalize along rows
    // used in rwkv v7
    GGML_API struct ggml_tensor * ggml_l2_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_l2_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    // a - x
    // b - dy
    GGML_API struct ggml_tensor * ggml_l2_norm_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 eps);

    // a - dy (incoming gradient)
    // b - x  (original input to norm)
    GGML_API struct ggml_tensor * ggml_norm_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 eps);

    // a - x
    // b - dy
    GGML_API struct ggml_tensor * ggml_rms_norm_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 eps);

    // [TAG_GGML_PREC]
    // set the minimum required accumulator type for the implementation to use during the compute
    // for example:
    //  - GGML_PREC_F32  - requires accumulation of the results in F32
    //  - GGML_PREC_BF16 - can accumulate the results in BF16, F32
    //  - GGML_PREC_F16  - can accumulate the results in F16, F32
    //  - GGML_PREC_Q8   - not allowed
    //  - GGML_PREC_Q4   - not allowed
    //
    // return false on faliure
    GGML_API bool ggml_prec_set_acc(
            struct ggml_tensor * a,
            enum ggml_prec       prec);

    // [TAG_GGML_PREC]
    // set the smallest rank that the implementation can use to internally convert the src[idx] data to
    // ranks in decreasing order:
    //  - GGML_PREC_F32  - GGML_TYPE_F32
    //  - GGML_PREC_BF16 - GGML_TYPE_BF16
    //  - GGML_PREC_F16  - GGML_TYPE_F16,
    //  - GGML_PREC_Q8   - GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K, etc.
    //  - GGML_PREC_Q4   - GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, etc.
    //
    // for example:
    //   - ggml_prec_set_src(a, GGML_PREC_Q8, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to GGML_TYPE_Q8_0
    //     - cannot quantize it down to GGML_TYPE_Q4_0 or GGML_TYPE_NVFP4
    //   - ggml_prec_set_src(a, GGML_PREC_Q4, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to 4-bit datatypes such as GGML_TYPE_Q4_K, GGML_TYPE_NVFP4 etc.
    //
    // return false on faliure
    GGML_API bool ggml_prec_set_src(
            struct ggml_tensor * a,
            enum ggml_prec       prec,
            int                  idx);

    // [TAG_GGML_PREC]
    // get the accumulator / src[idx] precision set by the functions above
    // return GGML_PREC_UNDEFINED when the op does not carry the requested precision
    GGML_API enum ggml_prec ggml_prec_get_acc(
            const struct ggml_tensor * a);

    GGML_API enum ggml_prec ggml_prec_get_src(
            const struct ggml_tensor * a,
            int                        idx);

    // A: k columns, n rows => [ne03, ne02, n, k]
    // B: k columns, m rows  (i.e. we transpose it internally) => [ne03 * x, ne02 * y, m, k]
    // result is n columns, m rows => [ne03 * x, ne02 * y, m, n]
    GGML_API struct ggml_tensor * ggml_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // matrix multiplication with optional quantization scales
    // scale_a is F32, either a scalar or one value per output channel.
    // scale_b is an optional F32 scalar, the quantization scale of b.
    // Divide b by the scale before quantization, then multiply the matmul result by the scale.
    GGML_API struct ggml_tensor * ggml_mul_mat_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * scale_a,
            struct ggml_tensor  * scale_b);

    // change the hint of a matrix multiplication
    GGML_API void ggml_mul_mat_set_hint(
            struct ggml_tensor * a,
            enum ggml_op_hint    hint);

    // request a chunk-size-invariant ("exact") matmul on a GGML_OP_MUL_MAT / GGML_OP_MUL_MAT_ID node (stored in op_params[4], 0 = default).
    // Honoured by the Vulkan backend: F32 x F32 through f32-exact tiles, f32 accumulation for every tiled (dense and id) matmul and f32 staging of
    // sliced operands, so a token's result no longer depends on how many tokens share its ubatch. Costs throughput; other backends ignore it.
    GGML_API void ggml_mul_mat_set_exact(struct ggml_tensor * a, bool exact);
    GGML_API bool ggml_mul_mat_get_exact(const struct ggml_tensor * a);

    // indirect matrix multiplication
    // an id of -1 skips the slot and zeroes the matching row of the result
    GGML_API struct ggml_tensor * ggml_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * as,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids);

    // gradient of ggml_mul_mat_id w.r.t. the stacked expert weights (the src0 backward):
    GGML_API struct ggml_tensor * ggml_mul_mat_id_back_w(
            struct ggml_context * ctx,
            struct ggml_tensor  * b,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * ids,
            int64_t               n_experts);

    // gradient of ggml_mul_mat_id w.r.t. its src1 (the activations) against a FROZEN quantized expert stack:
    GGML_API bool ggml_mul_mat_id_back_x_supported_type(enum ggml_type type);
    GGML_API struct ggml_tensor * ggml_mul_mat_id_back_x(
            struct ggml_context * ctx,
            struct ggml_tensor  * w,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * ids,
            int64_t               n_b_used);

    // indirect matrix multiplication with optional quantization scales
    // scale_as: F32, [1], [n_as] or [n_out, n_as], selected by ids
    // scale_b:  F32, [1] or [n_as], selected by ids
    GGML_API struct ggml_tensor * ggml_mul_mat_id_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * as,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * scale_as,
            struct ggml_tensor  * scale_b);
    // A: m columns, n rows,
    // B: p columns, n rows,
    // result is m columns, p rows
    GGML_API struct ggml_tensor * ggml_out_prod(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    //
    // operations on tensors without backpropagation
    //

    GGML_API struct ggml_tensor * ggml_scale(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 s);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_scale_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 s);

    // x = s * a + b
    GGML_API struct ggml_tensor * ggml_scale_bias(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b);

    GGML_API struct ggml_tensor * ggml_scale_bias_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b);

    // b -> view(a,offset,nb1,nb2,3), return modified a
    GGML_API struct ggml_tensor * ggml_set(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    GGML_API struct ggml_tensor * ggml_set_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    GGML_API struct ggml_tensor * ggml_set_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                offset); // in bytes

    GGML_API struct ggml_tensor * ggml_set_1d_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return modified a
    GGML_API struct ggml_tensor * ggml_set_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    GGML_API struct ggml_tensor * ggml_set_2d_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // a -> b, return view(b)
    GGML_API struct ggml_tensor * ggml_cpy(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // note: casting from f32 to i32 will discard the fractional part
    GGML_API struct ggml_tensor * ggml_cast(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum   ggml_type      type);

    // make contiguous
    GGML_API struct ggml_tensor * ggml_cont(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // make contiguous, with new shape
    GGML_API struct ggml_tensor * ggml_cont_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0);

    GGML_API struct ggml_tensor * ggml_cont_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    GGML_API struct ggml_tensor * ggml_cont_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    GGML_API struct ggml_tensor * ggml_cont_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // return view(a), b specifies the new shape
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0);

    GGML_API struct ggml_tensor * ggml_reshape_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    GGML_API struct ggml_tensor * ggml_reshape_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // offset in bytes
    GGML_API struct ggml_tensor * ggml_view_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            size_t                nb1, // row stride in bytes
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_permute(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   axis0,
            int                   axis1,
            int                   axis2,
            int                   axis3);

    // alias for ggml_permute(ctx, a, 1, 0, 2, 3)
    GGML_API struct ggml_tensor * ggml_transpose(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // supports 4D a:
    // a     [n_embd, ne1, ne2, ne3]
    // b I32 [n_rows, ne2, ne3, 1]
    //
    // return [n_embd, n_rows, ne2, ne3]
    GGML_API struct ggml_tensor * ggml_get_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // data
            struct ggml_tensor  * b); // row indices

    GGML_API struct ggml_tensor * ggml_get_rows_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // gradients of ggml_get_rows result
            struct ggml_tensor  * b,  // row indices
            struct ggml_tensor  * c); // data for ggml_get_rows, only used for its shape

    // a TD  [n_embd, ne1,    ne2,    ne3]
    // b TS  [n_embd, n_rows, ne02,   ne03] | ne02 == ne2, ne03 == ne3
    // c I64 [n_rows, ne11,   ne12,   1]    | c[i] in [0, ne1)
    //
    // undefined behavior if destination rows overlap
    //
    // broadcast:
    //   ne2 % ne11 == 0
    //   ne3 % ne12 == 0
    //
    // return view(a)
    GGML_API struct ggml_tensor * ggml_set_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // destination
            struct ggml_tensor  * b,  // source
            struct ggml_tensor  * c); // row indices

    GGML_API struct ggml_tensor * ggml_diag(
        struct ggml_context     * ctx,
        struct ggml_tensor      * a);

    GGML_API struct ggml_tensor * ggml_clamp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 min,
            float                 max);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_clamp_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 min,
            float                 max);

    GGML_API struct ggml_tensor * ggml_soft_max(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_soft_max_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // a    [ne0, ne01, ne02, ne03]
    // mask [ne0, ne11, ne12, ne13] | ne11 >= ne01, F16 or F32, optional
    //
    // broadcast:
    //   ne02 % ne12 == 0
    //   ne03 % ne13 == 0
    //
    // fused soft_max(a*scale + mask*(ALiBi slope))
    // max_bias = 0.0f for no ALiBi
    GGML_API struct ggml_tensor * ggml_soft_max_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias);

    GGML_API struct ggml_tensor * ggml_soft_max_ext_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias);

    GGML_API void ggml_soft_max_add_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks);

    GGML_API struct ggml_tensor * ggml_soft_max_ext_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 scale,
            float                 max_bias);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_soft_max_ext_back_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 scale,
            float                 max_bias);

    // rotary position embedding
    // if (mode & 1) - skip n_past elements (NOT SUPPORTED)
    // if (mode & GGML_ROPE_TYPE_NEOX) - GPT-NeoX style
    //
    // b is an int32 vector with size a->ne[2], it contains the positions
    GGML_API struct ggml_tensor * ggml_rope(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   n_dims,
            int                   mode);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_rope_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   n_dims,
            int                   mode);

    // RoPE operations with extended options
    // a is the input tensor to apply RoPE to, shape [n_embd, n_head, n_token]
    // b is an int32 vector with size n_token
    // c is freq factors (e.g. phi3-128k), (optional)
    // mode can be GGML_ROPE_TYPE_NORMAL or NEOX; for MROPE and VISION mode, use ggml_rope_multi
    //
    // pseudo-code for computing theta:
    //   for i in [0, n_dims/2):
    //     theta[i] = b[i] * powf(freq_base, -2.0 * i / n_dims);
    //     theta[i] = theta[i] / c[i];  # if c is provided, divide theta by c
    //     theta[i] = rope_yarn(theta[i], ...);  # note: theta = theta * freq_scale is applied here
    //
    // other params are used by YaRN RoPE scaling, these default values will disable YaRN:
    //   freq_scale  = 1.0f
    //   ext_factor  = 0.0f
    //   attn_factor = 1.0f
    //   beta_fast   = 0.0f
    //   beta_slow   = 0.0f
    //
    // example:
    //   (marking: c = cos, s = sin, 0 = unrotated)
    //   given a single head with size = 8 --> [00000000]
    //   GGML_ROPE_TYPE_NORMAL  n_dims = 4 --> [cscs0000]
    //   GGML_ROPE_TYPE_NORMAL  n_dims = 8 --> [cscscscs]
    //   GGML_ROPE_TYPE_NEOX    n_dims = 4 --> [ccss0000]
    //   GGML_ROPE_TYPE_NEOX    n_dims = 8 --> [ccccssss]
    GGML_API struct ggml_tensor * ggml_rope_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // multi-dimensional RoPE, for Qwen-VL and similar vision models
    // mode can be either VISION, MROPE, IMROPE, cannot be combined with NORMAL or NEOX
    // sections specify how many dimensions to rotate in each section:
    //   section length is equivalent to number of cos/sin pairs, NOT the number of dims
    //   (i.e. sum of 4 sections are expected to be n_dims/2)
    //   last sections can be 0, means ignored
    // all other options are identical to ggml_rope_ext
    //
    // important note:
    //   - NEOX ordering is automatically applied and cannot be disabled for MROPE and VISION
    //     if you need normal ordering, there are 2 methods:
    //     (1) split the tensor manually using ggml_view
    //     (2) permute the weight upon conversion
    //   - for VISION, n_dims must be head_size/2
    //
    // example M-RoPE:
    //  given sections = [t=4, y=2, x=2, 0]
    //  given a single head with size = 18 --> [000000000000000000]
    //  GGML_ROPE_TYPE_MROPE   n_dims = 16 --> [ttttyyxxttttyyxx00] (cos/sin are applied in NEOX ordering)
    //  GGML_ROPE_TYPE_IMROPE  n_dims = 16 --> [ttyxttyxttyxttyx00] (interleaved M-RoPE, still NEOX ordering)
    //  note: the theta for each dim is computed the same way as ggml_rope_ext, no matter the section
    //        in other words, idx used for theta: [0123456789... until n_dims/2], not reset for each section
    //
    // example vision RoPE:
    //  given sections = [y=4, x=4, 0, 0] (last 2 sections are ignored)
    //  given a single head with size = 8 --> [00000000]
    //  GGML_ROPE_TYPE_VISION  n_dims = 4 --> [yyyyxxxx]
    //  other values of n_dims are untested and is undefined behavior
    //  note: unlike MROPE, the theta for each dim is computed differently for each section
    //        in other words, idx used for theta: [0123] for y section, then [0123] for x section
    GGML_API struct ggml_tensor * ggml_rope_multi(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[GGML_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_rope_ext_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    GGML_API struct ggml_tensor * ggml_rope_multi_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[GGML_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // rotary position embedding backward, i.e compute dx from dy
    // a - dy
    GGML_API struct ggml_tensor * ggml_rope_ext_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a, // gradients of ggml_rope result
            struct ggml_tensor  * b, // positions
            struct ggml_tensor  * c, // freq factors
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    GGML_API struct ggml_tensor * ggml_rope_multi_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[4],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // fast Walsh-Hadamard transform (normalized by 1/sqrt(block_size))
    // block_size=0: auto (largest power-of-2 factor of ne[0])
    GGML_API struct ggml_tensor * ggml_fwht(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_fwht_block(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   block_size);

    // set the offset dims for RoPE
    // a must be GGML_OP_ROPE or GGML_OP_ROPE_BACK
    // vision RoPE is not supported
    // example: (marking: x = rotated, 0 = unrotated)
    //     n_embd = 10, n_dims = 4, offset = 2 --> [00xxxx0000]
    GGML_API struct ggml_tensor * ggml_rope_set_offset(
            struct ggml_tensor  * a,
            int                   n_offs);

    // control rounding of YaRN correction bounds (default: true)
    GGML_API struct ggml_tensor * ggml_rope_set_truncate(
            struct ggml_tensor * a,
            bool                 truncate);

    // im2col
    // converts data into a format that effectively results in a convolution when combined with matrix multiplication
    GGML_API struct ggml_tensor * ggml_im2col(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                   s0, // stride dimension 0
            int                   s1, // stride dimension 1
            int                   p0, // padding dimension 0
            int                   p1, // padding dimension 1
            int                   d0, // dilation dimension 0
            int                   d1, // dilation dimension 1
            bool                  is_2D,
            enum ggml_type        dst_type);

    GGML_API struct ggml_tensor * ggml_im2col_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,  // convolution kernel
        struct ggml_tensor  * b,  // gradient of im2col output
        int64_t             * ne, // shape of im2col input
        int                   s0, // stride dimension 0
        int                   s1, // stride dimension 1
        int                   p0, // padding dimension 0
        int                   p1, // padding dimension 1
        int                   d0, // dilation dimension 0
        int                   d1, // dilation dimension 1
        bool                  is_2D);

    // col2im_1d: scatter-add GEMM columns back to 1D signal
    // a: [K*OC, T_in]  (columns from matmul, K = a->ne[0]/OC)
    // result: [T_out, OC]  where T_out = (T_in - 1)*s0 + K - 2*p0
    GGML_API struct ggml_tensor * ggml_col2im_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,   // columns [K*OC, T_in]
        int                   s0,  // stride
        int                   oc,  // output channels
        int                   p0); // padding to crop from both sides

    GGML_API struct ggml_tensor * ggml_conv_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    // conv_1d with padding = half
    // alias for ggml_conv_1d(a, b, s, a->ne[0]/2, d)
    GGML_API struct ggml_tensor* ggml_conv_1d_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                   s,  // stride
            int                   d); // dilation

    // depthwise
    // TODO: this is very likely wrong for some cases! - needs more testing
    GGML_API struct ggml_tensor * ggml_conv_1d_dw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_1d_dw_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_transpose_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    GGML_API struct ggml_tensor * ggml_im2col_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int64_t               IC,
            int                   s0, // stride width
            int                   s1, // stride height
            int                   s2, // stride depth
            int                   p0, // padding width
            int                   p1, // padding height
            int                   p2, // padding depth
            int                   d0, // dilation width
            int                   d1, // dilation height
            int                   d2, // dilation depth
            enum ggml_type        dst_type);

    // a: [OC*IC, KD, KH, KW]
    // b: [N*IC, ID, IH, IW]
    // result: [N*OC, OD, OH, OW]
    GGML_API struct ggml_tensor * ggml_conv_3d(
                struct ggml_context * ctx,
                struct ggml_tensor  * a,
                struct ggml_tensor  * b,
                int64_t               IC,
                int                   s0, // stride width
                int                   s1, // stride height
                int                   s2, // stride depth
                int                   p0, // padding width
                int                   p1, // padding height
                int                   p2, // padding depth
                int                   d0, // dilation width
                int                   d1, // dilation height
                int                   d2  // dilation depth
        );

    // kernel size is a->ne[0] x a->ne[1]
    // stride is equal to kernel size
    // padding is zero
    // example:
    // a:     16   16    3  768
    // b:   1024 1024    3    1
    // res:   64   64  768    1
    // used in sam
    GGML_API struct ggml_tensor * ggml_conv_2d_sk_p0(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // kernel size is a->ne[0] x a->ne[1]
    // stride is 1
    // padding is half
    // example:
    // a:      3    3    256  256
    // b:     64   64    256    1
    // res:   64   64    256    1
    // used in sam
    GGML_API struct ggml_tensor * ggml_conv_2d_s1_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // depthwise (via im2col and mul_mat)
    GGML_API struct ggml_tensor * ggml_conv_2d_dw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                  s0,  // stride dimension 0
            int                  s1,  // stride dimension 1
            int                  p0,  // padding dimension 0
            int                  p1,  // padding dimension 1
            int                  d0,  // dilation dimension 0
            int                  d1); // dilation dimension 1

    // Depthwise 2D convolution
    // may be faster than ggml_conv_2d_dw, but not available in all backends
    // a:   KW    KH    1    C    convolution kernel
    // b:   W     H     C    N    input data
    // res: W_out H_out C    N
    GGML_API struct ggml_tensor * ggml_conv_2d_dw_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   stride0,
            int                   stride1,
            int                   pad0,
            int                   pad1,
            int                   dilation0,
            int                   dilation1);

    GGML_API struct ggml_tensor * ggml_conv_transpose_2d_p0(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   stride);

    GGML_API struct ggml_tensor * ggml_conv_2d_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
            struct ggml_tensor  * b,   // input data [W, H, C, N]
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    GGML_API struct ggml_tensor * ggml_conv_3d_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // kernel [KW, KH, KD, IC * OC]
            struct ggml_tensor  * b,   // input  [W, H, D, C * N]
            int                   s0,  // stride
            int                   s1,
            int                   s2,
            int                   p0,  // padding
            int                   p1,
            int                   p2,
            int                   d0,  // dilation
            int                   d1,
            int                   d2,
            int                   n_channels,
            int                   n_batch,
            int                   n_channels_out);

    enum ggml_op_pool {
        GGML_OP_POOL_MAX,
        GGML_OP_POOL_AVG,
        GGML_OP_POOL_COUNT,
    };

    GGML_API struct ggml_tensor * ggml_pool_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_op_pool     op,
            int                   k0, // kernel size
            int                   s0, // stride
            int                   p0); // padding

    // the result will have 2*p0 padding for the first dimension
    // and 2*p1 padding for the second dimension
    GGML_API struct ggml_tensor * ggml_pool_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    GGML_API struct ggml_tensor * ggml_pool_2d_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * af, // "a"/input used in forward pass
            enum ggml_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    enum ggml_scale_mode {
        GGML_SCALE_MODE_NEAREST  = 0,
        GGML_SCALE_MODE_BILINEAR = 1,
        GGML_SCALE_MODE_BICUBIC  = 2,

        GGML_SCALE_MODE_COUNT = 3
    };

    enum ggml_scale_flag {
        GGML_SCALE_FLAG_ALIGN_CORNERS = (1 << 8),
        GGML_SCALE_FLAG_ANTIALIAS     = (1 << 9),
    };

    // interpolate
    // multiplies ne0 and ne1 by scale factor
    GGML_API struct ggml_tensor * ggml_upscale(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   scale_factor,
            enum ggml_scale_mode  mode);

    // Up- or downsamples the input to the specified size.
    // 2D scale modes (eg. bilinear) are applied to the first two dimensions.
    GGML_API struct ggml_tensor * ggml_interpolate(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            uint32_t              mode); // ggml_scale_mode [ | ggml_scale_flag...]

    // pad each dimension with zeros: [x, ..., x] -> [x, ..., x, 0, ..., 0]
    GGML_API struct ggml_tensor * ggml_pad(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  p0,
            int                  p1,
            int                  p2,
            int                  p3);

    // pad each dimension with values on the other side of the torus (looping around)
    GGML_API struct ggml_tensor * ggml_pad_circular(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   p0,
            int                   p1,
            int                   p2,
            int                   p3);

    GGML_API struct ggml_tensor * ggml_pad_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            );

    // pad each dimension with values on the other side of the torus (looping around)
    GGML_API struct ggml_tensor * ggml_pad_ext_circular(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   lp0,
            int                   rp0,
            int                   lp1,
            int                   rp1,
            int                   lp2,
            int                   rp2,
            int                   lp3,
            int                   rp3);

    // pad each dimension with reflection: [a, b, c, d] -> [b, a, b, c, d, c]
    GGML_API struct ggml_tensor * ggml_pad_reflect_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   p0,
            int                   p1);

    // Move tensor elements by an offset given for each dimension. Elements that
    // are shifted beyond the last position are wrapped around to the beginning.
    GGML_API struct ggml_tensor * ggml_roll(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   shift0,
            int                   shift1,
            int                   shift2,
            int                   shift3);

    // Convert matrix into a triangular one (upper, strict upper, lower or strict lower) by writing
    // zeroes everywhere outside the masked area
    GGML_API struct ggml_tensor * ggml_tri(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_tri_type    type);

    // Fill tensor a with constant c
    GGML_API struct ggml_tensor * ggml_fill(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 c);

    GGML_API struct ggml_tensor * ggml_fill_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 c);

    // Ref: https://github.com/CompVis/stable-diffusion/blob/main/ldm/modules/diffusionmodules/util.py#L151
    // timesteps: [N,]
    // return: [N, dim]
    GGML_API struct ggml_tensor * ggml_timestep_embedding(
            struct ggml_context * ctx,
            struct ggml_tensor  * timesteps,
            int                   dim,
            int                   max_period);

    // sort rows
    enum ggml_sort_order {
        GGML_SORT_ORDER_ASC,
        GGML_SORT_ORDER_DESC,
    };

    GGML_API struct ggml_tensor * ggml_argsort(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_sort_order  order);

    // similar to ggml_top_k but implemented as `argsort` + `view`
    GGML_API struct ggml_tensor * ggml_argsort_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    // top k elements per row
    // note: the resulting top k indices are in no particular order
    GGML_API struct ggml_tensor * ggml_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    // in-place top-K mask: for each row, keeps only the K largest values
    // and replaces the rest with -INFINITY. K is stored in op_params[0].
    GGML_API struct ggml_tensor * ggml_top_k_mask_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    // MoE-Spec root-protected verification-time expert budget mask (F32 [E, T])
    GGML_API struct ggml_tensor * ggml_moe_spec_mask(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int32_t               budget,
            int32_t               n_protected,
            int32_t               k_used);

    GGML_API struct ggml_tensor * ggml_arange(
            struct ggml_context * ctx,
            float                 start,
            float                 stop,
            float                 step);

    // q:    [n_embd_k, n_batch, n_head,    ne3 ]
    // k:    [n_embd_k, n_kv,    n_head_kv, ne3 ]
    // v:    [n_embd_v, n_kv,    n_head_kv, ne3 ] !! not transposed !!
    // mask: [n_kv,     n_batch, ne32,      ne33]
    // res:  [n_embd_v, n_head,  n_batch,   ne3 ] !! permuted !!
    //
    // broadcast:
    //   n_head % n_head_kv == 0
    //   n_head % ne32      == 0
    //   ne3    % ne33      == 0
    //
    GGML_API struct ggml_tensor * ggml_flash_attn_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // same as ggml_flash_attn_ext, but each q slice attends to its own list of K/V rows
    // q:       [n_embd_k, n_batch, n_head,    ne3]
    // k:       [n_embd_k, n_rows,  n_head_kv, 1  ] shared by all q slices
    // v:       [n_embd_v, n_rows,  n_head_kv, 1  ]
    // mask:    [n_kv,     n_batch, ne32,      ne3]
    // kv_rows: [n_kv,     ne3] I32, mask column i of slice i3 uses row kv_rows[i, i3] of k and v
    // negative rows are padding, their mask entries must be -inf
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * kv_rows,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    GGML_API enum ggml_prec ggml_flash_attn_ext_get_prec(
            const struct ggml_tensor * a);

    // Use finite mask entries as a sparse K/V set. Set 0 to disable.
    // n_kv_max must bound the number of finite entries in every mask row.
    GGML_API void ggml_flash_attn_ext_set_n_kv_max(
            struct ggml_tensor * a,
            int32_t              n_kv_max);

    GGML_API void ggml_flash_attn_ext_set_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks);

    GGML_DEPRECATED(GGML_API void ggml_flash_attn_ext_add_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks),
            "use ggml_flash_attn_ext_set_sinks instead");

    // Add bias[bias_idxs[key, query], head, query] to the mask, in F32.
    GGML_API void ggml_flash_attn_ext_set_bias(
            struct ggml_tensor * a,
            struct ggml_tensor * bias,
            struct ggml_tensor * bias_idxs);

    // Attach optional FP16 exact sink+recent KV bypass buffers to GGML_OP_FLASH_ATTN_EXT.
    //   k_exact:   [DK, exact_cap, H_KV, B_k] F16
    //   v_exact:   [DV, exact_cap, H_KV, B_v] F16
    //   exact_map: [N_KV, B_m] I32 (slot in [0, exact_cap) for exact FP16 tokens, else -1)
    GGML_API void ggml_flash_attn_ext_set_kv_exact(
            struct ggml_tensor * a,
            struct ggml_tensor * k_exact,
            struct ggml_tensor * v_exact,
            struct ggml_tensor * exact_map);

    // 2KB Token cross-layer shared INT4 encoder: packs z_lat [d_lat, n_tok, n_stream] F32
    // into codes_dst [tok_stride, n_cells, n_stream] I8 at row indices row_idxs [n_tok, n_stream].
    GGML_API struct ggml_tensor * ggml_kv_2kb_encode(
            struct ggml_context * ctx,
            struct ggml_tensor  * codes_dst,
            struct ggml_tensor  * z_lat,
            struct ggml_tensor  * row_idxs);

    // 2KB Token direct code-space attention:
    //   q:         [d_head, N_Q, H_Q, B] F32
    //   codes:     [tok_stride, N_KV, B_c] I8 (shared cross-layer INT4 blocks, 18 B / 32 dims)
    //   wk, wv:    [d_slice, d_head, H_KV] F32 (per-head code-space K/V decoders)
    //   k_exact:   optional [d_head, exact_cap, H_KV, B_e] F16
    //   v_exact:   optional [d_head, exact_cap, H_KV, B_e] F16
    //   exact_map: optional [N_KV, B_m] I32 (slot >= 0 uses k_exact/v_exact, -1 uses codes)
    //   mask:      optional [N_KV, N_Q, m_ne2, m_ne3] F16
    //   sinks:     optional [H_Q, sinks_ne1] F32
    // Returns [d_head, H_Q, N_Q, B] F32 (same permuted layout as ggml_flash_attn_ext).
    GGML_API struct ggml_tensor * ggml_kv_2kb_attn(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * codes,
            struct ggml_tensor  * wk,
            struct ggml_tensor  * wv,
            struct ggml_tensor  * k_exact,
            struct ggml_tensor  * v_exact,
            struct ggml_tensor  * exact_map,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * sinks,
            float                 scale,
            int32_t               slice_block_off,
            int32_t               slice_blocks);

    GGML_DEPRECATED(GGML_API bool ggml_flash_attn_ext_has_indexed_bias(const struct ggml_tensor * a),
            "use ggml_flash_attn_ext_bias_is_indexed instead");

    GGML_DEPRECATED(GGML_API void ggml_flash_attn_ext_add_indexed_bias(
            struct ggml_tensor * a,
            struct ggml_tensor * bias,
            struct ggml_tensor * bias_idxs),
            "use ggml_flash_attn_ext_set_bias instead");

    // Sparse gather attention: compute attention only at positions specified by indices.
    GGML_API struct ggml_tensor * ggml_sparse_attn(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * indices,
            struct ggml_tensor  * mask,   // optional
            float                 scale);

    // Fused sketch-score top-K.
    GGML_API struct ggml_tensor * ggml_sketch_topk(
            struct ggml_context * ctx,
            struct ggml_tensor  * sk,
            struct ggml_tensor  * sq,
            struct ggml_tensor  * mask,   // optional
            int                   k);

    // backward pass for ggml_flash_attn_ext
    // returns 1D F32 tensor with concatenated [dQ | dK | dV]
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,              // [D, seq_q, n_heads, batch]
            struct ggml_tensor  * k,              // [D, seq_kv, n_heads_kv, batch]
            struct ggml_tensor  * v,              // [D, seq_kv, n_heads_kv, batch]
            struct ggml_tensor  * d,              // [D, n_heads, seq_q, batch] (permuted dO)
            struct ggml_tensor  * mask,           // [seq_kv, seq_q, ...] or NULL
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // TODO: needs to be adapted to ggml_flash_attn_ext
    GGML_API struct ggml_tensor * ggml_flash_attn_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * d,
            bool                  masked);

    // sx is F32, F16 or BF16, the result has the type of sx
    GGML_API struct ggml_tensor * ggml_ssm_conv(
            struct ggml_context * ctx,
            struct ggml_tensor  * sx,
            struct ggml_tensor  * c);

    // SSM convolution backward pass
    // grad: [d_inner, n_t, n_s], sx: [ncs, d_inner, n_s], c: [d_conv, d_inner]
    // returns packed [d_sx, d_c] (d_sx: same shape as sx, d_c: same shape as c)
    GGML_API struct ggml_tensor * ggml_ssm_conv_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * sx,
            struct ggml_tensor  * c);

    GGML_API struct ggml_tensor * ggml_ssm_scan(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * x,
            struct ggml_tensor  * dt,
            struct ggml_tensor  * A,
            struct ggml_tensor  * B,
            struct ggml_tensor  * C,
            struct ggml_tensor  * ids,
            int64_t               K);

    // One Kimi-delta-attention decode step (single token), fused:
    //   S[v,k]   *= exp(gk[k])
    //   S[v,k]   += sigmoid(beta) * (vv[v] - sum_k S[v,k] * kn[k]) * kn[k]
    //   o[v]      = sum_k S[v,k] * qn[k]
    // with kn = k / sqrt(sum(k^2) + eps), qn = scale * q / sqrt(sum(q^2) + eps) (norm over the head dim).
    //   s    [S_v, S_k, H, B] F32 contiguous  recurrent state
    //   q, k [S_k, H, 1, B]   F32, nb[0] == 4
    //   v    [S_v, H, 1, B]   F32, nb[0] == 4
    //   gk   [S_k, H, 1, B]   F32 contiguous  (log-decay, exp applied here)
    //   beta [H, 1, 1, B]     F32 contiguous  (raw; the sigmoid is applied here)
    // result: flat F32, [o (S_v*H*B) | new state (S_v*S_k*H*B)]; the reference graph is llm_kda_autoregressive (l2_eps_in_sum).
    GGML_API struct ggml_tensor * ggml_kda_step(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * gk,
            struct ggml_tensor  * beta,
            float                 eps,
            float                 scale);

    // Same as ggml_kda_step, but only writes the final state after token T-1 (layout: [o (S_v*H*T*B) | final state (S_v*S_k*H*B)]).
    GGML_API struct ggml_tensor * ggml_kda_step_last_state(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * gk,
            struct ggml_tensor  * beta,
            float                 eps,
            float                 scale);

    // ggml_kda_step with the forget-gate nonlinearity folded in: gk is the RAW gate projection x [S_k, H, 1, B], and the log-decay is
    //   gk_h,k = lower_bound * sigmoid(-(a_h * (x_h,k + dt_h,k)))        (GLM-5.3: ssm_a = -exp(A_log), lower_bound = -5)
    //   dt [S_k * H] F32 contiguous (the dt bias), a [H] F32 contiguous (per-head A)
    // replacing the ADD, MUL, NEG, SIGMOID, SCALE chain between the f_b projection and the recurrence
    GGML_API struct ggml_tensor * ggml_kda_step_gated(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * gk_raw,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * dt,
            struct ggml_tensor  * a,
            float                 eps,
            float                 scale,
            float                 lower_bound);

    // Same as ggml_kda_step_gated, but only writes the final state after token T-1 (layout: [o (S_v*H*T*B) | final state (S_v*S_k*H*B)]).
    GGML_API struct ggml_tensor * ggml_kda_step_gated_last_state(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * gk_raw,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * dt,
            struct ggml_tensor  * a,
            float                 eps,
            float                 scale,
            float                 lower_bound);

    // Depthwise causal conv (SiLU) of the KDA q/k/v projections plus the new conv state, fused:
    //   conv input of channel c = [old state (d_conv-1 columns) | projection columns 0..T-1], y = silu(w . window)
    //   state [3*(d_conv-1)*d_inner, B]  F32 contiguous, per sequence Q | K | V blocks of [d_conv-1, d_inner] (kimi-linear layout)
    //   xq, xk, xv [d_inner, T*B]        F32 contiguous projections (T tokens per sequence)
    //   wq, wk, wv [d_conv, d_inner]     F32 conv weights (rows contiguous)
    // result: flat F32, [yq | yk | yv, each [d_inner, T, B] | new state [3*(d_conv-1)*d_inner, B] | n_snap snapshot rows]
    // snapshot t (0 <= t < n_snap, B == 1 only) is the conv state after token t (speculative rollback rows).
    GGML_API struct ggml_tensor * ggml_kda_conv(
            struct ggml_context * ctx,
            struct ggml_tensor  * state,
            struct ggml_tensor  * xq,
            struct ggml_tensor  * xk,
            struct ggml_tensor  * xv,
            struct ggml_tensor  * wq,
            struct ggml_tensor  * wk,
            struct ggml_tensor  * wv,
            int                   n_snap);

    // Single-stream variant of ggml_kda_conv for unified QKV conv (e.g., Qwen4 / Qwen3.5 GDN):
    //   state [(d_conv-1)*d_inner, B]  F32, nb[0] == 4 (nb[1] may be strided across sequences)
    //   x     [d_inner, T*B]           F32 contiguous
    //   w     [d_conv, d_inner]        F32 contiguous
    // result: flat F32, [y [d_inner, T, B] | new state [(d_conv-1)*d_inner, B] | n_snap snapshot rows]
    GGML_API struct ggml_tensor * ggml_kda_conv_1(
            struct ggml_context * ctx,
            struct ggml_tensor  * state,
            struct ggml_tensor  * x,
            struct ggml_tensor  * w,
            int                   n_snap);

    // partition into non-overlapping windows with padding if needed
    // example:
    // a:   768   64   64    1
    // w:    14
    // res: 768   14   14    25
    // used in sam
    GGML_API struct ggml_tensor * ggml_win_part(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   w);

    // reverse of ggml_win_part
    // used in sam
    GGML_API struct ggml_tensor * ggml_win_unpart(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   w0,
            int                   h0,
            int                   w);

    GGML_API struct ggml_tensor * ggml_unary(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_unary_op    op);

    GGML_API struct ggml_tensor * ggml_unary_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_unary_op    op);

    // used in sam
    GGML_API struct ggml_tensor * ggml_get_rel_pos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   qh,
            int                   kh);

    // used in sam
    GGML_API struct ggml_tensor * ggml_add_rel_pos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * pw,
            struct ggml_tensor  * ph);

    GGML_API struct ggml_tensor * ggml_add_rel_pos_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * pw,
            struct ggml_tensor  * ph);

    GGML_API struct ggml_tensor * ggml_rwkv_wkv6(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * r,
            struct ggml_tensor  * tf,
            struct ggml_tensor  * td,
            struct ggml_tensor  * state);

    GGML_API struct ggml_tensor * ggml_gated_linear_attn(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * q,
            struct ggml_tensor  * g,
            struct ggml_tensor  * state,
            float scale);

    GGML_API struct ggml_tensor * ggml_rwkv_wkv7(
            struct ggml_context * ctx,
            struct ggml_tensor  * r,
            struct ggml_tensor  * w,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * state);

    /* Solves a specific equation of the form Ax=B, where A is a triangular matrix
    *  without zeroes on the diagonal (i.e. invertible).
    *  B can have any number of columns, but must have the same number of rows as A
    *  If A is [n, n] and B is [n, m], then the result will be [n, m] as well
    *  Has O(n^3) complexity (unlike most matrix ops out there), so use on cases
    *  where n > 100 sparingly, pre-chunk if necessary.
    *
    *  If left = false, solves xA=B instead
    *  If lower = false, assumes upper triangular instead
    *  If uni = true, assumes diagonal of A to be all ones (will override actual values)
    *
    *  TODO: currently only lower, right, non-unitriangular variant is implemented
    */
    GGML_API struct ggml_tensor * ggml_solve_tri(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            bool                  left,
            bool                  lower,
            bool                  uni);

    // TODO: add ggml_gated_delta_net_set_bcast() to be able to configure Q, K broadcast type: tiled vs interleaved [TAG_GGML_GDN_BCAST]
    // ref: https://github.com/ggml-org/llama.cpp/pull/19468#discussion_r2786394306
    //
    // tensor shapes (S_k == S_v, H_v % H_k == 0):
    //   q, k  : [S_k, H_k, n_tokens, n_seqs]
    //   v     : [S_v, H_v, n_tokens, n_seqs]
    //   g     : [1, H_v, n_tokens, n_seqs] (scalar gate) or [S_v, H_v, n_tokens, n_seqs] (KDA)
    //   beta  : [1, H_v, n_tokens, n_seqs]
    //   state : [S_v, S_v, H_v, n_seqs] -- initial recurrent state s0
    //
    // q, k and v are F32 or BF16 (one type for the three), the other inputs and the output are F32
    //
    // the output packs the attention scores [S_v, H_v, n_tokens, n_seqs] followed by the final state [S_v, S_v, H_v, n_seqs]
    //
    // replay (optional, set all of pend_k, pend_v, pend_gb and n_rep, or none): first runs the pending tokens of the
    // previous ubatch, so that a rollback only drops pending tokens instead of restoring a snapshot
    //   pend_k  : [S_k, H_k, n_pend, n_seqs]
    //   pend_v  : [S_v, H_v, n_pend, n_seqs]
    //   pend_gb : [g0, H_v, 2*n_pend, n_seqs], the gates of the n_pend tokens, then their betas (in element 0)
    //   n_rep   : I32 [n_seqs], number of pending tokens to replay (<= n_pend)
    // the state output is the state after the replay if keep is true, else the final state.
    // op param 1 is n_pend (0 without replay): backends that do not implement the replay reject the op when it is set
    GGML_API struct ggml_tensor * ggml_gated_delta_net_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * g,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * state,
            struct ggml_tensor  * pend_k,
            struct ggml_tensor  * pend_v,
            struct ggml_tensor  * pend_gb,
            struct ggml_tensor  * n_rep,
            bool                  keep);

    // attach tree-causal parent indices (n_nodes <= GGML_TREE_MAX_NODES, parent[0] == -1, 0 <= parent[u] < u)
    // byte-packed as int8_t into op_params[16..143] (for GATED_DELTA_NET) or op_params[4..131] (for SSM_CONV)
    GGML_API void ggml_set_tree_parents(
            struct ggml_tensor * tensor,
            const int32_t      * parents,
            int32_t              n_nodes);

    // dilated tree-causal GGML_OP_SSM_CONV (byte-packed int8_t parents + dilation in op_params)
    GGML_API void ggml_set_tree_parents_dilated(
            struct ggml_tensor * tensor,
            const int32_t      * parents,
            int32_t              n_nodes,
            int32_t              dilation);

    // attach non-contiguous pending replay slot indices (n_indices <= 16)
    // byte-packed as uint8_t into op_params[GGML_GDN_REP_PARAMS_OFFSET..159] of GGML_OP_GATED_DELTA_NET
    GGML_API void ggml_set_gdn_rep_indices(
            struct ggml_tensor * tensor,
            const int32_t      * indices,
            int32_t              n_indices);

    // Strided replay indices for multi-step Householder GDP (e.g. stride=3 expands each token index u
    // into pending slots [u*stride .. u*stride + stride - 1], supporting up to 16 tokens * stride steps).
    GGML_API void ggml_set_gdn_rep_indices_strided(
            struct ggml_tensor * tensor,
            const int32_t      * indices,
            int32_t              n_indices,
            int32_t              stride);

    // Mark that value columns [S_v/2 .. S_v-1] are zero-padded and unused (e.g. NemoChonk v=64, d=128),
    // allowing backends to skip computing the upper half of state columns.
    GGML_API void ggml_set_gdn_half_v(
            struct ggml_tensor * tensor,
            bool                 half_v);

    // the output packs the attention scores followed by K state snapshots, most-recent first (slot 0 = final state,
    // slot s = state s tokens back). when n_tokens < K only slots 0..n_tokens-1 are written. when n_tokens > K only
    // slot 0 is guaranteed; backends may leave slots 1..K-1 unwritten.
    GGML_DEPRECATED(GGML_API struct ggml_tensor * ggml_gated_delta_net(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * g,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * state,
            int64_t               K),
        "use ggml_gated_delta_net_ext instead");

    // DSA lightning indexer
    //
    // q:       [n_embd_idx, n_head_idx, n_batch, ne3 ]
    // k:       [n_embd_idx, 1,          n_kv,    ne3 ]
    // weights: [n_head_idx, n_batch,    1,       ne3 ] !! prescaled !!
    // mask:    [n_kv,       n_batch,    1,       ne33] !! f16 !!
    // res:     [n_kv,       n_batch,    1,       ne3 ]
    //
    // broadcast:
    //   ne3 % ne33 == 0
    //
    GGML_API struct ggml_tensor * ggml_lightning_indexer(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * weights,
            struct ggml_tensor  * mask);

    // DeepSeek V4 hyper-connections (ref. https://arxiv.org/pdf/2512.24880)
    // In short these operations are replacements for the original residual connection (x = transformer(x) + x)
    // using a richer representation through streams.
    //
    // hc_comb: mixes [(2 + hc)*hc, n_tokens], scale [3], base [(2 + hc)*hc]
    //          -> [dst_hc, src_hc, n_tokens]
    // logits[dst, src, t] = mixes[2*hc + dst + hc*src, t]*scale[2]
    //                         + base[2*hc + dst + hc*src]
    // Softmax over dst, add eps, normalize over src, then repeat normalization
    // over dst followed by src for iterations 1 through n_iter - 1.
    GGML_API struct ggml_tensor * ggml_dsv4_hc_comb(
            struct ggml_context * ctx,
            struct ggml_tensor  * mixes,
            struct ggml_tensor  * scale,
            struct ggml_tensor  * base,
            float                 eps,
            int32_t               n_iter);

    // hc_pre: x [n_embd, hc, n_tokens], weights [hc, n_tokens] -> [n_embd, n_tokens]
    //   result[i, t] = sum_h x[i, h, t]*weights[h, t]
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * weights);

    // hc_pre with a per-element gate (Qwen3.8-Flash-Next): gate [n_embd, hc, n_tokens]
    //   result[i, t] = scale*sum_h x[i, h, t]*sigmoid(gate[i, h, t])
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre_gated(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * gate,
            float                 scale);

    // hc_post: x [n_embd, n_tokens], residual [n_embd, hc, n_tokens],
    //          post [hc, n_tokens], comb [dst_hc, src_hc, n_tokens]
    //          -> [n_embd, hc, n_tokens]
    //   result[i, dst, t] = x[i, t]*post[dst, t]
    //                       + sum_src residual[i, src, t]*comb[dst, src, t]
    //   comb == NULL uses the identity: result[i, dst, t] = x[i, t]*post[dst, t] + residual[i, dst, t]
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_post(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * residual,
            struct ggml_tensor  * post,
            struct ggml_tensor  * comb);

    // top-k sparse attention mask: keep the mask cells of the live picks and the extra cells, set the rest to -inf
    //
    // mask:   [n_kv,    m1,  m2,  m3]  f16 or f32, broadcast to the rows of top_k
    // top_k:  [n_top,   ne1, ne2, ne3] i32, picks of each row
    // score:  [n_pick,  ne1, ne2, ne3] f32, can be NULL: a pick is live when its score is above -inf, else every pick is live
    // blocks: [n_blk,   n_pick]        i32, can be NULL: the member cells of each pick, else a pick is a cell
    // extra:  [n_extra, ne1, ne2, ne3] i32, can be NULL: cells of each row kept without a pick
    // res:    [n_kv,    ne1, ne2, ne3] same type as mask
    //
    // res[c, i] = mask[c, i % m] when c is a cell of a live pick of row i or an extra cell of row i, else -inf
    // picks and cells out of range are skipped
    //
    GGML_API struct ggml_tensor * ggml_top_k_mask(
            struct ggml_context * ctx,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * top_k,
            struct ggml_tensor  * score,
            struct ggml_tensor  * blocks,
            struct ggml_tensor  * extra);

    // custom operators

    typedef void (*ggml_custom1_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, int ith, int nth, void * userdata);
    typedef void (*ggml_custom2_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata);
    typedef void (*ggml_custom3_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, const struct ggml_tensor * b, const struct ggml_tensor * c, int ith, int nth, void * userdata);

#define GGML_N_TASKS_MAX (-1)
    // n_tasks == GGML_N_TASKS_MAX means to use max number of tasks

    GGML_API struct ggml_tensor * ggml_map_custom1(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            ggml_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom1_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            ggml_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom2(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            ggml_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom2_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            ggml_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom3(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            ggml_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom3_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            ggml_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    typedef void (*ggml_custom_op_t)(struct ggml_tensor * dst, int ith, int nth, void * userdata);

    // Internal ops
    //
    // With fun == NULL the node is an internal op: userdata must point to a null-terminated string that identifies
    // an op implemented in the backends (e.g. "ggml_internal_saxpy"). The string must outlive the graph.
    //
    // Internal ops work like the regular ops: the CPU backend implements all of them, the other backends report
    // the ones they implement in supports_op. They are not part of the API and can change or be removed at any time.

#define GGML_INTERNAL_OP_PARAMS 8
    // the params of an internal op are stored in the op_params of the node, starting at this index

    GGML_API struct ggml_tensor * ggml_custom_4d(
            struct ggml_context * ctx,
            enum ggml_type        type,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            struct ggml_tensor ** args,
            int                   n_args,
            ggml_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    // Backward of a custom op. ggml_compute_backward calls it once per source `src_idx` of `node` that needs a gradient, with the gradient of `node`
    // (`grad`), and adds the returned tensor to that source's gradient; it returns NULL when the source gets none (e.g. a pure ordering dependency).
    // `userdata` is the one given to ggml_custom_4d. The callback builds ordinary graph nodes in `ctx` (it may build another custom op).
    // Registered per forward callback `fun` (the function pointer is the key; registering the same pair twice is allowed, a different backward for
    // the same `fun` is an error). A custom op whose `fun` has no registered backward still aborts in the backward pass, as before.
    typedef struct ggml_tensor * (*ggml_custom_backward_t)(
            struct ggml_context * ctx,
            struct ggml_tensor  * node,
            struct ggml_tensor  * grad,
            int                   src_idx,
            void                * userdata);

    GGML_API void ggml_custom_op_register_backward(ggml_custom_op_t fun, ggml_custom_backward_t bwd);

    GGML_API struct ggml_tensor * ggml_custom_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor ** args,
            int                   n_args,
            ggml_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    // Busy-wait operator for scheduling and backend testing.
    GGML_API struct ggml_tensor * ggml_sleep(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // wait after this tensor has executed, return value is simply a full view of this tensor
            int32_t               us); // amount of time to wait in microseconds

    // loss function

    GGML_API struct ggml_tensor * ggml_cross_entropy_loss(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // logits
            struct ggml_tensor  * b); // labels

    GGML_API struct ggml_tensor * ggml_cross_entropy_loss_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // logits
            struct ggml_tensor  * b,  // labels
            struct ggml_tensor  * c); // gradients of cross_entropy_loss result

    // Exact tail-preserving Top-K KL(p_T || p_S):
    //   logits:      F32 [V, T]
    //   topk_idx:    I32 [K, T] (teacher top-K token ids; negative ids ignored)
    //   topk_logp_t: F32 [K, T] (teacher log_softmax values at topk_idx; K=1 with logp=0 gives exact sparse CE)
    GGML_API struct ggml_tensor * ggml_topk_tail_kl(
            struct ggml_context * ctx,
            struct ggml_tensor  * logits,
            struct ggml_tensor  * topk_idx,
            struct ggml_tensor  * topk_logp_t);

    GGML_API struct ggml_tensor * ggml_topk_tail_kl_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * logits,
            struct ggml_tensor  * topk_idx,
            struct ggml_tensor  * topk_logp_t);

    // Chunked cross-entropy loss: computes loss without materializing full [vocab, seq] logits.
    // Takes hidden_states + lm_head_weight directly, processes vocabulary in chunks using online log-sum-exp.
    // Labels are sparse int32 indices (not one-hot), shape [seq_len].
    // op_params[0] = chunk_size (int32), op_params[1] = 0 for d_hidden, 1 for d_weight (back only)
    GGML_API struct ggml_tensor * ggml_cross_entropy_loss_chunked(
            struct ggml_context * ctx,
            struct ggml_tensor  * hidden_states,  // [hidden_dim, seq_len]
            struct ggml_tensor  * lm_head_weight, // [hidden_dim, vocab_size]
            struct ggml_tensor  * labels,         // [seq_len] int32 sparse labels
            int32_t               chunk_size);    // vocab chunk size (e.g., 4096)

    // Backward for chunked cross-entropy loss.
    // grad_target: 0 = d_hidden_states [hidden_dim, seq_len], 1 = d_lm_head_weight [hidden_dim, vocab_size]
    GGML_API struct ggml_tensor * ggml_cross_entropy_loss_chunked_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * grad,           // scalar gradient
            struct ggml_tensor  * hidden_states,  // [hidden_dim, seq_len]
            struct ggml_tensor  * lm_head_weight, // [hidden_dim, vocab_size]
            struct ggml_tensor  * labels,         // [seq_len] int32 sparse labels
            int32_t               chunk_size,     // vocab chunk size (must match forward)
            int32_t               grad_target);   // 0 = d_hidden, 1 = d_weight

    // AdamW optimizer step
    // Paper: https://arxiv.org/pdf/1711.05101v3.pdf
    // PyTorch: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
    GGML_API struct ggml_tensor * ggml_opt_step_adamw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * m,
            struct ggml_tensor  * v,
            struct ggml_tensor  * adamw_params); // parameters such as the learning rate

    // stochastic gradient descent step (with weight decay)
    GGML_API struct ggml_tensor * ggml_opt_step_sgd(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * sgd_params); // alpha, weight decay

    // Extended optimizer step (see ggml/src/ggml-opt-step.h for the rules, the parameter vector and the RNG).
    GGML_API struct ggml_tensor * ggml_opt_step_ex(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * pars,
            struct ggml_tensor  * master,
            struct ggml_tensor  * state0,
            struct ggml_tensor  * state1,
            struct ggml_tensor  * state2,
            struct ggml_tensor  * state3,
            int                   rule,
            int                   round,
            uint32_t              seed,
            uint32_t              salt,
            int64_t               elem_offset,
            int                   block);

    // number of state tensors and their element counts / types for `rule` on a parameter of shape ne (n_state <= 4)
    GGML_API int ggml_opt_step_ex_state_layout(int rule, const int64_t ne[4], int block, enum ggml_type types[4], int64_t n[4]);

    // build forward multiple tensors and select one of them for computing
    // this is useful for creating graphs that have constant topology but compute different things based on the input
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    //
    // nodes:
    //   | - build forward into the graph but do not compute
    //   c - build forward into the graph and compute
    //
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //   [0  1  ... idx ...  n-1]        <-- ggml_build_forward_select(..., n, idx)
    //               c
    //               c
    //
    // example:
    //   struct ggml_tensor * curs[3];
    //
    //   curs[0]  = compute0(...);
    //   curs[1]  = compute1(...);
    //   curs[2]  = compute2(...);
    //
    //   int idx = select_branch(some_input);
    //
    //   struct ggml_tensor * out = ggml_build_forward_select(cgraph, curs, 3, idx);
    //
    GGML_API struct ggml_tensor * ggml_build_forward_select(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor ** tensors,
            int                   n_tensors,
            int                   idx);

    GGML_API void ggml_build_forward_expand(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor  * tensor);

    // add the tensor and its parents to the graph without marking them for compute
    // the flag is set later, when the tensor is reached from a node that computes
    GGML_API void ggml_build_forward_order(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor  * tensor);

    // bf16_cache: optional array of pre-cast BF16 weight tensors, indexed same as graph nodes.
    // When non-NULL, the backward pass uses cached BF16 copies instead of generating CAST nodes
    // for frozen weight tensors. This eliminates redundant Q8_0→BF16 dequant during training.
    GGML_API void ggml_build_backward_expand(
            struct ggml_context *  ctx,        // context for gradient computation
            struct ggml_cgraph  *  cgraph,
            struct ggml_tensor  ** grad_accs,
            enum   ggml_type       grad_type,  // GGML_TYPE_F32 (default) or GGML_TYPE_BF16 (faster on GPU)
            struct ggml_tensor  ** bf16_cache); // optional: pre-cast BF16 copies of weight tensors (NULL = none)

    // graph allocation in a context
    GGML_API struct ggml_cgraph * ggml_new_graph       (struct ggml_context * ctx); // size = GGML_DEFAULT_GRAPH_SIZE, grads = false
    GGML_API struct ggml_cgraph * ggml_new_graph_custom(struct ggml_context * ctx, size_t size, bool grads);
    GGML_API struct ggml_cgraph * ggml_graph_dup       (struct ggml_context * ctx, struct ggml_cgraph * cgraph, bool force_grads);
    GGML_API void                 ggml_graph_cpy       (struct ggml_cgraph * src, struct ggml_cgraph * dst);
    GGML_API void                 ggml_graph_reset     (struct ggml_cgraph * cgraph); // set regular grads + optimizer momenta to 0, set loss grad to 1
    GGML_API void                 ggml_graph_clear     (struct ggml_cgraph * cgraph);

    GGML_API int                   ggml_graph_size   (struct ggml_cgraph * cgraph);
    GGML_API struct ggml_tensor *  ggml_graph_node   (struct ggml_cgraph * cgraph, int i); // if i < 0, returns nodes[n_nodes + i]
    GGML_API struct ggml_tensor ** ggml_graph_nodes  (struct ggml_cgraph * cgraph);
    GGML_API int                   ggml_graph_n_nodes(struct ggml_cgraph * cgraph);

    GGML_API void   ggml_graph_add_node(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor);

    GGML_API size_t ggml_graph_overhead(void);
    GGML_API size_t ggml_graph_overhead_custom(size_t size, bool grads);

    GGML_API struct ggml_tensor * ggml_graph_get_tensor  (const struct ggml_cgraph * cgraph, const char * name);
    GGML_API struct ggml_tensor * ggml_graph_get_grad    (const struct ggml_cgraph * cgraph, const struct ggml_tensor * node);
    GGML_API struct ggml_tensor * ggml_graph_get_grad_acc(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node);

    // print info and performance information for the graph
    GGML_API void ggml_graph_print(const struct ggml_cgraph * cgraph);

    // dump the graph into a file using the dot format
    GGML_API void ggml_graph_dump_dot(const struct ggml_cgraph * gb, const struct ggml_cgraph * cgraph, const char * filename);

    // TODO these functions were sandwiched in the old optimization interface, is there a better place for them?
    typedef void (*ggml_log_callback)(enum ggml_log_level level, const char * text, void * user_data);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    GGML_API void ggml_log_get(ggml_log_callback * log_callback, void ** user_data);
    GGML_API void ggml_log_set(ggml_log_callback   log_callback, void *  user_data);

    GGML_API struct ggml_tensor * ggml_set_zero(struct ggml_tensor * tensor);

    //
    // quantization
    //

    // - ggml_quantize_init can be called multiple times with the same type
    //   it will only initialize the quantization tables for the first call or after ggml_quantize_free
    //   automatically called by ggml_quantize_chunk for convenience
    //
    // - ggml_quantize_free will free any memory allocated by ggml_quantize_init
    //   call this at the end of the program to avoid memory leaks
    //
    // note: these are thread-safe
    //
    GGML_API void ggml_quantize_init(enum ggml_type type);
    GGML_API void ggml_quantize_free(void);

    // some quantization type cannot be used without an importance matrix
    GGML_API bool ggml_quantize_requires_imatrix(enum ggml_type type);

    // calls ggml_quantize_init internally (i.e. can allocate memory)
    GGML_API size_t ggml_quantize_chunk(
            enum ggml_type   type,
               const float * src,
                      void * dst,
                   int64_t   start,
                   int64_t   nrows,
                   int64_t   n_per_row,
               const float * imatrix);

#ifdef __cplusplus
    // restrict not standard in C++
#    if defined(__GNUC__)
#        define GGML_RESTRICT __restrict__
#    elif defined(__clang__)
#        define GGML_RESTRICT __restrict
#    elif defined(_MSC_VER)
#        define GGML_RESTRICT __restrict
#    else
#        define GGML_RESTRICT
#    endif
#else
#    if defined (_MSC_VER) && (__STDC_VERSION__ < 201112L)
#        define GGML_RESTRICT __restrict
#    else
#        define GGML_RESTRICT restrict
#    endif
#endif
    typedef void (*ggml_to_float_t)  (const void  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
    typedef void (*ggml_from_float_t)(const float * GGML_RESTRICT x, void  * GGML_RESTRICT y, int64_t k);

    // TODO: deprecate struct definition from the public API, replace with functions [TAG_GGML_AVOID_PUBLIC_STRUCTS]
    struct ggml_type_traits {
        const char             * type_name;
        int64_t                  blck_size;
        int64_t                  blck_size_interleave; // interleave elements in blocks
        size_t                   type_size;
        bool                     is_quantized; // whether it's a block-quantized data-type
        //bool                     needs_scale; // add this flag in the next update [TAG_GGML_VERSION_MAJOR_UPDATE]
        ggml_to_float_t          to_float;
        ggml_from_float_t        from_float_ref;
    };

    GGML_API const struct ggml_type_traits * ggml_get_type_traits(enum ggml_type type);

    // ggml threadpool
    // TODO: currently, only a few functions are in the base ggml API, while the rest are in the CPU backend
    // the goal should be to create an API that other backends can use move everything to the ggml base

    // scheduling priorities
    enum ggml_sched_priority {
        GGML_SCHED_PRIO_LOW = -1,
        GGML_SCHED_PRIO_NORMAL,
        GGML_SCHED_PRIO_MEDIUM,
        GGML_SCHED_PRIO_HIGH,
        GGML_SCHED_PRIO_REALTIME
    };

    // threadpool params
    // Use ggml_threadpool_params_default() or ggml_threadpool_params_init() to populate the defaults
    // TODO: deprecate struct definition from the public API, replace with functions [TAG_GGML_AVOID_PUBLIC_STRUCTS]
    struct ggml_threadpool_params {
        bool                cpumask[GGML_MAX_N_THREADS]; // mask of cpu cores (all-zeros means use default affinity settings)
        int                 n_threads;                   // number of threads
        enum ggml_sched_priority prio;                   // thread priority
        uint32_t            poll;                        // polling level (0 - no polling, 100 - aggressive polling)
        bool                strict_cpu;                  // strict cpu placement
        bool                paused;                      // start in paused state
    };

    struct ggml_threadpool;     // forward declaration, see ggml.c

    typedef struct ggml_threadpool * ggml_threadpool_t;

    GGML_API struct ggml_threadpool_params ggml_threadpool_params_default(int n_threads);
    GGML_API void                          ggml_threadpool_params_init   (struct ggml_threadpool_params * p, int n_threads);
    GGML_API bool                          ggml_threadpool_params_match  (const struct ggml_threadpool_params * p0, const struct ggml_threadpool_params * p1);

#ifdef  __cplusplus
}
#endif
