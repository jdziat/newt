#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "repack.h"
#include "traits.h"
#include "ggml-impl.h"
#include "amx/amx.h"

#include <cctype>
#include <string>
#include <vector>

#ifdef GGML_USE_CPU_HBM
#    include "hbm.h"
#endif

#ifdef GGML_USE_CPU_KLEIDIAI
#    include "kleidiai/kleidiai.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <unistd.h>
#endif

#if defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/types.h>
#endif

// ggml-backend interface

std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types() {
    static std::vector<ggml_backend_buffer_type_t> bufts = []() {
        std::vector<ggml_backend_buffer_type_t> bufts;

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
        if (ggml_backend_amx_buffer_type()) {
            bufts.push_back(ggml_backend_amx_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
        if (ggml_backend_cpu_riscv64_spacemit_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_riscv64_spacemit_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_KLEIDIAI
        if (ggml_backend_cpu_kleidiai_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_kleidiai_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_REPACK
        if (ggml_backend_cpu_repack_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_repack_buffer_type());
        }
#endif

        return bufts;
    }();

    return bufts;
}

static ggml_backend_buffer_type_t * ggml_backend_cpu_device_get_extra_buffers_type(ggml_backend_dev_t device) {
    static std::vector<ggml_backend_buffer_type_t> extra_bufts = [] {
        std::vector<ggml_backend_buffer_type_t> bufts = ggml_backend_cpu_get_extra_buffer_types();
        bufts.push_back(nullptr);
        return bufts;
    }();

    return extra_bufts.data();

    GGML_UNUSED(device);
}

static bool ggml_backend_cpu_is_extra_buffer_type(ggml_backend_buffer_type_t buft) {
    for (auto * extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra == buft) {
            return true;
        }
    }
    return false;
}

// CPU backend - backend (stream)

struct ggml_backend_cpu_context {
    int                 n_threads;
    ggml_threadpool_t   threadpool;

    uint8_t *           work_data;
    size_t              work_size;

    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    bool                use_ref;  // use reference implementation
};

static const char * ggml_backend_cpu_get_name(ggml_backend_t backend) {
    return "CPU";

    GGML_UNUSED(backend);
}

static void ggml_backend_cpu_free(ggml_backend_t backend) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;
    delete[] cpu_ctx->work_data;
    delete cpu_ctx;
    delete backend;
}

struct ggml_backend_plan_cpu {
    struct ggml_cplan cplan;
    struct ggml_cgraph cgraph;
};

static ggml_backend_graph_plan_t ggml_backend_cpu_graph_plan_create(ggml_backend_t backend, const struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    struct ggml_backend_plan_cpu * cpu_plan = new ggml_backend_plan_cpu;

    cpu_plan->cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
    cpu_plan->cgraph = *cgraph; // FIXME: deep copy

    if (cpu_plan->cplan.work_size > 0) {
        cpu_plan->cplan.work_data = new uint8_t[cpu_plan->cplan.work_size];
        if (cpu_plan->cplan.work_data == NULL) {
            delete cpu_plan;
            return NULL;
        }
    }

    cpu_plan->cplan.abort_callback      = cpu_ctx->abort_callback;
    cpu_plan->cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cpu_plan->cplan.use_ref             = cpu_ctx->use_ref;

    return cpu_plan;
}

static void ggml_backend_cpu_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    delete[] cpu_plan->cplan.work_data;
    delete cpu_plan;

    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_cpu_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    return ggml_graph_compute(&cpu_plan->cgraph, &cpu_plan->cplan);

    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_cpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    struct ggml_cplan cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);

    if (cpu_ctx->work_size < cplan.work_size) {
        delete[] cpu_ctx->work_data;
        cpu_ctx->work_data = new uint8_t[cplan.work_size];
        if (cpu_ctx->work_data == NULL) {
            cpu_ctx->work_size = 0;
            return GGML_STATUS_ALLOC_FAILED;
        }
        cpu_ctx->work_size = cplan.work_size;
    }
    cplan.work_data = (uint8_t *)cpu_ctx->work_data;

    cplan.abort_callback      = cpu_ctx->abort_callback;
    cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cplan.use_ref             = cpu_ctx->use_ref;

    return ggml_graph_compute(cgraph, &cplan);
}

static const struct ggml_backend_i ggml_backend_cpu_i = {
    /* .get_name                = */ ggml_backend_cpu_get_name,
    /* .free                    = */ ggml_backend_cpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ ggml_backend_cpu_graph_plan_create,
    /* .graph_plan_free         = */ ggml_backend_cpu_graph_plan_free,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ ggml_backend_cpu_graph_plan_compute,
    /* .graph_compute           = */ ggml_backend_cpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_cpu_guid(void) {
    static ggml_guid guid = { 0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc, 0xfc, 0x89 };
    return &guid;
}

ggml_backend_t ggml_backend_cpu_init(void) {
    // initialize CPU backend now to avoid slowing the first graph computation
    ggml_cpu_init();

    struct ggml_backend_cpu_context * ctx = new ggml_backend_cpu_context;
    if (ctx == NULL) {
        return NULL;
    }

    ctx->n_threads           = GGML_DEFAULT_N_THREADS;
    ctx->threadpool          = NULL;
    ctx->work_data           = NULL;
    ctx->work_size           = 0;
    ctx->abort_callback      = NULL;
    ctx->abort_callback_data = NULL;
    ctx->use_ref             = false;

    ggml_backend_t cpu_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cpu_guid(),
        /* .iface   = */ ggml_backend_cpu_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ ctx,
    };

    if (cpu_backend == NULL) {
        delete ctx;
        return NULL;
    }

    return cpu_backend;
}

bool ggml_backend_is_cpu(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cpu_guid());
}

void ggml_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->n_threads = n_threads;
}

void ggml_backend_cpu_set_threadpool(ggml_backend_t backend_cpu, ggml_threadpool_t threadpool) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;

    if (ctx->threadpool && ctx->threadpool != threadpool) {
        // already had a different threadpool, pause/suspend it before switching
        ggml_threadpool_pause(ctx->threadpool);
    }
    ctx->threadpool = threadpool;
}

void ggml_backend_cpu_set_abort_callback(ggml_backend_t backend_cpu, ggml_abort_callback abort_callback, void * abort_callback_data) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void ggml_backend_cpu_set_use_ref(ggml_backend_t backend_cpu, bool use_ref) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->use_ref = use_ref;
}

// CPU backend - device

struct ggml_backend_cpu_device_context {
    std::string description = "CPU";

    ggml_backend_cpu_device_context() {
#ifdef __APPLE__
        size_t len = 0;
        if (!sysctlbyname("machdep.cpu.brand_string", NULL, &len, NULL, 0)) {
            description.resize(len);
            sysctlbyname("machdep.cpu.brand_string", &description[0], &len, NULL, 0); // NOLINT
        }
#elif defined(__linux__)
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), f)) {
                if (strncmp(buf, "model name", 10) == 0) {
                    char * p = strchr(buf, ':');
                    if (p) {
                        p++;
                        while (std::isspace(*p)) {
                            p++;
                        }
                        while (std::isspace(p[strlen(p) - 1])) {
                            p[strlen(p) - 1] = '\0';
                        }
                        description = p;
                        break;
                    }
                }
            }
            fclose(f);
        }
#elif defined(_WIN32)
        HKEY hKey;
        if (RegOpenKeyEx(HKEY_LOCAL_MACHINE,
                        TEXT("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"),
                        0,
                        KEY_READ,
                        &hKey) == ERROR_SUCCESS) {
            DWORD cpu_brand_size = 0;
            if (RegQueryValueExA(hKey,
                                "ProcessorNameString",
                                NULL,
                                NULL,
                                NULL,
                                &cpu_brand_size) == ERROR_SUCCESS) {
                description.resize(cpu_brand_size);
                if (RegQueryValueExA(hKey,
                                    "ProcessorNameString",
                                    NULL,
                                    NULL,
                                    (LPBYTE)&description[0], // NOLINT
                                    &cpu_brand_size) == ERROR_SUCCESS) {
                    if (description.find('\0') != std::string::npos) {
                        description.resize(description.find('\0'));
                    }
                }
            }
            RegCloseKey(hKey);
        }
#endif
    }
};

static const char * ggml_backend_cpu_device_get_name(ggml_backend_dev_t dev) {
    return "CPU";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_cpu_device_get_description(ggml_backend_dev_t dev) {
    struct ggml_backend_cpu_device_context * ctx = (struct ggml_backend_cpu_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_cpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    *total = status.ullTotalPhys;
    *free = status.ullAvailPhys;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    *total = pages * page_size;

    // "free" system memory is ill-defined, for practical purposes assume that all of it is free:
    *free = *total;
#endif // _WIN32

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_cpu_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_cpu_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_cpu_device_get_name(dev);
    props->description = ggml_backend_cpu_device_get_description(dev);
    props->type        = ggml_backend_cpu_device_get_type(dev);
    ggml_backend_cpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_cpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_cpu_init();

    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_cpu_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);

    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_backend_cpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {
        return true;
    }

    // check extra buffer types
    // note: only the first sources are checked for extra buffer types to reduce overhead, increase if necessary
    for (int i = 0; i < 4; i++) {
        if (op->src[i] && op->src[i]->buffer &&
            ggml_backend_cpu_is_extra_buffer_type(op->src[i]->buffer->buft)) {
            auto * buf_extra = (ggml::cpu::extra_buffer_type *) op->src[i]->buffer->buft->context;
            return buf_extra->supports_op(dev, op);
        }
    }

    switch (op->op) {
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && (!ggml_flash_attn_ext_has_bias(op) || ggml_flash_attn_ext_bias_is_indexed(op));
        case GGML_OP_CUSTOM: {
            const char * id = ggml_internal_op_id(op);
            return id == NULL || ggml_cpu_internal_op_supported(id);
        }
        case GGML_OP_CPY:
        case GGML_OP_SET_ROWS:
            return
                op->type != GGML_TYPE_IQ3_XXS &&
                op->type != GGML_TYPE_IQ3_S   &&
                op->type != GGML_TYPE_IQ2_XXS &&
                op->type != GGML_TYPE_IQ2_XS  &&
                op->type != GGML_TYPE_IQ2_S   &&
                op->type != GGML_TYPE_IQ1_S   &&
                op->type != GGML_TYPE_IQ1_M; // missing type_traits.from_float
        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
                // the hinted matmul is an FWHT of src1 for every src0 type, which reads F32 or F16 only;
                // with use_ref it takes the general path instead, so src1 has to pass the check below too
                return false;
            }
            // F16 in src1 is widened into the F32 work buffer, BF16 is widened or converted to vec_dot_type
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type ||
                   (src1->type == GGML_TYPE_F16 && ggml_get_type_traits_cpu(src0->type)->vec_dot_type == GGML_TYPE_F32);
        case GGML_OP_MUL_MAT_ID:
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            // src1 is converted to vec_dot_type from F32 or BF16 only
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type;
        case GGML_OP_SOFT_MAX_BACK: {
            if (op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32) {
                return false;
            }
            float max_bias = 0.0f;

            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));

            return max_bias == 0.0f;
        }
        case GGML_OP_IM2COL_BACK:
            return src0->type == GGML_TYPE_F32 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
        case GGML_OP_GET_ROWS_BACK:
            return src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16;
        case GGML_OP_LITTLEBIT_MUL_MAT:
            // u I8, x F32, v I8, h/g/l F16, packed bytes per row == ceil(r/8), 2D activations; optional fused residual in src[6..10]
            if (!(op->src[0]->type == GGML_TYPE_I8 && op->src[1]->type == GGML_TYPE_F32 &&
                  op->src[2]->type == GGML_TYPE_I8 && op->src[3]->type == GGML_TYPE_F16 &&
                  op->src[4]->type == GGML_TYPE_F16 && op->src[5]->type == GGML_TYPE_F16 &&
                  op->type == GGML_TYPE_F32 &&
                  op->src[0]->ne[0] == (op->src[5]->ne[0] + 7) / 8 && op->src[2]->ne[0] == op->src[0]->ne[0] &&
                  op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1 &&
                  op->src[1]->nb[0] == sizeof(float) && ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[2]))) {
                return false;
            }
            if (op->src[6] != nullptr) {
                return ggml_littlebit_get_act_bits(op) == 16 &&
                       op->src[7] != nullptr && op->src[8] != nullptr && op->src[9] != nullptr && op->src[10] != nullptr &&
                       op->src[6]->type == GGML_TYPE_I8 && op->src[7]->type == GGML_TYPE_I8 &&
                       op->src[8]->type == GGML_TYPE_F16 && op->src[9]->type == GGML_TYPE_F16 && op->src[10]->type == GGML_TYPE_F16 &&
                       op->src[6]->ne[0] == (op->src[10]->ne[0] + 7) / 8 && op->src[7]->ne[0] == op->src[6]->ne[0] &&
                       op->src[6]->ne[1] == op->src[0]->ne[1] && op->src[7]->ne[1] == op->src[2]->ne[1] &&
                       ggml_is_contiguous_rows(op->src[6]) && ggml_is_contiguous_rows(op->src[7]);
            }
            return true;
        case GGML_OP_LITTLEBIT_MUL_MAT_ID:
            // u/v I8 [rb, d, E], h/g/l F16 [d, E], x F32 [d_in, n_x, n_tokens] with contiguous rows, ids I32; optional fused residual in src[7..11]
            if (!(op->src[0]->type == GGML_TYPE_I8 && op->src[1]->type == GGML_TYPE_F32 &&
                  op->src[2]->type == GGML_TYPE_I8 && op->src[3]->type == GGML_TYPE_F16 &&
                  op->src[4]->type == GGML_TYPE_F16 && op->src[5]->type == GGML_TYPE_F16 &&
                  op->src[6] != nullptr && op->src[6]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
                  op->src[0]->ne[0] == (op->src[5]->ne[0] + 7) / 8 && op->src[2]->ne[0] == op->src[0]->ne[0] &&
                  op->src[0]->ne[2] == op->src[5]->ne[1] && op->src[2]->ne[2] == op->src[0]->ne[2] &&
                  op->src[3]->ne[1] == op->src[0]->ne[2] && op->src[4]->ne[1] == op->src[0]->ne[2] &&
                  op->src[1]->ne[3] == 1 && op->src[1]->ne[1] > 0 && op->src[6]->ne[0] % op->src[1]->ne[1] == 0 &&
                  op->src[1]->nb[0] == sizeof(float) &&
                  ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[2]) &&
                  ggml_is_contiguous(op->src[3]) && ggml_is_contiguous(op->src[4]) && ggml_is_contiguous(op->src[5]))) {
                return false;
            }
            if (op->src[7] != nullptr) {
                return op->src[8] != nullptr && op->src[9] != nullptr && op->src[10] != nullptr && op->src[11] != nullptr &&
                       op->src[7]->type == GGML_TYPE_I8 && op->src[8]->type == GGML_TYPE_I8 &&
                       op->src[9]->type == GGML_TYPE_F16 && op->src[10]->type == GGML_TYPE_F16 && op->src[11]->type == GGML_TYPE_F16 &&
                       op->src[7]->ne[0] == (op->src[11]->ne[0] + 7) / 8 && op->src[8]->ne[0] == op->src[7]->ne[0] &&
                       op->src[7]->ne[1] == op->src[0]->ne[1] && op->src[8]->ne[1] == op->src[2]->ne[1] &&
                       op->src[7]->ne[2] == op->src[0]->ne[2] && op->src[8]->ne[2] == op->src[0]->ne[2] &&
                       op->src[9]->ne[1] == op->src[0]->ne[2] && op->src[10]->ne[1] == op->src[0]->ne[2] && op->src[11]->ne[1] == op->src[0]->ne[2] &&
                       ggml_is_contiguous_rows(op->src[7]) && ggml_is_contiguous_rows(op->src[8]) &&
                       ggml_is_contiguous(op->src[9]) && ggml_is_contiguous(op->src[10]) && ggml_is_contiguous(op->src[11]);
            }
            return true;
        case GGML_OP_LITTLEBIT_UNPACK:
            return op->src[0]->type == GGML_TYPE_I8 && op->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] == (op->ne[0] + 7) / 8 && op->src[0]->ne[1] == op->ne[1];
        case GGML_OP_TEQUILA_MUL_MAT: {
            int32_t d_in = 0;
            memcpy(&d_in, op->op_params, sizeof(d_in));
            if (!(d_in > 0 && op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                  op->ne[2] == 1 && op->ne[3] == 1 &&
                  op->src[0]->type == GGML_TYPE_I8 &&
                  (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32) &&
                  op->src[2]->type == GGML_TYPE_F32 &&
                  op->src[0]->ne[0] == ((int64_t) d_in + 4) / 5 && op->src[0]->ne[1] == op->ne[0] &&
                  (op->src[1]->ne[0] == 1 || op->src[1]->ne[0] == op->ne[0]) &&
                  op->src[2]->ne[0] == d_in && op->src[2]->ne[1] == op->ne[1] &&
                  op->src[2]->ne[2] == 1 && op->src[2]->ne[3] == 1 &&
                  op->src[2]->nb[0] == sizeof(float) &&
                  ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous(op->src[1]))) {
                return false;
            }
            if (op->src[3] != nullptr) {
                return (op->src[3]->type == GGML_TYPE_F32 || op->src[3]->type == GGML_TYPE_F16) &&
                       op->src[3]->ne[0] == op->ne[0] && ggml_is_contiguous(op->src[3]);
            }
            return true;
        }
        case GGML_OP_TEQUILA_MUL_MAT_ID: {
            int32_t d_in = 0;
            memcpy(&d_in, op->op_params, sizeof(d_in));
            if (!(d_in > 0 && op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                  op->ne[3] == 1 &&
                  op->src[0]->type == GGML_TYPE_I8 &&
                  (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32) &&
                  op->src[2]->type == GGML_TYPE_F32 &&
                  op->src[3] != nullptr && op->src[3]->type == GGML_TYPE_I32 &&
                  op->src[0]->ne[0] == ((int64_t) d_in + 4) / 5 && op->src[0]->ne[1] == op->ne[0] && op->src[0]->ne[2] > 0 &&
                  (op->src[1]->ne[0] == 1 || op->src[1]->ne[0] == op->ne[0]) && op->src[1]->ne[1] == op->src[0]->ne[2] &&
                  op->src[2]->ne[0] == d_in && op->src[2]->ne[2] == op->ne[2] && op->src[2]->ne[3] == 1 &&
                  op->src[2]->ne[1] > 0 && op->src[3]->ne[0] == op->ne[1] && op->src[3]->ne[1] == op->ne[2] &&
                  op->src[3]->ne[0] % op->src[2]->ne[1] == 0 &&
                  op->src[2]->nb[0] == sizeof(float) &&
                  ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]))) {
                return false;
            }
            if (op->src[4] != nullptr) {
                return (op->src[4]->type == GGML_TYPE_F32 || op->src[4]->type == GGML_TYPE_F16) &&
                       op->src[4]->ne[0] == op->ne[0] && op->src[4]->ne[1] == op->src[0]->ne[2] &&
                       ggml_is_contiguous_rows(op->src[4]);
            }
            return true;
        }
        case GGML_OP_SPARSE_CSR_MUL_MAT:
            return op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                   op->ne[2] == 1 && op->ne[3] == 1 &&
                   op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
                   (op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_F32) &&
                   op->src[3]->type == GGML_TYPE_F32 && op->src[3]->ne[0] > 0 &&
                   op->src[3]->ne[1] == op->ne[1] && op->src[3]->ne[2] == 1 && op->src[3]->ne[3] == 1 &&
                   op->src[0]->ne[0] == op->ne[0] + 1 && op->src[1]->ne[0] == op->src[2]->ne[0] &&
                   op->src[3]->nb[0] == sizeof(float) &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]);
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID:
            return op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                   op->ne[3] == 1 &&
                   op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
                   (op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_F32) &&
                   op->src[3]->type == GGML_TYPE_F32 && op->src[3]->ne[0] > 0 &&
                   op->src[3]->ne[2] == op->ne[2] && op->src[3]->ne[3] == 1 &&
                   op->src[4] != nullptr && op->src[4]->type == GGML_TYPE_I32 &&
                   op->src[4]->ne[0] == op->ne[1] && op->src[4]->ne[1] == op->ne[2] &&
                   op->src[0]->ne[0] >= op->ne[0] + 1 && (op->src[0]->ne[0] - 1) % op->ne[0] == 0 &&
                   op->src[1]->ne[0] == op->src[2]->ne[0] &&
                   op->src[3]->nb[0] == sizeof(float) && op->src[3]->ne[1] > 0 && op->src[4]->ne[0] % op->src[3]->ne[1] == 0 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]);
        case GGML_OP_SUPER_EXPERT_ROUTE: {
            int32_t mode = 0;
            memcpy(&mode, op->op_params, sizeof(mode));
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op->src[1]) &&
                   ((mode == 0 && op->type == GGML_TYPE_I32 &&
                     op->ne[0] == op->src[0]->ne[0] && op->ne[1] == op->src[0]->ne[1] && op->ne[2] == 1 && op->ne[3] == 1) ||
                    (mode == 1 && op->type == GGML_TYPE_F32 &&
                     op->ne[0] == 1 && op->ne[1] == op->src[0]->ne[0] && op->ne[2] == op->src[0]->ne[1] && op->ne[3] == 1));
        }
        case GGML_OP_NESTQUANT_E8_MUL_MAT: {
            int32_t params[4] = { 0, 0, 0, 0 };
            memcpy(params, op->op_params, sizeof(params));
            const int32_t q = params[0], group_size = params[1], rank = params[2], hadamard_dim = params[3];
            const ggml_tensor * codes  = op->src[0];
            const ggml_tensor * scales = op->src[1];
            const ggml_tensor * x      = op->src[2];
            const ggml_tensor * l1     = op->src[3];
            const ggml_tensor * l2     = op->src[4];
            if (!(codes && scales && x &&
                  (q == 2 || q == 3 || q == 4) &&
                  group_size > 0 && (group_size % 8) == 0 &&
                  rank >= 0 && (hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16) &&
                  op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                  op->ne[0] > 0 && op->ne[2] == 1 && op->ne[3] == 1 &&
                  x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
                  x->ne[0] > 0 && (x->ne[0] % group_size) == 0 &&
                  x->ne[1] == op->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 &&
                  codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16) &&
                  codes->ne[0] == x->ne[0] / 8 && codes->ne[1] == op->ne[0] && codes->ne[2] == 1 && codes->ne[3] == 1 &&
                  scales->type == GGML_TYPE_F16 &&
                  scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
                  ggml_is_contiguous_rows(codes) && ggml_is_contiguous_rows(scales))) {
                return false;
            }
            if (rank == 0) {
                return l1 == nullptr && l2 == nullptr;
            }
            return l1 != nullptr && l2 != nullptr &&
                   l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
                   l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == 1 && l1->ne[3] == 1 &&
                   l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == 1 && l2->ne[3] == 1 &&
                   ggml_is_contiguous_rows(l1) && ggml_is_contiguous_rows(l2);
        }
        case GGML_OP_NESTQUANT_E8_MUL_MAT_ID: {
            int32_t params[4] = { 0, 0, 0, 0 };
            memcpy(params, op->op_params, sizeof(params));
            const int32_t q = params[0], group_size = params[1], rank = params[2], hadamard_dim = params[3];
            const ggml_tensor * codes  = op->src[0];
            const ggml_tensor * scales = op->src[1];
            const ggml_tensor * x      = op->src[2];
            const ggml_tensor * ids    = op->src[3];
            const ggml_tensor * l1     = op->src[4];
            const ggml_tensor * l2     = op->src[5];
            if (!(codes && scales && x && ids &&
                  (q == 2 || q == 3 || q == 4) &&
                  group_size > 0 && (group_size % 8) == 0 &&
                  rank >= 0 && (hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16) &&
                  op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                  op->ne[0] > 0 && op->ne[3] == 1 &&
                  x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
                  x->ne[0] > 0 && (x->ne[0] % group_size) == 0 &&
                  x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 &&
                  ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] &&
                  ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
                  codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16) &&
                  codes->ne[0] == x->ne[0] / 8 && codes->ne[1] == op->ne[0] && codes->ne[2] > 0 && codes->ne[3] == 1 &&
                  scales->type == GGML_TYPE_F16 &&
                  scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == codes->ne[2] && scales->ne[3] == 1 &&
                  ggml_is_contiguous_rows(codes) && ggml_is_contiguous_rows(scales))) {
                return false;
            }
            if (rank == 0) {
                return l1 == nullptr && l2 == nullptr;
            }
            return l1 != nullptr && l2 != nullptr &&
                   l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
                   l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == codes->ne[2] && l1->ne[3] == 1 &&
                   l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == codes->ne[2] && l2->ne[3] == 1 &&
                   ggml_is_contiguous_rows(l1) && ggml_is_contiguous_rows(l2);
        }
        case GGML_OP_FLUTE_LUT_MUL_MAT: {
            int32_t params[3] = { 0, 0, 0 };
            memcpy(params, op->op_params, sizeof(params));
            const int32_t bits = params[0], group_size = params[1], rank = params[2];
            const ggml_tensor * packed  = op->src[0];
            const ggml_tensor * scales  = op->src[1];
            const ggml_tensor * vec_lut = op->src[2];
            const ggml_tensor * x       = op->src[3];
            const ggml_tensor * l1      = op->src[4];
            const ggml_tensor * l2      = op->src[5];
            const int64_t lut_elems = (bits == 2) ? (256 * 4) : (bits == 4) ? (256 * 2) : (bits == 6) ? 64 : (bits == 8) ? 256 : 0;
            if (!(packed && scales && vec_lut && x && lut_elems > 0 &&
                  group_size > 0 && (group_size % 4) == 0 && rank >= 0 &&
                  op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                  op->ne[0] > 0 && op->ne[2] == 1 && op->ne[3] == 1 &&
                  x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
                  x->ne[0] > 0 && (x->ne[0] % group_size) == 0 &&
                  x->ne[1] == op->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 &&
                  packed->type == GGML_TYPE_I8 &&
                  packed->ne[0] == (x->ne[0] * bits) / 8 && packed->ne[1] == op->ne[0] && packed->ne[2] == 1 && packed->ne[3] == 1 &&
                  scales->type == GGML_TYPE_F16 &&
                  scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
                  vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems &&
                  vec_lut->ne[1] == 1 && vec_lut->ne[2] == 1 && vec_lut->ne[3] == 1 &&
                  ggml_is_contiguous_rows(packed) && ggml_is_contiguous_rows(scales) && ggml_is_contiguous(vec_lut))) {
                return false;
            }
            if (rank == 0) {
                return l1 == nullptr && l2 == nullptr;
            }
            return l1 != nullptr && l2 != nullptr &&
                   l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
                   l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == 1 && l1->ne[3] == 1 &&
                   l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == 1 && l2->ne[3] == 1 &&
                   ggml_is_contiguous_rows(l1) && ggml_is_contiguous_rows(l2);
        }
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID: {
            int32_t params[3] = { 0, 0, 0 };
            memcpy(params, op->op_params, sizeof(params));
            const int32_t bits = params[0], group_size = params[1], rank = params[2];
            const ggml_tensor * packed  = op->src[0];
            const ggml_tensor * scales  = op->src[1];
            const ggml_tensor * vec_lut = op->src[2];
            const ggml_tensor * x       = op->src[3];
            const ggml_tensor * ids     = op->src[4];
            const ggml_tensor * l1      = op->src[5];
            const ggml_tensor * l2      = op->src[6];
            const int64_t lut_elems = (bits == 2) ? (256 * 4) : (bits == 4) ? (256 * 2) : (bits == 6) ? 64 : (bits == 8) ? 256 : 0;
            if (!(packed && scales && vec_lut && x && ids && lut_elems > 0 &&
                  group_size > 0 && (group_size % 4) == 0 && rank >= 0 &&
                  op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                  op->ne[0] > 0 && op->ne[3] == 1 &&
                  x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
                  x->ne[0] > 0 && (x->ne[0] % group_size) == 0 &&
                  x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 &&
                  ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] &&
                  ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
                  packed->type == GGML_TYPE_I8 &&
                  packed->ne[0] == (x->ne[0] * bits) / 8 && packed->ne[1] == op->ne[0] && packed->ne[2] > 0 && packed->ne[3] == 1 &&
                  scales->type == GGML_TYPE_F16 &&
                  scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == packed->ne[2] && scales->ne[3] == 1 &&
                  vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems &&
                  vec_lut->ne[1] == 1 && vec_lut->ne[2] == 1 && vec_lut->ne[3] == 1 &&
                  ggml_is_contiguous_rows(packed) && ggml_is_contiguous_rows(scales) && ggml_is_contiguous(vec_lut))) {
                return false;
            }
            if (rank == 0) {
                return l1 == nullptr && l2 == nullptr;
            }
            return l1 != nullptr && l2 != nullptr &&
                   l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
                   l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == packed->ne[2] && l1->ne[3] == 1 &&
                   l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == packed->ne[2] && l2->ne[3] == 1 &&
                   ggml_is_contiguous_rows(l1) && ggml_is_contiguous_rows(l2);
        }
        case GGML_OP_QTIP_MUL_MAT: {
            int32_t params[4] = { 0, 0, 0, 0 };
            memcpy(params, op->op_params, sizeof(params));
            const int32_t d_in = params[0], L = params[1], R = params[2], group_size = params[3];
            const ggml_tensor * packed_bits = op->src[0];
            const ggml_tensor * scales      = op->src[1];
            const ggml_tensor * init_states = op->src[2];
            const ggml_tensor * codebook    = op->src[3];
            const ggml_tensor * x           = op->src[4];
            if (!(packed_bits && scales && init_states && codebook && x &&
                  d_in > 0 && R >= 1 && R <= 8 && L >= R && L <= 12 &&
                  group_size > 0 && (d_in % group_size) == 0)) {
                return false;
            }
            const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
            const int64_t n_groups  = (int64_t) d_in / group_size;
            const int64_t cb_size   = (int64_t) 1 << L;
            return op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                   op->ne[0] > 0 && op->ne[2] == 1 && op->ne[3] == 1 &&
                   packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[1] == op->ne[0] && packed_bits->ne[2] == 1 && packed_bits->ne[3] == 1 &&
                   scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == op->ne[0] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
                   init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == op->ne[0] && init_states->ne[2] == 1 && init_states->ne[3] == 1 &&
                   codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && codebook->ne[1] == 1 && codebook->ne[2] == 1 && codebook->ne[3] == 1 &&
                   x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] == op->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
                   ggml_is_contiguous_rows(packed_bits) && ggml_is_contiguous_rows(scales) && ggml_is_contiguous_rows(init_states) && ggml_is_contiguous(codebook);
        }
        case GGML_OP_QTIP_MUL_MAT_ID: {
            int32_t params[4] = { 0, 0, 0, 0 };
            memcpy(params, op->op_params, sizeof(params));
            const int32_t d_in = params[0], L = params[1], R = params[2], group_size = params[3];
            const ggml_tensor * packed_bits = op->src[0];
            const ggml_tensor * scales      = op->src[1];
            const ggml_tensor * init_states = op->src[2];
            const ggml_tensor * codebook    = op->src[3];
            const ggml_tensor * x           = op->src[4];
            const ggml_tensor * ids         = op->src[5];
            if (!(packed_bits && scales && init_states && codebook && x && ids &&
                  d_in > 0 && R >= 1 && R <= 8 && L >= R && L <= 12 &&
                  group_size > 0 && (d_in % group_size) == 0)) {
                return false;
            }
            const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
            const int64_t n_groups  = (int64_t) d_in / group_size;
            const int64_t cb_size   = (int64_t) 1 << L;
            return op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
                   op->ne[0] > 0 && op->ne[3] == 1 &&
                   packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[1] == op->ne[0] && packed_bits->ne[2] > 0 && packed_bits->ne[3] == 1 &&
                   scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == op->ne[0] && scales->ne[2] == packed_bits->ne[2] && scales->ne[3] == 1 &&
                   init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == op->ne[0] && init_states->ne[2] == packed_bits->ne[2] && init_states->ne[3] == 1 &&
                   codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && codebook->ne[1] == 1 && codebook->ne[2] == 1 && codebook->ne[3] == 1 &&
                   x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
                   ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] && ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
                   ggml_is_contiguous_rows(packed_bits) && ggml_is_contiguous_rows(scales) && ggml_is_contiguous_rows(init_states) && ggml_is_contiguous(codebook);
        }
        case GGML_OP_DYNAEXQ_OVERRIDE_ID: {
            const ggml_tensor * y_floor = op->src[0];
            const ggml_tensor * x       = op->src[1];
            const ggml_tensor * ids     = op->src[2];
            return y_floor && x && ids &&
                   op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) && op->ne[0] > 0 && op->ne[3] == 1 &&
                   y_floor->type == GGML_TYPE_F32 && y_floor->nb[0] == sizeof(float) &&
                   y_floor->ne[0] == op->ne[0] && y_floor->ne[1] == op->ne[1] && y_floor->ne[2] == op->ne[2] && y_floor->ne[3] == 1 &&
                   x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 &&
                   ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                   ids->ne[0] % x->ne[1] == 0;
        }
        case GGML_OP_TOPK_TAIL_KL:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32 && op->src[2]->type == GGML_TYPE_F32;
        case GGML_OP_TOPK_TAIL_KL_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32 && op->src[3]->type == GGML_TYPE_F32;
        case GGML_OP_MUL_MAT_ID_BACK_X:
            return ggml_mul_mat_id_back_x_supported_type(src0->type) && ggml_is_contiguous_rows(src0) && src0->ne[3] == 1 &&
                   src0->ne[0] % ggml_blck_size(src0->type) == 0 &&
                   (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_BF16) &&
                   op->src[2]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 && src1->nb[0] == ggml_type_size(src1->type);
        case GGML_OP_OUT_PROD:
            return (src0->type == GGML_TYPE_F32 ||
                    ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && src0->ne[2] == src1->ne[2] && src0->ne[3] == src1->ne[3])) &&
                src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_BACK:
            // CPU backward kernel requires all F32 inputs (Q, K, V, dO)
            return op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32;
        case GGML_OP_SPARSE_ATTN: {
            // Q must be F32; K/V can be F32, F16, or Q4_0 (dequantized inline).
            const ggml_type kt = op->src[1]->type;
            const bool kv_supported = (kt == GGML_TYPE_F32 || kt == GGML_TYPE_F16 || kt == GGML_TYPE_Q4_0);
            if (!(op->src[0]->type == GGML_TYPE_F32 && kv_supported &&
                  op->src[1]->type == op->src[2]->type)) {
                return false;
            }
            if (kt == GGML_TYPE_Q4_0) {
                if (op->src[0]->ne[0] % 32 != 0) return false;  // QK4_0
                if (op->src[2]->ne[0] % 32 != 0) return false;
            }
            return true;
        }
        case GGML_OP_TUCKER_CONTRACT: {
            if (op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float) || op->ne[3] != 1) {
                return false;
            }
            int32_t op_p[2] = { 0, 0 };
            memcpy(op_p, op->op_params, sizeof(op_p));
            const int32_t mode = op_p[0];
            if (mode == 0) {
                const ggml_tensor * core  = op->src[0];
                const ggml_tensor * z_in  = op->src[1];
                const ggml_tensor * ids   = op->src[2];
                const ggml_tensor * u_e   = op->src[3];
                const ggml_tensor * scale = op->src[4];
                if (!core || !z_in || !ids) return false;
                if (core->buffer && ggml_backend_cpu_is_extra_buffer_type(ggml_backend_buffer_get_type(core->buffer))) return false;
                if (core->type != GGML_TYPE_F16 && core->type != GGML_TYPE_F32 && core->type != GGML_TYPE_Q8_0) return false;
                if (core->type == GGML_TYPE_Q8_0 && (core->ne[0] % QK8_0) != 0) return false;
                if (!ggml_is_contiguous_rows(core)) return false;
                if (z_in->type != GGML_TYPE_F32 || z_in->nb[0] != sizeof(float) || z_in->ne[0] != core->ne[0]) return false;
                if (ids->type != GGML_TYPE_I32 || ids->ne[0] != op->ne[1] || ids->ne[1] != op->ne[2]) return false;
                if (u_e && ((u_e->type != GGML_TYPE_F32 && u_e->type != GGML_TYPE_F16) || !ggml_is_contiguous_rows(u_e) || u_e->ne[0] != core->ne[2])) return false;
                if (scale && ((scale->type != GGML_TYPE_F32 && scale->type != GGML_TYPE_F16) || !ggml_is_contiguous(scale))) return false;
                return op->ne[0] == core->ne[1];
            }
            if (mode == 1) {
                const ggml_tensor * all_c = op->src[0];
                const ggml_tensor * u_e   = op->src[1];
                const ggml_tensor * ids   = op->src[2];
                const ggml_tensor * scale = op->src[3];
                if (!all_c || !u_e || !ids) return false;
                if (all_c->type != GGML_TYPE_F32 || all_c->nb[0] != sizeof(float)) return false;
                if ((u_e->type != GGML_TYPE_F32 && u_e->type != GGML_TYPE_F16) || !ggml_is_contiguous_rows(u_e)) return false;
                if (ids->type != GGML_TYPE_I32 || ids->ne[0] != op->ne[1] || ids->ne[1] != op->ne[2]) return false;
                if (scale && ((scale->type != GGML_TYPE_F32 && scale->type != GGML_TYPE_F16) || !ggml_is_contiguous(scale))) return false;
                return all_c->ne[0] == op->ne[0] * u_e->ne[0];
            }
            return false;
        }
        case GGML_OP_CONV_2D:
            return ggml_is_contiguous(op->src[0]) &&
                   (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_CONV_2D_DW:
            // the kernel is F32, F16 or BF16, the input is read as F32
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_CONV_3D:
            // the kernel is F32 or F16, the input is read as F32
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_IM2COL:
            // the result type picks the kernel, and only the F16 one reads an F16 input
            return (op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) ||
                   (op->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16)) ||
                   (op->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32);
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_SSM_SCAN:
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return ggml_get_op_params_i32(op, 0) == 1 || op->src[3]->ne[0] == 1;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            // a BF16 src1 only with a BF16 src0 and result (no F32 + BF16 kernel yet, e.g. for a residual add)
            return src1->type != GGML_TYPE_BF16 || (src0->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16);
        case GGML_OP_RMS_NORM:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && op->type == src0->type;
        case GGML_OP_SSM_CONV:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && op->type == src0->type &&
                   (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
        case GGML_OP_MOE_SPEC_MASK:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_KV_2KB_ENCODE:
            return op->type == GGML_TYPE_I8 &&
                   op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1] && (op->src[1]->type == GGML_TYPE_I32 || op->src[1]->type == GGML_TYPE_I64) &&
                   op->src[2] && op->src[2]->type == GGML_TYPE_I8;
        case GGML_OP_KV_2KB_ATTN:
            return op->type == GGML_TYPE_F32 &&
                   op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1] && op->src[1]->type == GGML_TYPE_I8 &&
                   op->src[2] && op->src[2]->type == GGML_TYPE_F32 &&
                   op->src[3] && op->src[3]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_PAD:
        case GGML_OP_ROLL:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ADD_REL_POS:
            // the kernels take an F32 src0 only
            return src0->type == GGML_TYPE_F32;
        case GGML_OP_ADD_ID:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32;
        case GGML_OP_SET:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32) && src1->type == src0->type;
        case GGML_OP_COUNT_EQUAL:
            return src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32;
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == src0->type;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16;
        case GGML_OP_POOL_2D_BACK:
            // the gradient is read as F32, the forward input only by MAX (as F32)
            return src0->type == GGML_TYPE_F32 && (src1->type == GGML_TYPE_F32 || ggml_get_op_params_i32(op, 0) == GGML_OP_POOL_AVG);
        case GGML_OP_GET_REL_POS:
            // the result is F16, the values are copied without conversion
            return src0->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        default:
            return true;
    }
}

static bool ggml_backend_cpu_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft) || ggml_backend_cpu_is_extra_buffer_type(buft);
    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_cpu_device_i = {
    /* .get_name             = */ ggml_backend_cpu_device_get_name,
    /* .get_description      = */ ggml_backend_cpu_device_get_description,
    /* .get_memory           = */ ggml_backend_cpu_device_get_memory,
    /* .get_type             = */ ggml_backend_cpu_device_get_type,
    /* .get_props            = */ ggml_backend_cpu_device_get_props,
    /* .init_backend         = */ ggml_backend_cpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_cpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_cpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_cpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_cpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// CPU backend - backend (reg)

static const char * ggml_backend_cpu_reg_get_name(ggml_backend_reg_t reg) {
    return "CPU";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_cpu_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_cpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_cpu_device_context ctx;
    static ggml_backend_device ggml_backend_cpu_device = {
        /* .iface   = */ ggml_backend_cpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ &ctx,
    };

    return &ggml_backend_cpu_device;
}

// This is intended to replace the the ggml_cpu_has_* functions when loading the CPU backend dynamically,
// and additionally to allow other backends to expose their own list of features that applications can query using the same API
static ggml_backend_feature * ggml_backend_cpu_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        ggml_cpu_init();

        std::vector<ggml_backend_feature> features;
        if (ggml_cpu_has_sse3()) {
            features.push_back({ "SSE3", "1" });
        }
        if (ggml_cpu_has_ssse3()) {
            features.push_back({ "SSSE3", "1" });
        }
        if (ggml_cpu_has_avx()) {
            features.push_back({ "AVX", "1" });
        }
        if (ggml_cpu_has_avx_vnni()) {
            features.push_back({ "AVX_VNNI", "1" });
        }
        if (ggml_cpu_has_avx2()) {
            features.push_back({ "AVX2", "1" });
        }
        if (ggml_cpu_has_f16c()) {
            features.push_back({ "F16C", "1" });
        }
        if (ggml_cpu_has_fma()) {
            features.push_back({ "FMA", "1" });
        }
        if (ggml_cpu_has_bmi2()) {
            features.push_back({ "BMI2", "1" });
        }
        if (ggml_cpu_has_avx512()) {
            features.push_back({ "AVX512", "1" });
        }
        if (ggml_cpu_has_avx512_vbmi()) {
            features.push_back({ "AVX512_VBMI", "1" });
        }
        if (ggml_cpu_has_avx512_vnni()) {
            features.push_back({ "AVX512_VNNI", "1" });
        }
        if (ggml_cpu_has_avx512_bf16()) {
            features.push_back({ "AVX512_BF16", "1" });
        }
        if (ggml_cpu_has_amx_int8()) {
            features.push_back({ "AMX_INT8", "1" });
        }
        if (ggml_cpu_has_neon()) {
            features.push_back({ "NEON", "1" });
        }
        if (ggml_cpu_has_arm_fma()) {
            features.push_back({ "ARM_FMA", "1" });
        }
        if (ggml_cpu_has_fp16_va()) {
            features.push_back({ "FP16_VA", "1" });
        }
        if (ggml_cpu_has_matmul_int8()) {
            features.push_back({ "MATMUL_INT8", "1" });
        }
        if (ggml_cpu_has_sve()) {
            features.push_back({ "SVE", "1" });
        }
        if (ggml_cpu_has_dotprod()) {
            features.push_back({ "DOTPROD", "1" });
        }
        if (ggml_cpu_get_sve_cnt() > 0) {
            static std::string sve_cnt = std::to_string(ggml_cpu_get_sve_cnt());
            features.push_back({ "SVE_CNT", sve_cnt.c_str() });
        }
        if (ggml_cpu_has_sme()) {
            features.push_back({ "SME", "1" });
        }
        if (ggml_cpu_has_sme2()) {
            features.push_back({ "SME2", "1" });
        }
        if (ggml_cpu_has_riscv_v()) {
            features.push_back({ "RISCV_V", "1" });
        }
        if (ggml_cpu_get_rvv_vlen() > 0) {
            static std::string rvv_vlen = std::to_string(ggml_cpu_get_rvv_vlen());
            features.push_back({ "RVV_VLEN", rvv_vlen.c_str() });
        }
        if (ggml_cpu_has_vsx()) {
            features.push_back({ "VSX", "1" });
        }
        if (ggml_cpu_has_vxe()) {
            features.push_back({ "VXE", "1" });
        }
        if (ggml_cpu_has_wasm_simd()) {
            features.push_back({ "WASM_SIMD", "1" });
        }
        if (ggml_cpu_has_llamafile()) {
            features.push_back({ "LLAMAFILE", "1" });
        }
    #ifdef GGML_USE_ACCELERATE
        features.push_back({ "ACCELERATE", "1" });
    #endif
    #ifdef GGML_USE_CPU_HBM
        features.push_back({ "CPU_HBM", "1" });
    #endif
    #ifdef GGML_USE_OPENMP
        features.push_back({ "OPENMP", "1" });
    #endif
    #ifdef GGML_USE_CPU_KLEIDIAI
        features.push_back({ "KLEIDIAI", "1" });
    #endif
    #ifdef GGML_USE_CPU_REPACK
        features.push_back({ "REPACK", "1" });
    #endif

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cpu_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_set_n_threads") == 0) {
        ggml_backend_set_n_threads_t fct = ggml_backend_cpu_set_n_threads;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        ggml_backend_dev_get_extra_bufts_t fct = ggml_backend_cpu_device_get_extra_buffers_type;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cpu_get_features;
    }
    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) {
        return (void *)ggml_backend_cpu_set_abort_callback;
    }
    if (strcmp(name, "ggml_backend_cpu_numa_init") == 0) {
        return (void *)ggml_numa_init;
    }
    if (strcmp(name, "ggml_backend_cpu_is_numa") == 0) {
        return (void *)ggml_is_numa;
    }
    if (strcmp(name, "ggml_backend_cpu_set_use_ref") == 0) {
        return (void *)ggml_backend_cpu_set_use_ref;
    }

    // threadpool - TODO:  move to ggml-base
    if (strcmp(name, "ggml_threadpool_new") == 0) {
        return (void *)ggml_threadpool_new;
    }
    if (strcmp(name, "ggml_threadpool_free") == 0) {
        return (void *)ggml_threadpool_free;
    }
    if (strcmp(name, "ggml_threadpool_pause") == 0) {
        return (void *)ggml_threadpool_pause;
    }
    if (strcmp(name, "ggml_backend_cpu_set_threadpool") == 0) {
        return (void *)ggml_backend_cpu_set_threadpool;
    }

    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_cpu_reg_i = {
    /* .get_name         = */ ggml_backend_cpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_cpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_cpu_reg_get_device,
    /* .get_proc_address = */ ggml_backend_cpu_get_proc_address,
};

ggml_backend_reg_t ggml_backend_cpu_reg(void) {
    // init CPU feature detection
    ggml_cpu_init();

    static struct ggml_backend_reg ggml_backend_cpu_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_cpu_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_cpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cpu_reg)
