#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_kiln_init(int device);

GGML_BACKEND_API bool ggml_backend_is_kiln(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_kiln_buffer_type(int device);

GGML_BACKEND_API int ggml_backend_kiln_get_device_count(void);

GGML_BACKEND_API bool ggml_backend_kiln_has_npu(int device);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_kiln_reg(void);

#ifdef  __cplusplus
}
#endif
