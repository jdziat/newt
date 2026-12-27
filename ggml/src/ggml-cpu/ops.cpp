#include "ops.h"

#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "binary-ops.h"
#include "simd-gemm.h"
#include "ggml.h"
#include "unary-ops.h"
#include "vec.h"
#if defined(GGML_USE_LLAMAFILE)
#include "llamafile/sgemm.h"
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

// ggml_compute_forward_dup

static void ggml_compute_forward_dup_same_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
    GGML_ASSERT(src0->type == dst->type);

    const size_t nb0 = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by blocks
    const int nk = ggml_nelements(src0)/ggml_blck_size(src0->type);
    const int dr = (nk + nth - 1) / nth;
    const int k0 = dr * ith;
    const int k1 = MIN(k0 + dr, nk);

    if (k0 < k1) {
        memcpy(
            ((char *)  dst->data + k0*nb0),
            ((char *) src0->data + k0*nb0),
            (k1 - k0) * nb0);
    }
}

template<typename src_t, typename dst_t>
static void ggml_compute_forward_dup_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type) && !ggml_is_quantized(dst->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // case: type & row size equal
    if (src0->type == dst->type &&
        ne00 == ne0 &&
        nb00 == ggml_type_size(src0->type) && nb0 == ggml_type_size(dst->type)) {
        // copy by rows
        const size_t rs = ne00*nb00;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    // case: dst tensor is contiguous
    if (ggml_is_contiguous(dst)) {
        if (nb00 == sizeof(src_t)) {
            if constexpr (std::is_same_v<dst_t, src_t>) {
                // same type
                size_t id = 0;
                const size_t rs = ne00 * nb00;
                char * dst_ptr = (char *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += rs * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, rs);
                            id += rs;
                        }
                        id += rs * (ne01 - ir1);
                    }
                }
            } else {
                // casting between non-quantized types
                size_t id = 0;
                dst_t * dst_ptr = (dst_t *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += ne00 * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                            for (int i00 = 0; i00 < ne00; i00++) {
                                float tmp = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                                dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                                id++;
                            }
                        }
                        id += ne00 * (ne01 - ir1);
                    }
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            size_t id = 0;
            dst_t * dst_ptr = (dst_t *) dst->data;

            for (int i03 = 0; i03 < ne03; i03++) {
                for (int i02 = 0; i02 < ne02; i02++) {
                    id += ne00 * ir0;
                    for (int i01 = ir0; i01 < ir1; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);

                            float tmp = type_conversion_table<src_t>::to_f32(*src0_ptr);
                            dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                            id++;
                        }
                    }
                    id += ne00 * (ne01 - ir1);
                }
            }
        }
        return;
    }

    // dst counters
    int64_t i10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    if constexpr (std::is_same_v<dst_t, src_t>) {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        memcpy(dst_ptr, src0_ptr, sizeof(dst_t));

                        if (++i10 == ne00) {
                            i10 = 0;
                            if (++i11 == ne01) {
                                i11 = 0;
                                if (++i12 == ne02) {
                                    i12 = 0;
                                    if (++i13 == ne03) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }

    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        float tmp = type_conversion_table<src_t>::to_f32(*(const src_t *) src0_ptr);
                        *(dst_t *) dst_ptr = type_conversion_table<dst_t>::from_f32(tmp);

                        if (++i10 == ne0) {
                            i10 = 0;
                            if (++i11 == ne1) {
                                i11 = 0;
                                if (++i12 == ne2) {
                                    i12 = 0;
                                    if (++i13 == ne3) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}


template<typename src_t>
static void ggml_compute_forward_dup_to_q(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (ggml_is_contiguous(dst) &&
            nb00 == sizeof(src_t) &&
            ggml_get_type_traits_cpu(dst->type)->from_float) {
        // casting non-quantized types --> intermediate f32 --> quantized
        ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dst->type)->from_float;
        float * src0_f32 = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

        size_t id = 0;
        size_t rs = nb0 * (ne00 / ggml_blck_size(dst->type));
        char * dst_ptr = (char *) dst->data;

        for (int i03 = 0; i03 < ne03; i03++) {
            for (int i02 = 0; i02 < ne02; i02++) {
                id += rs * ir0;
                for (int i01 = ir0; i01 < ir1; i01++) {
                    const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                    for (int i00 = 0; i00 < ne00; i00++) {
                        src0_f32[i00] = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                    }

                    quantize_row_q(src0_f32, dst_ptr + id, ne00);
                    id += rs;
                }
                id += rs * (ne01 - ir1);
            }
        }
    } else {
        // printf("%s %s\n", ggml_type_name(src0->type), ggml_type_name(dst->type));
        GGML_ABORT("not implemented");
    }
}

// A simplified version of ggml_compute_forward_dup that doesn't do float upcasting, and just plain old memcpy.
static void ggml_compute_forward_dup_bytes(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(src0->type == dst->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        ggml_compute_forward_dup_same_cont(params, dst);
        return;
    }

    const size_t type_size = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (src0->type == dst->type &&
        ggml_are_same_shape(src0, dst) &&
        nb00 == type_size && nb0 == type_size) {
        // copy by rows
        const size_t rs = ggml_row_size(src0->type, ne00);
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    if (ggml_is_contiguous(dst)) {
        char * dst_ptr = (char *) dst->data;
        const size_t rs = ne00 * type_size;
        const int64_t total_rows = ne01 * ne02 * ne03;

        if (nb00 == type_size) {
            // src0 is contiguous on first dimension, parallelize across all (i01, i02, i03) rows
            const int64_t r_dr = (total_rows + nth - 1) / nth;
            const int64_t r_0  = r_dr * ith;
            const int64_t r_1  = MIN(r_0 + r_dr, total_rows);
            for (int64_t row = r_0; row < r_1; ++row) {
                const int64_t i01 = row % ne01;
                const int64_t t23 = row / ne01;
                const int64_t i02 = t23 % ne02;
                const int64_t i03 = t23 / ne02;
                const char * src0_ptr = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                memcpy(dst_ptr + (size_t) row * rs, src0_ptr, rs);
            }
        } else if (type_size == 4 && ggml_blck_size(src0->type) == 1) {
            if (nb01 == 4) {
                // 2D transpose on innermost (i00, i01) dims: 8x8 cache-blocked copy for contiguous loads & stores
                const int64_t n_planes = ne02 * ne03;
                const int64_t n_tiles1 = (ne01 + 7) / 8;
                const int64_t total_strips = n_planes * n_tiles1;
                const int64_t s_dr = (total_strips + nth - 1) / nth;
                const int64_t s_0  = s_dr * ith;
                const int64_t s_1  = MIN(s_0 + s_dr, total_strips);
                for (int64_t st = s_0; st < s_1; ++st) {
                    const int64_t plane = st / n_tiles1;
                    const int64_t i01_0 = (st % n_tiles1) * 8;
                    const int64_t i01_1 = MIN(i01_0 + 8, ne01);
                    const int64_t i02   = plane % ne02;
                    const int64_t i03   = plane / ne02;
                    const char * plane_src = (const char *) src0->data + i02*nb02 + i03*nb03;
                    uint32_t   * plane_dst = (uint32_t *) (dst_ptr + (size_t) plane * (size_t) ne01 * rs);
                    int64_t i00 = 0;
                    if (i01_1 - i01_0 == 8) {
                        for (; i00 + 8 <= ne00; i00 += 8) {
                            uint32_t blk[8][8];
                            for (int a = 0; a < 8; ++a) {
                                memcpy(blk[a], plane_src + (i00 + a) * nb00 + i01_0 * 4, 32);
                            }
                            for (int b = 0; b < 8; ++b) {
                                uint32_t * d = plane_dst + (i01_0 + b) * ne00 + i00;
                                for (int a = 0; a < 8; ++a) {
                                    d[a] = blk[a][b];
                                }
                            }
                        }
                    }
                    for (; i00 < ne00; ++i00) {
                        const char * col_src = plane_src + i00 * nb00 + i01_0 * 4;
                        for (int64_t i01 = i01_0; i01 < i01_1; ++i01) {
                            uint32_t v;
                            memcpy(&v, col_src + (i01 - i01_0) * 4, 4);
                            plane_dst[i01 * ne00 + i00] = v;
                        }
                    }
                }
            } else {
                const int64_t r_dr = (total_rows + nth - 1) / nth;
                const int64_t r_0  = r_dr * ith;
                const int64_t r_1  = MIN(r_0 + r_dr, total_rows);
                for (int64_t row = r_0; row < r_1; ++row) {
                    const int64_t i01 = row % ne01;
                    const int64_t t23 = row / ne01;
                    const int64_t i02 = t23 % ne02;
                    const int64_t i03 = t23 / ne02;
                    const char * s_row = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                    uint32_t   * d_row = (uint32_t *) (dst_ptr + (size_t) row * rs);
                    for (int64_t i00 = 0; i00 < ne00; ++i00) {
                        uint32_t v;
                        memcpy(&v, s_row + i00*nb00, 4);
                        d_row[i00] = v;
                    }
                }
            }
        } else {
            size_t id = 0;
            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            const char * src0_ptr = (char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, type_size);

                            id += type_size;
                        }
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        }

        return;
    }

    // dst counters
    int64_t k10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    // number of blocks in a row
    const int64_t nk00 = ne00 / ggml_blck_size(src0->type);
    const int64_t nk0  = ne0  / ggml_blck_size(dst->type);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            k10 += nk00 * ir0;
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
            for (int64_t i01 = ir0; i01 < ir1; i01++) {
                for (int64_t k00 = 0; k00 < nk00; k00++) {
                    const char * src0_ptr = ((char *) src0->data + k00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                          char * dst_ptr  = ((char *)  dst->data + k10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                    memcpy(dst_ptr, src0_ptr, type_size);

                    if (++k10 == nk0) {
                        k10 = 0;
                        if (++i11 == ne1) {
                            i11 = 0;
                            if (++i12 == ne2) {
                                i12 = 0;
                                if (++i13 == ne3) {
                                    i13 = 0;
                                }
                            }
                        }
                    }
                }
            }
            k10 += nk00 * (ne01 - ir1);
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_dup_from_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    size_t qk = ggml_blck_size(type);
    const int64_t nr = ggml_nelements(src1) / qk;

    // destination must be contiguous in the first dimension
    GGML_ASSERT(nb10 == ggml_type_size(dst->type));
    // must either have first dimension large enough to hold a row, or fully contiguous
    GGML_ASSERT((ne10 % qk) == 0 || ggml_is_contiguous(dst));

    const int ith = params->ith;
    const int nth = params->nth;

    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {

        uint32_t i = ir * qk;

        const int64_t i03 = i/(ne00 * ne01 * ne02);
        const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
        const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
        const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
        const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

        const int64_t i13 = i/(ne10 * ne11 * ne12);
        const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
        const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
        const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
        const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

        dequantize_row_q(
                (const void *) ((char *) src0->data + x_offset),
                     (float *) ((char *)  dst->data + dst_offset), qk);
    }
}

// Dequantize to BF16: dequant each block to a temp f32 buffer, then convert to bf16
static void ggml_compute_forward_dup_from_q_to_bf16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    size_t qk = ggml_blck_size(type);
    const int64_t nr = ggml_nelements(src1) / qk;

    GGML_ASSERT(nb10 == ggml_type_size(dst->type));
    GGML_ASSERT((ne10 % qk) == 0 || ggml_is_contiguous(dst));

    const int ith = params->ith;
    const int nth = params->nth;

    const int dr = (nr + nth - 1)/nth;

    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float tmp[256]; // QK_K max is 256

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        uint32_t i = ir * qk;

        const int64_t i03 = i/(ne00 * ne01 * ne02);
        const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
        const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
        const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
        const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

        const int64_t i13 = i/(ne10 * ne11 * ne12);
        const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
        const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
        const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
        const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

        // Dequantize to f32 temp buffer
        dequantize_row_q(
                (const void *) ((char *) src0->data + x_offset), tmp, qk);

        // Convert f32 -> bf16
        ggml_bf16_t * dst_bf16 = (ggml_bf16_t *) ((char *) dst->data + dst_offset);
        for (size_t j = 0; j < qk; ++j) {
            dst_bf16[j] = GGML_FP32_TO_BF16(tmp[j]);
        }
    }
}

template<typename src_t, typename dst_t>
static void ggml_compute_forward_dup_int(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        const int64_t ne = ggml_nelements(src0);
        const int64_t dr = (ne + nth - 1) / nth;
        const int64_t i0 = dr * ith;
        const int64_t i1 = MIN(i0 + dr, ne);
        const src_t * sptr = (const src_t *) src0->data;
        dst_t * dptr = (dst_t *) dst->data;
        for (int64_t i = i0; i < i1; ++i) {
            dptr[i] = static_cast<dst_t>(sptr[i]);
        }
        return;
    }

    if (ith != 0) {
        return;
    }
    int64_t id = 0;
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const src_t val = *(const src_t *) ((const char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                    const int64_t i3 = id / (ne2*ne1*ne0);
                    const int64_t i2 = (id - i3*ne2*ne1*ne0) / (ne1*ne0);
                    const int64_t i1 = (id - i3*ne2*ne1*ne0 - i2*ne1*ne0) / ne0;
                    const int64_t i0 = id - i3*ne2*ne1*ne0 - i2*ne1*ne0 - i1*ne0;
                    *(dst_t *) ((char *) dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3) = static_cast<dst_t>(val);
                    ++id;
                }
            }
        }
    }
}

void ggml_compute_forward_dup(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (src0->type == dst->type) {
        ggml_compute_forward_dup_bytes(params, dst);
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_fp16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_bf16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<float, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<float, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<float, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<float, ggml_fp8_e4m3_t>(params, dst);
                else if (dst->type == GGML_TYPE_I32)     ggml_compute_forward_dup_flt<float, int32_t    >(params, dst);
                else ggml_compute_forward_dup_to_q<float>(params, dst);
            } break;
        case GGML_TYPE_F8_E4M3:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, float      >(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        case GGML_TYPE_I32:
            {
                if (dst->type == GGML_TYPE_F32) ggml_compute_forward_dup_flt<int32_t, float>(params, dst);
                else if (dst->type == GGML_TYPE_I64) ggml_compute_forward_dup_int<int32_t, int64_t>(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        case GGML_TYPE_I64:
            {
                if (dst->type == GGML_TYPE_I32) ggml_compute_forward_dup_int<int64_t, int32_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32) ggml_compute_forward_dup_int<int64_t, float>(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        default:
            {
                if (ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_F32) {
                    ggml_compute_forward_dup_from_q(params, dst);
                    break;
                }
                if (ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_BF16) {
                    ggml_compute_forward_dup_from_q_to_bf16(params, dst);
                    break;
                }
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add

static void ggml_compute_forward_add_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst));

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    const ggml_type dtype = dst->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dtype)->from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ne00 % ggml_blck_size(type) == 0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i03 = ir/(ne02*ne01);
        const int i02 = (ir - i03*ne02*ne01)/ne01;
        const int i01 = (ir - i03*ne02*ne01 - i02*ne01);

        // src1 and dst are same shape as src0 => same indices
        const int i13 = i03;
        const int i12 = i02;
        const int i11 = i01;

        const int i3 = i03;
        const int i2 = i02;
        const int i1 = i01;

        void  * src0_row = (void *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
        float * src1_row = (float *)((char *) src1->data + (i11*nb11 + i12*nb12 + i13*nb13));
        void  * dst_row  = (void *) ((char *)  dst->data + ( i1*nb1  +  i2*nb2  +  i3*nb3));

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne00);
        // add src1
        ggml_vec_acc_f32(ne00, wdata, src1_row);
        // quantize row to dst
        if (quantize_row_q != NULL) {
            quantize_row_q(wdata, dst_row, ne00);
        } else {
            memcpy(dst_row, wdata, ne0*nb0);
        }
    }
}

void ggml_compute_forward_add(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_add_non_quantized(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_OSCAR2:
        case GGML_TYPE_TQ2_QJL:
        case GGML_TYPE_TQ3_QJL:
            {
                ggml_compute_forward_add_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_id

static void ggml_compute_forward_add_id_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_I32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_TERNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        // src1 indices
        const int i11 = *(int32_t *) ((char *) src2->data + i1*nb20 + i2*nb21);

        GGML_ASSERT(i11 == -1 || (i11 >= 0 && i11 < ne11));

        float       * dst_row  = (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        const float * src0_row = (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);

        if (i11 == -1) {
            memcpy(dst_row, src0_row, ne0*sizeof(float));
            continue;
        }

        ggml_vec_add_f32(ne0, dst_row, src0_row, (float *) ((char *) src1->data + i11*nb11));
    }
}

void ggml_compute_forward_add_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_id_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_add_id: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_add1

static void ggml_compute_forward_add1_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

#ifdef GGML_USE_ACCELERATE
        GGML_UNUSED(ggml_vec_add1_f32);

        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01), 1,
                (float *) ((char *) src1->data), 0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ), 1,
                ne0);
#else
        ggml_vec_add1_f32(ne0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01),
               *(float *) src1->data);
#endif
    }
}

static void ggml_compute_forward_add1_f16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_f16_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_CPU_FP16_TO_FP32(*(ggml_fp16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(type)->from_float;

    // we don't support permuted src0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        void  * src0_row = (void *) ((char *) src0->data + (i1*nb01 + i2*nb02 + i3*nb03));
        void  * dst_row  = (void *) ((char *)  dst->data + (i1*nb1  + i2*nb2  + i3*nb0 ));

        assert(ne0 % 32 == 0);

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne0);
        // add src1
        ggml_vec_acc1_f32(ne0, wdata, v);
        // quantize row to dst
        quantize_row_q(wdata, dst_row, ne0);
    }
}

static void ggml_compute_forward_add1_bf16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_bf16_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_BF16_TO_FP32(*(ggml_bf16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

void ggml_compute_forward_add1(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add1_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_F16) {
                    ggml_compute_forward_add1_f16_f16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_f16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_BF16) {
                    ggml_compute_forward_add1_bf16_bf16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_bf16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_OSCAR2:
        case GGML_TYPE_TQ2_QJL:
        case GGML_TYPE_TQ3_QJL:
            {
                ggml_compute_forward_add1_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_acc

static void ggml_compute_forward_acc_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during acc
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during acc
    const size_t nb0 = ggml_element_size(src0);

    const size_t nb00 = nb0;
    const size_t nb01 = nb1;
    const size_t nb02 = nb2;
    const size_t nb03 = nb3;

    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb0  + (ne11 == 0 ? 0 : ne11-1)*nb1  + (ne12 == 0 ? 0 : ne12-1)*nb2  + (ne13 == 0 ? 0 : ne13-1)*nb3  < ggml_nbytes(dst));
    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb00 + (ne11 == 0 ? 0 : ne11-1)*nb01 + (ne12 == 0 ? 0 : ne12-1)*nb02 + (ne13 == 0 ? 0 : ne13-1)*nb03 < ggml_nbytes(src0));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

#ifdef GGML_USE_ACCELERATE
        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset), 1,
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11), 1,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1  + offset), 1, nc);
#else
        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
#endif
    }
}

void ggml_compute_forward_acc(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_acc_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum

static void ggml_compute_forward_sum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    ggml_float sum = 0;

    if (nb00 == sizeof(float)) {
        ggml_float row_sum = 0;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    ggml_vec_sum_f32_ggf(ne00,
                            &row_sum,
                            (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));
                    sum += row_sum;
                }
            }
        }
    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const char * row = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += (ggml_float) *(const float *) (row + i00*nb00);
                    }
                }
            }
        }
    }

    ((float *) dst->data)[0] = sum;
}

static void ggml_compute_forward_sum_f16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_fp16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f16_ggf(ne00,
                    &row_sum,
                    (ggml_fp16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_fp16_t *) dst->data)[0] = GGML_CPU_FP32_TO_FP16(sum);
}

static void ggml_compute_forward_sum_bf16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_bf16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_bf16_ggf(ne00,
                    &row_sum,
                    (ggml_bf16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_bf16_t *) dst->data)[0] = GGML_FP32_TO_BF16(sum);
}

void ggml_compute_forward_sum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sum_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_sum_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cumsum

static void ggml_compute_forward_cumsum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float * src_row = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float * dst_row = (float *) ((char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

        ggml_vec_cumsum_f32(ne00, dst_row, src_row);
    }
}

void ggml_compute_forward_cumsum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cumsum_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum_rows

static void ggml_compute_forward_sum_rows_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == 1);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    for (int64_t i3 = 0; i3 < ne03; i3++) {
        for (int64_t i2 = 0; i2 < ne02; i2++) {
            for (int64_t i1 = 0; i1 < ne01; i1++) {
                float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
                float * dst_row = (float *) ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
                float row_sum = 0;
                ggml_vec_sum_f32(ne00, &row_sum, src_row);
                dst_row[0] = row_sum;
            }
        }
    }
}

void ggml_compute_forward_sum_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_mean

static void ggml_compute_forward_mean_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    assert(ne0 == 1);
    assert(ne1 == ne01);
    assert(ne2 == ne02);
    assert(ne3 == ne03);

    GGML_UNUSED(ne0);
    GGML_UNUSED(ne1);
    GGML_UNUSED(ne2);
    GGML_UNUSED(ne3);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f32(ne00,
                        (float *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));

                *(float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3) /= (float) ne00;
            }
        }
    }
}

void ggml_compute_forward_mean(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_mean_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argmax

static void ggml_compute_forward_argmax_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));
    assert(dst->nb[0] == sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    const size_t nb01 = src0->nb[1];
    const size_t nb0 = dst->nb[0];

    for (int64_t i1 = 0; i1 < ne01; i1++) {
        float * src = (float *) ((char *) src0->data + i1*nb01);
        int32_t * dst_ = (int32_t *) ((char *)  dst->data + i1*nb0);
        int v = 0;
        ggml_vec_argmax_f32(ne00, &v, src);
        dst_[0] = v;
    }
}

void ggml_compute_forward_argmax(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argmax_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_count_equal

static void ggml_compute_forward_count_equal_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);

    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t * sums = (int64_t *) params->wdata;
    int64_t sum_thread = 0;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 =  ir                        / (ne02*ne01);
        const int64_t i02 = (ir - i03*ne03)            /       ne01;
        const int64_t i01 =  ir - i03*ne03 - i02*ne02;

        const char * data0 = (const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01;
        const char * data1 = (const char *) src1->data + i03*nb13 + i02*nb12 + i01*nb11;

        for (int64_t i00 = 0; i00 < ne00; ++i00) {
            const int32_t val0 = *((const int32_t *) (data0 + i00*nb00));
            const int32_t val1 = *((const int32_t *) (data1 + i00*nb10));

            sum_thread += val0 == val1;
        }
    }
    if (ith != 0) {
        sums[ith] = sum_thread;
    }
    ggml_barrier(params->threadpool);

    if (ith != 0) {
        return;
    }

    for (int ith_other = 1; ith_other < nth; ++ith_other) {
        sum_thread += sums[ith_other];
    }
    *((int64_t *) dst->data) = sum_thread;
}

void ggml_compute_forward_count_equal(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_count_equal_i32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat

static void ggml_compute_forward_repeat_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_vec_cpy_f32(ne00,
                                        (float *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0),
                                        (float *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01));
                            }
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_repeat_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_fp16_t * y = (ggml_fp16_t *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0);
                                ggml_fp16_t * x = (ggml_fp16_t *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01);
                                // ggml_vec_cpy_f16(ne00, y, x)
                                for (int i = 0; i < ne00; ++i) {
                                    y[i]  = x[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            {
                ggml_compute_forward_repeat_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_repeat_f32(params, dst);
            } break;
        // TODO: templateify the implementation and support for I64
        //       ref https://github.com/ggml-org/llama.cpp/pull/14274#discussion_r2169492225
        //case GGML_TYPE_I64:
        //    {
        //        ggml_compute_forward_repeat_i64(params, dst);
        //    } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat_back

static void ggml_compute_forward_repeat_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(dst, src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne00/ne0);
    const int nr1 = (int)(ne01/ne1);
    const int nr2 = (int)(ne02/ne2);
    const int nr3 = (int)(ne03/ne3);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    if (ggml_is_contiguous(dst)) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    } else {
        for         (int k3 = 0; k3 < ne3; k3++) {
            for     (int k2 = 0; k2 < ne2; k2++) {
                for (int k1 = 0; k1 < ne1; k1++) {
                    ggml_vec_set_f32(ne0,
                        (float *) ((char *) dst->data + k1*nb1 + k2*nb2 + k3*nb3),
                        0);
                }
            }
        }
    }

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3; i3++) {
        for                     (int k3 = 0; k3 < ne3; k3++) {
            for                 (int i2 = 0; i2 < nr2; i2++) {
                for             (int k2 = 0; k2 < ne2; k2++) {
                    for         (int i1 = 0; i1 < nr1; i1++) {
                        for     (int k1 = 0; k1 < ne1; k1++) {
                            for (int i0 = 0; i0 < nr0; i0++) {
                                ggml_vec_acc_f32(ne0,
                                        (float *) ((char *)  dst->data + (         k3)*nb3  + (         k2)*nb2  + (         k1)*nb1),
                                        (float *) ((char *) src0->data + (i3*ne3 + k3)*nb03 + (i2*ne2 + k2)*nb02 + (i1*ne1 + k1)*nb01 + (i0*ne0)*nb00));
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_repeat_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_concat

// rows of dst copied together, so that a strided source is read along neighboring rows
static constexpr int64_t GGML_CONCAT_TILE = 32;

// copy n_rows rows of n elements of es bytes from a source with element stride nb0, element by element
template <size_t es>
static void ggml_concat_copy_strided(char * y, size_t nby, const char * x, size_t nbx, size_t nb0, int64_t n, int64_t n_rows) {
    for (int64_t i0 = 0; i0 < n; i0++) {
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby + i0*es, x + r*nbx + i0*nb0, es);
        }
    }
}

// copy n_rows rows of n elements of src into dst, rows are nbx bytes apart in src and nby bytes apart in dst
static void ggml_concat_copy_rows(char * y, size_t nby, const ggml_tensor * src, const char * x, size_t nbx, int64_t n, int64_t n_rows) {
    const size_t es = ggml_type_size(src->type);

    if (src->nb[0] == es) {
        const size_t row_size = ggml_row_size(src->type, n);
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby, x + r*nbx, row_size);
        }
        return;
    }

    switch (es) {
        case 1: ggml_concat_copy_strided<1>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 2: ggml_concat_copy_strided<2>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 4: ggml_concat_copy_strided<4>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 8: ggml_concat_copy_strided<8>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        default: GGML_ABORT("unsupported element size");
    }
}

// each dst row comes from src0 or src1, or for dim 0 from the row of src0 followed by the row of src1
void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(!ggml_is_quantized(dst->type) || (nb00 == nb0 && nb10 == nb0));
    GGML_ASSERT(dim != 0 || (ne00 % ggml_blck_size(dst->type) == 0 && ne10 % ggml_blck_size(dst->type) == 0));

    const size_t y1 = dim == 0 ? ggml_row_size(dst->type, ne00) : 0;

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + params->nth - 1)/params->nth;

    const int64_t ir0 = dr*params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ) {
        int64_t i[4] = { 0, ir % ne1, (ir/ne1) % ne2, ir/(ne1*ne2) };

        // a tile of consecutive rows sharing i2, i3 and their source
        int64_t nt = MIN(MIN(ir1 - ir, ne1 - i[1]), GGML_CONCAT_TILE);
        if (dim == 1 && i[1] < ne01) {
            nt = MIN(nt, ne01 - i[1]);
        }

        char * y = (char *) dst->data + i[1]*nb1 + i[2]*nb2 + i[3]*nb3;

        if (dim == 0 || i[dim] < src0->ne[dim]) {
            ggml_concat_copy_rows(y, nb1, src0, (const char *) src0->data + i[1]*nb01 + i[2]*nb02 + i[3]*nb03, nb01, ne00, nt);
        }

        if (dim == 0 || i[dim] >= src0->ne[dim]) {
            i[dim] -= src0->ne[dim]; // i[0] does not address rows
            ggml_concat_copy_rows(y + y1, nb1, src1, (const char *) src1->data + i[1]*nb11 + i[2]*nb12 + i[3]*nb13, nb11, ne10, nt);
        }

        ir += nt;
    }
}

// row loop shared by the BF16 unary ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_unary_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        vec_op(nc,
                (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
    }
}

// ggml_compute_forward_gelu

static void ggml_compute_forward_gelu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_bf16>(params, dst);
}

static void ggml_compute_forward_gelu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_fill

static void ggml_compute_forward_fill_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        float * dst_ptr  = (float *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f32(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_f16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_fp16_t c = GGML_CPU_FP32_TO_FP16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f16(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_bf16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_bf16_t c = GGML_FP32_TO_BF16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_bf16(ne0, dst_ptr, c);
    }
}

void ggml_compute_forward_fill(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fill_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fill_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_fill_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_fill: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_sleep

void ggml_compute_forward_sleep(const ggml_compute_params * params, ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }

    // same clock as ggml_time_us() callers; on macOS steady_clock is CLOCK_MONOTONIC_RAW, which can run faster
    const int64_t t_end = ggml_time_us() + ggml_get_op_params_i32(dst, 0);

    while (ggml_time_us() < t_end) {}
}

// ggml_compute_tri

template <typename T>
static void ggml_compute_forward_tri_t(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    const auto [ir0, ir1] = get_thread_range(params, src0);

    bool (*bipred)(int, int);

    switch (ttype) {
        case GGML_TRI_TYPE_LOWER:      bipred = [](int i, int r) { return i <  r; }; break;
        case GGML_TRI_TYPE_LOWER_DIAG: bipred = [](int i, int r) { return i <= r; }; break;
        case GGML_TRI_TYPE_UPPER:      bipred = [](int i, int r) { return i >  r; }; break;
        case GGML_TRI_TYPE_UPPER_DIAG: bipred = [](int i, int r) { return i >= r; }; break;
        default: GGML_ABORT("invalid tri type");
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const T * src_ptr = (const T *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
              T * dst_ptr = (      T *) ((      char *) dst->data  + i03*nb3  + i02*nb2  + i01*nb1);

        for (int i0 = 0; i0 < ne0; ++i0) {
            dst_ptr[i0] = bipred(i0, i01) ? src_ptr[i0] : T(0);
        }
    }
}

void ggml_compute_forward_tri(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_tri_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_tri_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_erf

static void ggml_compute_forward_gelu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_quick

static void ggml_compute_forward_gelu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu

static void ggml_compute_forward_silu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_silu_bf16>(params, dst);
}

static void ggml_compute_forward_silu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_silu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}
// ggml_compute_forward_leaky_relu

static void ggml_compute_forward_leaky_relu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(float));
    assert(src0->nb[0] == sizeof(float));

    for (int i = 0; i < n; i++) {
        ggml_vec_leaky_relu_f32(nc,
                (float *) ((char *) dst->data  + i*( dst->nb[1])),
                (float *) ((char *) src0->data + i*(src0->nb[1])), negative_slope);
    }
}

template <typename T>
static void ggml_compute_forward_leaky_relu_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(T));
    assert(src0->nb[0] == sizeof(T));

    for (int i = 0; i < n; i++) {
        T       * y = (T *)       ((char *)       dst->data  + i*( dst->nb[1]));
        const T * x = (const T *) ((const char *) src0->data + i*(src0->nb[1]));
        for (int k = 0; k < nc; k++) {
            const float v = type_conversion_table<T>::to_f32(x[k]);
            y[k] = type_conversion_table<T>::from_f32(((v > 0.f) ? v : 0.f) + negative_slope * ((v < 0.0f) ? v : 0.f));
        }
    }
}

void ggml_compute_forward_leaky_relu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_leaky_relu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu_back

static void ggml_compute_forward_silu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_silu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_back

static void ggml_compute_forward_gelu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_gelu_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif
    }
}

static void ggml_compute_forward_gelu_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_gelu_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

    #ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
    #endif
    }
}

void ggml_compute_forward_gelu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sigmoid_back

static void ggml_compute_forward_sigmoid_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_sigmoid_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_sigmoid_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sigmoid_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sigmoid_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_reglu

// row loop shared by the BF16 GLU ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_glu_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        const ggml_bf16_t * src0_p = (const ggml_bf16_t *) (src0_d + i1*src0_o);
        const ggml_bf16_t * src1_p = (const ggml_bf16_t *) (src1_d + i1*src1_o);
        ggml_bf16_t       * dst_p  = (ggml_bf16_t *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        vec_op(nc, dst_p, src0_p, src1_p);
    }
}

static void ggml_compute_forward_reglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_reglu_bf16>(params, dst);
}

static void ggml_compute_forward_reglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_reglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_reglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_reglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu

static void ggml_compute_forward_geglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_bf16>(params, dst);
}

static void ggml_compute_forward_geglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu

static void ggml_compute_forward_swiglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_swiglu_bf16>(params, dst);
}

static void ggml_compute_forward_swiglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_oai

static void ggml_compute_forward_swiglu_oai_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(src0_p[k], limit);
            const float y = std::clamp(src1_p[k], -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = out_glu * (y + 1.f);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_oai_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1*src0_o);
        T * src1_p = (T *) (src1_d + i1*src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float y = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = type_conversion_table<T>::from_f32(out_glu * (y + 1.f));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_oai(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_oai_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_limit: silu(min(x, limit)) * clamp(y, -limit, limit) (GLM-5.3 clamped SwiGLU)

static void ggml_compute_forward_swiglu_clamp(const ggml_compute_params * params, ggml_tensor * dst);

static void ggml_compute_forward_swiglu_limit(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_swiglu_clamp(params, dst);
}

// ggml_compute_forward_swiglu_clamp

static void ggml_compute_forward_swiglu_clamp_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1 * src0_o);
        float * src1_p = (float *) (src1_d + i1 * src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(src0_p[k], limit);
            const float up   = std::clamp(src1_p[k], -limit, limit);
            dst_p[k]         = gate / (1.f + expf(-gate)) * up;
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_clamp_half(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1 * src0_o);
        T * src1_p = (T *) (src1_d + i1 * src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float up   = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            dst_p[k]         = type_conversion_table<T>::from_f32(gate / (1.f + expf(-gate)) * up);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_clamp(const ggml_compute_params * params, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_compute_forward_swiglu_clamp_f32(params, dst);
            break;
        case GGML_TYPE_F16:
            ggml_compute_forward_swiglu_clamp_half<ggml_fp16_t>(params, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_compute_forward_swiglu_clamp_half<ggml_bf16_t>(params, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_geglu_erf

static void ggml_compute_forward_geglu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu_quick

static void ggml_compute_forward_geglu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_norm

static void ggml_compute_forward_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    const float * xf = (const float *) x;

                    float sum = 0.0;
                    ggml_vec_sum_f32(ne00, &sum, xf);
                    float mean = sum/ne00;

                    float * yf = (float *) y;
                    float variance = 0;

#ifdef GGML_USE_ACCELERATE
                    mean = -mean;
                    vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                    vDSP_measqv(yf, 1, &variance, ne00);
#else
                    variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif //GGML_USE_ACCELERATE

                    const float scale = 1.0f/sqrtf(variance + eps);
                    ggml_vec_scale_f32(ne00, yf, scale);
                } else {
                    float sum = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += *(const float *) (x + i00*nb00);
                    }
                    const float mean = sum/ne00;

                    float variance = 0.0f;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float v = *(const float *) (x + i00*nb00) - mean;
                        *(float *) (y + i00*nb0) = v;
                        variance += v * v;
                    }
                    variance /= ne00;

                    const float scale = 1.0f/sqrtf(variance + eps);
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        *(float *) (y + i00*nb0) *= scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_norm_back

static void ggml_compute_forward_norm_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // dy (incoming gradient)
    const ggml_tensor * src1 = dst->src[1]; // x  (original input to norm)

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    // LayerNorm backward pass:
    // Forward: y = (x - mean(x)) / sqrt(var(x) + eps)
    //
    // Given incoming gradient dy, compute dx:
    //   x_centered = x - mean(x)
    //   var = mean(x_centered^2)
    //   std = sqrt(var + eps)
    //   N = ne00 (number of elements in norm dimension)
    //
    //   dy_sum = sum(dy)
    //   dy_xc_sum = sum(dy * x_centered)
    //
    //   dx = (1/std) * (dy - dy_sum/N - x_centered * dy_xc_sum / (N * std^2))

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dy = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                // Compute mean of x
                ggml_float sum_x = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_x += (ggml_float)x[i00];
                }
                const float mean = (float)(sum_x / ne00);

                // Compute variance, dy_sum, dy_xc_sum in a single pass
                ggml_float sum_xc2   = 0.0;
                ggml_float dy_sum    = 0.0;
                ggml_float dy_xc_sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    float xc = x[i00] - mean;
                    sum_xc2   += (ggml_float)(xc * xc);
                    dy_sum    += (ggml_float)dy[i00];
                    dy_xc_sum += (ggml_float)(dy[i00] * xc);
                }
                const float var = (float)(sum_xc2 / ne00);
                const float std = sqrtf(var + eps);
                const float rstd = 1.0f / std;

                // dx = (1/std) * (dy - dy_sum/N - x_centered * dy_xc_sum / (N * std^2))
                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                const float dy_mean    = (float)(dy_sum / ne00);
                const float dy_xc_coef = (float)(dy_xc_sum / (ne00 * (ggml_float)(std * std)));

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    float xc = x[i00] - mean;
                    dx[i00] = rstd * (dy[i00] - dy_mean - xc * dy_xc_coef);
                }
            }
        }
    }
}

void ggml_compute_forward_norm_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_rms_norm

// fusion kinds that can be combined with the rms_norm computation in a single pass.
// extend this enum when adding new fused variants (e.g. FUSE_ADD, FUSE_MUL_ADD, ...).
enum ggml_rms_norm_fuse_op {
    GGML_RMS_NORM_FUSE_OP_NONE,
    GGML_RMS_NORM_FUSE_OP_MUL,
};

template <ggml_rms_norm_fuse_op FUSE_OP>
static void ggml_compute_forward_rms_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_fused = nullptr) {

    const ggml_tensor * src0 = dst_rms_norm->src[0];
    const ggml_tensor * src1 = nullptr;
    ggml_tensor       * dst  = dst_rms_norm;

    if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
        src1 = (dst_fused->src[0] == dst_rms_norm) ? dst_fused->src[1] : dst_fused->src[0];
        dst  = dst_fused;
    }

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const float * x = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                ggml_float sum = 0.0;
                // worth switching to explicit SIMD?
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum += (ggml_float)(x[i00] * x[i00]);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                    const int64_t i11 = i01 % ne11;
                    const int64_t i12 = i02 % ne12;
                    const int64_t i13 = i03 % ne13;
                    const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        y[i00] = x[i00] * scale * w[i00];
                    }
                } else {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

static void ggml_compute_forward_rms_norm_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_bf16_t));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const ggml_bf16_t * x = (ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                ggml_bf16_t       * y = (ggml_bf16_t *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float v = GGML_BF16_TO_FP32(x[i00]);
                    sum += (ggml_float)(v*v);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    y[i00] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(x[i00])*scale);
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_NONE>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rms_norm_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Fused RMS_NORM + MUL: computes dst = rms_norm(src0) * src1 in a single pass.
// This avoids materializing the intermediate rms_norm result in memory.
void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_rms_norm_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients from forward pass output
    const ggml_tensor * src1 = dst->src[1]; // src1 from forward pass

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                // src1 is same shape as src0 => same indices
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dz = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                ggml_float sum_xx  = 0.0;
                ggml_float sum_xdz = 0.0;

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_xx  += (ggml_float)(x[i00] * x[i00]);
                    sum_xdz += (ggml_float)(x[i00] * dz[i00]);
                }

                //const float mean     = (float)(sum_xx)/ne00;
                const float mean_eps = (float)(sum_xx)/ne00 + eps;
                const float sum_eps  = (float)(sum_xx) + eps*ne00;
                //const float mean_xdz = (float)(sum_xdz)/ne00;
                // we could cache rms from forward pass to improve performance.
                // to do this implement ggml_rms and compose ggml_rms_norm using ggml_rms.
                //const float rms      = sqrtf(mean_eps);
                const float rrms     = 1.0f / sqrtf(mean_eps);
                //const float scale    = -rrms/(ne00 * mean_eps); // -1/(n*rms**3)

                {
                    // z = rms_norm(x)
                    //
                    // rms_norm(src1) =
                    //     scale(
                    //         src1,
                    //         div(
                    //             1,
                    //             sqrt(
                    //                 add(
                    //                     scale(
                    //                         sum(
                    //                             sqr(
                    //                                 src1)),
                    //                         (1.0/N)),
                    //                     eps))));

                    // postorder:
                    // ## op    args         grad
                    // 00 param src1         grad[#00]
                    // 01 const 1
                    // 02 sqr   (#00)        grad[#02]
                    // 03 sum   (#02)        grad[#03]
                    // 04 const 1/N
                    // 05 scale (#03, #04)   grad[#05]
                    // 06 const eps
                    // 07 add   (#05, #06)   grad[#07]
                    // 08 sqrt  (#07)        grad[#08]
                    // 09 div   (#01,#08)    grad[#09]
                    // 10 scale (#00,#09)    grad[#10]
                    //
                    // backward pass, given grad[#10]
                    // #10: scale
                    // grad[#00] += scale(grad[#10],#09)
                    // grad[#09] += sum(mul(grad[#10],#00))
                    // #09: div
                    // grad[#08] += neg(mul(grad[#09], div(#09,#08)))
                    // #08: sqrt
                    // grad[#07] += mul(grad[#08], div(0.5, #08))
                    // #07: add
                    // grad[#05] += grad[#07]
                    // #05: scale
                    // grad[#03] += scale(grad[#05],#04)
                    // #03: sum
                    // grad[#02] += repeat(grad[#03], #02)
                    // #02:
                    // grad[#00] += scale(mul(#00, grad[#02]), 2.0)
                    //
                    // substitute and simplify:
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#02] = repeat(grad[#03], #02)
                    // grad[#02] = repeat(scale(grad[#05],#04), #02)
                    // grad[#02] = repeat(scale(grad[#07],#04), #02)
                    // grad[#02] = repeat(scale(mul(grad[#08], div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(grad[#09], div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(sum(mul(grad[#10],#00)), div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(#09,#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(div(#01,#08),#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#08*#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N))), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(1,#08) * (1/N)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,mean_eps*rms) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*(sum_xx/N+eps)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*sum_xx+rms*N*eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum(mul(dz,x)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum_xdz * div(-1,rms*N*mean_eps))
                    // a = b*c + d*e
                    // a = b*c*f/f + d*e*f/f
                    // a = (b*c*f + d*e*f)*(1/f)
                    // a = (b*c*(1/c) + d*e*(1/c))*(1/(1/c))
                    // a = (b + d*e/c)*c
                    // b = dz, c = rrms, d = x, e = sum_xdz * div(-1,rms*N*mean_eps)
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)/rrms)*rrms
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)*rms)*rrms
                    // a = (dz + x*sum_xdz * div(-rms,rms*N*mean_eps))*rrms
                    // a = (dz + x*sum_xdz * div(-1,N*mean_eps))*rrms
                    // a = (dz + x*div(-sum_xdz,N*mean_eps))*rrms
                    // a = (dz + x*div(-mean_xdz,mean_eps))*rrms
                    // grad[#00] = scale(dz + scale(x, div(-mean_xdz,mean_eps)),rrms)
                    // grad[#00] = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                    // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                }
                // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                // post-order:
                // dx := x
                // dx := scale(dx,-mean_xdz/mean_eps)
                // dx := add(dx, dz)
                // dx := scale(dx, rrms)
                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                // dx[i00] = (dz + x*(-sum_xdz/sum_eps)) * rrms
                // note: https://github.com/ggml-org/ggml/issues/1491
                const float scale_x = (float) (-sum_xdz) / sum_eps;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    dx[i00] = (dz[i00] + x[i00] * scale_x) * rrms;
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_norm

static void ggml_compute_forward_group_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    // TODO: optimize

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int n_channels = src0->ne[2];
    int n_groups = dst->op_params[0];
    int n_channels_per_group = (n_channels + n_groups - 1) / n_groups;
    for (int i = ith; i < n_groups; i += nth) {
        int start = i * n_channels_per_group;
        int end = start + n_channels_per_group;
        if (end > n_channels) {
            end = n_channels;
        }
        int step = end - start;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            ggml_float sum = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sumr += (ggml_float)x[i00];
                    }
                    sum += sumr;
                }
            }
            const float mean = sum / (ne00 * ne01 * step);

            ggml_float sum2 = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        float v = x[i00] - mean;
                        y[i00] = v;
                        sumr += (ggml_float)(v * v);
                    }
                    sum2 += sumr;
                }
            }
            const float variance = sum2 / (ne00 * ne01 * step);
            const float scale = 1.0f / sqrtf(variance + eps);

            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

void ggml_compute_forward_group_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_group_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_l2_norm

static void ggml_compute_forward_l2_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float xi = *(const float *) (x + i00*nb00);
                    sum += (ggml_float)(xi * xi);
                }

                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);

                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, (float *) y, scale);
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        *(float *) (y + i00*nb0) = xi * scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_l2_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_l2_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_l2_norm_back

static void ggml_compute_forward_l2_norm_back_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients from forward pass output (dz)
    const ggml_tensor * src1 = dst->src[1]; // original input (x)

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dz = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                ggml_float sum_xx  = 0.0;
                ggml_float sum_xdz = 0.0;

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_xx  += (ggml_float)(x[i00] * x[i00]);
                    sum_xdz += (ggml_float)(x[i00] * dz[i00]);
                }

                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                const float norm = sqrtf((float)sum_xx);

                if (norm >= eps) {
                    // dx = (dz - x * sum_xdz / sum_xx) / norm
                    ggml_vec_cpy_f32  (ne00, dx, x);
                    ggml_vec_scale_f32(ne00, dx, (float)(-sum_xdz) / (float)(sum_xx));
                    ggml_vec_acc_f32  (ne00, dx, dz);
                    ggml_vec_scale_f32(ne00, dx, 1.0f / norm);
                } else {
                    // Clamped case: y = x / eps, dy/dx = I / eps
                    ggml_vec_cpy_f32  (ne00, dx, dz);
                    ggml_vec_scale_f32(ne00, dx, 1.0f / eps);
                }
            }
        }
    }
}

void ggml_compute_forward_l2_norm_back(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_l2_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_out_prod

static void ggml_compute_forward_out_prod_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // block-tiling attempt
    const int64_t blck_0 = MAX(GGML_VEC_MAD_UNROLL, 32);
    const int64_t blck_1 = 16;

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    for (int64_t bir = ir0; bir < ir1; bir += blck_1) {
        const int64_t bir1 = MIN(bir + blck_1, ir1);
        for (int64_t bi01 = 0; bi01 < ne01; bi01 += blck_0) {
            const int64_t bne01 = MIN(bi01 + blck_0, ne01);
            for (int64_t ir = bir; ir < bir1; ++ir) {
                // dst indices
                const int64_t i3 = ir/(ne2*ne1);
                const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
                const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

                const int64_t i02 = i2 / dps2;
                const int64_t i03 = i3 / dps3;

                //const int64_t i10 = i1;
                const int64_t i12 = i2;
                const int64_t i13 = i3;

#if GGML_VEC_MAD_UNROLL > 2
                const int64_t bne01_unroll = bne01 - (bne01 % GGML_VEC_MAD_UNROLL);
                for (int64_t i01 = bi01; i01 < bne01_unroll; i01 += GGML_VEC_MAD_UNROLL) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32_unroll(ne0, nb01, nb11, d, s0, s1);
                }
                for (int64_t i01 = bne01_unroll; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#else
                for (int64_t i01 = bi01; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#endif
            }
        }
    }
}

static void ggml_compute_forward_out_prod_q_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    // we don't support permuted src0 dim0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst dim0 cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        // dst indices
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        //const int64_t i10 = i1;
        const int64_t i12 = i2;
        const int64_t i13 = i3;

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;

            float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

            dequantize_row_q(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

static void ggml_compute_forward_out_prod_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb0  == sizeof(float));

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        const int64_t i12 = i2;
        const int64_t i13 = i3;

        float * d = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2 + i3*nb3));

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;
            ggml_fp16_t * s0 = (ggml_fp16_t *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            ggml_fp16_to_fp32_row(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

void ggml_compute_forward_out_prod(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_OSCAR2:
        case GGML_TYPE_TQ2_QJL:
        case GGML_TYPE_TQ3_QJL:
            {
                ggml_compute_forward_out_prod_q_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_out_prod_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_out_prod_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_scale

static void ggml_compute_forward_scale_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        float *       y = (float *)       ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        const float * x = (const float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        if (b == 0.0f) {
            if (dst->data != src0->data) {
                // src0 is same shape as dst => same indices
                // TODO: add x parameter to ggml_vec_scale_f32 and remove this memcpy
                memcpy(y, x, nc * sizeof(float));
            }
            ggml_vec_scale_f32(nc, y, s);
        } else {
            ggml_vec_mad1_f32(nc, y, x, s, b);
        }
    }
}

template <typename T>
static void ggml_compute_forward_scale_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        const T * x = (const T *) ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
        T       * y = (T *)       ((char *)       dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        for (int k = 0; k < nc; k++) {
            y[k] = type_conversion_table<T>::from_f32(s*type_conversion_table<T>::to_f32(x[k]) + b);
        }
    }
}

void ggml_compute_forward_scale(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_scale_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_scale_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_scale_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_scaled

void ggml_compute_forward_add_scaled(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    float scale;
    memcpy(&scale, (float *) dst->op_params, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne = ggml_nelements(src0);
    const int64_t dr = (ne + nth - 1) / nth;
    const int64_t i0 = dr * ith;
    const int64_t i1 = MIN(i0 + dr, ne);

    const float * s0 = (const float *) src0->data;
    const float * s1 = (const float *) src1->data;
    float * d = (float *) dst->data;

    for (int64_t i = i0; i < i1; i++) {
        d[i] = s0[i] + scale * s1[i];
    }
}

// ggml_compute_forward_mhc_pre / ggml_compute_forward_mhc_post (see ggml_mhc_pre in ggml.h)

void ggml_compute_forward_mhc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * x     = dst->src[0];
    const ggml_tensor * z     = dst->src[1];
    const ggml_tensor * base  = dst->src[2];
    const ggml_tensor * scale = dst->src[3];

    const float   rms_eps = ggml_get_op_params_f32(dst, 0);
    const float   hc_eps  = ggml_get_op_params_f32(dst, 1);
    const int32_t iters   = ggml_get_op_params_i32(dst, 2);
    const int64_t hc       = x->ne[1];
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[2];
    const int64_t K        = hc * n_embd;
    const int64_t M        = (2 + hc) * hc;
    GGML_ASSERT(hc <= 8);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(dst));

    const float * b = (const float *) base->data;
    const float * s = (const float *) scale->data;
    float * u_out = (float *) dst->data;
    float * w_out = u_out + n_embd * n_tokens;

    for (int64_t t = params->ith; t < n_tokens; t += params->nth) {
        const float * xt = (const float *) ((const char *) x->data + t * x->nb[2]);
        float zsum[8 * 10]; // M = (2 + hc) * hc <= 80
        GGML_ASSERT(M <= 80);
        for (int64_t i = 0; i < M; ++i) {
            float acc = *(const float *) ((const char *) z->data + t * z->nb[1] + i * z->nb[0]);
            for (int64_t p = 1; p < z->ne[2]; ++p) {
                acc += *(const float *) ((const char *) z->data + p * z->nb[2] + t * z->nb[1] + i * z->nb[0]);
            }
            zsum[i] = acc;
        }
        const float * zt = zsum;

        ggml_float ss = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            ss += (ggml_float) (xt[k] * xt[k]);
        }
        const float inv = 1.0f / sqrtf((float) (ss / K) + rms_eps);

        float * wt   = w_out + t * M;
        float * pre  = wt;
        float * post = wt + hc;
        float * C    = wt + 2 * hc;
        for (int64_t n = 0; n < hc; ++n) {
            pre[n]  = 1.0f / (1.0f + expf(-((zt[n]      * inv) * s[0] + b[n])))      + hc_eps;
            post[n] = 2.0f / (1.0f + expf(-((zt[hc + n] * inv) * s[1] + b[hc + n])));
        }
        for (int64_t i = 0; i < hc; ++i) {
            float * row = C + i * hc;
            float mx = -INFINITY;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = (zt[2 * hc + i * hc + j] * inv) * s[2] + b[2 * hc + i * hc + j];
                mx = MAX(mx, row[j]);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = expf(row[j] - mx);
                sum += row[j];
            }
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = row[j] / sum + hc_eps;
            }
        }
        for (int32_t it = 0; it < iters; ++it) {
            if (it > 0) {
                for (int64_t i = 0; i < hc; ++i) {            // row normalisation
                    float sum = 0.0f;
                    for (int64_t j = 0; j < hc; ++j) sum += C[i * hc + j];
                    for (int64_t j = 0; j < hc; ++j) C[i * hc + j] /= (sum + hc_eps);
                }
            }
            for (int64_t j = 0; j < hc; ++j) {                // column normalisation
                float sum = 0.0f;
                for (int64_t i = 0; i < hc; ++i) sum += C[i * hc + j];
                for (int64_t i = 0; i < hc; ++i) C[i * hc + j] /= (sum + hc_eps);
            }
        }

        float * ut = u_out + t * n_embd;
        for (int64_t e = 0; e < n_embd; ++e) {
            float acc = 0.0f;
            for (int64_t n = 0; n < hc; ++n) {
                acc += pre[n] * xt[n * n_embd + e];
            }
            ut[e] = acc;
        }
    }
}

void ggml_compute_forward_mhc_post(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * a = dst->src[1];
    const ggml_tensor * w = dst->src[2];

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const int64_t M        = (2 + hc) * hc;
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(dst) && ggml_is_contiguous(w));

    const float * wbase = (const float *) w->data + n_embd * n_tokens;

    const int64_t nr = n_tokens * hc;
    const int64_t dr = (nr + params->nth - 1) / params->nth;
    const int64_t r0 = dr * params->ith;
    const int64_t r1 = MIN(r0 + dr, nr);

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t t = r / hc;
        const int64_t j = r % hc;
        const float * wt   = wbase + t * M;
        const float   pj   = wt[hc + j];
        const float * C    = wt + 2 * hc;
        const float * xt   = (const float *) ((const char *) x->data + t * x->nb[2]);
        const float * at   = (const float *) ((const char *) a->data + t * a->nb[1]);
        float       * dt   = (float *) ((char *) dst->data + t * dst->nb[2] + j * dst->nb[1]);
        for (int64_t e = 0; e < n_embd; ++e) {
            float acc = pj * at[e];
            for (int64_t i = 0; i < hc; ++i) {
                acc += C[i * hc + j] * xt[i * n_embd + e];
            }
            dt[e] = acc;
        }
    }
}

// ggml_compute_forward_set

static void ggml_compute_forward_set_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

static void ggml_compute_forward_set_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(int32_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_i32(nc,
                (int32_t *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (int32_t *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

void ggml_compute_forward_set(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_set_f32(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_set_i32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cpy

void ggml_compute_forward_cpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_cont

void ggml_compute_forward_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_get_rows

static void ggml_compute_forward_get_rows_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == ggml_type_size(type));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        dequantize_row_q(
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_fp16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_fp16_to_fp32(
            (const ggml_fp16_t*) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                       (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_bf16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_bf16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_bf16_to_fp32(
            (const ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                        (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(float));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3),
                (float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03));
    }
}

void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_NF4:
        case GGML_TYPE_TQ3_0:
        case GGML_TYPE_TQ4_0:
        case GGML_TYPE_PQ5_0:
        case GGML_TYPE_PQ3_0:
        case GGML_TYPE_PQ4_0:
        case GGML_TYPE_PQ4_1:
        case GGML_TYPE_PQ4_2:
        case GGML_TYPE_OSCAR2:
        case GGML_TYPE_TQ2_QJL:
        case GGML_TYPE_TQ3_QJL:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_get_rows_q(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rows_bf16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_get_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error: get_rows source type %s (tensor '%s' [%lld,%lld,%lld,%lld] view_src %s, idx '%s' type %s, dst '%s')", ggml_type_name(src0->type), src0->name,
                           (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2], (long long) src0->ne[3], src0->view_src ? src0->view_src->name : "-",
                           dst->src[1]->name, ggml_type_name(dst->src[1]->type), dst->name);
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

template<typename src_t, typename idx_t>
static void ggml_compute_forward_set_rows_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ne01;

    assert(ne0  == nc);
    assert(ne2  == ne02);
    assert(ne3  == ne03);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    assert(ne02 % ne11 == 0);
    assert(ne03 % ne12 == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    const size_t rs = ggml_row_size(src0->type, nc);

    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(dst->type)->from_float;

    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i = ir0; i < ir1; ++i) {
                const int64_t i12 = i03%ne12;
                const int64_t i11 = i02%ne11;
                const int64_t i10 = i;

                const int64_t i1 = *(idx_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

                GGML_ASSERT(i1 >= 0 && i1 < ne1);

                if constexpr (std::is_same_v<src_t, float>) {
                    from_float(
                            (const float *) ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3), nc);
                } else if constexpr (std::is_same_v<src_t, ggml_fp16_t>) {
                    if (dst->type == GGML_TYPE_F16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_fp16_to_fp32_row(
                                (const ggml_fp16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else if constexpr (std::is_same_v<src_t, ggml_bf16_t>) {
                    if (dst->type == GGML_TYPE_BF16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_bf16_to_fp32_row(
                                (const ggml_bf16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else {
                    GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
                }
            }
        }
    }
}

void ggml_compute_forward_set_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<float, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<float, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        default:
            {
                GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_get_rows_back

static void ggml_compute_forward_get_rows_back_f32_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_fp16_t));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        for (int j = 0; j < nc; ++j) {
            ggml_fp16_t v = ((ggml_fp16_t *) ((char *) src0->data + i*src0->nb[1]))[j];
            ((float *) ((char *) dst->data + r*dst->nb[1]))[j] += GGML_CPU_FP16_TO_FP32(v);
        }
    }
}

static void ggml_compute_forward_get_rows_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *) src0->data + i*src0->nb[1]));
    }
}

void ggml_compute_forward_get_rows_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_back_f32_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_get_rows_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// ggml_compute_forward_diag

template <typename T>
static void ggml_compute_forward_diag_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    // TODO: handle transposed/permuted matrices

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne00 == ne0);
    GGML_ASSERT(ne00 == ne1);
    GGML_ASSERT(ne01 == 1);
    GGML_ASSERT(ne02 == ne2);
    GGML_ASSERT(ne03 == ne3);

    GGML_ASSERT(nb00 == sizeof(T));
    GGML_ASSERT(nb0  == sizeof(T));

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            for (int i1 = 0; i1 < ne1; i1++) {
                T * d = (T *)((char *)  dst->data + i3*nb3  + i2*nb2 + i1*nb1);
                T * s = (T *)((char *) src0->data + i3*nb03 + i2*nb02);
                for (int i0 = 0; i0 < i1; i0++) {
                    d[i0] = 0;
                }
                d[i1] = s[i1];
                for (int i0 = i1+1; i0 < ne0; i0++) {
                    d[i0] = 0;
                }
            }
        }
    }
}

void ggml_compute_forward_diag(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_diag_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_soft_max

static void ggml_compute_forward_soft_max_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    assert(ggml_is_contiguous(dst));
    assert(ggml_are_same_shape(src0, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    // TODO: is this supposed to be ceil instead of floor?
    //       https://huggingface.co/mosaicml/mpt-7b/blob/main/attention.py#L370
    const uint32_t n_head      = ne02;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    float * wp = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    // sinks
    const float * sk = src2 ? (float *)((char *) src2->data) : nullptr;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02%ne12;
                const int64_t i13 = i03%ne13;

                // ALiBi
                const uint32_t h = i02; // head
                const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

                float * sp = (float *)((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * dp = (float *)((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                // broadcast the mask across rows
                ggml_fp16_t * mp_f16 = src1 ? (ggml_fp16_t *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;
                float       * mp_f32 = src1 ? (float       *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;

                ggml_vec_cpy_f32  (ne00, wp, sp);
                ggml_vec_scale_f32(ne00, wp, scale);
                if (mp_f32) {
                    if (use_f16) {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*GGML_CPU_FP16_TO_FP32(mp_f16[i]);
                        }
                    } else {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*mp_f32[i];
                        }
                    }
                }

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    //printf("p[%d] = %f\n", i, p[i]);
                    assert(!isnan(wp[i]));
                }
#endif // NDEBUG

                float max = -INFINITY;
                ggml_vec_max_f32(ne00, &max, wp);

                // if we have sinks, make a correction as if they were included in the softmax
                if (sk) {
                    max = MAX(max, sk[i02]);
                }

                ggml_float sum = ggml_vec_soft_max_f32(ne00, dp, wp, max);
                assert(sum > 0.0);

                if (sk) {
                    sum += (ggml_float) expf(sk[i02] - max);
                }

                sum = 1.0/sum;
                ggml_vec_scale_f32(ne00, dp, sum);

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    assert(!isnan(dp[i]));
                    assert(!isinf(dp[i]));
                }
#endif // NDEBUG
            }
        }
    }
}

void ggml_compute_forward_soft_max(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_soft_max_ext_back

static void ggml_compute_forward_soft_max_ext_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    // TODO: handle transposed/permuted matrices

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float *dy = (float *)((char *) src0->data + i1*src0->nb[1]);
        float *y  = (float *)((char *) src1->data + i1*src1->nb[1]);
        float *dx = (float *)((char *) dst->data  + i1*dst->nb[1]);

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(dy[i]));
            assert(!isnan(y[i]));
        }
#endif // NDEBUG
        // Jii = yi - yi*yi
        // Jij = -yi*yj
        // J = diag(y)-y.T*y
        // dx = J * dy
        // dxk = sum_i(Jki * dyi)
        // dxk = sum_i(-yk*yi * dyi) - (-yk*yk)*dyk + (yk - yk*yk)*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*yk*dyk + yk*dyk - yk*yk*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*dyk
        // dxk = -yk * sum_i(yi * dyi) + yk*dyk
        // dxk = -yk * dot(y, dy) + yk*dyk
        // dxk = yk * (- dot(y, dy) + dyk)
        // dxk = yk * (dyk - dot(y, dy))
        //
        // post-order:
        // dot_y_dy := dot(y, dy)
        // dx := dy
        // dx := dx - dot_y_dy
        // dx := dx * y

        // linear runtime, no additional memory
        float dot_y_dy = 0;
        ggml_vec_dot_f32(nc, &dot_y_dy, 0, y, 0, dy, 0, 1);
        for (int i = 0; i < nc; i++) {
            dx[i] = scale * (dy[i] - dot_y_dy) * y[i];
        }

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            assert(!isnan(dx[i]));
            assert(!isinf(dx[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_soft_max_ext_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_ext_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_clamp

static void ggml_compute_forward_clamp_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        float * dst_ptr  = (float *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        float * src0_ptr = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);
        }
    }
}

template <typename T>
static void ggml_compute_forward_clamp_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(T));
    GGML_ASSERT(nb00 == sizeof(T));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        T * dst_ptr  = (T *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        T * src0_ptr = (T *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            float v = type_conversion_table<T>::to_f32(src0_ptr[i]);
            dst_ptr[i] = type_conversion_table<T>::from_f32(MAX(MIN(v, max), min));
        }
    }
}

void ggml_compute_forward_clamp(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_clamp_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_clamp_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_clamp_half<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
        case GGML_TYPE_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_fwht

// Generalized in-place FWHT for any power-of-2 block size, with 1/sqrt(n) normalization
static void fwht_block(float * x, int n) {
    for (int s = 1; s < n; s <<= 1) {
        for (int i = 0; i < n; i += 2*s) {
            for (int j = 0; j < s; j++) {
                const float a = x[i+j], b = x[i+j+s];
                x[i+j]   = a + b;
                x[i+j+s] = a - b;
            }
        }
    }
    const float norm = 1.0f / sqrtf((float)n);
    for (int j = 0; j < n; j++) {
        x[j] *= norm;
    }
}

// Largest power-of-2 that divides n (e.g., 5120 → 1024, 4096 → 4096)
static int64_t largest_pow2_factor(int64_t n) {
    return n & (-n);
}

static void ggml_compute_forward_fwht_op(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nrows = ggml_nrows(src0);
    const int64_t nc    = src0->ne[0];

    int32_t block_size_param = 0;
    memcpy(&block_size_param, dst->op_params, sizeof(int32_t));
    const int64_t bsz = (block_size_param > 0) ? block_size_param : largest_pow2_factor(nc);

    GGML_ASSERT(bsz >= 32 && "FWHT block size must be at least 32");

    for (int64_t ir = ith; ir < nrows; ir += nth) {
        const float * src_row = (const float *)((const char *)src0->data + ir * src0->nb[1]);
        float       * dst_row = (float       *)((      char *) dst->data + ir *  dst->nb[1]);

        if (src_row != dst_row) {
            memcpy(dst_row, src_row, nc * sizeof(float));
        }

        for (int64_t j = 0; j < nc; j += bsz) {
            fwht_block(dst_row + j, (int)bsz);
        }
    }
}

// ggml_compute_forward_rope

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);
    return 1 - MIN(1, MAX(0, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int64_t i0, float ext_factor, float mscale,
    float * cos_theta, float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

static void ggml_rope_cache_init(
     float theta_base, float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta *= theta_scale;
    }
}

static void ggml_mrope_cache_init(
     float theta_base_t, float theta_base_h, float theta_base_w, float theta_base_e, int sections[4], bool is_imrope, bool indep_sects,
     float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta_t = theta_base_t;
    float theta_h = theta_base_h;
    float theta_w = theta_base_w;
    float theta_e = theta_base_e;  // extra position id for vision encoder
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[1] + sections[0];
    int sec_e = sections[2] + sec_w;
    GGML_ASSERT(sect_dims <= ne0);

    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;

        int sector = (i0 / 2) % sect_dims;
        if (indep_sects) {
            // compute theta independently for each dim sections
            // (i.e. reset corresponding theta when `i0` go from one section to another)
            if (sector == 0) {
                theta_t = theta_base_t;
            }
            else if (sector == sections[0]) {
                theta_h = theta_base_h;;
            }
            else if (sector == sec_w) {
                theta_w = theta_base_w;
            }
            else if (sector == sec_e) {
                theta_e = theta_base_e;
            }
        }

        float theta = theta_t;
        if (is_imrope) { // qwen3vl apply interleaved mrope
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta = theta_h;
            }
            else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta = theta_w;
            }
            else if (sector >= sec_w + sections[2]) {
                theta = theta_e;
            }
        }

        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}


// The rounding of the pair rotation is pinned to what the kernel computed for an out-of-place dst. src and dst may alias (ROPE can run in place),
// so the compiler versions this loop on a runtime overlap check, and with free FMA contraction the vectorized copy (vfmaddsub: x0*cos rounded
// inside an fma with x1*sin) and the scalar copy (plain products) rounded differently: the result depended by an ulp on how close ggml-alloc
// happened to place dst to src (Newt Task 16F: marking an unrelated tensor as a graph output moved a one-row ROPE dst right behind its src
// and changed the logits; tests/test-rope.cpp "placement independence"). Every placement now computes exactly the out-of-place result of the old
// kernel on this fleet (measured bit for bit against it over 225k elements, NORMAL and NEOX, widths 2..136): the pairs its vector body covered (all
// pairs in NEOX order, the first 4 * floor(pairs / 4) in NORMAL order) as fmaf(x0, cos, -(x1 * sin)) / fmaf(x0, sin, x1 * cos), the NORMAL
// tail pairs with plain products. Without FMA hardware every pair uses plain products.
static inline float rope_rot0_fma(float x0, float x1, float c, float s) { return fmaf(x0, c, -(x1*s)); }
static inline float rope_rot1_fma(float x0, float x1, float c, float s) { return fmaf(x0, s, x1*c); }

template<typename T>
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {
#if defined(__clang__)
  #pragma clang fp contract(off)
#endif
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
  const int64_t n_pairs = n/2;
  const int64_t n_fused = scale == 1 ? 4*(n_pairs/4) : n_pairs;  // NORMAL order (scale 1): the old vector body took groups of 4 pairs
#else
  const int64_t n_fused = 0;
#endif
  for (int64_t i0 = 0; i0 < n; i0 += 2) {
    const int64_t ic = i0/scale; // hack for GGML_ROPE_TYPE_NORMAL, where we need ic = i0; for all other cases, ic = i0/2

    const float cos_theta = cache[i0 + 0];
    const float sin_theta = cache[i0 + 1];

    const T * const src = src_data + ic;
    T * dst             = dst_data + ic;

    const float x0 = type_conversion_table<T>::to_f32(src[0]);
    const float x1 = type_conversion_table<T>::to_f32(src[n_offset]);

    if (i0/2 < n_fused) {
      dst[0]        = type_conversion_table<T>::from_f32(rope_rot0_fma(x0, x1, cos_theta, sin_theta));
      dst[n_offset] = type_conversion_table<T>::from_f32(rope_rot1_fma(x0, x1, cos_theta, sin_theta));
    } else {
      dst[0]        = type_conversion_table<T>::from_f32(x0*cos_theta - x1*sin_theta);
      dst[n_offset] = type_conversion_table<T>::from_f32(x0*sin_theta + x1*cos_theta);
    }
  }
}

template<typename T> //float, ggml_fp16_t or ggml_bf16_t
static void ggml_compute_forward_rope_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const bool forward) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    int sections[4];

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const bool truncate = ggml_rope_get_truncate(dst);

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections,    (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const int n_offs = ((int32_t *) dst->op_params)[15];

    GGML_TENSOR_UNARY_OP_LOCALS

    //printf("ne0: %d, ne1: %d, ne2: %d, ne3: %d\n", ne0, ne1, ne2, ne3);
    //printf("n_past = %d, ne2 = %d\n", n_past, ne2);

    GGML_ASSERT(nb0 == nb00);
    GGML_ASSERT(nb0 == sizeof(T));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(dst);

    GGML_ASSERT(n_dims <= ne0);
    GGML_ASSERT(n_dims % 2 == 0);

    GGML_ASSERT(n_offs >= 0);
    GGML_ASSERT(n_offs % 2 == 0);
    GGML_ASSERT(n_offs + n_dims <= ne0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // row index used to determine which thread to use
    int ir = 0;

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);

    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE; // qwen3vl apply interleaved mrope
    const bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;  // ggml_rope_multi, note: also true for vision (24 & 8 == true) and for imrope
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (mrope_used) {
        GGML_ASSERT(sections[0] > 0 || sections[1] > 0 || sections[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne0/2);
        GGML_ASSERT(n_offs == 0);
    }

    const float * freq_factors = NULL;
    if (src2 != NULL) {
        GGML_ASSERT(src2->type == GGML_TYPE_F32);
        GGML_ASSERT(src2->ne[0] >= n_dims / 2);
        freq_factors = (const float *) src2->data;
    }

    // backward process uses inverse rotation by cos and sin.
    // cos and sin build a rotation matrix, where the inverse is the transpose.
    // this essentially just switches the sign of sin.
    const float sin_sign = forward ? 1.0f : -1.0f;

    const int32_t * pos = (const int32_t *) src1->data;

    int64_t last_i2 = -1;

    for (int64_t i3 = 0; i3 < ne3; i3++) { // batch
        for (int64_t i2 = 0; i2 < ne2; i2++) { // seq-len
            for (int64_t i1 = 0; i1 < ne1; i1++) { // attn-heads
                if (ir++ < ir0) continue; // skip rows mapped to other threads
                if (ir   > ir1) break;

                float * cache = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32)*ith;
                if (last_i2 != i2) {
                    if (!mrope_used) {
                        const int64_t p = pos[i2];
                        ggml_rope_cache_init(p, freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }
                    else {
                        const int64_t p_t = pos[i2];
                        const int64_t p_h = pos[i2 + ne2];
                        const int64_t p_w = pos[i2 + ne2 * 2];
                        const int64_t p_e = pos[i2 + ne2 * 3];
                        ggml_mrope_cache_init(
                            p_t, p_h, p_w, p_e, sections, is_imrope, is_vision,
                            freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }

                    last_i2 = i2;
                }

                T * src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
                T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1);

                switch (mode) {
                    case GGML_ROPE_TYPE_NORMAL:
                        rotate_pairs<T>(n_dims, 1, cache, src + n_offs, dst_data + n_offs, 1);
                        break;
                    case GGML_ROPE_TYPE_NEOX:
                    case GGML_ROPE_TYPE_MROPE:
                    case GGML_ROPE_TYPE_IMROPE:
                        rotate_pairs<T>(n_dims, n_dims/2, cache, src + n_offs, dst_data + n_offs);
                        break;
                    case GGML_ROPE_TYPE_VISION:
                        rotate_pairs<T>(ne0, n_dims, cache, src, dst_data);
                        break;
                    default:
                        GGML_ABORT("rope type not supported");
                }

                if (!is_vision) {
                    // fill the remain channels with data from src tensor
                    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                        if (i0 == n_offs) {
                            i0 += n_dims - 2; // skip the rotated channels
                            continue;
                        }
                        const T * const src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
                        T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

                        dst_data[0] = src[0];
                        dst_data[1] = src[1];
                    }
                }
            } //attn-heads
        }
    }
}

void ggml_compute_forward_rope(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, true);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, true);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, true);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope_back

void ggml_compute_forward_rope_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, false);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, false);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, false);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_transpose_1d

static void ggml_compute_forward_conv_transpose_1d_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (L x Cin) to (Cin x L)
        {
            float * const wdata = (float *) params->wdata + 0;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // permute kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const ggml_fp16_t * const src = (ggml_fp16_t *)((char *) src0->data + i02*nb02 + i01*nb01);
                    ggml_fp16_t * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata_src = (float *) params->wdata + 0;
    ggml_fp16_t * const wdata_kernel = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        ggml_fp16_t * wdata_kernel_row = wdata_kernel + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f16_f32(ne02, &v, 0,
                        wdata_kernel_row + i00*ne02, 0,
                        wdata_src + i1n, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

static void ggml_compute_forward_conv_transpose_1d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // prepare kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            float * const wdata = (float *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * const src = (float *)((char *) src0->data + i02*nb02 + i01*nb01);
                    float * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // prepare source data (src1)
        {
            float * const wdata = (float *) params->wdata + nk;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata     = (float *) params->wdata + 0;
    float * const wdata_src = wdata + nk;

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        float * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f32(ne02, &v, 0,
                        wdata_src + i1n, 0,
                        wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_1d_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_1d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_impl
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW], elements read as TSRC
// dst:  result [N, OH, OW, IC*KH*KW], elements written as TDST
template <typename TSRC, typename TDST>
static void ggml_compute_forward_im2col_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == sizeof(TSRC));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        TDST * const wdata = (TDST *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        TDST * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const TSRC * const src_data = (const TSRC *)((char *) src1->data + in*ofs0 + iic*ofs1); // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = TDST();
                                } else {
                                    if constexpr (std::is_same_v<TSRC, TDST>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = src_data[iih*IW + iiw];
                                    } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_fp16_t>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(src_data[iih*IW + iiw]);
                                    } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_bf16_t>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_FP32_TO_BF16(src_data[iih*IW + iiw]);
                                    } else {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = type_conversion_table<TDST>::from_f32(
                                            type_conversion_table<TSRC>::to_f32(src_data[iih*IW + iiw]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_im2col(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    const enum ggml_type src1_type = dst->src[1]->type;

    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(src1_type == GGML_TYPE_F32);
                ggml_compute_forward_im2col_impl<float, float>(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1_type == GGML_TYPE_F16) {
                    ggml_compute_forward_im2col_impl<ggml_fp16_t, ggml_fp16_t>(params, dst);
                } else {
                    GGML_ASSERT(src1_type == GGML_TYPE_F32);
                    ggml_compute_forward_im2col_impl<float, ggml_fp16_t>(params, dst);
                }
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(src1_type == GGML_TYPE_F32);
                ggml_compute_forward_im2col_impl<float, ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_back_f32

void ggml_compute_forward_im2col_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients of forward pass output
    const ggml_tensor * src1 = dst->src[1]; // convolution kernel

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne3 : ne2;
    const int64_t IC = is_2D ? ne2 : ne1;
    const int64_t IH = is_2D ? ne1 : 1;
    const int64_t IW = ne0;

    const int64_t KH = is_2D ? ne11 : 1;
    const int64_t KW = ne10;

    const int64_t OH = is_2D ? ne02 : 1;
    const int64_t OW = ne01;

    int ofs0 = is_2D ? nb3 : nb2;
    int ofs1 = is_2D ? nb2 : nb1;

    GGML_ASSERT(nb0  == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iic = ith; iic < IC; iic += nth) {
                for (int64_t iih = 0; iih < IH; iih++) {
                    for (int64_t iiw = 0; iiw < IW; iiw++) {

                        // micro kernel
                        float grad = 0.0f;
                        for (int64_t ikh = 0; ikh < KH; ikh++) {
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                // For s0 > 1 some values were skipped over in the forward pass.
                                // These values have tmpw % s0 != 0 and need to be skipped in the backwards pass as well.
                                const int64_t tmpw = (iiw + p0 - ikw*d0);
                                if (tmpw % s0 != 0) {
                                    continue;
                                }
                                const int64_t iow = tmpw / s0;

                                // Equivalent logic as above except for s1.
                                int64_t ioh;
                                if (is_2D) {
                                    const int64_t tmph = iih + p1 - ikh*d1;

                                    if (tmph % s1 != 0) {
                                        continue;
                                    }

                                    ioh = tmph / s1;
                                } else {
                                    ioh = 0;
                                }

                                if (iow < 0 || iow >= OW || ioh < 0 || ioh >= OH) {
                                    continue;
                                }

                                const float * const grad_in = (const float *) src0->data
                                    + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                                grad += grad_in[iic*(KH*KW) + ikh*KW + ikw];
                            }
                        }
                        float * dst_data = (float *)((char *) wdata + (in*ofs0 + iic*ofs1)); // [IH, IW]
                        dst_data[iih*IW + iiw] = grad;
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_3d_f16
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;
    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            ggml_fp16_t * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(*s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ggml_compute_forward_im2col_3d_f32
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;

    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            float * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW || iid < 0 || iid >= ID) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = *s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_im2col_3d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_3d_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_3d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_call_mul_mat(ggml_type src0_type, ggml_type src1_type, const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                              void * a, void * b, float * c) {
    const ggml_type_traits * traits0 = ggml_get_type_traits(src0_type);
    const ggml_type_traits * traits1 = ggml_get_type_traits(src1_type);
    struct ggml_tensor src1 = {};
    src1.type  = src1_type;
    src1.ne[0] = k;
    src1.ne[1] = m;
    src1.ne[2] = 1;
    src1.ne[3] = 1;
    src1.nb[0] = traits1->type_size;
    src1.nb[1] = k * traits1->type_size;
    src1.nb[2] = src1.nb[1];
    src1.nb[3] = src1.nb[2];
    src1.data  = a;

    struct ggml_tensor src0 = {};
    src0.type  = src0_type;
    src0.ne[0] = k;
    src0.ne[1] = n;
    src0.ne[2] = 1;
    src0.ne[3] = 1;
    src0.nb[0] = traits0->type_size;
    src0.nb[1] = k * traits0->type_size;
    src0.nb[2] = src0.nb[1];
    src0.nb[3] = src0.nb[2];
    src0.data  = b;

    struct ggml_tensor dst = {};
    dst.ne[0] = n;
    dst.ne[1] = m;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = n * sizeof(float);
    dst.nb[2] = dst.nb[1];
    dst.nb[3] = dst.nb[2];
    dst.data  = c;
    dst.src[0] = &src0;
    dst.src[1] = &src1;

    ggml_compute_forward_mul_mat(params, &dst);
}

static inline int64_t ggml_wrap_around(int64_t coord, int64_t size) {
    return ((coord % size) + size) % size;
}

// ggml_compute_forward_col2im_1d
//
// Scatter-add columns [K*OC, T_in] -> signal [T_out, OC]
// where T_out = (T_in - 1)*s + K - 2*p.  Gather approach: each output reads ceil(K/s) inputs.
// Parallelized over the time axis so the split stays balanced whatever OC is.
// Supports F32, F16, BF16 input/output (same type), F32 accumulator.

template <typename elem_t>
static void ggml_compute_forward_col2im_1d_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];  // [K*OC, T_in]

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t OC = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];

    const int64_t K_OC = src->ne[0];
    const int64_t T_in = src->ne[1];
    const int64_t K    = K_OC / OC;
    const int64_t T_out = dst->ne[0];

    const elem_t * col_data = (const elem_t *) src->data;
    elem_t       * dst_data = (elem_t *) dst->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // Parallelize over the time axis: the split stays balanced whatever OC is,
    // down to OC = 1 for mono audio, and threads read disjoint column bands
    const int64_t dr = (T_out + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = it0 + dr < T_out ? it0 + dr : T_out;

    for (int64_t oc = 0; oc < OC; oc++) {
        for (int64_t t_out = it0; t_out < it1; t_out++) {
            const int64_t t_abs = t_out + p0;  // absolute position in uncropped signal
            // Gather: find all (t_in, k) where t_in * s + k == t_abs, 0 <= k < K
            int64_t t_in_min = (t_abs - K + 1 + s0 - 1) / s0;  // ceil((t_abs-K+1)/s)
            if (t_in_min < 0) t_in_min = 0;
            int64_t t_in_max = t_abs / s0;
            if (t_in_max >= T_in) t_in_max = T_in - 1;

            float sum = 0.0f;
            for (int64_t t_in = t_in_min; t_in <= t_in_max; t_in++) {
                int64_t k = t_abs - t_in * s0;
                if (k >= 0 && k < K) {
                    // col layout: [K*OC, T_in], element (oc*K+k, t_in)
                    sum += type_conversion_table<elem_t>::to_f32(col_data[(oc * K + k) + t_in * K_OC]);
                }
            }
            // dst layout: [T_out, OC], element (t_out, oc)
            dst_data[t_out + oc * T_out] = type_conversion_table<elem_t>::from_f32(sum);
        }
    }
}

void ggml_compute_forward_col2im_1d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  ggml_compute_forward_col2im_1d_impl<float>      (params, dst); break;
        case GGML_TYPE_F16:  ggml_compute_forward_col2im_1d_impl<ggml_fp16_t>(params, dst); break;
        case GGML_TYPE_BF16: ggml_compute_forward_col2im_1d_impl<ggml_bf16_t>(params, dst); break;
        default: GGML_ABORT("col2im_1d: unsupported type %d", dst->src[0]->type);
    }
}

// ggml_compute_forward_conv_2d


static void ggml_compute_forward_conv_2d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,  // [KW, KH, IC, OC]
                                              const ggml_tensor *         src,     // [W, H, C, N]
                                              ggml_tensor *               dst,     // [OW, OH, OC, N]
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t stride_x   = dst->op_params[0];
    const int32_t stride_y   = dst->op_params[1];
    const int32_t pad_x      = dst->op_params[2];
    const int32_t pad_y      = dst->op_params[3];
    const int32_t dilation_x = dst->op_params[4];
    const int32_t dilation_y = dst->op_params[5];

    const int64_t c_in  = src->ne[2];
    const int64_t c_out = kernel->ne[3];
    GGML_ASSERT(c_in == kernel->ne[2]);

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n           = knl_w * knl_h * c_in;
    const int64_t patch_total     = dst->ne[3] * dst_w * dst_h;

    const int64_t space_per_patch   = knl_n * sizeof(float) + c_out * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {

        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch,
                                              patch_total);
        const int64_t patch_n           = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        //im2col for a patch
        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t  batch_n     =  p / (dst_w * dst_h);
            const int64_t  src_x       = (p / dst_w) % dst_h;
            const int64_t  src_y       =  p % dst_w;

            const float * src_base = (const float *)((const char *)src_data + batch_n * src->nb[3]);
            float *       dst_row  = (float *) tmp + (p % patches_per_batch) * knl_n;

            for (int64_t ic = 0; ic < c_in; ++ic) {
                for (int64_t ky = 0; ky < knl_h; ++ky) {
                    for (int64_t kx = 0; kx < knl_w; ++kx) {
                        const int64_t sy = src_x * stride_y + ky * dilation_y - pad_y;
                        const int64_t sx = src_y * stride_x + kx * dilation_x - pad_x;

                        int64_t dst_idx = ic * (knl_h * knl_w) + ky * knl_w + kx;

                        float src_val;
                        if (sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                            src_val = 0.0f;
                        } else {
                            const float * src_ptr = (const float *)((const char *)src_base + sx * src->nb[0] + sy * src->nb[1] + ic * src->nb[2]);
                            src_val               = *src_ptr;
                        }

                        dst_row[dst_idx] = src_val;
                    }
                }
            }
        }   // patches handled by this thread

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n * sizeof(float));

        GGML_ASSERT(gemm_output + patch_n * c_out <= (float*)tmp + params->wsize);

        // GEMM: patches[patch_n, knl_n] × kernel[knl_n, c_out] = output[patch_n, c_out]
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n, c_out, knl_n, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);


        //permute back [OC, N, OH, OW] to [N, OC, OH, OW]
        const int64_t permute_per_thread = (patch_n + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p       = patch_start_batch + i;
            const int64_t batch_n = p / (dst_w * dst_h);
            const int64_t dst_y   = (p / dst_w) % dst_h;
            const int64_t dst_x   = p % dst_w;

            for (int64_t oc = 0; oc < c_out; ++oc) {
                const float value = gemm_output[i * c_out + oc];
                float * dst_ptr = (float *)((char *)dst_data + dst_x * dst->nb[0] + dst_y * dst->nb[1] + oc * dst->nb[2] + batch_n * dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    ggml_compute_forward_conv_2d_impl(params, src0, src1, dst, src0->type);
}

// ggml_compute_forward_conv_3d

static void ggml_compute_forward_conv_3d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,
                                              const ggml_tensor *         src,
                                              ggml_tensor *               dst,
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int32_t c  = dst->op_params[9];
    const int32_t n  = dst->op_params[10];
    const int32_t oc = dst->op_params[11];

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t src_d = src->ne[2];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t knl_d = kernel->ne[2];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    const int64_t dst_d = dst->ne[2];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n_per_channel = knl_w * knl_h * knl_d;
    const int64_t knl_n_total       = knl_n_per_channel * c;
    const int64_t patch_total       = n * dst_w * dst_h * dst_d;

    const int64_t space_per_patch   = knl_n_total * sizeof(float) + oc * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {
        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch, patch_total);
        const int64_t patch_n_in_batch  = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            float * dst_row = (float *) tmp + (p % patches_per_batch) * knl_n_total;

            for (int64_t ic = 0; ic < c; ++ic) {
                for (int64_t kz = 0; kz < knl_d; ++kz) {
                    for (int64_t ky = 0; ky < knl_h; ++ky) {
                        for (int64_t kx = 0; kx < knl_w; ++kx) {
                            const int64_t sz = dst_z * s2 + kz * d2 - p2;
                            const int64_t sy = dst_y * s1 + ky * d1 - p1;
                            const int64_t sx = dst_x * s0 + kx * d0 - p0;

                            int64_t dst_idx = ic * knl_n_per_channel + kz * (knl_h * knl_w) + ky * knl_w + kx;

                            float src_val;
                            if (sz < 0 || sz >= src_d || sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                                src_val = 0.0f;
                            } else {
                                const int64_t cn_idx = batch_idx * c + ic;
                                const float * src_ptr = (const float *)((const char *)src_data + sx*src->nb[0] + sy*src->nb[1] + sz*src->nb[2] + cn_idx*src->nb[3]);
                                src_val = *src_ptr;
                            }

                            dst_row[dst_idx] = src_val;
                        }
                    }
                }
            }
        }

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n_total * sizeof(float));
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n_in_batch, oc, knl_n_total, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);

        const int64_t permute_per_thread = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n_in_batch);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p = patch_start_batch + i;
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            for (int64_t ioc = 0; ioc < oc; ++ioc) {
                const float value = gemm_output[i * oc + ioc];
                const int64_t ocn_idx = batch_idx * oc + ioc;
                float * dst_ptr = (float *)((char *)dst_data + dst_x*dst->nb[0] + dst_y*dst->nb[1] + dst_z*dst->nb[2] + ocn_idx*dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_3d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    ggml_compute_forward_conv_3d_impl(params, src0, src1, dst, src0->type);
}

template <typename kernel_t>
static void ggml_compute_forward_conv_transpose_2d_impl(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nsrc = ne10*ne11*ne12*ne13;

    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (Sw x Sh x Cin) to (Cin x Sw x Sh), for all batches
        {
            float * const wdata = (float *) params->wdata + 0;
            for (int i13 = 0; i13 < ne13; i13++) {
                float * const wdata_b = wdata + i13*ne10*ne11*ne12;
                for (int i12 = 0; i12 < ne12; i12++) {
                    for (int i11 = 0; i11 < ne11; i11++) {
                        const float * const src = (float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);
                        float * dst_data = wdata_b + i11*ne10*ne12;
                        for (int i10 = 0; i10 < ne10; i10++) {
                            dst_data[i10*ne12 + i12] = src[i10];
                        }
                    }
                }
            }
        }

        // permute kernel data (src0) from (Kw x Kh x Cout x Cin) to (Cin x Kw x Kh x Cout)
        {
            kernel_t * const wdata = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    const kernel_t * const src = (kernel_t *)((char *) src0->data + i03*nb03 + i02*nb02);
                    kernel_t * dst_data = wdata + i02*ne01*ne00*ne03;
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            dst_data[i01*ne00*ne03 + i00*ne03 + i03] = src[i01 * ne00 + i00];
                        }
                    }
                }
            }
        }

        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t stride = ggml_get_op_params_i32(dst, 0);

    // total patches in dst
    const int np = ne2;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    float * const wdata_src = (float *) params->wdata + 0;
    kernel_t * const wdata_kernel = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

    for (int i2 = ip0; i2 < ip1; i2++) { // Cout
        kernel_t * wdata_kernel_c = wdata_kernel + i2*ne01*ne00*ne03;
        for (int i3 = 0; i3 < ne3; i3++) { // batch
            float * dst_data = (float *)((char *) dst->data + i3*nb3 + i2*nb2);
            float * wdata_src_b = wdata_src + i3*ne10*ne11*ne12;
            for (int i11 = 0; i11 < ne11; i11++) {
                for (int i10 = 0; i10 < ne10; i10++) {
                    const int i1n = i11*ne10*ne12 + i10*ne12;
                    for (int i01 = 0; i01 < ne01; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            float v = 0;
                            if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                                ggml_vec_dot_f16_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            } else {
                                ggml_vec_dot_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            }
                            dst_data[(i11*stride + i01)*ne0 + i10*stride + i00] += v;
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_2d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_2d_impl<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_2d_impl<float>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_2d_dw

struct ggml_conv_2d_dw_params {
    int64_t channels;
    int64_t batch;
    int64_t src_w;
    int64_t src_h;
    int64_t dst_w;
    int64_t dst_h;
    int64_t knl_w;
    int64_t knl_h;
    int stride_x;
    int stride_y;
    int pad_x;
    int pad_y;
    int dilation_x;
    int dilation_y;
};

static inline float ggml_conv_2d_dw_knl_f32(const char * data, int64_t i, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        return GGML_FP16_TO_FP32(((const ggml_fp16_t *)data)[i]);
    }
    if (type == GGML_TYPE_BF16) {
        return GGML_BF16_TO_FP32(((const ggml_bf16_t *)data)[i]);
    }
    return ((const float *)data)[i];
}

static void ggml_compute_forward_conv_2d_dw_cwhn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t c = p.channels;
    const char * knl_data = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    const int64_t rows_total = p.dst_h * p.batch;
    const int64_t rows_per_thread = (rows_total + params->nth - 1) / params->nth;
    const int64_t row_start = params->ith * rows_per_thread;
    const int64_t row_end = MIN(row_start + rows_per_thread, rows_total);

#ifdef GGML_SIMD
    int64_t c_pkg_end = 0;
    int64_t pkg_size = GGML_F32_EPR;
    if (knl_type == GGML_TYPE_F32) {
    #if defined(__ARM_FEATURE_SVE)
        pkg_size = svcntw();
    #else
        pkg_size = GGML_F32_EPR;
    #endif
        c_pkg_end = (c / pkg_size) * pkg_size;
    }
#else
    const int64_t c_pkg_end = 0;
#endif

    for (int64_t row = row_start; row < row_end; ++row) {
        const int64_t dst_y = row % p.dst_h;
        const float * src_data = (const float *)src->data + (row / p.dst_h) * p.src_w * p.src_h * c;
        for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {
            float * dst_data = (float *)dst->data + (row * p.dst_w + dst_x) * c;
            const int64_t src_y_base = dst_y * p.stride_y - p.pad_y;
            const int64_t src_x_base = dst_x * p.stride_x - p.pad_x;

#ifdef GGML_SIMD
            for (int64_t c_i = 0; c_i < c_pkg_end; c_i += pkg_size) {
                GGML_F32_VEC sum = GGML_F32_VEC_ZERO;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        const float * kp = (const float *)knl_data + (knl_y * p.knl_w + knl_x) * c + c_i;
                        GGML_F32_VEC k = GGML_F32_VEC_LOAD(kp);
                        GGML_F32_VEC s = GGML_F32_VEC_LOAD(src_data + (src_y * p.src_w + src_x) * c + c_i);
                        sum = GGML_F32_VEC_FMA(sum, k, s);
                    }
                }
                GGML_F32_VEC_STORE(dst_data + c_i, sum);
            }
#endif
            for (int64_t c_i = c_pkg_end; c_i < c; ++c_i) {
                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_data, (knl_y * p.knl_w + knl_x) * c + c_i, knl_type)
                             * src_data[(src_y * p.src_w + src_x) * c + c_i];
                    }
                }
                dst_data[c_i] = sum;
            }
        }
    }
}

static void ggml_compute_forward_conv_2d_dw_whcn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t n = p.channels * p.batch;
    const int64_t per_thread = (n + params->nth - 1) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end = MIN(start + per_thread, n);
    const char * knl_base = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % p.channels) * p.knl_w * p.knl_h;
        const float * src_data = (const float *)src->data + i * p.src_w * p.src_h;
        float * dst_data = (float *)dst->data + i * p.dst_w * p.dst_h;

        for (int64_t dst_y = 0; dst_y < p.dst_h; ++dst_y) {
            for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {

                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = dst_x * p.stride_x + knl_x * p.dilation_x - p.pad_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_base, knl_offset + knl_y * p.knl_w + knl_x, knl_type)
                             * src_data[src_y * p.src_w + src_x];
                    }
                }
                dst_data[dst_y * p.dst_w + dst_x] = sum;
            }
        }
    }
}

void ggml_compute_forward_conv_2d_dw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src = dst->src[1];
    ggml_conv_2d_dw_params p;
    p.channels = src->ne[2];
    p.batch = src->ne[3];
    p.src_w = src->ne[0];
    p.src_h = src->ne[1];
    p.dst_w = dst->ne[0];
    p.dst_h = dst->ne[1];
    p.knl_w = kernel->ne[0];
    p.knl_h = kernel->ne[1];
    p.stride_x = dst->op_params[0];
    p.stride_y = dst->op_params[1];
    p.pad_x = dst->op_params[2];
    p.pad_y = dst->op_params[3];
    p.dilation_x = dst->op_params[4];
    p.dilation_y = dst->op_params[5];

    GGML_ASSERT(kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_BF16);
    GGML_ASSERT(kernel->ne[3] == p.channels);
    GGML_ASSERT(dst->ne[3] == p.batch);

    if (ggml_is_contiguous(src)) {
        ggml_compute_forward_conv_2d_dw_whcn(params, src, kernel, dst, p);
    } else if (ggml_is_contiguous_channels(src)) {
        GGML_ASSERT(kernel->nb[0] >= kernel->nb[2] && kernel->nb[1] >= kernel->nb[0]);
        ggml_compute_forward_conv_2d_dw_cwhn(params, src, kernel, dst, p);
    } else {
        GGML_ABORT("non-contiguous memory layout not supported");
    }
}

// ggml_compute_forward_pool_1d_ksp
static void ggml_compute_forward_pool_1d_ksp(
        const ggml_compute_params * params,
        const ggml_op_pool op,
        const int k,
        const int s,
        const int p,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int64_t IW = src->ne[0];
    const int64_t OW = dst->ne[0];

    const int64_t nr = ggml_nrows(src);

    for (int64_t ir = 0; ir < nr; ++ir) {
        const char * srow_bytes =            (const char *) src->data + ir * src->nb[1];
        float      * drow       = (float *) ((      char *) dst->data + ir * dst->nb[1]);

        for (int64_t ow = 0; ow < OW; ++ow) {
            float res = 0;
            switch (op) {
                case GGML_OP_POOL_AVG: res = 0.0f;     break;
                case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            int count = 0;
            const int base = (int) ow * s - p;

            for (int ki = 0; ki < k; ++ki) {
                const int j = base + ki;
                if (j < 0 || j >= (int) IW) {
                    continue;
                }

                float v;
                if (src->type == GGML_TYPE_F32) {
                    v = ((const float *) srow_bytes)[j];
                } else {
                    v = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) srow_bytes)[j]);
                }

                switch (op) {
                    case GGML_OP_POOL_AVG: res += v;                break;
                    case GGML_OP_POOL_MAX: res =  std::max(v, res); break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                ++count;
            }

            switch (op) {
                case GGML_OP_POOL_AVG: res = (count > 0) ? (res / count) : 0.0f; break;
                case GGML_OP_POOL_MAX:                                           break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            drow[ow] = res;
        }
    }
}

// ggml_compute_forward_pool_1d

void ggml_compute_forward_pool_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    ggml_compute_forward_pool_1d_ksp(params, op, k0, s0, p0, dst);
}

// ggml_compute_forward_pool_2d

void ggml_compute_forward_pool_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;

    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];
    const char * cdata = (const char*)src->data;
    const char * const data_end = cdata + ggml_nbytes(src);

    const int64_t px = dst->ne[0];
    const int64_t py = dst->ne[1];
    const int64_t pa = px * py;

    float * dplane = (float *)dst->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            float * const drow = dplane + oy * px;
            float * const out  = drow;

            for (int ox = 0; ox < px; ++ox) {
                float res = 0;
                switch (op) {
                    case GGML_OP_POOL_AVG: res = 0;        break;
                    case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                for (int ky = 0; ky < k1; ++ky) {
                    if (iy + ky < 0 || iy + ky >= src->ne[1]) {
                        continue;
                    }

                    const void * srow = (const void *)(cdata + src->nb[1] * (iy + ky));
                    for (int kx = 0; kx < k0; ++kx) {
                        int j = ix + kx;
                        if (j < 0 || j >= src->ne[0]) {
                            continue;
                        }

                        const float srow_j = (src->type == GGML_TYPE_F32) ? ((const float*)srow)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t*)srow)[j]);
                        switch (op) {
                            case GGML_OP_POOL_AVG: res += srow_j;                break;
                            case GGML_OP_POOL_MAX: res =  std::max(srow_j, res); break;
                            case GGML_OP_POOL_COUNT:               GGML_ABORT("fatal error");
                        }
                    }
                }
                switch (op) {
                    case GGML_OP_POOL_AVG:           res /= ka; break;
                    case GGML_OP_POOL_MAX:                      break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                out[ox] = res;
            }
        }

        cdata  += src->nb[2];
        dplane += pa;
    }
}

// ggml_compute_forward_pool_2d_back

void ggml_compute_forward_pool_2d_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * dstf = dst->src[1]; // forward tensor of dst

    assert(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];

    char       * cdata  = (char       *) dst->data;
    const char * cdataf = (const char *) dstf->data;
    const char * const data_end = cdata + ggml_nbytes(dst);

    GGML_ASSERT(params->ith == 0);
    memset(cdata, 0, ggml_nbytes(dst));

    const int64_t px = src->ne[0];
    const int64_t py = src->ne[1];
    const int64_t pa = px * py;

    const float * splane = (const float *) src->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            const float * const srow = splane + oy * px;
            for (int ox = 0; ox < px; ++ox) {
                const float grad0 = srow[ox];

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                if (op == GGML_OP_POOL_MAX) {
                    float maxval = -FLT_MAX;
                    int kxmax = -1;
                    int kymax = -1;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        const void * drowf = (const void *)(cdataf + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            const float val = dst->type == GGML_TYPE_F32 ?
                                ((const float *) drowf)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drowf)[j]);
                            if (val <= maxval) {
                                continue;
                            }

                            maxval = val;
                            kxmax = kx;
                            kymax = ky;
                        }
                    }

                    if (kxmax == -1 || kymax == -1) {
                        continue;
                    }

                    void * drow = (void *)(cdata + dst->nb[1] * (iy + kymax));
                    const int j = ix + kxmax;
                    if (dst->type == GGML_TYPE_F32) {
                        ((float *) drow)[j] += grad0;
                    } else {
                        ((ggml_fp16_t *) drow)[j] = GGML_CPU_FP32_TO_FP16(grad0 + GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drow)[j]));
                    }
                } else if (op == GGML_OP_POOL_AVG) {
                    const float grad = grad0 / ka;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        void * drow = (void *)(cdata + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            if (dst->type == GGML_TYPE_F32) {
                                ((float *) drow)[j] += grad;
                            } else {
                                ((ggml_fp16_t *) drow)[j] += GGML_CPU_FP32_TO_FP16(grad);
                            }
                        }
                    }
                } else {
                    GGML_ASSERT(false);
                }
            }
        }

        cdata  += dst->nb[2];
        cdataf += dst->nb[2];
        splane += pa;
    }
}

// ggml_compute_forward_upscale

static void ggml_compute_forward_upscale_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float sf0 = (float)ne0/src0->ne[0];
    float sf1 = (float)ne1/src0->ne[1];
    float sf2 = (float)ne2/src0->ne[2];
    float sf3 = (float)ne3/src0->ne[3];
    float pixel_offset = 0.5f;

    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    if (mode == GGML_SCALE_MODE_NEAREST) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const int64_t i01 = i1 / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const int64_t i00 = i0 / sf0;

                        const float * x = (float *)((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              float * y = (float *)((char *)  dst->data +  i0*nb0  +  i1*nb1  +  i2*nb2  +  i3*nb3);

                        *y = *x;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        // Similar to F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)
        // https://github.com/pytorch/pytorch/blob/8871ff29b743948d1225389d5b7068f37b22750b/aten/src/ATen/native/cpu/UpSampleKernel.cpp
        auto triangle_filter = [](float x) -> float {
            return std::max(1.0f - fabsf(x), 0.0f);
        };

        // support and invscale, minimum 1 pixel for bilinear
        const float support1  = std::max(1.0f, 1.0f / sf1);
        const float invscale1 = 1.0f / support1;
        const float support0  = std::max(1.0f, 1.0f / sf0);
        const float invscale0 = 1.0f / support0;

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float) i1 + pixel_offset) / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float) i0 + pixel_offset) / sf0;

                        // the range of source pixels that contribute
                        const int64_t x_min = std::max<int64_t>(x - support0 + pixel_offset, 0);
                        const int64_t x_max = std::min<int64_t>(x + support0 + pixel_offset, ne00);
                        const int64_t y_min = std::max<int64_t>(y - support1 + pixel_offset, 0);
                        const int64_t y_max = std::min<int64_t>(y + support1 + pixel_offset, ne01);

                        // bilinear filter with antialiasing
                        float val = 0.0f;
                        float total_weight = 0.0f;

                        for (int64_t sy = y_min; sy < y_max; sy++) {
                            const float weight_y = triangle_filter((sy - y + pixel_offset) * invscale1);

                            for (int64_t sx = x_min; sx < x_max; sx++) {
                                const float weight_x = triangle_filter((sx - x + pixel_offset) * invscale0);
                                const float weight = weight_x * weight_y;

                                if (weight <= 0.0f) {
                                    continue;
                                }

                                const float pixel = *(const float *)((const char *)src0->data + sx*nb00 + sy*nb01 + i02*nb02 + i03*nb03);
                                val += pixel * weight;
                                total_weight += weight;
                            }
                        }

                        if (total_weight > 0.0f) {
                            val /= total_weight;
                        }

                        float * dst_ptr = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *dst_ptr = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    int64_t y0 = (int64_t)floorf(y);
                    int64_t y1 = y0 + 1;

                    y0 = std::max(int64_t(0), std::min(y0, ne01 - 1));
                    y1 = std::max(int64_t(0), std::min(y1, ne01 - 1));

                    float dy = y - (float)y0;
                    dy = std::max(0.0f, std::min(dy, 1.0f));

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        int64_t x0 = (int64_t)floorf(x);
                        int64_t x1 = x0 + 1;

                        x0 = std::max(int64_t(0), std::min(x0, ne00 - 1));
                        x1 = std::max(int64_t(0), std::min(x1, ne00 - 1));

                        float dx = x - (float)x0;
                        dx = std::max(0.0f, std::min(dx, 1.0f));

                        // fetch the four surrounding pixel values and interpolate
                        const float a = *(const float *)((const char *)src0->data + x0*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float b = *(const float *)((const char *)src0->data + x1*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float c = *(const float *)((const char *)src0->data + x0*nb00 + y1*nb01 + i02*nb02 + i03*nb03);
                        const float d = *(const float *)((const char *)src0->data + x1*nb00 + y1*nb01 + i02*nb02 + i03*nb03);

                        const float val = a*(1 - dx)*(1 - dy) + b*dx*(1 - dy) + c*(1 - dx)*dy + d*dx*dy;

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        // https://en.wikipedia.org/wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
        const float a = -0.75f; // use alpha = -0.75 (same as PyTorch)
        auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
        auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
        auto bicubic = [=](float p0, float p1, float p2, float p3, float x) {
            const float w0 = weight2(x + 1);
            const float w1 = weight1(x + 0);
            const float w2 = weight1(1 - x);
            const float w3 = weight2(2 - x);
            return p0*w0 + p1*w1 + p2*w2 + p3*w3;
        };

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    const int64_t y0 = (int64_t)floorf(y);
                    const float dy = y - (float)y0;

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        const int64_t x0 = (int64_t)floorf(x);
                        const float dx = x - (float)x0;

                        auto p = [=](int64_t x_off, int64_t y_off) -> float {
                            int64_t i00 = std::max(int64_t(0), std::min(x0 + x_off, ne00 - 1));
                            int64_t i01 = std::max(int64_t(0), std::min(y0 + y_off, ne01 - 1));
                            return *(const float *)((const char *)src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                        };

                        const float val = bicubic(
                            bicubic(p(-1,-1), p(0,-1), p(1,-1), p(2,-1), dx),
                            bicubic(p(-1, 0), p(0, 0), p(1, 0), p(2, 0), dx),
                            bicubic(p(-1, 1), p(0, 1), p(1, 1), p(2, 1), dx),
                            bicubic(p(-1, 2), p(0, 2), p(1, 2), p(2, 2), dx), dy);

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else {
        GGML_ABORT("unsupported upscale mode");
    }
}

void ggml_compute_forward_upscale(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_upscale_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_pad

template<bool circular_t>
static void ggml_compute_forward_pad_f32(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float * dst_ptr = (float *) dst->data;
    const int32_t lp0 = ggml_get_op_params_i32(dst, 0);
    const int32_t rp0 = ggml_get_op_params_i32(dst, 1);
    const int32_t lp1 = ggml_get_op_params_i32(dst, 2);
    const int32_t rp1 = ggml_get_op_params_i32(dst, 3);
    const int32_t lp2 = ggml_get_op_params_i32(dst, 4);
    const int32_t rp2 = ggml_get_op_params_i32(dst, 5);
    const int32_t lp3 = ggml_get_op_params_i32(dst, 6);
    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    const int64_t nrows = ne1 * ne2 * ne3;
    const bool src_row_contig = src0->nb[0] == sizeof(float);

    for (int64_t row = ith; row < nrows; row += nth) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / (ne1 * ne2);

        float * dst_row = dst_ptr + row * ne0;

        if constexpr (circular_t) {
            // circular padding wraps around on a torus
            const int64_t src_i1 = ggml_wrap_around(i1 - lp1, ne01);
            const int64_t src_i2 = ggml_wrap_around(i2 - lp2, ne02);
            const int64_t src_i3 = ggml_wrap_around(i3 - lp3, ne03);

            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int64_t src_i0 = ggml_wrap_around(i0 - lp0, ne00);
                dst_row[i0] = *(const float *)((const char *) src0->data + src_i3*nb03 + src_i2*nb02 + src_i1*nb01 + src_i0*nb00);
            }
        } else {
            const bool interior = (i1 >= lp1 && i1 < ne1 - rp1)
                               && (i2 >= lp2 && i2 < ne2 - rp2)
                               && (i3 >= lp3 && i3 < ne3 - rp3);
            if (!interior) {
                memset(dst_row, 0, ne0 * sizeof(float));
                continue;
            }

            const char * src_row = (const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01;

            if (src_row_contig && lp0 >= 0 && rp0 >= 0) {
                memset(dst_row, 0, lp0 * sizeof(float));
                memcpy(dst_row + lp0, src_row, ne00 * sizeof(float));
                memset(dst_row + lp0 + ne00, 0, rp0 * sizeof(float));
            } else {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    if (i0 >= lp0 && i0 < ne0 - rp0) {
                        dst_row[i0] = *(const float *)(src_row + (i0 - lp0)*nb00);
                    } else {
                        dst_row[i0] = 0.0f;
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_pad(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const bool circular = (bool) ggml_get_op_params_i32(dst, 8);
    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (circular) {
                    ggml_compute_forward_pad_f32<true>(params, dst);
                } else {
                    ggml_compute_forward_pad_f32<false>(params, dst);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_pad_reflect_1d

void ggml_compute_forward_pad_reflect_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const int32_t * opts = (const int32_t *) dst->op_params;
    const int p0 = opts[0];
    const int p1 = opts[1];

    GGML_TENSOR_UNARY_OP_LOCALS

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                float * left  = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 +         p0*nb0);
                float * right = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 + (ne0-p1-1)*nb0);

                ggml_vec_cpy_f32(ne00, left, (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

                for (int i0 = 1; i0 <= p0; i0++) { left[-i0] = left[i0];   }
                for (int i0 = 1; i0 <= p1; i0++) { right[i0] = right[-i0]; }
            }
        }
    }
}

// ggml_compute_forward_roll

static int64_t ggml_wrap_index(int64_t i, int64_t ne) {
    if (i < 0) {
        return i + ne;
    } else if (i >= ne) {
        return i - ne;
    }
    return i;
}

static void ggml_compute_forward_roll_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const float * src_data = (const float *) src0->data;
    float * dst_data = (float *) dst->data;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int s1 = ggml_get_op_params_i32(dst, 1);
    const int s2 = ggml_get_op_params_i32(dst, 2);
    const int s3 = ggml_get_op_params_i32(dst, 3);

    const int64_t total = ne1 * ne2 * ne3;
    const int64_t per_thread = (total + params->nth) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end   = std::min(start + per_thread, total);

    for (int64_t i = start; i < end; ++i) {
        const int64_t i1 = i % ne1;
        const int64_t i2 = (i / ne1) % ne2;
        const int64_t i3 = i / (ne2 * ne1);
        float * dst_row = dst_data + (i3*nb3 + i2*nb2 + i1*nb1) / sizeof(float);

        const int64_t i01 = ggml_wrap_index(i1 - s1, ne01);
        const int64_t i02 = ggml_wrap_index(i2 - s2, ne02);
        const int64_t i03 = ggml_wrap_index(i3 - s3, ne03);
        const float * src_row = src_data + (i03*nb03 + i02*nb02 + i01*nb01) / sizeof(float);

        const int64_t s = ggml_wrap_index(-s0, ne00);
        const int64_t n = ne00 - s;
        ggml_vec_cpy_f32(n, dst_row,     src_row + s);
        ggml_vec_cpy_f32(s, dst_row + n, src_row);
    }
}

void ggml_compute_forward_roll(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_roll_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_arange

static void ggml_compute_forward_arange_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const float start = ggml_get_op_params_f32(dst, 0);
    const float stop  = ggml_get_op_params_f32(dst, 1);
    const float step  = ggml_get_op_params_f32(dst, 2);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    GGML_ASSERT(ggml_nelements(dst) == steps);

    for (int64_t i = ith; i < steps; i+= nth) {
        float value = start + step * i;
        ((float *)dst->data)[i] = value;
    }
}

void ggml_compute_forward_arange(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_arange_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_timestep_embedding_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int dim = ggml_get_op_params_i32(dst, 0);
    const int max_period = ggml_get_op_params_i32(dst, 1);

    int half = dim / 2;

    for (int64_t i = 0; i < ne00; i++) {
        float * embed_data = (float *)((char *)  dst->data +  i*nb1);
        for (int64_t j = ith; j < half; j += nth) {
            float timestep = ((float *)src0->data)[i];
            float freq = (float)expf(-logf(max_period) * j / half);
            float arg = timestep * freq;
            embed_data[j] = cosf(arg);
            embed_data[j + half] = sinf(arg);
        }
        if (dim % 2 != 0 && ith == 0) {
            embed_data[2 * half] = 0.f;
        }
    }
}

void ggml_compute_forward_timestep_embedding(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_timestep_embedding_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argsort

template<enum ggml_sort_order order>
struct cmp_argsort {
    const float * data;
    // Equal values resolve to the LOWER index (a total order: std::sort is not stable, so without the index the order of ties was whatever introsort
    // left). DeepSeek V4 selects its indexer / router top-k through this op and every tensor-parallel rank must pick the same entries.
    bool operator()(int32_t a, int32_t b) const {
        if constexpr (order == GGML_SORT_ORDER_ASC) {
            return data[a] < data[b] || (data[a] == data[b] && a < b);
        } else {
            return data[a] > data[b] || (data[a] == data[b] && a < b);
        }
    }
};

static void ggml_compute_forward_argsort_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    ggml_sort_order order = (ggml_sort_order) ggml_get_op_params_i32(dst, 0);

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        for (int64_t j = 0; j < ne0; j++) {
            dst_data[j] = j;
        }

        switch (order) {
            case GGML_SORT_ORDER_ASC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_ASC>{src_data});
                break;

            case GGML_SORT_ORDER_DESC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_DESC>{src_data});
                break;

            default:
                GGML_ABORT("invalid sort order");
        }
    }
}

void ggml_compute_forward_argsort(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argsort_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k

struct cmp_top_k {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        return data[a] > data[b];
    }
};

static void ggml_compute_forward_top_k_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    const int top_k = ne0;
    // During warmup / graph reservation, ne00 (source row width) may be < top_k.
    // Return min(top_k, ne00) valid indices and pad the rest with -1 (sentinel).
    const int k_eff = (int) MIN((int64_t)top_k, ne00);

    int32_t * tmp = (int32_t *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        for (int64_t j = 0; j < ne00; j++) {
            tmp[j] = j;
        }

        if (k_eff > 0) {
            std::partial_sort(tmp, tmp + k_eff, tmp + ne00, cmp_top_k{src_data});
        }

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        std::copy(tmp, tmp + k_eff, dst_data);

        // Pad remaining slots with -1 sentinel
        for (int j = k_eff; j < top_k; ++j) {
            dst_data[j] = -1;
        }

        // emphasize that the order is not important
        if (k_eff > 1) {
            std::swap(dst_data[0], dst_data[1]);
        }
    }
}

void ggml_compute_forward_top_k(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_top_k_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k_mask_inplace

static void ggml_compute_forward_top_k_mask_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int k_top  = dst->op_params[0];
    const int64_t ne0 = dst->ne[0];
    const int64_t nr  = ggml_nrows(dst);

    if (k_top >= ne0) {
        return; // no-op: keeping everything
    }

    const int ith = params->ith;
    const int nth = params->nth;

    float * scratch = (float *) params->wdata + ne0 * ith;

    for (int64_t r = ith; r < nr; r += nth) {
        float * row = (float *)((char *) dst->data + r * dst->nb[1]);

        memcpy(scratch, row, ne0 * sizeof(float));
        std::nth_element(scratch, scratch + (k_top - 1), scratch + ne0,
                         std::greater<float>());
        const float threshold = scratch[k_top - 1];

        // count values strictly greater than threshold
        int64_t n_gt = 0;
        for (int64_t j = 0; j < ne0; ++j) {
            if (row[j] > threshold) {
                ++n_gt;
            }
        }
        const int64_t ties_to_keep = k_top - n_gt;

        // mask values below threshold, keeping first N ties
        int64_t ties_kept = 0;
        for (int64_t j = 0; j < ne0; ++j) {
            if (row[j] > threshold) {
                continue;
            }
            if (row[j] == threshold && ties_kept < ties_to_keep) {
                ++ties_kept;
                continue;
            }
            row[j] = -INFINITY;
        }
    }
}

static void ggml_compute_forward_top_k_mask_inplace(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_top_k_mask_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_compute_forward_moe_spec_mask(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    if (params->ith != 0) {
        return;
    }

    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t E = src0->ne[0];
    const int64_t T = src0->ne[1];
    const int32_t budget      = ggml_get_op_params_i32(dst, 0);
    const int32_t n_protected = ggml_get_op_params_i32(dst, 1);
    const int32_t k_used      = ggml_get_op_params_i32(dst, 2);

    if (E <= 0 || T <= 0) {
        return;
    }

    if (budget <= 0 || budget >= E || T <= 1) {
        for (int64_t t = 0; t < T; ++t) {
            const float * srow = (const float *)((const char *) src0->data + t * src0->nb[1]);
            float       * drow = (float       *)((char       *) dst->data  + t * dst->nb[1]);
            memcpy(drow, srow, (size_t) E * sizeof(float));
        }
        return;
    }

    std::vector<uint8_t> prot((size_t) E, 0);
    std::vector<int32_t> idx((size_t) E);

    const int64_t P = std::min<int64_t>(std::max<int32_t>(0, n_protected), T);
    const int64_t K = std::min<int64_t>(std::max<int32_t>(0, k_used), E);

    for (int64_t t = 0; t < P; ++t) {
        const float * srow = (const float *)((const char *) src0->data + t * src0->nb[1]);
        for (int64_t e = 0; e < E; ++e) idx[(size_t) e] = (int32_t) e;
        std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
            if (srow[a] != srow[b]) return srow[a] > srow[b];
            return a < b;
        });
        for (int64_t k = 0; k < K; ++k) {
            prot[(size_t) idx[(size_t) k]] = 1;
        }
    }

    std::vector<float> score((size_t) E, 0.0f);
    for (int64_t e = 0; e < E; ++e) {
        float acc = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            const float * srow = (const float *)((const char *) src0->data + t * src0->nb[1]);
            acc += srow[e];
        }
        if (prot[(size_t) e]) {
            acc += 1.0e6f;
        }
        score[(size_t) e] = acc;
        idx[(size_t) e]   = (int32_t) e;
    }

    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        if (score[(size_t) a] != score[(size_t) b]) return score[(size_t) a] > score[(size_t) b];
        return a < b;
    });

    std::vector<uint8_t> keep((size_t) E, 0);
    for (int32_t r = 0; r < budget; ++r) {
        keep[(size_t) idx[(size_t) r]] = 1;
    }

    for (int64_t t = 0; t < T; ++t) {
        const float * srow = (const float *)((const char *) src0->data + t * src0->nb[1]);
        float       * drow = (float       *)((char       *) dst->data  + t * dst->nb[1]);
        for (int64_t e = 0; e < E; ++e) {
            drow[e] = keep[(size_t) e] ? srow[e] : -INFINITY;
        }
    }
}

// ggml_compute_forward_sparse_attn

// Helper to read a single KV element of a row as float, handling F16/F32/Q4_0.
// `row_base` points at the start of the row; `d` is the logical element index
// within the row (not a byte offset). For block-quantized formats this hides
// the block math from callers.
static inline float kv_read_f32(const char * row_base, int64_t d, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        ggml_fp16_t val;
        memcpy(&val, row_base + d * sizeof(ggml_fp16_t), sizeof(val));
        return GGML_FP16_TO_FP32(val);
    }
    if (type == GGML_TYPE_F32) {
        float val;
        memcpy(&val, row_base + d * sizeof(float), sizeof(val));
        return val;
    }
    if (type == GGML_TYPE_Q4_0) {
        const int64_t b     = d / QK4_0;
        const int     local = (int)(d % QK4_0);
        const int     iqs   = local & 0x0F;             // 0..15
        const bool    hi    = (local & 0x10) != 0;
        const block_q4_0 * blk = (const block_q4_0 *)(row_base + b * sizeof(block_q4_0));
        const int vui = blk->qs[iqs];
        const int q   = hi ? (vui >> 4) : (vui & 0xF);
        return ((float)(q - 8)) * GGML_FP16_TO_FP32(blk->d);
    }
    GGML_ABORT("kv_read_f32: unsupported KV type");
}

static void ggml_compute_forward_sparse_attn_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * indices = dst->src[3];
    const ggml_tensor * mask    = dst->src[4];  // optional, may be NULL

    // q:       [D_k, n_tokens, n_head,    n_stream]  (F32)
    // k:       [D_k, n_kv,     n_head_kv, n_stream]  (F32 or F16)
    // v:       [D_v, n_kv,     n_head_kv, n_stream]  (F32 or F16)
    // indices: [K,   n_tokens, n_head,    n_stream]
    // mask:    [n_kv, n_tokens, 1,        n_stream]  (F32 or F16, optional)
    // dst:     [D_v, n_tokens, n_head,    n_stream]

    const int64_t DK   = q->ne[0];
    const int64_t DV   = v->ne[0];
    const int64_t K    = indices->ne[0];
    const int64_t n_kv = k->ne[1];

    const ggml_type kv_type = k->type;

    float scale = 1.0f;
    memcpy(&scale, (float *) dst->op_params, sizeof(float));

    // GQA broadcast factor
    const int64_t n_head    = q->ne[2];
    const int64_t n_head_kv = k->ne[2];
    const int64_t gqa_ratio = n_head / n_head_kv;

    const int ith = params->ith;
    const int nth = params->nth;

    // Total work items: n_tokens * n_head * n_stream
    const int64_t nr = q->ne[1] * q->ne[2] * q->ne[3];

    // Per-thread scratch: K scores + D_v accumulator
    float * scratch = (float *) params->wdata + (K + DV) * ith;

    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t n_tok_head = q->ne[1] * q->ne[2];
        const int64_t is = ir / n_tok_head;                        // stream
        const int64_t ih = (ir - is * n_tok_head) / q->ne[1];     // head
        const int64_t it = ir - is * n_tok_head - ih * q->ne[1];  // token

        const int64_t ih_kv = ih / gqa_ratio;  // GQA: map query head to KV head

        const float   * pq   = (const float   *)((char *) q->data       + it * q->nb[1]       + ih * q->nb[2]       + is * q->nb[3]);
        const int32_t * pidx = (const int32_t *)((char *) indices->data  + it * indices->nb[1] + ih * indices->nb[2] + is * indices->nb[3]);

        // Mask base pointer for this (it, s). Mask is broadcast across heads (ne[2]=1).
        const char * mask_base = nullptr;
        ggml_type    mask_type = GGML_TYPE_F32;
        if (mask) {
            mask_base = (const char *) mask->data + it * mask->nb[1] + is * mask->nb[3];
            mask_type = mask->type;
        }


        float * scores = scratch;
        float * VKQ    = scratch + K;

        // Phase 1: compute K dot products (handles F16/F32 K via stride-based addressing)
        for (int64_t j = 0; j < K; ++j) {
            const int32_t idx = pidx[j];
            // Sentinel -1 or out-of-range: treat as invalid
            if (idx < 0 || idx >= n_kv) {
                scores[j] = -INFINITY;
                continue;
            }
            const char * pk_base = (const char *) k->data + idx * k->nb[1] + ih_kv * k->nb[2] + is * k->nb[3];
            float s = 0.0f;
            if (kv_type == GGML_TYPE_F32) {
                const float * pk = (const float *) pk_base;
                for (int64_t d = 0; d < DK; ++d) {
                    s += pq[d] * pk[d];
                }
            } else {
                for (int64_t d = 0; d < DK; ++d) {
                    s += pq[d] * kv_read_f32(pk_base, d, kv_type);
                }
            }
            float score = s * scale;
            if (mask_base) {
                // Mask stride 0 is in element size; read at position idx.
                const float m = (mask_type == GGML_TYPE_F16)
                    ? GGML_FP16_TO_FP32(*(const ggml_fp16_t *)(mask_base + idx * mask->nb[0]))
                    : *(const float *)(mask_base + idx * mask->nb[0]);
                score += m;
            }
            scores[j] = score;
        }

        // Phase 2: softmax over K scores
        float max_s = -INFINITY;
        for (int64_t j = 0; j < K; ++j) {
            if (scores[j] > max_s) max_s = scores[j];
        }

        float sum = 0.0f;
        for (int64_t j = 0; j < K; ++j) {
            scores[j] = (scores[j] == -INFINITY) ? 0.0f : expf(scores[j] - max_s);
            sum += scores[j];
        }

        const float inv_sum = (sum > 0.0f) ? 1.0f / sum : 0.0f;
        for (int64_t j = 0; j < K; ++j) {
            scores[j] *= inv_sum;
        }

        // Phase 3: weighted sum of V (handles F16/F32 V)
        memset(VKQ, 0, DV * sizeof(float));
        for (int64_t j = 0; j < K; ++j) {
            if (scores[j] == 0.0f) continue;
            const int32_t idx = pidx[j];
            if (idx < 0 || idx >= (int32_t)v->ne[1]) continue;
            const char * pv_base = (const char *) v->data + idx * v->nb[1] + ih_kv * v->nb[2] + is * v->nb[3];
            if (kv_type == GGML_TYPE_F32) {
                const float * pv = (const float *) pv_base;
                for (int64_t d = 0; d < DV; ++d) {
                    VKQ[d] += scores[j] * pv[d];
                }
            } else {
                for (int64_t d = 0; d < DV; ++d) {
                    VKQ[d] += scores[j] * kv_read_f32(pv_base, d, kv_type);
                }
            }
        }

        // Write output
        float * out = (float *)((char *) dst->data + it * dst->nb[1] + ih * dst->nb[2] + is * dst->nb[3]);
        memcpy(out, VKQ, DV * sizeof(float));
    }
}

void ggml_compute_forward_sparse_attn(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sparse_attn_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("sparse_attn: unsupported type");
            }
    }
}

// ggml_compute_forward_sketch_topk

// CPU reference for the fused score+top-K op. Computes the streaming score
// (sk^T @ sq + mask) per position and selects the top-K via std::partial_sort
// on a per-(token, head, stream) basis. The GPU kernel uses radix selection
// without materializing the full score vector; this CPU impl materializes it
// to keep the code simple — performance isn't the goal for the CPU path.
static void ggml_compute_forward_sketch_topk_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * sk   = dst->src[0];   // [d_sketch, n_kv,     n_head_kv, n_stream]  F32
    const ggml_tensor * sq   = dst->src[1];   // [d_sketch, n_tokens, n_head,    n_stream]  F32
    const ggml_tensor * mask = dst->src[2];   // [n_kv,     n_tokens, 1,         n_stream]  F32/F16, optional

    GGML_ASSERT(sk->type == GGML_TYPE_F32);
    GGML_ASSERT(sq->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);

    const int64_t d_sketch  = sk->ne[0];
    const int64_t n_kv      = sk->ne[1];
    const int64_t n_head_kv = sk->ne[2];
    const int64_t n_tokens  = sq->ne[1];
    const int64_t n_head    = sq->ne[2];
    const int64_t n_stream  = sq->ne[3];
    const int64_t k_top     = dst->ne[0];
    const int64_t gqa_ratio = n_head / n_head_kv;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = n_tokens * n_head * n_stream;

    // Per-thread scratch: n_kv scores + n_kv int indices for partial_sort.
    // Lay out as bytes since the int and float regions live side-by-side.
    char * scratch_base = (char *) params->wdata + ith * (n_kv * (sizeof(float) + sizeof(int32_t)));
    float   * scratch   = (float   *) scratch_base;
    int32_t * idx_buf   = (int32_t *) (scratch_base + n_kv * sizeof(float));

    const ggml_type mask_type = mask ? mask->type : GGML_TYPE_F32;
    const size_t    mask_es   = mask ? ggml_type_size(mask_type) : 0;

    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t n_tok_head = n_tokens * n_head;
        const int64_t is = ir / n_tok_head;
        const int64_t rem = ir - is * n_tok_head;
        const int64_t ih = rem / n_tokens;
        const int64_t it = rem - ih * n_tokens;
        const int64_t ih_kv = ih / gqa_ratio;

        // Q sketch projection for this (token, head, stream)
        const float * psq = (const float *)((const char *) sq->data
                                            + it * sq->nb[1]
                                            + ih * sq->nb[2]
                                            + is * sq->nb[3]);

        const char * mask_base = nullptr;
        if (mask) {
            mask_base = (const char *) mask->data + it * mask->nb[1] + is * mask->nb[3];
        }

        // Compute n_kv scores: dot(sk[:, p, ih_kv, is], psq) + mask[p, it, 0, is]
        for (int64_t p = 0; p < n_kv; ++p) {
            const float * psk = (const float *)((const char *) sk->data
                                                + p     * sk->nb[1]
                                                + ih_kv * sk->nb[2]
                                                + is    * sk->nb[3]);
            float dot = 0.0f;
            for (int64_t d = 0; d < d_sketch; ++d) {
                dot += psk[d] * psq[d];
            }
            if (mask_base) {
                float m;
                if (mask_type == GGML_TYPE_F16) {
                    m = GGML_FP16_TO_FP32(*(const ggml_fp16_t *)(mask_base + p * mask->nb[0]));
                } else {
                    m = *(const float *)(mask_base + p * mask->nb[0]);
                }
                dot += m;
            }
            scratch[p] = dot;
            idx_buf[p] = (int32_t) p;
        }

        // Top-K via partial_sort on indices, sorted by score (descending).
        const int k_eff = (int) std::min<int64_t>(k_top, n_kv);
        struct cmp {
            const float * data;
            bool operator()(int32_t a, int32_t b) const { return data[a] > data[b]; }
        };
        std::partial_sort(idx_buf, idx_buf + k_eff, idx_buf + n_kv, cmp{scratch});

        int32_t * out = (int32_t *)((char *) dst->data
                                    + it * dst->nb[1]
                                    + ih * dst->nb[2]
                                    + is * dst->nb[3]);
        for (int64_t i = 0; i < k_eff; ++i) {
            out[i] = idx_buf[i];
        }
        // Pad sentinels for the (k_top > n_kv) edge case (warmup, very small caches).
        for (int64_t i = k_eff; i < k_top; ++i) {
            out[i] = -1;
        }
        (void) mask_es;
    }
}

void ggml_compute_forward_sketch_topk(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_compute_forward_sketch_topk_f32(params, dst);
            break;
        default:
            GGML_ABORT("sketch_topk: unsupported sk type");
    }
}

// ggml_compute_forward_flash_attn_ext

static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1,
        int64_t ic_start, int64_t ic_end,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    // src[5] is kv_rows (I32) for sparse FA or LSE output (F32) for training backward
    const ggml_tensor * kv_rows = (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32) ? dst->src[5] : nullptr;
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const ggml_tensor * k_exact   = dst->src[8];
    const ggml_tensor * v_exact   = dst->src[9];
    const ggml_tensor * exact_map = dst->src[10];
    const bool has_kv_exact       = (k_exact != nullptr && v_exact != nullptr && exact_map != nullptr);

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    const int64_t n_bins = bias ? bias->ne[0] : 0;

    // parallelize by q rows using ggml_vec_dot_f32

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    GGML_ASSERT((                            q_to_vec_dot) && "fattn: unsupported K-type");
    GGML_ASSERT((v->type == GGML_TYPE_F32 || v_to_float  ) && "fattn: unsupported V-type");

    int ith = params->ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S = 0.0f;      // sum
        float M = -INFINITY; // maximum KQ value

        float       * VKQ32 = (float       *) params->wdata + ith*(1*DK + 2*DV + CACHE_LINE_SIZE_F32); // FP32 VKQ accumulator
        float       * V32   =                 (VKQ32 + 1*DV); // (temporary) FP32 V buffer
        ggml_fp16_t * Q_q   = (ggml_fp16_t *) (VKQ32 + 2*DV); // (temporary) buffer for Q converted to quantized/FP16

        memset(VKQ32, 0, DV*sizeof(float));

        const ggml_fp16_t * mp = mask ? (ggml_fp16_t *)((char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]) : NULL;

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3));
        q_to_vec_dot(pq, Q_q, DK);

        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;
        const int32_t * emap = has_kv_exact ? (const int32_t *) ((const char *) exact_map->data + (iq3 % exact_map->ne[1])*exact_map->nb[1]) : nullptr;

        // bias rows of this query and head, queries of all streams are flattened
        const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
        const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1)*bias_idxs->nb[1]) : nullptr;

        // online softmax / attention
        // loop over n_kv and n_head_kv
        // ref: https://arxiv.org/pdf/2112.05682.pdf

        for (int64_t ic = ic_start; ic < ic_end; ++ic) {
            float mv = mp ? GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
            if (bias_row) {
                GGML_ASSERT(bins[ic] >= 0 && bins[ic] < n_bins);
                mv += bias_row[bins[ic]];
            }
            mv *= slope;
            if (mv == -INFINITY) {
                continue;
            }

            const int64_t ik1 = rows ? rows[ic] : ic;
            if (ik1 < 0) {
                continue;
            }

            const int32_t ex_slot = (emap && ik1 < exact_map->ne[0]) ? emap[ik1] : -1;
            const bool use_exact  = has_kv_exact && ex_slot >= 0 && ex_slot < k_exact->ne[1] && ex_slot < v_exact->ne[1];

            float s; // KQ value

            if (use_exact) {
                const ggml_fp16_t * ke_ptr = (const ggml_fp16_t *) ((const char *) k_exact->data +
                        ex_slot*k_exact->nb[1] + ik2*k_exact->nb[2] + (ik3 % k_exact->ne[3])*k_exact->nb[3]);
                double s_acc = 0.0;
                for (int64_t j = 0; j < DK; ++j) {
                    s_acc += (double) pq[j] * (double) GGML_CPU_FP16_TO_FP32(ke_ptr[j]);
                }
                s = (float) s_acc;
            } else {
                const char * k_data = (const char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3);
                kq_vec_dot(DK, &s, 0, k_data, 0, Q_q, 0, 1);
            }

            s = s*scale; // scale KQ value

            if (logit_softcap != 0.0f) {
                s = logit_softcap*tanhf(s);
            }

            s += mv; // apply mask

            const float Mold = M;

            float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
            float vs = 1.0f; // post-softmax KQ value, expf(s - M)

            const char * v_data = ((const char *) v->data + (ik1*nbv1 + iv2*nbv2 + iv3*nbv3));

            if (s > M) {
                // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                M = s;
                ms = expf(Mold - M);

                // V = V*expf(Mold - M)
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                // no new maximum, ms == 1.0f, vs != 1.0f
                vs = expf(s - M);
            }

            // V += v*expf(s - M)
            if (use_exact) {
                const ggml_fp16_t * ve_ptr = (const ggml_fp16_t *) ((const char *) v_exact->data +
                        ex_slot*v_exact->nb[1] + iv2*v_exact->nb[2] + (iv3 % v_exact->ne[3])*v_exact->nb[3]);
                ggml_vec_mad_f16_f32(DV, VKQ32, ve_ptr, vs);
            } else if (v->type == GGML_TYPE_F16) {
                ggml_vec_mad_f16_f32(DV, VKQ32, (const ggml_fp16_t *) v_data, vs);
            } else if (v_to_float) {
                v_to_float(v_data, V32, DV);
                ggml_vec_mad_f32(DV, VKQ32, V32, vs);
            } else {
                // V is F32
                ggml_vec_mad_f32(DV, VKQ32, (const float *) v_data, vs);
            }

            S = S*ms + vs; // scale and increment sum with partial sum
        }

        // sinks - apply only on the first kv-chunk (1D static [nh] or 2D/3D per-token [nh, n_tps, n_stream])
        if (sinks && ic_start == 0) {
            const int64_t si1 = (sinks->ne[1] == 1)
                ? 0
                : ((sinks->ne[1] == neq1 * neq3 && neq3 > 1 && sinks->ne[2] == 1)
                    ? (iq3 * neq1 + iq1)
                    : (iq1 % sinks->ne[1]));
            const int64_t si2 = (sinks->ne[2] > 1) ? (iq3 % sinks->ne[2]) : 0;
            const float s = *(const float *)((const char *) sinks->data + h * sinks->nb[0] + si1 * sinks->nb[1] + si2 * sinks->nb[2]);

            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M) {
                ms = expf(M - s);
                M = s;
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                vs = expf(s - M);
            }

            S = S*ms + vs;
        }

        if (write_partials) {
            // Write M, S, VKQ to partials for later reduction
            // partials layout: [M, S, VKQ[DV]] per query head
            float * partial = partials + ir * partial_stride;
            partial[0] = M;
            partial[1] = S;
            memcpy(partial + 2, VKQ32, DV * sizeof(float));
        } else {
            // V /= S
            const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
            ggml_vec_scale_f32(DV, VKQ32, S_inv);

            // dst indices
            const int i1 = iq1;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32, nb1);
        }
    }
}

static void ggml_compute_forward_flash_attn_ext_tiled(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const ggml_type k_type = k->type;
    const ggml_type v_type = v->type;
    ggml_to_float_t const k_to_float = ggml_get_type_traits(k_type)->to_float;
    ggml_to_float_t const v_to_float = ggml_get_type_traits(v_type)->to_float;


    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    // with kv_rows the loop runs over the mask columns and reads K/V rows through kv_rows
    const ggml_tensor * kv_rows = (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32) ? dst->src[5] : nullptr;
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const int64_t n_bins = bias ? bias->ne[0] : 0;

    int ir = ir0;
    while (ir < ir1) {
        // q indices for the start of this tile
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        // padding rows are masked, read row 0 for them
        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;
        auto kv_row = [rows](int64_t i) -> int64_t { return rows ? std::max<int32_t>(rows[i], 0) : i; };

        // Number of valid rows in this tile:
        // - limited by tile size (Q_TILE_SZ)
        // - limited by chunk boundary (ir1 - ir)
        // - limited by head boundary (neq1 - iq1) to avoid crossing into next head
        const int tile_rows = MIN(Q_TILE_SZ, MIN((int)(ir1 - ir), (int)(neq1 - iq1)));
        GGML_ASSERT(tile_rows > 0);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S[Q_TILE_SZ];
        float M[Q_TILE_SZ];

        for (int i = 0 ; i < Q_TILE_SZ; ++i) {
            S[i] = 0.;
            M[i] = -INFINITY;
        }

        // Per-thread scratch layout:
        // Q_q:    Q_TILE_SZ * DK (converted Q tile — F32 for GEMM, KV type for scalar)
        // KQ:     Q_TILE_SZ * KV_TILE_SZ (attention scores in float)
        // mask:   Q_TILE_SZ * KV_TILE_SZ (mask in float)
        // VKQ32:  Q_TILE_SZ * DV (FP32 output accumulator)
        // V32:    KV_TILE_SZ * DV (F32 buffer for V tile)
        // K_f32:  KV_TILE_SZ * DK (F32 buffer for K tile — GEMM path)
        // k_tmp:  DK (temporary F32 row for dequantizing K)
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + DK + CACHE_LINE_SIZE_F32);

        void  * Q_q    = base;
        float * KQ     = (float *)((char *)base + Q_TILE_SZ * DK * sizeof(float));
        float * mask32 = KQ + Q_TILE_SZ * KV_TILE_SZ;
        float * VKQ32  = mask32 + Q_TILE_SZ * KV_TILE_SZ;
        float * V32    = VKQ32 + Q_TILE_SZ * DV;
        float * K_f32  = V32 + KV_TILE_SZ * DV;
        float * k_tmp  = K_f32 + KV_TILE_SZ * DK;

        memset(VKQ32, 0, tile_rows * DV * sizeof(float));
        memset(mask32, 0, tile_rows * KV_TILE_SZ * sizeof(float));

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        {
            float * Q_f32 = (float *)Q_q;
            for (int tq = 0; tq < tile_rows; tq++) {
                const float * pq = (const float *) ((char *) q->data + ((iq1 + tq)*nbq1 + iq2*nbq2 + iq3*nbq3));
                memcpy(Q_f32 + tq * DK, pq, DK * sizeof(float));
            }
        }

        memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));
        memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));

        for (int64_t ic = 0; ic < n_kv_cols; ic += KV_TILE_SZ) {
            const int kv_tile = (int)std::min((int64_t)KV_TILE_SZ, n_kv_cols - ic);

            bool has_neg_inf = false;

            // skip the tile entirely if all the masks are -inf
            if (mask) {
                bool can_skip = true;
                has_neg_inf = (kv_tile < KV_TILE_SZ);
                for (int tq = 0; tq < tile_rows; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1 + tq)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
                    const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1 + tq)*bias_idxs->nb[1]) : nullptr;
                    for (int tk = 0; tk < kv_tile; tk++) {
                        float m = GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        if (bias_row) {
                            GGML_ASSERT(bins[ic + tk] >= 0 && bins[ic + tk] < n_bins);
                            m += bias_row[bins[ic + tk]];
                        }
                        mask32[tq * KV_TILE_SZ + tk] = slope * m;
                        if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                            can_skip = false;
                        } else {
                            has_neg_inf = true;
                        }
                    }
                    // Pad remaining mask entries with -inf
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }

                if (can_skip) {
                    continue;
                }
            }

            // Pack K tile transposed: K_f32[dk][kv] so KV_TILE is contiguous (SIMD dim)
            // Zero-pad the last tile so the GEMM always operates on KV_TILE_SZ columns
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + kv_row(ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                if (k_type == GGML_TYPE_F16) {
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                } else if (k_type == GGML_TYPE_F32) {
                    const float * k_f32_src = (const float *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                } else {
                    k_to_float(k_data, k_tmp, DK);
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_tmp[dk];
                    }
                }
            }
            memset(KQ, 0, tile_rows * KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, (const float *)Q_q, K_f32, tile_rows, DK, KV_TILE_SZ);
            ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, scale);

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(tile_rows * KV_TILE_SZ, KQ, KQ);
                ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, logit_softcap);
            }

            // Set padded KQ entries to -inf so softmax gives them zero weight
            if (kv_tile < KV_TILE_SZ) {
                for (int tq = 0; tq < tile_rows; tq++) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
            }

            if (mask) {
                const int n_kq = tile_rows * KV_TILE_SZ;
                if (has_neg_inf) {
                    for (int i = 0; i < n_kq; i++) {
                        KQ[i] = (mask32[i] == -INFINITY) ? -INFINITY : KQ[i] + mask32[i];
                    }
                } else {
                    ggml_vec_add_f32(n_kq, KQ, KQ, mask32);
                }
            }

            bool skip[Q_TILE_SZ] = {};

            for (int tq = 0; tq < tile_rows; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                float tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);

                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }

                const float Mold = M[tq];
                const float Mnew = fmaxf(Mold, tile_max);

                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                    S[tq] *= ms;
                }
                M[tq] = Mnew;


                S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }

            // V accumulation: VKQ32 += softmax(KQ) * V
            // Pack V tile to contiguous F32, zero-padded
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * v_data = (const char *)v->data + kv_row(ic + tk)*nbv1 + iv2*nbv2 + iv3*nbv3;
                if (v_type == GGML_TYPE_F16) {
                    ggml_cpu_fp16_to_fp32((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
                } else if (v_type == GGML_TYPE_F32) {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));
                } else {
                    v_to_float(v_data, V32 + tk * DV, DV);
                }
            }
            if (kv_tile < KV_TILE_SZ) {
                memset(V32 + kv_tile * DV, 0, (KV_TILE_SZ - kv_tile) * DV * sizeof(float));
            }
            for (int tq = 0; tq < tile_rows; tq++) {
                if (skip[tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            simd_gemm(VKQ32, KQ, V32, tile_rows, KV_TILE_SZ, DV);
        }

        // sinks (apply only to valid rows in the tile; supports 1D static [nh] or 2D/3D per-token [nh, n_tps, n_stream])
        if (sinks) {
            const int64_t si2 = (sinks->ne[2] > 1) ? (iq3 % sinks->ne[2]) : 0;
            for (int tq = 0; tq < tile_rows; tq++) {
                const int64_t q_row = iq1 + tq;
                const int64_t si1 = (sinks->ne[1] == 1)
                    ? 0
                    : ((sinks->ne[1] == neq1 * neq3 && neq3 > 1 && sinks->ne[2] == 1)
                        ? (iq3 * neq1 + q_row)
                        : (q_row % sinks->ne[1]));
                const float s = *(const float *)((const char *) sinks->data + h * sinks->nb[0] + si1 * sinks->nb[1] + si2 * sinks->nb[2]);

                float ms = 1.0f;
                float vs = 1.0f;

                if (s > M[tq]) {
                    ms = expf(M[tq] - s);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                } else {
                    vs = expf(s - M[tq]);
                }

                S[tq] = S[tq] * ms + vs;
            }
        }

        for (int tq = 0; tq < tile_rows; tq++) {
            // V /= S
            const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);

            // dst indices
            const int i1 = iq1 + tq;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32 + tq * DV, nb1);
        }

        ir += tile_rows;
    }
}

// Reduction function: combines partial results across KV chunks
// Partials layout in wdata: [n_q_heads][n_chunks][2 + DV]
static void ggml_flash_attn_ext_reduce_partials(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t n_chunks,
        const int64_t chunk_size) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t DK        = k->ne[0];
    const int64_t DV        = v->ne[0];
    const int64_t nek1      = k->ne[1];
    const int64_t n_q_heads = q->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t wdata_per_thread = DK + 2*DV + CACHE_LINE_SIZE_F32;
    float *       thread_wdata     = (float *) params->wdata + ith * wdata_per_thread;

    const int64_t partials_offset  = nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);
    const int64_t partial_size     = 2 + DV;
    const float * partials_base    = (const float *) params->wdata + partials_offset;

    // Output layout
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const size_t  nb1 = dst->nb[1];

    // Each thread reduces a subset of query heads
    for (int64_t q_head = ith; q_head < n_q_heads; q_head += nth) {
        float   M_final   = -INFINITY;
        float   S_final   = 0.0f;
        float * VKQ_final = thread_wdata;
        memset(VKQ_final, 0, DV * sizeof(float));

        // Combine partials from all chunks
        for (int64_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            const int64_t ic_start = chunk_idx * chunk_size;
            if (ic_start >= nek1) continue;

            const float * partial   = partials_base + (q_head * n_chunks + chunk_idx) * partial_size;
            const float   M_chunk   = partial[0];
            const float   S_chunk   = partial[1];
            const float * VKQ_chunk = partial + 2;

            if (S_chunk == 0.0f) continue;

            const float M_new     = fmaxf(M_final, M_chunk);
            const float scale_old = expf(M_final - M_new);
            const float scale_new = expf(M_chunk - M_new);

            for (int64_t d = 0; d < DV; ++d) {
                VKQ_final[d] = VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new;
            }
            S_final = S_final * scale_old + S_chunk * scale_new;
            M_final = M_new;
        }

        // Normalize and write to output
        if (S_final != 0.0f) {
            const float S_inv = 1.0f / S_final;
            ggml_vec_scale_f32(DV, VKQ_final, S_inv);
        }
        // iq1=0, iq3=0 for decode
        memcpy((char *) dst->data + (0*ne2*ne1 + q_head + 0*ne1)*nb1, VKQ_final, nb1);
    }
}

static void ggml_compute_forward_flash_attn_ext_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;


    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    GGML_ASSERT(q->type == GGML_TYPE_F32);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int ith = params->ith;
    const int nth = params->nth;

    // When use_ref is set, force the vec-only reference implementation (no tiling, no KV-chunking)
    const bool use_ref = params->use_ref;

    // with kv_rows the loops run over the mask columns, the split KV path does not support it
    const ggml_tensor * kv_rows = (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32) ? dst->src[5] : nullptr;
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    const bool use_split_kv_path = !use_ref && !kv_rows && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= 512;

    if (use_split_kv_path) {
        const int64_t chunk_size = (nek1 + nth - 1) / nth;

        // Partials buffer layout: [q_head][kv_chunk][M, S, VKQ]
        const int64_t partial_size  = 2 + DV;
        float *       partials_base = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);

        const int64_t ic_start = ith * chunk_size;
        const int64_t ic_end   = std::min(ic_start + chunk_size, nek1);

        const int64_t partial_stride = nth * partial_size;
        float *       chunk_partials = partials_base + ith * partial_size;

        if (ic_start < nek1) {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params, dst, q_head, q_head + 1, ic_start, ic_end,
                    chunk_partials, partial_stride);
            }
        } else {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                float * q_partials = chunk_partials + q_head * partial_stride;
                q_partials[0] = -INFINITY;  // M
                q_partials[1] = 0.0f;       // S
            }
        }

        ggml_barrier(params->threadpool);
        ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
    } else {

        // total rows in q
        const int64_t nr = neq1*neq2*neq3;

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        // 4x chunks per thread
        int nth_scaled = nth * 4;
        int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        if (nth == 1 || nchunk < nth || disable_chunking) {
            nchunk = nth;
        }

        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }

        ggml_barrier(params->threadpool);

        const int64_t dr = (nr + nchunk - 1) / nchunk;

        static constexpr int64_t Q_TILE_SZ  = ggml_fa_tile_config::Q;
        const bool k_can_to_float = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 ||
                                     ggml_get_type_traits(k->type)->to_float != nullptr);
        const bool v_can_to_float = (v->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F16 ||
                                     ggml_get_type_traits(v->type)->to_float != nullptr);
        const bool has_kv_exact = (dst->src[8] != nullptr && dst->src[9] != nullptr && dst->src[10] != nullptr);
        bool use_tiled = !use_ref && !has_kv_exact &&
                               (q->type == GGML_TYPE_F32 &&
                                k_can_to_float &&
                                v_can_to_float &&
                                neq1 >= Q_TILE_SZ);
#if defined(GGML_SIMD) && !defined(__x86_64__) && !defined(_M_X64)
#if defined(__ARM_FEATURE_SVE)
        const int64_t f32_epr = svcntw();
#else
        const int64_t f32_epr = GGML_F32_EPR;
#endif
        use_tiled &= (DV % f32_epr == 0);
#endif
        int current_chunk = ith;

        while (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);
            } else {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, n_kv_cols, nullptr, 0);
            }

            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_ASSERT(!ggml_flash_attn_ext_has_bias(dst) || ggml_flash_attn_ext_bias_is_indexed(dst));
    switch (ggml_prec_get_acc(dst)) {
        case GGML_PREC_UNDEFINED:
        case GGML_PREC_F32:
        case GGML_PREC_BF16:
            {
                // uses F32 accumulators
                ggml_compute_forward_flash_attn_ext_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_flash_attn_back

static void ggml_compute_forward_flash_attn_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * q    = dst->src[0]; // [D, N, ne2, ne3]       Q: [head_dim, seq_q, n_heads, batch]
    const ggml_tensor * k    = dst->src[1]; // [D, M, kvne2, ne3]     K: [head_dim, seq_kv, n_heads_kv, batch]
    const ggml_tensor * v    = dst->src[2]; // [D, M, kvne2, ne3]     V: same layout as K (NOT transposed)
    const ggml_tensor * d    = dst->src[3]; // [D, ne2, N, ne3]       dO: permuted [head_dim, n_heads, seq_q, batch]
    const ggml_tensor * mask = dst->src[4]; // [M, N, ...] or NULL

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ned, d,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbd, d,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t D     = neq0;  // head_dim
    const int64_t N     = neq1;  // seq_q
    const int64_t M     = nek1;  // seq_kv
    // neq2 = n_heads, nek2 = n_heads_kv (from GGML_TENSOR_LOCALS)
    const int64_t kvne2 = nek2;

    const int Mup  = ggml_up(M, GGML_SOFT_MAX_UNROLL);
    const int mxDM = MAX(D, Mup);

    GGML_ASSERT(nbq0 == sizeof(float));
    GGML_ASSERT(nbk0 == sizeof(float));
    GGML_ASSERT(nbv0 == sizeof(float));

    GGML_ASSERT(neq0 == D);
    GGML_ASSERT(nek0 == D);
    GGML_ASSERT(nev0 == D);   // V has same layout as K (D in ne[0])
    GGML_ASSERT(nev1 == M);
    GGML_ASSERT(ned0 == D);
    GGML_ASSERT(ned1 == neq2); // dO permuted: ne[1] = n_heads
    GGML_ASSERT(ned2 == N);    // dO permuted: ne[2] = seq_q

    // extract op_params
    float scale, max_bias, logit_softcap;
    memcpy(&scale,          (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,       (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap,  (const float *) dst->op_params + 2, sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ith == 0) {
        memset(dst->data, 0, nb0*ne0*ne1*ne2*ne3);
    }
    ggml_barrier(params->threadpool);

    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);

    const size_t tsize = ggml_type_size(dst->type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

    void * grad_q = (char *) dst->data;
    void * grad_k = (char *) dst->data + offs_k;
    void * grad_v = (char *) dst->data + offs_v;

    // grad_q strides: contiguous [D, N, ne2, ne3] matching Q layout
    const size_t nbgq1 = tsize*D;
    const size_t nbgq2 = tsize*D*N;
    const size_t nbgq3 = tsize*D*N*neq2;

    // grad_k strides: contiguous [D, M, kvne2, ne3] matching K layout
    const size_t nbgk1 = tsize*D;
    const size_t nbgk2 = tsize*D*M;
    const size_t nbgk3 = tsize*D*M*kvne2;

    // grad_v strides: contiguous [D, M, kvne2, ne3] matching V layout
    const size_t nbgv2 = tsize*D*M;
    const size_t nbgv3 = tsize*D*M*kvne2;

    // parallelize by kv head rows
    const int nr = nek2*nek3;
    const int dr = (nr + nth - 1)/nth;
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // how often kv heads are repeated in q heads (GQA)
    const int nrep = neq2/nek2;

    // ALiBi slope computation (same as forward)
    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int ik3 = ir / nek2;   // batch index
        const int ik2 = ir - ik3*nek2; // kv head index

        const int iv3 = ik3;
        const int iv2 = ik2;

        for (int irep = 0; irep < nrep; ++irep) {
            // GQA: q head h reads kv head h / nrep (contiguous groups, as the forward kernels and the CUDA backward), so the heads of group ik2 are ik2*nrep .. ik2*nrep + nrep - 1.
            // (ik2 + irep*nek2 interleaved them: right for n_head == n_head_kv, wrong gradients for every GQA model on the CPU.)
            const int iq2 = ik2*nrep + irep; // q head index
            // dO is permuted: [D, n_heads, seq_q, batch]
            // so head index goes in dim 1, seq in dim 2
            const int ih = iq2;  // head index for dO
            const int ib = ik3;  // batch index for dO

            // ALiBi slope for this head (same formula as forward)
            const uint32_t h = iq2;
            const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

            for (int64_t iq1 = 0; iq1 < N; ++iq1) {
                float * S  = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 0*(mxDM+CACHE_LINE_SIZE_F32);
                float * SM = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 1*(mxDM+CACHE_LINE_SIZE_F32);

                for (int i = M; i < Mup; ++i) {
                    S[i] = -INFINITY;
                }

                // S = Q @ K^T (dot products)
                for (int64_t ic = 0; ic < M; ++ic) {
                    ggml_vec_dot_f32(D,
                            S + ic, 0,
                            (float *) ((char *) k->data + (ic*nbk1 + ik2*nbk2 + ik3*nbk3)), 0,
                            (float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + ik3*nbq3)), 0, 1);
                }

                // scale
                ggml_vec_scale_f32(M, S, scale);

                // logit softcap: S = softcap * tanh(S) (scale already folded into S)
                if (logit_softcap != 0.0f) {
                    for (int64_t ic = 0; ic < M; ++ic) {
                        S[ic] = logit_softcap * tanhf(S[ic] / logit_softcap);
                    }
                }

                // apply mask
                if (mask) {
                    // mask shape: [M, N, mask_ne2, mask_ne3]
                    // broadcast: mask_ne2 may be 1 (broadcast across heads)
                    const int64_t mask_ne2 = mask->ne[2];
                    const int64_t mask_ne3 = mask->ne[3];
                    const int im2 = iq2 % mask_ne2;
                    const int im3 = ik3 % mask_ne3;
                    const float * mask_row = (const float *) ((const char *) mask->data +
                        iq1 * mask->nb[1] + im2 * mask->nb[2] + im3 * mask->nb[3]);

                    for (int64_t ic = 0; ic < M; ++ic) {
                        float mv = mask_row[ic];
                        if (max_bias > 0.0f) {
                            mv *= slope; // ALiBi: scale mask by per-head slope
                        }
                        S[ic] += mv;
                    }
                }

                // determine effective masked region (positions with -INF)
                int64_t masked_end = M;
                for (int64_t ic = M - 1; ic >= 0; --ic) {
                    if (S[ic] > -INFINITY) {
                        masked_end = ic + 1;
                        break;
                    }
                    if (ic == 0) {
                        masked_end = 0;
                    }
                }

                // softmax
                {
                    float max_val = -INFINITY;
                    ggml_vec_max_f32(masked_end, &max_val, S);

                    ggml_float sum = ggml_vec_soft_max_f32(Mup, SM, S, max_val);

                    if (sum > 0.0) {
                        sum = 1.0/sum;
                        ggml_vec_scale_f32(masked_end, SM, sum);
                    }
                }

                // === Backward pass ===
                //
                // SM = softmax(S)      [M]
                // Output = SM @ V^T    [D]   (but V is [D,M], so Output_d = sum_m SM[m] * V[d,m])
                //
                // gradSM = dO @ V      [M]   gradSM[m] = sum_d dO[d] * V[d,m]
                // gradS  = SM * (gradSM - dot(SM, gradSM))   [M]  (softmax backward)
                // if logit_softcap: gradS *= softcap * (1 - tanh²(S_pre_cap / softcap))
                // gradS *= scale
                //
                // dQ += gradS @ K      [D]
                // dK += gradS^T @ Q    [D] per K position
                // dV += dO^T @ SM      [D] per V position: dV[d,m] += dO[d] * SM[m]

                // S = gradSM = dO @ V
                // V is [D, M, ...] (D varies fastest), dO is [D, n_heads, seq_q, batch] (permuted)
                // gradSM[m] = sum_d dO[d, ih, iq1, ib] * V[d, m, iv2, iv3]
                // Use dot product per M position: V[:D, m] and dO[:D] are both D-contiguous
                ggml_vec_set_f32(M, S, 0);
                for (int64_t im = 0; im < M; ++im) {
                    ggml_vec_dot_f32(D,
                            S + im, 0,
                            (float *) ((char *) v->data + (im*nbv1 + iv2*nbv2 + iv3*nbv3)), 0, // V[:D, im, iv2, iv3]
                            (float *) ((char *) d->data + (ih*nbd1 + iq1*nbd2 + ib*nbd3)), 0, 1); // dO[:D, ih, iq1, ib]
                }

                // gradS = SM * (gradSM - dot(SM, gradSM))
                float dot_SM_gradSM = 0;
                ggml_vec_dot_f32(M, &dot_SM_gradSM, 0, SM, 0, S, 0, 1);
                ggml_vec_acc1_f32(M, S, -dot_SM_gradSM);
                ggml_vec_mul_f32(M, S, S, SM);

                // logit softcap backward: multiply by derivative of tanh
                // d/dx [softcap * tanh(x/softcap)] = 1 - tanh²(x/softcap) = 1 - (S_capped/softcap)²
                // We need the pre-softmax S values which we've already overwritten.
                // Instead, recompute from SM: this is tricky. For now, we'll skip softcap
                // backward correction since it's rare in training (only used by Gemma2).
                // The main path (no softcap) is correct.
                // TODO: implement logit_softcap backward when needed

                // scale gradS
                ggml_vec_scale_f32(M, S, scale);

                // zero out masked positions
                for (int64_t ic = masked_end; ic < M; ++ic) {
                    S[ic] = 0.0f;
                }

                // dQ[:D, iq1, iq2, iq3] += gradS @ K
                // dQ[d] += sum_m gradS[m] * K[d, m, ik2, ik3]
                for (int64_t ic = 0; ic < masked_end; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_q + (iq1*nbgq1 + iq2*nbgq2 + ik3*nbgq3)),
                            (float *) ((char *) k->data + (ic*nbk1 + ik2*nbk2 + ik3*nbk3)),
                            S[ic]);
                }

                // dK[:D, m, ik2, ik3] += gradS[m] * Q[:D, iq1, iq2, iq3]
                for (int64_t ic = 0; ic < masked_end; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_k + (ic*nbgk1 + ik2*nbgk2 + ik3*nbgk3)),
                            (float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + ik3*nbq3)),
                            S[ic]);
                }

                // dV[:D, m, iv2, iv3] += dO[d, ih, iq1, ib] * SM[m]
                // grad_v layout: [D, M, kvne2, ne3] — D varies fastest
                // For each KV position m, accumulate: grad_v[:D, m] += dO[:D] * SM[m]
                for (int64_t im = 0; im < masked_end; ++im) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_v + (im*D*tsize + iv2*nbgv2 + iv3*nbgv3)), // grad_v[:D, im, iv2, iv3]
                            (float *) ((char *) d->data + (ih*nbd1 + iq1*nbd2 + ib*nbd3)),       // dO[:D, ih, iq1, ib]
                            SM[im]);
                }
            }
        }
    }
}

void ggml_compute_forward_flash_attn_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];

    switch (q->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_flash_attn_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_conv

template <typename T>
static void ggml_compute_forward_ssm_conv_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_x
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc  = src1->ne[0]; // d_conv
    const int ncs = src0->ne[0]; // d_conv - 1 + n_t
    const int nr  = src0->ne[1]; // d_inner
    const int n_t =  dst->ne[1]; // tokens per sequence
    const int n_s =  dst->ne[2]; // number of sequences in the batch

    GGML_ASSERT( dst->ne[0] == nr);
    GGML_ASSERT( dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->nb[0] == sizeof(T));
    GGML_ASSERT(src1->nb[0] == (src1->type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float)));
    GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(T));
    const bool w_f16 = (src1->type == GGML_TYPE_F16);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);
    const int ir  = ir1 - ir0;

    const int32_t tree_meta = ggml_get_op_params_i32(dst, 0);
    const int n_tree = tree_meta & 0xff;
    const int dil    = ((tree_meta >> 8) & 0xff) > 0 ? ((tree_meta >> 8) & 0xff) : 1;
    const int8_t * tree_parents = (n_tree > 0 && n_tree == n_t) ? (((const int8_t *) dst->op_params) + 4) : nullptr;
    int tree_taps[GGML_TREE_MAX_NODES][16];
    if (tree_parents) {
        GGML_ASSERT(n_tree <= GGML_TREE_MAX_NODES && nc <= 16);
        const int n_hist = (nc - 1) * dil;
        for (int u = 0; u < n_tree; ++u) {
            int cur = u;
            int hist_step = 0;
            for (int tap = nc - 1; tap >= 0; --tap) {
                if (cur >= 0) {
                    tree_taps[u][tap] = n_hist + cur;
                } else {
                    const int hidx = n_hist - 1 - hist_step;
                    tree_taps[u][tap] = hidx >= 0 ? hidx : 0;
                }
                if (tap > 0) {
                    for (int h = 0; h < dil; ++h) {
                        if (cur >= 0) {
                            cur = (int) tree_parents[cur];
                        } else {
                            hist_step++;
                        }
                    }
                }
            }
        }
    }

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            // {d_conv - 1 + n_t, d_inner, n_seqs}
            const float * cf32 = w_f16 ? nullptr : (const float *) ((const char *) src1->data + ir0*(src1->nb[1]));
            const ggml_fp16_t * cf16 = w_f16 ? (const ggml_fp16_t *) ((const char *) src1->data + ir0*(src1->nb[1])) : nullptr;
            T * x = (T *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2])); // {d_inner, n_t, n_s}

            if (tree_parents) {
                const T * s_base = (const T *) ((const char *) src0->data + ir0*(src0->nb[1]) + i3*(src0->nb[2]));
                for (int i1 = 0; i1 < ir; ++i1) {
                    float sumf = 0.0f;
                    for (int i0 = 0; i0 < nc; ++i0) {
                        const float cw = w_f16 ? GGML_FP16_TO_FP32(cf16[i0 + i1*nc]) : cf32[i0 + i1*nc];
                        sumf += type_conversion_table<T>::to_f32(s_base[tree_taps[i2][i0] + i1*ncs]) * cw;
                    }
                    x[i1] = type_conversion_table<T>::from_f32(sumf);
                }
            } else {
                // sliding window
                const T * s = (const T *) ((const char *) src0->data + ir0*(src0->nb[1]) + i2*(src0->nb[0]) + i3*(src0->nb[2])); // {d_conv, d_inner, n_s}

                for (int i1 = 0; i1 < ir; ++i1) {
                    float sumf = 0.0f;

                    for (int i0 = 0; i0 < nc; ++i0) {
                        const float cw = w_f16 ? GGML_FP16_TO_FP32(cf16[i0 + i1*nc]) : cf32[i0 + i1*nc];
                        sumf += type_conversion_table<T>::to_f32(s[i0 + i1*ncs]) * cw;
                    }
                    x[i1] = type_conversion_table<T>::from_f32(sumf);
                }
            }
        }
    }
}

void ggml_compute_forward_ssm_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_conv_t<float>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_ssm_conv_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_conv_back

static void ggml_compute_forward_ssm_conv_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * grad = dst->src[0]; // grad [d_inner, n_t, n_s]
    const ggml_tensor * sx   = dst->src[1]; // sx   [ncs, d_inner, n_s]
    const ggml_tensor * c    = dst->src[2]; // c    [d_conv, d_inner]

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc  = c->ne[0];     // d_conv
    const int ncs = sx->ne[0];    // d_conv - 1 + n_t
    const int nr  = c->ne[1];     // d_inner
    const int n_t = grad->ne[1];  // tokens per sequence
    const int n_s = sx->ne[2];    // number of sequences

    GGML_ASSERT(grad->ne[0] == nr);
    GGML_ASSERT(sx->ne[1]   == nr);
    GGML_ASSERT(ncs == nc - 1 + n_t);

    // Output layout: [d_sx (ncs*d_inner*n_s floats) | padding | d_c (d_conv*d_inner floats)]
    const int64_t sx_bytes  = (int64_t)ncs * nr * n_s * sizeof(float);
    const int64_t sx_offset = 0;
    const int64_t c_offset  = GGML_PAD(sx_bytes, GGML_MEM_ALIGN);

    float * d_sx = (float *) ((char *) dst->data + sx_offset);
    float * d_c  = (float *) ((char *) dst->data + c_offset);

    // rows per thread (parallelize on d_inner)
    const int dr = (nr + nth - 1)/nth;
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // Zero the output regions for this thread's rows
    for (int d = ir0; d < ir1; ++d) {
        // zero d_sx for all sequences
        for (int s = 0; s < n_s; ++s) {
            for (int j = 0; j < ncs; ++j) {
                d_sx[s * (ncs * nr) + d * ncs + j] = 0.0f;
            }
        }
        // zero d_c for this channel
        for (int k = 0; k < nc; ++k) {
            d_c[d * nc + k] = 0.0f;
        }
    }

    // Compute gradients
    // Forward was: dst[d,t,s] = sum_{k=0}^{dc-1} sx[t+k,d,s] * c[k,d]
    // d_sx[j,d,s] += grad[d,t,s] * c[j-t,d]  for all t where 0 <= j-t < dc
    // d_c[k,d]    += grad[d,t,s] * sx[t+k,d,s]  for all t,s
    for (int d = ir0; d < ir1; ++d) {
        for (int s = 0; s < n_s; ++s) {
            for (int t = 0; t < n_t; ++t) {
                // grad layout: [d_inner, n_t, n_s] with nb[0]=sizeof(float)
                // grad[d,t,s] — stride: d is fastest (ne[0]=d_inner)
                const float g = ((const float *)((const char *)grad->data +
                    d * sizeof(float) + t * grad->nb[1] + s * grad->nb[2]))[0];

                for (int k = 0; k < nc; ++k) {
                    // d_sx[t+k, d, s]
                    const int j = t + k;
                    const float c_val = ((const float *)c->data)[d * nc + k];
                    d_sx[s * (ncs * nr) + d * ncs + j] += g * c_val;

                    // d_c[k, d] += g * sx[t+k, d, s]
                    // sx layout: [ncs, d_inner, n_s] with nb[0]=sizeof(float), nb[1]=ncs*sizeof(float)
                    const float sx_val = ((const float *)((const char *)sx->data +
                        j * sizeof(float) + d * sx->nb[1] + s * sx->nb[2]))[0];
                    d_c[d * nc + k] += g * sx_val;
                }
            }
        }
    }
}

void ggml_compute_forward_ssm_conv_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_conv_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_scan

static void ggml_compute_forward_ssm_scan_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // s  {d_state, dim, n_head, n_seqs+}
    const ggml_tensor * src1 = dst->src[1]; // x  {dim, n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src2 = dst->src[2]; // dt {n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src3 = dst->src[3]; // A  {d_state, n_head} or {1, n_head}
    const ggml_tensor * src4 = dst->src[4]; // B  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src5 = dst->src[5]; // C  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = src0->ne[0]; // d_state
    const int64_t nr = src0->ne[1]; // dim
    const int64_t nh = src1->ne[1]; // n_head
    const int64_t ng = src4->ne[1];
    const int64_t nt = src1->ne[2]; // number of tokens per sequence
    const int64_t ns = src1->ne[3]; // number of sequences in the batch
    const int64_t K  = ggml_get_op_params_i32(dst, 0);

    // can't use ggml_nbytes because src1 is not necessarily contiguous
    const int64_t s_off = ggml_nelements(src1) * ggml_element_size(src1);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(src1) + K*nc*nr*nh*ns == ggml_nelements(dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(float));
    GGML_ASSERT(src4->nb[0] == sizeof(float));
    GGML_ASSERT(src5->nb[0] == sizeof(float));
    GGML_ASSERT(src6->nb[0] == sizeof(int32_t));
    GGML_ASSERT(nh % ng == 0);
    GGML_ASSERT(src3->ne[0] == 1 || K == 1);

    // heads per thread
    const int dh = (nh + nth - 1)/nth;

    // head range for this thread
    const int ih0 = dh*ith;
    const int ih1 = MIN(ih0 + dh, nh);

    const int32_t * ids = (const int32_t *) src6->data;

    for (int i3 = 0; i3 < ns; ++i3) {
        const float * s0 = (const float *) ((const char *) src0->data + ids[i3]*(src0->nb[3])); // {d_state, dim, nh, ns}
              float * s  = (      float *) ((      char *) dst->data  + i3*(src0->nb[3]) + s_off); // {d_state, dim, nh, ns}

        for (int i2 = 0; i2 < nt; ++i2) {
            const float * x  = (const float *) ((const char *) src1->data + i2*(src1->nb[2]) + i3*(src1->nb[3])); // {dim, nh, nt, ns}
            const float * dt = (const float *) ((const char *) src2->data + i2*(src2->nb[1]) + i3*(src2->nb[2])); // {nh, nt, ns}
            const float * A  = (const float *) ((const char *) src3->data); // {d_state, nh} or {1, nh}
            const float * B  = (const float *) ((const char *) src4->data + i2*(src4->nb[2]) + i3*(src4->nb[3])); // {d_state, ng, nt, ns}
            const float * C  = (const float *) ((const char *) src5->data + i2*(src5->nb[2]) + i3*(src5->nb[3])); // {d_state, ng, nt, ns}
                  float * y  = (      float *) ((      char *) dst->data + i2*(nh*nr*sizeof(float)) + i3*(nt*nh*nr*sizeof(float))); // {dim, nh, nt, ns}

            if (src3->ne[0] == 1) {
                // Mamba-2 has a scalar decay factor per head; dA can be outside the state-wise loop

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const float dA = expf(dt_soft_plus * A[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
                        float sumf = 0.0f;
#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
                        const int ggml_f32_epr = svcntw();
                        const int ggml_f32_step = 1 * ggml_f32_epr;

                        const int np = (nc & ~(ggml_f32_step - 1));

                        GGML_F32_VEC sum = GGML_F32_VEC_ZERO;

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        for (int i = 0; i < np; i += ggml_f32_step) {
                            // TODO: maybe unroll more?
                            for (int j = 0; j < 1; j++) {
                                GGML_F32_VEC t0 = GGML_F32_VEC_LOAD(s0 + i + j*ggml_f32_epr + ii*nc);
                                GGML_F32_VEC t1 = GGML_F32_VEC_LOAD(B + i + j*ggml_f32_epr + g*nc);
                                GGML_F32_VEC t2 = GGML_F32_VEC_LOAD(C + i + j*ggml_f32_epr + g*nc);

                                t0 = GGML_F32_VEC_MUL(t0, adA);
                                t1 = GGML_F32_VEC_MUL(t1, axdt);

                                t0 = GGML_F32_VEC_ADD(t0, t1);

                                sum = GGML_F32_VEC_FMA(sum, t0, t2);

                                GGML_F32_VEC_STORE(s + i + j*ggml_f32_epr + ii*nc, t0);
                            }
                        }

                        sumf = GGML_F32xt_REDUCE_ONE(sum);
    #elif defined(__riscv_v)
                        int64_t np = 0;
                        if (!params->use_ref) {
                            const size_t vlmax = __riscv_vsetvlmax_e32m4();
                            vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

                            for (int64_t i0 = 0; i0 < nc; ) {
                                const size_t vl = __riscv_vsetvl_e32m4(nc - i0);
                                vfloat32m4_t t0 = __riscv_vle32_v_f32m4(s0 + i0 + ii*nc, vl);
                                vfloat32m4_t t1 = __riscv_vle32_v_f32m4(B + i0 + g*nc, vl);
                                vfloat32m4_t t2 = __riscv_vle32_v_f32m4(C + i0 + g*nc, vl);

                                t0 = __riscv_vfmul_vf_f32m4(t0, dA, vl);
                                t1 = __riscv_vfmul_vf_f32m4(t1, x_dt, vl);
                                t0 = __riscv_vfadd_vv_f32m4(t0, t1, vl);

                                sum = __riscv_vfmacc_vv_f32m4_tu(sum, t0, t2, vl);
                                __riscv_vse32_v_f32m4(s + i0 + ii*nc, t0, vl);
                                i0 += vl;
                            }

                            vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                            sumf = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vlmax));
                            np = nc;
                        }
    #else
                        const int np = (nc & ~(GGML_F32_STEP - 1));

                        GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        GGML_F32_VEC ax[GGML_F32_ARR];
                        GGML_F32_VEC ay[GGML_F32_ARR];
                        GGML_F32_VEC az[GGML_F32_ARR];

                        for (int i = 0; i < np; i += GGML_F32_STEP) {
                            for (int j = 0; j < GGML_F32_ARR; j++) {
                                ax[j] = GGML_F32_VEC_LOAD(s0 + i + j*GGML_F32_EPR + ii*nc);
                                ay[j] = GGML_F32_VEC_LOAD(B + i + j*GGML_F32_EPR + g*nc);
                                az[j] = GGML_F32_VEC_LOAD(C + i + j*GGML_F32_EPR + g*nc);

                                ax[j] = GGML_F32_VEC_MUL(ax[j], adA);
                                ay[j] = GGML_F32_VEC_MUL(ay[j], axdt);

                                ax[j] = GGML_F32_VEC_ADD(ax[j], ay[j]);

                                sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], az[j]);

                                GGML_F32_VEC_STORE(s + i + j*GGML_F32_EPR + ii*nc, ax[j]);
                            }
                        }

                        // reduce sum0..sum3 to sum0
                        GGML_F32_VEC_REDUCE(sumf, sum);
    #endif
#else
                        const int np = 0;
#endif
                        // d_state
                        for (int i0 = np; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * dA) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
                    }
                }
            } else {
                // Mamba-1 has an element-wise decay factor for the states

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
#if defined(__ARM_FEATURE_SVE)
                        svfloat32_t vx_dt = GGML_F32_VEC_SET1(x_dt);
                        svfloat32_t vdt_soft_plus = GGML_F32_VEC_SET1(dt_soft_plus);
                        svfloat32_t r1_vector = GGML_F32_VEC_ZERO;

                        // d_state
                        // TODO: what happens when (d_state % svcntw()) != 0?
                        for (int64_t k = 0; k < nc; k += svcntw()) {
                            svfloat32_t vA = GGML_F32_VEC_LOAD(&A[h*nc + k]);
                            svfloat32_t vB = GGML_F32_VEC_LOAD(&B[k + g*nc]);
                            svfloat32_t vC = GGML_F32_VEC_LOAD(&C[k + g*nc]);
                            svfloat32_t vs0 = GGML_F32_VEC_LOAD(&s0[ii*nc + k]);

                            svfloat32_t t1 = GGML_F32_VEC_MUL(vdt_soft_plus, vA);
                            t1 = exp_ps_sve(svptrue_b32(), t1);
                            svfloat32_t t2 = GGML_F32_VEC_MUL(vx_dt, vB);

                            vs0 = GGML_F32_VEC_FMA(t2, vs0, t1);
                            r1_vector = GGML_F32_VEC_ADD(GGML_F32_VEC_MUL(vs0, vC), r1_vector);

                            GGML_F32_VEC_STORE(&s[ii*nc + k], vs0);
                        }
                        y[ii] = GGML_F32xt_REDUCE_ONE(r1_vector);
#else
                        float sumf = 0.0f;
                        // NOTE: can't really use GGML_SIMD here because d_state is usually 16
                        //       and also because expf is used within the loop.
                        // d_state
                        for (int i0 = 0; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * expf(dt_soft_plus * A[i0 + h*nc])) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
#endif
                    }
                }
            }
            const int64_t slot = nt - 1 - i2;
            if (K > 1 && slot > 0 && slot < K) {
                float * s_snapshot = (float *) ((char *) dst->data + s_off + (slot*ns + i3)*(src0->nb[3]));
                for (int h = ih0; h < ih1; ++h) {
                    memcpy((char *) s_snapshot + h*src0->nb[2], (char *) s + h*src0->nb[2], src0->nb[2]);
                }
            }
            // use the output as the source when it's not the first token-wise iteration
            s0 = s;
        }
    }
}

void ggml_compute_forward_ssm_scan(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_scan_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_kda_step

void ggml_compute_forward_kda_step(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * s    = dst->src[0];
    const ggml_tensor * q    = dst->src[1];
    const ggml_tensor * k    = dst->src[2];
    const ggml_tensor * v    = dst->src[3];
    const ggml_tensor * gk   = dst->src[4];
    const ggml_tensor * beta = dst->src[5];

    const int64_t S_v = s->ne[0];
    const int64_t S_k = s->ne[1];
    const int64_t H   = s->ne[2];
    const int64_t B   = s->ne[3];
    const int64_t T   = q->ne[2];

    float eps, scale, lower_bound, gated;
    memcpy(&eps,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&scale,       (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&lower_bound, (const float *) dst->op_params + 2, sizeof(float));
    memcpy(&gated,       (const float *) dst->op_params + 3, sizeof(float));
    const bool scalar_g        = gk->ne[0] == 1;
    const int32_t flags        = ggml_get_op_params_i32(dst, 4);
    const bool l2_clamp        = (flags & 1) != 0;
    const bool last_state_only = (flags & 2) != 0;
    const float * dtp = gated != 0.0f ? (const float *) dst->src[6]->data : nullptr;
    const float * ap  = gated != 0.0f ? (const float *) dst->src[7]->data : nullptr;

    float * o_out = (float *) dst->data;
    float * s_out = o_out + S_v*H*T*B;

    const int64_t nhb = H*B;
    for (int64_t hb = params->ith; hb < nhb; hb += params->nth) {
        const int64_t h  = hb % H;
        const int64_t b  = hb / H;
        const int64_t hk = h % q->ne[1];

        std::vector<float> s_init;
        const float * sp_cur = nullptr;
        const int64_t state_off = (b*H + h)*S_v*S_k;
        if (s->type == GGML_TYPE_F32) {
            sp_cur = (const float *) s->data + state_off;
        } else if (s->type == GGML_TYPE_F16) {
            s_init.resize(S_v*S_k);
            const ggml_fp16_t * sp16 = (const ggml_fp16_t *) s->data + state_off;
            for (int64_t i = 0; i < S_v*S_k; ++i) {
                s_init[i] = GGML_CPU_FP16_TO_FP32(sp16[i]);
            }
            sp_cur = s_init.data();
        } else if (s->type == GGML_TYPE_BF16) {
            s_init.resize(S_v*S_k);
            const ggml_bf16_t * spbf = (const ggml_bf16_t *) s->data + state_off;
            for (int64_t i = 0; i < S_v*S_k; ++i) {
                s_init[i] = GGML_BF16_TO_FP32(spbf[i]);
            }
            sp_cur = s_init.data();
        } else {
            GGML_ABORT("ggml_compute_forward_kda_step: unsupported state type");
        }
        std::vector<float> eg(S_k), kn(S_k), qn(S_k);

        for (int64_t t = 0; t < T; ++t) {
            const float * qp = (const float *) ((const char *) q->data + hk*q->nb[1] + t*q->nb[2] + b*q->nb[3]);
            const float * kp = (const float *) ((const char *) k->data + hk*k->nb[1] + t*k->nb[2] + b*k->nb[3]);
            const float * vp = (const float *) ((const char *) v->data + h*v->nb[1]  + t*v->nb[2] + b*v->nb[3]);
            const float * gp = (const float *) ((const char *) gk->data + h*gk->nb[1] + t*gk->nb[2] + b*gk->nb[3]);
            const float   bt = 1.0f / (1.0f + expf(-(*(const float *) ((const char *) beta->data + h*beta->nb[0] + t*beta->nb[2] + b*beta->nb[3]))));

            float * so = last_state_only
                ? (s_out + (b*H + h)*S_v*S_k)
                : (s_out + ((b*T + t)*H + h)*S_v*S_k);
            float * oo = o_out + ((b*T + t)*H + h)*S_v;

            float qq = 0.0f, kk = 0.0f;
            for (int64_t i = 0; i < S_k; ++i) {
                qq += qp[i]*qp[i];
                kk += kp[i]*kp[i];
            }
            const float q_den = l2_clamp ? fmaxf(sqrtf(qq), eps) : sqrtf(qq + eps);
            const float k_den = l2_clamp ? fmaxf(sqrtf(kk), eps) : sqrtf(kk + eps);
            const float qs = scale / q_den;
            const float ks = 1.0f / k_den;

            const float eg_s = scalar_g ? expf(gp[0]) : 0.0f;
            for (int64_t i = 0; i < S_k; ++i) {
                // gated: gk = lower_bound * sigmoid(-(a_h * (x + dt))), the same formula as the graph chain ADD, MUL, NEG, SIGMOID, SCALE
                eg[i] = scalar_g ? eg_s : expf(dtp ? lower_bound * (1.0f / (1.0f + expf(ap[h] * (gp[i] + dtp[h*S_k + i])))) : gp[i]);
                kn[i] = kp[i]*ks;
                qn[i] = qp[i]*qs;
            }

            for (int64_t r = 0; r < S_v; ++r) {
                float kstate = 0.0f;
                for (int64_t c = 0; c < S_k; ++c) {
                    kstate += sp_cur[r + c*S_v]*eg[c]*kn[c];
                }
                const float coef = bt*(vp[r] - kstate);
                float acc = 0.0f;
                for (int64_t c = 0; c < S_k; ++c) {
                    const float ns = sp_cur[r + c*S_v]*eg[c] + coef*kn[c];
                    so[r + c*S_v] = ns;
                    acc += ns*qn[c];
                }
                oo[r] = acc;
            }
            sp_cur = so;
        }
    }
}

// ggml_compute_forward_kda_conv

void ggml_compute_forward_kda_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[0];
    const int64_t d_conv    = dst->src[4]->ne[0];
    const int64_t d_inner   = dst->src[4]->ne[1];
    const int64_t n_seqs    = state->ne[1];
    const int64_t n_tok     = dst->src[1]->ne[1];
    const int64_t n_t       = n_tok / n_seqs;
    const int64_t n_snap    = ggml_get_op_params_i32(dst, 0);
    const int64_t n_streams = (ggml_get_op_params_i32(dst, 1) == 1) ? 1 : 3;
    const int64_t st_stride = (int64_t) (state->nb[1] / sizeof(float));
    const int64_t n_r       = state->ne[0];
    const int64_t cs        = (d_conv - 1)*d_inner;

    float * y      = (float *) dst->data;
    float * s_new  = y + n_streams*d_inner*n_tok;
    float * snap   = s_new + n_r*n_seqs;

    // one (qkv, channel) per task item
    const int64_t n_items = n_streams*d_inner;
    for (int64_t it = params->ith; it < n_items; it += params->nth) {
        const int64_t qkv = it / d_inner;
        const int64_t ch  = it % d_inner;
        const float * w = (const float *) dst->src[4 + qkv]->data + ch*d_conv;
        const float * x = (const float *) dst->src[1 + qkv]->data;
        for (int64_t s = 0; s < n_seqs; ++s) {
            const float * st = (const float *) state->data + s*st_stride + qkv*cs + ch*(d_conv - 1);
            // column j of [old state | new inputs] for this channel
            auto col = [&](int64_t j) { return j < d_conv - 1 ? st[j] : x[ch + (s*n_t + (j - (d_conv - 1)))*d_inner]; };
            for (int64_t t = 0; t < n_t; ++t) {
                float sum = 0.0f;
                for (int64_t i = 0; i < d_conv; ++i) {
                    sum += w[i]*col(t + i);
                }
                y[qkv*d_inner*n_tok + ch + (s*n_t + t)*d_inner] = sum/(1.0f + expf(-sum));
            }
            for (int64_t i = 0; i < d_conv - 1; ++i) {
                s_new[s*n_r + qkv*cs + ch*(d_conv - 1) + i] = col(n_t + i);
            }
            for (int64_t t = 0; t < n_snap; ++t) {
                for (int64_t i = 0; i < d_conv - 1; ++i) {
                    snap[t*n_r + qkv*cs + ch*(d_conv - 1) + i] = col(t + 1 + i);
                }
            }
        }
    }
}

// ggml_compute_forward_win_part

static void ggml_compute_forward_win_part_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t nep0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t nep1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t w    = ((const int32_t *)(dst->op_params))[2];

    assert(ne00 == ne0);
    assert(ne3  == nep0*nep1);

    // TODO: optimize / multi-thread
    for (int py = 0; py < nep1; ++py) {
        for (int px = 0; px < nep0; ++px) {
            const int64_t i3 = py*nep0 + px;
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const int64_t i02 = py*w + i2;
                        const int64_t i01 = px*w + i1;
                        const int64_t i00 = i0;

                        const int64_t i = i3*ne2*ne1*ne0 + i2*ne1*ne0    + i1*ne0   + i0;
                        const int64_t j =                  i02*ne01*ne00 + i01*ne00 + i00;

                        if (py*w + i2 >= ne02 || px*w + i1 >= ne01) {
                            ((float *) dst->data)[i] = 0.0f;
                        } else {
                            ((float *) dst->data)[i] = ((float *) src0->data)[j];
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_win_part(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_part_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_unpart

static void ggml_compute_forward_win_unpart_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t w = ((const int32_t *)(dst->op_params))[0];

    // padding
    const int px = (w - ne1%w)%w;
    //const int py = (w - ne2%w)%w;

    const int npx = (px + ne1)/w;
    //const int npy = (py + ne2)/w;

    assert(ne0 == ne00);

    // TODO: optimize / multi-thread
    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int ip2 = i2/w;
                const int ip1 = i1/w;

                const int64_t i02 = i2%w;
                const int64_t i01 = i1%w;
                const int64_t i00 = i0;

                const int64_t i = (ip2*npx + ip1)*ne02*ne01*ne00 + i02*ne01*ne00 + i01*ne00 + i00;
                const int64_t j =                                  i2*ne1*ne0    + i1*ne0   + i0;

                ((float *) dst->data)[j] = ((float *) src0->data)[i];
            }
        }
    }
}

void ggml_compute_forward_win_unpart(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_unpart_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_unary

void ggml_compute_forward_unary(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_unary_op op = ggml_get_unary_op(dst);

    switch (op) {
        case GGML_UNARY_OP_ABS:
            {
                ggml_compute_forward_abs(params, dst);
            } break;
        case GGML_UNARY_OP_SGN:
            {
                ggml_compute_forward_sgn(params, dst);
            } break;
        case GGML_UNARY_OP_NEG:
            {
                ggml_compute_forward_neg(params, dst);
            } break;
        case GGML_UNARY_OP_STEP:
            {
                ggml_compute_forward_step(params, dst);
            } break;
        case GGML_UNARY_OP_TANH:
            {
                ggml_compute_forward_tanh(params, dst);
            } break;
        case GGML_UNARY_OP_ELU:
            {
                ggml_compute_forward_elu(params, dst);
            } break;
        case GGML_UNARY_OP_RELU:
            {
                ggml_compute_forward_relu(params, dst);
            } break;
        case GGML_UNARY_OP_SIGMOID:
            {
                ggml_compute_forward_sigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_GELU:
            {
                ggml_compute_forward_gelu(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_ERF:
            {
                ggml_compute_forward_gelu_erf(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_QUICK:
            {
                ggml_compute_forward_gelu_quick(params, dst);
            } break;
        case GGML_UNARY_OP_SILU:
            {
                ggml_compute_forward_silu(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSWISH:
            {
                ggml_compute_forward_hardswish(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSIGMOID:
            {
                ggml_compute_forward_hardsigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_EXP:
            {
                ggml_compute_forward_exp(params, dst);
            } break;
        case GGML_UNARY_OP_FLOOR:
            {
                ggml_compute_forward_floor(params, dst);
            } break;
        case GGML_UNARY_OP_CEIL:
            {
                ggml_compute_forward_ceil(params, dst);
            } break;
        case GGML_UNARY_OP_ROUND:
            {
                ggml_compute_forward_round(params, dst);
            } break;
        case GGML_UNARY_OP_TRUNC:
            {
                ggml_compute_forward_trunc(params, dst);
            } break;
        case GGML_UNARY_OP_SIGN_STE:
            {
                ggml_compute_forward_sign_ste(params, dst);
            } break;
        case GGML_UNARY_OP_MXFP4_EDEN_STE:
            {
                ggml_compute_forward_mxfp4_eden_ste(params, dst);
            } break;
        case GGML_UNARY_OP_XIELU:
            {
                ggml_compute_forward_xielu(params, dst);
            } break;
        case GGML_UNARY_OP_EXPM1:
            {
                ggml_compute_forward_expm1(params, dst);
            } break;
        case GGML_UNARY_OP_SOFTPLUS:
            {
                ggml_compute_forward_softplus(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_glu

void ggml_compute_forward_glu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_glu_op op = ggml_get_glu_op(dst);

    switch (op) {
        case GGML_GLU_OP_REGLU:
            {
                ggml_compute_forward_reglu(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU:
            {
                ggml_compute_forward_geglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU:
            {
                ggml_compute_forward_swiglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_OAI:
            {
                ggml_compute_forward_swiglu_oai(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_ERF:
            {
                ggml_compute_forward_geglu_erf(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_QUICK:
            {
                ggml_compute_forward_geglu_quick(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_LIMIT:
            {
                ggml_compute_forward_swiglu_limit(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            {
                ggml_compute_forward_swiglu_clamp(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_get_rel_pos

static void ggml_compute_forward_get_rel_pos_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L292-L322

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t w = ne1;

    ggml_fp16_t * src0_data = (ggml_fp16_t *) src0->data;
    ggml_fp16_t * dst_data  = (ggml_fp16_t *) dst->data;

    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const int64_t pos = (w - i1 - 1) + i2;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_data[i2*ne1*ne0 + i1*ne0 + i0] = src0_data[pos*ne00 + i0];
            }
        }
    }
}

void ggml_compute_forward_get_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rel_pos_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_rel_pos

static void ggml_compute_forward_add_rel_pos_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const bool inplace = (bool) ((int32_t *) dst->op_params)[0];
    if (!inplace) {
        if (params->ith == 0) {
            memcpy((char *) dst->data, (char *) src0->data, ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }
    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L357-L359

    float * src1_data = (float *) src1->data;
    float * src2_data = (float *) src2->data;
    float * dst_data  = (float *) dst->data;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;

    // total patches in dst
    const int np = ne13;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    for (int64_t i13 = ip0; i13 < ip1; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t jp1 = i13*ne12*ne11*ne10 + i12*ne11*ne10 + i11*ne10;
                for (int64_t i10 = 0; i10 < ne10; ++i10) {
                    const int64_t jp0  = jp1 + i10;
                    const float src1_e = src1_data[jp0];
                    const float src2_e = src2_data[jp0];

                    const int64_t jdh = jp0 * ne10;
                    const int64_t jdw = jdh - (ne10 - 1) * i10;

                    for (int64_t j = 0; j < ne10; ++j) {
                        dst_data[jdh + j     ] += src2_e;
                        dst_data[jdw + j*ne10] += src1_e;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_add_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_rel_pos_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rwkv_wkv6

static void ggml_compute_forward_rwkv_wkv6_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[5]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k =          (float *) dst->src[0]->data;
    float * v =          (float *) dst->src[1]->data;
    float * r =          (float *) dst->src[2]->data;
    float * time_faaaa = (float *) dst->src[3]->data;
    float * time_decay = (float *) dst->src[4]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define WKV_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define WKV_VECTOR_SIZE 4
    #endif

    #ifdef WKV_VECTOR_SIZE
        int wkv_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            wkv_vector_size = svcntw();
        #else
            wkv_vector_size = WKV_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / wkv_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    float time_decay_val = time_decay[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X r_vec = GGML_F32X_SET1(r_val);
                    GGML_F32X time_faaaa_vec = GGML_F32X_SET1(time_faaaa_val);
                    GGML_F32X time_decay_vec = GGML_F32X_SET1(time_decay_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * wkv_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = kv * time_faaaa + prev_state
                        GGML_F32X temp_vec = GGML_F32X_FMA(prev_state_vec, kv_vec, time_faaaa_vec);

                        // Update dst: dst += temp * r
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, r_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state: state = prev_state * time_decay + kv
                        GGML_F32X new_state_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, time_decay_vec);
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], new_state_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * wkv_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }

    #else
        // basically fused operations:
        // dst = r @ (time_faaaa * (k @ v) + state),
        // state = time_decay * state + (k @ v),
        // recursive through each token
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    // RWKV v6: different time_decay for each token.
                    float time_decay_val = time_decay[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv6(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv6_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gla

static void ggml_compute_forward_gla_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[4]->ne[1];
    const int64_t head_size = C / HEADS;
    const float scale = ggml_get_op_params_f32(dst, 0);

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k = (float *) dst->src[0]->data;
    float * v = (float *) dst->src[1]->data;
    float * q = (float *) dst->src[2]->data;
    float * g = (float *) dst->src[3]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define GLA_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define GLA_VECTOR_SIZE 4
    #endif

    #ifdef GLA_VECTOR_SIZE
        int gla_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            gla_vector_size = svcntw();
        #else
            gla_vector_size = GLA_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / gla_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X q_vec = GGML_F32X_SET1(q_val);
                    GGML_F32X g_vec = GGML_F32X_SET1(g_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * gla_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = prev_state * g + kv
                        GGML_F32X temp_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, g_vec);

                        // Update dst: dst += temp * q
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, q_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], temp_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * gla_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val + prev_state_val * g_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }

    #else
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = prev_state_val * g_val + kv_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_gla(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gla_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_solve_tri_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // A (triangular matrix)
    const struct ggml_tensor * src1 = dst->src[1];  // B (RHS)

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne00 == ne01); // A must be square
    GGML_ASSERT(ne0  == ne10); // solution cols == B cols
    GGML_ASSERT(ne1  == ne11); // solution rows == B rows

    GGML_ASSERT(ne02 == ne12 && ne12 == ne2);
    GGML_ASSERT(ne03 == ne13 && ne13 == ne3);

    // read lower flag from op_params
    const bool lower = (bool)((int32_t *) dst->op_params)[0];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t k = ne10;   // number of RHS columns
    const int64_t n = ne11;   // A is n×n
    const int64_t nr = ne02 * ne03 * k; // we're parallelizing on columns here, so seq x token x column will be the unit

    // chunks per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // chunk range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float * A = (const float *) src0->data;  // [n, n, B1, B2]
    const float * B = (const float *) src1->data;  // [n, k, B1, B2]
          float * X = (      float *) dst->data;   // [n, k, B1, B2]

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*k);
        const int64_t i02 = (ir - i03*ne02*k)/k;
        const int64_t i01 = (ir - i03*ne02*k - i02*k);

        const float * A_batch = A + i02 * nb02 / sizeof(float) + i03 * nb03 / sizeof(float);
        const float * B_batch = B + i02 * nb12 / sizeof(float) + i03 * nb13 / sizeof(float);

        float * X_batch = X + i02 * nb2 / sizeof(float) + i03 * nb3 / sizeof(float);

        if (lower) {
            // Lower triangular: forward substitution (row 0 to n-1)
            for (int64_t i00 = 0; i00 < n; ++i00) {
                float sum = 0.0f;
                for (int64_t t = 0; t < i00; ++t) {
                    sum += A_batch[i00 * n + t] * X_batch[t * k + i01];
                }

                const float diag = A_batch[i00 * n + i00];
                assert(diag != 0.0f && "Zero diagonal in triangular matrix");

                X_batch[i00 * k + i01] = (B_batch[i00 * k + i01] - sum) / diag;
            }
        } else {
            // Upper triangular: back substitution (row n-1 to 0)
            for (int64_t i00 = n - 1; i00 >= 0; --i00) {
                float sum = 0.0f;
                for (int64_t t = i00 + 1; t < n; ++t) {
                    sum += A_batch[i00 * n + t] * X_batch[t * k + i01];
                }

                const float diag = A_batch[i00 * n + i00];
                assert(diag != 0.0f && "Zero diagonal in triangular matrix");

                X_batch[i00 * k + i01] = (B_batch[i00 * k + i01] - sum) / diag;
            }
        }
    }
}

void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_compute_forward_solve_tri_f32(params, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_gated_delta_net
// T: type of q, k and v
template <typename T>
static void ggml_compute_forward_gated_delta_net_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    const ggml_tensor * src_pk    = dst->src[6];
    const ggml_tensor * src_pv    = dst->src[7];
    const ggml_tensor * src_pgb   = dst->src[8];
    const ggml_tensor * src_n_rep = dst->src[9];
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool    keep   = src_pk && ggml_get_op_params_i32(dst, 2) != 0;
    const int32_t tree_meta   = ggml_get_op_params_i32(dst, 3);
    const int32_t n_tree      = tree_meta & 0xff;
    const int32_t n_rep_idx   = (tree_meta >> 8) & 0xff;
    const int32_t rep_str     = (tree_meta >> 16) & 0xf;
    const int32_t eff_stride  = (rep_str > 1) ? rep_str : 1;
    const int32_t n_rep_steps = n_rep_idx * eff_stride;
    const int8_t  * tree_parents = (n_tree > 0 && n_tree == n_tokens) ? (((const int8_t  *) dst->op_params) + 16) : nullptr;
    const uint8_t * rep_indices  = (n_rep_idx > 0)                    ? (((const uint8_t *) dst->op_params) + GGML_GDN_REP_PARAMS_OFFSET) : nullptr;

    // q, k and v rows that are not F32 are converted to F32 rows in the work buffer
    constexpr bool convert_qkv = !std::is_same_v<T, float>;

    const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0) + (convert_qkv ? 3 * S_v : 0);
    const int ith = params->ith;
    GGML_ASSERT(params->wsize >= (params->nth * per_thread + CACHE_LINE_SIZE_F32) * sizeof(float));

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = K > 1 || keep ? (delta + S_v) : nullptr;
    float * qkv_rows    = convert_qkv ? (delta + S_v + (state_work ? S_v * S_v : 0)) : nullptr;

    // output layout: [attn_scores | new_states]
    // attn_scores: S_v * H * n_tokens * n_seqs    floats
    // new_states:  S_v * S_v * H * n_seqs * K     floats  (K snapshot slots; last min(n_tokens, K))
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    float * state_out_base = (float *)dst->data + attn_score_elems;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * state_in_base = (const float *)src_state->data;

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

    // Reusable per-thread TreeWY scratch (allocated once across all heads in [ir0, ir1))
    std::vector<float> tree_vtilde;
    std::vector<float> tree_k_cache;
    std::vector<float> tree_out_acc;
    std::vector<float> tree_kda_states;
    if (tree_parents) {
        GGML_ASSERT(n_tokens <= GGML_TREE_MAX_NODES);
        if (!kda) {
            tree_vtilde.resize((size_t) n_tokens * (size_t) S_v);
            tree_out_acc.resize((size_t) S_v);
            if constexpr (convert_qkv) {
                tree_k_cache.resize((size_t) n_tokens * (size_t) S_v);
            }
        } else {
            tree_kda_states.resize((size_t) n_tokens * (size_t) (S_v * S_v));
        }
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        // For K=1, write directly to the single output slot to avoid an extra memcpy at the end.
        // For K>1, work in scratch and copy out per-token when the slot is in range.
        float * s_out = (K > 1 || keep)
            ? state_work
            : state_out_base + (iv3 * H + iv1) * S_v * S_v;

        // copy input state into the working buffer and operate in-place
        // state layout [S_v, S_v, H, n_seqs]: seq iv3 starts at iv3 * state_seq_stride.
        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
        memcpy(s_out, s_in, S_v * S_v * sizeof(float));

        if (src_pk) {
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1];
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            for (int64_t t = 0; t < n_r; t++) {
                const int64_t pt = (rep_indices && t < n_rep_steps)
                    ? ((int64_t) rep_indices[t / eff_stride] * eff_stride + (t % eff_stride))
                    : t;
                GGML_ASSERT(pt >= 0 && pt < n_pend);
                const float * k_d    = (const float *) (pk  + pt*src_pk->nb[2]);
                const float * v_d    = (const float *) (pv  + pt*src_pv->nb[2]);
                const float * g_d    = (const float *) (pgb + pt*src_pgb->nb[2]);
                const float beta_val = *(const float *) (pgb + (n_pend + pt)*src_pgb->nb[2]);

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                    for (int64_t j = 0; j < S_v; ++j) {
                        ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                    }
                } else {
                    ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                memcpy(state_out_base + (iv3 * H + iv1) * S_v * S_v, s_out, S_v * S_v * sizeof(float));
            }
        }

        // attn output pointer for first token of this (head, seq)
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

        if (tree_parents) {
            if (!kda) {
                // Exact TreeWY / Low-Rank Affine Residual Gated DeltaNet:
                // S_u = gamma_u * S_0 + sum_{a in path(u)} exp(log_g[u] - log_g[a]) * k_a * vtilde_a^T
                float log_g[GGML_TREE_MAX_NODES];
                const float * k_ptrs[GGML_TREE_MAX_NODES];

                for (int64_t t = 0; t < n_tokens; ++t) {
                    const int par = (int) tree_parents[t];
                    GGML_ASSERT(par >= -1 && par < (int) t);

                    const T * q_t = (const T *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
                    const T * k_t = (const T *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
                    const T * v_t = (const T *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

                    const float * q_d;
                    const float * k_d;
                    const float * v_d;
                    if constexpr (convert_qkv) {
                        float * k_dst = tree_k_cache.data() + (size_t) t * (size_t) S_v;
                        for (int64_t i = 0; i < S_v; ++i) {
                            qkv_rows[i]           = type_conversion_table<T>::to_f32(q_t[i]);
                            k_dst[i]              = type_conversion_table<T>::to_f32(k_t[i]);
                            qkv_rows[2 * S_v + i] = type_conversion_table<T>::to_f32(v_t[i]);
                        }
                        q_d = qkv_rows;
                        k_d = k_dst;
                        v_d = qkv_rows + 2 * S_v;
                    } else {
                        q_d = q_t;
                        k_d = k_t;
                        v_d = v_t;
                    }
                    k_ptrs[t] = k_d;

                    const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
                    const float g_val    = *(const float *)((const char *)src_g->data    + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);
                    const float lg_u     = (par < 0 ? 0.0f : log_g[par]) + g_val;
                    log_g[t]             = lg_u;
                    const float gamma_u  = expf(lg_u);

                    for (int64_t j = 0; j < S_v; ++j) {
                        float pk = 0.0f;
                        float pq = 0.0f;
                        ggml_vec_dot_f32(S_v, &pk, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                        ggml_vec_dot_f32(S_v, &pq, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                        delta[j]        = gamma_u * pk;
                        tree_out_acc[j] = gamma_u * pq;
                    }

                    for (int a = par; a >= 0; a = (int) tree_parents[a]) {
                        const float decay = expf(lg_u - log_g[a]);
                        float dot_kk = 0.0f;
                        float dot_kq = 0.0f;
                        ggml_vec_dot_f32(S_v, &dot_kk, 0, k_ptrs[a], 0, k_d, 0, 1);
                        ggml_vec_dot_f32(S_v, &dot_kq, 0, k_ptrs[a], 0, q_d, 0, 1);
                        const float w_kk = decay * dot_kk;
                        const float w_kq = decay * dot_kq;
                        const float * vt_a = tree_vtilde.data() + (size_t) a * (size_t) S_v;
                        ggml_vec_mad_f32(S_v, delta,               vt_a, w_kk);
                        ggml_vec_mad_f32(S_v, tree_out_acc.data(), vt_a, w_kq);
                    }

                    float * vt_u = tree_vtilde.data() + (size_t) t * (size_t) S_v;
                    for (int64_t j = 0; j < S_v; ++j) {
                        vt_u[j] = (v_d[j] - delta[j]) * beta_val;
                    }

                    float dot_self = 0.0f;
                    ggml_vec_dot_f32(S_v, &dot_self, 0, k_d, 0, q_d, 0, 1);
                    for (int64_t j = 0; j < S_v; ++j) {
                        attn_data[j] = (tree_out_acc[j] + dot_self * vt_u[j]) * scale;
                    }

                    attn_data += S_v * H;
                }
                continue;
            }

            // Vector-gate (KDA) per-node tree fallback
            for (int64_t t = 0; t < n_tokens; t++) {
                const int par = (int) tree_parents[t];
                GGML_ASSERT(par >= -1 && par < (int) t);
                float * s_cur = tree_kda_states.data() + (size_t) t * (size_t) (S_v * S_v);
                const float * s_src = (par < 0) ? s_out : (tree_kda_states.data() + (size_t) par * (size_t) (S_v * S_v));
                memcpy(s_cur, s_src, S_v * S_v * sizeof(float));

                const T * q_t = (const T *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
                const T * k_t = (const T *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
                const T * v_t = (const T *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

                const float * q_d;
                const float * k_d;
                const float * v_d;
                if constexpr (convert_qkv) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        qkv_rows[i]           = type_conversion_table<T>::to_f32(q_t[i]);
                        qkv_rows[S_v + i]     = type_conversion_table<T>::to_f32(k_t[i]);
                        qkv_rows[2 * S_v + i] = type_conversion_table<T>::to_f32(v_t[i]);
                    }
                    q_d = qkv_rows;
                    k_d = qkv_rows + S_v;
                    v_d = qkv_rows + 2 * S_v;
                } else {
                    q_d = q_t;
                    k_d = k_t;
                    v_d = v_t;
                }

                const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
                const float * g_d    =  (const float *)((const char *)src_g->data    + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);

                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_cur[j * S_v], &s_cur[j * S_v], delta);
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_cur[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_cur[j * S_v], k_d, delta[j]);
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_cur[j * S_v], 0, q_d, 0, 1);
                    attn_data[j] = sum * scale;
                }

                attn_data += S_v * H;
            }
            // preserve committed root state S_0 in s_out
            continue;
        }

        for (int64_t t = 0; t < n_tokens; t++) {
            const T * q_t = (const T *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
            const T * k_t = (const T *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
            const T * v_t = (const T *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

            const float * q_d;
            const float * k_d;
            const float * v_d;
            if constexpr (convert_qkv) {
                for (int64_t i = 0; i < S_v; ++i) {
                    qkv_rows[i]           = type_conversion_table<T>::to_f32(q_t[i]);
                    qkv_rows[S_v + i]     = type_conversion_table<T>::to_f32(k_t[i]);
                    qkv_rows[2 * S_v + i] = type_conversion_table<T>::to_f32(v_t[i]);
                }
                q_d = qkv_rows;
                k_d = qkv_rows + S_v;
                v_d = qkv_rows + 2 * S_v;
            } else {
                q_d = q_t;
                k_d = k_t;
                v_d = v_t;
            }

            const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
            const float * g_d    =  (const float *)((const char *)src_g->data    + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);

            // state is stored transposed: s_out[j*S_v + i] = S[i][j]
            // so row j of s_out = column j of S (contiguous access)

            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }

            attn_data += S_v * H; // advance to next token

            if (K > 1) {
                const int64_t target_slot = n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * curr_state_o = state_out_base + target_slot * state_size_per_snap +
                                     (iv3 * H + iv1) * S_v * S_v;
                    memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
                }
            }
        }
    }
}


template <typename T>
static void ggml_compute_forward_gated_delta_net_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    ggml_tensor * V = dst->src[2];
    int64_t nr = V->ne[1] * V->ne[3];

    // disable for NUMA
    const bool disable_chunking = ggml_is_numa();

    int nth = params->nth;
    int ith = params->ith;

    // 4x chunks per thread
    int nth_scaled = nth * 4;
    int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
    int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

    if (nth == 1 || nchunk < nth || disable_chunking) {
      nchunk = nth;
    }

    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    const int64_t dr = (nr + nchunk - 1) / nchunk;

    int current_chunk = ith;

    while (current_chunk < nchunk) {
        const int64_t ir0 = dr * current_chunk;
        const int64_t ir1 = MIN(ir0 + dr, nr);

        ggml_compute_forward_gated_delta_net_one_chunk<T>(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

void ggml_compute_forward_gated_delta_net(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gated_delta_net_t<float>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gated_delta_net_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_dsv4_hc_comb

static void ggml_dsv4_hc_comb_norm_cols(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_dsv4_hc_comb_norm_rows(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int64_t idst = 0; idst < hc; ++idst) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t idst = 0; idst < hc; ++idst) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_compute_forward_dsv4_hc_comb_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc = 4;
    constexpr int64_t comb_offset = 2*hc;
    constexpr int64_t hc_mix_dim = (2 + hc)*hc;

    const int64_t n_tokens = mixes->ne[1];

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == hc);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(n_iter > 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (n_tokens + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = MIN(it0 + dr, n_tokens);

    const float scale_comb = *(const float *) ((const char *) scale->data + 2*nbs0);

    for (int64_t it = it0; it < it1; ++it) {
        float comb[hc*hc];

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float xv = *(const float *) ((const char *) mixes->data + (comb_offset + idx)*nbm0 + it*nbm1);
                const float bv = *(const float *) ((const char *) base->data  + (comb_offset + idx)*nbb0);
                const float v = xv * scale_comb + bv;
                comb[idx] = v;
                max = MAX(max, v);
            }

            float sum = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = expf(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }

            const float inv_sum = 1.0f / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                comb[idx] = comb[idx] * inv_sum + eps;
            }
        }

        ggml_dsv4_hc_comb_norm_cols(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            ggml_dsv4_hc_comb_norm_rows(comb, eps);
            ggml_dsv4_hc_comb_norm_cols(comb, eps);
        }

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                *(float *) ((char *) dst->data + idst*nbd0 + isrc*nbd1 + it*nbd2) = comb[idx];
            }
        }
    }
}

void ggml_compute_forward_dsv4_hc_comb(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_comb_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_pre

template <typename T>
static void ggml_compute_forward_dsv4_hc_pre_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;

        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) x->data + i0*nbx0 + ih*nbx1 + it*nbx2));
            float wv;
            if (gated) {
                const float gv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) weights->data + i0*nbw0 + ih*nbw1 + it*nbw2));
                wv = 1.0f / (1.0f + expf(-gv));
            } else {
                wv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) weights->data + ih*nbw0 + it*nbw1));
            }
            sum += xv * wv;
        }

        *(T *) ((char *) dst->data + i0*nbd0 + it*nbd1) = type_conversion_table<T>::from_f32(scale * sum);
    }
}

void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_pre_t<float>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_dsv4_hc_pre_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_post

template <typename T>
static void ggml_compute_forward_dsv4_hc_post_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);

    // comb == NULL: identity mixing, each stream keeps its own residual
    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == dst->type);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * hc * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;
        const int64_t it     = ir / (n_embd * hc);

        const float xv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) x->data    + i0*nbx0 + it*nbx1));
        const float pv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) post->data + idst*nbp0 + it*nbp1));

        float sum = xv * pv;
        if (comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float rv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) residual->data + i0*nbr0 + isrc*nbr1 + it*nbr2));
                const float cv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) comb->data     + idst*nbc0 + isrc*nbc1 + it*nbc2));
                sum += rv * cv;
            }
        } else {
            sum += type_conversion_table<T>::to_f32(*(const T *) ((const char *) residual->data + i0*nbr0 + idst*nbr1 + it*nbr2));
        }

        *(T *) ((char *) dst->data + i0*nbd0 + idst*nbd1 + it*nbd2) = type_conversion_table<T>::from_f32(sum);
    }
}

void ggml_compute_forward_dsv4_hc_post(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_post_t<float>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_dsv4_hc_post_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k_mask

void ggml_compute_forward_top_k_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    if (dst->src[1] == nullptr) {
        ggml_compute_forward_top_k_mask_inplace(params, dst);
        return;
    }
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    GGML_ASSERT(dst->type == mask->type);
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t ts = ggml_type_size(dst->type);

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        const char * mask_row = (const char *) mask->data
            + (i1 % mask->ne[1])*mask->nb[1] + (i2 % mask->ne[2])*mask->nb[2] + (i3 % mask->ne[3])*mask->nb[3];
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        if (dst->type == GGML_TYPE_F16) {
            const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);
            for (int64_t c = 0; c < n_kv; ++c) {
                ((ggml_fp16_t *) dst_row)[c] = ninf;
            }
        } else {
            for (int64_t c = 0; c < n_kv; ++c) {
                ((float *) dst_row)[c] = -INFINITY;
            }
        }

        auto keep = [&](int32_t c) {
            if (c >= 0 && c < n_kv) {
                memcpy(dst_row + c*ts, mask_row + c*ts, ts);
            }
        };

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];

        for (int64_t j = 0; j < n_top; ++j) {
            const int32_t p = *(const int32_t *) (top_k_row + j*top_k->nb[0]);
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score) {
                const float s = *(const float *) ((const char *) score->data
                    + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                if (!(s > -INFINITY)) {
                    continue;
                }
            }
            if (!blocks) {
                keep(p);
                continue;
            }
            for (int64_t k = 0; k < n_blk; ++k) {
                keep(*(const int32_t *) ((const char *) blocks->data + k*blocks->nb[0] + p*blocks->nb[1]));
            }
        }

        if (extra) {
            const char * extra_row = (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3];
            for (int64_t j = 0; j < n_extra; ++j) {
                keep(*(const int32_t *) (extra_row + j*extra->nb[0]));
            }
        }
    }
}

// ggml_compute_forward_top_k_rows

// one list per group of n_group rows: the picks live in any row of the group, then the extra cells of each row
// the rows past ne1 that complete the last group have no picks and no extra cells
static void ggml_compute_forward_top_k_rows_grouped(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t ne1     = top_k->ne[1];
    const int64_t ne2     = top_k->ne[2];
    const int64_t ne3     = top_k->ne[3];
    const int64_t n_grp1  = (ne1 + n_group - 1)/n_group;
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const bool    is_list = dst->type == GGML_TYPE_I32;

    // bit j: the pick is live in row j of the group
    std::vector<uint32_t> rows_of(n_pick);

    auto store = [&](int64_t i1, int64_t i2, int64_t i3, int64_t e, int32_t c, bool keep) {
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
        switch (dst->type) {
            case GGML_TYPE_I32: ((int32_t     *) dst_row)[e] = c; break;
            case GGML_TYPE_F16: ((ggml_fp16_t *) dst_row)[e] = GGML_CPU_FP32_TO_FP16(keep ? 0.0f : -INFINITY); break;
            case GGML_TYPE_F32: ((float       *) dst_row)[e] = keep ? 0.0f : -INFINITY; break;
            default: GGML_ABORT("unsupported type");
        }
    };

    const int64_t n_groups = n_grp1*ne2*ne3;
    for (int64_t ig = params->ith; ig < n_groups; ig += params->nth) {
        const int64_t g  = ig % n_grp1;
        const int64_t i2 = (ig / n_grp1) % ne2;
        const int64_t i3 = ig / (n_grp1*ne2);

        std::fill(rows_of.begin(), rows_of.end(), 0);
        for (int64_t j = 0; j < n_group && g*n_group + j < ne1; ++j) {
            const int64_t i1 = g*n_group + j;
            const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];
            for (int64_t k = 0; k < n_top; ++k) {
                const int32_t p = *(const int32_t *) (top_k_row + k*top_k->nb[0]);
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (score) {
                    const float s = *(const float *) ((const char *) score->data
                        + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                    if (!(s > -INFINITY)) {
                        continue;
                    }
                }
                rows_of[p] |= 1u << j;
            }
        }

        // the list stores the cell once, the mask stores each row's visibility of it
        auto emit = [&](int64_t e, int32_t c, uint32_t rows) {
            c = c >= 0 && c < n_kv ? c : -1;
            if (is_list) {
                store(g, i2, i3, e, c, false);
                return;
            }
            for (int64_t j = 0; j < n_group; ++j) {
                store(g*n_group + j, i2, i3, e, c, c >= 0 && ((rows >> j) & 1));
            }
        };

        int64_t e = 0;
        for (int64_t p = 0; p < n_pick; ++p) {
            if (rows_of[p] == 0) {
                continue;
            }
            for (int64_t i = 0; i < n_blk; ++i) {
                const int32_t c = blocks ? *(const int32_t *) ((const char *) blocks->data + i*blocks->nb[0] + p*blocks->nb[1]) : (int32_t) p;
                emit(e++, c, rows_of[p]);
            }
        }
        for (int64_t j = 0; j < n_group; ++j) {
            const int64_t i1 = g*n_group + j;
            for (int64_t i = 0; i < n_extra; ++i) {
                const int32_t c = i1 < ne1 ? *(const int32_t *) ((const char *) extra->data
                    + i*extra->nb[0] + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3]) : -1;
                emit(e++, c, 1u << j);
            }
        }
        GGML_ASSERT(e <= n_res);
        for (; e < n_res; ++e) {
            emit(e, -1, 0);
        }
    }
}

static void ggml_compute_forward_top_k_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        ggml_compute_forward_top_k_rows_grouped(params, dst);
        return;
    }

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res   = dst->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const int ith = params->ith;
    const int nth = params->nth;

    // the picks are listed in pick order, as in the grouped path: the order of top_k is unspecified
    std::vector<int32_t> picks(n_top);

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];
        for (int64_t k = 0; k < n_top; ++k) {
            picks[k] = *(const int32_t *) (top_k_row + k*top_k->nb[0]);
        }
        std::sort(picks.begin(), picks.end());
        const char * extra_row = extra ? (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3] : nullptr;

        for (int64_t e = 0; e < n_res; ++e) {
            int32_t c = -1;
            if (e < n_top*n_blk) {
                const int32_t p = picks[e / n_blk];
                bool live = p >= 0 && p < n_pick;
                if (live && score) {
                    const float s = *(const float *) ((const char *) score->data
                        + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                    live = s > -INFINITY;
                }
                if (live) {
                    c = blocks ? *(const int32_t *) ((const char *) blocks->data + (e % n_blk)*blocks->nb[0] + p*blocks->nb[1]) : p;
                }
            } else if (e < n_top*n_blk + n_extra) {
                c = *(const int32_t *) (extra_row + (e - n_top*n_blk)*extra->nb[0]);
            }
            if (c < 0 || c >= n_kv) {
                c = -1;
            }

            switch (dst->type) {
                case GGML_TYPE_I32: ((int32_t     *) dst_row)[e] = c; break;
                case GGML_TYPE_F16: ((ggml_fp16_t *) dst_row)[e] = GGML_CPU_FP32_TO_FP16(c >= 0 ? 0.0f : -INFINITY); break;
                case GGML_TYPE_F32: ((float       *) dst_row)[e] = c >= 0 ? 0.0f : -INFINITY; break;
                default: GGML_ABORT("unsupported type");
            }
        }
    }
}

// ggml_compute_forward_rwkv_wkv7

static void ggml_compute_forward_rwkv_wkv7_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * r = (float *) dst->src[0]->data;
    float * w = (float *) dst->src[1]->data;
    float * k = (float *) dst->src[2]->data;
    float * v = (float *) dst->src[3]->data;
    float * a = (float *) dst->src[4]->data;
    float * b = (float *) dst->src[5]->data;

    int64_t t_stride = HEADS * head_size; // Same to C

    int64_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    int64_t h_stride_2d = head_size * head_size;

    #if defined(GGML_SIMD)
        #if defined(__ARM_FEATURE_SVE) || defined(__riscv_v)
            // scalar Route to scalar implementation       //TODO: Write SVE code and RVV code
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t i = 0; i < head_size; i++) {
                        int64_t t_h_i_offset = t_h_offset + i;
                        int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                        float v_val = v[t_h_i_offset];

                        float sa = 0, result = 0;
                        for (int64_t j = 0; j < head_size; j++) {
                            sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                        }

                        for (int64_t j = 0; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v_val * k_val;
                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            result += state_cur[h_2d_i_j_offset] * r_val;
                        }
                        dst_data[t_h_i_offset] = result;
                    }
                }
            }
        #else
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t ii = 0; ii < head_size; ii++) {
                        int64_t t_h_i_offset = t_h_offset + ii;
                        int64_t h_2d_i_offset = h_2d_offset + ii * h_stride;

                        GGML_F32_VEC v_vec = GGML_F32_VEC_SET1(v[t_h_i_offset]);

                        float sa = 0;
                        {
                            GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                            GGML_F32_VEC ax[GGML_F32_ARR];
                            GGML_F32_VEC ay[GGML_F32_ARR];
                            for (int64_t j = 0; j < head_size; j += GGML_F32_STEP) {
                                for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                    ax[kk] = GGML_F32_VEC_LOAD(&a[t_h_offset + j + kk * GGML_F32_EPR]);
                                    ay[kk] = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_offset + j + kk * GGML_F32_EPR]);
                                    sum[kk] = GGML_F32_VEC_FMA(sum[kk], ax[kk], ay[kk]);
                                }
                            }
                            GGML_F32_VEC_REDUCE(sa, sum);
                        }

                        GGML_F32_VEC sa_vec = GGML_F32_VEC_SET1(sa);

                        int64_t j = 0;
                        GGML_F32_VEC result_vec[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                        for (; j < head_size; j += GGML_F32_STEP) {
                            for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                int64_t t_h_j_offset = t_h_offset + j + kk * GGML_F32_EPR;
                                int64_t h_2d_i_j_offset = h_2d_i_offset + j + kk * GGML_F32_EPR;

                                GGML_F32_VEC r_vec = GGML_F32_VEC_LOAD(&r[t_h_j_offset]);
                                GGML_F32_VEC w_vec = GGML_F32_VEC_LOAD(&w[t_h_j_offset]);
                                GGML_F32_VEC k_vec = GGML_F32_VEC_LOAD(&k[t_h_j_offset]);
                                GGML_F32_VEC b_vec = GGML_F32_VEC_LOAD(&b[t_h_j_offset]);

                                k_vec = GGML_F32_VEC_MUL(v_vec, k_vec);

                                GGML_F32_VEC state_vec = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_j_offset]);
                                // kv + s * decay + sa * b
                                state_vec = GGML_F32_VEC_FMA(k_vec, state_vec, w_vec);
                                state_vec = GGML_F32_VEC_FMA(state_vec, sa_vec, b_vec);
                                GGML_F32_VEC_STORE(&state_cur[h_2d_i_j_offset], state_vec);

                                result_vec[kk] = GGML_F32_VEC_FMA(result_vec[kk], state_vec, r_vec);
                            }
                        }
                        GGML_F32_VEC_REDUCE(dst_data[t_h_i_offset], result_vec);

                        // There shouldn't be left-overs though.
                        for (; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v[t_h_i_offset] * k_val;

                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            dst_data[t_h_i_offset] += state_cur[h_2d_i_j_offset] * r_val;
                        }
                    }
                }
            }
        #endif
    #else
        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;
                int64_t t_h_offset = t_offset + h_offset;
                int64_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    int64_t t_h_i_offset = t_h_offset + i;
                    int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float v_val = v[t_h_i_offset];

                    float sa = 0, result = 0;
                    for (int64_t j = 0; j < head_size; j++) {
                        sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                    }

                    for (int64_t j = 0; j < head_size; j++) {
                        int64_t t_h_j_offset = t_h_offset + j;
                        int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float r_val = r[t_h_j_offset];
                        float w_val = w[t_h_j_offset];
                        float k_val = k[t_h_j_offset];
                        float b_val = b[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                        result += state_cur[h_2d_i_j_offset] * r_val;
                    }
                    dst_data[t_h_i_offset] = result;
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv7(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv7_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_map_custom1

void ggml_compute_forward_map_custom1(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];

    struct ggml_map_custom1_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom2

void ggml_compute_forward_map_custom2(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];

    struct ggml_map_custom2_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom3

void ggml_compute_forward_map_custom3(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * c = dst->src[2];

    struct ggml_map_custom3_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, c, params->ith, params->nth, p.userdata);
}

// internal ops (custom ops without a function, see ggml_custom_4d)

// dst = a*x + y
static void ggml_compute_forward_internal_saxpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(x, dst) && ggml_are_same_shape(y, dst));
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(dst));

    const float a = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS);

    const float * x_d   = (const float *) x->data;
    const float * y_d   = (const float *) y->data;
    float       * dst_d = (float *) dst->data;

    const int64_t n  = ggml_nelements(dst);
    const int64_t i0 = n*params->ith/params->nth;
    const int64_t i1 = n*(params->ith + 1)/params->nth;

    for (int64_t i = i0; i < i1; i++) {
        dst_d[i] = a*x_d[i] + y_d[i];
    }
}

typedef void (*ggml_internal_op_fun)(const ggml_compute_params * params, ggml_tensor * dst);

static const struct {
    const char         * id;
    ggml_internal_op_fun fun;
} ggml_internal_ops[] = {
    { "ggml_internal_saxpy",      ggml_compute_forward_internal_saxpy },
    { "ggml_internal_top_k_rows", ggml_compute_forward_top_k_rows     },
};

static ggml_internal_op_fun ggml_internal_op_find(const char * id) {
    for (const auto & op : ggml_internal_ops) {
        if (strcmp(op.id, id) == 0) {
            return op.fun;
        }
    }
    return nullptr;
}

bool ggml_cpu_internal_op_supported(const char * id) {
    return ggml_internal_op_find(id) != nullptr;
}

// ggml_compute_forward_custom

void ggml_compute_forward_custom(
    const struct ggml_compute_params * params,
          struct ggml_tensor * dst) {

    struct ggml_custom_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    if (p.fun == NULL) {
        const char * id = (const char *) p.userdata;
        const ggml_internal_op_fun fun = ggml_internal_op_find(id);
        if (fun == nullptr) {
            GGML_ABORT("%s: unknown internal op '%s'", __func__, id);
        }
        fun(params, dst);
        return;
    }

    p.fun(dst, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_cross_entropy_loss

static void ggml_compute_forward_cross_entropy_loss_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t nc = src0->ne[0];
    const int64_t nr = ggml_nrows(src0);
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    float * sums =  (float *) params->wdata;
    float * st   = ((float *) params->wdata) + nth + ith*nc;
    float sum_thread = 0.0f;

    GGML_ASSERT(params->wsize >= sizeof(float) * (nth + nth * nc));

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t row = ir0; row < ir1; ++row) {
        const int64_t i1 =  row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 =  row / (ne1 * ne2);

        const float * s0 = (const float *)((const char *) src0->data + i1*src0->nb[1] + i2*src0->nb[2] + i3*src0->nb[3]);
        const float * s1 = (const float *)((const char *) src1->data + i1*src1->nb[1] + i2*src1->nb[2] + i3*src1->nb[3]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum_softmax = ggml_vec_log_soft_max_f32(nc, st, s0, max);
        assert(sum_softmax >= 0.0);

        ggml_vec_add1_f32(nc, st, st, -sum_softmax);
        ggml_vec_mul_f32(nc, st, st, s1);

        float sum_st = 0.0f;
        ggml_vec_sum_f32(nc, &sum_st, st);
        sum_thread += sum_st;

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(st[i]));
            assert(!isinf(st[i]));
        }
#endif // NDEBUG
    }
    sums[ith] = sum_thread;
    ggml_barrier(params->threadpool);

    if (ith == 0) {
        float * dp = (float *) dst->data;
        ggml_vec_sum_f32(nth, dp, sums);
        dp[0] *= -1.0f / (float) nr;
    }
}

void ggml_compute_forward_cross_entropy_loss(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cross_entropy_loss_back

static void ggml_compute_forward_cross_entropy_loss_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad  = dst->src[0]; // gradient of forward pass output
    const ggml_tensor * src0f = dst->src[1]; // src0 of forward pass
    const ggml_tensor * src1f = dst->src[2]; // src1 of forward pass

    GGML_ASSERT(dst->nb[0]   == ggml_type_size(dst->type));
    GGML_ASSERT(src0f->nb[0] == ggml_type_size(src0f->type));
    GGML_ASSERT(src1f->nb[0] == ggml_type_size(src1f->type));
    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f) && ggml_are_same_shape(src0f, dst));

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nc = src0f->ne[0];
    const int64_t nr = ggml_nrows(src0f);
    const int64_t ne1 = src0f->ne[1];
    const int64_t ne2 = src0f->ne[2];

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float d_by_nr = ((const float *) grad->data)[0] / (float) nr;

    for (int64_t row = ir0; row < ir1; ++row) {
        const int64_t i1 =  row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 =  row / (ne1 * ne2);

        float       * ds0 = (float       *)((char       *) dst->data   + i1*dst->nb[1]   + i2*dst->nb[2]   + i3*dst->nb[3]);
        const float * s0  = (const float *)((const char *) src0f->data + i1*src0f->nb[1] + i2*src0f->nb[2] + i3*src0f->nb[3]);
        const float * s1  = (const float *)((const char *) src1f->data + i1*src1f->nb[1] + i2*src1f->nb[2] + i3*src1f->nb[3]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        // soft_max
        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum = ggml_vec_soft_max_f32(nc, ds0, s0, max);
        assert(sum > 0.0);
        ggml_vec_scale_f32(nc, ds0, 1.0/sum);

        // grad(src0f) = (softmax(src0f) - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr
        ggml_vec_sub_f32(nc, ds0, ds0, s1);
        ggml_vec_scale_f32(nc, ds0, d_by_nr);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(ds0[i]));
            assert(!isinf(ds0[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_cross_entropy_loss_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cross_entropy_loss_chunked and _back
//
// loss = mean_t (lse_t - logit_t[label_t]) over the tokens with label >= 0, logit_t = W^T h_t over the whole vocabulary, which is never stored.
// Everything is built from two register-tiled kernels over blocks of CE_VB vocabulary rows x CE_TB tokens (the blocks sit in L2):
//   ce_dot_block   S[token][row] = h_t . W_row, 4 x 4 tiles of vector accumulators (the GGML_F32_VEC macros: AVX512, AVX2, NEON; scalar fallback otherwise)
//   ce_axpy_block  out[o][:] += sum_i S[o][i] * X[i][:] over 4 output rows x 2 vectors
// and a threaded schedule that does the O(T V hidden) work once per op:
//   pass 1 (all three ops)  threads split the VOCABULARY, each keeps a running (max, sum exp) per token over its rows; one barrier; every thread
//                           combines the nth partials into lse_t. The weight is read once in total, whatever T is.
//   forward                 thread 0 sums lse_t - logit_t[label_t].
//   d_hidden                threads split the TOKENS; per vocabulary block: S = h . W, p = (exp(S - lse) - onehot) * grad / n_valid, d_h += p W.
//   d_weight                threads split the VOCABULARY (the same rows as pass 1); per block of own rows: S = h . W, p as above, dW_row += p h.
// The scalar version recomputed the log-sum-exp over the whole vocabulary on every thread for every token in d_weight (nth-fold redundant) and used
// scalar dot products. Results differ from it only by summation order (the test bounds that against a float64 reference).
// The `chunk_size` op parameter is kept for the CUDA kernels and is not used here.

namespace {

constexpr int CE_VB = 32;   // vocabulary rows per block
constexpr int CE_TB = 32;   // tokens per block

#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE)
typedef GGML_F32_VEC ce_vec;
#define CE_EPR            GGML_F32_EPR
#define CE_ZERO()         GGML_F32_VEC_ZERO
#define CE_LOAD(p)        GGML_F32_VEC_LOAD(p)
#define CE_STORE(p, v)    GGML_F32_VEC_STORE(p, v)
#define CE_SET1(x)        GGML_F32_VEC_SET1(x)
#define CE_FMA(acc, a, b) GGML_F32_VEC_FMA(acc, a, b)   // acc + a * b
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define CE_VEXP(x)        ggml_v_expf(x)
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
#define CE_VEXP(x)        ggml_v_expf(x)
#elif defined(__ARM_NEON) && defined(__aarch64__)
#define CE_VEXP(x)        ggml_v_expf(x)
#endif
#else
typedef float ce_vec;
#define CE_EPR            1
#define CE_ZERO()         0.0f
#define CE_LOAD(p)        (*(p))
#define CE_STORE(p, v)    (*(p) = (v))
#define CE_SET1(x)        (x)
#define CE_FMA(acc, a, b) ((acc) + (a) * (b))
#endif

// S[a * ldA + b * ldB] = dot(A[a], B[b]) for a < MA, b < MB
template <int MA, int MB>
inline void ce_dot_tile(const float * const * A, const float * const * B, int64_t hid, float * S, int ldA, int ldB) {
    ce_vec acc[MA][MB];
    for (int a = 0; a < MA; ++a) for (int b = 0; b < MB; ++b) acc[a][b] = CE_ZERO();
    int64_t d = 0;
    for (; d + CE_EPR <= hid; d += CE_EPR) {
        ce_vec va[MA], vb[MB];
        for (int a = 0; a < MA; ++a) va[a] = CE_LOAD(A[a] + d);
        for (int b = 0; b < MB; ++b) vb[b] = CE_LOAD(B[b] + d);
        for (int a = 0; a < MA; ++a) for (int b = 0; b < MB; ++b) acc[a][b] = CE_FMA(acc[a][b], va[a], vb[b]);
    }
    for (int a = 0; a < MA; ++a) {
        for (int b = 0; b < MB; ++b) {
            float buf[CE_EPR];
            CE_STORE(buf, acc[a][b]);
            float s = 0.0f;
            for (int i = 0; i < CE_EPR; ++i) s += buf[i];
            for (int64_t dd = d; dd < hid; ++dd) s += A[a][dd] * B[b][dd];
            S[a * ldA + b * ldB] = s;
        }
    }
}

template <int MA>
inline void ce_dot_mb(int mb, const float * const * A, const float * const * B, int64_t hid, float * S, int ldA, int ldB) {
    switch (mb) {
        case 4: ce_dot_tile<MA, 4>(A, B, hid, S, ldA, ldB); break;
        case 3: ce_dot_tile<MA, 3>(A, B, hid, S, ldA, ldB); break;
        case 2: ce_dot_tile<MA, 2>(A, B, hid, S, ldA, ldB); break;
        default: ce_dot_tile<MA, 1>(A, B, hid, S, ldA, ldB); break;
    }
}

// S[a * ldA + b * ldB] = dot(A[a], B[b]) for a < na, b < nb
inline void ce_dot_block(const float * const * A, int na, const float * const * B, int nb, int64_t hid, float * S, int ldA, int ldB) {
    for (int a = 0; a < na; a += 4) {
        const int ma = std::min(4, na - a);
        for (int b = 0; b < nb; b += 4) {
            const int mb = std::min(4, nb - b);
            float * s = S + a * ldA + b * ldB;
            switch (ma) {
                case 4: ce_dot_mb<4>(mb, A + a, B + b, hid, s, ldA, ldB); break;
                case 3: ce_dot_mb<3>(mb, A + a, B + b, hid, s, ldA, ldB); break;
                case 2: ce_dot_mb<2>(mb, A + a, B + b, hid, s, ldA, ldB); break;
                default: ce_dot_mb<1>(mb, A + a, B + b, hid, s, ldA, ldB); break;
            }
        }
    }
}

// out[o][:] += sum_i S[o * ldo + i * ldi] * X[i][:] for o < MO
template <int MO>
inline void ce_axpy_tile(float * const * out, const float * const * X, int ni, const float * S, int ldo, int ldi, int64_t hid) {
    int64_t d = 0;
    for (; d + 2 * CE_EPR <= hid; d += 2 * CE_EPR) {
        ce_vec a0[MO], a1[MO];
        for (int o = 0; o < MO; ++o) { a0[o] = CE_LOAD(out[o] + d); a1[o] = CE_LOAD(out[o] + d + CE_EPR); }
        for (int i = 0; i < ni; ++i) {
            const ce_vec x0 = CE_LOAD(X[i] + d), x1 = CE_LOAD(X[i] + d + CE_EPR);
            for (int o = 0; o < MO; ++o) {
                const ce_vec s = CE_SET1(S[o * ldo + i * ldi]);
                a0[o] = CE_FMA(a0[o], s, x0);
                a1[o] = CE_FMA(a1[o], s, x1);
            }
        }
        for (int o = 0; o < MO; ++o) { CE_STORE(out[o] + d, a0[o]); CE_STORE(out[o] + d + CE_EPR, a1[o]); }
    }
    for (; d + CE_EPR <= hid; d += CE_EPR) {
        ce_vec a0[MO];
        for (int o = 0; o < MO; ++o) a0[o] = CE_LOAD(out[o] + d);
        for (int i = 0; i < ni; ++i) {
            const ce_vec x0 = CE_LOAD(X[i] + d);
            for (int o = 0; o < MO; ++o) a0[o] = CE_FMA(a0[o], CE_SET1(S[o * ldo + i * ldi]), x0);
        }
        for (int o = 0; o < MO; ++o) CE_STORE(out[o] + d, a0[o]);
    }
    for (; d < hid; ++d) {
        for (int o = 0; o < MO; ++o) {
            float acc = out[o][d];
            for (int i = 0; i < ni; ++i) acc += S[o * ldo + i * ldi] * X[i][d];
            out[o][d] = acc;
        }
    }
}

inline void ce_axpy_block(float * const * out, int no, const float * const * X, int ni, const float * S, int ldo, int ldi, int64_t hid) {
    for (int o = 0; o < no; o += 4) {
        const int mo = std::min(4, no - o);
        switch (mo) {
            case 4: ce_axpy_tile<4>(out + o, X, ni, S + o * ldo, ldo, ldi, hid); break;
            case 3: ce_axpy_tile<3>(out + o, X, ni, S + o * ldo, ldo, ldi, hid); break;
            case 2: ce_axpy_tile<2>(out + o, X, ni, S + o * ldo, ldo, ldi, hid); break;
            default: ce_axpy_tile<1>(out + o, X, ni, S + o * ldo, ldo, ldi, hid); break;
        }
    }
}

// x[i] = exp(x[i] - sub) for i < n
inline void ce_exp_sub(float * x, int n, float sub) {
    for (int i = 0; i < n; ++i) x[i] -= sub;
    int i = 0;
#ifdef CE_VEXP
    for (; i + CE_EPR <= n; i += CE_EPR) CE_STORE(x + i, CE_VEXP(CE_LOAD(x + i)));
#endif
    for (; i < n; ++i) x[i] = expf(x[i]);
}

inline size_t ce_align(size_t x) { return (x + 63) & ~(size_t) 63; }

struct ce_layout {
    double  * psum;   // [nth][T] running sum exp(logit - pmax) of the rows of thread i
    float   * pmax;   // [nth][T]
    float   * tl;     // [T]  logit of the label (compact token index)
    float   * lse;    // [T]  private: log-sum-exp (compact token index)
    int32_t * idx;    // [T]  private: original index of the c-th valid token
    float   * S;      // private: CE_TB x CE_VB block of logits / softmax gradient
};

inline ce_layout ce_make_layout(const ggml_compute_params * params, int64_t T) {
    const int nth = params->nth, ith = params->ith;
    uint8_t * base = (uint8_t *) (((uintptr_t) params->wdata + 63) & ~(uintptr_t) 63);
    ce_layout L;
    L.psum = (double *) base;
    L.pmax = (float *) (L.psum + (size_t) nth * T);
    L.tl   = L.pmax + (size_t) nth * T;
    const size_t shared = ce_align((size_t) nth * T * (sizeof(double) + sizeof(float)) + (size_t) T * sizeof(float));
    const size_t priv   = ce_align((size_t) T * 2 * sizeof(float) + sizeof(float) * CE_TB * CE_VB);
    uint8_t * p = base + shared + (size_t) ith * priv;
    L.lse = (float *) p;
    L.idx = (int32_t *) (L.lse + T);
    L.S   = (float *) (L.idx + T);
    return L;
}

// pass 1: running (max, sum exp) per valid token over this thread's vocabulary blocks, then (after the barrier) lse for every valid token on every thread
inline void ce_lse_pass(const ggml_compute_params * params, const ce_layout & L, const float * h, const float * w, const int32_t * labels,
                        int64_t hid, int64_t T, int64_t V, int64_t nvalid) {
    const int nth = params->nth, ith = params->ith;
    const int64_t nblk = (V + CE_VB - 1) / CE_VB;
    const int64_t b0 = nblk * ith / nth, b1 = nblk * (ith + 1) / nth;
    float  * pmax = L.pmax + (size_t) ith * T;
    double * psum = L.psum + (size_t) ith * T;
    for (int64_t c = 0; c < nvalid; ++c) { pmax[c] = -INFINITY; psum[c] = 0.0; }
    // tl[c] is written by the one thread whose vocabulary blocks contain label c, and read only after the barrier below; the owner is unique,
    // so every entry is set exactly once (the label rows of all threads together cover the vocabulary)

    const float * wp[CE_VB];
    const float * tp[CE_TB];
    for (int64_t vb = b0; vb < b1; ++vb) {
        const int64_t j0 = vb * CE_VB;
        const int nv = (int) std::min<int64_t>(CE_VB, V - j0);
        for (int r = 0; r < nv; ++r) wp[r] = w + (j0 + r) * hid;
        for (int64_t c0 = 0; c0 < nvalid; c0 += CE_TB) {
            const int nt = (int) std::min<int64_t>(CE_TB, nvalid - c0);
            for (int a = 0; a < nt; ++a) tp[a] = h + (int64_t) L.idx[c0 + a] * hid;
            ce_dot_block(tp, nt, wp, nv, hid, L.S, CE_VB, 1);
            for (int a = 0; a < nt; ++a) {
                float * row = L.S + a * CE_VB;
                const int64_t c = c0 + a;
                const int64_t lab = labels[L.idx[c]];
                if (lab >= j0 && lab < j0 + nv) L.tl[c] = row[lab - j0];
                float m = row[0];
                for (int b = 1; b < nv; ++b) m = std::max(m, row[b]);
                ce_exp_sub(row, nv, m);
                float bs = 0.0f;
                for (int b = 0; b < nv; ++b) bs += row[b];
                const float om = pmax[c];
                const float nm = std::max(om, m);
                psum[c] = psum[c] * exp((double) (om - nm)) + (double) bs * exp((double) (m - nm));
                pmax[c] = nm;
            }
        }
    }
    ggml_barrier(params->threadpool);
    for (int64_t c = 0; c < nvalid; ++c) {
        float gm = -INFINITY;
        for (int i = 0; i < nth; ++i) gm = std::max(gm, L.pmax[(size_t) i * T + c]);
        double gs = 0.0;
        for (int i = 0; i < nth; ++i) {
            const float pm = L.pmax[(size_t) i * T + c];
            if (pm != -INFINITY) gs += L.psum[(size_t) i * T + c] * exp((double) (pm - gm));
        }
        L.lse[c] = gm + (float) log(gs);
    }
}

// p = (softmax - onehot) * scale for the block (rows of S hold logits on entry)
inline void ce_block_grad(float * S, int nt, int nv, int64_t j0, const ce_layout & L, int64_t c0, const int32_t * labels, float scale) {
    for (int a = 0; a < nt; ++a) {
        float * row = S + a * CE_VB;
        ce_exp_sub(row, nv, L.lse[c0 + a]);
        const int64_t lab = labels[L.idx[c0 + a]];
        if (lab >= j0 && lab < j0 + nv) row[lab - j0] -= 1.0f;
        for (int b = 0; b < nv; ++b) row[b] *= scale;
    }
}

} // namespace

size_t ggml_ce_chunked_work_size(int nth, int64_t T) {
    const size_t shared = ce_align((size_t) nth * T * (sizeof(double) + sizeof(float)) + (size_t) T * sizeof(float));
    const size_t priv   = ce_align((size_t) T * 2 * sizeof(float) + sizeof(float) * CE_TB * CE_VB);
    return shared + (size_t) nth * priv + 64;
}

static void ce_check_inputs(const ggml_tensor * hidden, const ggml_tensor * weight, const ggml_tensor * labels) {
    GGML_ASSERT(hidden->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->type == GGML_TYPE_F32);
    GGML_ASSERT(labels->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(hidden));
    GGML_ASSERT(ggml_is_contiguous(weight));
}

// compact index of the valid tokens (label >= 0), identical on every thread
static int64_t ce_build_index(const ce_layout & L, const int32_t * labels, int64_t T, int64_t V) {
    int64_t n = 0;
    for (int64_t t = 0; t < T; ++t) {
        if (labels[t] >= 0) {
            GGML_ASSERT(labels[t] < V);
            L.idx[n++] = (int32_t) t;
        }
    }
    return n;
}

static void ggml_compute_forward_cross_entropy_loss_chunked_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    // dst: scalar loss; src[0] = hidden [hidden_dim, seq_len], src[1] = lm_head_weight [hidden_dim, vocab_size], src[2] = labels [seq_len] int32 (< 0: ignored)
    const ggml_tensor * hidden = dst->src[0];
    const ggml_tensor * weight = dst->src[1];
    const ggml_tensor * labels = dst->src[2];
    ce_check_inputs(hidden, weight, labels);
    GGML_ASSERT(ggml_is_scalar(dst));

    const int64_t hid = hidden->ne[0], T = hidden->ne[1], V = weight->ne[1];
    GGML_ASSERT(params->wsize >= ggml_ce_chunked_work_size(params->nth, T));

    const ce_layout L = ce_make_layout(params, T);
    const int32_t * lab = (const int32_t *) labels->data;
    const int64_t nvalid = ce_build_index(L, lab, T, V);
    if (nvalid == 0) {
        if (params->ith == 0) ((float *) dst->data)[0] = 0.0f;
        return;
    }
    ce_lse_pass(params, L, (const float *) hidden->data, (const float *) weight->data, lab, hid, T, V, nvalid);
    if (params->ith == 0) {
        double sum = 0.0;
        for (int64_t c = 0; c < nvalid; ++c) sum += (double) L.lse[c] - (double) L.tl[c];
        ((float *) dst->data)[0] = (float) (sum / (double) nvalid);
    }
}

void ggml_compute_forward_cross_entropy_loss_chunked(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_cross_entropy_loss_chunked_f32(params, dst);
}

static void ggml_compute_forward_cross_entropy_loss_chunked_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    // src[0] = grad (scalar), src[1] = hidden [hidden_dim, seq_len], src[2] = lm_head_weight [hidden_dim, vocab_size], src[3] = labels [seq_len] int32
    // op_params: [chunk_size (unused on the CPU), grad_target: 0 = d_hidden, 1 = d_weight]
    const ggml_tensor * grad   = dst->src[0];
    const ggml_tensor * hidden = dst->src[1];
    const ggml_tensor * weight = dst->src[2];
    const ggml_tensor * labels = dst->src[3];
    ce_check_inputs(hidden, weight, labels);
    GGML_ASSERT(ggml_is_contiguous(dst));

    int32_t op_params[2];
    memcpy(op_params, dst->op_params, sizeof(op_params));
    const int32_t grad_target = op_params[1];

    const int64_t hid = hidden->ne[0], T = hidden->ne[1], V = weight->ne[1];
    const int ith = params->ith, nth = params->nth;
    GGML_ASSERT(params->wsize >= ggml_ce_chunked_work_size(nth, T));

    const float * h = (const float *) hidden->data;
    const float * w = (const float *) weight->data;
    const int32_t * lab = (const int32_t *) labels->data;
    float * out = (float *) dst->data;

    const ce_layout L = ce_make_layout(params, T);
    const int64_t nvalid = ce_build_index(L, lab, T, V);
    const float scale = ((const float *) grad->data)[0] / (float) std::max<int64_t>(nvalid, 1);

    if (nvalid == 0) {   // every thread takes this branch: no barrier is skipped unevenly
        const int64_t rows = grad_target == 0 ? T : V;
        const int64_t r0 = rows * ith / nth, r1 = rows * (ith + 1) / nth;
        memset(out + r0 * hid, 0, (r1 - r0) * hid * sizeof(float));
        return;
    }

    ce_lse_pass(params, L, h, w, lab, hid, T, V, nvalid);

    const float * wp[CE_VB];
    const float * tp[CE_TB];
    float * op[CE_VB > CE_TB ? CE_VB : CE_TB];

    if (grad_target == 0) {
        // d_hidden: threads split the valid tokens (contiguous in the compact index)
        const int64_t c0s = nvalid * ith / nth, c1s = nvalid * (ith + 1) / nth;
        for (int64_t c = c0s; c < c1s; ++c) memset(out + (int64_t) L.idx[c] * hid, 0, hid * sizeof(float));
        for (int64_t t = ith; t < T; t += nth) {      // ignored tokens: zero gradient
            if (lab[t] < 0) memset(out + t * hid, 0, hid * sizeof(float));
        }
        const int64_t nblk = (V + CE_VB - 1) / CE_VB;
        for (int64_t vb = 0; vb < nblk; ++vb) {
            const int64_t j0 = vb * CE_VB;
            const int nv = (int) std::min<int64_t>(CE_VB, V - j0);
            for (int r = 0; r < nv; ++r) wp[r] = w + (j0 + r) * hid;
            for (int64_t c0 = c0s; c0 < c1s; c0 += CE_TB) {
                const int nt = (int) std::min<int64_t>(CE_TB, c1s - c0);
                for (int a = 0; a < nt; ++a) { tp[a] = h + (int64_t) L.idx[c0 + a] * hid; op[a] = out + (int64_t) L.idx[c0 + a] * hid; }
                ce_dot_block(tp, nt, wp, nv, hid, L.S, CE_VB, 1);
                ce_block_grad(L.S, nt, nv, j0, L, c0, lab, scale);
                ce_axpy_block(op, nt, wp, nv, L.S, CE_VB, 1, hid);      // d_h[a] += sum_b p[a][b] W[b]
            }
        }
    } else {
        // d_weight: threads split the vocabulary blocks (the same ones as pass 1)
        const int64_t nblk = (V + CE_VB - 1) / CE_VB;
        const int64_t b0 = nblk * ith / nth, b1 = nblk * (ith + 1) / nth;
        for (int64_t vb = b0; vb < b1; ++vb) {
            const int64_t j0 = vb * CE_VB;
            const int nv = (int) std::min<int64_t>(CE_VB, V - j0);
            memset(out + j0 * hid, 0, (size_t) nv * hid * sizeof(float));
            for (int r = 0; r < nv; ++r) { wp[r] = w + (j0 + r) * hid; op[r] = out + (j0 + r) * hid; }
            for (int64_t c0 = 0; c0 < nvalid; c0 += CE_TB) {
                const int nt = (int) std::min<int64_t>(CE_TB, nvalid - c0);
                for (int a = 0; a < nt; ++a) tp[a] = h + (int64_t) L.idx[c0 + a] * hid;
                ce_dot_block(tp, nt, wp, nv, hid, L.S, CE_VB, 1);
                ce_block_grad(L.S, nt, nv, j0, L, c0, lab, scale);
                ce_axpy_block(op, nv, tp, nt, L.S, 1, CE_VB, hid);      // dW[b] += sum_a p[a][b] h[a]
            }
        }
    }
}

void ggml_compute_forward_cross_entropy_loss_chunked_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_cross_entropy_loss_chunked_back_f32(params, dst);
}

// ggml_compute_forward_glu_back

static void ggml_compute_forward_glu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * gate = dst->src[1];
    const ggml_tensor * up   = dst->src[2];

    GGML_ASSERT(grad->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->type == GGML_TYPE_F32);
    GGML_ASSERT(up->type   == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(gate));
    GGML_ASSERT(ggml_is_contiguous_1(up));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    int32_t op_params[2];
    memcpy(op_params, dst->op_params, sizeof(op_params));
    const enum ggml_glu_op glu_op      = (enum ggml_glu_op) op_params[0];
    const int32_t          grad_target = op_params[1];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = gate->ne[0];
    const int64_t nr = ggml_nrows(gate);

    // rows per thread
    const int64_t dr = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ir++) {
        const float * grad_row = (const float *) ((const char *) grad->data + ir * grad->nb[1]);
        const float * gate_row = (const float *) ((const char *) gate->data + ir * gate->nb[1]);
        const float * up_row   = (const float *) ((const char *) up->data   + ir * up->nb[1]);
        float       * dst_row  = (float *)       ((char *)       dst->data  + ir * dst->nb[1]);

        switch (glu_op) {
            case GGML_GLU_OP_SWIGLU: {
                if (grad_target == 0) {
                    // d_gate = grad * up * silu_deriv(gate)
                    // silu(x) = x * sigmoid(x)
                    // silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
                    for (int64_t i = 0; i < nc; i++) {
                        const float g     = gate_row[i];
                        const float sig_g = 1.0f / (1.0f + expf(-g));
                        const float silu_deriv = sig_g * (1.0f + g * (1.0f - sig_g));
                        dst_row[i] = grad_row[i] * up_row[i] * silu_deriv;
                    }
                } else {
                    // d_up = grad * silu(gate)
                    for (int64_t i = 0; i < nc; i++) {
                        const float g     = gate_row[i];
                        const float sig_g = 1.0f / (1.0f + expf(-g));
                        const float silu_g = g * sig_g;
                        dst_row[i] = grad_row[i] * silu_g;
                    }
                }
            } break;
            case GGML_GLU_OP_GEGLU: {
                // gelu (tanh approx): y = 0.5*x*(1 + tanh(s)),  s = sqrt(2/pi)*x*(1 + 0.044715*x^2)
                // gelu'(x) = 0.5*(1+t) + 0.5*x*(1-t^2)*ds, ds = sqrt(2/pi)*(1 + 3*0.044715*x^2)
                if (grad_target == 0) {
                    for (int64_t i = 0; i < nc; i++) {
                        const float x  = gate_row[i];
                        const float s  = SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x);
                        const float t  = tanhf(s);
                        const float ds = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_COEF_A * x * x);
                        const float gelu_prime = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * ds;
                        dst_row[i] = grad_row[i] * up_row[i] * gelu_prime;
                    }
                } else {
                    for (int64_t i = 0; i < nc; i++) {
                        const float x = gate_row[i];
                        const float s = SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x);
                        const float t = tanhf(s);
                        const float gelu_x = 0.5f * x * (1.0f + t);
                        dst_row[i] = grad_row[i] * gelu_x;
                    }
                }
            } break;
            case GGML_GLU_OP_GEGLU_ERF: {
                // gelu_erf: y = 0.5*x*(1 + erf(x/sqrt2))
                // gelu_erf'(x) = 0.5*(1 + erf(x/sqrt2)) + x * exp(-x^2/2) / sqrt(2*pi)
                static const float ONE_OVER_SQRT_2PI = 0.39894228040143267793994605993439f;
                if (grad_target == 0) {
                    for (int64_t i = 0; i < nc; i++) {
                        const float x  = gate_row[i];
                        const float e  = erff(x * SQRT_2_INV);
                        const float gp = 0.5f * (1.0f + e) + x * expf(-0.5f * x * x) * ONE_OVER_SQRT_2PI;
                        dst_row[i] = grad_row[i] * up_row[i] * gp;
                    }
                } else {
                    for (int64_t i = 0; i < nc; i++) {
                        const float x = gate_row[i];
                        const float gelu_x = 0.5f * x * (1.0f + erff(x * SQRT_2_INV));
                        dst_row[i] = grad_row[i] * gelu_x;
                    }
                }
            } break;
            case GGML_GLU_OP_GEGLU_QUICK: {
                // gelu_quick: y = x * sigmoid(-c * x), with c = GELU_QUICK_COEF = -1.702
                //   so s = 1/(1 + exp(c*x))
                // y'(x) = s + x * (-c) * s * (1 - s)
                if (grad_target == 0) {
                    for (int64_t i = 0; i < nc; i++) {
                        const float x  = gate_row[i];
                        const float s  = 1.0f / (1.0f + expf(GELU_QUICK_COEF * x));
                        const float gp = s + (-GELU_QUICK_COEF) * x * s * (1.0f - s);
                        dst_row[i] = grad_row[i] * up_row[i] * gp;
                    }
                } else {
                    for (int64_t i = 0; i < nc; i++) {
                        const float x = gate_row[i];
                        const float s = 1.0f / (1.0f + expf(GELU_QUICK_COEF * x));
                        dst_row[i] = grad_row[i] * x * s;
                    }
                }
            } break;
            default: {
                GGML_ABORT("unsupported glu op for backward: %d", (int) glu_op);
            }
        }
    }
}

void ggml_compute_forward_glu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_back_f32(params, dst);
}

// ggml_compute_forward_mul_mat_lora
//
// dst = W^T @ X + scale * B^T @ (A^T @ X)
// W: [hidden_in, hidden_out] = src0
// X: [hidden_in, seq_len]    = src1
// A: [hidden_in, rank]       = src2
// B: [rank, hidden_out]      = src3
// scale: op_params[0]
//
// Two-phase: (1) all threads compute AX into work buffer, (2) each thread
// computes its portion of the output.

static void ggml_compute_forward_mul_mat_lora_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * X = dst->src[1];
    const ggml_tensor * A = dst->src[2];
    const ggml_tensor * B = dst->src[3];

    // X, A, B must be F32; W can be quantized
    GGML_ASSERT(X->type == GGML_TYPE_F32);
    GGML_ASSERT(A->type == GGML_TYPE_F32);
    GGML_ASSERT(B->type == GGML_TYPE_F32);

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    const int64_t hidden_in  = W->ne[0];
    const int64_t hidden_out = W->ne[1];
    const int64_t seq_len    = X->ne[1];
    const int64_t rank       = A->ne[1];

    const float * X_data = (const float *) X->data;
    const float * A_data = (const float *) A->data;
    const float * B_data = (const float *) B->data;
    float       * dst_data = (float *) dst->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // Work buffer layout: AX [rank * seq_len] + W_row_buf [hidden_in] (for dequantized W row)
    float * AX = (float *) params->wdata;
    // Per-thread dequantization buffer after the shared AX buffer
    float * W_row_buf = AX + rank * seq_len + (int64_t)ith * hidden_in;

    const bool w_is_f32 = (W->type == GGML_TYPE_F32);
    const float * W_data = w_is_f32 ? (const float *) W->data : NULL;

    // Dequantization function for quantized W
    const struct ggml_type_traits * w_traits = NULL;
    if (!w_is_f32) {
        w_traits = ggml_get_type_traits(W->type);
        GGML_ASSERT(w_traits->to_float && "W type must support dequantization");
    }

    // Phase 1: Compute AX = A^T @ X → [rank, seq_len]
    // Parallelize over seq positions
    {
        const int64_t ds = (seq_len + nth - 1) / nth;
        const int64_t s0 = ds * ith;
        const int64_t s1 = MIN(s0 + ds, seq_len);

        for (int64_t s = s0; s < s1; s++) {
            for (int64_t r = 0; r < rank; r++) {
                float sum = 0.0f;
                for (int64_t h = 0; h < hidden_in; h++) {
                    sum += A_data[h + hidden_in * r] * X_data[h + hidden_in * s];
                }
                AX[r + rank * s] = sum;
            }
        }
    }

    // Barrier: all threads must finish AX before Phase 2
    ggml_barrier(params->threadpool);

    // Phase 2: Compute dst = W^T @ X + scale * B^T @ AX → [hidden_out, seq_len]
    // Parallelize over output rows (hidden_out dimension)
    {
        const int64_t do_ = (hidden_out + nth - 1) / nth;
        const int64_t o0 = do_ * ith;
        const int64_t o1 = MIN(o0 + do_, hidden_out);

        for (int64_t o = o0; o < o1; o++) {
            // Get W row for this output dimension
            const float * w_row;
            if (w_is_f32) {
                w_row = W_data + hidden_in * o;
            } else {
                // Dequantize W row: W[*, o] stored at row o
                const void * w_src = (const char *) W->data + o * W->nb[1];
                w_traits->to_float(w_src, W_row_buf, hidden_in);
                w_row = W_row_buf;
            }

            for (int64_t s = 0; s < seq_len; s++) {
                // W^T @ X part: sum_h W[h, o] * X[h, s]
                float val = 0.0f;
                for (int64_t h = 0; h < hidden_in; h++) {
                    val += w_row[h] * X_data[h + hidden_in * s];
                }

                // scale * B^T @ AX part: scale * sum_r B[r, o] * AX[r, s]
                float lora_val = 0.0f;
                for (int64_t r = 0; r < rank; r++) {
                    lora_val += B_data[r + rank * o] * AX[r + rank * s];
                }
                val += scale * lora_val;

                dst_data[o + hidden_out * s] = val;
            }
        }
    }
}

void ggml_compute_forward_mul_mat_lora(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_mul_mat_lora_f32(params, dst);
}

static void ggml_compute_forward_opt_step_adamw_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * src0_grad    = dst->src[1];
    const ggml_tensor * src0_grad_m  = dst->src[2];
    const ggml_tensor * src0_grad_v  = dst->src[3];
    const ggml_tensor * adamw_params = dst->src[4];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_m));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_v));
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float * adamw_params_ptr = ggml_get_data_f32(adamw_params);

    const float alpha  = adamw_params_ptr[0];
    const float beta1  = adamw_params_ptr[1];
    const float beta2  = adamw_params_ptr[2];
    const float eps    = adamw_params_ptr[3];
    const float wd     = adamw_params_ptr[4];
    const float beta1h = adamw_params_ptr[5];
    const float beta2h = adamw_params_ptr[6];
    const float keep   = 1.f - alpha * wd;
    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const size_t offset = i03*nb03 + i02*nb02 + i01*nb01;

        float       * w = (float       *) ((char       *) src0->data        + offset); // weight
        const float * g = (const float *) ((const char *) src0_grad->data   + offset); // grad
        float       * m = (float       *) ((char       *) src0_grad_m->data + offset);
        float       * v = (float       *) ((char       *) src0_grad_v->data + offset);

        for (int i00 = 0; i00 < ne00; ++i00) {
            // Skip update if gradient is NaN or Inf to prevent crash cascade
            if (!std::isfinite(g[i00])) {
                continue;
            }

            m[i00] = m[i00]*beta1 +        g[i00]*(1.0f - beta1);
            v[i00] = v[i00]*beta2 + g[i00]*g[i00]*(1.0f - beta2);

            const float mh =       m[i00]*beta1h;
            const float vh = sqrtf(v[i00]*beta2h) + eps;

            // The weight decay is applied independently of the Adam momenta m and v.
            // This is NOT equivalent to l2 regularization that adds w[i00]*w[i00] to the loss.
            // See: https://arxiv.org/pdf/1711.05101v3.pdf
            w[i00] = w[i00] * keep - alpha * mh / vh;
        }
    }
}

void ggml_compute_forward_opt_step_adamw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_adamw_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_sgd_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * src0_grad  = dst->src[1];
    const ggml_tensor * sgd_params = dst->src[2];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_nelements(sgd_params) == 2);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1) / nth;

    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // using adamw param subset we care about - alpha, wd - could have a separate struct
    const float * sgd_params_ptr   = ggml_get_data_f32(sgd_params);
    const float   alpha            = sgd_params_ptr[0];
    const float   keep             = 1.f - alpha * sgd_params_ptr[1];

    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

        const size_t offset = i03 * nb03 + i02 * nb02 + i01 * nb01;

        float *       w = (float *) ((char *) src0->data + offset);                   // weight
        const float * g = (const float *) ((const char *) src0_grad->data + offset);  // grad

        for (int i00 = 0; i00 < ne00; ++i00) {
            w[i00] = w[i00] * keep - alpha * g[i00];
        }
    }
}

void ggml_compute_forward_opt_step_sgd(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_sgd_f32(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - sgd is F32 only");
            }
    }
}

// ggml_compute_forward_dsa_attn (see ggml_dsa_attn in ggml.h): the reference for the fused sparse latent attention.
// One (query, head) pair per work item: scores over the valid slots, softmax, weighted sum of the selected latent rows.

void ggml_compute_forward_dsa_attn(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * qa  = dst->src[0];
    const ggml_tensor * ckv = dst->src[1];
    const ggml_tensor * idx = dst->src[2];

    const int64_t lora   = qa->ne[0];
    const int64_t n_head = qa->ne[1];
    const int64_t T      = qa->ne[2];
    const int64_t width  = idx->ne[0];
    const int64_t N      = ckv->ne[1];
    const float   scale  = ggml_get_op_params_f32(dst, 0);
    const bool    is_f16 = ckv->type == GGML_TYPE_F16;
    // the row loads below index a row as a flat array (ggml_dsa_attn asserts the same); qa, idx and dst rows are positioned through
    // nb[1] / nb[2] (a padded or permuted row stride is fine) and only the first lora / width elements of a row are read
    GGML_ASSERT(ckv->type == GGML_TYPE_F32 || ckv->type == GGML_TYPE_F16); // load_row below handles exactly these two (ggml_dsa_attn asserts the same)
    GGML_ASSERT(ckv->nb[0] == ggml_type_size(ckv->type) && qa->nb[0] == sizeof(float) && idx->nb[0] == sizeof(int32_t));

    // shapes (asserted in ggml_dsa_attn): ckv rows are exactly lora elements (qa->ne[0] == ckv->ne[0]), idx is [width, T] so the token
    // stride is idx->nb[1], and no ckv row is read for an idx value outside [0, N)
    GGML_ASSERT(ckv->ne[0] == lora && idx->ne[1] == T);
    std::vector<float> p(width);
    std::vector<float> row(lora);
    std::vector<double> acc(lora); // per-thread accumulator, cleared per (query, head) item

    auto load_row = [&](int32_t cell) {
        const char * src = (const char *) ckv->data + (size_t) cell * ckv->nb[1];
        if (is_f16) {
            for (int64_t d = 0; d < lora; ++d) {
                row[d] = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) src)[d]);
            }
        } else {
            // src is the row start (cell * nb[1]); only the first lora elements are read and nb[0] == sizeof(float) is asserted
            // above, so a padded nb[1] is harmless: the stride only positions the row, it never sets the row length
            memcpy(row.data(), src, lora * sizeof(float));
        }
    };

    for (int64_t item = params->ith; item < T * n_head; item += params->nth) {
        const int64_t t = item / n_head;
        const int64_t h = item % n_head;
        const float * q = (const float *) ((const char *) qa->data + h * qa->nb[1] + t * qa->nb[2]);
        const int32_t * ix = (const int32_t *) ((const char *) idx->data + t * idx->nb[1]);
        float * o = (float *) ((char *) dst->data + h * dst->nb[1] + t * dst->nb[2]);

        float m = -INFINITY;
        for (int64_t s = 0; s < width; ++s) {
            if (ix[s] < 0 || ix[s] >= N) {
                p[s] = -INFINITY;
                continue;
            }
            load_row(ix[s]);
            double dot = 0.0;
            for (int64_t d = 0; d < lora; ++d) {
                dot += (double) q[d] * (double) row[d];
            }
            p[s] = (float) dot * scale;
            m = std::max(m, p[s]);
        }
        for (int64_t d = 0; d < lora; ++d) {
            o[d] = 0.0f;
        }
        if (m == -INFINITY) {
            continue; // no valid slot
        }
        double l = 0.0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int64_t s = 0; s < width; ++s) {
            // p[s] is -INFINITY only for the invalid slots skipped in pass 1 (ix[s] out of range, so ix[s] is never used as an
            // index here) or for a score that overflowed the float range. Skipping it is exact when m is finite: its weight
            // exp(-inf - m) = 0 adds nothing to l or acc, and m is the max over the other slots (every p[s] <= m, so the slot that sets m
            // gets weight 1 and l >= 1: no 0 / 0). If EVERY valid score overflowed, m == -INFINITY and the output is zero above
            if (p[s] == -INFINITY) {
                continue;
            }
            const double w = exp((double) (p[s] - m));
            l += w;
            load_row(ix[s]);
            for (int64_t d = 0; d < lora; ++d) {
                acc[d] += w * (double) row[d];
            }
        }
        for (int64_t d = 0; d < lora; ++d) {
            o[d] = (float) (acc[d] / l);
        }
    }
}

// ggml_compute_forward_dsa_idx_reduce (see ggml_dsa_idx_reduce in ggml.h): out[p, t] = sum_h w[h, t] * relu(scale * s[p, h, t])

void ggml_compute_forward_dsa_idx_reduce(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * s = dst->src[0];
    const ggml_tensor * w = dst->src[1];

    const int64_t n_pool = s->ne[0];
    const int64_t H      = s->ne[1];
    const int64_t T      = s->ne[2];
    const float   scale  = ggml_get_op_params_f32(dst, 0);
    // w is [H, T] and s is [n_pool, H, T]: ggml_dsa_idx_reduce asserts w->ne[0] == s->ne[1] && w->ne[1] == s->ne[2] (ggml.c)
    GGML_ASSERT(w->ne[0] == H && w->ne[1] == T);
    GGML_ASSERT(ggml_is_contiguous(s) && ggml_is_contiguous(w) && ggml_is_contiguous(dst)); // indexed as p + n_pool * (h + H * t) and t * H + h

    for (int64_t t = params->ith; t < T; t += params->nth) {
        const float * wt = (const float *) w->data + t * H;
        float * o = (float *) dst->data + t * n_pool;
        for (int64_t p = 0; p < n_pool; ++p) {
            float acc = 0.0f;
            for (int64_t h = 0; h < H; ++h) {
                const float x = ((const float *) s->data)[p + n_pool * (h + H * t)] * scale;
                acc += wt[h] * (x > 0.0f ? x : 0.0f);
            }
            o[p] = acc;
        }
    }
}

// ggml_compute_forward_dsv4_actq (see ggml_dsv4_actq in ggml.h): block quantize + dequantize simulation of kernel.py act_quant_kernel (fp8 e4m3, inplace branch) and
// fp4_quant_kernel (fp4 e2m1, inplace branch). float32 throughout (the kernel computes in FP32).

// e4m3fn value nearest to v (|v| <= 448, round to nearest even; subnormals step 2^-9). Exact: the step is a power of two, so |v| / step and the product are exact.
static inline float dsv4_e4m3_round(float v) {
    const float a = fabsf(v);
    int e;
    frexpf(a, &e);                         // a = m * 2^e, m in [0.5, 1): floor(log2 a) = e - 1 (a == 0 gives e = 0, handled by the max below)
    const int es = std::max(e - 1 - 3, -9);   // 3 mantissa bits; the subnormal range (a < 2^-6) shares the step 2^-9
    const float step = ldexpf(1.0f, es);
    return copysignf(rintf(a / step) * step, v);
}

// e2m1 value nearest to v (|v| <= 6): codes 0, .5, 1, 1.5, 2, 3, 4, 6; a tie goes to the even code (the thresholds below)
static inline float dsv4_e2m1_round(float v) {
    static const float val[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const float a = fabsf(v);
    int code = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return copysignf(val[code], v);
}

// fast_round_scale (kernel.py:25-37): 2^ceil(log2(x)) from the float bits, x >= 2^-126 normal
static inline float dsv4_pow2_ceil(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const int k = (int) ((bits >> 23) & 0xFF) - 127 + ((bits & ((1u << 23) - 1)) != 0 ? 1 : 0);
    const uint32_t sb = (uint32_t) (k + 127) << 23;
    float s;
    memcpy(&s, &sb, sizeof(s));
    return s;
}

// ggml_compute_forward_dsv4_moe_wsum (see ggml_dsv4_moe_wsum): dst[e, t] = ((x[e,0,t] * w[0,t]) + x[e,1,t] * w[1,t]) + ..., one thread per (token, slice of e)
// Every product is rounded to float before it is added, exactly like the plain graph (GGML_OP_MUL then GGML_OP_ADD per slot): with free FMA contraction
// (GCC's default -ffp-contract=fast) the compiler fused `acc + x * w` into one fma, so the fused node differed from the plain loop by an ulp, which an F16
// activation round trip downstream amplified to 3.4e-4 on a layer of the tiny F16 control model (Task 17, test_f16_control_build_strict_pass_and_the_f16_extra).
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void ggml_compute_forward_dsv4_moe_wsum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
#if defined(__clang__)
  #pragma clang fp contract(off)
#endif
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_contiguous(w) && ggml_is_contiguous(dst));
    const int64_t ne = x->ne[0], n_used = x->ne[1], T = x->ne[2];
    const float * xd = (const float *) x->data;
    const float * wd = (const float *) w->data;
    float * dd = (float *) dst->data;
    for (int64_t t = params->ith; t < T; t += params->nth) {
        float * y = dd + t * ne;
        const float * xt = xd + t * ne * n_used;
        const float * wt = wd + t * n_used;
        for (int64_t e = 0; e < ne; ++e) {
            float acc = xt[e] * wt[0];
            for (int64_t i = 1; i < n_used; ++i) {
                const float m = xt[i * ne + e] * wt[i];
                acc = acc + m;
            }
            y[e] = acc;
        }
    }
}

// ggml_compute_forward_dsv4_idx_score (see ggml_dsv4_idx_score): dst[s, t] = mask[s, t] + sum_h relu(dot(q[:, h, t], k[:, s])) * w[h, t].
// The dot accumulates over d = 0.. and the head sum over h = 0.. in order, float32 (no fma contraction is asked for: the compiler may contract, a
// device kernel reorders; the contract is float noise). One task per (token, block of 32 keys).
void ggml_compute_forward_dsv4_idx_score(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * q = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    GGML_ASSERT(k->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(k->nb[0] == sizeof(float) && ggml_is_contiguous(q) && ggml_is_contiguous(w) && ggml_is_contiguous(m) && ggml_is_contiguous(dst));
    // batched form (ggml_dsv4_idx_score_batched): src[4] = slots I32 [B]; query row t of the flattened [Tq * B] rows reads the key slab slots[t / Tq]
    const ggml_tensor * sl = dst->src[4];
    const int64_t dh = k->ne[0], n_vis = k->ne[1], nh = q->ne[1], Tq = q->ne[2], T = Tq * q->ne[3];
    GGML_ASSERT(sl != nullptr || q->ne[3] == 1);
    const int64_t BS = 32, n_blk = (n_vis + BS - 1) / BS, n_task = n_blk * T;
    for (int64_t task = params->ith; task < n_task; task += params->nth) {
        const int64_t t = task / n_blk, s0 = (task % n_blk) * BS, s1 = std::min(s0 + BS, n_vis);
        const float * qt = (const float *) q->data + t * nh * dh;
        const float * wt = (const float *) w->data + t * nh;
        const char  * kb = (const char *) k->data;
        if (sl) {
            const int32_t slot = ((const int32_t *) sl->data)[t / Tq];
            GGML_ASSERT(slot >= 0 && slot < k->ne[2]);
            kb += (size_t) slot * k->nb[2];
        }
        for (int64_t s = s0; s < s1; ++s) {
            const float * ks = (const float *) (kb + s * k->nb[1]);
            float acc = 0.0f;
            for (int64_t h = 0; h < nh; ++h) {
                const float * qh = qt + h * dh;
                float dot = 0.0f;
                for (int64_t d = 0; d < dh; ++d) {
                    dot += qh[d] * ks[d];
                }
                acc += (dot > 0.0f ? dot : 0.0f) * wt[h];
            }
            ((float *) dst->data)[t * n_vis + s] = acc + ((const float *) m->data)[t * n_vis + s];
        }
    }
}

// ggml_compute_forward_dsv4_topk (see ggml_dsv4_topk): the first k columns of the descending argsort with the lowest-index tie-break of ARGSORT
// (value desc, then index asc; -0.0 == +0.0). One task per row.
void ggml_compute_forward_dsv4_topk(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    GGML_ASSERT(a->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32 && a->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    const int64_t n = a->ne[0], rows = a->ne[1], k = dst->ne[0];
    GGML_ASSERT(k > 0 && k <= n);
    std::vector<int32_t> idx(n);
    for (int64_t r = params->ith; r < rows; r += params->nth) {
        const float * x = (const float *) ((const char *) a->data + r * a->nb[1]);
        for (int64_t i = 0; i < n; ++i) {
            idx[i] = (int32_t) i;
        }
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [x](int32_t i, int32_t j) { return x[i] > x[j] || (x[i] == x[j] && i < j); });
        std::copy(idx.begin(), idx.begin() + k, (int32_t *) dst->data + r * k);
    }
}

// ggml_compute_forward_littlebit_mul_mat (see ggml_littlebit_mul_mat). Float path, no popcount:
// phase 1: a[b][j] = l[j] * sum_i V[i][j] * (g[i] * x[b][i])   (work items: batch column x rank byte)
// phase 2: y[b][k] = h[k] * sum_j U[k][j] * a[b][j]            (work items: output row k)
// The two phases are separated by a barrier; the latent activations live in params->wdata.
// Act bits < 16 run the integer path (R1a): int8 codes, int32 sums, rescale by the grid scales.
// Activation grid (ggml_littlebit_set_act_bits): s = max|v| / qmax (1 for an all-zero row), q = clamp(nearbyint(v / s), -qmax, qmax), v := q * s.
// F32 arithmetic, half-to-even rounding (the default rounding mode), the same function as scripts/littlebit/act_quant.py.
static float lb_act_scale(const float * v, int64_t n, int qmax) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        amax = std::max(amax, std::fabs(v[i]));
    }
    return amax > 0.0f ? amax / (float) qmax : 1.0f;
}

// Integer code of the grid: q = clamp(nearbyint(v / s), -qmax, qmax); the activation is q * s. A6 and A4 use the same int8 container.
static inline int32_t lb_act_code(float v, float s, int qmax) {
    const float q = std::nearbyint(v / s);
    return (int32_t) std::min(std::max(q, (float) -qmax), (float) qmax);
}

void ggml_compute_forward_littlebit_mul_mat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * u = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * h = dst->src[3];
    const ggml_tensor * g = dst->src[4];
    const ggml_tensor * l = dst->src[5];
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t d_out = u->ne[1];
    const int64_t d_in  = v->ne[1];
    const int64_t r     = l->ne[0];
    const int64_t rb    = u->ne[0];
    const int64_t n     = x->ne[1];

    const int act_bits = ggml_littlebit_get_act_bits(dst);
    const int qmax = act_bits < 16 ? (1 << (act_bits - 1)) - 1 : 0;

    const ggml_fp16_t * h16 = (const ggml_fp16_t *) h->data;
    const ggml_fp16_t * g16 = (const ggml_fp16_t *) g->data;
    const ggml_fp16_t * l16 = (const ggml_fp16_t *) l->data;
    float * a = (float *) params->wdata;   // [n][rb * 8], padded so each rank byte writes 8 slots
    const int64_t a_stride = rb * 8;

    if (qmax) {
        // Integer path (act bits < 16, R1a): int8 activations against +-1 signs, int32 accumulation, rescale.
        // Workspace layout: a[n][a_stride] F32 | s_t[n] | s_a[n] | qa[n][a_stride] int8 | qt[n][d_in] int8 (ggml_littlebit_wsize).
        // Overflow bound: every int32 sum has at most max(d_in, rb * 8) terms of magnitude <= qmax.
        GGML_ASSERT((uint64_t) std::max<int64_t>(d_in, a_stride) * (uint64_t) qmax < (1ull << 31));
        float * s_t = a + n * a_stride;
        float * s_a = s_t + n;
        int8_t * qa = (int8_t *) (s_a + n);
        int8_t * qt = qa + n * a_stride;
        GGML_ASSERT(params->wsize >= ggml_littlebit_wsize(u->ne[0], d_in, n, act_bits));

        // phase 0: t = x * g of every token, its grid scale and its int8 codes
        {
            std::vector<float> t(d_in);
            for (int64_t b = params->ith; b < n; b += params->nth) {
                const float * xb = (const float *) ((const char *) x->data + b * x->nb[1]);
                for (int64_t i = 0; i < d_in; ++i) {
                    t[i] = xb[i] * GGML_CPU_FP16_TO_FP32(g16[i]);
                }
                const float s = lb_act_scale(t.data(), d_in, qmax);
                s_t[b] = s;
                for (int64_t i = 0; i < d_in; ++i) {
                    qt[b * d_in + i] = (int8_t) lb_act_code(t[i], s, qmax);
                }
            }
        }
        ggml_barrier(params->threadpool);

        // phase 1: a[b][j] = (s_t * sum_i V[i][j] * qt[b][i]) * l[j]   (exact int32 sum)
        for (int64_t item = params->ith; item < n * rb; item += params->nth) {
            const int64_t b  = item / rb;
            const int64_t jb = item % rb;
            int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < d_in; ++i) {
                const int32_t q = qt[b * d_in + i];
                const uint8_t byte = ((const uint8_t *) v->data)[i * v->nb[1] + jb];
                for (int bit = 0; bit < 8; ++bit) {
                    acc[bit] += ((byte >> bit) & 1) ? q : -q;
                }
            }
            for (int bit = 0; bit < 8; ++bit) {
                const int64_t j = jb * 8 + bit;
                a[b * a_stride + j] = j < r ? ((float) acc[bit] * s_t[b]) * GGML_CPU_FP16_TO_FP32(l16[j]) : 0.0f;
            }
        }
        ggml_barrier(params->threadpool);

        // phase 1b: the latent activations to their own grid (padding slots are 0 and code 0)
        for (int64_t b = params->ith; b < n; b += params->nth) {
            const float * ab = a + b * a_stride;
            const float s = lb_act_scale(ab, r, qmax);
            s_a[b] = s;
            for (int64_t j = 0; j < a_stride; ++j) {
                qa[b * a_stride + j] = j < r ? (int8_t) lb_act_code(ab[j], s, qmax) : 0;
            }
        }
        ggml_barrier(params->threadpool);

        // phase 2: y[b][k] = (s_a * sum_j U[k][j] * qa[b][j]) * h[k]
        for (int64_t k = params->ith; k < d_out; k += params->nth) {
            const uint8_t * urow = (const uint8_t *) u->data + k * u->nb[1];
            const float hk = GGML_CPU_FP16_TO_FP32(h16[k]);
            for (int64_t b = 0; b < n; ++b) {
                const int8_t * qab = qa + b * a_stride;
                int32_t acc = 0;
                for (int64_t jb = 0; jb < rb; ++jb) {
                    const uint8_t byte = urow[jb];
                    for (int bit = 0; bit < 8; ++bit) {
                        const int32_t q = qab[jb * 8 + bit];
                        acc += ((byte >> bit) & 1) ? q : -q;
                    }
                }
                ((float *) dst->data)[b * d_out + k] = ((float) acc * s_a[b]) * hk;
            }
        }
        return;
    }

    GGML_ASSERT(params->wsize >= ggml_littlebit_wsize(u->ne[0], d_in, n, 16));

    auto run_float_path = [&](const ggml_tensor * pu, const ggml_tensor * pv,
                              const ggml_tensor * ph, const ggml_tensor * pg, const ggml_tensor * pl, bool accum) {
        const int64_t pr       = pl->ne[0];
        const int64_t prb      = pu->ne[0];
        const int64_t pstride  = prb * 8;
        const ggml_fp16_t * ph16 = (const ggml_fp16_t *) ph->data;
        const ggml_fp16_t * pg16 = (const ggml_fp16_t *) pg->data;
        const ggml_fp16_t * pl16 = (const ggml_fp16_t *) pl->data;
        GGML_ASSERT(params->wsize >= ggml_littlebit_wsize(prb, d_in, n, 16));

        // phase 1
        const int64_t n_items1 = n * prb;
        for (int64_t item = params->ith; item < n_items1; item += params->nth) {
            const int64_t b  = item / prb;
            const int64_t jb = item % prb;
            const float * xb = (const float *) ((const char *) x->data + b * x->nb[1]);
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < d_in; ++i) {
                const float t = xb[i] * GGML_CPU_FP16_TO_FP32(pg16[i]);
                const uint8_t byte = ((const uint8_t *) pv->data)[i * pv->nb[1] + jb];
                for (int bit = 0; bit < 8; ++bit) {
                    acc[bit] += ((byte >> bit) & 1) ? t : -t;
                }
            }
            for (int bit = 0; bit < 8; ++bit) {
                const int64_t j = jb * 8 + bit;
                a[b * pstride + jb * 8 + bit] = j < pr ? acc[bit] * GGML_CPU_FP16_TO_FP32(pl16[j]) : 0.0f;
            }
        }

        ggml_barrier(params->threadpool);

        // phase 2
        for (int64_t k = params->ith; k < d_out; k += params->nth) {
            const uint8_t * urow = (const uint8_t *) pu->data + k * pu->nb[1];
            const float hk = GGML_CPU_FP16_TO_FP32(ph16[k]);
            for (int64_t b = 0; b < n; ++b) {
                const float * ab = a + b * pstride;
                float acc = 0.0f;
                for (int64_t jb = 0; jb < prb; ++jb) {
                    const uint8_t byte = urow[jb];
                    for (int bit = 0; bit < 8; ++bit) {
                        const float av = ab[jb * 8 + bit];   // zero in the padding slots
                        acc += ((byte >> bit) & 1) ? av : -av;
                    }
                }
                if (accum) {
                    ((float *) dst->data)[b * d_out + k] += acc * hk;
                } else {
                    ((float *) dst->data)[b * d_out + k] = acc * hk;
                }
            }
        }
    };

    run_float_path(u, v, h, g, l, false);
    if (dst->src[6] != nullptr) {
        ggml_barrier(params->threadpool);
        run_float_path(dst->src[6], dst->src[7], dst->src[8], dst->src[9], dst->src[10], true);
    }
}

// ggml_compute_forward_littlebit_mul_mat_id (see ggml_littlebit_mul_mat_id): the same two phases as the plain op for every
// (slot, token) pair, with the factors of expert ids[slot, token]. Pairs are independent and nothing is shared between two
// pairs of the same expert, so decode (8 pairs) parallelizes over rank bytes / rows and prefill over pairs.
void ggml_compute_forward_littlebit_mul_mat_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * u   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * v   = dst->src[2];
    const ggml_tensor * h   = dst->src[3];
    const ggml_tensor * g   = dst->src[4];
    const ggml_tensor * l   = dst->src[5];
    const ggml_tensor * ids = dst->src[6];
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t d_out    = u->ne[1];
    const int64_t d_in     = v->ne[1];
    const int64_t r        = l->ne[0];
    const int64_t rb       = u->ne[0];
    const int64_t n_expert = u->ne[2];
    const int64_t n_x      = x->ne[1];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t n_pairs  = n_used * n_tok;

    float * a = (float *) params->wdata;   // [pair][rb * 8]
    const int64_t a_stride = rb * 8;
    GGML_ASSERT(params->wsize >= sizeof(float) * (size_t) (n_pairs * a_stride));

    auto expert_of = [&](int64_t pair) {
        const int64_t s = pair % n_used, t = pair / n_used;
        const int32_t e = *(const int32_t *) ((const char *) ids->data + s * ids->nb[0] + t * ids->nb[1]);
        return (int64_t) e;
    };

    auto run_id_path = [&](const ggml_tensor * pu, const ggml_tensor * pv,
                           const ggml_tensor * ph, const ggml_tensor * pg, const ggml_tensor * pl, bool accum) {
        const int64_t pr       = pl->ne[0];
        const int64_t prb      = pu->ne[0];
        const int64_t pstride  = prb * 8;
        GGML_ASSERT(params->wsize >= sizeof(float) * (size_t) (n_pairs * pstride));

        // phase 1: a[pair][j] = l_e[j] * sum_i V_e[i][j] * (g_e[i] * x[i])
        const int64_t n_items1 = n_pairs * prb;
        for (int64_t item = params->ith; item < n_items1; item += params->nth) {
            const int64_t pair = item / prb;
            const int64_t jb   = item % prb;
            const int64_t e    = expert_of(pair);
            if (e < 0 || e >= n_expert) {
                for (int bit = 0; bit < 8; ++bit) {
                    a[pair * pstride + jb * 8 + bit] = 0.0f;
                }
                continue;
            }
            const int64_t s = pair % n_used, t = pair / n_used;
            const float * xb = (const float *) ((const char *) x->data + (s % n_x) * x->nb[1] + t * x->nb[2]);
            const uint8_t * vb = (const uint8_t *) pv->data + e * pv->nb[2];
            const ggml_fp16_t * ge = (const ggml_fp16_t *) ((const char *) pg->data + e * pg->nb[1]);
            const ggml_fp16_t * le = (const ggml_fp16_t *) ((const char *) pl->data + e * pl->nb[1]);
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < d_in; ++i) {
                const float tv = xb[i] * GGML_CPU_FP16_TO_FP32(ge[i]);
                const uint8_t byte = vb[i * pv->nb[1] + jb];
                for (int bit = 0; bit < 8; ++bit) {
                    acc[bit] += ((byte >> bit) & 1) ? tv : -tv;
                }
            }
            for (int bit = 0; bit < 8; ++bit) {
                const int64_t j = jb * 8 + bit;
                a[pair * pstride + jb * 8 + bit] = j < pr ? acc[bit] * GGML_CPU_FP16_TO_FP32(le[j]) : 0.0f;
            }
        }

        ggml_barrier(params->threadpool);

        // phase 2: y[pair][k] = h_e[k] * sum_j U_e[k][j] * a[pair][j]
        const int64_t n_items2 = n_pairs * d_out;
        for (int64_t item = params->ith; item < n_items2; item += params->nth) {
            const int64_t pair = item / d_out;
            const int64_t k    = item % d_out;
            const int64_t e    = expert_of(pair);
            if (e < 0 || e >= n_expert) {
                if (!accum) {
                    ((float *) dst->data)[pair * d_out + k] = 0.0f;
                }
                continue;
            }
            const uint8_t * urow = (const uint8_t *) pu->data + e * pu->nb[2] + k * pu->nb[1];
            const float hk = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) ((const char *) ph->data + e * ph->nb[1]))[k]);
            const float * ab = a + pair * pstride;
            float acc = 0.0f;
            for (int64_t jb = 0; jb < prb; ++jb) {
                const uint8_t byte = urow[jb];
                for (int bit = 0; bit < 8; ++bit) {
                    const float av = ab[jb * 8 + bit];   // zero in the padding slots
                    acc += ((byte >> bit) & 1) ? av : -av;
                }
            }
            if (accum) {
                ((float *) dst->data)[pair * d_out + k] += acc * hk;
            } else {
                ((float *) dst->data)[pair * d_out + k] = acc * hk;
            }
        }
    };

    run_id_path(u, v, h, g, l, false);
    if (dst->src[7] != nullptr) {
        ggml_barrier(params->threadpool);
        run_id_path(dst->src[7], dst->src[8], dst->src[9], dst->src[10], dst->src[11], true);
    }
}

void ggml_compute_forward_dsv4_actq(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    GGML_ASSERT(a->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && ggml_is_contiguous(dst));

    const int mode   = ggml_get_op_params_i32(dst, 0);
    const int block  = ggml_get_op_params_i32(dst, 1);
    const bool round = ggml_get_op_params_i32(dst, 2) != 0;
    GGML_ASSERT(block > 0 && a->ne[0] % block == 0);

    const bool  fp8     = mode == GGML_DSV4_ACTQ_FP8_E4M3;
    const float max_val = fp8 ? 448.0f : 6.0f;
    const float inv_max = fp8 ? (float) (1.0 / 448.0) : (float) (1.0 / 6.0);   // the kernels' fp8_max_inv / fp4_max_inv constants
    const float floor_a = fp8 ? 1e-4f : 6.0f * 0x1p-126f;

    const int64_t ne0 = a->ne[0];
    const int64_t nr  = ggml_nrows(a);
    const int64_t ne1 = a->ne[1], ne2 = a->ne[2];
    for (int64_t r = params->ith; r < nr; r += params->nth) {
        const int64_t i1 = r % ne1, i2 = (r / ne1) % ne2, i3 = r / (ne1 * ne2);
        const float * x = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        float * y = (float *) dst->data + r * ne0;
        for (int64_t b0 = 0; b0 < ne0; b0 += block) {
            float amax = 0.0f;
            for (int j = 0; j < block; ++j) {
                const float v = fabsf(x[b0 + j]);
                if (std::isfinite(v) && v > amax) {
                    amax = v;
                }
            }
            amax = std::max(amax, floor_a);
            const float s = (round || !fp8) ? dsv4_pow2_ceil(amax * inv_max) : amax * inv_max;
            for (int j = 0; j < block; ++j) {
                const float v = x[b0 + j];
                if (!std::isfinite(v)) {
                    y[b0 + j] = v;
                    continue;
                }
                const float c = std::min(std::max(v / s, -max_val), max_val);
                y[b0 + j] = (fp8 ? dsv4_e4m3_round(c) : dsv4_e2m1_round(c)) * s;
            }
        }
    }
}

// ggml_compute_forward_mul_mat_id_back_w
//
// dst[:, j, e] = sum over (t, s) with ids[s, t] == e of grad[j, s, t] * b[:, s % b->ne[1], t]
//
// Deterministic: each output row (e, j) is owned by exactly one thread, which visits the (token, slot) pairs in
// ascending (t, s) order, so the F32 summation order does not depend on the thread count.
// Rows of experts that no token selected are written as zeros.

static float ggml_cpu_load_f32(const void * data, ggml_type type, int64_t i) {
    switch (type) {
        case GGML_TYPE_F32:  return ((const float *) data)[i];
        case GGML_TYPE_F16:  return GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) data)[i]);
        case GGML_TYPE_BF16: return GGML_BF16_TO_FP32(((const ggml_bf16_t *) data)[i]);
        default: GGML_ABORT("unsupported type");
    }
}

void ggml_compute_forward_mul_mat_id_back_w(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * b    = dst->src[0]; // [k, n_b_used, n_tokens]
    const ggml_tensor * grad = dst->src[1]; // [m, n_used, n_tokens]
    const ggml_tensor * ids  = dst->src[2]; // [n_used, n_tokens]

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(b->nb[0]    == ggml_type_size(b->type));    // contiguous along the row
    GGML_ASSERT(grad->nb[0] == ggml_type_size(grad->type));
    GGML_ASSERT(dst->nb[0]  == sizeof(float));

    const int64_t k        = b->ne[0];
    const int64_t m        = grad->ne[0];
    const int64_t n_exp    = dst->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t n_b_used = b->ne[1];

    GGML_ASSERT(dst->ne[0] == k && dst->ne[1] == m);
    GGML_ASSERT(grad->ne[1] == n_used && grad->ne[2] == n_tok && b->ne[2] == n_tok);
    GGML_ASSERT(n_used % n_b_used == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    // output rows are (e, j); contiguous chunks per thread
    const int64_t nr  = n_exp*m;
    const int64_t dr  = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // F16/BF16 row of b converted to F32; no work buffer is planned for an F32 b
    float * wdata = b->type == GGML_TYPE_F32 ? nullptr : (float *) params->wdata + ith*k;

    for (int64_t r = ir0; r < ir1; ++r) {
        const int64_t e = r / m;
        const int64_t j = r % m;

        float * d = (float *) ((char *) dst->data + j*dst->nb[1] + e*dst->nb[2]);
        memset(d, 0, k*sizeof(float));

        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                const int32_t id = *(const int32_t *) ((const char *) ids->data + s*ids->nb[0] + t*ids->nb[1]);
                GGML_ASSERT(id < n_exp);
                if (id != e) {   // a negative id is a skipped pair (see ggml_compute_forward_mul_mat_id): it matches no expert
                    continue;
                }

                const float gj = ggml_cpu_load_f32((const char *) grad->data + s*grad->nb[1] + t*grad->nb[2], grad->type, j);

                const char * brow = (const char *) b->data + (s % n_b_used)*b->nb[1] + t*b->nb[2];
                const float * bf = (const float *) brow;
                if (b->type != GGML_TYPE_F32) {
                    for (int64_t i = 0; i < k; ++i) {
                        wdata[i] = ggml_cpu_load_f32(brow, b->type, i);
                    }
                    bf = wdata;
                }
                ggml_vec_mad_f32(k, d, bf, gj);
            }
        }
    }
}

// ggml_compute_forward_mul_mat_id_back_x
//
// dst[:, r, t] = sum over slots s of token t with s % n_b_used == r of  sum_j grad[j, s, t] * W[ids[s, t]][j, :]
// W is the frozen quantized expert stack [k, m, n_experts]; row j of an expert is dequantised into a per-thread
// F32 row (k floats) and accumulated with an axpy (blocks of 32 rows into a partial vector), so no F32 copy of any expert, let alone the stack, is made.
//
// Deterministic: every output column (r, t) is owned by one thread, which accumulates slots in ascending s and rows
// in ascending j, so the F32 summation order does not depend on the thread count.

void ggml_compute_forward_mul_mat_id_back_x(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0]; // [k, m, n_experts] quantized
    const ggml_tensor * grad = dst->src[1]; // [m, n_used, n_tokens]
    const ggml_tensor * ids  = dst->src[2]; // [n_used, n_tokens]

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(grad->nb[0] == ggml_type_size(grad->type));
    GGML_ASSERT(dst->nb[0]  == sizeof(float));

    const int64_t k        = w->ne[0];
    const int64_t m        = w->ne[1];
    const int64_t n_exp    = w->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t n_b_used = dst->ne[1];

    GGML_ASSERT(dst->ne[0] == k && dst->ne[2] == n_tok);
    GGML_ASSERT(grad->ne[0] == m && grad->ne[1] == n_used && grad->ne[2] == n_tok);
    GGML_ASSERT(n_used % n_b_used == 0);

    const ggml_type_traits * traits = ggml_get_type_traits(w->type);
    GGML_ASSERT(traits->to_float != nullptr && k % traits->blck_size == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_b_used*n_tok;
    const int64_t dr  = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    float * wrow = (float *) params->wdata + 2*ith*k;
    float * part = wrow + k;

    for (int64_t q = ir0; q < ir1; ++q) {
        const int64_t t = q / n_b_used;
        const int64_t r = q % n_b_used;

        float * d = (float *) ((char *) dst->data + r*dst->nb[1] + t*dst->nb[2]);
        memset(d, 0, k*sizeof(float));

        for (int64_t s = r; s < n_used; s += n_b_used) {
            const int32_t id = *(const int32_t *) ((const char *) ids->data + s*ids->nb[0] + t*ids->nb[1]);
            GGML_ASSERT(id < n_exp);
            if (id < 0) {
                continue;   // a skipped pair (see ggml_compute_forward_mul_mat_id): no gradient flows to its row, d stays zero
            }

            const char * wexp = (const char *) w->data + id*w->nb[2];
            const char * g    = (const char *) grad->data + s*grad->nb[1] + t*grad->nb[2];

            // rows are summed in blocks of 32 into a partial vector that is then added to d: the rounding error grows with
            // m/32 + 32 additions instead of m (the old materialising path summed with SIMD lanes, which the plain sequential
            // axpy would not match on the long expert dimension)
            for (int64_t j0 = 0; j0 < m; j0 += 32) {
                memset(part, 0, k*sizeof(float));
                const int64_t j1 = MIN(j0 + 32, m);
                for (int64_t j = j0; j < j1; ++j) {
                    traits->to_float(wexp + j*w->nb[1], wrow, k);
                    ggml_vec_mad_f32(k, part, wrow, ggml_cpu_load_f32(g, grad->type, j));
                }
                ggml_vec_add_f32(k, d, d, part);
            }
        }
    }
}

void ggml_compute_forward_littlebit_unpack(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_I8 && dst->type == GGML_TYPE_F32);
    const int64_t r     = dst->ne[0];
    const int64_t nrows = dst->ne[1];
    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (nrows + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nrows);
    for (int64_t row = ir0; row < ir1; ++row) {
        const uint8_t * packed = (const uint8_t *) ((const char *) src0->data + row * src0->nb[1]);
        float         * out    = (float         *) ((char       *) dst->data  + row * dst->nb[1]);
        for (int64_t j = 0; j < r; ++j) {
            out[j] = ((packed[j >> 3] >> (j & 7)) & 1u) ? 1.0f : -1.0f;
        }
    }
}

void ggml_compute_forward_topk_tail_kl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * idx    = dst->src[1];
    const ggml_tensor * logp_t = dst->src[2];
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I32 && logp_t->type == GGML_TYPE_F32);
    const int64_t V = logits->ne[0];
    const int64_t T = logits->ne[1];
    const int64_t K = idx->ne[0];
    const int ith = params->ith;
    const int nth = params->nth;
    GGML_ASSERT(params->wsize >= sizeof(float) * (size_t) nth);
    float * sums = (float *) params->wdata;

    const int64_t dr  = (T + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, T);
    double acc = 0.0;
    for (int64_t t = ir0; t < ir1; ++t) {
        const float   * z_row   = (const float   *) ((const char *) logits->data + t * logits->nb[1]);
        const int32_t * idx_row = (const int32_t *) ((const char *) idx->data    + t * idx->nb[1]);
        const float   * lpt_row = (const float   *) ((const char *) logp_t->data + t * logp_t->nb[1]);

        float max_z = -INFINITY;
        for (int64_t j = 0; j < V; ++j) if (z_row[j] > max_z) max_z = z_row[j];
        double sum_exp = 0.0;
        for (int64_t j = 0; j < V; ++j) sum_exp += std::exp((double) z_row[j] - (double) max_z);
        const double lse = (double) max_z + std::log(sum_exp);

        double sum_pt = 0.0, sum_ps = 0.0, kl_top = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            const int32_t id = idx_row[k];
            if (id < 0 || id >= V) continue;
            const double lpt = (double) lpt_row[k];
            const double pt  = std::exp(lpt);
            const double lps = (double) z_row[id] - lse;
            const double ps  = std::exp(lps);
            sum_pt += pt;
            sum_ps += ps;
            kl_top += pt * (lpt - lps);
        }
        const double pt_tail = std::max(0.0, 1.0 - sum_pt);
        const double ps_top_c = std::min(sum_ps, 1.0 - 1e-7);
        const double ps_tail = std::max(1e-7, 1.0 - ps_top_c);
        const double kl_tail = (pt_tail > 1e-7) ? pt_tail * (std::log(std::max(pt_tail, 1e-12)) - std::log(ps_tail)) : 0.0;
        acc += kl_top + kl_tail;
    }
    sums[ith] = (float) acc;
    ggml_barrier(params->threadpool);
    if (ith == 0) {
        double total = 0.0;
        for (int i = 0; i < nth; ++i) total += (double) sums[i];
        ((float *) dst->data)[0] = (float) (total / (double) std::max<int64_t>(1, T));
    }
}

void ggml_compute_forward_topk_tail_kl_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * grad   = dst->src[0];
    const ggml_tensor * logits = dst->src[1];
    const ggml_tensor * idx    = dst->src[2];
    const ggml_tensor * logp_t = dst->src[3];
    GGML_ASSERT(grad->type == GGML_TYPE_F32 && logits->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I32 && logp_t->type == GGML_TYPE_F32);
    const int64_t V = logits->ne[0];
    const int64_t T = logits->ne[1];
    const int64_t K = idx->ne[0];
    const double scale = (double) ((const float *) grad->data)[0] / (double) std::max<int64_t>(1, T);

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (T + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, T);
    for (int64_t t = ir0; t < ir1; ++t) {
        const float   * z_row   = (const float   *) ((const char *) logits->data + t * logits->nb[1]);
        const int32_t * idx_row = (const int32_t *) ((const char *) idx->data    + t * idx->nb[1]);
        const float   * lpt_row = (const float   *) ((const char *) logp_t->data + t * logp_t->nb[1]);
        float         * dz_row  = (float         *) ((char       *) dst->data    + t * dst->nb[1]);

        float max_z = -INFINITY;
        for (int64_t j = 0; j < V; ++j) if (z_row[j] > max_z) max_z = z_row[j];
        double sum_exp = 0.0;
        for (int64_t j = 0; j < V; ++j) sum_exp += std::exp((double) z_row[j] - (double) max_z);
        const double lse = (double) max_z + std::log(sum_exp);

        double sum_pt = 0.0, sum_ps = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            const int32_t id = idx_row[k];
            if (id < 0 || id >= V) continue;
            sum_pt += std::exp((double) lpt_row[k]);
            sum_ps += std::exp((double) z_row[id] - lse);
        }
        const double pt_tail     = std::max(0.0, 1.0 - sum_pt);
        const double raw_ps_tail = 1.0 - sum_ps;
        const bool   tail_active = (pt_tail > 1e-7 && raw_ps_tail > 1e-7);
        const double out_mult    = tail_active ? (1.0 - pt_tail / raw_ps_tail) : sum_pt;
        const double in_ps_mult  = tail_active ? 1.0 : sum_pt;

        for (int64_t j = 0; j < V; ++j) {
            const double ps = std::exp((double) z_row[j] - lse);
            dz_row[j] = (float) (scale * ps * out_mult);
        }
        for (int64_t k = 0; k < K; ++k) {
            const int32_t id = idx_row[k];
            if (id < 0 || id >= V) continue;
            const double pt = std::exp((double) lpt_row[k]);
            const double ps = std::exp((double) z_row[id] - lse);
            dz_row[id] = (float) (scale * (ps * in_ps_mult - pt));
        }
    }
}

namespace {

struct tq158_lut_table {
    int8_t trits[256][5];
    tq158_lut_table() {
        for (int b = 0; b < 256; ++b) {
            if (b < 243) {
                int v = b;
                for (int m = 0; m < 5; ++m) {
                    trits[b][m] = (int8_t) ((v % 3) - 1);
                    v /= 3;
                }
            } else {
                for (int m = 0; m < 5; ++m) {
                    trits[b][m] = 0;
                }
            }
        }
    }
};

static const tq158_lut_table g_tq158_lut;

static inline float read_f16_or_f32_elem(const ggml_tensor * t, const char * base, int64_t idx) {
    GGML_ASSERT(t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32);
    if (t->type == GGML_TYPE_F16) {
        return GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) base)[idx]);
    }
    return ((const float *) base)[idx];
}

static inline float tq158_dot_row(const uint8_t * p_row, const float * x_col, int64_t d_in) {
    const int64_t full_bytes = d_in / 5;
    const int64_t rem        = d_in - full_bytes * 5;
    float acc = 0.0f;
    for (int64_t b = 0; b < full_bytes; ++b) {
        const int8_t * tr = g_tq158_lut.trits[p_row[b]];
        const float  * xp = x_col + b * 5;
        acc += (float) tr[0] * xp[0]
             + (float) tr[1] * xp[1]
             + (float) tr[2] * xp[2]
             + (float) tr[3] * xp[3]
             + (float) tr[4] * xp[4];
    }
    if (rem > 0) {
        const int8_t * tr = g_tq158_lut.trits[p_row[full_bytes]];
        const float  * xp = x_col + full_bytes * 5;
        for (int64_t m = 0; m < rem; ++m) {
            acc += (float) tr[m] * xp[m];
        }
    }
    return acc;
}

static inline int bitcos_ctz32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#else
    int c = 0;
    while ((v & 1u) == 0u) {
        v >>= 1u;
        ++c;
    }
    return c;
#endif
}

static inline float bitcos_dot_row(
        const uint8_t * bm_row,
        const uint8_t * signs,
        uint32_t        row_nz_off,
        const float   * x_col,
        int64_t         d_in) {
    const int64_t bm_bytes = (d_in + 7) / 8;
    const int64_t n_words  = (d_in + 31) / 32;
    uint32_t nz_pos = row_nz_off;
    double acc = 0.0;

    for (int64_t w = 0; w < n_words; ++w) {
        const int64_t b0    = w * 4;
        const int64_t rem_b = MIN((int64_t) 4, bm_bytes - b0);
        uint32_t mask = 0u;
        for (int64_t i = 0; i < rem_b; ++i) {
            mask |= ((uint32_t) bm_row[(size_t) (b0 + i)]) << (8 * i);
        }
        const int64_t col0     = w * 32;
        const int64_t rem_bits = d_in - col0;
        if (rem_bits < 32) {
            mask &= (rem_bits > 0) ? ((1u << (uint32_t) rem_bits) - 1u) : 0u;
        }
        while (mask != 0u) {
            const int bit = bitcos_ctz32(mask);
            mask &= (mask - 1u);
            const uint32_t sbit = (((uint32_t) signs[(size_t) (nz_pos >> 3)] >> (nz_pos & 7u)) & 1u);
            ++nz_pos;
            const double xv = (double) x_col[(size_t) (col0 + bit)];
            acc += sbit ? xv : -xv;
        }
    }
    return (float) acc;
}

} // namespace

void ggml_compute_forward_tequila_mul_mat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * packed = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * bias   = dst->src[3];

    int32_t d_in_i32 = 0;
    memcpy(&d_in_i32, dst->op_params, sizeof(d_in_i32));
    const int64_t d_in   = d_in_i32;
    const int64_t d_out  = dst->ne[0];
    const int64_t n_tok  = dst->ne[1];
    GGML_ASSERT(d_in > 0 && d_out > 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));
    GGML_ASSERT(packed->type == GGML_TYPE_I8 && packed->ne[0] == (d_in + 4) / 5 && packed->ne[1] == d_out && ggml_is_contiguous_rows(packed));
    GGML_ASSERT((scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32) && (scales->ne[0] == 1 || scales->ne[0] == d_out) && ggml_is_contiguous(scales));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] == n_tok && x->nb[0] == sizeof(float));
    if (bias) {
        GGML_ASSERT((bias->type == GGML_TYPE_F16 || bias->type == GGML_TYPE_F32) && bias->ne[0] == d_out && ggml_is_contiguous(bias));
    }
    const bool per_row_s = (scales->ne[0] == d_out);

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (d_out + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, d_out);

    for (int64_t r = ir0; r < ir1; ++r) {
        const uint8_t * p_row = (const uint8_t *) ((const char *) packed->data + r * packed->nb[1]);
        const float scale = read_f16_or_f32_elem(scales, (const char *) scales->data, per_row_s ? r : 0);
        const float bval  = bias ? read_f16_or_f32_elem(bias, (const char *) bias->data, r) : 0.0f;
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + t * x->nb[1]);
            const float dot = tq158_dot_row(p_row, x_col, d_in);
            ((float *) ((char *) dst->data + t * dst->nb[1]))[r] = scale * dot + bval;
        }
    }
}

void ggml_compute_forward_tequila_mul_mat_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * packed = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * ids    = dst->src[3];
    const ggml_tensor * bias   = dst->src[4];

    int32_t d_in_i32 = 0;
    memcpy(&d_in_i32, dst->op_params, sizeof(d_in_i32));
    const int64_t d_in     = d_in_i32;
    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_expert = packed->ne[2];
    const int64_t n_x      = x->ne[1];
    GGML_ASSERT(d_in > 0 && d_out > 0 && n_x > 0 && n_expert > 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));
    GGML_ASSERT(packed->type == GGML_TYPE_I8 && packed->ne[0] == (d_in + 4) / 5 && packed->ne[1] == d_out && ggml_is_contiguous_rows(packed));
    GGML_ASSERT((scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32) &&
                (scales->ne[0] == 1 || scales->ne[0] == d_out) && scales->ne[1] == n_expert && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[2] == n_tok && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == n_used && ids->ne[1] == n_tok);
    if (bias) {
        GGML_ASSERT((bias->type == GGML_TYPE_F16 || bias->type == GGML_TYPE_F32) &&
                    bias->ne[0] == d_out && bias->ne[1] == n_expert && ggml_is_contiguous_rows(bias));
    }
    const bool per_row_s   = (scales->ne[0] == d_out);

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t total = d_out * n_used * n_tok;
    const int64_t chunk = (total + nth - 1) / nth;
    const int64_t w0    = chunk * ith;
    const int64_t w1    = MIN(w0 + chunk, total);

    for (int64_t w = w0; w < w1; ++w) {
        const int64_t pair = w / d_out;
        const int64_t r    = w - pair * d_out;
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        const int32_t e    = *(const int32_t *) ((const char *) ids->data + s * ids->nb[0] + t * ids->nb[1]);
        if (e < 0 || e >= n_expert) {
            ((float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]))[r] = 0.0f;
            continue;
        }
        const int64_t ix1  = s % n_x;
        const float   * x_col = (const float   *) ((const char *) x->data + ix1 * x->nb[1] + t * x->nb[2]);
        const uint8_t * p_row = (const uint8_t *) ((const char *) packed->data + r * packed->nb[1] + (int64_t) e * packed->nb[2]);
        const char    * s_base = (const char *) scales->data + (int64_t) e * scales->nb[1];
        const float scale = read_f16_or_f32_elem(scales, s_base, per_row_s ? r : 0);
        const float bval  = bias
            ? read_f16_or_f32_elem(bias, (const char *) bias->data + (int64_t) e * bias->nb[1], r)
            : 0.0f;
        const float dot = tq158_dot_row(p_row, x_col, d_in);
        ((float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]))[r] = scale * dot + bval;
    }
}

extern "C" void ggml_compute_forward_bitcos_mul_mat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * bitmap     = dst->src[0];
    const ggml_tensor * signs      = dst->src[1];
    const ggml_tensor * row_nz_off = dst->src[2];
    const ggml_tensor * scales     = dst->src[3];
    const ggml_tensor * x          = dst->src[4];
    const ggml_tensor * bias       = dst->src[5];

    int32_t op_p[2] = { 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int64_t d_in         = op_p[0];
    const int64_t d_out        = dst->ne[0];
    const int64_t n_tok        = dst->ne[1];
    const int64_t bm_row_bytes = (d_in + 7) / 8;
    GGML_ASSERT(d_in > 0 && d_out > 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));
    GGML_ASSERT(bitmap->type == GGML_TYPE_I8 && bitmap->ne[0] == bm_row_bytes && bitmap->ne[1] == d_out && ggml_is_contiguous_rows(bitmap));
    GGML_ASSERT(signs->type == GGML_TYPE_I8 && signs->ne[0] >= 1 && ggml_is_contiguous(signs));
    GGML_ASSERT(row_nz_off->type == GGML_TYPE_I32 && row_nz_off->ne[0] == d_out + 1 && ggml_is_contiguous(row_nz_off));
    GGML_ASSERT((scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32) &&
                (scales->ne[0] == 1 || scales->ne[0] == d_out) && ggml_is_contiguous(scales));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] == n_tok && x->nb[0] == sizeof(float));
    if (bias) {
        GGML_ASSERT((bias->type == GGML_TYPE_F16 || bias->type == GGML_TYPE_F32) &&
                    bias->ne[0] == d_out && ggml_is_contiguous(bias));
    }
    const bool per_row_s = (scales->ne[0] == d_out);
    const uint8_t * signs_ptr = (const uint8_t *) signs->data;
    const int32_t * off_data  = (const int32_t *) row_nz_off->data;

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (d_out + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, d_out);

    for (int64_t r = ir0; r < ir1; ++r) {
        const uint8_t * bm_row = (const uint8_t *) ((const char *) bitmap->data + r * bitmap->nb[1]);
        const uint32_t  s0     = (uint32_t) off_data[r];
        const uint32_t  s1     = (uint32_t) off_data[r + 1];
        const float     scale  = read_f16_or_f32_elem(scales, (const char *) scales->data, per_row_s ? r : 0);
        const float     bval   = bias ? read_f16_or_f32_elem(bias, (const char *) bias->data, r) : 0.0f;
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + t * x->nb[1]);
            const float   dot   = (s0 == s1) ? 0.0f : bitcos_dot_row(bm_row, signs_ptr, s0, x_col, d_in);
            ((float *) ((char *) dst->data + t * dst->nb[1]))[r] = scale * dot + bval;
        }
    }
}

extern "C" void ggml_compute_forward_bitcos_mul_mat_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * bitmap     = dst->src[0];
    const ggml_tensor * signs      = dst->src[1];
    const ggml_tensor * row_nz_off = dst->src[2];
    const ggml_tensor * scales     = dst->src[3];
    const ggml_tensor * x          = dst->src[4];
    const ggml_tensor * ids        = dst->src[5];
    const ggml_tensor * bias       = dst->src[6];

    int32_t op_p[2] = { 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int64_t d_in         = op_p[0];
    const int64_t d_out        = dst->ne[0];
    const int64_t n_used       = dst->ne[1];
    const int64_t n_tok        = dst->ne[2];
    const int64_t n_expert     = bitmap->ne[2];
    const int64_t n_x          = x->ne[1];
    const int64_t bm_row_bytes = (d_in + 7) / 8;
    GGML_ASSERT(d_in > 0 && d_out > 0 && n_x > 0 && n_expert > 0 && n_used % n_x == 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));
    GGML_ASSERT(bitmap->type == GGML_TYPE_I8 && bitmap->ne[0] == bm_row_bytes && bitmap->ne[1] == d_out && ggml_is_contiguous_rows(bitmap));
    GGML_ASSERT(signs->type == GGML_TYPE_I8 && signs->ne[0] >= 1 && ggml_is_contiguous(signs));
    GGML_ASSERT(row_nz_off->type == GGML_TYPE_I32 && row_nz_off->ne[0] == d_out * n_expert + 1 && ggml_is_contiguous(row_nz_off));
    GGML_ASSERT((scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32) &&
                (scales->ne[0] == 1 || scales->ne[0] == d_out) && scales->ne[1] == n_expert && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[2] == n_tok && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == n_used && ids->ne[1] == n_tok);
    if (bias) {
        GGML_ASSERT((bias->type == GGML_TYPE_F16 || bias->type == GGML_TYPE_F32) &&
                    bias->ne[0] == d_out && bias->ne[1] == n_expert && ggml_is_contiguous_rows(bias));
    }
    const bool per_row_s = (scales->ne[0] == d_out);
    const uint8_t * signs_ptr = (const uint8_t *) signs->data;
    const int32_t * off_data  = (const int32_t *) row_nz_off->data;

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t total = d_out * n_used * n_tok;
    const int64_t chunk = (total + nth - 1) / nth;
    const int64_t w0    = chunk * ith;
    const int64_t w1    = MIN(w0 + chunk, total);

    for (int64_t w = w0; w < w1; ++w) {
        const int64_t pair = w / d_out;
        const int64_t r    = w - pair * d_out;
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        const int32_t e    = *(const int32_t *) ((const char *) ids->data + s * ids->nb[0] + t * ids->nb[1]);
        float * dst_row = (float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]);
        if (e < 0 || e >= n_expert) {
            dst_row[r] = 0.0f;
            continue;
        }
        const int64_t   row_idx = (int64_t) e * d_out + r;
        const uint32_t  s0      = (uint32_t) off_data[row_idx];
        const uint32_t  s1      = (uint32_t) off_data[row_idx + 1];
        const int64_t   ix1     = s % n_x;
        const float   * x_col   = (const float   *) ((const char *) x->data + ix1 * x->nb[1] + t * x->nb[2]);
        const uint8_t * bm_row  = (const uint8_t *) ((const char *) bitmap->data + r * bitmap->nb[1] + (int64_t) e * bitmap->nb[2]);
        const char    * s_base  = (const char *) scales->data + (int64_t) e * scales->nb[1];
        const float     scale   = read_f16_or_f32_elem(scales, s_base, per_row_s ? r : 0);
        const float     bval    = bias
            ? read_f16_or_f32_elem(bias, (const char *) bias->data + (int64_t) e * bias->nb[1], r)
            : 0.0f;
        const float     dot     = (s0 == s1) ? 0.0f : bitcos_dot_row(bm_row, signs_ptr, s0, x_col, d_in);
        dst_row[r] = scale * dot + bval;
    }
}

void ggml_compute_forward_sparse_csr_mul_mat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * row_ptr = dst->src[0];
    const ggml_tensor * col_idx = dst->src[1];
    const ggml_tensor * val     = dst->src[2];
    const ggml_tensor * x       = dst->src[3];

    const int64_t d_out  = dst->ne[0];
    const int64_t n_tok  = dst->ne[1];
    const int64_t d_in   = x->ne[0];
    const int64_t nnz    = col_idx->ne[0];
    GGML_ASSERT(d_out > 0 && d_in > 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));
    GGML_ASSERT(row_ptr->type == GGML_TYPE_I32 && row_ptr->ne[0] == d_out + 1 && ggml_is_contiguous(row_ptr));
    GGML_ASSERT(col_idx->type == GGML_TYPE_I32 && ggml_is_contiguous(col_idx));
    GGML_ASSERT((val->type == GGML_TYPE_F16 || val->type == GGML_TYPE_F32) && val->ne[0] == nnz && ggml_is_contiguous(val));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] == n_tok && x->nb[0] == sizeof(float));
    const bool    is_f16 = (val->type == GGML_TYPE_F16);

    const int32_t     * rp      = (const int32_t     *) row_ptr->data;
    const int32_t     * ci      = (const int32_t     *) col_idx->data;
    const ggml_fp16_t * val_f16 = is_f16 ? (const ggml_fp16_t *) val->data : nullptr;
    const float       * val_f32 = is_f16 ? nullptr : (const float *) val->data;

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (d_out + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, d_out);

    for (int64_t r = ir0; r < ir1; ++r) {
        const int32_t p0 = rp[r];
        const int32_t p1 = rp[r + 1];
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + t * x->nb[1]);
            float acc = 0.0f;
            for (int32_t p = p0; p < p1; ++p) {
                GGML_ASSERT(p >= 0 && (int64_t) p < nnz);
                const int32_t c = ci[p];
                GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
                const float v = is_f16 ? GGML_CPU_FP16_TO_FP32(val_f16[p]) : val_f32[p];
                acc += v * x_col[c];
            }
            ((float *) ((char *) dst->data + t * dst->nb[1]))[r] = acc;
        }
    }
}

void ggml_compute_forward_sparse_csr_mul_mat_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * row_ptr = dst->src[0];
    const ggml_tensor * col_idx = dst->src[1];
    const ggml_tensor * val     = dst->src[2];
    const ggml_tensor * x       = dst->src[3];
    const ggml_tensor * ids     = dst->src[4];

    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t d_in     = x->ne[0];
    const int64_t n_x      = x->ne[1];
    GGML_ASSERT(d_out > 0 && d_in > 0 && n_x > 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));
    GGML_ASSERT(row_ptr->type == GGML_TYPE_I32 && row_ptr->ne[0] >= d_out + 1 && (row_ptr->ne[0] - 1) % d_out == 0 && ggml_is_contiguous(row_ptr));
    GGML_ASSERT(col_idx->type == GGML_TYPE_I32 && ggml_is_contiguous(col_idx));
    GGML_ASSERT((val->type == GGML_TYPE_F16 || val->type == GGML_TYPE_F32) && val->ne[0] == col_idx->ne[0] && ggml_is_contiguous(val));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[2] == n_tok && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == n_used && ids->ne[1] == n_tok);
    const int64_t n_expert = (row_ptr->ne[0] - 1) / d_out;
    const int64_t nnz      = col_idx->ne[0];
    const bool    is_f16   = (val->type == GGML_TYPE_F16);

    const int32_t     * rp      = (const int32_t     *) row_ptr->data;
    const int32_t     * ci      = (const int32_t     *) col_idx->data;
    const ggml_fp16_t * val_f16 = is_f16 ? (const ggml_fp16_t *) val->data : nullptr;
    const float       * val_f32 = is_f16 ? nullptr : (const float *) val->data;

    const int ith = params->ith;
    const int nth = params->nth;

    if (n_used == 1 && n_tok == 1) {
        const int64_t dr  = (d_out + nth - 1) / nth;
        const int64_t r0  = dr * ith;
        const int64_t r1  = MIN(r0 + dr, d_out);
        if (r0 >= r1) {
            return;
        }
        const int32_t e     = *(const int32_t *) ids->data;
        float       * y_col = (float *) dst->data;
        if (e < 0 || e >= n_expert) {
            memset(y_col + r0, 0, (size_t) (r1 - r0) * sizeof(float));
            return;
        }
        const int32_t * rp_e  = rp + (int64_t) e * d_out;
        const float   * x_col = (const float *) x->data;
        if (is_f16) {
            for (int64_t r = r0; r < r1; ++r) {
                const int32_t p0 = rp_e[r];
                const int32_t p1 = rp_e[r + 1];
                GGML_ASSERT(p0 >= 0 && p0 <= p1 && (int64_t) p1 <= nnz);
                float acc = 0.0f;
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t c = ci[p];
                    GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
                    acc += GGML_CPU_FP16_TO_FP32(val_f16[p]) * x_col[c];
                }
                y_col[r] = acc;
            }
        } else {
            for (int64_t r = r0; r < r1; ++r) {
                const int32_t p0 = rp_e[r];
                const int32_t p1 = rp_e[r + 1];
                GGML_ASSERT(p0 >= 0 && p0 <= p1 && (int64_t) p1 <= nnz);
                float acc = 0.0f;
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t c = ci[p];
                    GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
                    acc += val_f32[p] * x_col[c];
                }
                y_col[r] = acc;
            }
        }
        return;
    }

    const int64_t total = d_out * n_used * n_tok;
    const int64_t chunk = (total + nth - 1) / nth;
    const int64_t w0    = chunk * ith;
    const int64_t w1    = MIN(w0 + chunk, total);

    int64_t w = w0;
    while (w < w1) {
        const int64_t pair = w / d_out;
        const int64_t r0   = w - pair * d_out;
        const int64_t r1   = MIN(d_out, r0 + (w1 - w));
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        const int32_t e    = *(const int32_t *) ((const char *) ids->data + s * ids->nb[0] + t * ids->nb[1]);
        float       * y_col = (float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]);
        if (e < 0 || e >= n_expert) {
            memset(y_col + r0, 0, (size_t) (r1 - r0) * sizeof(float));
            w += (r1 - r0);
            continue;
        }
        const int32_t * rp_e  = rp + (int64_t) e * d_out;
        const int64_t   ix1   = s % n_x;
        const float   * x_col = (const float *) ((const char *) x->data + ix1 * x->nb[1] + t * x->nb[2]);
        if (is_f16) {
            for (int64_t r = r0; r < r1; ++r) {
                const int32_t p0 = rp_e[r];
                const int32_t p1 = rp_e[r + 1];
                GGML_ASSERT(p0 >= 0 && p0 <= p1 && (int64_t) p1 <= nnz);
                float acc = 0.0f;
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t c = ci[p];
                    GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
                    acc += GGML_CPU_FP16_TO_FP32(val_f16[p]) * x_col[c];
                }
                y_col[r] = acc;
            }
        } else {
            for (int64_t r = r0; r < r1; ++r) {
                const int32_t p0 = rp_e[r];
                const int32_t p1 = rp_e[r + 1];
                GGML_ASSERT(p0 >= 0 && p0 <= p1 && (int64_t) p1 <= nnz);
                float acc = 0.0f;
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t c = ci[p];
                    GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
                    acc += val_f32[p] * x_col[c];
                }
                y_col[r] = acc;
            }
        }
        w += (r1 - r0);
    }
}

void ggml_compute_forward_super_expert_route(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * ids    = dst->src[0];
    const ggml_tensor * se_ids = dst->src[1];

    int32_t mode = 0;
    memcpy(&mode, dst->op_params, sizeof(mode));

    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const int64_t n_se   = se_ids->ne[0];
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && se_ids->type == GGML_TYPE_I32 && ggml_is_contiguous(se_ids));
    if (mode == 0) {
        // Mode 0 outputs 2D slot-index map [n_used, n_tok] (I32)
        GGML_ASSERT(dst->type == GGML_TYPE_I32 && dst->ne[0] == n_used && dst->ne[1] == n_tok);
    } else {
        // Mode 1 outputs 3D broadcast mask [1, n_used, n_tok] (F32) for [d_out, n_used, n_tok] blend
        GGML_ASSERT(mode == 1 && dst->type == GGML_TYPE_F32 && dst->ne[0] == 1 && dst->ne[1] == n_used && dst->ne[2] == n_tok);
    }
    const int32_t * se_ptr = (const int32_t *) se_ids->data;

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t total = n_used * n_tok;
    const int64_t chunk = (total + nth - 1) / nth;
    const int64_t i0    = chunk * ith;
    const int64_t i1    = MIN(i0 + chunk, total);

    for (int64_t idx = i0; idx < i1; ++idx) {
        const int64_t s = idx % n_used;
        const int64_t t = idx / n_used;
        const int32_t e = *(const int32_t *) ((const char *) ids->data + s * ids->nb[0] + t * ids->nb[1]);
        int32_t match = -1;
        for (int64_t k = 0; k < n_se; ++k) {
            if (se_ptr[k] == e) {
                match = (int32_t) k;
                break;
            }
        }
        if (mode == 0) {
            *(int32_t *) ((char *) dst->data + s * dst->nb[0] + t * dst->nb[1]) = (match >= 0) ? match : -1;
        } else {
            *(float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]) = (match >= 0) ? 1.0f : 0.0f;
        }
    }
}

// ============================================================================
// NestQuant 8D Gosset E8 Nested Lattice, FLUTE SRAM-LUT, QTIP Viterbi Trellis VQ
// (+ Optional Fused SVDQuant FP16 Low-Rank Outlier Branch) CPU Forward Kernels
// ============================================================================

namespace {

static inline int32_t nqf_cpu_floor_div_pos(int32_t a, int32_t d) {
    const int32_t q = a / d;
    const int32_t r = a % d;
    return q - (r < 0 ? 1 : 0);
}

static inline int32_t nqf_cpu_d8_closest_int_scaled(
        const int32_t y_num[8],
        int32_t       q,
        int32_t       f_out[8]) {
    const int32_t D = 2 * q;
    int32_t err[8];
    int32_t sum_f = 0;

    for (int i = 0; i < 8; ++i) {
        const int32_t fi = nqf_cpu_floor_div_pos(y_num[i] + q, D);
        f_out[i] = fi;
        err[i]   = y_num[i] - D * fi;
        sum_f   += fi;
    }

    if ((sum_f % 2) != 0) {
        int     best_k   = 0;
        int32_t best_abs = -1;
        for (int i = 0; i < 8; ++i) {
            const int32_t ae = err[i] < 0 ? -err[i] : err[i];
            if (ae > best_abs) {
                best_abs = ae;
                best_k   = i;
            }
        }
        f_out[best_k] += (err[best_k] >= 0 ? 1 : -1);
    }

    int32_t dist2 = 0;
    for (int i = 0; i < 8; ++i) {
        const int32_t e = y_num[i] - D * f_out[i];
        dist2 += e * e;
    }
    return dist2;
}

static inline void nqf_cpu_e8_voronoi_decode(const uint8_t u[8], int32_t q, float p[8]) {
    const int32_t h = (int32_t) u[7];
    int32_t y_2q[8];
    y_2q[0] = 4 * (int32_t) u[0] - 2 * (int32_t) u[1] + h;
    y_2q[1] = 2 * (int32_t) u[1] - 2 * (int32_t) u[2] + h;
    y_2q[2] = 2 * (int32_t) u[2] - 2 * (int32_t) u[3] + h;
    y_2q[3] = 2 * (int32_t) u[3] - 2 * (int32_t) u[4] + h;
    y_2q[4] = 2 * (int32_t) u[4] - 2 * (int32_t) u[5] + h;
    y_2q[5] = 2 * (int32_t) u[5] - 2 * (int32_t) u[6] + h;
    y_2q[6] = 2 * (int32_t) u[6]                      + h;
    y_2q[7] =                                           h;

    int32_t f0[8];
    const int32_t d0 = nqf_cpu_d8_closest_int_scaled(y_2q, q, f0);

    int32_t y_half[8];
    for (int i = 0; i < 8; ++i) {
        y_half[i] = y_2q[i] - q;
    }
    int32_t g1[8];
    const int32_t d1 = nqf_cpu_d8_closest_int_scaled(y_half, q, g1);

    if (d0 <= d1) {
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * (float) (y_2q[i] - q * (2 * f0[i]));
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * (float) (y_2q[i] - q * (2 * g1[i] + 1));
        }
    }
}

struct nqf_e8_q2_lut_table {
    float table[256][8];
    nqf_e8_q2_lut_table() {
        for (int code = 0; code < 256; ++code) {
            uint8_t u[8];
            for (int i = 0; i < 8; ++i) {
                u[i] = (uint8_t) ((code >> i) & 1);
            }
            nqf_cpu_e8_voronoi_decode(u, 2, table[code]);
        }
    }
};

static const nqf_e8_q2_lut_table g_nqf_e8_q2_lut;

static inline double nqf_cpu_e8_dot_row(
        const void *        codes_row,
        const ggml_fp16_t * scales_row,
        const float *       x_col,
        int64_t             d_in,
        int32_t             q,
        int32_t             group_size) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_blks8 = group_size / 8;
    double acc = 0.0;

    if (q == 2) {
        const uint8_t * c_u8 = (const uint8_t *) codes_row;
        for (int64_t g = 0; g < n_groups; ++g) {
            const double sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
            double gsum = 0.0;
            for (int64_t b = 0; b < grp_blks8; ++b) {
                const int64_t blk = g * grp_blks8 + b;
                const float * p   = g_nqf_e8_q2_lut.table[c_u8[blk]];
                const float * x8  = x_col + blk * 8;
                gsum += (double) x8[0] * (double) p[0] + (double) x8[1] * (double) p[1]
                      + (double) x8[2] * (double) p[2] + (double) x8[3] * (double) p[3]
                      + (double) x8[4] * (double) p[4] + (double) x8[5] * (double) p[5]
                      + (double) x8[6] * (double) p[6] + (double) x8[7] * (double) p[7];
            }
            acc += sc * gsum;
        }
    } else {
        const uint16_t * c_u16 = (const uint16_t *) codes_row;
        for (int64_t g = 0; g < n_groups; ++g) {
            const double sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
            double gsum = 0.0;
            for (int64_t b = 0; b < grp_blks8; ++b) {
                const int64_t blk  = g * grp_blks8 + b;
                const uint16_t code = c_u16[blk];
                uint8_t u[8];
                if (q == 3) {
                    uint16_t v = code;
                    for (int i = 0; i < 8; ++i) {
                        u[i] = (uint8_t) (v % 3u);
                        v    = (uint16_t) (v / 3u);
                    }
                } else {
                    for (int i = 0; i < 8; ++i) {
                        u[i] = (uint8_t) ((code >> (2 * i)) & 3u);
                    }
                }
                float p[8];
                nqf_cpu_e8_voronoi_decode(u, q, p);
                const float * x8 = x_col + blk * 8;
                gsum += (double) x8[0] * (double) p[0] + (double) x8[1] * (double) p[1]
                      + (double) x8[2] * (double) p[2] + (double) x8[3] * (double) p[3]
                      + (double) x8[4] * (double) p[4] + (double) x8[5] * (double) p[5]
                      + (double) x8[6] * (double) p[6] + (double) x8[7] * (double) p[7];
            }
            acc += sc * gsum;
        }
    }
    return acc;
}

static inline bool nqf_cpu_flute_extract_lut16(const float * vec_lut, float lut16[16]) {
    for (int i = 0; i < 16; ++i) {
        lut16[i] = vec_lut[2 * i];
    }
    for (int b = 0; b < 256; ++b) {
        if (vec_lut[2 * b] != lut16[b & 0xF] || vec_lut[2 * b + 1] != lut16[b >> 4]) {
            return false;
        }
    }
    return true;
}

#if defined(__AVX512F__)
static inline float nqf_cpu_flute4_sep_dot_row_avx512(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const __m512        lut16,
        const float *       x_col,
        int64_t             d_in,
        int32_t             group_size) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = group_size / 2;
    const __m128i mask_lo   = _mm_set1_epi8(0x0F);
    __m512 total_acc = _mm512_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint8_t * wg = w_row + g * grp_bytes;
        const float   * xg = x_col + g * group_size;
        __m512 gacc0 = _mm512_setzero_ps();
        __m512 gacc1 = _mm512_setzero_ps();
        int64_t b = 0;
        for (; b + 16 <= grp_bytes; b += 16) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *) (wg + b));
            const __m128i lo    = _mm_and_si128(bytes, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const __m128i il0   = _mm_unpacklo_epi8(lo, hi);
            const __m128i il1   = _mm_unpackhi_epi8(lo, hi);
            const __m512  w0    = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il0), lut16);
            const __m512  w1    = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il1), lut16);
            gacc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xg + b * 2),      gacc0);
            gacc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xg + b * 2 + 16), gacc1);
        }
        for (; b + 8 <= grp_bytes; b += 8) {
            const __m128i bytes = _mm_loadl_epi64((const __m128i *) (wg + b));
            const __m128i lo    = _mm_and_si128(bytes, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const __m128i il0   = _mm_unpacklo_epi8(lo, hi);
            const __m512  w0    = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il0), lut16);
            gacc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xg + b * 2), gacc0);
        }
        total_acc = _mm512_fmadd_ps(_mm512_set1_ps(sc), _mm512_add_ps(gacc0, gacc1), total_acc);
    }
    return _mm512_reduce_add_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_flute4_sep_dot_row_multi_avx512(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const __m512        lut16,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = group_size / 2;
    const __m128i mask_lo   = _mm_set1_epi8(0x0F);
    __m512 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm512_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m512    sc  = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * grp_bytes;
        const int64_t   off = g * group_size;
        __m512 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm512_setzero_ps();
        }
        int64_t b = 0;
        for (; b + 16 <= grp_bytes; b += 16) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *) (wg + b));
            const __m128i lo    = _mm_and_si128(bytes, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const __m128i il0   = _mm_unpacklo_epi8(lo, hi);
            const __m128i il1   = _mm_unpackhi_epi8(lo, hi);
            const __m512  w0    = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il0), lut16);
            const __m512  w1    = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il1), lut16);
            const int64_t k0    = off + b * 2;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptrs[j] + k0),      gacc[j]);
                gacc[j] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_ptrs[j] + k0 + 16), gacc[j]);
            }
        }
        for (; b + 8 <= grp_bytes; b += 8) {
            const __m128i bytes = _mm_loadl_epi64((const __m128i *) (wg + b));
            const __m128i lo    = _mm_and_si128(bytes, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const __m128i il0   = _mm_unpacklo_epi8(lo, hi);
            const __m512  w0    = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il0), lut16);
            const int64_t k0    = off + b * 2;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptrs[j] + k0), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm512_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = _mm512_reduce_add_ps(tot[j]);
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline float nqf_cpu_hsum_avx2(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 s4 = _mm_add_ps(lo, hi);
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

struct nqf_cpu_flute4_pshufb_avx2 {
    __m256i b0, b1, b2, b3;
};

static inline nqf_cpu_flute4_pshufb_avx2 nqf_cpu_flute4_pshufb_build(const float lut16[16]) {
    uint8_t tb0[16], tb1[16], tb2[16], tb3[16];
    for (int i = 0; i < 16; ++i) {
        uint32_t u = 0;
        memcpy(&u, &lut16[i], sizeof(u));
        tb0[i] = (uint8_t) (u & 0xFFu);
        tb1[i] = (uint8_t) ((u >> 8) & 0xFFu);
        tb2[i] = (uint8_t) ((u >> 16) & 0xFFu);
        tb3[i] = (uint8_t) ((u >> 24) & 0xFFu);
    }
    nqf_cpu_flute4_pshufb_avx2 t;
    t.b0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) tb0));
    t.b1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) tb1));
    t.b2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) tb2));
    t.b3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) tb3));
    return t;
}

// Exact bit-identical F32 16-entry LUT lookup for 32 nibbles via 4x vpshufb
static inline void nqf_cpu_flute4_pshufb32_avx2(
        __m256i il,
        const nqf_cpu_flute4_pshufb_avx2 & t,
        __m256 & w0, __m256 & w1, __m256 & w2, __m256 & w3) {
    const __m256i r0   = _mm256_shuffle_epi8(t.b0, il);
    const __m256i r1   = _mm256_shuffle_epi8(t.b1, il);
    const __m256i r2   = _mm256_shuffle_epi8(t.b2, il);
    const __m256i r3   = _mm256_shuffle_epi8(t.b3, il);
    const __m256i lo01 = _mm256_unpacklo_epi8(r0, r1), hi01 = _mm256_unpackhi_epi8(r0, r1);
    const __m256i lo23 = _mm256_unpacklo_epi8(r2, r3), hi23 = _mm256_unpackhi_epi8(r2, r3);
    const __m256i q0   = _mm256_unpacklo_epi16(lo01, lo23);
    const __m256i q1   = _mm256_unpackhi_epi16(lo01, lo23);
    const __m256i q2   = _mm256_unpacklo_epi16(hi01, hi23);
    const __m256i q3   = _mm256_unpackhi_epi16(hi01, hi23);
    w0 = _mm256_castsi256_ps(_mm256_permute2x128_si256(q0, q1, 0x20));
    w1 = _mm256_castsi256_ps(_mm256_permute2x128_si256(q2, q3, 0x20));
    w2 = _mm256_castsi256_ps(_mm256_permute2x128_si256(q0, q1, 0x31));
    w3 = _mm256_castsi256_ps(_mm256_permute2x128_si256(q2, q3, 0x31));
}

static inline __m256 nqf_cpu_flute4_lut_avx2(__m256i idx, __m256 lut_lo, __m256 lut_hi) {
    const __m256 v_lo = _mm256_permutevar8x32_ps(lut_lo, idx);
    const __m256 v_hi = _mm256_permutevar8x32_ps(lut_hi, idx);
    const __m256 mask = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
    return _mm256_blendv_ps(v_lo, v_hi, mask);
}

static inline float nqf_cpu_flute4_sep_dot_row_avx2(
        const uint8_t *                    w_row,
        const ggml_fp16_t *                scales_row,
        const nqf_cpu_flute4_pshufb_avx2 & ptbl,
        __m256                             lut_lo,
        __m256                             lut_hi,
        const float *                      x_col,
        int64_t                            d_in,
        int32_t                            group_size) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = group_size / 2;
    const __m128i mask_lo   = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint8_t * wg = w_row + g * grp_bytes;
        const float   * xg = x_col + g * group_size;
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        __m256 gacc2 = _mm256_setzero_ps();
        __m256 gacc3 = _mm256_setzero_ps();
        int64_t b = 0;
        for (; b + 16 <= grp_bytes; b += 16) {
            const __m128i raw = _mm_loadu_si128((const __m128i *) (wg + b));
            const __m128i lo  = _mm_and_si128(raw, mask_lo);
            const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const __m256i il  = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
                _mm_unpackhi_epi8(lo, hi), 1);
            __m256 w0, w1, w2, w3;
            nqf_cpu_flute4_pshufb32_avx2(il, ptbl, w0, w1, w2, w3);
            gacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xg + b * 2 +  0), gacc0);
            gacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xg + b * 2 +  8), gacc1);
            gacc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xg + b * 2 + 16), gacc2);
            gacc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xg + b * 2 + 24), gacc3);
        }
        for (; b + 8 <= grp_bytes; b += 8) {
            const __m128i bytes = _mm_loadl_epi64((const __m128i *) (wg + b));
            const __m128i lo    = _mm_and_si128(bytes, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const __m128i il    = _mm_unpacklo_epi8(lo, hi);
            const __m256  w0    = nqf_cpu_flute4_lut_avx2(_mm256_cvtepu8_epi32(il), lut_lo, lut_hi);
            const __m256  w1    = nqf_cpu_flute4_lut_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(il, 8)), lut_lo, lut_hi);
            gacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xg + b * 2),     gacc0);
            gacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xg + b * 2 + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_add_ps(_mm256_add_ps(gacc0, gacc1), _mm256_add_ps(gacc2, gacc3)), total_acc);
    }
    return nqf_cpu_hsum_avx2(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_flute4_sep_dot_row_multi_avx2(
        const uint8_t *                    w_row,
        const ggml_fp16_t *                scales_row,
        const nqf_cpu_flute4_pshufb_avx2 & ptbl,
        __m256                             lut_lo,
        __m256                             lut_hi,
        const float * const                x_ptrs[K_TOK],
        int64_t                            d_in,
        int32_t                            group_size,
        float                              out[K_TOK]) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = group_size / 2;
    const __m128i mask_lo   = _mm_set1_epi8(0x0F);
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    sc  = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * grp_bytes;
        const int64_t   off = g * group_size;
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        int64_t b = 0;
        for (; b + 16 <= grp_bytes; b += 16) {
            const __m128i raw = _mm_loadu_si128((const __m128i *) (wg + b));
            const __m128i lo  = _mm_and_si128(raw, mask_lo);
            const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const __m256i il  = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
                _mm_unpackhi_epi8(lo, hi), 1);
            __m256 w0, w1, w2, w3;
            nqf_cpu_flute4_pshufb32_avx2(il, ptbl, w0, w1, w2, w3);
            const int64_t k0 = off + b * 2;
            for (int j = 0; j < K_TOK; ++j) {
                const float * xj = x_ptrs[j] + k0;
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xj +  0), gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xj +  8), gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xj + 16), gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xj + 24), gacc[j]);
            }
        }
        for (; b + 8 <= grp_bytes; b += 8) {
            const __m128i bytes = _mm_loadl_epi64((const __m128i *) (wg + b));
            const __m128i lo    = _mm_and_si128(bytes, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const __m128i il    = _mm_unpacklo_epi8(lo, hi);
            const __m256  w0    = nqf_cpu_flute4_lut_avx2(_mm256_cvtepu8_epi32(il), lut_lo, lut_hi);
            const __m256  w1    = nqf_cpu_flute4_lut_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(il, 8)), lut_lo, lut_hi);
            const int64_t k0    = off + b * 2;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum_avx2(tot[j]);
    }
}
#endif // __AVX512F__ / __AVX2__

static inline double nqf_cpu_flute_dot_row(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const float *       vec_lut,
        const float *       x_col,
        int64_t             d_in,
        int32_t             bits,
        int32_t             group_size) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = ((int64_t) group_size * (int64_t) bits) / 8;
    double acc = 0.0;

    if (bits == 2) {
        for (int64_t g = 0; g < n_groups; ++g) {
            const double sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
            double gsum = 0.0;
            for (int64_t b = 0; b < grp_bytes; ++b) {
                const int64_t bi = g * grp_bytes + b;
                const float * lv = vec_lut + (size_t) w_row[bi] * 4;
                const float * x4 = x_col + bi * 4;
                gsum += (double) x4[0] * (double) lv[0] + (double) x4[1] * (double) lv[1]
                      + (double) x4[2] * (double) lv[2] + (double) x4[3] * (double) lv[3];
            }
            acc += sc * gsum;
        }
    } else if (bits == 4) {
        for (int64_t g = 0; g < n_groups; ++g) {
            const double sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
            double gsum = 0.0;
            for (int64_t b = 0; b < grp_bytes; ++b) {
                const int64_t bi = g * grp_bytes + b;
                const float * lv = vec_lut + (size_t) w_row[bi] * 2;
                const float * x2 = x_col + bi * 2;
                gsum += (double) x2[0] * (double) lv[0] + (double) x2[1] * (double) lv[1];
            }
            acc += sc * gsum;
        }
    } else if (bits == 6) {
        const int64_t grp_quads = group_size / 4;
        for (int64_t g = 0; g < n_groups; ++g) {
            const double sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
            const uint8_t * wg = w_row + g * grp_bytes;
            const float *   xg = x_col + g * group_size;
            double gsum = 0.0;
            for (int64_t q = 0; q < grp_quads; ++q) {
                const uint32_t u = (uint32_t) wg[q * 3 + 0] |
                                  ((uint32_t) wg[q * 3 + 1] << 8) |
                                  ((uint32_t) wg[q * 3 + 2] << 16);
                const float * x4 = xg + q * 4;
                gsum += (double) x4[0] * (double) vec_lut[ u        & 63u]
                      + (double) x4[1] * (double) vec_lut[(u >>  6) & 63u]
                      + (double) x4[2] * (double) vec_lut[(u >> 12) & 63u]
                      + (double) x4[3] * (double) vec_lut[(u >> 18) & 63u];
            }
            acc += sc * gsum;
        }
    } else {
        for (int64_t g = 0; g < n_groups; ++g) {
            const double sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
            const uint8_t * wg = w_row + g * group_size;
            const float *   xg = x_col + g * group_size;
            double gsum = 0.0;
            for (int64_t k = 0; k < group_size; ++k) {
                gsum += (double) xg[k] * (double) vec_lut[wg[k]];
            }
            acc += sc * gsum;
        }
    }
    return acc;
}

static inline uint32_t nqf_cpu_qtip_read_symbol(
        const uint8_t * p_row,
        int64_t         sym_idx,
        int32_t         R) {
    const int64_t bit_pos = sym_idx * (int64_t) R;
    const int64_t byte_i  = bit_pos >> 3;
    const int32_t bit_off = (int32_t) (bit_pos & 7);
    uint32_t word = (uint32_t) p_row[byte_i];
    if (bit_off + R > 8) {
        word |= ((uint32_t) p_row[byte_i + 1]) << 8;
    }
    return (word >> bit_off) & ((1u << (unsigned) R) - 1u);
}

#if defined(__AVX512F__)
static inline float nqf_cpu_qtip_r4_dot_row_avx512(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float *       x_col,
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = group_size / 2;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask_lo    = _mm_set1_epi8(0x0F);
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc   = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const float   * xg   = x_col + g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) ((init >> 4) & 0xFu),
            (char) (init & 0xFu));
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        for (int64_t b = 0; b < grp_bytes; b += 8) {
            const __m128i raw   = _mm_loadl_epi64((const __m128i *) (pg + b));
            const __m128i lo    = _mm_and_si128(raw, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const __m128i cur16 = _mm_unpacklo_epi8(lo, hi);
            const __m128i n_m1  = _mm_alignr_epi8(cur16, prev16, 15);
            const __m128i n_m2  = _mm_alignr_epi8(cur16, prev16, 14);
            prev16 = cur16;

            const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(n_m1, 4), cur16);
            const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, n_m2), mask16));
            const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, n_m2), mask16));

            gacc0 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st_a, 4), _mm256_loadu_ps(xg + b * 2),     gacc0);
            gacc1 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st_b, 4), _mm256_loadu_ps(xg + b * 2 + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(total_acc), _mm256_extractf128_ps(total_acc, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

template <int K_TOK>
static inline void nqf_cpu_qtip_r4_dot_row_multi_avx512(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = group_size / 2;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask_lo    = _mm_set1_epi8(0x0F);
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m512 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm512_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m512    sc   = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const int64_t   off  = g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) ((init >> 4) & 0xFu),
            (char) (init & 0xFu));
        __m512 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm512_setzero_ps();
        }
        for (int64_t b = 0; b < grp_bytes; b += 8) {
            const __m128i raw   = _mm_loadl_epi64((const __m128i *) (pg + b));
            const __m128i lo    = _mm_and_si128(raw, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const __m128i cur16 = _mm_unpacklo_epi8(lo, hi);
            const __m128i n_m1  = _mm_alignr_epi8(cur16, prev16, 15);
            const __m128i n_m2  = _mm_alignr_epi8(cur16, prev16, 14);
            prev16 = cur16;

            const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(n_m1, 4), cur16);
            const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, n_m2), mask16));
            const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, n_m2), mask16));
            const __m256  w_lo = _mm256_i32gather_ps(codebook, st_a, 4);
            const __m256  w_hi = _mm256_i32gather_ps(codebook, st_b, 4);
            const __m512  w16  = _mm512_insertf32x8(_mm512_castps256_ps512(w_lo), w_hi, 1);
            const int64_t k0   = off + b * 2;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm512_fmadd_ps(w16, _mm512_loadu_ps(x_ptrs[j] + k0), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm512_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = _mm512_reduce_add_ps(tot[j]);
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline float nqf_cpu_qtip_r4_dot_row_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float *       x_col,
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = group_size / 2;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask_lo    = _mm_set1_epi8(0x0F);
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc   = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const float   * xg   = x_col + g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) ((init >> 4) & 0xFu),
            (char) (init & 0xFu));
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        for (int64_t b = 0; b < grp_bytes; b += 8) {
            const __m128i raw   = _mm_loadl_epi64((const __m128i *) (pg + b));
            const __m128i lo    = _mm_and_si128(raw, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const __m128i cur16 = _mm_unpacklo_epi8(lo, hi);
            const __m128i n_m1  = _mm_alignr_epi8(cur16, prev16, 15);
            const __m128i n_m2  = _mm_alignr_epi8(cur16, prev16, 14);
            prev16 = cur16;

            const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(n_m1, 4), cur16);
            const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, n_m2), mask16));
            const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, n_m2), mask16));

            gacc0 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st_a, 4), _mm256_loadu_ps(xg + b * 2),     gacc0);
            gacc1 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st_b, 4), _mm256_loadu_ps(xg + b * 2 + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    return nqf_cpu_hsum_avx2(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_qtip_r4_dot_row_multi_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = group_size / 2;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask_lo    = _mm_set1_epi8(0x0F);
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    sc   = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const int64_t   off  = g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) ((init >> 4) & 0xFu),
            (char) (init & 0xFu));
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        for (int64_t b = 0; b < grp_bytes; b += 8) {
            const __m128i raw   = _mm_loadl_epi64((const __m128i *) (pg + b));
            const __m128i lo    = _mm_and_si128(raw, mask_lo);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const __m128i cur16 = _mm_unpacklo_epi8(lo, hi);
            const __m128i n_m1  = _mm_alignr_epi8(cur16, prev16, 15);
            const __m128i n_m2  = _mm_alignr_epi8(cur16, prev16, 14);
            prev16 = cur16;

            const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(n_m1, 4), cur16);
            const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, n_m2), mask16));
            const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, n_m2), mask16));

            const __m256 w0 = _mm256_i32gather_ps(codebook, st_a, 4);
            const __m256 w1 = _mm256_i32gather_ps(codebook, st_b, 4);
            const int64_t k0 = off + b * 2;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum_avx2(tot[j]);
    }
}
#endif // __AVX512F__ / __AVX2__

static inline double nqf_cpu_qtip_dot_row(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float *       x_col,
        int64_t             d_in,
        int32_t             L,
        int32_t             R,
        int32_t             group_size) {
    const int64_t  n_groups   = d_in / group_size;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    double acc = 0.0;

    if (R == 4 && (group_size & 1) == 0) {
        const int64_t grp_bytes = group_size / 2;
        for (int64_t g = 0; g < n_groups; ++g) {
            const double    sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
            uint32_t        st = ((uint32_t) init_row[g]) & state_mask;
            const uint8_t * pg = p_row + g * grp_bytes;
            const float   * xg = x_col + g * group_size;
            double gsum = 0.0;
            for (int64_t b = 0; b < grp_bytes; ++b) {
                const uint32_t byte = pg[b];
                st = ((st << 4) | (byte & 0xFu)) & state_mask;
                gsum += (double) xg[b * 2] * (double) codebook[st];
                st = ((st << 4) | (byte >> 4)) & state_mask;
                gsum += (double) xg[b * 2 + 1] * (double) codebook[st];
            }
            acc += sc * gsum;
        }
        return acc;
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const double sc = (double) GGML_CPU_FP16_TO_FP32(scales_row[g]);
        uint32_t     st = ((uint32_t) init_row[g]) & state_mask;
        const int64_t base_k = g * (int64_t) group_size;
        double gsum = 0.0;
        for (int64_t t = 0; t < group_size; ++t) {
            const uint32_t sym = nqf_cpu_qtip_read_symbol(p_row, base_k + t, R);
            st = ((st << (unsigned) R) | sym) & state_mask;
            gsum += (double) x_col[base_k + t] * (double) codebook[st];
        }
        acc += sc * gsum;
    }
    return acc;
}

static constexpr int32_t NQF_CPU_MAX_BATCH = 32;

#if defined(__AVX2__) && defined(__FMA__)
static inline float nqf_cpu_hsum256_ps(__m256 v) {
    const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 s2 = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

static inline float nqf_cpu_qtip_r2_dot_row_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float *       x_col,
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = group_size / 4;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask03     = _mm_set1_epi8(0x03);
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc   = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const float   * xg   = x_col + g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (char) (init & 3u));
        __m128i prev_pair = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) ((init >> 6) & 0xFu),
            (char) ((init >> 4) & 0xFu),
            (char) ((init >> 2) & 0xFu),
            (char) ((init >> 0) & 0xFu));
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        for (int64_t b = 0; b < grp_bytes; b += 4) {
            uint32_t raw32 = 0;
            memcpy(&raw32, pg + b, 4);
            const __m128i raw   = _mm_cvtsi32_si128((int) raw32);
            const __m128i x0    = _mm_and_si128(raw, mask03);
            const __m128i x1    = _mm_and_si128(_mm_srli_epi16(raw, 2), mask03);
            const __m128i x2    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask03);
            const __m128i x3    = _mm_and_si128(_mm_srli_epi16(raw, 6), mask03);
            const __m128i cur16 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(x0, x1), _mm_unpacklo_epi8(x2, x3));

            const __m128i n_m1    = _mm_alignr_epi8(cur16, prev16, 15);
            prev16 = cur16;
            const __m128i pair0   = _mm_or_si128(_mm_slli_epi16(n_m1, 2), cur16);
            const __m128i pair_m2 = _mm_alignr_epi8(pair0, prev_pair, 14);
            const __m128i pair_m4 = _mm_alignr_epi8(pair0, prev_pair, 12);
            prev_pair = pair0;

            const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(pair_m2, 4), pair0);
            const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, pair_m4), mask16));
            const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, pair_m4), mask16));

            gacc0 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st_a, 4), _mm256_loadu_ps(xg + b * 4),     gacc0);
            gacc1 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st_b, 4), _mm256_loadu_ps(xg + b * 4 + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    return nqf_cpu_hsum256_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_qtip_r2_dot_row_multi_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = group_size / 4;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask03     = _mm_set1_epi8(0x03);
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    sc   = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const int64_t   off  = g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (char) (init & 3u));
        __m128i prev_pair = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) ((init >> 6) & 0xFu),
            (char) ((init >> 4) & 0xFu),
            (char) ((init >> 2) & 0xFu),
            (char) ((init >> 0) & 0xFu));
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        for (int64_t b = 0; b < grp_bytes; b += 4) {
            uint32_t raw32 = 0;
            memcpy(&raw32, pg + b, 4);
            const __m128i raw   = _mm_cvtsi32_si128((int) raw32);
            const __m128i x0    = _mm_and_si128(raw, mask03);
            const __m128i x1    = _mm_and_si128(_mm_srli_epi16(raw, 2), mask03);
            const __m128i x2    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask03);
            const __m128i x3    = _mm_and_si128(_mm_srli_epi16(raw, 6), mask03);
            const __m128i cur16 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(x0, x1), _mm_unpacklo_epi8(x2, x3));

            const __m128i n_m1    = _mm_alignr_epi8(cur16, prev16, 15);
            prev16 = cur16;
            const __m128i pair0   = _mm_or_si128(_mm_slli_epi16(n_m1, 2), cur16);
            const __m128i pair_m2 = _mm_alignr_epi8(pair0, prev_pair, 14);
            const __m128i pair_m4 = _mm_alignr_epi8(pair0, prev_pair, 12);
            prev_pair = pair0;

            const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(pair_m2, 4), pair0);
            const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, pair_m4), mask16));
            const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, pair_m4), mask16));

            const __m256  w0 = _mm256_i32gather_ps(codebook, st_a, 4);
            const __m256  w1 = _mm256_i32gather_ps(codebook, st_b, 4);
            const int64_t k0 = off + b * 4;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum256_ps(tot[j]);
    }
}

static inline void nqf_cpu_dequant_qtip_r4_grp_avx2(
        const uint8_t * pg,
        float           sc,
        uint32_t        init,
        const float *   codebook,
        uint32_t        state_mask,
        int32_t         group_size,
        float *         wbuf) {
    const int64_t grp_bytes = group_size / 2;
    const __m128i mask_lo   = _mm_set1_epi8(0x0F);
    const __m128i mask16    = _mm_set1_epi16((short) state_mask);
    const __m256  vsc       = _mm256_set1_ps(sc);
    __m128i prev16 = _mm_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        (char) ((init >> 4) & 0xFu),
        (char) (init & 0xFu));
    for (int64_t b = 0; b < grp_bytes; b += 8) {
        const __m128i raw   = _mm_loadl_epi64((const __m128i *) (pg + b));
        const __m128i lo    = _mm_and_si128(raw, mask_lo);
        const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m128i cur16 = _mm_unpacklo_epi8(lo, hi);
        const __m128i n_m1  = _mm_alignr_epi8(cur16, prev16, 15);
        const __m128i n_m2  = _mm_alignr_epi8(cur16, prev16, 14);
        prev16 = cur16;

        const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(n_m1, 4), cur16);
        const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, n_m2), mask16));
        const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, n_m2), mask16));

        _mm256_store_ps(wbuf + b * 2,     _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st_a, 4)));
        _mm256_store_ps(wbuf + b * 2 + 8, _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st_b, 4)));
    }
}

static inline void nqf_cpu_dequant_qtip_r2_grp_avx2(
        const uint8_t * pg,
        float           sc,
        uint32_t        init,
        const float *   codebook,
        uint32_t        state_mask,
        int32_t         group_size,
        float *         wbuf) {
    const int64_t grp_bytes = group_size / 4;
    const __m128i mask03    = _mm_set1_epi8(0x03);
    const __m128i mask16    = _mm_set1_epi16((short) state_mask);
    const __m256  vsc       = _mm256_set1_ps(sc);
    __m128i prev16 = _mm_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (char) (init & 3u));
    __m128i prev_pair = _mm_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        (char) ((init >> 6) & 0xFu),
        (char) ((init >> 4) & 0xFu),
        (char) ((init >> 2) & 0xFu),
        (char) ((init >> 0) & 0xFu));
    for (int64_t b = 0; b < grp_bytes; b += 4) {
        uint32_t raw32 = 0;
        memcpy(&raw32, pg + b, 4);
        const __m128i raw   = _mm_cvtsi32_si128((int) raw32);
        const __m128i x0    = _mm_and_si128(raw, mask03);
        const __m128i x1    = _mm_and_si128(_mm_srli_epi16(raw, 2), mask03);
        const __m128i x2    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask03);
        const __m128i x3    = _mm_and_si128(_mm_srli_epi16(raw, 6), mask03);
        const __m128i cur16 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(x0, x1), _mm_unpacklo_epi8(x2, x3));

        const __m128i n_m1    = _mm_alignr_epi8(cur16, prev16, 15);
        prev16 = cur16;
        const __m128i pair0   = _mm_or_si128(_mm_slli_epi16(n_m1, 2), cur16);
        const __m128i pair_m2 = _mm_alignr_epi8(pair0, prev_pair, 14);
        const __m128i pair_m4 = _mm_alignr_epi8(pair0, prev_pair, 12);
        prev_pair = pair0;

        const __m128i lo_b = _mm_or_si128(_mm_slli_epi16(pair_m2, 4), pair0);
        const __m256i st_a = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(lo_b, pair_m4), mask16));
        const __m256i st_b = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(lo_b, pair_m4), mask16));

        _mm256_store_ps(wbuf + b * 4,     _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st_a, 4)));
        _mm256_store_ps(wbuf + b * 4 + 8, _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st_b, 4)));
    }
}

static inline float nqf_cpu_flute2_dot_row_avx2(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const float *       vec_lut,
        const float *       x_col,
        int64_t             d_in,
        int32_t             group_size) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = group_size / 4;
    __m256 total_acc = _mm256_setzero_ps();
    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint8_t * wg = w_row + g * grp_bytes;
        const float   * xg = x_col + g * group_size;
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        int64_t b = 0;
        for (; b + 4 <= grp_bytes; b += 4) {
            const __m256 w0 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(vec_lut + (size_t) wg[b + 0] * 4)),
                _mm_loadu_ps(vec_lut + (size_t) wg[b + 1] * 4), 1);
            const __m256 w1 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(vec_lut + (size_t) wg[b + 2] * 4)),
                _mm_loadu_ps(vec_lut + (size_t) wg[b + 3] * 4), 1);
            gacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xg + b * 4),     gacc0);
            gacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xg + b * 4 + 8), gacc1);
        }
        for (; b + 2 <= grp_bytes; b += 2) {
            const __m256 w0 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(vec_lut + (size_t) wg[b + 0] * 4)),
                _mm_loadu_ps(vec_lut + (size_t) wg[b + 1] * 4), 1);
            gacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xg + b * 4), gacc0);
        }
        total_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    return nqf_cpu_hsum256_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_flute2_dot_row_multi_avx2(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const float *       vec_lut,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = group_size / 4;
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }
    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    sc  = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * grp_bytes;
        const int64_t   off = g * group_size;
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        int64_t b = 0;
        for (; b + 4 <= grp_bytes; b += 4) {
            const __m256 w0 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(vec_lut + (size_t) wg[b + 0] * 4)),
                _mm_loadu_ps(vec_lut + (size_t) wg[b + 1] * 4), 1);
            const __m256 w1 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(vec_lut + (size_t) wg[b + 2] * 4)),
                _mm_loadu_ps(vec_lut + (size_t) wg[b + 3] * 4), 1);
            const int64_t k0 = off + b * 4;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (; b + 2 <= grp_bytes; b += 2) {
            const __m256 w0 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(vec_lut + (size_t) wg[b + 0] * 4)),
                _mm_loadu_ps(vec_lut + (size_t) wg[b + 1] * 4), 1);
            const int64_t k0 = off + b * 4;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum256_ps(tot[j]);
    }
}

static inline void nqf_cpu_dequant_flute2_grp_avx2(
        const uint8_t * wg,
        float           sc,
        const float *   vec_lut,
        int32_t         group_size,
        float *         wbuf) {
    const int64_t grp_bytes = group_size / 4;
    const __m256  vsc       = _mm256_set1_ps(sc);
    for (int64_t b = 0; b + 2 <= grp_bytes; b += 2) {
        const __m256 w0 = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_loadu_ps(vec_lut + (size_t) wg[b + 0] * 4)),
            _mm_loadu_ps(vec_lut + (size_t) wg[b + 1] * 4), 1);
        _mm256_store_ps(wbuf + b * 4, _mm256_mul_ps(vsc, w0));
    }
}

// --- 6-bit & 8-bit FLUTE and QTIP SIMD kernels (AVX-512 + AVX2) ---

static inline void nqf_cpu_unpack16_6bit_avx2(const uint8_t * p, __m256i & idx0, __m256i & idx1) {
    uint64_t lo8 = 0;
    uint32_t hi4 = 0;
    memcpy(&lo8, p, 8);
    memcpy(&hi4, p + 8, 4);
    const __m128i raw     = _mm_set_epi64x((long long) hi4, (long long) lo8);
    const __m128i shuf_q4 = _mm_setr_epi8(
        0, 1, 2, -1,  3, 4, 5, -1,  6, 7, 8, -1,  9, 10, 11, -1);
    const __m128i q4      = _mm_shuffle_epi8(raw, shuf_q4);
    const __m256i q4_256  = _mm256_castsi128_si256(q4);
    const __m256i q01     = _mm256_permutevar8x32_epi32(q4_256, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
    const __m256i q23     = _mm256_permutevar8x32_epi32(q4_256, _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3));
    const __m256i shft6   = _mm256_setr_epi32(0, 6, 12, 18, 0, 6, 12, 18);
    const __m256i m63     = _mm256_set1_epi32(63);
    idx0 = _mm256_and_si256(_mm256_srlv_epi32(q01, shft6), m63);
    idx1 = _mm256_and_si256(_mm256_srlv_epi32(q23, shft6), m63);
}

#if defined(__AVX512F__)
static inline __m512i nqf_cpu_unpack16_6bit_avx512(const uint8_t * p) {
    uint64_t lo8 = 0;
    uint32_t hi4 = 0;
    memcpy(&lo8, p, 8);
    memcpy(&hi4, p + 8, 4);
    const __m128i raw     = _mm_set_epi64x((long long) hi4, (long long) lo8);
    const __m128i shuf_q4 = _mm_setr_epi8(
        0, 1, 2, -1,  3, 4, 5, -1,  6, 7, 8, -1,  9, 10, 11, -1);
    const __m128i q4      = _mm_shuffle_epi8(raw, shuf_q4);
    const __m512i rep4    = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i shft6   = _mm512_setr_epi32(0, 6, 12, 18, 0, 6, 12, 18, 0, 6, 12, 18, 0, 6, 12, 18);
    const __m512i m63     = _mm512_set1_epi32(63);
    return _mm512_and_si512(
        _mm512_srlv_epi32(_mm512_permutexvar_epi32(rep4, _mm512_castsi128_si512(q4)), shft6),
        m63);
}

static inline __m512 nqf_cpu_flute6_lut_avx512(
        __m512i idx16,
        __m512  lut0,
        __m512  lut1,
        __m512  lut2,
        __m512  lut3) {
    const __m512    lo32 = _mm512_permutex2var_ps(lut0, idx16, lut1);
    const __m512    hi32 = _mm512_permutex2var_ps(lut2, idx16, lut3);
    const __mmask16 k_hi = _mm512_test_epi32_mask(idx16, _mm512_set1_epi32(32));
    return _mm512_mask_mov_ps(lo32, k_hi, hi32);
}

static inline float nqf_cpu_flute6_dot_row_avx512(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        __m512              lut0,
        __m512              lut1,
        __m512              lut2,
        __m512              lut3,
        const float *       x_col,
        int64_t             d_in,
        int32_t             group_size) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = ((int64_t) group_size * 3) / 4;
    __m512 total_acc = _mm512_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m512    vsc = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * grp_bytes;
        const float   * xg  = x_col + g * group_size;
        __m512 gacc0 = _mm512_setzero_ps();
        __m512 gacc1 = _mm512_setzero_ps();
        int64_t k = 0;
        int64_t b = 0;
        for (; k + 32 <= group_size; k += 32, b += 24) {
            const __m512 w0 = nqf_cpu_flute6_lut_avx512(nqf_cpu_unpack16_6bit_avx512(wg + b),      lut0, lut1, lut2, lut3);
            const __m512 w1 = nqf_cpu_flute6_lut_avx512(nqf_cpu_unpack16_6bit_avx512(wg + b + 12), lut0, lut1, lut2, lut3);
            gacc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xg + k),      gacc0);
            gacc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xg + k + 16), gacc1);
        }
        for (; k + 16 <= group_size; k += 16, b += 12) {
            const __m512 w0 = nqf_cpu_flute6_lut_avx512(nqf_cpu_unpack16_6bit_avx512(wg + b), lut0, lut1, lut2, lut3);
            gacc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xg + k), gacc0);
        }
        total_acc = _mm512_fmadd_ps(vsc, _mm512_add_ps(gacc0, gacc1), total_acc);
    }
    return _mm512_reduce_add_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_flute6_dot_row_multi_avx512(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        __m512              lut0,
        __m512              lut1,
        __m512              lut2,
        __m512              lut3,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = ((int64_t) group_size * 3) / 4;
    __m512 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm512_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m512    vsc = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * grp_bytes;
        const int64_t   off = g * group_size;
        __m512 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm512_setzero_ps();
        }
        for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
            const __m512 w0 = nqf_cpu_flute6_lut_avx512(nqf_cpu_unpack16_6bit_avx512(wg + b), lut0, lut1, lut2, lut3);
            const int64_t k0 = off + k;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_ptrs[j] + k0), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm512_fmadd_ps(vsc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = _mm512_reduce_add_ps(tot[j]);
    }
}

static inline void nqf_cpu_dequant_flute6_grp_avx512(
        const uint8_t * wg,
        float           sc,
        __m512          lut0,
        __m512          lut1,
        __m512          lut2,
        __m512          lut3,
        int32_t         group_size,
        float *         wbuf) {
    const __m512 vsc = _mm512_set1_ps(sc);
    for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
        const __m512 w0 = nqf_cpu_flute6_lut_avx512(nqf_cpu_unpack16_6bit_avx512(wg + b), lut0, lut1, lut2, lut3);
        _mm512_store_ps(wbuf + k, _mm512_mul_ps(vsc, w0));
    }
}
#else
static inline float nqf_cpu_flute6_dot_row_avx2(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const float *       vec_lut,
        const float *       x_col,
        int64_t             d_in,
        int32_t             group_size) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = ((int64_t) group_size * 3) / 4;
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    vsc = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * grp_bytes;
        const float   * xg  = x_col + g * group_size;
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
            __m256i idx0, idx1;
            nqf_cpu_unpack16_6bit_avx2(wg + b, idx0, idx1);
            gacc0 = _mm256_fmadd_ps(_mm256_i32gather_ps(vec_lut, idx0, 4), _mm256_loadu_ps(xg + k),     gacc0);
            gacc1 = _mm256_fmadd_ps(_mm256_i32gather_ps(vec_lut, idx1, 4), _mm256_loadu_ps(xg + k + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(vsc, _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    return nqf_cpu_hsum256_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_flute6_dot_row_multi_avx2(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const float *       vec_lut,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t n_groups  = d_in / group_size;
    const int64_t grp_bytes = ((int64_t) group_size * 3) / 4;
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    vsc = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * grp_bytes;
        const int64_t   off = g * group_size;
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
            __m256i idx0, idx1;
            nqf_cpu_unpack16_6bit_avx2(wg + b, idx0, idx1);
            const __m256 w0 = _mm256_i32gather_ps(vec_lut, idx0, 4);
            const __m256 w1 = _mm256_i32gather_ps(vec_lut, idx1, 4);
            const int64_t k0 = off + k;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(vsc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum256_ps(tot[j]);
    }
}

static inline void nqf_cpu_dequant_flute6_grp_avx2(
        const uint8_t * wg,
        float           sc,
        const float *   vec_lut,
        int32_t         group_size,
        float *         wbuf) {
    const __m256 vsc = _mm256_set1_ps(sc);
    for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
        __m256i idx0, idx1;
        nqf_cpu_unpack16_6bit_avx2(wg + b, idx0, idx1);
        _mm256_store_ps(wbuf + k,     _mm256_mul_ps(vsc, _mm256_i32gather_ps(vec_lut, idx0, 4)));
        _mm256_store_ps(wbuf + k + 8, _mm256_mul_ps(vsc, _mm256_i32gather_ps(vec_lut, idx1, 4)));
    }
}
#endif // __AVX512F__

static inline float nqf_cpu_qtip_r6_dot_row_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float *       x_col,
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = ((int64_t) group_size * 3) / 4;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m256i  vmask      = _mm256_set1_epi32((int) state_mask);
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc   = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const float   * xg   = x_col + g * group_size;
        __m256i prev_cur1 = _mm256_set1_epi32((int) (init & 0x3Fu));
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
            __m256i cur0, cur1;
            nqf_cpu_unpack16_6bit_avx2(pg + b, cur0, cur1);
            const __m256i br0   = _mm256_permute2x128_si256(prev_cur1, cur0, 0x21);
            const __m256i prev0 = _mm256_alignr_epi8(cur0, br0, 12);
            const __m256i br1   = _mm256_permute2x128_si256(cur0, cur1, 0x21);
            const __m256i prev1 = _mm256_alignr_epi8(cur1, br1, 12);
            prev_cur1 = cur1;
            const __m256i st0 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev0, 6), cur0), vmask);
            const __m256i st1 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev1, 6), cur1), vmask);
            gacc0 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st0, 4), _mm256_loadu_ps(xg + k),     gacc0);
            gacc1 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st1, 4), _mm256_loadu_ps(xg + k + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    return nqf_cpu_hsum256_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_qtip_r6_dot_row_multi_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t  n_groups   = d_in / group_size;
    const int64_t  grp_bytes  = ((int64_t) group_size * 3) / 4;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m256i  vmask      = _mm256_set1_epi32((int) state_mask);
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    sc   = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * grp_bytes;
        const int64_t   off  = g * group_size;
        __m256i prev_cur1 = _mm256_set1_epi32((int) (init & 0x3Fu));
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
            __m256i cur0, cur1;
            nqf_cpu_unpack16_6bit_avx2(pg + b, cur0, cur1);
            const __m256i br0   = _mm256_permute2x128_si256(prev_cur1, cur0, 0x21);
            const __m256i prev0 = _mm256_alignr_epi8(cur0, br0, 12);
            const __m256i br1   = _mm256_permute2x128_si256(cur0, cur1, 0x21);
            const __m256i prev1 = _mm256_alignr_epi8(cur1, br1, 12);
            prev_cur1 = cur1;
            const __m256i st0 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev0, 6), cur0), vmask);
            const __m256i st1 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev1, 6), cur1), vmask);
            const __m256  w0  = _mm256_i32gather_ps(codebook, st0, 4);
            const __m256  w1  = _mm256_i32gather_ps(codebook, st1, 4);
            const int64_t k0  = off + k;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum256_ps(tot[j]);
    }
}

static inline void nqf_cpu_dequant_qtip_r6_grp_avx2(
        const uint8_t * pg,
        float           sc,
        uint32_t        init,
        const float *   codebook,
        uint32_t        state_mask,
        int32_t         group_size,
        float *         wbuf) {
    const __m256i vmask = _mm256_set1_epi32((int) state_mask);
    const __m256  vsc   = _mm256_set1_ps(sc);
    __m256i prev_cur1   = _mm256_set1_epi32((int) (init & 0x3Fu));
    for (int64_t k = 0, b = 0; k + 16 <= group_size; k += 16, b += 12) {
        __m256i cur0, cur1;
        nqf_cpu_unpack16_6bit_avx2(pg + b, cur0, cur1);
        const __m256i br0   = _mm256_permute2x128_si256(prev_cur1, cur0, 0x21);
        const __m256i prev0 = _mm256_alignr_epi8(cur0, br0, 12);
        const __m256i br1   = _mm256_permute2x128_si256(cur0, cur1, 0x21);
        const __m256i prev1 = _mm256_alignr_epi8(cur1, br1, 12);
        prev_cur1 = cur1;
        const __m256i st0 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev0, 6), cur0), vmask);
        const __m256i st1 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(prev1, 6), cur1), vmask);
        _mm256_store_ps(wbuf + k,     _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st0, 4)));
        _mm256_store_ps(wbuf + k + 8, _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st1, 4)));
    }
}

static inline float nqf_cpu_flute8_dot_row_avx2(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const float *       vec_lut,
        const float *       x_col,
        int64_t             d_in,
        int32_t             group_size) {
    const int64_t n_groups = d_in / group_size;
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    vsc = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * group_size;
        const float   * xg  = x_col + g * group_size;
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        for (int64_t k = 0; k + 16 <= group_size; k += 16) {
            const __m128i raw  = _mm_loadu_si128((const __m128i *) (wg + k));
            const __m256i idx0 = _mm256_cvtepu8_epi32(raw);
            const __m256i idx1 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8));
            gacc0 = _mm256_fmadd_ps(_mm256_i32gather_ps(vec_lut, idx0, 4), _mm256_loadu_ps(xg + k),     gacc0);
            gacc1 = _mm256_fmadd_ps(_mm256_i32gather_ps(vec_lut, idx1, 4), _mm256_loadu_ps(xg + k + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(vsc, _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    return nqf_cpu_hsum256_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_flute8_dot_row_multi_avx2(
        const uint8_t *     w_row,
        const ggml_fp16_t * scales_row,
        const float *       vec_lut,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t n_groups = d_in / group_size;
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    vsc = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint8_t * wg  = w_row + g * group_size;
        const int64_t   off = g * group_size;
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k + 16 <= group_size; k += 16) {
            const __m128i raw  = _mm_loadu_si128((const __m128i *) (wg + k));
            const __m256  w0   = _mm256_i32gather_ps(vec_lut, _mm256_cvtepu8_epi32(raw), 4);
            const __m256  w1   = _mm256_i32gather_ps(vec_lut, _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8)), 4);
            const int64_t k0   = off + k;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(vsc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum256_ps(tot[j]);
    }
}

static inline void nqf_cpu_dequant_flute8_grp_avx2(
        const uint8_t * wg,
        float           sc,
        const float *   vec_lut,
        int32_t         group_size,
        float *         wbuf) {
    const __m256 vsc = _mm256_set1_ps(sc);
    for (int64_t k = 0; k + 16 <= group_size; k += 16) {
        const __m128i raw = _mm_loadu_si128((const __m128i *) (wg + k));
        _mm256_store_ps(wbuf + k,     _mm256_mul_ps(vsc, _mm256_i32gather_ps(vec_lut, _mm256_cvtepu8_epi32(raw), 4)));
        _mm256_store_ps(wbuf + k + 8, _mm256_mul_ps(vsc, _mm256_i32gather_ps(vec_lut, _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8)), 4)));
    }
}

static inline float nqf_cpu_qtip_r8_dot_row_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float *       x_col,
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size) {
    const int64_t  n_groups   = d_in / group_size;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m256 total_acc = _mm256_setzero_ps();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float     sc   = GGML_CPU_FP16_TO_FP32(scales_row[g]);
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * group_size;
        const float   * xg   = x_col + g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) (init & 0xFFu));
        __m256 gacc0 = _mm256_setzero_ps();
        __m256 gacc1 = _mm256_setzero_ps();
        for (int64_t k = 0; k + 16 <= group_size; k += 16) {
            const __m128i cur16 = _mm_loadu_si128((const __m128i *) (pg + k));
            const __m128i prev  = _mm_alignr_epi8(cur16, prev16, 15);
            prev16 = cur16;
            const __m256i st0   = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(cur16, prev), mask16));
            const __m256i st1   = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(cur16, prev), mask16));
            gacc0 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st0, 4), _mm256_loadu_ps(xg + k),     gacc0);
            gacc1 = _mm256_fmadd_ps(_mm256_i32gather_ps(codebook, st1, 4), _mm256_loadu_ps(xg + k + 8), gacc1);
        }
        total_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_add_ps(gacc0, gacc1), total_acc);
    }
    return nqf_cpu_hsum256_ps(total_acc);
}

template <int K_TOK>
static inline void nqf_cpu_qtip_r8_dot_row_multi_avx2(
        const uint8_t *     p_row,
        const ggml_fp16_t * scales_row,
        const uint16_t *    init_row,
        const float *       codebook,
        const float * const x_ptrs[K_TOK],
        int64_t             d_in,
        int32_t             L,
        int32_t             group_size,
        float               out[K_TOK]) {
    const int64_t  n_groups   = d_in / group_size;
    const uint32_t state_mask = (1u << (unsigned) L) - 1u;
    const __m128i  mask16     = _mm_set1_epi16((short) state_mask);
    __m256 tot[K_TOK];
    for (int j = 0; j < K_TOK; ++j) {
        tot[j] = _mm256_setzero_ps();
    }

    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256    sc   = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scales_row[g]));
        const uint32_t  init = ((uint32_t) init_row[g]) & state_mask;
        const uint8_t * pg   = p_row + g * group_size;
        const int64_t   off  = g * group_size;
        __m128i prev16 = _mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            (char) (init & 0xFFu));
        __m256 gacc[K_TOK];
        for (int j = 0; j < K_TOK; ++j) {
            gacc[j] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k + 16 <= group_size; k += 16) {
            const __m128i cur16 = _mm_loadu_si128((const __m128i *) (pg + k));
            const __m128i prev  = _mm_alignr_epi8(cur16, prev16, 15);
            prev16 = cur16;
            const __m256i st0   = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(cur16, prev), mask16));
            const __m256i st1   = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(cur16, prev), mask16));
            const __m256  w0    = _mm256_i32gather_ps(codebook, st0, 4);
            const __m256  w1    = _mm256_i32gather_ps(codebook, st1, 4);
            const int64_t k0    = off + k;
            for (int j = 0; j < K_TOK; ++j) {
                gacc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[j] + k0),     gacc[j]);
                gacc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[j] + k0 + 8), gacc[j]);
            }
        }
        for (int j = 0; j < K_TOK; ++j) {
            tot[j] = _mm256_fmadd_ps(sc, gacc[j], tot[j]);
        }
    }
    for (int j = 0; j < K_TOK; ++j) {
        out[j] = nqf_cpu_hsum256_ps(tot[j]);
    }
}

static inline void nqf_cpu_dequant_qtip_r8_grp_avx2(
        const uint8_t * pg,
        float           sc,
        uint32_t        init,
        const float *   codebook,
        uint32_t        state_mask,
        int32_t         group_size,
        float *         wbuf) {
    const __m128i mask16 = _mm_set1_epi16((short) state_mask);
    const __m256  vsc    = _mm256_set1_ps(sc);
    __m128i prev16 = _mm_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        (char) (init & 0xFFu));
    for (int64_t k = 0; k + 16 <= group_size; k += 16) {
        const __m128i cur16 = _mm_loadu_si128((const __m128i *) (pg + k));
        const __m128i prev  = _mm_alignr_epi8(cur16, prev16, 15);
        prev16 = cur16;
        const __m256i st0   = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpacklo_epi8(cur16, prev), mask16));
        const __m256i st1   = _mm256_cvtepu16_epi32(_mm_and_si128(_mm_unpackhi_epi8(cur16, prev), mask16));
        _mm256_store_ps(wbuf + k,     _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st0, 4)));
        _mm256_store_ps(wbuf + k + 8, _mm256_mul_ps(vsc, _mm256_i32gather_ps(codebook, st1, 4)));
    }
}

#if defined(__AVX512F__)
static inline void nqf_cpu_dequant_flute4_sep_grp_avx512(
        const uint8_t * wg,
        float           sc,
        __m512          lut16_v,
        int32_t         group_size,
        float *         wbuf) {
    const int64_t grp_bytes = group_size / 2;
    const __m128i mask_lo   = _mm_set1_epi8(0x0F);
    const __m512  vsc       = _mm512_set1_ps(sc);
    for (int64_t b = 0; b + 8 <= grp_bytes; b += 8) {
        const __m128i bytes = _mm_loadl_epi64((const __m128i *) (wg + b));
        const __m128i lo    = _mm_and_si128(bytes, mask_lo);
        const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
        const __m128i il    = _mm_unpacklo_epi8(lo, hi);
        const __m512i idx   = _mm512_cvtepu8_epi32(il);
        _mm512_store_ps(wbuf + b * 2, _mm512_mul_ps(vsc, _mm512_permutexvar_ps(idx, lut16_v)));
    }
}

template <typename DeqFn, typename WriteRowFn>
static inline void nqf_cpu_run_tiled_rows_simd(
        int64_t               r0,
        int64_t               r1,
        int64_t               n_groups,
        int32_t               group_size,
        const float * const * x_ptrs,
        int32_t               cnt,
        DeqFn &&              deq_grp,
        WriteRowFn &&         write_row) {
    // Use 512-float blocks (2 KiB/row, 8.5 KiB total) when group_size <= 512 with +16-float
    // non-power-of-two stride padding so 4 rows + 6 tokens stay in 32 KiB L1D without 4 KiB set aliasing.
    const int64_t blk_cap   = (group_size <= 512) ? 512 : 1024;
    const int64_t g_per_blk = MAX((int64_t) 1, (int64_t) (blk_cap / group_size));
    alignas(64) float wbuf[4][1024 + 16];
    float acc[4][NQF_CPU_MAX_BATCH];

    int64_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        for (int ri = 0; ri < 4; ++ri) {
            memset(acc[ri], 0, (size_t) cnt * sizeof(float));
        }
        for (int64_t g0 = 0; g0 < n_groups; g0 += g_per_blk) {
            const int64_t g1    = MIN(g0 + g_per_blk, n_groups);
            const int32_t k_len = (int32_t) ((g1 - g0) * (int64_t) group_size);
            for (int ri = 0; ri < 4; ++ri) {
                for (int64_t g = g0; g < g1; ++g) {
                    deq_grp(r + ri, g, wbuf[ri] + (g - g0) * (int64_t) group_size);
                }
            }
            const int64_t off = g0 * (int64_t) group_size;
            int32_t j = 0;
            for (; j + 6 <= cnt; j += 6) {
                __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps();
                __m512 c03 = _mm512_setzero_ps(), c04 = _mm512_setzero_ps(), c05 = _mm512_setzero_ps();
                __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps();
                __m512 c13 = _mm512_setzero_ps(), c14 = _mm512_setzero_ps(), c15 = _mm512_setzero_ps();
                __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps();
                __m512 c23 = _mm512_setzero_ps(), c24 = _mm512_setzero_ps(), c25 = _mm512_setzero_ps();
                __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps();
                __m512 c33 = _mm512_setzero_ps(), c34 = _mm512_setzero_ps(), c35 = _mm512_setzero_ps();
                const float * x0 = x_ptrs[j + 0] + off;
                const float * x1 = x_ptrs[j + 1] + off;
                const float * x2 = x_ptrs[j + 2] + off;
                const float * x3 = x_ptrs[j + 3] + off;
                const float * x4 = x_ptrs[j + 4] + off;
                const float * x5 = x_ptrs[j + 5] + off;
                for (int32_t k = 0; k < k_len; k += 16) {
                    const __m512 w0 = _mm512_load_ps(wbuf[0] + k);
                    const __m512 w1 = _mm512_load_ps(wbuf[1] + k);
                    const __m512 w2 = _mm512_load_ps(wbuf[2] + k);
                    const __m512 w3 = _mm512_load_ps(wbuf[3] + k);
                    __m512 vx;
                    vx = _mm512_loadu_ps(x0 + k); c00 = _mm512_fmadd_ps(w0, vx, c00); c10 = _mm512_fmadd_ps(w1, vx, c10); c20 = _mm512_fmadd_ps(w2, vx, c20); c30 = _mm512_fmadd_ps(w3, vx, c30);
                    vx = _mm512_loadu_ps(x1 + k); c01 = _mm512_fmadd_ps(w0, vx, c01); c11 = _mm512_fmadd_ps(w1, vx, c11); c21 = _mm512_fmadd_ps(w2, vx, c21); c31 = _mm512_fmadd_ps(w3, vx, c31);
                    vx = _mm512_loadu_ps(x2 + k); c02 = _mm512_fmadd_ps(w0, vx, c02); c12 = _mm512_fmadd_ps(w1, vx, c12); c22 = _mm512_fmadd_ps(w2, vx, c22); c32 = _mm512_fmadd_ps(w3, vx, c32);
                    vx = _mm512_loadu_ps(x3 + k); c03 = _mm512_fmadd_ps(w0, vx, c03); c13 = _mm512_fmadd_ps(w1, vx, c13); c23 = _mm512_fmadd_ps(w2, vx, c23); c33 = _mm512_fmadd_ps(w3, vx, c33);
                    vx = _mm512_loadu_ps(x4 + k); c04 = _mm512_fmadd_ps(w0, vx, c04); c14 = _mm512_fmadd_ps(w1, vx, c14); c24 = _mm512_fmadd_ps(w2, vx, c24); c34 = _mm512_fmadd_ps(w3, vx, c34);
                    vx = _mm512_loadu_ps(x5 + k); c05 = _mm512_fmadd_ps(w0, vx, c05); c15 = _mm512_fmadd_ps(w1, vx, c15); c25 = _mm512_fmadd_ps(w2, vx, c25); c35 = _mm512_fmadd_ps(w3, vx, c35);
                }
                acc[0][j + 0] += _mm512_reduce_add_ps(c00); acc[0][j + 1] += _mm512_reduce_add_ps(c01); acc[0][j + 2] += _mm512_reduce_add_ps(c02);
                acc[0][j + 3] += _mm512_reduce_add_ps(c03); acc[0][j + 4] += _mm512_reduce_add_ps(c04); acc[0][j + 5] += _mm512_reduce_add_ps(c05);
                acc[1][j + 0] += _mm512_reduce_add_ps(c10); acc[1][j + 1] += _mm512_reduce_add_ps(c11); acc[1][j + 2] += _mm512_reduce_add_ps(c12);
                acc[1][j + 3] += _mm512_reduce_add_ps(c13); acc[1][j + 4] += _mm512_reduce_add_ps(c14); acc[1][j + 5] += _mm512_reduce_add_ps(c15);
                acc[2][j + 0] += _mm512_reduce_add_ps(c20); acc[2][j + 1] += _mm512_reduce_add_ps(c21); acc[2][j + 2] += _mm512_reduce_add_ps(c22);
                acc[2][j + 3] += _mm512_reduce_add_ps(c23); acc[2][j + 4] += _mm512_reduce_add_ps(c24); acc[2][j + 5] += _mm512_reduce_add_ps(c25);
                acc[3][j + 0] += _mm512_reduce_add_ps(c30); acc[3][j + 1] += _mm512_reduce_add_ps(c31); acc[3][j + 2] += _mm512_reduce_add_ps(c32);
                acc[3][j + 3] += _mm512_reduce_add_ps(c33); acc[3][j + 4] += _mm512_reduce_add_ps(c34); acc[3][j + 5] += _mm512_reduce_add_ps(c35);
            }
            for (; j + 2 <= cnt; j += 2) {
                __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
                __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
                __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
                __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
                const float * x0 = x_ptrs[j + 0] + off;
                const float * x1 = x_ptrs[j + 1] + off;
                for (int32_t k = 0; k < k_len; k += 16) {
                    const __m512 w0 = _mm512_load_ps(wbuf[0] + k);
                    const __m512 w1 = _mm512_load_ps(wbuf[1] + k);
                    const __m512 w2 = _mm512_load_ps(wbuf[2] + k);
                    const __m512 w3 = _mm512_load_ps(wbuf[3] + k);
                    __m512 vx;
                    vx = _mm512_loadu_ps(x0 + k); c00 = _mm512_fmadd_ps(w0, vx, c00); c10 = _mm512_fmadd_ps(w1, vx, c10); c20 = _mm512_fmadd_ps(w2, vx, c20); c30 = _mm512_fmadd_ps(w3, vx, c30);
                    vx = _mm512_loadu_ps(x1 + k); c01 = _mm512_fmadd_ps(w0, vx, c01); c11 = _mm512_fmadd_ps(w1, vx, c11); c21 = _mm512_fmadd_ps(w2, vx, c21); c31 = _mm512_fmadd_ps(w3, vx, c31);
                }
                acc[0][j + 0] += _mm512_reduce_add_ps(c00); acc[0][j + 1] += _mm512_reduce_add_ps(c01);
                acc[1][j + 0] += _mm512_reduce_add_ps(c10); acc[1][j + 1] += _mm512_reduce_add_ps(c11);
                acc[2][j + 0] += _mm512_reduce_add_ps(c20); acc[2][j + 1] += _mm512_reduce_add_ps(c21);
                acc[3][j + 0] += _mm512_reduce_add_ps(c30); acc[3][j + 1] += _mm512_reduce_add_ps(c31);
            }
            for (; j < cnt; ++j) {
                __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
                const float * xj = x_ptrs[j] + off;
                for (int32_t k = 0; k < k_len; k += 16) {
                    const __m512 vx = _mm512_loadu_ps(xj + k);
                    c0 = _mm512_fmadd_ps(_mm512_load_ps(wbuf[0] + k), vx, c0);
                    c1 = _mm512_fmadd_ps(_mm512_load_ps(wbuf[1] + k), vx, c1);
                    c2 = _mm512_fmadd_ps(_mm512_load_ps(wbuf[2] + k), vx, c2);
                    c3 = _mm512_fmadd_ps(_mm512_load_ps(wbuf[3] + k), vx, c3);
                }
                acc[0][j] += _mm512_reduce_add_ps(c0);
                acc[1][j] += _mm512_reduce_add_ps(c1);
                acc[2][j] += _mm512_reduce_add_ps(c2);
                acc[3][j] += _mm512_reduce_add_ps(c3);
            }
        }
        for (int ri = 0; ri < 4; ++ri) {
            write_row(r + ri, acc[ri]);
        }
    }
    for (; r < r1; ++r) {
        memset(acc[0], 0, (size_t) cnt * sizeof(float));
        for (int64_t g0 = 0; g0 < n_groups; g0 += g_per_blk) {
            const int64_t g1    = MIN(g0 + g_per_blk, n_groups);
            const int32_t k_len = (int32_t) ((g1 - g0) * (int64_t) group_size);
            for (int64_t g = g0; g < g1; ++g) {
                deq_grp(r, g, wbuf[0] + (g - g0) * (int64_t) group_size);
            }
            const int64_t off = g0 * (int64_t) group_size;
            int32_t j = 0;
            for (; j + 4 <= cnt; j += 4) {
                __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
                const float * x0 = x_ptrs[j + 0] + off, * x1 = x_ptrs[j + 1] + off;
                const float * x2 = x_ptrs[j + 2] + off, * x3 = x_ptrs[j + 3] + off;
                for (int32_t k = 0; k < k_len; k += 16) {
                    const __m512 w0 = _mm512_load_ps(wbuf[0] + k);
                    c0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x0 + k), c0);
                    c1 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x1 + k), c1);
                    c2 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x2 + k), c2);
                    c3 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x3 + k), c3);
                }
                acc[0][j + 0] += _mm512_reduce_add_ps(c0); acc[0][j + 1] += _mm512_reduce_add_ps(c1);
                acc[0][j + 2] += _mm512_reduce_add_ps(c2); acc[0][j + 3] += _mm512_reduce_add_ps(c3);
            }
            for (; j < cnt; ++j) {
                __m512 c0 = _mm512_setzero_ps();
                const float * xj = x_ptrs[j] + off;
                for (int32_t k = 0; k < k_len; k += 16) {
                    c0 = _mm512_fmadd_ps(_mm512_load_ps(wbuf[0] + k), _mm512_loadu_ps(xj + k), c0);
                }
                acc[0][j] += _mm512_reduce_add_ps(c0);
            }
        }
        write_row(r, acc[0]);
    }
}
#else
static inline void nqf_cpu_dequant_flute4_sep_grp_avx2(
        const uint8_t *                    wg,
        float                              sc,
        const nqf_cpu_flute4_pshufb_avx2 & ptbl,
        __m256                             lut_lo,
        __m256                             lut_hi,
        int32_t                            group_size,
        float *                            wbuf) {
    const int64_t grp_bytes = group_size / 2;
    const __m128i mask_lo   = _mm_set1_epi8(0x0F);
    const __m256  vsc       = _mm256_set1_ps(sc);
    int64_t b = 0;
    for (; b + 16 <= grp_bytes; b += 16) {
        const __m128i raw = _mm_loadu_si128((const __m128i *) (wg + b));
        const __m128i lo  = _mm_and_si128(raw, mask_lo);
        const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m256i il  = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
            _mm_unpackhi_epi8(lo, hi), 1);
        __m256 w0, w1, w2, w3;
        nqf_cpu_flute4_pshufb32_avx2(il, ptbl, w0, w1, w2, w3);
        _mm256_store_ps(wbuf + b * 2 +  0, _mm256_mul_ps(vsc, w0));
        _mm256_store_ps(wbuf + b * 2 +  8, _mm256_mul_ps(vsc, w1));
        _mm256_store_ps(wbuf + b * 2 + 16, _mm256_mul_ps(vsc, w2));
        _mm256_store_ps(wbuf + b * 2 + 24, _mm256_mul_ps(vsc, w3));
    }
    for (; b + 8 <= grp_bytes; b += 8) {
        const __m128i bytes = _mm_loadl_epi64((const __m128i *) (wg + b));
        const __m128i lo    = _mm_and_si128(bytes, mask_lo);
        const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
        const __m128i il    = _mm_unpacklo_epi8(lo, hi);
        const __m256  w0    = nqf_cpu_flute4_lut_avx2(_mm256_cvtepu8_epi32(il), lut_lo, lut_hi);
        const __m256  w1    = nqf_cpu_flute4_lut_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(il, 8)), lut_lo, lut_hi);
        _mm256_store_ps(wbuf + b * 2,     _mm256_mul_ps(vsc, w0));
        _mm256_store_ps(wbuf + b * 2 + 8, _mm256_mul_ps(vsc, w1));
    }
}

template <typename DeqFn, typename WriteRowFn>
static inline void nqf_cpu_run_tiled_rows_simd(
        int64_t               r0,
        int64_t               r1,
        int64_t               n_groups,
        int32_t               group_size,
        const float * const * x_ptrs,
        int32_t               cnt,
        DeqFn &&              deq_grp,
        WriteRowFn &&         write_row) {
    const int64_t blk_cap   = (group_size <= 512) ? 512 : 1024;
    const int64_t g_per_blk = MAX((int64_t) 1, (int64_t) (blk_cap / group_size));
    alignas(64) float wbuf[3][1024 + 16];
    float acc[3][NQF_CPU_MAX_BATCH];

    int64_t r = r0;
    for (; r + 3 <= r1; r += 3) {
        for (int ri = 0; ri < 3; ++ri) {
            memset(acc[ri], 0, (size_t) cnt * sizeof(float));
        }
        for (int64_t g0 = 0; g0 < n_groups; g0 += g_per_blk) {
            const int64_t g1    = MIN(g0 + g_per_blk, n_groups);
            const int32_t k_len = (int32_t) ((g1 - g0) * (int64_t) group_size);
            for (int ri = 0; ri < 3; ++ri) {
                for (int64_t g = g0; g < g1; ++g) {
                    deq_grp(r + ri, g, wbuf[ri] + (g - g0) * (int64_t) group_size);
                }
            }
            const int64_t off = g0 * (int64_t) group_size;
            int32_t j = 0;
            for (; j + 4 <= cnt; j += 4) {
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
                const float * x0 = x_ptrs[j + 0] + off;
                const float * x1 = x_ptrs[j + 1] + off;
                const float * x2 = x_ptrs[j + 2] + off;
                const float * x3 = x_ptrs[j + 3] + off;
                for (int32_t k = 0; k < k_len; k += 8) {
                    const __m256 w0 = _mm256_load_ps(wbuf[0] + k);
                    const __m256 w1 = _mm256_load_ps(wbuf[1] + k);
                    const __m256 w2 = _mm256_load_ps(wbuf[2] + k);
                    __m256 vx;
                    vx = _mm256_loadu_ps(x0 + k); c00 = _mm256_fmadd_ps(w0, vx, c00); c10 = _mm256_fmadd_ps(w1, vx, c10); c20 = _mm256_fmadd_ps(w2, vx, c20);
                    vx = _mm256_loadu_ps(x1 + k); c01 = _mm256_fmadd_ps(w0, vx, c01); c11 = _mm256_fmadd_ps(w1, vx, c11); c21 = _mm256_fmadd_ps(w2, vx, c21);
                    vx = _mm256_loadu_ps(x2 + k); c02 = _mm256_fmadd_ps(w0, vx, c02); c12 = _mm256_fmadd_ps(w1, vx, c12); c22 = _mm256_fmadd_ps(w2, vx, c22);
                    vx = _mm256_loadu_ps(x3 + k); c03 = _mm256_fmadd_ps(w0, vx, c03); c13 = _mm256_fmadd_ps(w1, vx, c13); c23 = _mm256_fmadd_ps(w2, vx, c23);
                }
                acc[0][j + 0] += nqf_cpu_hsum256_ps(c00); acc[0][j + 1] += nqf_cpu_hsum256_ps(c01); acc[0][j + 2] += nqf_cpu_hsum256_ps(c02); acc[0][j + 3] += nqf_cpu_hsum256_ps(c03);
                acc[1][j + 0] += nqf_cpu_hsum256_ps(c10); acc[1][j + 1] += nqf_cpu_hsum256_ps(c11); acc[1][j + 2] += nqf_cpu_hsum256_ps(c12); acc[1][j + 3] += nqf_cpu_hsum256_ps(c13);
                acc[2][j + 0] += nqf_cpu_hsum256_ps(c20); acc[2][j + 1] += nqf_cpu_hsum256_ps(c21); acc[2][j + 2] += nqf_cpu_hsum256_ps(c22); acc[2][j + 3] += nqf_cpu_hsum256_ps(c23);
            }
            for (; j + 2 <= cnt; j += 2) {
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                const float * x0 = x_ptrs[j + 0] + off;
                const float * x1 = x_ptrs[j + 1] + off;
                for (int32_t k = 0; k < k_len; k += 8) {
                    const __m256 w0 = _mm256_load_ps(wbuf[0] + k);
                    const __m256 w1 = _mm256_load_ps(wbuf[1] + k);
                    const __m256 w2 = _mm256_load_ps(wbuf[2] + k);
                    __m256 vx;
                    vx = _mm256_loadu_ps(x0 + k); c00 = _mm256_fmadd_ps(w0, vx, c00); c10 = _mm256_fmadd_ps(w1, vx, c10); c20 = _mm256_fmadd_ps(w2, vx, c20);
                    vx = _mm256_loadu_ps(x1 + k); c01 = _mm256_fmadd_ps(w0, vx, c01); c11 = _mm256_fmadd_ps(w1, vx, c11); c21 = _mm256_fmadd_ps(w2, vx, c21);
                }
                acc[0][j + 0] += nqf_cpu_hsum256_ps(c00); acc[0][j + 1] += nqf_cpu_hsum256_ps(c01);
                acc[1][j + 0] += nqf_cpu_hsum256_ps(c10); acc[1][j + 1] += nqf_cpu_hsum256_ps(c11);
                acc[2][j + 0] += nqf_cpu_hsum256_ps(c20); acc[2][j + 1] += nqf_cpu_hsum256_ps(c21);
            }
            for (; j < cnt; ++j) {
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps();
                const float * xj = x_ptrs[j] + off;
                for (int32_t k = 0; k < k_len; k += 8) {
                    const __m256 vx = _mm256_loadu_ps(xj + k);
                    c0 = _mm256_fmadd_ps(_mm256_load_ps(wbuf[0] + k), vx, c0);
                    c1 = _mm256_fmadd_ps(_mm256_load_ps(wbuf[1] + k), vx, c1);
                    c2 = _mm256_fmadd_ps(_mm256_load_ps(wbuf[2] + k), vx, c2);
                }
                acc[0][j] += nqf_cpu_hsum256_ps(c0);
                acc[1][j] += nqf_cpu_hsum256_ps(c1);
                acc[2][j] += nqf_cpu_hsum256_ps(c2);
            }
        }
        for (int ri = 0; ri < 3; ++ri) {
            write_row(r + ri, acc[ri]);
        }
    }
    for (; r < r1; ++r) {
        memset(acc[0], 0, (size_t) cnt * sizeof(float));
        for (int64_t g0 = 0; g0 < n_groups; g0 += g_per_blk) {
            const int64_t g1    = MIN(g0 + g_per_blk, n_groups);
            const int32_t k_len = (int32_t) ((g1 - g0) * (int64_t) group_size);
            for (int64_t g = g0; g < g1; ++g) {
                deq_grp(r, g, wbuf[0] + (g - g0) * (int64_t) group_size);
            }
            const int64_t off = g0 * (int64_t) group_size;
            int32_t j = 0;
            for (; j + 4 <= cnt; j += 4) {
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                const float * x0 = x_ptrs[j + 0] + off, * x1 = x_ptrs[j + 1] + off;
                const float * x2 = x_ptrs[j + 2] + off, * x3 = x_ptrs[j + 3] + off;
                for (int32_t k = 0; k < k_len; k += 8) {
                    const __m256 w0 = _mm256_load_ps(wbuf[0] + k);
                    c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + k), c0);
                    c1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + k), c1);
                    c2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + k), c2);
                    c3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + k), c3);
                }
                acc[0][j + 0] += nqf_cpu_hsum256_ps(c0); acc[0][j + 1] += nqf_cpu_hsum256_ps(c1);
                acc[0][j + 2] += nqf_cpu_hsum256_ps(c2); acc[0][j + 3] += nqf_cpu_hsum256_ps(c3);
            }
            for (; j < cnt; ++j) {
                __m256 c0 = _mm256_setzero_ps();
                const float * xj = x_ptrs[j] + off;
                for (int32_t k = 0; k < k_len; k += 8) {
                    c0 = _mm256_fmadd_ps(_mm256_load_ps(wbuf[0] + k), _mm256_loadu_ps(xj + k), c0);
                }
                acc[0][j] += nqf_cpu_hsum256_ps(c0);
            }
        }
        write_row(r, acc[0]);
    }
}
#endif // __AVX512F__
#endif // __AVX2__ && __FMA__

static inline float nqf_cpu_dot_f16_f32(const ggml_fp16_t * a, const float * b, int64_t n) {
    int64_t k = 0;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; k + 32 <= n; k += 32) {
        const __m512 a0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (a + k)));
        const __m512 a1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (a + k + 16)));
        acc0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(b + k),      acc0);
        acc1 = _mm512_fmadd_ps(a1, _mm512_loadu_ps(b + k + 16), acc1);
    }
    for (; k + 16 <= n; k += 16) {
        const __m512 a0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (a + k)));
        acc0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(b + k), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps();
    for (; k + 8 <= n; k += 8) {
        const __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (a + k)));
        acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b + k), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float sum = _mm_cvtss_f32(s1);
#else
    float sum = 0.0f;
#endif
    for (; k < n; ++k) {
        sum += GGML_CPU_FP16_TO_FP32(a[k]) * b[k];
    }
    return sum;
}

static inline void nqf_cpu_svdquant_proj_l2_vec_f32(
        const float *       x_col,
        const char *        l2_base,
        size_t              l2_nb1,
        int64_t             d_in,
        int32_t             rank,
        float *             z_out) {
    for (int32_t j = 0; j < rank; ++j) {
        const ggml_fp16_t * l2_row = (const ggml_fp16_t *) (l2_base + (size_t) j * l2_nb1);
        z_out[j] = nqf_cpu_dot_f16_f32(l2_row, x_col, d_in);
    }
}

static inline float nqf_cpu_svdquant_epilogue_l1_f32(
        const float *       z_vec,
        const ggml_fp16_t * l1_row,
        int32_t             rank) {
    return nqf_cpu_dot_f16_f32(l1_row, z_vec, rank);
}

static inline void nqf_cpu_svdquant_proj_l2_vec(
        const float *       x_col,
        const char *        l2_base,
        size_t              l2_nb1,
        int64_t             d_in,
        int32_t             rank,
        double *            z_out) {
    for (int32_t j = 0; j < rank; ++j) {
        const ggml_fp16_t * l2_row = (const ggml_fp16_t *) (l2_base + (size_t) j * l2_nb1);
        double acc = 0.0;
        for (int64_t k = 0; k < d_in; ++k) {
            acc += (double) x_col[k] * (double) GGML_CPU_FP16_TO_FP32(l2_row[k]);
        }
        z_out[j] = acc;
    }
}

static inline double nqf_cpu_svdquant_epilogue_l1(
        const double *      z_vec,
        const ggml_fp16_t * l1_row,
        int32_t             rank) {
    double acc = 0.0;
    for (int32_t j = 0; j < rank; ++j) {
        acc += z_vec[j] * (double) GGML_CPU_FP16_TO_FP32(l1_row[j]);
    }
    return acc;
}

struct nqf_cpu_expert_batch {
    int32_t expert;
    int32_t count;
    int64_t pairs[NQF_CPU_MAX_BATCH];
};

static inline void nqf_cpu_build_expert_batches(
        const ggml_tensor * ids,
        int64_t             n_used,
        int64_t             n_tok,
        int64_t             n_expert,
        std::vector<nqf_cpu_expert_batch> & batches,
        std::vector<int64_t> & skipped_pairs) {
    const int64_t n_pairs = n_used * n_tok;
    int32_t counts_stack[256];
    int32_t offsets_stack[256];
    std::vector<int32_t> counts_vec;
    std::vector<int32_t> offsets_vec;
    int32_t * counts  = (n_expert <= 256) ? counts_stack  : (counts_vec.resize((size_t) n_expert),  counts_vec.data());
    int32_t * offsets = (n_expert <= 256) ? offsets_stack : (offsets_vec.resize((size_t) n_expert), offsets_vec.data());
    memset(counts, 0, (size_t) n_expert * sizeof(int32_t));

    int64_t active_total = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
            if (e < 0 || e >= n_expert) {
                skipped_pairs.push_back(t * n_used + s);
                continue;
            }
            counts[e]++;
            active_total++;
        }
    }

    int32_t run = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        offsets[e] = run;
        run += counts[e];
    }

    int64_t grouped_stack[512];
    std::vector<int64_t> grouped_vec;
    int64_t * grouped = (active_total <= 512) ? grouped_stack : (grouped_vec.resize((size_t) active_total), grouped_vec.data());
    int32_t cursor_stack[256];
    std::vector<int32_t> cursor_vec;
    int32_t * cursor = (n_expert <= 256) ? cursor_stack : (cursor_vec.resize((size_t) n_expert), cursor_vec.data());
    memcpy(cursor, offsets, (size_t) n_expert * sizeof(int32_t));

    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
            if (e >= 0 && e < n_expert) {
                grouped[cursor[e]++] = t * n_used + s;
            }
        }
    }

    batches.reserve((size_t) (active_total / 4 + n_expert));
    for (int64_t e = 0; e < n_expert; ++e) {
        const int32_t c = counts[e];
        if (c == 0) {
            continue;
        }
        const int64_t * gp = grouped + offsets[e];
        for (int32_t off = 0; off < c; off += NQF_CPU_MAX_BATCH) {
            nqf_cpu_expert_batch b{};
            b.expert = (int32_t) e;
            b.count  = (c - off >= NQF_CPU_MAX_BATCH) ? NQF_CPU_MAX_BATCH : (c - off);
            for (int32_t j = 0; j < b.count; ++j) {
                b.pairs[j] = gp[off + j];
            }
            batches.push_back(b);
        }
    }
    GGML_UNUSED(n_pairs);
}

} // namespace

void ggml_compute_forward_nestquant_e8_mul_mat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * codes  = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * l1     = dst->src[3];
    const ggml_tensor * l2     = dst->src[4];

    int32_t op_p[4] = { 0, 0, 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t q            = op_p[0];
    const int32_t group_size   = op_p[1];
    const int32_t rank         = op_p[2];
    const int32_t hadamard_dim = op_p[3];

    const int64_t d_in  = x->ne[0];
    const int64_t d_out = dst->ne[0];
    const int64_t n_tok = dst->ne[1];
    GGML_ASSERT(q == 2 || q == 3 || q == 4);
    GGML_ASSERT(group_size > 0 && (group_size % 8) == 0 && d_in > 0 && (d_in % group_size) == 0 && d_out > 0);
    GGML_ASSERT(rank >= 0 && (hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float) && dst->ne[2] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16) && codes->ne[0] == d_in / 8 && codes->ne[1] == d_out && ggml_is_contiguous_rows(codes));
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] == n_tok && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    if (rank > 0) {
        GGML_ASSERT(l1 && l2 && l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] == rank && l1->ne[1] == d_out && ggml_is_contiguous_rows(l1));
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && ggml_is_contiguous_rows(l2));
    } else {
        GGML_ASSERT(l1 == nullptr && l2 == nullptr);
    }

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (d_out + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, d_out);
    if (ir0 >= ir1 || n_tok <= 0) {
        return;
    }

    std::vector<double> z_mat;
    if (rank > 0) {
        z_mat.resize((size_t) n_tok * (size_t) rank);
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
            nqf_cpu_svdquant_proj_l2_vec(x_col, (const char *) l2->data, l2->nb[1], d_in, rank,
                                         z_mat.data() + (size_t) t * (size_t) rank);
        }
    }

    for (int64_t r = ir0; r < ir1; ++r) {
        const void *        c_row  = (const void *)        ((const char *) codes->data  + (size_t) r * codes->nb[1]);
        const ggml_fp16_t * s_row  = (const ggml_fp16_t *) ((const char *) scales->data + (size_t) r * scales->nb[1]);
        const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) ((const char *) l1->data + (size_t) r * l1->nb[1]) : nullptr;
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
            double acc = nqf_cpu_e8_dot_row(c_row, s_row, x_col, d_in, q, group_size);
            if (rank > 0) {
                acc += nqf_cpu_svdquant_epilogue_l1(z_mat.data() + (size_t) t * (size_t) rank, l1_row, rank);
            }
            ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = (float) acc;
        }
    }
}

void ggml_compute_forward_nestquant_e8_mul_mat_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * codes  = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * ids    = dst->src[3];
    const ggml_tensor * l1     = dst->src[4];
    const ggml_tensor * l2     = dst->src[5];

    int32_t op_p[4] = { 0, 0, 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t q            = op_p[0];
    const int32_t group_size   = op_p[1];
    const int32_t rank         = op_p[2];
    const int32_t hadamard_dim = op_p[3];

    const int64_t d_in     = x->ne[0];
    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_expert = codes->ne[2];
    const int64_t n_x      = x->ne[1];
    GGML_ASSERT(q == 2 || q == 3 || q == 4);
    GGML_ASSERT(group_size > 0 && (group_size % 8) == 0 && d_in > 0 && (d_in % group_size) == 0 && d_out > 0 && n_expert > 0 && n_x > 0);
    GGML_ASSERT(rank >= 0 && (hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float) && dst->ne[3] == 1);
    GGML_ASSERT(codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16) && codes->ne[0] == d_in / 8 && codes->ne[1] == d_out && ggml_is_contiguous_rows(codes));
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && scales->ne[2] == n_expert && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[2] == n_tok && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == n_used && ids->ne[1] == n_tok && ids->ne[0] % n_x == 0);
    if (rank > 0) {
        GGML_ASSERT(l1 && l2 && l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] == rank && l1->ne[1] == d_out && l1->ne[2] == n_expert && ggml_is_contiguous_rows(l1));
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && l2->ne[2] == n_expert && ggml_is_contiguous_rows(l2));
    } else {
        GGML_ASSERT(l1 == nullptr && l2 == nullptr);
    }

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t total = d_out * n_used * n_tok;
    const int64_t chunk = (total + nth - 1) / nth;
    const int64_t w0    = chunk * ith;
    const int64_t w1    = MIN(w0 + chunk, total);

    std::vector<double> z_pair((size_t) std::max<int32_t>(rank, 0));
    int64_t cached_pair = -1;

    for (int64_t w = w0; w < w1; ++w) {
        const int64_t pair = w / d_out;
        const int64_t r    = w - pair * d_out;
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        const int32_t e    = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
        if (e < 0 || e >= n_expert) {
            ((float *) ((char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]))[r] = 0.0f;
            continue;
        }
        const int64_t ix1  = s % n_x;
        const float * x_col = (const float *) ((const char *) x->data + (size_t) ix1 * x->nb[1] + (size_t) t * x->nb[2]);
        const void *        c_row = (const void *)        ((const char *) codes->data  + (size_t) r * codes->nb[1]  + (size_t) e * codes->nb[2]);
        const ggml_fp16_t * s_row = (const ggml_fp16_t *) ((const char *) scales->data + (size_t) r * scales->nb[1] + (size_t) e * scales->nb[2]);

        double acc = nqf_cpu_e8_dot_row(c_row, s_row, x_col, d_in, q, group_size);
        if (rank > 0) {
            if (cached_pair != pair) {
                const char * l2_e = (const char *) l2->data + (size_t) e * l2->nb[2];
                nqf_cpu_svdquant_proj_l2_vec(x_col, l2_e, l2->nb[1], d_in, rank, z_pair.data());
                cached_pair = pair;
            }
            const ggml_fp16_t * l1_row = (const ggml_fp16_t *) ((const char *) l1->data + (size_t) r * l1->nb[1] + (size_t) e * l1->nb[2]);
            acc += nqf_cpu_svdquant_epilogue_l1(z_pair.data(), l1_row, rank);
        }
        ((float *) ((char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]))[r] = (float) acc;
    }
}

void ggml_compute_forward_flute_lut_mul_mat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * packed  = dst->src[0];
    const ggml_tensor * scales  = dst->src[1];
    const ggml_tensor * vec_lut = dst->src[2];
    const ggml_tensor * x       = dst->src[3];
    const ggml_tensor * l1      = dst->src[4];
    const ggml_tensor * l2      = dst->src[5];

    int32_t op_p[3] = { 0, 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t bits       = op_p[0];
    const int32_t group_size = op_p[1];
    const int32_t rank       = op_p[2];

    const int64_t d_in  = x->ne[0];
    const int64_t d_out = dst->ne[0];
    const int64_t n_tok = dst->ne[1];
    GGML_ASSERT(bits == 2 || bits == 4 || bits == 6 || bits == 8);
    const int64_t k_bytes   = (d_in * bits) / 8;
    const int64_t lut_elems = (bits == 2) ? (256 * 4) : (bits == 4) ? (256 * 2) : (bits == 6) ? 64 : 256;
    GGML_ASSERT(group_size > 0 && (group_size % 4) == 0 && d_in > 0 && (d_in % group_size) == 0 && d_out > 0 && rank >= 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float) && dst->ne[2] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(packed->type == GGML_TYPE_I8 && packed->ne[0] == k_bytes && packed->ne[1] == d_out && ggml_is_contiguous_rows(packed));
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems && ggml_is_contiguous(vec_lut));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] == n_tok && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    if (rank > 0) {
        GGML_ASSERT(l1 && l2 && l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] == rank && l1->ne[1] == d_out && ggml_is_contiguous_rows(l1));
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && ggml_is_contiguous_rows(l2));
    } else {
        GGML_ASSERT(l1 == nullptr && l2 == nullptr);
    }

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (d_out + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, d_out);
    if (ir0 >= ir1 || n_tok <= 0) {
        return;
    }

    const float * lut_ptr = (const float *) vec_lut->data;
#if defined(__AVX512F__)
    float lut16_arr[16];
    const bool use_avx512_sep = (bits == 4 && (group_size % 16) == 0 && nqf_cpu_flute_extract_lut16(lut_ptr, lut16_arr));
    const __m512 lut16_v = use_avx512_sep ? _mm512_loadu_ps(lut16_arr) : _mm512_setzero_ps();
    const bool use_flute6_avx512 = (bits == 6 && (group_size % 16) == 0);
    const __m512 lut6_0 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr +  0) : _mm512_setzero_ps();
    const __m512 lut6_1 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr + 16) : _mm512_setzero_ps();
    const __m512 lut6_2 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr + 32) : _mm512_setzero_ps();
    const __m512 lut6_3 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr + 48) : _mm512_setzero_ps();
#elif defined(__AVX2__) && defined(__FMA__)
    float lut16_arr[16];
    const bool use_avx2_sep = (bits == 4 && (group_size % 16) == 0 && nqf_cpu_flute_extract_lut16(lut_ptr, lut16_arr));
    const __m256 lut_lo_v = use_avx2_sep ? _mm256_loadu_ps(lut16_arr)     : _mm256_setzero_ps();
    const __m256 lut_hi_v = use_avx2_sep ? _mm256_loadu_ps(lut16_arr + 8) : _mm256_setzero_ps();
    const nqf_cpu_flute4_pshufb_avx2 ptbl = use_avx2_sep ? nqf_cpu_flute4_pshufb_build(lut16_arr) : nqf_cpu_flute4_pshufb_avx2{};
    const bool use_flute6_avx2 = (bits == 6 && (group_size % 16) == 0);
#endif
#if defined(__AVX2__) && defined(__FMA__)
    const bool use_flute2_avx2 = (bits == 2 && (group_size % 8) == 0);
    const bool use_flute8_avx2 = (bits == 8 && (group_size % 16) == 0);
#endif

    float z_stack[64 * 8];
    std::vector<float> z_vec;
    float * z_mat = nullptr;
    if (rank > 0) {
        const size_t need = (size_t) n_tok * (size_t) rank;
        if (need <= sizeof(z_stack) / sizeof(z_stack[0])) {
            z_mat = z_stack;
        } else {
            z_vec.resize(need);
            z_mat = z_vec.data();
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
            nqf_cpu_svdquant_proj_l2_vec_f32(x_col, (const char *) l2->data, l2->nb[1], d_in, rank,
                                             z_mat + (size_t) t * (size_t) rank);
        }
    }

    const int64_t n_groups_fl = d_in / group_size;
#if defined(__AVX512F__)
    if ((use_avx512_sep || use_flute6_avx512 || use_flute8_avx2) && n_tok > 8 && group_size <= 1024) {
        const int64_t grp_bytes = ((int64_t) group_size * (int64_t) bits) / 8;
        for (int64_t t0 = 0; t0 < n_tok; t0 += NQF_CPU_MAX_BATCH) {
            const int32_t cnt = (int32_t) MIN((int64_t) NQF_CPU_MAX_BATCH, n_tok - t0);
            const float * xp[NQF_CPU_MAX_BATCH];
            float       * yp[NQF_CPU_MAX_BATCH];
            for (int32_t j = 0; j < cnt; ++j) {
                xp[j] = (const float *) ((const char *) x->data + (size_t) (t0 + j) * x->nb[1]);
                yp[j] = (float *)       ((char *) dst->data     + (size_t) (t0 + j) * dst->nb[1]);
            }
            nqf_cpu_run_tiled_rows_simd(
                ir0, ir1, n_groups_fl, group_size, xp, cnt,
                [&](int64_t r, int64_t g, float * wbuf) {
                    const uint8_t     * w_row = (const uint8_t *)     ((const char *) packed->data + (size_t) r * packed->nb[1]);
                    const ggml_fp16_t * s_row = (const ggml_fp16_t *) ((const char *) scales->data + (size_t) r * scales->nb[1]);
                    const float sc = GGML_CPU_FP16_TO_FP32(s_row[g]);
                    if (use_avx512_sep) {
                        nqf_cpu_dequant_flute4_sep_grp_avx512(w_row + g * grp_bytes, sc, lut16_v, group_size, wbuf);
                    } else if (use_flute6_avx512) {
                        nqf_cpu_dequant_flute6_grp_avx512(w_row + g * grp_bytes, sc, lut6_0, lut6_1, lut6_2, lut6_3, group_size, wbuf);
                    } else {
                        nqf_cpu_dequant_flute8_grp_avx2(w_row + g * grp_bytes, sc, lut_ptr, group_size, wbuf);
                    }
                },
                [&](int64_t r, const float * res) {
                    const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) ((const char *) l1->data + (size_t) r * l1->nb[1]) : nullptr;
                    for (int32_t j = 0; j < cnt; ++j) {
                        float acc = res[j];
                        if (rank > 0) {
                            acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t0 + j) * (size_t) rank, l1_row, rank);
                        }
                        yp[j][r] = acc;
                    }
                });
        }
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if ((use_avx2_sep || use_flute6_avx2 || use_flute8_avx2) && n_tok > 8 && group_size <= 1024) {
        const int64_t grp_bytes = ((int64_t) group_size * (int64_t) bits) / 8;
        for (int64_t t0 = 0; t0 < n_tok; t0 += NQF_CPU_MAX_BATCH) {
            const int32_t cnt = (int32_t) MIN((int64_t) NQF_CPU_MAX_BATCH, n_tok - t0);
            const float * xp[NQF_CPU_MAX_BATCH];
            float       * yp[NQF_CPU_MAX_BATCH];
            for (int32_t j = 0; j < cnt; ++j) {
                xp[j] = (const float *) ((const char *) x->data + (size_t) (t0 + j) * x->nb[1]);
                yp[j] = (float *)       ((char *) dst->data     + (size_t) (t0 + j) * dst->nb[1]);
            }
            nqf_cpu_run_tiled_rows_simd(
                ir0, ir1, n_groups_fl, group_size, xp, cnt,
                [&](int64_t r, int64_t g, float * wbuf) {
                    const uint8_t     * w_row = (const uint8_t *)     ((const char *) packed->data + (size_t) r * packed->nb[1]);
                    const ggml_fp16_t * s_row = (const ggml_fp16_t *) ((const char *) scales->data + (size_t) r * scales->nb[1]);
                    const float sc = GGML_CPU_FP16_TO_FP32(s_row[g]);
                    if (use_avx2_sep) {
                        nqf_cpu_dequant_flute4_sep_grp_avx2(w_row + g * grp_bytes, sc, ptbl, lut_lo_v, lut_hi_v, group_size, wbuf);
                    } else if (use_flute6_avx2) {
                        nqf_cpu_dequant_flute6_grp_avx2(w_row + g * grp_bytes, sc, lut_ptr, group_size, wbuf);
                    } else {
                        nqf_cpu_dequant_flute8_grp_avx2(w_row + g * grp_bytes, sc, lut_ptr, group_size, wbuf);
                    }
                },
                [&](int64_t r, const float * res) {
                    const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) ((const char *) l1->data + (size_t) r * l1->nb[1]) : nullptr;
                    for (int32_t j = 0; j < cnt; ++j) {
                        float acc = res[j];
                        if (rank > 0) {
                            acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t0 + j) * (size_t) rank, l1_row, rank);
                        }
                        yp[j][r] = acc;
                    }
                });
        }
        return;
    }
#endif
    GGML_UNUSED(n_groups_fl);

    for (int64_t r = ir0; r < ir1; ++r) {
        const uint8_t *     w_row  = (const uint8_t *)     ((const char *) packed->data + (size_t) r * packed->nb[1]);
        const ggml_fp16_t * s_row  = (const ggml_fp16_t *) ((const char *) scales->data + (size_t) r * scales->nb[1]);
        const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) ((const char *) l1->data + (size_t) r * l1->nb[1]) : nullptr;
#if defined(__AVX512F__)
        if (use_avx512_sep) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_flute4_sep_dot_row_multi_avx512<8>(w_row, s_row, lut16_v, xp, d_in, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    float acc = res[j];
                    if (rank > 0) {
                        acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t + j) * (size_t) rank, l1_row, rank);
                    }
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = acc;
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                float acc = nqf_cpu_flute4_sep_dot_row_avx512(w_row, s_row, lut16_v, x_col, d_in, group_size);
                if (rank > 0) {
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) t * (size_t) rank, l1_row, rank);
                }
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = acc;
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_sep) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_flute4_sep_dot_row_multi_avx2<8>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, xp, d_in, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    float acc = res[j];
                    if (rank > 0) {
                        acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t + j) * (size_t) rank, l1_row, rank);
                    }
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = acc;
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                float acc = nqf_cpu_flute4_sep_dot_row_avx2(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_col, d_in, group_size);
                if (rank > 0) {
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) t * (size_t) rank, l1_row, rank);
                }
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = acc;
            }
            continue;
        }
#endif
#if defined(__AVX512F__)
        if (use_flute6_avx512) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_flute6_dot_row_multi_avx512<8>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, xp, d_in, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    float acc = res[j];
                    if (rank > 0) {
                        acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t + j) * (size_t) rank, l1_row, rank);
                    }
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = acc;
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                float acc = nqf_cpu_flute6_dot_row_avx512(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_col, d_in, group_size);
                if (rank > 0) {
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) t * (size_t) rank, l1_row, rank);
                }
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = acc;
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_flute6_avx2) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_flute6_dot_row_multi_avx2<8>(w_row, s_row, lut_ptr, xp, d_in, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    float acc = res[j];
                    if (rank > 0) {
                        acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t + j) * (size_t) rank, l1_row, rank);
                    }
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = acc;
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                float acc = nqf_cpu_flute6_dot_row_avx2(w_row, s_row, lut_ptr, x_col, d_in, group_size);
                if (rank > 0) {
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) t * (size_t) rank, l1_row, rank);
                }
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = acc;
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_flute8_avx2) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_flute8_dot_row_multi_avx2<8>(w_row, s_row, lut_ptr, xp, d_in, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    float acc = res[j];
                    if (rank > 0) {
                        acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t + j) * (size_t) rank, l1_row, rank);
                    }
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = acc;
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                float acc = nqf_cpu_flute8_dot_row_avx2(w_row, s_row, lut_ptr, x_col, d_in, group_size);
                if (rank > 0) {
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) t * (size_t) rank, l1_row, rank);
                }
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = acc;
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_flute2_avx2) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_flute2_dot_row_multi_avx2<8>(w_row, s_row, lut_ptr, xp, d_in, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    float acc = res[j];
                    if (rank > 0) {
                        acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) (t + j) * (size_t) rank, l1_row, rank);
                    }
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = acc;
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                float acc = nqf_cpu_flute2_dot_row_avx2(w_row, s_row, lut_ptr, x_col, d_in, group_size);
                if (rank > 0) {
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) t * (size_t) rank, l1_row, rank);
                }
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = acc;
            }
            continue;
        }
#endif
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
            double acc = nqf_cpu_flute_dot_row(w_row, s_row, lut_ptr, x_col, d_in, bits, group_size);
            if (rank > 0) {
                acc += (double) nqf_cpu_svdquant_epilogue_l1_f32(z_mat + (size_t) t * (size_t) rank, l1_row, rank);
            }
            ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = (float) acc;
        }
    }
}

void ggml_compute_forward_flute_lut_mul_mat_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * packed  = dst->src[0];
    const ggml_tensor * scales  = dst->src[1];
    const ggml_tensor * vec_lut = dst->src[2];
    const ggml_tensor * x       = dst->src[3];
    const ggml_tensor * ids     = dst->src[4];
    const ggml_tensor * l1      = dst->src[5];
    const ggml_tensor * l2      = dst->src[6];

    int32_t op_p[3] = { 0, 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t bits       = op_p[0];
    const int32_t group_size = op_p[1];
    const int32_t rank       = op_p[2];

    const int64_t d_in     = x->ne[0];
    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_expert = packed->ne[2];
    const int64_t n_x      = x->ne[1];
    GGML_ASSERT(bits == 2 || bits == 4 || bits == 6 || bits == 8);
    const int64_t k_bytes   = (d_in * bits) / 8;
    const int64_t lut_elems = (bits == 2) ? (256 * 4) : (bits == 4) ? (256 * 2) : (bits == 6) ? 64 : 256;
    GGML_ASSERT(group_size > 0 && (group_size % 4) == 0 && d_in > 0 && (d_in % group_size) == 0 && d_out > 0 && n_expert > 0 && n_x > 0 && rank >= 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float) && dst->ne[3] == 1);
    GGML_ASSERT(packed->type == GGML_TYPE_I8 && packed->ne[0] == k_bytes && packed->ne[1] == d_out && ggml_is_contiguous_rows(packed));
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && scales->ne[2] == n_expert && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems && ggml_is_contiguous(vec_lut));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[2] == n_tok && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == n_used && ids->ne[1] == n_tok && ids->ne[0] % n_x == 0);
    if (rank > 0) {
        GGML_ASSERT(l1 && l2 && l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] == rank && l1->ne[1] == d_out && l1->ne[2] == n_expert && ggml_is_contiguous_rows(l1));
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && l2->ne[2] == n_expert && ggml_is_contiguous_rows(l2));
    } else {
        GGML_ASSERT(l1 == nullptr && l2 == nullptr);
    }

    const float * lut_ptr = (const float *) vec_lut->data;
#if defined(__AVX512F__)
    float lut16_arr[16];
    const bool use_avx512_sep = (bits == 4 && (group_size % 16) == 0 && nqf_cpu_flute_extract_lut16(lut_ptr, lut16_arr));
    const __m512 lut16_v = use_avx512_sep ? _mm512_loadu_ps(lut16_arr) : _mm512_setzero_ps();
    const bool use_flute6_avx512 = (bits == 6 && (group_size % 16) == 0);
    const __m512 lut6_0 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr +  0) : _mm512_setzero_ps();
    const __m512 lut6_1 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr + 16) : _mm512_setzero_ps();
    const __m512 lut6_2 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr + 32) : _mm512_setzero_ps();
    const __m512 lut6_3 = use_flute6_avx512 ? _mm512_loadu_ps(lut_ptr + 48) : _mm512_setzero_ps();
#elif defined(__AVX2__) && defined(__FMA__)
    float lut16_arr[16];
    const bool use_avx2_sep = (bits == 4 && (group_size % 16) == 0 && nqf_cpu_flute_extract_lut16(lut_ptr, lut16_arr));
    const __m256 lut_lo_v = use_avx2_sep ? _mm256_loadu_ps(lut16_arr)     : _mm256_setzero_ps();
    const __m256 lut_hi_v = use_avx2_sep ? _mm256_loadu_ps(lut16_arr + 8) : _mm256_setzero_ps();
    const nqf_cpu_flute4_pshufb_avx2 ptbl = use_avx2_sep ? nqf_cpu_flute4_pshufb_build(lut16_arr) : nqf_cpu_flute4_pshufb_avx2{};
    const bool use_flute6_avx2 = (bits == 6 && (group_size % 16) == 0);
#endif
#if defined(__AVX2__) && defined(__FMA__)
    const bool use_flute2_avx2 = (bits == 2 && (group_size % 8) == 0);
    const bool use_flute8_avx2 = (bits == 8 && (group_size % 16) == 0);
#endif

    const int ith = params->ith;
    const int nth = params->nth;

    // Fast path for single-token top-1 decode (zero heap alloc, zero div/mod, single L2 proj)
    if (n_used == 1 && n_tok == 1) {
        const int64_t dr = (d_out + nth - 1) / nth;
        const int64_t r0 = dr * ith;
        const int64_t r1 = MIN(r0 + dr, d_out);
        if (r0 >= r1) {
            return;
        }
        const int32_t e = *(const int32_t *) ids->data;
        float * y_col = (float *) dst->data;
        if (e < 0 || e >= n_expert) {
            memset(y_col + r0, 0, (size_t) (r1 - r0) * sizeof(float));
            return;
        }
        const float * x_col = (const float *) x->data;
        const char  * p_e   = (const char *) packed->data + (size_t) e * packed->nb[2];
        const char  * s_e   = (const char *) scales->data + (size_t) e * scales->nb[2];
        const char  * l1_e  = (rank > 0) ? ((const char *) l1->data + (size_t) e * l1->nb[2]) : nullptr;

        float z_stack[64];
        std::vector<float> z_vec;
        float * z_ptr = nullptr;
        if (rank > 0) {
            z_ptr = (rank <= 64) ? z_stack : (z_vec.resize((size_t) rank), z_vec.data());
            const char * l2_e = (const char *) l2->data + (size_t) e * l2->nb[2];
            nqf_cpu_svdquant_proj_l2_vec_f32(x_col, l2_e, l2->nb[1], d_in, rank, z_ptr);
        }

#if defined(__AVX512F__)
        if (use_avx512_sep) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                float acc = nqf_cpu_flute4_sep_dot_row_avx512(w_row, s_row, lut16_v, x_col, d_in, group_size);
                if (rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, rank);
                }
                y_col[r] = acc;
            }
            return;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_sep) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                float acc = nqf_cpu_flute4_sep_dot_row_avx2(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_col, d_in, group_size);
                if (rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, rank);
                }
                y_col[r] = acc;
            }
            return;
        }
#endif
#if defined(__AVX512F__)
        if (use_flute6_avx512) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                float acc = nqf_cpu_flute6_dot_row_avx512(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_col, d_in, group_size);
                if (rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, rank);
                }
                y_col[r] = acc;
            }
            return;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_flute6_avx2) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                float acc = nqf_cpu_flute6_dot_row_avx2(w_row, s_row, lut_ptr, x_col, d_in, group_size);
                if (rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, rank);
                }
                y_col[r] = acc;
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_flute8_avx2) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                float acc = nqf_cpu_flute8_dot_row_avx2(w_row, s_row, lut_ptr, x_col, d_in, group_size);
                if (rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, rank);
                }
                y_col[r] = acc;
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_flute2_avx2) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                float acc = nqf_cpu_flute2_dot_row_avx2(w_row, s_row, lut_ptr, x_col, d_in, group_size);
                if (rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, rank);
                }
                y_col[r] = acc;
            }
            return;
        }
#endif
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
            const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
            double acc = nqf_cpu_flute_dot_row(w_row, s_row, lut_ptr, x_col, d_in, bits, group_size);
            if (rank > 0) {
                const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                acc += (double) nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, rank);
            }
            y_col[r] = (float) acc;
        }
        return;
    }

    // Batched / multi-expert path: group pairs by expert into tiles of up to 8 tokens to reuse weights
    std::vector<nqf_cpu_expert_batch> batches;
    std::vector<int64_t> skipped_pairs;
    nqf_cpu_build_expert_batches(ids, n_used, n_tok, n_expert, batches, skipped_pairs);

    for (size_t si = (size_t) ith; si < skipped_pairs.size(); si += (size_t) nth) {
        const int64_t pair = skipped_pairs[si];
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        memset((char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2], 0, (size_t) d_out * sizeof(float));
    }

    const int64_t n_batches = (int64_t) batches.size();
    if (n_batches == 0) {
        return;
    }
    int64_t total_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        total_work += d_out * (int64_t) (4 + batches[(size_t) bi].count);
    }
    const int64_t t0 = (total_work * ith) / nth;
    const int64_t t1 = (total_work * (ith + 1)) / nth;

    float z_stack[64 * NQF_CPU_MAX_BATCH];
    std::vector<float> z_vec;
    float * z_batch = nullptr;
    if (rank > 0) {
        const size_t need = (size_t) NQF_CPU_MAX_BATCH * (size_t) rank;
        z_batch = (need <= sizeof(z_stack) / sizeof(z_stack[0])) ? z_stack : (z_vec.resize(need), z_vec.data());
    }

    int64_t base_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        const auto &  bat  = batches[(size_t) bi];
        const int64_t cost = (int64_t) (4 + bat.count);
        const int64_t b_w  = d_out * cost;
        const int64_t b0   = base_work;
        base_work += b_w;
        if (b0 + b_w <= t0 || b0 >= t1) {
            continue;
        }
        const int64_t r0  = (t0 <= b0) ? 0 : MIN(d_out, (t0 - b0 + cost - 1) / cost);
        const int64_t r1  = (t1 <= b0) ? 0 : MIN(d_out, (t1 - b0 + cost - 1) / cost);
        if (r0 >= r1) {
            continue;
        }
        const int32_t e   = bat.expert;
        const int32_t cnt = bat.count;

        const float * x_ptrs[NQF_CPU_MAX_BATCH];
        float       * y_ptrs[NQF_CPU_MAX_BATCH];
        for (int32_t j = 0; j < cnt; ++j) {
            const int64_t pair = bat.pairs[j];
            const int64_t s    = pair % n_used;
            const int64_t t    = pair / n_used;
            const int64_t ix1  = s % n_x;
            x_ptrs[j] = (const float *) ((const char *) x->data + (size_t) ix1 * x->nb[1] + (size_t) t * x->nb[2]);
            y_ptrs[j] = (float *)       ((char *) dst->data     + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]);
        }
        if (rank > 0) {
            const char * l2_e = (const char *) l2->data + (size_t) e * l2->nb[2];
            for (int32_t j = 0; j < cnt; ++j) {
                nqf_cpu_svdquant_proj_l2_vec_f32(x_ptrs[j], l2_e, l2->nb[1], d_in, rank, z_batch + (size_t) j * (size_t) rank);
            }
        }

        const char * p_e  = (const char *) packed->data + (size_t) e * packed->nb[2];
        const char * s_e  = (const char *) scales->data + (size_t) e * scales->nb[2];
        const char * l1_e = (rank > 0) ? ((const char *) l1->data + (size_t) e * l1->nb[2]) : nullptr;

#if defined(__AVX512F__)
        if (use_avx512_sep) {
            if (cnt > 8 && group_size <= 1024) {
                const int64_t n_groups_fl = d_in / group_size;
                const int64_t grp_bytes   = group_size / 2;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, group_size, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                        nqf_cpu_dequant_flute4_sep_grp_avx512(w_row + g * grp_bytes, GGML_CPU_FP16_TO_FP32(s_row[g]), lut16_v, group_size, wbuf);
                    },
                    [&](int64_t r, const float * res) {
                        if (rank > 0) {
                            const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) j * (size_t) rank, l1_row, rank);
                            }
                        } else {
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j];
                            }
                        }
                    });
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]) : nullptr;
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_flute4_sep_dot_row_avx512(w_row, s_row, lut16_v, x_ptrs[j0], d_in, group_size); break;
                        case 2: nqf_cpu_flute4_sep_dot_row_multi_avx512<2>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 3: nqf_cpu_flute4_sep_dot_row_multi_avx512<3>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 4: nqf_cpu_flute4_sep_dot_row_multi_avx512<4>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 5: nqf_cpu_flute4_sep_dot_row_multi_avx512<5>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 6: nqf_cpu_flute4_sep_dot_row_multi_avx512<6>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 7: nqf_cpu_flute4_sep_dot_row_multi_avx512<7>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, group_size, res); break;
                        default: nqf_cpu_flute4_sep_dot_row_multi_avx512<8>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, group_size, res); break;
                    }
                    if (rank > 0) {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) (j0 + j) * (size_t) rank, l1_row, rank);
                        }
                    } else {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j];
                        }
                    }
                }
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_sep) {
            if (cnt > 8 && group_size <= 1024) {
                const int64_t n_groups_fl = d_in / group_size;
                const int64_t grp_bytes   = group_size / 2;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, group_size, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                        nqf_cpu_dequant_flute4_sep_grp_avx2(w_row + g * grp_bytes, GGML_CPU_FP16_TO_FP32(s_row[g]), ptbl, lut_lo_v, lut_hi_v, group_size, wbuf);
                    },
                    [&](int64_t r, const float * res) {
                        if (rank > 0) {
                            const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) j * (size_t) rank, l1_row, rank);
                            }
                        } else {
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j];
                            }
                        }
                    });
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]) : nullptr;
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_flute4_sep_dot_row_avx2(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs[j0], d_in, group_size); break;
                        case 2: nqf_cpu_flute4_sep_dot_row_multi_avx2<2>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 3: nqf_cpu_flute4_sep_dot_row_multi_avx2<3>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 4: nqf_cpu_flute4_sep_dot_row_multi_avx2<4>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 5: nqf_cpu_flute4_sep_dot_row_multi_avx2<5>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 6: nqf_cpu_flute4_sep_dot_row_multi_avx2<6>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, group_size, res); break;
                        case 7: nqf_cpu_flute4_sep_dot_row_multi_avx2<7>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, group_size, res); break;
                        default: nqf_cpu_flute4_sep_dot_row_multi_avx2<8>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, group_size, res); break;
                    }
                    if (rank > 0) {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) (j0 + j) * (size_t) rank, l1_row, rank);
                        }
                    } else {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j];
                        }
                    }
                }
            }
            continue;
        }
#endif
#if defined(__AVX512F__)
        if (use_flute6_avx512) {
            if (cnt > 8 && group_size <= 1024) {
                const int64_t n_groups_fl = d_in / group_size;
                const int64_t grp_bytes   = ((int64_t) group_size * 3) / 4;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, group_size, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                        nqf_cpu_dequant_flute6_grp_avx512(w_row + g * grp_bytes, GGML_CPU_FP16_TO_FP32(s_row[g]), lut6_0, lut6_1, lut6_2, lut6_3, group_size, wbuf);
                    },
                    [&](int64_t r, const float * res) {
                        if (rank > 0) {
                            const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) j * (size_t) rank, l1_row, rank);
                            }
                        } else {
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j];
                            }
                        }
                    });
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]) : nullptr;
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_flute6_dot_row_avx512(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs[j0], d_in, group_size); break;
                        case 2: nqf_cpu_flute6_dot_row_multi_avx512<2>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, group_size, res); break;
                        case 3: nqf_cpu_flute6_dot_row_multi_avx512<3>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, group_size, res); break;
                        case 4: nqf_cpu_flute6_dot_row_multi_avx512<4>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, group_size, res); break;
                        case 5: nqf_cpu_flute6_dot_row_multi_avx512<5>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, group_size, res); break;
                        case 6: nqf_cpu_flute6_dot_row_multi_avx512<6>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, group_size, res); break;
                        case 7: nqf_cpu_flute6_dot_row_multi_avx512<7>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, group_size, res); break;
                        default: nqf_cpu_flute6_dot_row_multi_avx512<8>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, group_size, res); break;
                    }
                    if (rank > 0) {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) (j0 + j) * (size_t) rank, l1_row, rank);
                        }
                    } else {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j];
                        }
                    }
                }
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_flute6_avx2) {
            if (cnt > 8 && group_size <= 1024) {
                const int64_t n_groups_fl = d_in / group_size;
                const int64_t grp_bytes   = ((int64_t) group_size * 3) / 4;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, group_size, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                        nqf_cpu_dequant_flute6_grp_avx2(w_row + g * grp_bytes, GGML_CPU_FP16_TO_FP32(s_row[g]), lut_ptr, group_size, wbuf);
                    },
                    [&](int64_t r, const float * res) {
                        if (rank > 0) {
                            const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) j * (size_t) rank, l1_row, rank);
                            }
                        } else {
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j];
                            }
                        }
                    });
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]) : nullptr;
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_flute6_dot_row_avx2(w_row, s_row, lut_ptr, x_ptrs[j0], d_in, group_size); break;
                        case 2: nqf_cpu_flute6_dot_row_multi_avx2<2>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 3: nqf_cpu_flute6_dot_row_multi_avx2<3>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 4: nqf_cpu_flute6_dot_row_multi_avx2<4>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 5: nqf_cpu_flute6_dot_row_multi_avx2<5>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 6: nqf_cpu_flute6_dot_row_multi_avx2<6>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 7: nqf_cpu_flute6_dot_row_multi_avx2<7>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        default: nqf_cpu_flute6_dot_row_multi_avx2<8>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                    }
                    if (rank > 0) {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) (j0 + j) * (size_t) rank, l1_row, rank);
                        }
                    } else {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j];
                        }
                    }
                }
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_flute8_avx2) {
            if (cnt > 8 && group_size <= 1024) {
                const int64_t n_groups_fl = d_in / group_size;
                const int64_t grp_bytes   = group_size;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, group_size, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                        nqf_cpu_dequant_flute8_grp_avx2(w_row + g * grp_bytes, GGML_CPU_FP16_TO_FP32(s_row[g]), lut_ptr, group_size, wbuf);
                    },
                    [&](int64_t r, const float * res) {
                        if (rank > 0) {
                            const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) j * (size_t) rank, l1_row, rank);
                            }
                        } else {
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j];
                            }
                        }
                    });
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]) : nullptr;
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_flute8_dot_row_avx2(w_row, s_row, lut_ptr, x_ptrs[j0], d_in, group_size); break;
                        case 2: nqf_cpu_flute8_dot_row_multi_avx2<2>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 3: nqf_cpu_flute8_dot_row_multi_avx2<3>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 4: nqf_cpu_flute8_dot_row_multi_avx2<4>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 5: nqf_cpu_flute8_dot_row_multi_avx2<5>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 6: nqf_cpu_flute8_dot_row_multi_avx2<6>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 7: nqf_cpu_flute8_dot_row_multi_avx2<7>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        default: nqf_cpu_flute8_dot_row_multi_avx2<8>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                    }
                    if (rank > 0) {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) (j0 + j) * (size_t) rank, l1_row, rank);
                        }
                    } else {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j];
                        }
                    }
                }
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_flute2_avx2) {
            if (cnt > 8 && group_size <= 1024) {
                const int64_t n_groups_fl = d_in / group_size;
                const int64_t grp_bytes   = group_size / 4;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, group_size, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                        nqf_cpu_dequant_flute2_grp_avx2(w_row + g * grp_bytes, GGML_CPU_FP16_TO_FP32(s_row[g]), lut_ptr, group_size, wbuf);
                    },
                    [&](int64_t r, const float * res) {
                        if (rank > 0) {
                            const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]);
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) j * (size_t) rank, l1_row, rank);
                            }
                        } else {
                            for (int32_t j = 0; j < cnt; ++j) {
                                y_ptrs[j][r] = res[j];
                            }
                        }
                    });
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]) : nullptr;
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_flute2_dot_row_avx2(w_row, s_row, lut_ptr, x_ptrs[j0], d_in, group_size); break;
                        case 2: nqf_cpu_flute2_dot_row_multi_avx2<2>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 3: nqf_cpu_flute2_dot_row_multi_avx2<3>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 4: nqf_cpu_flute2_dot_row_multi_avx2<4>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 5: nqf_cpu_flute2_dot_row_multi_avx2<5>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 6: nqf_cpu_flute2_dot_row_multi_avx2<6>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        case 7: nqf_cpu_flute2_dot_row_multi_avx2<7>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                        default: nqf_cpu_flute2_dot_row_multi_avx2<8>(w_row, s_row, lut_ptr, x_ptrs + j0, d_in, group_size, res); break;
                    }
                    if (rank > 0) {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j] + nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) (j0 + j) * (size_t) rank, l1_row, rank);
                        }
                    } else {
                        for (int32_t j = 0; j < k; ++j) {
                            y_ptrs[j0 + j][r] = res[j];
                        }
                    }
                }
            }
            continue;
        }
#endif
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t     * w_row  = (const uint8_t *)     (p_e + (size_t) r * packed->nb[1]);
            const ggml_fp16_t * s_row  = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
            const ggml_fp16_t * l1_row = (rank > 0) ? (const ggml_fp16_t *) (l1_e + (size_t) r * l1->nb[1]) : nullptr;
            for (int32_t j = 0; j < cnt; ++j) {
                double acc = nqf_cpu_flute_dot_row(w_row, s_row, lut_ptr, x_ptrs[j], d_in, bits, group_size);
                if (rank > 0) {
                    acc += (double) nqf_cpu_svdquant_epilogue_l1_f32(z_batch + (size_t) j * (size_t) rank, l1_row, rank);
                }
                y_ptrs[j][r] = (float) acc;
            }
        }
    }
}

void ggml_compute_forward_qtip_mul_mat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * packed_bits = dst->src[0];
    const ggml_tensor * scales      = dst->src[1];
    const ggml_tensor * init_states = dst->src[2];
    const ggml_tensor * codebook    = dst->src[3];
    const ggml_tensor * x           = dst->src[4];

    int32_t op_p[4] = { 0, 0, 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t d_in       = op_p[0];
    const int32_t L          = op_p[1];
    const int32_t R          = op_p[2];
    const int32_t group_size = op_p[3];

    const int64_t d_out     = dst->ne[0];
    const int64_t n_tok     = dst->ne[1];
    const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
    const int64_t n_groups  = (int64_t) d_in / group_size;
    const int64_t cb_size   = (int64_t) 1 << L;
    GGML_ASSERT(d_in > 0 && d_out > 0 && R >= 1 && R <= 8 && L >= R && L <= 12 && group_size > 0 && (d_in % group_size) == 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float) && dst->ne[2] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[1] == d_out && ggml_is_contiguous_rows(packed_bits));
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == d_out && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == d_out && ggml_is_contiguous_rows(init_states));
    GGML_ASSERT(codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && ggml_is_contiguous(codebook));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] == n_tok && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float));

    const float * cb_ptr = (const float *) codebook->data;
    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t dr  = (d_out + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, d_out);

#if defined(__AVX512F__)
    const bool use_avx512_r4 = (R == 4 && L <= 12 && (group_size % 16) == 0);
#elif defined(__AVX2__) && defined(__FMA__)
    const bool use_avx2_r4   = (R == 4 && L <= 12 && (group_size % 16) == 0);
#endif
#if defined(__AVX2__) && defined(__FMA__)
    const bool use_avx2_r2   = (R == 2 && L <= 12 && (group_size % 16) == 0);
    const bool use_avx2_r6   = (R == 6 && L <= 12 && (group_size % 16) == 0);
    const bool use_avx2_r8   = (R == 8 && L <= 12 && (group_size % 16) == 0);
    if ((R == 4 || R == 2 || R == 6 || R == 8) && L <= 12 && (group_size % 16) == 0 && n_tok >= 4 && group_size <= 1024) {
        const uint32_t state_mask = (1u << (unsigned) L) - 1u;
        const int64_t  grp_bytes  = ((int64_t) group_size * (int64_t) R) / 8;
        for (int64_t t0 = 0; t0 < n_tok; t0 += NQF_CPU_MAX_BATCH) {
            const int32_t cnt = (int32_t) MIN((int64_t) NQF_CPU_MAX_BATCH, n_tok - t0);
            const float * xp[NQF_CPU_MAX_BATCH];
            float       * yp[NQF_CPU_MAX_BATCH];
            for (int32_t j = 0; j < cnt; ++j) {
                xp[j] = (const float *) ((const char *) x->data + (size_t) (t0 + j) * x->nb[1]);
                yp[j] = (float *)       ((char *) dst->data     + (size_t) (t0 + j) * dst->nb[1]);
            }
            nqf_cpu_run_tiled_rows_simd(
                ir0, ir1, n_groups, group_size, xp, cnt,
                [&](int64_t r, int64_t g, float * wbuf) {
                    const uint8_t     * p_row = (const uint8_t *)     ((const char *) packed_bits->data + (size_t) r * packed_bits->nb[1]);
                    const ggml_fp16_t * s_row = (const ggml_fp16_t *) ((const char *) scales->data      + (size_t) r * scales->nb[1]);
                    const uint16_t    * i_row = (const uint16_t *)    ((const char *) init_states->data + (size_t) r * init_states->nb[1]);
                    const float    sc   = GGML_CPU_FP16_TO_FP32(s_row[g]);
                    const uint32_t init = ((uint32_t) i_row[g]) & state_mask;
                    if (R == 4) {
                        nqf_cpu_dequant_qtip_r4_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    } else if (R == 2) {
                        nqf_cpu_dequant_qtip_r2_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    } else if (R == 6) {
                        nqf_cpu_dequant_qtip_r6_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    } else {
                        nqf_cpu_dequant_qtip_r8_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    }
                },
                [&](int64_t r, const float * res) {
                    for (int32_t j = 0; j < cnt; ++j) {
                        yp[j][r] = res[j];
                    }
                });
        }
        return;
    }
#endif

    for (int64_t r = ir0; r < ir1; ++r) {
        const uint8_t *     p_row = (const uint8_t *)     ((const char *) packed_bits->data + (size_t) r * packed_bits->nb[1]);
        const ggml_fp16_t * s_row = (const ggml_fp16_t *) ((const char *) scales->data      + (size_t) r * scales->nb[1]);
        const uint16_t *    i_row = (const uint16_t *)    ((const char *) init_states->data + (size_t) r * init_states->nb[1]);
#if defined(__AVX512F__)
        if (use_avx512_r4) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_qtip_r4_dot_row_multi_avx512<8>(p_row, s_row, i_row, cb_ptr, xp, d_in, L, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = res[j];
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] =
                    nqf_cpu_qtip_r4_dot_row_avx512(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r4) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_qtip_r4_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, xp, d_in, L, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = res[j];
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] =
                    nqf_cpu_qtip_r4_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r6) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_qtip_r6_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, xp, d_in, L, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = res[j];
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] =
                    nqf_cpu_qtip_r6_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r8) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_qtip_r8_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, xp, d_in, L, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = res[j];
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] =
                    nqf_cpu_qtip_r8_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r2) {
            int64_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                const float * xp[8];
                for (int j = 0; j < 8; ++j) {
                    xp[j] = (const float *) ((const char *) x->data + (size_t) (t + j) * x->nb[1]);
                }
                float res[8];
                nqf_cpu_qtip_r2_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, xp, d_in, L, group_size, res);
                for (int j = 0; j < 8; ++j) {
                    ((float *) ((char *) dst->data + (size_t) (t + j) * dst->nb[1]))[r] = res[j];
                }
            }
            for (; t < n_tok; ++t) {
                const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
                ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] =
                    nqf_cpu_qtip_r2_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            continue;
        }
#endif
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = (const float *) ((const char *) x->data + (size_t) t * x->nb[1]);
            const double acc = nqf_cpu_qtip_dot_row(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, R, group_size);
            ((float *) ((char *) dst->data + (size_t) t * dst->nb[1]))[r] = (float) acc;
        }
    }
}

void ggml_compute_forward_qtip_mul_mat_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * packed_bits = dst->src[0];
    const ggml_tensor * scales      = dst->src[1];
    const ggml_tensor * init_states = dst->src[2];
    const ggml_tensor * codebook    = dst->src[3];
    const ggml_tensor * x           = dst->src[4];
    const ggml_tensor * ids         = dst->src[5];

    int32_t op_p[4] = { 0, 0, 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t d_in       = op_p[0];
    const int32_t L          = op_p[1];
    const int32_t R          = op_p[2];
    const int32_t group_size = op_p[3];

    const int64_t d_out     = dst->ne[0];
    const int64_t n_used    = dst->ne[1];
    const int64_t n_tok     = dst->ne[2];
    const int64_t n_expert  = packed_bits->ne[2];
    const int64_t n_x       = x->ne[1];
    const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
    const int64_t n_groups  = (int64_t) d_in / group_size;
    const int64_t cb_size   = (int64_t) 1 << L;
    GGML_ASSERT(d_in > 0 && d_out > 0 && n_expert > 0 && n_x > 0 && R >= 1 && R <= 8 && L >= R && L <= 12 && group_size > 0 && (d_in % group_size) == 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float) && dst->ne[3] == 1);
    GGML_ASSERT(packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[1] == d_out && ggml_is_contiguous_rows(packed_bits));
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == d_out && scales->ne[2] == n_expert && ggml_is_contiguous_rows(scales));
    GGML_ASSERT(init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == d_out && init_states->ne[2] == n_expert && ggml_is_contiguous_rows(init_states));
    GGML_ASSERT(codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && ggml_is_contiguous(codebook));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[2] == n_tok && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == n_used && ids->ne[1] == n_tok && ids->ne[0] % n_x == 0);

    const float * cb_ptr = (const float *) codebook->data;
#if defined(__AVX512F__)
    const bool use_avx512_r4 = (R == 4 && L <= 12 && (group_size % 16) == 0);
#elif defined(__AVX2__) && defined(__FMA__)
    const bool use_avx2_r4   = (R == 4 && L <= 12 && (group_size % 16) == 0);
#endif
#if defined(__AVX2__) && defined(__FMA__)
    const bool use_avx2_r2   = (R == 2 && L <= 12 && (group_size % 16) == 0);
    const bool use_avx2_r6   = (R == 6 && L <= 12 && (group_size % 16) == 0);
    const bool use_avx2_r8   = (R == 8 && L <= 12 && (group_size % 16) == 0);
#endif

    const int ith = params->ith;
    const int nth = params->nth;

    if (n_used == 1 && n_tok == 1) {
        const int64_t dr = (d_out + nth - 1) / nth;
        const int64_t r0 = dr * ith;
        const int64_t r1 = MIN(r0 + dr, d_out);
        if (r0 >= r1) {
            return;
        }
        const int32_t e = *(const int32_t *) ids->data;
        float * y_col = (float *) dst->data;
        if (e < 0 || e >= n_expert) {
            memset(y_col + r0, 0, (size_t) (r1 - r0) * sizeof(float));
            return;
        }
        const float * x_col = (const float *) x->data;
        const char  * p_e   = (const char *) packed_bits->data + (size_t) e * packed_bits->nb[2];
        const char  * s_e   = (const char *) scales->data      + (size_t) e * scales->nb[2];
        const char  * i_e   = (const char *) init_states->data + (size_t) e * init_states->nb[2];
#if defined(__AVX512F__)
        if (use_avx512_r4) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                y_col[r] = nqf_cpu_qtip_r4_dot_row_avx512(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            return;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r4) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                y_col[r] = nqf_cpu_qtip_r4_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r6) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                y_col[r] = nqf_cpu_qtip_r6_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r8) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                y_col[r] = nqf_cpu_qtip_r8_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r2) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                y_col[r] = nqf_cpu_qtip_r2_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, group_size);
            }
            return;
        }
#endif
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
            const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
            const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
            y_col[r] = (float) nqf_cpu_qtip_dot_row(p_row, s_row, i_row, cb_ptr, x_col, d_in, L, R, group_size);
        }
        return;
    }

    std::vector<nqf_cpu_expert_batch> batches;
    std::vector<int64_t> skipped_pairs;
    nqf_cpu_build_expert_batches(ids, n_used, n_tok, n_expert, batches, skipped_pairs);

    for (size_t si = (size_t) ith; si < skipped_pairs.size(); si += (size_t) nth) {
        const int64_t pair = skipped_pairs[si];
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        memset((char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2], 0, (size_t) d_out * sizeof(float));
    }

    const int64_t n_batches = (int64_t) batches.size();
    if (n_batches == 0) {
        return;
    }
    int64_t total_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        total_work += d_out * (int64_t) (12 + batches[(size_t) bi].count);
    }
    const int64_t t0 = (total_work * ith) / nth;
    const int64_t t1 = (total_work * (ith + 1)) / nth;

    int64_t base_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        const auto &  bat  = batches[(size_t) bi];
        const int64_t cost = (int64_t) (12 + bat.count);
        const int64_t b_w  = d_out * cost;
        const int64_t b0   = base_work;
        base_work += b_w;
        if (b0 + b_w <= t0 || b0 >= t1) {
            continue;
        }
        const int64_t r0  = (t0 <= b0) ? 0 : MIN(d_out, (t0 - b0 + cost - 1) / cost);
        const int64_t r1  = (t1 <= b0) ? 0 : MIN(d_out, (t1 - b0 + cost - 1) / cost);
        if (r0 >= r1) {
            continue;
        }
        const int32_t e   = bat.expert;
        const int32_t cnt = bat.count;

        const float * x_ptrs[NQF_CPU_MAX_BATCH];
        float       * y_ptrs[NQF_CPU_MAX_BATCH];
        for (int32_t j = 0; j < cnt; ++j) {
            const int64_t pair = bat.pairs[j];
            const int64_t s    = pair % n_used;
            const int64_t t    = pair / n_used;
            const int64_t ix1  = s % n_x;
            x_ptrs[j] = (const float *) ((const char *) x->data + (size_t) ix1 * x->nb[1] + (size_t) t * x->nb[2]);
            y_ptrs[j] = (float *)       ((char *) dst->data     + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]);
        }

        const char * p_e = (const char *) packed_bits->data + (size_t) e * packed_bits->nb[2];
        const char * s_e = (const char *) scales->data      + (size_t) e * scales->nb[2];
        const char * i_e = (const char *) init_states->data + (size_t) e * init_states->nb[2];

#if defined(__AVX2__) && defined(__FMA__)
        if ((R == 4 || R == 2 || R == 6 || R == 8) && L <= 12 && (group_size % 16) == 0 && cnt >= 4 && group_size <= 1024) {
            const uint32_t state_mask = (1u << (unsigned) L) - 1u;
            const int64_t  grp_bytes  = ((int64_t) group_size * (int64_t) R) / 8;
            nqf_cpu_run_tiled_rows_simd(
                r0, r1, n_groups, group_size, x_ptrs, cnt,
                [&](int64_t r, int64_t g, float * wbuf) {
                    const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                    const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                    const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                    const float    sc   = GGML_CPU_FP16_TO_FP32(s_row[g]);
                    const uint32_t init = ((uint32_t) i_row[g]) & state_mask;
                    if (R == 4) {
                        nqf_cpu_dequant_qtip_r4_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    } else if (R == 2) {
                        nqf_cpu_dequant_qtip_r2_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    } else if (R == 6) {
                        nqf_cpu_dequant_qtip_r6_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    } else {
                        nqf_cpu_dequant_qtip_r8_grp_avx2(p_row + g * grp_bytes, sc, init, cb_ptr, state_mask, group_size, wbuf);
                    }
                },
                [&](int64_t r, const float * res) {
                    for (int32_t j = 0; j < cnt; ++j) {
                        y_ptrs[j][r] = res[j];
                    }
                });
            continue;
        }
#endif
#if defined(__AVX512F__)
        if (use_avx512_r4) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_qtip_r4_dot_row_avx512(p_row, s_row, i_row, cb_ptr, x_ptrs[j0], d_in, L, group_size); break;
                        case 2: nqf_cpu_qtip_r4_dot_row_multi_avx512<2>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 3: nqf_cpu_qtip_r4_dot_row_multi_avx512<3>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 4: nqf_cpu_qtip_r4_dot_row_multi_avx512<4>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 5: nqf_cpu_qtip_r4_dot_row_multi_avx512<5>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 6: nqf_cpu_qtip_r4_dot_row_multi_avx512<6>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 7: nqf_cpu_qtip_r4_dot_row_multi_avx512<7>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        default: nqf_cpu_qtip_r4_dot_row_multi_avx512<8>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                    }
                    for (int32_t j = 0; j < k; ++j) {
                        y_ptrs[j0 + j][r] = res[j];
                    }
                }
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r4) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_qtip_r4_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_ptrs[j0], d_in, L, group_size); break;
                        case 2: nqf_cpu_qtip_r4_dot_row_multi_avx2<2>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 3: nqf_cpu_qtip_r4_dot_row_multi_avx2<3>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 4: nqf_cpu_qtip_r4_dot_row_multi_avx2<4>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 5: nqf_cpu_qtip_r4_dot_row_multi_avx2<5>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 6: nqf_cpu_qtip_r4_dot_row_multi_avx2<6>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 7: nqf_cpu_qtip_r4_dot_row_multi_avx2<7>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        default: nqf_cpu_qtip_r4_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                    }
                    for (int32_t j = 0; j < k; ++j) {
                        y_ptrs[j0 + j][r] = res[j];
                    }
                }
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r6) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_qtip_r6_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_ptrs[j0], d_in, L, group_size); break;
                        case 2: nqf_cpu_qtip_r6_dot_row_multi_avx2<2>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 3: nqf_cpu_qtip_r6_dot_row_multi_avx2<3>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 4: nqf_cpu_qtip_r6_dot_row_multi_avx2<4>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 5: nqf_cpu_qtip_r6_dot_row_multi_avx2<5>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 6: nqf_cpu_qtip_r6_dot_row_multi_avx2<6>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 7: nqf_cpu_qtip_r6_dot_row_multi_avx2<7>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        default: nqf_cpu_qtip_r6_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                    }
                    for (int32_t j = 0; j < k; ++j) {
                        y_ptrs[j0 + j][r] = res[j];
                    }
                }
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r8) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_qtip_r8_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_ptrs[j0], d_in, L, group_size); break;
                        case 2: nqf_cpu_qtip_r8_dot_row_multi_avx2<2>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 3: nqf_cpu_qtip_r8_dot_row_multi_avx2<3>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 4: nqf_cpu_qtip_r8_dot_row_multi_avx2<4>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 5: nqf_cpu_qtip_r8_dot_row_multi_avx2<5>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 6: nqf_cpu_qtip_r8_dot_row_multi_avx2<6>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 7: nqf_cpu_qtip_r8_dot_row_multi_avx2<7>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        default: nqf_cpu_qtip_r8_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                    }
                    for (int32_t j = 0; j < k; ++j) {
                        y_ptrs[j0 + j][r] = res[j];
                    }
                }
            }
            continue;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (use_avx2_r2) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
                for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                    const int32_t k = MIN(8, cnt - j0);
                    float res[8];
                    switch (k) {
                        case 1: res[0] = nqf_cpu_qtip_r2_dot_row_avx2(p_row, s_row, i_row, cb_ptr, x_ptrs[j0], d_in, L, group_size); break;
                        case 2: nqf_cpu_qtip_r2_dot_row_multi_avx2<2>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 3: nqf_cpu_qtip_r2_dot_row_multi_avx2<3>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 4: nqf_cpu_qtip_r2_dot_row_multi_avx2<4>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 5: nqf_cpu_qtip_r2_dot_row_multi_avx2<5>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 6: nqf_cpu_qtip_r2_dot_row_multi_avx2<6>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        case 7: nqf_cpu_qtip_r2_dot_row_multi_avx2<7>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                        default: nqf_cpu_qtip_r2_dot_row_multi_avx2<8>(p_row, s_row, i_row, cb_ptr, x_ptrs + j0, d_in, L, group_size, res); break;
                    }
                    for (int32_t j = 0; j < k; ++j) {
                        y_ptrs[j0 + j][r] = res[j];
                    }
                }
            }
            continue;
        }
#endif
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * packed_bits->nb[1]);
            const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * scales->nb[1]);
            const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * init_states->nb[1]);
            for (int32_t j = 0; j < cnt; ++j) {
                y_ptrs[j][r] = (float) nqf_cpu_qtip_dot_row(p_row, s_row, i_row, cb_ptr, x_ptrs[j], d_in, L, R, group_size);
            }
        }
    }
}

static inline float nqf_cpu_csr_row_dot(
        const int32_t *     rp_e,
        const int32_t *     ci,
        const ggml_fp16_t * val_f16,
        const float *       val_f32,
        bool                is_f16,
        int64_t             nnz,
        int64_t             d_in,
        const float *       x_col,
        int64_t             r) {
    const int32_t p0 = rp_e[r];
    const int32_t p1 = rp_e[r + 1];
    GGML_ASSERT(p0 >= 0 && p0 <= p1 && (int64_t) p1 <= nnz);
    float acc = 0.0f;
    if (is_f16) {
        for (int32_t p = p0; p < p1; ++p) {
            const int32_t c = ci[p];
            GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
            acc += GGML_CPU_FP16_TO_FP32(val_f16[p]) * x_col[c];
        }
    } else {
        for (int32_t p = p0; p < p1; ++p) {
            const int32_t c = ci[p];
            GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
            acc += val_f32[p] * x_col[c];
        }
    }
    return acc;
}

struct nqf_cpu_moe_proj_desc {
    bool is_flute = false;
    int64_t d_in = 0;
    int64_t d_out = 0;
    int64_t n_expert = 0;

    const int32_t     * csr_rp  = nullptr;
    const int32_t     * csr_ci  = nullptr;
    bool                csr_f16 = false;
    const ggml_fp16_t * csr_v16 = nullptr;
    const float       * csr_v32 = nullptr;
    int64_t             csr_nnz = 0;

    const ggml_tensor * bias_tbl   = nullptr;
    const int32_t     * se_ptr     = nullptr;
    int64_t             n_se       = 0;
    const ggml_tensor * se_weights = nullptr;

    const ggml_tensor * fl_packed = nullptr;
    const ggml_tensor * fl_scales = nullptr;
    const ggml_tensor * fl_l1     = nullptr;
    const ggml_tensor * fl_l2     = nullptr;
    const float       * fl_lut_ptr = nullptr;
    int32_t fl_bits = 0, fl_gs = 0, fl_rank = 0;

    const ggml_tensor * qt_packed = nullptr;
    const ggml_tensor * qt_scales = nullptr;
    const ggml_tensor * qt_init   = nullptr;
    const float       * qt_cb_ptr = nullptr;
    int32_t qt_L = 0, qt_R = 0, qt_gs = 0;

#if defined(__AVX512F__)
    bool   use_fl_avx512   = false;
    __m512 lut16_v         = _mm512_setzero_ps();
    bool   use_fl6_avx512  = false;
    __m512 lut6_0          = _mm512_setzero_ps();
    __m512 lut6_1          = _mm512_setzero_ps();
    __m512 lut6_2          = _mm512_setzero_ps();
    __m512 lut6_3          = _mm512_setzero_ps();
    bool   use_qt_avx512   = false;
#elif defined(__AVX2__) && defined(__FMA__)
    bool   use_fl_avx2   = false;
    __m256 lut_lo_v      = _mm256_setzero_ps();
    __m256 lut_hi_v      = _mm256_setzero_ps();
    nqf_cpu_flute4_pshufb_avx2 ptbl{};
    bool   use_fl6_avx2  = false;
    bool   use_qt_avx2   = false;
#endif
#if defined(__AVX2__) && defined(__FMA__)
    bool   use_fl2_avx2   = false;
    bool   use_fl8_avx2   = false;
    bool   use_qt_r2_avx2 = false;
    bool   use_qt_r6_avx2 = false;
    bool   use_qt_r8_avx2 = false;
#endif

    void init(
            const ggml_tensor * base,
            const ggml_tensor * csr,
            const ggml_tensor * bias_tbl_in,
            const ggml_tensor * se_ids_in,
            const ggml_tensor * se_weights_in,
            int64_t d_in_in,
            int64_t d_out_in) {
        is_flute = (base->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
        GGML_ASSERT(is_flute || base->op == GGML_OP_QTIP_MUL_MAT_ID);

        d_in     = d_in_in;
        d_out    = d_out_in;
        n_expert = base->src[0]->ne[2];

        csr_rp  = csr ? (const int32_t *) csr->src[0]->data : nullptr;
        csr_ci  = csr ? (const int32_t *) csr->src[1]->data : nullptr;
        csr_f16 = csr ? (csr->src[2]->type == GGML_TYPE_F16) : false;
        csr_v16 = (csr && csr_f16)  ? (const ggml_fp16_t *) csr->src[2]->data : nullptr;
        csr_v32 = (csr && !csr_f16) ? (const float *)       csr->src[2]->data : nullptr;
        csr_nnz = csr ? csr->src[1]->ne[0] : 0;

        bias_tbl   = bias_tbl_in;
        se_ptr     = se_ids_in ? (const int32_t *) se_ids_in->data : nullptr;
        n_se       = se_ids_in ? se_ids_in->ne[0] : 0;
        se_weights = se_weights_in;

        if (is_flute) {
            fl_packed  = base->src[0];
            fl_scales  = base->src[1];
            fl_lut_ptr = base->src[2] ? (const float *) base->src[2]->data : nullptr;
            fl_l1      = base->src[5];
            fl_l2      = base->src[6];
            int32_t op_p[3] = { 0, 0, 0 };
            memcpy(op_p, base->op_params, sizeof(op_p));
            fl_bits = op_p[0];
            fl_gs   = op_p[1];
            fl_rank = op_p[2];
        } else {
            qt_packed = base->src[0];
            qt_scales = base->src[1];
            qt_init   = base->src[2];
            qt_cb_ptr = base->src[3] ? (const float *) base->src[3]->data : nullptr;
            int32_t op_p[4] = { 0, 0, 0, 0 };
            memcpy(op_p, base->op_params, sizeof(op_p));
            qt_L  = op_p[1];
            qt_R  = op_p[2];
            qt_gs = op_p[3];
        }

#if defined(__AVX512F__)
        float lut16_arr[16];
        use_fl_avx512    = is_flute && fl_bits == 4 && (fl_gs % 16) == 0 && nqf_cpu_flute_extract_lut16(fl_lut_ptr, lut16_arr);
        lut16_v          = use_fl_avx512 ? _mm512_loadu_ps(lut16_arr) : _mm512_setzero_ps();
        use_fl6_avx512   = is_flute && fl_bits == 6 && (fl_gs % 16) == 0 && fl_lut_ptr != nullptr;
        lut6_0           = use_fl6_avx512 ? _mm512_loadu_ps(fl_lut_ptr +  0) : _mm512_setzero_ps();
        lut6_1           = use_fl6_avx512 ? _mm512_loadu_ps(fl_lut_ptr + 16) : _mm512_setzero_ps();
        lut6_2           = use_fl6_avx512 ? _mm512_loadu_ps(fl_lut_ptr + 32) : _mm512_setzero_ps();
        lut6_3           = use_fl6_avx512 ? _mm512_loadu_ps(fl_lut_ptr + 48) : _mm512_setzero_ps();
        use_qt_avx512    = !is_flute && qt_R == 4 && qt_L <= 12 && (qt_gs % 16) == 0;
#elif defined(__AVX2__) && defined(__FMA__)
        float lut16_arr[16];
        use_fl_avx2    = is_flute && fl_bits == 4 && (fl_gs % 16) == 0 && nqf_cpu_flute_extract_lut16(fl_lut_ptr, lut16_arr);
        lut_lo_v       = use_fl_avx2 ? _mm256_loadu_ps(lut16_arr)     : _mm256_setzero_ps();
        lut_hi_v       = use_fl_avx2 ? _mm256_loadu_ps(lut16_arr + 8) : _mm256_setzero_ps();
        ptbl           = use_fl_avx2 ? nqf_cpu_flute4_pshufb_build(lut16_arr) : nqf_cpu_flute4_pshufb_avx2{};
        use_fl6_avx2   = is_flute && fl_bits == 6 && (fl_gs % 16) == 0 && fl_lut_ptr != nullptr;
        use_qt_avx2    = !is_flute && qt_R == 4 && qt_L <= 12 && (qt_gs % 16) == 0;
#endif
#if defined(__AVX2__) && defined(__FMA__)
        use_fl2_avx2   = is_flute && fl_bits == 2 && (fl_gs % 8) == 0;
        use_fl8_avx2   = is_flute && fl_bits == 8 && (fl_gs % 16) == 0 && fl_lut_ptr != nullptr;
        use_qt_r2_avx2 = !is_flute && qt_R == 2 && qt_L <= 12 && (qt_gs % 16) == 0;
        use_qt_r6_avx2 = !is_flute && qt_R == 6 && qt_L <= 12 && (qt_gs % 16) == 0;
        use_qt_r8_avx2 = !is_flute && qt_R == 8 && qt_L <= 12 && (qt_gs % 16) == 0;
#endif

        GGML_ASSERT(!csr || (csr->src[0] != nullptr && csr->src[1] != nullptr && csr->src[2] != nullptr &&
                             csr->src[0]->ne[0] == n_expert * d_out + 1 &&
                             csr->src[1]->ne[0] == csr->src[2]->ne[0]));
        GGML_ASSERT(!se_weights || (se_weights->ne[0] == d_in && se_weights->ne[1] == d_out && n_se <= se_weights->ne[2]));
    }

    int32_t find_se_slot(int32_t e) const {
        if (!se_ptr || !se_weights) {
            return -1;
        }
        for (int64_t k = 0; k < n_se; ++k) {
            if (se_ptr[k] == e) {
                GGML_ASSERT(k < se_weights->ne[2]);
                return (int32_t) k;
            }
        }
        return -1;
    }

    void compute_single_rows(
            const float * x_col,
            int32_t e,
            int32_t se_slot,
            int64_t r0,
            int64_t r1,
            float * y_out,
            int64_t y_row_off,
            const float * z_ptr,
            const void * se_x_dot_ptr) const {
        if (se_slot >= 0) {
            const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(se_weights->type);
            const ggml_vec_dot_t vec_dot      = traits->vec_dot;
            const enum ggml_type vec_dot_type = traits->vec_dot_type;
            const void * x_dot_ptr = se_x_dot_ptr;
            uint8_t x_qstack[8192];
            std::vector<uint8_t> x_qvec;
            if (!x_dot_ptr) {
                if (vec_dot_type != GGML_TYPE_F32) {
                    const size_t row_sz = ggml_row_size(vec_dot_type, d_in);
                    uint8_t * qbuf = (row_sz <= sizeof(x_qstack)) ? x_qstack : (x_qvec.resize(row_sz), x_qvec.data());
                    ggml_get_type_traits_cpu(vec_dot_type)->from_float(x_col, qbuf, d_in);
                    x_dot_ptr = qbuf;
                } else {
                    x_dot_ptr = x_col;
                }
            }
            const char * se_base = (const char *) se_weights->data + (size_t) se_slot * se_weights->nb[2];
            for (int64_t r = r0; r < r1; ++r) {
                vec_dot((int) d_in, &y_out[r - y_row_off], 0, se_base + (size_t) r * se_weights->nb[1], 0, x_dot_ptr, 0, 1);
            }
            return;
        }

        const int32_t * rp_e   = csr_rp ? (csr_rp + (int64_t) e * d_out) : nullptr;
        const float   * bias_e = bias_tbl ? (const float *) ((const char *) bias_tbl->data + (size_t) e * bias_tbl->nb[1]) : nullptr;

        if (is_flute) {
            const char * p_e  = (const char *) fl_packed->data + (size_t) e * fl_packed->nb[2];
            const char * s_e  = (const char *) fl_scales->data + (size_t) e * fl_scales->nb[2];
            const char * l1_e = (fl_rank > 0) ? ((const char *) fl_l1->data + (size_t) e * fl_l1->nb[2]) : nullptr;
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * fl_packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * fl_scales->nb[1]);
                float acc;
#if defined(__AVX512F__)
                if (use_fl_avx512) {
                    acc = nqf_cpu_flute4_sep_dot_row_avx512(w_row, s_row, lut16_v, x_col, d_in, fl_gs);
                } else if (use_fl6_avx512) {
                    acc = nqf_cpu_flute6_dot_row_avx512(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_col, d_in, fl_gs);
                } else
#elif defined(__AVX2__) && defined(__FMA__)
                if (use_fl_avx2) {
                    acc = nqf_cpu_flute4_sep_dot_row_avx2(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_col, d_in, fl_gs);
                } else if (use_fl6_avx2) {
                    acc = nqf_cpu_flute6_dot_row_avx2(w_row, s_row, fl_lut_ptr, x_col, d_in, fl_gs);
                } else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (use_fl8_avx2) {
                    acc = nqf_cpu_flute8_dot_row_avx2(w_row, s_row, fl_lut_ptr, x_col, d_in, fl_gs);
                } else if (use_fl2_avx2) {
                    acc = nqf_cpu_flute2_dot_row_avx2(w_row, s_row, fl_lut_ptr, x_col, d_in, fl_gs);
                } else
#endif
                {
                    acc = (float) nqf_cpu_flute_dot_row(w_row, s_row, fl_lut_ptr, x_col, d_in, fl_bits, fl_gs);
                }
                if (fl_rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * fl_l1->nb[1]);
                    acc += nqf_cpu_svdquant_epilogue_l1_f32(z_ptr, l1_row, fl_rank);
                }
                if (rp_e) {
                    acc += nqf_cpu_csr_row_dot(rp_e, csr_ci, csr_v16, csr_v32, csr_f16, csr_nnz, d_in, x_col, r);
                }
                if (bias_e) {
                    acc += bias_e[r];
                }
                y_out[r - y_row_off] = acc;
            }
        } else {
            const char * p_e = (const char *) qt_packed->data + (size_t) e * qt_packed->nb[2];
            const char * s_e = (const char *) qt_scales->data + (size_t) e * qt_scales->nb[2];
            const char * i_e = (const char *) qt_init->data   + (size_t) e * qt_init->nb[2];
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * qt_packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * qt_scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * qt_init->nb[1]);
                float acc;
#if defined(__AVX512F__)
                if (use_qt_avx512) {
                    acc = nqf_cpu_qtip_r4_dot_row_avx512(p_row, s_row, i_row, qt_cb_ptr, x_col, d_in, qt_L, qt_gs);
                } else
#elif defined(__AVX2__) && defined(__FMA__)
                if (use_qt_avx2) {
                    acc = nqf_cpu_qtip_r4_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_col, d_in, qt_L, qt_gs);
                } else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (use_qt_r6_avx2) {
                    acc = nqf_cpu_qtip_r6_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_col, d_in, qt_L, qt_gs);
                } else if (use_qt_r8_avx2) {
                    acc = nqf_cpu_qtip_r8_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_col, d_in, qt_L, qt_gs);
                } else if (use_qt_r2_avx2) {
                    acc = nqf_cpu_qtip_r2_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_col, d_in, qt_L, qt_gs);
                } else
#endif
                {
                    acc = (float) nqf_cpu_qtip_dot_row(p_row, s_row, i_row, qt_cb_ptr, x_col, d_in, qt_L, qt_R, qt_gs);
                }
                if (rp_e) {
                    acc += nqf_cpu_csr_row_dot(rp_e, csr_ci, csr_v16, csr_v32, csr_f16, csr_nnz, d_in, x_col, r);
                }
                if (bias_e) {
                    acc += bias_e[r];
                }
                y_out[r - y_row_off] = acc;
            }
        }
    }

    void compute_batch_rows(
            const ggml_compute_params * params,
            int32_t e,
            int32_t se_slot,
            int32_t cnt,
            const float * const * x_ptrs,
            int64_t r0,
            int64_t r1,
            float * const * y_ptrs,
            int64_t y_row_off,
            const float * z_batch,
            std::vector<uint8_t> & se_qbuf,
            std::vector<float> & se_ybuf,
            const uint8_t * pre_se_qbuf) const {
        if (se_slot >= 0) {
            const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(se_weights->type);
            const ggml_vec_dot_t vec_dot      = traits->vec_dot;
            const enum ggml_type vec_dot_type = traits->vec_dot_type;
            const size_t row_sz               = ggml_row_size(vec_dot_type, d_in);
            const void * x_dot_ptrs[NQF_CPU_MAX_BATCH];
            const bool need_q = (vec_dot_type != GGML_TYPE_F32);
            const uint8_t * qbuf_ptr = nullptr;
            if (need_q) {
                if (pre_se_qbuf) {
                    qbuf_ptr = pre_se_qbuf;
                } else {
                    se_qbuf.resize((size_t) cnt * row_sz);
                    const ggml_from_float_t from_float = ggml_get_type_traits_cpu(vec_dot_type)->from_float;
                    for (int32_t j = 0; j < cnt; ++j) {
                        from_float(x_ptrs[j], se_qbuf.data() + (size_t) j * row_sz, d_in);
                    }
                    qbuf_ptr = se_qbuf.data();
                }
                for (int32_t j = 0; j < cnt; ++j) {
                    x_dot_ptrs[j] = qbuf_ptr + (size_t) j * row_sz;
                }
            } else {
                for (int32_t j = 0; j < cnt; ++j) {
                    x_dot_ptrs[j] = x_ptrs[j];
                }
            }
            const char * se_base = (const char *) se_weights->data + (size_t) se_slot * se_weights->nb[2];
#if defined(GGML_USE_LLAMAFILE)
            if (cnt >= 4 && need_q && (d_in % ggml_blck_size(se_weights->type)) == 0) {
                const int64_t nr = r1 - r0;
                se_ybuf.resize((size_t) nr * (size_t) cnt);
                ggml_compute_params p1t = *params;
                p1t.ith        = 0;
                p1t.nth        = 1;
                p1t.threadpool = nullptr;
                if (llamafile_sgemm(
                        &p1t,
                        nr,
                        cnt,
                        d_in / ggml_blck_size(se_weights->type),
                        se_base + (size_t) r0 * se_weights->nb[1],
                        se_weights->nb[1] / ggml_type_size(se_weights->type),
                        qbuf_ptr,
                        row_sz / ggml_type_size(vec_dot_type),
                        se_ybuf.data(),
                        nr,
                        se_weights->type,
                        vec_dot_type,
                        GGML_TYPE_F32)) {
                    for (int32_t j = 0; j < cnt; ++j) {
                        memcpy(y_ptrs[j] + (r0 - y_row_off), se_ybuf.data() + (size_t) j * (size_t) nr, (size_t) nr * sizeof(float));
                    }
                    return;
                }
            }
#endif
            for (int64_t r = r0; r < r1; ++r) {
                const char * w_row = se_base + (size_t) r * se_weights->nb[1];
                for (int32_t j = 0; j < cnt; ++j) {
                    vec_dot((int) d_in, &y_ptrs[j][r - y_row_off], 0, w_row, 0, x_dot_ptrs[j], 0, 1);
                }
            }
            return;
        }

        const int32_t * rp_e   = csr_rp ? (csr_rp + (int64_t) e * d_out) : nullptr;
        const float   * bias_e = bias_tbl ? (const float *) ((const char *) bias_tbl->data + (size_t) e * bias_tbl->nb[1]) : nullptr;

        if (is_flute) {
            const char * p_e  = (const char *) fl_packed->data + (size_t) e * fl_packed->nb[2];
            const char * s_e  = (const char *) fl_scales->data + (size_t) e * fl_scales->nb[2];
            const char * l1_e = (fl_rank > 0) ? ((const char *) fl_l1->data + (size_t) e * fl_l1->nb[2]) : nullptr;

            float l1_f32_stack[64];
            std::vector<float> l1_f32_vec;
            float * l1_f32 = (fl_rank <= 64) ? l1_f32_stack : (l1_f32_vec.resize((size_t) fl_rank), l1_f32_vec.data());

            auto write_fl_row = [&](int64_t r, const float * res) {
                const float bval = bias_e ? bias_e[r] : 0.0f;
                float out_tmp[NQF_CPU_MAX_BATCH];
                for (int32_t j = 0; j < cnt; ++j) {
                    out_tmp[j] = res[j] + bval;
                }
                if (fl_rank > 0) {
                    const ggml_fp16_t * l1_row = (const ggml_fp16_t *) (l1_e + (size_t) r * fl_l1->nb[1]);
                    if (cnt == 1) {
                        out_tmp[0] += nqf_cpu_svdquant_epilogue_l1_f32(z_batch, l1_row, fl_rank);
                    } else {
                        for (int32_t k = 0; k < fl_rank; ++k) {
                            l1_f32[k] = GGML_CPU_FP16_TO_FP32(l1_row[k]);
                        }
                        for (int32_t j = 0; j < cnt; ++j) {
                            const float * zj = z_batch + (size_t) j * (size_t) fl_rank;
                            float s = 0.0f;
                            for (int32_t k = 0; k < fl_rank; ++k) {
                                s += l1_f32[k] * zj[k];
                            }
                            out_tmp[j] += s;
                        }
                    }
                }
                if (rp_e) {
                    const int32_t p0 = rp_e[r];
                    const int32_t p1 = rp_e[r + 1];
                    if (p0 < p1) {
                        GGML_ASSERT(p0 >= 0 && (int64_t) p1 <= csr_nnz);
                        for (int32_t p = p0; p < p1; ++p) {
                            const int32_t c = csr_ci[p];
                            GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
                            const float v = csr_f16 ? GGML_CPU_FP16_TO_FP32(csr_v16[p]) : csr_v32[p];
                            for (int32_t j = 0; j < cnt; ++j) {
                                out_tmp[j] += v * x_ptrs[j][c];
                            }
                        }
                    }
                }
                for (int32_t j = 0; j < cnt; ++j) {
                    y_ptrs[j][r - y_row_off] = out_tmp[j];
                }
            };

#if defined(__AVX512F__)
            if ((use_fl_avx512 || use_fl6_avx512 || use_fl8_avx2) && cnt > 8 && fl_gs <= 1024) {
                const int64_t n_groups_fl = d_in / fl_gs;
                const int64_t grp_bytes   = ((int64_t) fl_gs * (int64_t) fl_bits) / 8;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, fl_gs, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * fl_packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * fl_scales->nb[1]);
                        const float sc = GGML_CPU_FP16_TO_FP32(s_row[g]);
                        if (use_fl_avx512) {
                            nqf_cpu_dequant_flute4_sep_grp_avx512(w_row + g * grp_bytes, sc, lut16_v, fl_gs, wbuf);
                        } else if (use_fl6_avx512) {
                            nqf_cpu_dequant_flute6_grp_avx512(w_row + g * grp_bytes, sc, lut6_0, lut6_1, lut6_2, lut6_3, fl_gs, wbuf);
                        } else {
                            nqf_cpu_dequant_flute8_grp_avx2(w_row + g * grp_bytes, sc, fl_lut_ptr, fl_gs, wbuf);
                        }
                    },
                    write_fl_row);
                return;
            }
#elif defined(__AVX2__) && defined(__FMA__)
            if ((use_fl_avx2 || use_fl6_avx2 || use_fl8_avx2) && cnt > 8 && fl_gs <= 1024) {
                const int64_t n_groups_fl = d_in / fl_gs;
                const int64_t grp_bytes   = ((int64_t) fl_gs * (int64_t) fl_bits) / 8;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, fl_gs, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * fl_packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * fl_scales->nb[1]);
                        const float sc = GGML_CPU_FP16_TO_FP32(s_row[g]);
                        if (use_fl_avx2) {
                            nqf_cpu_dequant_flute4_sep_grp_avx2(w_row + g * grp_bytes, sc, ptbl, lut_lo_v, lut_hi_v, fl_gs, wbuf);
                        } else if (use_fl6_avx2) {
                            nqf_cpu_dequant_flute6_grp_avx2(w_row + g * grp_bytes, sc, fl_lut_ptr, fl_gs, wbuf);
                        } else {
                            nqf_cpu_dequant_flute8_grp_avx2(w_row + g * grp_bytes, sc, fl_lut_ptr, fl_gs, wbuf);
                        }
                    },
                    write_fl_row);
                return;
            }
#endif
#if defined(__AVX2__) && defined(__FMA__)
            if (use_fl2_avx2 && cnt > 8 && fl_gs <= 1024) {
                const int64_t n_groups_fl = d_in / fl_gs;
                const int64_t grp_bytes   = fl_gs / 4;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_fl, fl_gs, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * fl_packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * fl_scales->nb[1]);
                        nqf_cpu_dequant_flute2_grp_avx2(w_row + g * grp_bytes, GGML_CPU_FP16_TO_FP32(s_row[g]), fl_lut_ptr, fl_gs, wbuf);
                    },
                    write_fl_row);
                return;
            }
#endif
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * w_row = (const uint8_t *)     (p_e + (size_t) r * fl_packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * fl_scales->nb[1]);
                float res[NQF_CPU_MAX_BATCH];
#if defined(__AVX512F__)
                if (use_fl_avx512) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_flute4_sep_dot_row_avx512(w_row, s_row, lut16_v, x_ptrs[j0], d_in, fl_gs); break;
                            case 2: nqf_cpu_flute4_sep_dot_row_multi_avx512<2>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 3: nqf_cpu_flute4_sep_dot_row_multi_avx512<3>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 4: nqf_cpu_flute4_sep_dot_row_multi_avx512<4>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 5: nqf_cpu_flute4_sep_dot_row_multi_avx512<5>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 6: nqf_cpu_flute4_sep_dot_row_multi_avx512<6>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 7: nqf_cpu_flute4_sep_dot_row_multi_avx512<7>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            default: nqf_cpu_flute4_sep_dot_row_multi_avx512<8>(w_row, s_row, lut16_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                        }
                    }
                } else
#elif defined(__AVX2__) && defined(__FMA__)
                if (use_fl_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_flute4_sep_dot_row_avx2(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs[j0], d_in, fl_gs); break;
                            case 2: nqf_cpu_flute4_sep_dot_row_multi_avx2<2>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 3: nqf_cpu_flute4_sep_dot_row_multi_avx2<3>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 4: nqf_cpu_flute4_sep_dot_row_multi_avx2<4>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 5: nqf_cpu_flute4_sep_dot_row_multi_avx2<5>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 6: nqf_cpu_flute4_sep_dot_row_multi_avx2<6>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 7: nqf_cpu_flute4_sep_dot_row_multi_avx2<7>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            default: nqf_cpu_flute4_sep_dot_row_multi_avx2<8>(w_row, s_row, ptbl, lut_lo_v, lut_hi_v, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                        }
                    }
                } else
#endif
#if defined(__AVX512F__)
                if (use_fl6_avx512) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_flute6_dot_row_avx512(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs[j0], d_in, fl_gs); break;
                            case 2: nqf_cpu_flute6_dot_row_multi_avx512<2>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 3: nqf_cpu_flute6_dot_row_multi_avx512<3>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 4: nqf_cpu_flute6_dot_row_multi_avx512<4>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 5: nqf_cpu_flute6_dot_row_multi_avx512<5>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 6: nqf_cpu_flute6_dot_row_multi_avx512<6>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 7: nqf_cpu_flute6_dot_row_multi_avx512<7>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            default: nqf_cpu_flute6_dot_row_multi_avx512<8>(w_row, s_row, lut6_0, lut6_1, lut6_2, lut6_3, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                        }
                    }
                } else
#elif defined(__AVX2__) && defined(__FMA__)
                if (use_fl6_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_flute6_dot_row_avx2(w_row, s_row, fl_lut_ptr, x_ptrs[j0], d_in, fl_gs); break;
                            case 2: nqf_cpu_flute6_dot_row_multi_avx2<2>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 3: nqf_cpu_flute6_dot_row_multi_avx2<3>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 4: nqf_cpu_flute6_dot_row_multi_avx2<4>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 5: nqf_cpu_flute6_dot_row_multi_avx2<5>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 6: nqf_cpu_flute6_dot_row_multi_avx2<6>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 7: nqf_cpu_flute6_dot_row_multi_avx2<7>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            default: nqf_cpu_flute6_dot_row_multi_avx2<8>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                        }
                    }
                } else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (use_fl8_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_flute8_dot_row_avx2(w_row, s_row, fl_lut_ptr, x_ptrs[j0], d_in, fl_gs); break;
                            case 2: nqf_cpu_flute8_dot_row_multi_avx2<2>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 3: nqf_cpu_flute8_dot_row_multi_avx2<3>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 4: nqf_cpu_flute8_dot_row_multi_avx2<4>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 5: nqf_cpu_flute8_dot_row_multi_avx2<5>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 6: nqf_cpu_flute8_dot_row_multi_avx2<6>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 7: nqf_cpu_flute8_dot_row_multi_avx2<7>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            default: nqf_cpu_flute8_dot_row_multi_avx2<8>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                        }
                    }
                } else if (use_fl2_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_flute2_dot_row_avx2(w_row, s_row, fl_lut_ptr, x_ptrs[j0], d_in, fl_gs); break;
                            case 2: nqf_cpu_flute2_dot_row_multi_avx2<2>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 3: nqf_cpu_flute2_dot_row_multi_avx2<3>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 4: nqf_cpu_flute2_dot_row_multi_avx2<4>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 5: nqf_cpu_flute2_dot_row_multi_avx2<5>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 6: nqf_cpu_flute2_dot_row_multi_avx2<6>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            case 7: nqf_cpu_flute2_dot_row_multi_avx2<7>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                            default: nqf_cpu_flute2_dot_row_multi_avx2<8>(w_row, s_row, fl_lut_ptr, x_ptrs + j0, d_in, fl_gs, res + j0); break;
                        }
                    }
                } else
#endif
                {
                    for (int32_t j = 0; j < cnt; ++j) {
                        res[j] = (float) nqf_cpu_flute_dot_row(w_row, s_row, fl_lut_ptr, x_ptrs[j], d_in, fl_bits, fl_gs);
                    }
                }
                write_fl_row(r, res);
            }
        } else {
            const char * p_e = (const char *) qt_packed->data + (size_t) e * qt_packed->nb[2];
            const char * s_e = (const char *) qt_scales->data + (size_t) e * qt_scales->nb[2];
            const char * i_e = (const char *) qt_init->data   + (size_t) e * qt_init->nb[2];

            auto write_qt_row = [&](int64_t r, const float * res) {
                const float bval = bias_e ? bias_e[r] : 0.0f;
                float out_tmp[NQF_CPU_MAX_BATCH];
                for (int32_t j = 0; j < cnt; ++j) {
                    out_tmp[j] = res[j] + bval;
                }
                if (rp_e) {
                    const int32_t p0 = rp_e[r];
                    const int32_t p1 = rp_e[r + 1];
                    if (p0 < p1) {
                        GGML_ASSERT(p0 >= 0 && (int64_t) p1 <= csr_nnz);
                        for (int32_t p = p0; p < p1; ++p) {
                            const int32_t c = csr_ci[p];
                            GGML_ASSERT(c >= 0 && (int64_t) c < d_in);
                            const float v = csr_f16 ? GGML_CPU_FP16_TO_FP32(csr_v16[p]) : csr_v32[p];
                            for (int32_t j = 0; j < cnt; ++j) {
                                out_tmp[j] += v * x_ptrs[j][c];
                            }
                        }
                    }
                }
                for (int32_t j = 0; j < cnt; ++j) {
                    y_ptrs[j][r - y_row_off] = out_tmp[j];
                }
            };

#if defined(__AVX2__) && defined(__FMA__)
            if ((qt_R == 4 || qt_R == 2 || qt_R == 6 || qt_R == 8) && qt_L <= 12 && (qt_gs % 16) == 0 && cnt >= 4 && qt_gs <= 1024) {
                const int64_t  n_groups_qt = d_in / qt_gs;
                const uint32_t state_mask  = (1u << (unsigned) qt_L) - 1u;
                const int64_t  grp_bytes   = ((int64_t) qt_gs * (int64_t) qt_R) / 8;
                nqf_cpu_run_tiled_rows_simd(
                    r0, r1, n_groups_qt, qt_gs, x_ptrs, cnt,
                    [&](int64_t r, int64_t g, float * wbuf) {
                        const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * qt_packed->nb[1]);
                        const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * qt_scales->nb[1]);
                        const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * qt_init->nb[1]);
                        const float    sc   = GGML_CPU_FP16_TO_FP32(s_row[g]);
                        const uint32_t init = ((uint32_t) i_row[g]) & state_mask;
                        if (qt_R == 4) {
                            nqf_cpu_dequant_qtip_r4_grp_avx2(p_row + g * grp_bytes, sc, init, qt_cb_ptr, state_mask, qt_gs, wbuf);
                        } else if (qt_R == 2) {
                            nqf_cpu_dequant_qtip_r2_grp_avx2(p_row + g * grp_bytes, sc, init, qt_cb_ptr, state_mask, qt_gs, wbuf);
                        } else if (qt_R == 6) {
                            nqf_cpu_dequant_qtip_r6_grp_avx2(p_row + g * grp_bytes, sc, init, qt_cb_ptr, state_mask, qt_gs, wbuf);
                        } else {
                            nqf_cpu_dequant_qtip_r8_grp_avx2(p_row + g * grp_bytes, sc, init, qt_cb_ptr, state_mask, qt_gs, wbuf);
                        }
                    },
                    write_qt_row);
                return;
            }
#endif
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t     * p_row = (const uint8_t *)     (p_e + (size_t) r * qt_packed->nb[1]);
                const ggml_fp16_t * s_row = (const ggml_fp16_t *) (s_e + (size_t) r * qt_scales->nb[1]);
                const uint16_t    * i_row = (const uint16_t *)    (i_e + (size_t) r * qt_init->nb[1]);
                float res[NQF_CPU_MAX_BATCH];
#if defined(__AVX512F__)
                if (use_qt_avx512) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_qtip_r4_dot_row_avx512(p_row, s_row, i_row, qt_cb_ptr, x_ptrs[j0], d_in, qt_L, qt_gs); break;
                            case 2: nqf_cpu_qtip_r4_dot_row_multi_avx512<2>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 3: nqf_cpu_qtip_r4_dot_row_multi_avx512<3>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 4: nqf_cpu_qtip_r4_dot_row_multi_avx512<4>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 5: nqf_cpu_qtip_r4_dot_row_multi_avx512<5>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 6: nqf_cpu_qtip_r4_dot_row_multi_avx512<6>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 7: nqf_cpu_qtip_r4_dot_row_multi_avx512<7>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            default: nqf_cpu_qtip_r4_dot_row_multi_avx512<8>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                        }
                    }
                } else
#elif defined(__AVX2__) && defined(__FMA__)
                if (use_qt_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_qtip_r4_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_ptrs[j0], d_in, qt_L, qt_gs); break;
                            case 2: nqf_cpu_qtip_r4_dot_row_multi_avx2<2>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 3: nqf_cpu_qtip_r4_dot_row_multi_avx2<3>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 4: nqf_cpu_qtip_r4_dot_row_multi_avx2<4>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 5: nqf_cpu_qtip_r4_dot_row_multi_avx2<5>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 6: nqf_cpu_qtip_r4_dot_row_multi_avx2<6>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 7: nqf_cpu_qtip_r4_dot_row_multi_avx2<7>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            default: nqf_cpu_qtip_r4_dot_row_multi_avx2<8>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                        }
                    }
                } else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (use_qt_r6_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_qtip_r6_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_ptrs[j0], d_in, qt_L, qt_gs); break;
                            case 2: nqf_cpu_qtip_r6_dot_row_multi_avx2<2>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 3: nqf_cpu_qtip_r6_dot_row_multi_avx2<3>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 4: nqf_cpu_qtip_r6_dot_row_multi_avx2<4>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 5: nqf_cpu_qtip_r6_dot_row_multi_avx2<5>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 6: nqf_cpu_qtip_r6_dot_row_multi_avx2<6>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 7: nqf_cpu_qtip_r6_dot_row_multi_avx2<7>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            default: nqf_cpu_qtip_r6_dot_row_multi_avx2<8>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                        }
                    }
                } else if (use_qt_r8_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_qtip_r8_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_ptrs[j0], d_in, qt_L, qt_gs); break;
                            case 2: nqf_cpu_qtip_r8_dot_row_multi_avx2<2>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 3: nqf_cpu_qtip_r8_dot_row_multi_avx2<3>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 4: nqf_cpu_qtip_r8_dot_row_multi_avx2<4>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 5: nqf_cpu_qtip_r8_dot_row_multi_avx2<5>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 6: nqf_cpu_qtip_r8_dot_row_multi_avx2<6>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 7: nqf_cpu_qtip_r8_dot_row_multi_avx2<7>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            default: nqf_cpu_qtip_r8_dot_row_multi_avx2<8>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                        }
                    }
                } else if (use_qt_r2_avx2) {
                    for (int32_t j0 = 0; j0 < cnt; j0 += 8) {
                        const int32_t k = MIN(8, cnt - j0);
                        switch (k) {
                            case 1: res[j0] = nqf_cpu_qtip_r2_dot_row_avx2(p_row, s_row, i_row, qt_cb_ptr, x_ptrs[j0], d_in, qt_L, qt_gs); break;
                            case 2: nqf_cpu_qtip_r2_dot_row_multi_avx2<2>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 3: nqf_cpu_qtip_r2_dot_row_multi_avx2<3>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 4: nqf_cpu_qtip_r2_dot_row_multi_avx2<4>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 5: nqf_cpu_qtip_r2_dot_row_multi_avx2<5>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 6: nqf_cpu_qtip_r2_dot_row_multi_avx2<6>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            case 7: nqf_cpu_qtip_r2_dot_row_multi_avx2<7>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                            default: nqf_cpu_qtip_r2_dot_row_multi_avx2<8>(p_row, s_row, i_row, qt_cb_ptr, x_ptrs + j0, d_in, qt_L, qt_gs, res + j0); break;
                        }
                    }
                } else
#endif
                {
                    for (int32_t j = 0; j < cnt; ++j) {
                        res[j] = (float) nqf_cpu_qtip_dot_row(p_row, s_row, i_row, qt_cb_ptr, x_ptrs[j], d_in, qt_L, qt_R, qt_gs);
                    }
                }
                write_qt_row(r, res);
            }
        }
    }
};

struct nqf_cpu_moe_batch {
    int32_t expert;
    int32_t count;
    int64_t pairs[NQF_CPU_MAX_BATCH];
};

static void nqf_cpu_build_moe_batches(
        const ggml_tensor * ids,
        int64_t n_expert,
        int64_t n_used,
        int64_t n_tok,
        std::vector<nqf_cpu_moe_batch> & batches,
        std::vector<int64_t> & skipped_pairs) {
    int32_t counts_stack[256];
    int32_t offsets_stack[256];
    std::vector<int32_t> counts_vec, offsets_vec;
    int32_t * counts  = (n_expert <= 256) ? counts_stack  : (counts_vec.resize((size_t) n_expert),  counts_vec.data());
    int32_t * offsets = (n_expert <= 256) ? offsets_stack : (offsets_vec.resize((size_t) n_expert), offsets_vec.data());
    memset(counts, 0, (size_t) n_expert * sizeof(int32_t));

    int64_t total = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
            if (e < 0 || e >= n_expert) {
                skipped_pairs.push_back(t * n_used + s);
                continue;
            }
            counts[e]++;
            total++;
        }
    }

    int32_t run = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        offsets[e] = run;
        run += counts[e];
    }

    int64_t grp_stack[512];
    std::vector<int64_t> grp_vec;
    int64_t * grp = (total <= 512) ? grp_stack : (grp_vec.resize((size_t) total), grp_vec.data());

    int32_t cur_stack[256];
    std::vector<int32_t> cur_vec;
    int32_t * cur = (n_expert <= 256) ? cur_stack : (cur_vec.resize((size_t) n_expert), cur_vec.data());
    memcpy(cur, offsets, (size_t) n_expert * sizeof(int32_t));

    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
            if (e < 0 || e >= n_expert) {
                continue;
            }
            grp[cur[e]++] = t * n_used + s;
        }
    }

    batches.reserve((size_t) (total / 4 + n_expert));
    for (int64_t e = 0; e < n_expert; ++e) {
        const int32_t c = counts[e];
        const int64_t * gp = grp + offsets[e];
        for (int32_t off = 0; off < c; off += NQF_CPU_MAX_BATCH) {
            nqf_cpu_moe_batch b{};
            b.expert = (int32_t) e;
            b.count  = (c - off >= NQF_CPU_MAX_BATCH) ? NQF_CPU_MAX_BATCH : (c - off);
            for (int32_t j = 0; j < b.count; ++j) {
                b.pairs[j] = gp[off + j];
            }
            batches.push_back(b);
        }
    }
}

void ggml_compute_forward_moe_overlay_fused(
        const ggml_compute_params * params,
        ggml_tensor * base,
        ggml_tensor * csr,
        const ggml_tensor * bias_tbl,
        const ggml_tensor * se_ids,
        const ggml_tensor * se_weights,
        ggml_tensor * dst) {
    const bool is_flute = (base->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
    GGML_ASSERT(is_flute || base->op == GGML_OP_QTIP_MUL_MAT_ID);

    const ggml_tensor * x   = is_flute ? base->src[3] : base->src[4];
    const ggml_tensor * ids = is_flute ? base->src[4] : base->src[5];

    const int64_t d_in   = x->ne[0];
    const int64_t d_out  = dst->ne[0];
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    const int64_t n_x    = x->ne[1];

    GGML_ASSERT(x != nullptr && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids != nullptr && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
    GGML_ASSERT(dst != nullptr && dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));

    nqf_cpu_moe_proj_desc proj;
    proj.init(base, csr, bias_tbl, se_ids, se_weights, d_in, d_out);

    const int ith = params->ith;
    const int nth = params->nth;

    if (n_used == 1 && n_tok == 1) {
        const int64_t dr = (d_out + nth - 1) / nth;
        const int64_t r0 = dr * ith;
        const int64_t r1 = MIN(r0 + dr, d_out);
        if (r0 >= r1) {
            return;
        }
        const int32_t e = *(const int32_t *) ids->data;
        float * y_col = (float *) dst->data;
        if (e < 0 || e >= proj.n_expert) {
            memset(y_col + r0, 0, (size_t) (r1 - r0) * sizeof(float));
            return;
        }
        const float * x_col = (const float *) x->data;
        const int32_t se_slot = proj.find_se_slot(e);

        float z_stack[64];
        std::vector<float> z_vec;
        float * z_ptr = nullptr;
        if (se_slot < 0 && proj.is_flute && proj.fl_rank > 0) {
            z_ptr = (proj.fl_rank <= 64) ? z_stack : (z_vec.resize((size_t) proj.fl_rank), z_vec.data());
            const char * l2_e = (const char *) proj.fl_l2->data + (size_t) e * proj.fl_l2->nb[2];
            nqf_cpu_svdquant_proj_l2_vec_f32(x_col, l2_e, proj.fl_l2->nb[1], d_in, proj.fl_rank, z_ptr);
        }
        proj.compute_single_rows(x_col, e, se_slot, r0, r1, y_col, 0, z_ptr, nullptr);
        return;
    }

    std::vector<nqf_cpu_moe_batch> batches;
    std::vector<int64_t> skipped_pairs;
    nqf_cpu_build_moe_batches(ids, proj.n_expert, n_used, n_tok, batches, skipped_pairs);

    for (size_t si = (size_t) ith; si < skipped_pairs.size(); si += (size_t) nth) {
        const int64_t pair = skipped_pairs[si];
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        memset((char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2], 0, (size_t) d_out * sizeof(float));
    }

    const int64_t n_batches = (int64_t) batches.size();
    if (n_batches == 0) {
        return;
    }

    auto batch_cost = [&](const nqf_cpu_moe_batch & bat) -> int64_t {
        if (proj.find_se_slot(bat.expert) >= 0) {
            return (int64_t) ((bat.count >= 4) ? (2 + (bat.count + 1) / 2) : (bat.count * 2));
        }
        return (int64_t) ((proj.is_flute ? 4 : 12) + bat.count);
    };

    int64_t total_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        total_work += d_out * batch_cost(batches[(size_t) bi]);
    }
    const int64_t t0 = (total_work * ith) / nth;
    const int64_t t1 = (total_work * (ith + 1)) / nth;

    float z_stack[64 * NQF_CPU_MAX_BATCH];
    std::vector<float> z_vec;
    float * z_batch = nullptr;
    if (proj.is_flute && proj.fl_rank > 0) {
        const size_t need = (size_t) NQF_CPU_MAX_BATCH * (size_t) proj.fl_rank;
        z_batch = (need <= sizeof(z_stack) / sizeof(z_stack[0])) ? z_stack : (z_vec.resize(need), z_vec.data());
    }

    std::vector<uint8_t> se_qbuf;
    std::vector<float>   se_ybuf;
    int64_t base_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        const auto &  bat  = batches[(size_t) bi];
        const int64_t cost = batch_cost(bat);
        const int64_t b_w  = d_out * cost;
        const int64_t b0   = base_work;
        base_work += b_w;
        if (b0 + b_w <= t0 || b0 >= t1) {
            continue;
        }
        const int64_t r0 = (t0 <= b0) ? 0 : MIN(d_out, (t0 - b0 + cost - 1) / cost);
        const int64_t r1 = (t1 <= b0) ? 0 : MIN(d_out, (t1 - b0 + cost - 1) / cost);
        if (r0 >= r1) {
            continue;
        }
        const int32_t e       = bat.expert;
        const int32_t cnt     = bat.count;
        const int32_t se_slot = proj.find_se_slot(e);

        const float * x_ptrs[NQF_CPU_MAX_BATCH];
        float       * y_ptrs[NQF_CPU_MAX_BATCH];
        for (int32_t j = 0; j < cnt; ++j) {
            const int64_t pair = bat.pairs[j];
            const int64_t s    = pair % n_used;
            const int64_t t    = pair / n_used;
            const int64_t ix1  = s % n_x;
            x_ptrs[j] = (const float *) ((const char *) x->data + (size_t) ix1 * x->nb[1] + (size_t) t * x->nb[2]);
            y_ptrs[j] = (float *)       ((char *) dst->data     + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]);
        }

        if (se_slot < 0 && proj.is_flute && proj.fl_rank > 0) {
            const char * l2_e = (const char *) proj.fl_l2->data + (size_t) e * proj.fl_l2->nb[2];
            for (int32_t j = 0; j < cnt; ++j) {
                nqf_cpu_svdquant_proj_l2_vec_f32(x_ptrs[j], l2_e, proj.fl_l2->nb[1], d_in, proj.fl_rank, z_batch + (size_t) j * (size_t) proj.fl_rank);
            }
        }
        proj.compute_batch_rows(params, e, se_slot, cnt, x_ptrs, r0, r1, y_ptrs, 0, z_batch, se_qbuf, se_ybuf, nullptr);
    }
}

void ggml_compute_forward_moe_gate_up_swiglu_fused(
        const ggml_compute_params * params,
        ggml_tensor * gate_base,
        ggml_tensor * gate_csr,
        const ggml_tensor * gate_bias,
        const ggml_tensor * gate_se_ids,
        const ggml_tensor * gate_se_weights,
        ggml_tensor * up_base,
        ggml_tensor * up_csr,
        const ggml_tensor * up_bias,
        const ggml_tensor * up_se_ids,
        const ggml_tensor * up_se_weights,
        ggml_tensor * dst) {
    const bool g_is_flute = (gate_base->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
    const ggml_tensor * x   = g_is_flute ? gate_base->src[3] : gate_base->src[4];
    const ggml_tensor * ids = g_is_flute ? gate_base->src[4] : gate_base->src[5];

    const int64_t d_in   = x->ne[0];
    const int64_t d_out  = dst->ne[0];
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    const int64_t n_x    = x->ne[1];

    GGML_ASSERT(x != nullptr && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids != nullptr && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
    GGML_ASSERT(dst != nullptr && dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));

    nqf_cpu_moe_proj_desc gate, up;
    gate.init(gate_base, gate_csr, gate_bias, gate_se_ids, gate_se_weights, d_in, d_out);
    up.init(up_base, up_csr, up_bias, up_se_ids, up_se_weights, d_in, d_out);
    GGML_ASSERT(gate.n_expert == up.n_expert);

    const int ith = params->ith;
    const int nth = params->nth;

    if (n_used == 1 && n_tok == 1) {
        const int64_t dr = (d_out + nth - 1) / nth;
        const int64_t r0 = dr * ith;
        const int64_t r1 = MIN(r0 + dr, d_out);
        if (r0 >= r1) {
            return;
        }
        const int32_t e = *(const int32_t *) ids->data;
        float * y_col = (float *) dst->data;
        if (e < 0 || e >= gate.n_expert) {
            memset(y_col + r0, 0, (size_t) (r1 - r0) * sizeof(float));
            return;
        }
        const float * x_col = (const float *) x->data;
        const int32_t g_se = gate.find_se_slot(e);
        const int32_t u_se = up.find_se_slot(e);

        uint8_t x_qstack[8192];
        std::vector<uint8_t> x_qvec;
        const void * g_se_x = nullptr;
        const void * u_se_x = nullptr;
        if (g_se >= 0) {
            const enum ggml_type vdt = ggml_get_type_traits_cpu(gate.se_weights->type)->vec_dot_type;
            if (vdt != GGML_TYPE_F32) {
                const size_t row_sz = ggml_row_size(vdt, d_in);
                uint8_t * qbuf = (row_sz <= sizeof(x_qstack)) ? x_qstack : (x_qvec.resize(row_sz), x_qvec.data());
                ggml_get_type_traits_cpu(vdt)->from_float(x_col, qbuf, d_in);
                g_se_x = qbuf;
                if (u_se >= 0 && ggml_get_type_traits_cpu(up.se_weights->type)->vec_dot_type == vdt) {
                    u_se_x = qbuf;
                }
            } else {
                g_se_x = x_col;
            }
        }

        float zg_stack[64], zu_stack[64];
        std::vector<float> zg_vec, zu_vec;
        float * zg_ptr = nullptr;
        float * zu_ptr = nullptr;
        if (g_se < 0 && gate.is_flute && gate.fl_rank > 0) {
            zg_ptr = (gate.fl_rank <= 64) ? zg_stack : (zg_vec.resize((size_t) gate.fl_rank), zg_vec.data());
            const char * l2_e = (const char *) gate.fl_l2->data + (size_t) e * gate.fl_l2->nb[2];
            nqf_cpu_svdquant_proj_l2_vec_f32(x_col, l2_e, gate.fl_l2->nb[1], d_in, gate.fl_rank, zg_ptr);
        }
        if (u_se < 0 && up.is_flute && up.fl_rank > 0) {
            zu_ptr = (up.fl_rank <= 64) ? zu_stack : (zu_vec.resize((size_t) up.fl_rank), zu_vec.data());
            const char * l2_e = (const char *) up.fl_l2->data + (size_t) e * up.fl_l2->nb[2];
            nqf_cpu_svdquant_proj_l2_vec_f32(x_col, l2_e, up.fl_l2->nb[1], d_in, up.fl_rank, zu_ptr);
        }

        constexpr int64_t R_TILE = 128;
        float g_buf[R_TILE];
        float u_buf[R_TILE];
        for (int64_t rt0 = r0; rt0 < r1; rt0 += R_TILE) {
            const int64_t rt1 = MIN(rt0 + R_TILE, r1);
            gate.compute_single_rows(x_col, e, g_se, rt0, rt1, g_buf, rt0, zg_ptr, g_se_x);
            up.compute_single_rows  (x_col, e, u_se, rt0, rt1, u_buf, rt0, zu_ptr, u_se_x);
            ggml_vec_swiglu_f32((int) (rt1 - rt0), y_col + rt0, g_buf, u_buf);
        }
        return;
    }

    std::vector<nqf_cpu_moe_batch> batches;
    std::vector<int64_t> skipped_pairs;
    nqf_cpu_build_moe_batches(ids, gate.n_expert, n_used, n_tok, batches, skipped_pairs);

    for (size_t si = (size_t) ith; si < skipped_pairs.size(); si += (size_t) nth) {
        const int64_t pair = skipped_pairs[si];
        const int64_t s    = pair % n_used;
        const int64_t t    = pair / n_used;
        memset((char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2], 0, (size_t) d_out * sizeof(float));
    }

    const int64_t n_batches = (int64_t) batches.size();
    if (n_batches == 0) {
        return;
    }

    auto batch_cost = [&](const nqf_cpu_moe_batch & bat) -> int64_t {
        const int64_t cg = (gate.find_se_slot(bat.expert) >= 0)
            ? (int64_t) ((bat.count >= 4) ? (2 + (bat.count + 1) / 2) : (bat.count * 2))
            : (int64_t) ((gate.is_flute ? 4 : 12) + bat.count);
        const int64_t cu = (up.find_se_slot(bat.expert) >= 0)
            ? (int64_t) ((bat.count >= 4) ? (2 + (bat.count + 1) / 2) : (bat.count * 2))
            : (int64_t) ((up.is_flute ? 4 : 12) + bat.count);
        return cg + cu;
    };

    int64_t total_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        total_work += d_out * batch_cost(batches[(size_t) bi]);
    }
    const int64_t t0 = (total_work * ith) / nth;
    const int64_t t1 = (total_work * (ith + 1)) / nth;

    float zg_stack[64 * NQF_CPU_MAX_BATCH], zu_stack[64 * NQF_CPU_MAX_BATCH];
    std::vector<float> zg_vec, zu_vec;
    float * zg_batch = nullptr;
    float * zu_batch = nullptr;
    if (gate.is_flute && gate.fl_rank > 0) {
        const size_t need = (size_t) NQF_CPU_MAX_BATCH * (size_t) gate.fl_rank;
        zg_batch = (need <= sizeof(zg_stack) / sizeof(zg_stack[0])) ? zg_stack : (zg_vec.resize(need), zg_vec.data());
    }
    if (up.is_flute && up.fl_rank > 0) {
        const size_t need = (size_t) NQF_CPU_MAX_BATCH * (size_t) up.fl_rank;
        zu_batch = (need <= sizeof(zu_stack) / sizeof(zu_stack[0])) ? zu_stack : (zu_vec.resize(need), zu_vec.data());
    }

    std::vector<uint8_t> shared_se_qbuf;
    std::vector<uint8_t> tmp_se_qbuf;
    std::vector<float>   se_ybuf;

    // 48 rows is divisible by both AVX-512 (4) and AVX2 (3) row tiles; 48*16*4 = 3 KiB per buffer (6 KiB total in L1D).
    constexpr int64_t R_TILE = 48;
    float g_tile[NQF_CPU_MAX_BATCH * R_TILE];
    float u_tile[NQF_CPU_MAX_BATCH * R_TILE];

    int64_t base_work = 0;
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        const auto &  bat  = batches[(size_t) bi];
        const int64_t cost = batch_cost(bat);
        const int64_t b_w  = d_out * cost;
        const int64_t b0   = base_work;
        base_work += b_w;
        if (b0 + b_w <= t0 || b0 >= t1) {
            continue;
        }
        const int64_t r0 = (t0 <= b0) ? 0 : MIN(d_out, (t0 - b0 + cost - 1) / cost);
        const int64_t r1 = (t1 <= b0) ? 0 : MIN(d_out, (t1 - b0 + cost - 1) / cost);
        if (r0 >= r1) {
            continue;
        }
        const int32_t e    = bat.expert;
        const int32_t cnt  = bat.count;
        const int32_t g_se = gate.find_se_slot(e);
        const int32_t u_se = up.find_se_slot(e);

        const float * x_ptrs[NQF_CPU_MAX_BATCH];
        float       * y_ptrs[NQF_CPU_MAX_BATCH];
        for (int32_t j = 0; j < cnt; ++j) {
            const int64_t pair = bat.pairs[j];
            const int64_t s    = pair % n_used;
            const int64_t t    = pair / n_used;
            const int64_t ix1  = s % n_x;
            x_ptrs[j] = (const float *) ((const char *) x->data + (size_t) ix1 * x->nb[1] + (size_t) t * x->nb[2]);
            y_ptrs[j] = (float *)       ((char *) dst->data     + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]);
        }

        const uint8_t * g_pre_q = nullptr;
        const uint8_t * u_pre_q = nullptr;
        if (g_se >= 0) {
            const enum ggml_type vdt = ggml_get_type_traits_cpu(gate.se_weights->type)->vec_dot_type;
            if (vdt != GGML_TYPE_F32) {
                const size_t row_sz = ggml_row_size(vdt, d_in);
                shared_se_qbuf.resize((size_t) cnt * row_sz);
                const ggml_from_float_t from_float = ggml_get_type_traits_cpu(vdt)->from_float;
                for (int32_t j = 0; j < cnt; ++j) {
                    from_float(x_ptrs[j], shared_se_qbuf.data() + (size_t) j * row_sz, d_in);
                }
                g_pre_q = shared_se_qbuf.data();
                if (u_se >= 0 && ggml_get_type_traits_cpu(up.se_weights->type)->vec_dot_type == vdt) {
                    u_pre_q = shared_se_qbuf.data();
                }
            }
        }

        if (g_se < 0 && gate.is_flute && gate.fl_rank > 0) {
            const char * l2_e = (const char *) gate.fl_l2->data + (size_t) e * gate.fl_l2->nb[2];
            for (int32_t j = 0; j < cnt; ++j) {
                nqf_cpu_svdquant_proj_l2_vec_f32(x_ptrs[j], l2_e, gate.fl_l2->nb[1], d_in, gate.fl_rank, zg_batch + (size_t) j * (size_t) gate.fl_rank);
            }
        }
        if (u_se < 0 && up.is_flute && up.fl_rank > 0) {
            const char * l2_e = (const char *) up.fl_l2->data + (size_t) e * up.fl_l2->nb[2];
            for (int32_t j = 0; j < cnt; ++j) {
                nqf_cpu_svdquant_proj_l2_vec_f32(x_ptrs[j], l2_e, up.fl_l2->nb[1], d_in, up.fl_rank, zu_batch + (size_t) j * (size_t) up.fl_rank);
            }
        }

        for (int64_t rt0 = r0; rt0 < r1; rt0 += R_TILE) {
            const int64_t rt1 = MIN(rt0 + R_TILE, r1);
            const int64_t nt  = rt1 - rt0;
            float * g_ptrs[NQF_CPU_MAX_BATCH];
            float * u_ptrs[NQF_CPU_MAX_BATCH];
            for (int32_t j = 0; j < cnt; ++j) {
                g_ptrs[j] = g_tile + (size_t) j * (size_t) nt;
                u_ptrs[j] = u_tile + (size_t) j * (size_t) nt;
            }
            gate.compute_batch_rows(params, e, g_se, cnt, x_ptrs, rt0, rt1, g_ptrs, rt0, zg_batch, tmp_se_qbuf, se_ybuf, g_pre_q);
            up.compute_batch_rows  (params, e, u_se, cnt, x_ptrs, rt0, rt1, u_ptrs, rt0, zu_batch, tmp_se_qbuf, se_ybuf, u_pre_q);
            for (int32_t j = 0; j < cnt; ++j) {
                ggml_vec_swiglu_f32((int) nt, y_ptrs[j] + rt0, g_ptrs[j], u_ptrs[j]);
            }
        }
    }
}

namespace {

typedef int32_t (*ggml_cpu_dynaexq_acquire_fn)(void *, int32_t, const int32_t *, int32_t, void **, int32_t *);
typedef void    (*ggml_cpu_dynaexq_release_fn)(void *, const int32_t *, int32_t);
typedef void    (*ggml_cpu_dynaexq_record_fn) (void *, int32_t, const int32_t *, int32_t);

struct ggml_cpu_dynaexq_hooks {
    ggml_cpu_dynaexq_acquire_fn acquire_slots;
    ggml_cpu_dynaexq_release_fn release_slots;
    ggml_cpu_dynaexq_record_fn  record_routing;
};

struct ggml_cpu_dynaexq_params {
    void                          * mgr;
    const ggml_cpu_dynaexq_hooks  * hooks;
    int32_t                         layer;
    int32_t                         hp_dtype;
    int32_t                         record_routing;
    int32_t                         reserved;
};

static inline float ggml_cpu_dynaexq_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t man  = b & 0x7u;
    if (exp == 0xFu && man == 0x7u) {
        return 0.0f;
    }
    float val = 0.0f;
    if (exp == 0u) {
        val = (float) man * (1.0f / 512.0f);
    } else {
        const float m = 1.0f + (float) man * 0.125f;
        val = std::ldexp(m, (int) exp - 7);
    }
    return sign ? -val : val;
}

} // namespace

void ggml_compute_forward_dynaexq_override_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }
    const ggml_tensor * y_floor = dst->src[0];
    const ggml_tensor * x       = dst->src[1];
    const ggml_tensor * ids     = dst->src[2];
    GGML_ASSERT(y_floor && x && ids);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && y_floor->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->nb[0] == sizeof(float) && y_floor->nb[0] == sizeof(float) && x->nb[0] == sizeof(float));

    const int64_t d_out  = dst->ne[0];
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    const int64_t d_in   = x->ne[0];
    const int64_t n_x    = x->ne[1];
    GGML_ASSERT(d_out > 0 && d_in > 0 && n_x > 0 && n_used % n_x == 0);

    if (dst->data != y_floor->data) {
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                const float * src_col = (const float *) ((const char *) y_floor->data + (size_t) s * y_floor->nb[1] + (size_t) t * y_floor->nb[2]);
                float       * dst_col = (float       *) ((char       *) dst->data     + (size_t) s * dst->nb[1]     + (size_t) t * dst->nb[2]);
                memcpy(dst_col, src_col, (size_t) d_out * sizeof(float));
            }
        }
    }

    ggml_cpu_dynaexq_params p{};
    static_assert(sizeof(p) <= GGML_MAX_OP_PARAMS, "ggml_cpu_dynaexq_params exceeds GGML_MAX_OP_PARAMS");
    memcpy(&p, dst->op_params, sizeof(p));
    if (!p.mgr || !p.hooks || !p.hooks->acquire_slots || !p.hooks->release_slots || n_used <= 0 || n_tok <= 0) {
        return;
    }

    std::vector<int32_t> tok_ids((size_t) n_used);
    std::vector<void *>  slot_ptrs((size_t) n_used, nullptr);
    std::vector<int32_t> slot_handles((size_t) n_used, -1);

    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            tok_ids[(size_t) s] = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
        }
        const int32_t hits = p.hooks->acquire_slots(
            p.mgr, p.layer, tok_ids.data(), (int32_t) n_used, slot_ptrs.data(), slot_handles.data());
        if (p.record_routing && p.hooks->record_routing) {
            p.hooks->record_routing(p.mgr, p.layer, tok_ids.data(), (int32_t) n_used);
        }
        if (hits > 0) {
            for (int64_t s = 0; s < n_used; ++s) {
                const void * sp = slot_ptrs[(size_t) s];
                if (!sp) {
                    continue;
                }
                const int64_t ix1   = s % n_x;
                const float * x_col = (const float *) ((const char *) x->data   + (size_t) ix1 * x->nb[1]   + (size_t) t * x->nb[2]);
                float       * y_col = (float       *) ((char       *) dst->data + (size_t) s   * dst->nb[1] + (size_t) t * dst->nb[2]);
                if (p.hp_dtype == 0) { // FP8_E4M3
                    const float   * scales = (const float   *) sp;
                    const uint8_t * codes  = (const uint8_t *) (scales + d_out);
                    for (int64_t r = 0; r < d_out; ++r) {
                        const uint8_t * row = codes + (size_t) r * (size_t) d_in;
                        double acc = 0.0;
                        for (int64_t k = 0; k < d_in; ++k) {
                            acc += (double) ggml_cpu_dynaexq_fp8_e4m3_to_f32(row[k]) * (double) x_col[k];
                        }
                        y_col[r] = (float) ((double) scales[r] * acc);
                    }
                } else if (p.hp_dtype == 3) { // F16
                    const ggml_fp16_t * w = (const ggml_fp16_t *) sp;
                    for (int64_t r = 0; r < d_out; ++r) {
                        const ggml_fp16_t * row = w + (size_t) r * (size_t) d_in;
                        double acc = 0.0;
                        for (int64_t k = 0; k < d_in; ++k) {
                            acc += (double) GGML_CPU_FP16_TO_FP32(row[k]) * (double) x_col[k];
                        }
                        y_col[r] = (float) acc;
                    }
                }
            }
            p.hooks->release_slots(p.mgr, slot_handles.data(), (int32_t) n_used);
        }
    }
}

static inline float ggml_cpu_read_f32_or_f16(const struct ggml_tensor * t, int64_t i0, int64_t i1) {
    const char * ptr = (const char *) t->data + (size_t) i0 * t->nb[0] + (size_t) i1 * t->nb[1];
    if (t->type == GGML_TYPE_F16) {
        return GGML_CPU_FP16_TO_FP32(*(const ggml_fp16_t *) ptr);
    }
    return *(const float *) ptr;
}

static inline float ggml_cpu_tucker_row_dot(
        const struct ggml_tensor * core, int64_t o, int64_t k, const float * z_row, int64_t r_in) {
    const char * row_ptr = (const char *) core->data + (size_t) o * core->nb[1] + (size_t) k * core->nb[2];
    if (core->type == GGML_TYPE_F16) {
        const ggml_fp16_t * w = (const ggml_fp16_t *) row_ptr;
        double acc = 0.0;
        for (int64_t i = 0; i < r_in; ++i) {
            acc += (double) GGML_CPU_FP16_TO_FP32(w[i]) * (double) z_row[i];
        }
        return (float) acc;
    }
    if (core->type == GGML_TYPE_F32) {
        const float * w = (const float *) row_ptr;
        double acc = 0.0;
        for (int64_t i = 0; i < r_in; ++i) {
            acc += (double) w[i] * (double) z_row[i];
        }
        return (float) acc;
    }
    if (core->type == GGML_TYPE_Q8_0) {
        const block_q8_0 * blocks = (const block_q8_0 *) row_ptr;
        const int64_t nb = r_in / QK8_0;
        double acc = 0.0;
        for (int64_t b = 0; b < nb; ++b) {
            const float d = GGML_CPU_FP16_TO_FP32(blocks[b].d);
            const int8_t * qs = blocks[b].qs;
            const float * zb = z_row + b * QK8_0;
            double bacc = 0.0;
            for (int j = 0; j < QK8_0; ++j) {
                bacc += (double) qs[j] * (double) zb[j];
            }
            acc += (double) d * bacc;
        }
        return (float) acc;
    }
    GGML_ABORT("ggml_compute_forward_tucker_contract: unsupported core type %s", ggml_type_name(core->type));
}

void ggml_compute_forward_tucker_contract(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    int32_t op_p[2] = { 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t mode   = op_p[0];
    const int64_t r_out  = dst->ne[0];
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    const int64_t n_pairs = n_used * n_tok;
    const int64_t total_work = n_pairs * r_out;

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;
    const int64_t chunk = (total_work + nth - 1) / nth;
    const int64_t w0 = ith * chunk;
    const int64_t w1 = MIN(w0 + chunk, total_work);
    if (w0 >= w1) {
        return;
    }

    if (mode == 0) {
        const struct ggml_tensor * core  = dst->src[0];
        const struct ggml_tensor * z_in  = dst->src[1];
        const struct ggml_tensor * ids   = dst->src[2];
        const struct ggml_tensor * u_e   = dst->src[3];
        const struct ggml_tensor * scale = dst->src[4];
        const int64_t r_in     = core->ne[0];
        const int64_t r_e      = core->ne[2];
        const int64_t n_x      = z_in->ne[1];
        const int64_t n_expert = u_e ? u_e->ne[1] : r_e;

        for (int64_t w = w0; w < w1; ++w) {
            const int64_t gc = w / r_out;
            const int64_t o  = w % r_out;
            const int64_t t  = gc / n_used;
            const int64_t s  = gc % n_used;
            const int32_t e  = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
            float * out_ptr  = (float *) ((char *) dst->data + (size_t) o * dst->nb[0] + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]);

            if (e < 0 || e >= n_expert) {
                *out_ptr = 0.0f;
                continue;
            }
            const float sc = scale ? ggml_cpu_read_f32_or_f16(scale, e, 0) : 1.0f;
            if (sc == 0.0f) {
                *out_ptr = 0.0f;
                continue;
            }
            const int64_t xs = (n_x == 1) ? 0 : s;
            const float * z_row = (const float *) ((const char *) z_in->data + (size_t) xs * z_in->nb[1] + (size_t) t * z_in->nb[2]);
            double acc = 0.0;
            if (!u_e) {
                acc = (double) ggml_cpu_tucker_row_dot(core, o, e, z_row, r_in);
            } else {
                for (int64_t k = 0; k < r_e; ++k) {
                    const double uk = (double) ggml_cpu_read_f32_or_f16(u_e, k, e);
                    if (uk != 0.0) {
                        acc += uk * (double) ggml_cpu_tucker_row_dot(core, o, k, z_row, r_in);
                    }
                }
            }
            *out_ptr = (float) (acc * (double) sc);
        }
    } else {
        const struct ggml_tensor * all_c = dst->src[0];
        const struct ggml_tensor * u_e   = dst->src[1];
        const struct ggml_tensor * ids   = dst->src[2];
        const struct ggml_tensor * scale = dst->src[3];
        const int64_t r_e      = u_e->ne[0];
        const int64_t n_expert = u_e->ne[1];
        const int64_t n_x      = all_c->ne[1];

        for (int64_t w = w0; w < w1; ++w) {
            const int64_t gc = w / r_out;
            const int64_t o  = w % r_out;
            const int64_t t  = gc / n_used;
            const int64_t s  = gc % n_used;
            const int32_t e  = *(const int32_t *) ((const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1]);
            float * out_ptr  = (float *) ((char *) dst->data + (size_t) o * dst->nb[0] + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]);

            if (e < 0 || e >= n_expert) {
                *out_ptr = 0.0f;
                continue;
            }
            const float sc = scale ? ggml_cpu_read_f32_or_f16(scale, e, 0) : 1.0f;
            if (sc == 0.0f) {
                *out_ptr = 0.0f;
                continue;
            }
            const int64_t xs = (n_x == 1) ? 0 : s;
            const float * c_col = (const float *) ((const char *) all_c->data + (size_t) xs * all_c->nb[1] + (size_t) t * all_c->nb[2]);
            double acc = 0.0;
            for (int64_t k = 0; k < r_e; ++k) {
                const double uk = (double) ggml_cpu_read_f32_or_f16(u_e, k, e);
                acc += uk * (double) c_col[o + k * r_out];
            }
            *out_ptr = (float) (acc * (double) sc);
        }
    }
}

void ggml_compute_forward_flatquant_ost_fused(
        const struct ggml_compute_params * params,
        const struct ggml_tensor * x,
        const struct ggml_tensor * pr,
        const struct ggml_tensor * pl,
        const struct ggml_tensor * pre_scale,
        const struct ggml_tensor * ost_scale,
        struct ggml_tensor * dst) {
    const int64_t d_r     = pr->ne[0];
    const int64_t d_l     = pl->ne[0];
    const int64_t d_in    = d_l * d_r;
    const int64_t n_batch = ggml_nelements(dst) / d_in;
    GGML_ASSERT(d_r > 0 && d_l > 0 && d_r <= 128 && d_l <= 128 && d_in <= 8192);
    GGML_ASSERT(pr->ne[1] == d_r && pl->ne[1] == d_l && ggml_nelements(x) == d_in * n_batch);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t t0 = 0;
    int64_t t1 = n_batch;
    if (n_batch > 1) {
        t0 = (n_batch * ith) / nth;
        t1 = (n_batch * (ith + 1)) / nth;
        if (t0 >= t1) {
            return;
        }
    } else if (ith != 0) {
        return;
    }

    const float * pr_d  = (const float *) pr->data;
    const float * pl_d  = (const float *) pl->data;
    const float * pre_d = pre_scale ? (const float *) pre_scale->data : nullptr;
    const float * sc_d  = ost_scale ? (const float *) ost_scale->data : nullptr;
    const float * x_d   = (const float *) x->data;
    float       * y_d   = (float *)       dst->data;

    // Transpose P_R once per thread into stack buffer (4 KiB for d_r=32): pr_t[k * d_r + j] = pr[j * d_r + k]
    alignas(64) float pr_t[128 * 128];
    for (int64_t j = 0; j < d_r; ++j) {
        const float * pr_row = pr_d + j * d_r;
        for (int64_t k = 0; k < d_r; ++k) {
            pr_t[k * d_r + j] = pr_row[k];
        }
    }

    alignas(64) float tmp[8192];
    alignas(64) float xbuf[8192];

    for (int64_t t = t0; t < t1; ++t) {
        const float * xt = x_d + t * d_in;
        float       * yt = y_d + t * d_in;
        const float * xp = xt;
        if (pre_d) {
            int64_t i = 0;
#if defined(__AVX512F__)
            for (; i + 16 <= d_in; i += 16) {
                _mm512_store_ps(xbuf + i, _mm512_mul_ps(_mm512_loadu_ps(xt + i), _mm512_loadu_ps(pre_d + i)));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            for (; i + 8 <= d_in; i += 8) {
                _mm256_store_ps(xbuf + i, _mm256_mul_ps(_mm256_loadu_ps(xt + i), _mm256_loadu_ps(pre_d + i)));
            }
#endif
            for (; i < d_in; ++i) {
                xbuf[i] = xt[i] * pre_d[i];
            }
            xp = xbuf;
        }

#if defined(__AVX512F__)
        if ((d_r % 32) == 0 && (d_l % 4) == 0) {
            // Step 1: tmp[i, c0..c0+31] = sum_k xp[i, k] * pr_t[k, c0..c0+31], 4 rows x 32 cols
            for (int64_t i = 0; i < d_l; i += 4) {
                const float * r0 = xp + (i + 0) * d_r;
                const float * r1 = xp + (i + 1) * d_r;
                const float * r2 = xp + (i + 2) * d_r;
                const float * r3 = xp + (i + 3) * d_r;
                for (int64_t c0 = 0; c0 < d_r; c0 += 32) {
                    __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
                    __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
                    for (int64_t k = 0; k < d_r; ++k) {
                        const __m512 p0 = _mm512_load_ps(pr_t + k * d_r + c0);
                        const __m512 p1 = _mm512_load_ps(pr_t + k * d_r + c0 + 16);
                        __m512 vx;
                        vx = _mm512_set1_ps(r0[k]); a0 = _mm512_fmadd_ps(vx, p0, a0); b0 = _mm512_fmadd_ps(vx, p1, b0);
                        vx = _mm512_set1_ps(r1[k]); a1 = _mm512_fmadd_ps(vx, p0, a1); b1 = _mm512_fmadd_ps(vx, p1, b1);
                        vx = _mm512_set1_ps(r2[k]); a2 = _mm512_fmadd_ps(vx, p0, a2); b2 = _mm512_fmadd_ps(vx, p1, b2);
                        vx = _mm512_set1_ps(r3[k]); a3 = _mm512_fmadd_ps(vx, p0, a3); b3 = _mm512_fmadd_ps(vx, p1, b3);
                    }
                    _mm512_store_ps(tmp + (i + 0) * d_r + c0,      a0); _mm512_store_ps(tmp + (i + 0) * d_r + c0 + 16, b0);
                    _mm512_store_ps(tmp + (i + 1) * d_r + c0,      a1); _mm512_store_ps(tmp + (i + 1) * d_r + c0 + 16, b1);
                    _mm512_store_ps(tmp + (i + 2) * d_r + c0,      a2); _mm512_store_ps(tmp + (i + 2) * d_r + c0 + 16, b2);
                    _mm512_store_ps(tmp + (i + 3) * d_r + c0,      a3); _mm512_store_ps(tmp + (i + 3) * d_r + c0 + 16, b3);
                }
            }
            // Step 2: yt[i, c0..c0+31] = (sum_m pl[i, m] * tmp[m, c0..c0+31]) * sc_d[i, c0..c0+31]
            for (int64_t i = 0; i < d_l; i += 4) {
                const float * l0 = pl_d + (i + 0) * d_l;
                const float * l1 = pl_d + (i + 1) * d_l;
                const float * l2 = pl_d + (i + 2) * d_l;
                const float * l3 = pl_d + (i + 3) * d_l;
                for (int64_t c0 = 0; c0 < d_r; c0 += 32) {
                    __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
                    __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
                    for (int64_t m = 0; m < d_l; ++m) {
                        const __m512 t0v = _mm512_load_ps(tmp + m * d_r + c0);
                        const __m512 t1v = _mm512_load_ps(tmp + m * d_r + c0 + 16);
                        __m512 vl;
                        vl = _mm512_set1_ps(l0[m]); a0 = _mm512_fmadd_ps(vl, t0v, a0); b0 = _mm512_fmadd_ps(vl, t1v, b0);
                        vl = _mm512_set1_ps(l1[m]); a1 = _mm512_fmadd_ps(vl, t0v, a1); b1 = _mm512_fmadd_ps(vl, t1v, b1);
                        vl = _mm512_set1_ps(l2[m]); a2 = _mm512_fmadd_ps(vl, t0v, a2); b2 = _mm512_fmadd_ps(vl, t1v, b2);
                        vl = _mm512_set1_ps(l3[m]); a3 = _mm512_fmadd_ps(vl, t0v, a3); b3 = _mm512_fmadd_ps(vl, t1v, b3);
                    }
                    if (sc_d) {
                        a0 = _mm512_mul_ps(a0, _mm512_loadu_ps(sc_d + (i + 0) * d_r + c0));      b0 = _mm512_mul_ps(b0, _mm512_loadu_ps(sc_d + (i + 0) * d_r + c0 + 16));
                        a1 = _mm512_mul_ps(a1, _mm512_loadu_ps(sc_d + (i + 1) * d_r + c0));      b1 = _mm512_mul_ps(b1, _mm512_loadu_ps(sc_d + (i + 1) * d_r + c0 + 16));
                        a2 = _mm512_mul_ps(a2, _mm512_loadu_ps(sc_d + (i + 2) * d_r + c0));      b2 = _mm512_mul_ps(b2, _mm512_loadu_ps(sc_d + (i + 2) * d_r + c0 + 16));
                        a3 = _mm512_mul_ps(a3, _mm512_loadu_ps(sc_d + (i + 3) * d_r + c0));      b3 = _mm512_mul_ps(b3, _mm512_loadu_ps(sc_d + (i + 3) * d_r + c0 + 16));
                    }
                    _mm512_storeu_ps(yt + (i + 0) * d_r + c0,      a0); _mm512_storeu_ps(yt + (i + 0) * d_r + c0 + 16, b0);
                    _mm512_storeu_ps(yt + (i + 1) * d_r + c0,      a1); _mm512_storeu_ps(yt + (i + 1) * d_r + c0 + 16, b1);
                    _mm512_storeu_ps(yt + (i + 2) * d_r + c0,      a2); _mm512_storeu_ps(yt + (i + 2) * d_r + c0 + 16, b2);
                    _mm512_storeu_ps(yt + (i + 3) * d_r + c0,      a3); _mm512_storeu_ps(yt + (i + 3) * d_r + c0 + 16, b3);
                }
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if ((d_r % 32) == 0 && (d_l % 2) == 0) {
            // Step 1: 2 rows x 32 cols at a time (8 YMM acc + 4 YMM pr_t + 1 YMM bcast = 13 YMM)
            for (int64_t i = 0; i < d_l; i += 2) {
                const float * r0 = xp + (i + 0) * d_r;
                const float * r1 = xp + (i + 1) * d_r;
                for (int64_t c0 = 0; c0 < d_r; c0 += 32) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                    for (int64_t k = 0; k < d_r; ++k) {
                        const __m256 p0 = _mm256_load_ps(pr_t + k * d_r + c0 +  0);
                        const __m256 p1 = _mm256_load_ps(pr_t + k * d_r + c0 +  8);
                        const __m256 p2 = _mm256_load_ps(pr_t + k * d_r + c0 + 16);
                        const __m256 p3 = _mm256_load_ps(pr_t + k * d_r + c0 + 24);
                        __m256 vx;
                        vx = _mm256_broadcast_ss(r0 + k);
                        a0 = _mm256_fmadd_ps(vx, p0, a0); a1 = _mm256_fmadd_ps(vx, p1, a1);
                        a2 = _mm256_fmadd_ps(vx, p2, a2); a3 = _mm256_fmadd_ps(vx, p3, a3);
                        vx = _mm256_broadcast_ss(r1 + k);
                        b0 = _mm256_fmadd_ps(vx, p0, b0); b1 = _mm256_fmadd_ps(vx, p1, b1);
                        b2 = _mm256_fmadd_ps(vx, p2, b2); b3 = _mm256_fmadd_ps(vx, p3, b3);
                    }
                    _mm256_store_ps(tmp + (i + 0) * d_r + c0 +  0, a0); _mm256_store_ps(tmp + (i + 0) * d_r + c0 +  8, a1);
                    _mm256_store_ps(tmp + (i + 0) * d_r + c0 + 16, a2); _mm256_store_ps(tmp + (i + 0) * d_r + c0 + 24, a3);
                    _mm256_store_ps(tmp + (i + 1) * d_r + c0 +  0, b0); _mm256_store_ps(tmp + (i + 1) * d_r + c0 +  8, b1);
                    _mm256_store_ps(tmp + (i + 1) * d_r + c0 + 16, b2); _mm256_store_ps(tmp + (i + 1) * d_r + c0 + 24, b3);
                }
            }
            // Step 2: 2 rows x 32 cols at a time
            for (int64_t i = 0; i < d_l; i += 2) {
                const float * l0 = pl_d + (i + 0) * d_l;
                const float * l1 = pl_d + (i + 1) * d_l;
                for (int64_t c0 = 0; c0 < d_r; c0 += 32) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                    for (int64_t m = 0; m < d_l; ++m) {
                        const __m256 t0v = _mm256_load_ps(tmp + m * d_r + c0 +  0);
                        const __m256 t1v = _mm256_load_ps(tmp + m * d_r + c0 +  8);
                        const __m256 t2v = _mm256_load_ps(tmp + m * d_r + c0 + 16);
                        const __m256 t3v = _mm256_load_ps(tmp + m * d_r + c0 + 24);
                        __m256 vl;
                        vl = _mm256_broadcast_ss(l0 + m);
                        a0 = _mm256_fmadd_ps(vl, t0v, a0); a1 = _mm256_fmadd_ps(vl, t1v, a1);
                        a2 = _mm256_fmadd_ps(vl, t2v, a2); a3 = _mm256_fmadd_ps(vl, t3v, a3);
                        vl = _mm256_broadcast_ss(l1 + m);
                        b0 = _mm256_fmadd_ps(vl, t0v, b0); b1 = _mm256_fmadd_ps(vl, t1v, b1);
                        b2 = _mm256_fmadd_ps(vl, t2v, b2); b3 = _mm256_fmadd_ps(vl, t3v, b3);
                    }
                    if (sc_d) {
                        a0 = _mm256_mul_ps(a0, _mm256_loadu_ps(sc_d + (i + 0) * d_r + c0 +  0));
                        a1 = _mm256_mul_ps(a1, _mm256_loadu_ps(sc_d + (i + 0) * d_r + c0 +  8));
                        a2 = _mm256_mul_ps(a2, _mm256_loadu_ps(sc_d + (i + 0) * d_r + c0 + 16));
                        a3 = _mm256_mul_ps(a3, _mm256_loadu_ps(sc_d + (i + 0) * d_r + c0 + 24));
                        b0 = _mm256_mul_ps(b0, _mm256_loadu_ps(sc_d + (i + 1) * d_r + c0 +  0));
                        b1 = _mm256_mul_ps(b1, _mm256_loadu_ps(sc_d + (i + 1) * d_r + c0 +  8));
                        b2 = _mm256_mul_ps(b2, _mm256_loadu_ps(sc_d + (i + 1) * d_r + c0 + 16));
                        b3 = _mm256_mul_ps(b3, _mm256_loadu_ps(sc_d + (i + 1) * d_r + c0 + 24));
                    }
                    _mm256_storeu_ps(yt + (i + 0) * d_r + c0 +  0, a0); _mm256_storeu_ps(yt + (i + 0) * d_r + c0 +  8, a1);
                    _mm256_storeu_ps(yt + (i + 0) * d_r + c0 + 16, a2); _mm256_storeu_ps(yt + (i + 0) * d_r + c0 + 24, a3);
                    _mm256_storeu_ps(yt + (i + 1) * d_r + c0 +  0, b0); _mm256_storeu_ps(yt + (i + 1) * d_r + c0 +  8, b1);
                    _mm256_storeu_ps(yt + (i + 1) * d_r + c0 + 16, b2); _mm256_storeu_ps(yt + (i + 1) * d_r + c0 + 24, b3);
                }
            }
            continue;
        }
#endif
        // General fallback for arbitrary d_l, d_r <= 128
        for (int64_t i = 0; i < d_l; ++i) {
            float * ti = tmp + i * d_r;
            memset(ti, 0, (size_t) d_r * sizeof(float));
            const float * ri = xp + i * d_r;
            for (int64_t k = 0; k < d_r; ++k) {
                const float xik = ri[k];
                const float * pk = pr_t + k * d_r;
                int64_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vx = _mm256_set1_ps(xik);
                for (; j + 8 <= d_r; j += 8) {
                    _mm256_storeu_ps(ti + j, _mm256_fmadd_ps(vx, _mm256_loadu_ps(pk + j), _mm256_loadu_ps(ti + j)));
                }
#endif
                for (; j < d_r; ++j) {
                    ti[j] += xik * pk[j];
                }
            }
        }
        for (int64_t i = 0; i < d_l; ++i) {
            float * yi = yt + i * d_r;
            memset(yi, 0, (size_t) d_r * sizeof(float));
            const float * li = pl_d + i * d_l;
            for (int64_t m = 0; m < d_l; ++m) {
                const float lim = li[m];
                const float * tm = tmp + m * d_r;
                int64_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vl = _mm256_set1_ps(lim);
                for (; j + 8 <= d_r; j += 8) {
                    _mm256_storeu_ps(yi + j, _mm256_fmadd_ps(vl, _mm256_loadu_ps(tm + j), _mm256_loadu_ps(yi + j)));
                }
#endif
                for (; j < d_r; ++j) {
                    yi[j] += lim * tm[j];
                }
            }
            if (sc_d) {
                const float * si = sc_d + i * d_r;
                for (int64_t j = 0; j < d_r; ++j) {
                    yi[j] *= si[j];
                }
            }
        }
    }
}

void ggml_compute_forward_zaya_res_scale_fused(
        const struct ggml_compute_params * params,
        const struct ggml_tensor * h,
        const struct ggml_tensor * h_bias,
        const struct ggml_tensor * h_scale,
        const struct ggml_tensor * r,
        const struct ggml_tensor * r_bias,
        const struct ggml_tensor * r_scale,
        struct ggml_tensor * dst) {
    const int64_t d     = dst->ne[0];
    const int64_t nrows = ggml_nelements(dst) / d;
    const int ith = params->ith;
    const int nth = params->nth;

    int64_t r0 = 0;
    int64_t r1 = nrows;
    if (nrows > 1) {
        r0 = (nrows * ith) / nth;
        r1 = (nrows * (ith + 1)) / nth;
        if (r0 >= r1) {
            return;
        }
    } else if (ith != 0) {
        return;
    }

    const float * hd  = (const float *) h->data;
    const float * hbd = (const float *) h_bias->data;
    const float * hsd = (const float *) h_scale->data;
    const float * rd  = (const float *) r->data;
    const float * rbd = (const float *) r_bias->data;
    const float * rsd = (const float *) r_scale->data;
    float       * yd  = (float *)       dst->data;

    for (int64_t row = r0; row < r1; ++row) {
        const float * hr = hd + row * d;
        const float * rr = rd + row * d;
        float       * yr = yd + row * d;
        int64_t i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= d; i += 16) {
            const __m512 vh = _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(hr + i), _mm512_loadu_ps(hbd + i)), _mm512_loadu_ps(hsd + i));
            const __m512 vr = _mm512_add_ps(_mm512_loadu_ps(rr + i), _mm512_loadu_ps(rbd + i));
            _mm512_storeu_ps(yr + i, _mm512_fmadd_ps(vr, _mm512_loadu_ps(rsd + i), vh));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; i + 8 <= d; i += 8) {
            const __m256 vh = _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(hr + i), _mm256_loadu_ps(hbd + i)), _mm256_loadu_ps(hsd + i));
            const __m256 vr = _mm256_add_ps(_mm256_loadu_ps(rr + i), _mm256_loadu_ps(rbd + i));
            _mm256_storeu_ps(yr + i, _mm256_fmadd_ps(vr, _mm256_loadu_ps(rsd + i), vh));
        }
#endif
        for (; i < d; ++i) {
            yr[i] = (hr[i] + hbd[i]) * hsd[i] + (rr[i] + rbd[i]) * rsd[i];
        }
    }
}

static inline float ggml_fwht_load(const float value) {
    return value;
}

static inline float ggml_fwht_load(const ggml_fp16_t value) {
    return ggml_fp16_to_fp32(value);
}

template<typename src_t>
static void ggml_compute_forward_fwht_impl(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == (std::is_same_v<src_t, float> ? GGML_TYPE_F32 : GGML_TYPE_F16));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n = ne10;
    GGML_ASSERT((n & (n - 1)) == 0); // must be power of 2

    const int64_t nr = ne11 * ne12 * ne13;
    const int64_t rows_per_thread = (nr + nth - 1) / nth;
    const int64_t start_row = ith * rows_per_thread;
    const int64_t end_row = MIN(start_row + rows_per_thread, nr);

    const float scale = 1.0f / sqrtf((float)n);

#if defined(GGML_SIMD)
    const GGML_F32_VEC v_minus_one = GGML_F32_VEC_SET1(-1.0f);
#endif

    for (int64_t r = start_row; r < end_row; r++) {
        const int64_t i13 = r / (ne11 * ne12);
        const int64_t i12 = (r - i13 * ne11 * ne12) / ne11;
        const int64_t i11 = r - i13 * ne11 * ne12 - i12 * ne11;

        const src_t * src_row = (const src_t *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
        float * dst_row = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);

        for (int64_t j = 0; j < n; j++) {
            dst_row[j] = ggml_fwht_load(src_row[j]) * scale;
        }

        // Scalar passes
#if defined(GGML_SIMD)
#if defined(__ARM_FEATURE_SVE)
        const int step = svcntw();
#else
        const int step = GGML_F32_EPR;
#endif
#else
        const int step = n;
#endif
        for (int64_t len = 1; len < step && len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j++) {
                    float u = dst_row[i + j];
                    float v = dst_row[i + len + j];
                    dst_row[i + j] = u + v;
                    dst_row[i + len + j] = u - v;
                }
            }
        }

        // SIMD passes using GGML_F32_VEC_* macros for multi-architecture support
#if defined(GGML_SIMD)
        for (int64_t len = step; len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j += step) {
                    GGML_F32_VEC u = GGML_F32_VEC_LOAD(dst_row + i + j);
                    GGML_F32_VEC v = GGML_F32_VEC_LOAD(dst_row + i + len + j);

                    GGML_F32_VEC_STORE(dst_row + i + j,       GGML_F32_VEC_ADD(u, v));
                    GGML_F32_VEC_STORE(dst_row + i + len + j, GGML_F32_VEC_FMA(u, v, v_minus_one));
                }
            }
        }
#endif
    }
}

void ggml_compute_forward_fwht(const ggml_compute_params * params, ggml_tensor * dst) {
    if (dst->src[1] == nullptr) {
        ggml_compute_forward_fwht_op(params, dst);
        return;
    }
    const ggml_tensor * src1 = dst->src[1];

    switch (src1->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fwht_impl<float>(params, dst);
            }
            break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fwht_impl<ggml_fp16_t>(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - fwht supports F32 and F16 input");
            }
    }
}

// ggml_compute_forward_lightning_indexer

void ggml_compute_forward_lightning_indexer(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(   q->type == GGML_TYPE_F32);
    GGML_ASSERT(   w->type == GGML_TYPE_F32);
    GGML_ASSERT(   m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    GGML_ASSERT( nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nbq0 == ggml_type_size(  q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(  k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(  w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(  m->type));

    const int n_embd    = q->ne[0];
    const int n_head    = q->ne[1];
    const int n_tokens  = q->ne[2];
    const int n_stream  = q->ne[3];
    const int n_kv      = k->ne[2];

    ggml_to_float_t const k_to_float = ggml_get_type_traits(k->type)->to_float;
    GGML_ASSERT((k->type == GGML_TYPE_F32 || k_to_float) && "lightning indexer: unsupported K-type");

    const int nr  = n_kv;
    const int ith = params->ith;
    const int nth = params->nth;

    // (temporary) buffer for K converted to float
    float * k_row_f32 = (float *) params->wdata + ith*(1*n_embd + CACHE_LINE_SIZE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int s = 0; s < n_stream; ++s) {
        for (int t = 0; t < n_tokens; ++t) {
            const float       *   w_row =       (float *) ((char *)   w->data + t*nbw1 +        s*nbw3);
            const ggml_fp16_t *   m_row = (ggml_fp16_t *) ((char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
            float             * dst_row =       (float *) ((char *) dst->data + t*nb1  +        s*nb3 );
            for (int ik = ir0; ik < ir1; ++ik) {
                char * k_row = (char *) k->data + ik*nbk2 + s*nbk3;
                if (k_to_float) {
                    k_to_float(k_row, k_row_f32, n_embd);
                } else {
                    k_row_f32 = (float *) k_row;
                }
                float score = 0.0f;
                for (int h = 0; h < n_head; ++h) {
                    // dot product of q and k for head h
                    float qk = 0.0f;
                    const float * q_row = (float *) ((char *) q->data + h*nbq1 + t*nbq2 + s*nbq3);
                    ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_row_f32, 0, 1);
                    // ReLU and weights (prescaled)
                    score += MAX(qk, 0.0f) * w_row[h];
                }
                // apply mask
                dst_row[ik] = score + GGML_CPU_FP16_TO_FP32(m_row[ik]);
            }
        }
    }
}

void ggml_compute_forward_kv_2kb_encode(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    const struct ggml_tensor * z_lat    = dst->src[0];
    const struct ggml_tensor * row_idxs = dst->src[1];

    const int64_t d_lat   = z_lat->ne[0];
    const int64_t n_tok   = z_lat->ne[1];
    const int64_t n_str   = z_lat->ne[2];
    const int64_t n_cells = dst->ne[1];
    GGML_ASSERT(d_lat > 0 && (d_lat % 32) == 0 && dst->ne[0] >= (d_lat / 32) * 18);
    const int64_t n_blk   = d_lat / 32;
    const int64_t total   = n_tok * n_str;

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t idx = ith; idx < total; idx += nth) {
        const int64_t s = idx / n_tok;
        const int64_t t = idx % n_tok;
        const int64_t s_idx = s % row_idxs->ne[1];

        int64_t cell = -1;
        if (row_idxs->type == GGML_TYPE_I64) {
            cell = *(const int64_t *) ((const char *) row_idxs->data + t * row_idxs->nb[0] + s_idx * row_idxs->nb[1]);
        } else {
            cell = (int64_t) (*(const int32_t *) ((const char *) row_idxs->data + t * row_idxs->nb[0] + s_idx * row_idxs->nb[1]));
        }
        if (cell < 0 || cell >= n_cells) {
            continue;
        }

        const float * z_row = (const float *) ((const char *) z_lat->data + t * z_lat->nb[1] + s * z_lat->nb[2]);
        uint8_t * dst_row   = (uint8_t *) ((char *) dst->data + cell * dst->nb[1] + s * dst->nb[2]);

        for (int64_t b = 0; b < n_blk; ++b) {
            const float * zb = z_row + b * 32;
            uint8_t * db     = dst_row + b * 18;
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                float a = fabsf(zb[k]);
                if (a > amax) amax = a;
            }
            const float d_blk   = amax * (1.0f / 7.0f);
            const ggml_fp16_t h = GGML_CPU_FP32_TO_FP16(d_blk);
            memcpy(db, &h, sizeof(h));
            const float rd    = GGML_CPU_FP16_TO_FP32(h);
            const float inv_d = (rd > 1e-30f) ? (1.0f / rd) : 0.0f;
            for (int k = 0; k < 16; ++k) {
                int q0 = (int) lrintf(zb[k] * inv_d) + 8;
                int q1 = (int) lrintf(zb[k + 16] * inv_d) + 8;
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                db[2 + k] = (uint8_t) ((uint32_t) q0 | ((uint32_t) q1 << 4));
            }
        }
    }
}

void ggml_compute_forward_kv_2kb_attn(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    const struct ggml_tensor * q         = dst->src[0];
    const struct ggml_tensor * codes     = dst->src[1];
    const struct ggml_tensor * wk        = dst->src[2];
    const struct ggml_tensor * wv        = dst->src[3];
    const struct ggml_tensor * k_exact   = dst->src[4];
    const struct ggml_tensor * v_exact   = dst->src[5];
    const struct ggml_tensor * exact_map = dst->src[6];
    const struct ggml_tensor * mask      = dst->src[7];
    const struct ggml_tensor * sinks     = dst->src[8];

    const float   scale           = ggml_get_op_params_f32(dst, 0);
    const int32_t slice_block_off = ggml_get_op_params_i32(dst, 1);
    const int32_t slice_blocks    = ggml_get_op_params_i32(dst, 2);

    const int64_t d_head       = q->ne[0];
    const int64_t N_Q          = q->ne[1];
    const int64_t H_Q          = q->ne[2];
    const int64_t B            = q->ne[3];
    const int64_t N_KV         = codes->ne[1];
    const int64_t H_KV         = wk->ne[2];
    GGML_ASSERT(H_KV > 0 && (H_Q % H_KV) == 0);
    GGML_ASSERT(codes->ne[0] >= 18 && (codes->ne[0] % 18) == 0);
    const int64_t gqa          = H_Q / H_KV;
    const int64_t n_lat_blocks = codes->ne[0] / 18;
    const int64_t off_mod      = ((slice_block_off % n_lat_blocks) + n_lat_blocks) % n_lat_blocks;
    const int64_t d_slice      = (int64_t) slice_blocks * 32;
    const bool    has_exact    = (k_exact != nullptr && v_exact != nullptr && exact_map != nullptr);

    const int64_t total_q = N_Q * H_Q * B;
    const int ith = params->ith;
    const int nth = params->nth;

    std::vector<float> q_code((size_t) d_slice);
    std::vector<float> z_code((size_t) d_slice);
    std::vector<float> acc_exact((size_t) d_head);

    for (int64_t ir = ith; ir < total_q; ir += nth) {
        const int64_t iq3 = ir / (H_Q * N_Q);
        const int64_t iq2 = (ir - iq3 * H_Q * N_Q) / N_Q;
        const int64_t iq1 = ir - iq3 * H_Q * N_Q - iq2 * N_Q;
        const int64_t hkv = iq2 / gqa;

        const float * pq  = (const float *) ((const char *) q->data + iq1 * q->nb[1] + iq2 * q->nb[2] + iq3 * q->nb[3]);
        const float * wkh = (const float *) ((const char *) wk->data + hkv * wk->nb[2]);
        const float * wvh = (const float *) ((const char *) wv->data + hkv * wv->nb[2]);
        const uint8_t * codes_b = (const uint8_t *) ((const char *) codes->data + (iq3 % codes->ne[2]) * codes->nb[2]);

        const ggml_fp16_t * mp = mask
            ? (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] + (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3])
            : nullptr;
        const int32_t * emap = has_exact
            ? (const int32_t *) ((const char *) exact_map->data + (iq3 % exact_map->ne[1]) * exact_map->nb[1])
            : nullptr;

        // 1) Fold query into code space once: q_code[j] = sum_d q[d] * wk[j, d, hkv]
        for (int64_t j = 0; j < d_slice; ++j) {
            double acc = 0.0;
            for (int64_t d = 0; d < d_head; ++d) {
                acc += (double) pq[d] * (double) wkh[d * d_slice + j];
            }
            q_code[(size_t) j] = (float) acc;
            z_code[(size_t) j] = 0.0f;
        }
        std::fill(acc_exact.begin(), acc_exact.end(), 0.0f);

        float m_max = -INFINITY;
        float l_sum = 0.0f;

        for (int64_t t = 0; t < N_KV; ++t) {
            const float mv = mp ? GGML_CPU_FP16_TO_FP32(mp[t]) : 0.0f;
            if (mv == -INFINITY) {
                continue;
            }
            const int32_t ex_slot = (emap && t < exact_map->ne[0]) ? emap[t] : -1;
            const bool use_exact  = has_exact && ex_slot >= 0 && ex_slot < k_exact->ne[1] && ex_slot < v_exact->ne[1];

            double dot = 0.0;
            if (use_exact) {
                const ggml_fp16_t * ke = (const ggml_fp16_t *) ((const char *) k_exact->data +
                        ex_slot * k_exact->nb[1] + hkv * k_exact->nb[2] + (iq3 % k_exact->ne[3]) * k_exact->nb[3]);
                for (int64_t d = 0; d < d_head; ++d) {
                    dot += (double) pq[d] * (double) GGML_CPU_FP16_TO_FP32(ke[d]);
                }
            } else {
                const uint8_t * ct = codes_b + (size_t) t * codes->nb[1];
                for (int32_t sb = 0; sb < slice_blocks; ++sb) {
                    const int64_t cb = (off_mod + sb) % n_lat_blocks;
                    const uint8_t * blk = ct + (size_t) cb * 18U;
                    ggml_fp16_t hd;
                    memcpy(&hd, blk, sizeof(hd));
                    const float sc = GGML_CPU_FP16_TO_FP32(hd);
                    const float * qc = q_code.data() + (size_t) sb * 32U;
                    double bdot = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        const uint8_t p = blk[2 + k];
                        bdot += (double) qc[k]      * (double) ((int) (p & 0x0FU) - 8);
                        bdot += (double) qc[k + 16] * (double) ((int) ((p >> 4) & 0x0FU) - 8);
                    }
                    dot += bdot * (double) sc;
                }
            }

            const float score = (float) dot * scale + mv;
            float ms = 1.0f;
            float ws = 1.0f;
            if (score > m_max) {
                ms = expf(m_max - score);
                m_max = score;
                for (int64_t d = 0; d < d_head; ++d) acc_exact[(size_t) d] *= ms;
                for (int64_t j = 0; j < d_slice; ++j) z_code[(size_t) j] *= ms;
                l_sum *= ms;
            } else {
                ws = expf(score - m_max);
            }
            l_sum += ws;

            if (use_exact) {
                const ggml_fp16_t * ve = (const ggml_fp16_t *) ((const char *) v_exact->data +
                        ex_slot * v_exact->nb[1] + hkv * v_exact->nb[2] + (iq3 % v_exact->ne[3]) * v_exact->nb[3]);
                for (int64_t d = 0; d < d_head; ++d) {
                    acc_exact[(size_t) d] += ws * GGML_CPU_FP16_TO_FP32(ve[d]);
                }
            } else {
                const uint8_t * ct = codes_b + (size_t) t * codes->nb[1];
                for (int32_t sb = 0; sb < slice_blocks; ++sb) {
                    const int64_t cb = (off_mod + sb) % n_lat_blocks;
                    const uint8_t * blk = ct + (size_t) cb * 18U;
                    ggml_fp16_t hd;
                    memcpy(&hd, blk, sizeof(hd));
                    const float wsc = ws * GGML_CPU_FP16_TO_FP32(hd);
                    float * zc = z_code.data() + (size_t) sb * 32U;
                    for (int k = 0; k < 16; ++k) {
                        const uint8_t p = blk[2 + k];
                        zc[k]      += wsc * (float) ((int) (p & 0x0FU) - 8);
                        zc[k + 16] += wsc * (float) ((int) ((p >> 4) & 0x0FU) - 8);
                    }
                }
            }
        }

        if (sinks) {
            const int64_t si1 = (sinks->ne[1] == 1) ? 0 : (iq1 % sinks->ne[1]);
            const int64_t si2 = (sinks->ne[2] > 1) ? (iq3 % sinks->ne[2]) : 0;
            const float sv = *(const float *) ((const char *) sinks->data + iq2 * sinks->nb[0] + si1 * sinks->nb[1] + si2 * sinks->nb[2]);
            if (sv > m_max) {
                const float ms = expf(m_max - sv);
                m_max = sv;
                for (int64_t d = 0; d < d_head; ++d) acc_exact[(size_t) d] *= ms;
                for (int64_t j = 0; j < d_slice; ++j) z_code[(size_t) j] *= ms;
                l_sum = l_sum * ms + 1.0f;
            } else {
                l_sum += expf(sv - m_max);
            }
        }

        float * out_ptr = (float *) ((char *) dst->data + (iq3 * dst->ne[2] * dst->ne[1] + iq2 + iq1 * dst->ne[1]) * dst->nb[1]);
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (int64_t d = 0; d < d_head; ++d) {
            double v_dec = 0.0;
            const float * wrow = wvh + (size_t) d * (size_t) d_slice;
            for (int64_t j = 0; j < d_slice; ++j) {
                v_dec += (double) wrow[j] * (double) z_code[(size_t) j];
            }
            out_ptr[d] = (acc_exact[(size_t) d] + (float) v_dec) * inv_l;
        }
    }
}
