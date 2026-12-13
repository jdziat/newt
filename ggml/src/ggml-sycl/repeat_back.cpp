#include "repeat_back.hpp"

#include "common.hpp"

#define GGML_ASSERT_TENSOR_FITS_INT(t) \
    GGML_ASSERT((t)->ne[0] < INT_MAX && (t)->ne[1] < INT_MAX && (t)->ne[2] < INT_MAX && (t)->ne[3] < INT_MAX)

void ggml_sycl_op_repeat_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const float * src0_dd = (const float *) dst->src[0]->data;
    float *       dst_dd  = (float *) dst->data;

    GGML_ASSERT_TENSOR_FITS_INT(dst);
    GGML_ASSERT_TENSOR_FITS_INT(dst->src[0]);

    const int ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int ne00 = dst->src[0]->ne[0], ne01 = dst->src[0]->ne[1], ne02 = dst->src[0]->ne[2],
              ne03 = dst->src[0]->ne[3];

    GGML_ASSERT(ne00 % ne0 == 0);
    GGML_ASSERT(ne01 % ne1 == 0);
    GGML_ASSERT(ne02 % ne2 == 0);
    GGML_ASSERT(ne03 % ne3 == 0);

    const int nr0 = ne00 / ne0;
    const int nr1 = ne01 / ne1;
    const int nr2 = ne02 / ne2;
    const int nr3 = ne03 / ne3;

    const size_t nb0 = dst->src[0]->nb[0];
    const size_t nb1 = dst->src[0]->nb[1];
    const size_t nb2 = dst->src[0]->nb[2];
    const size_t nb3 = dst->src[0]->nb[3];

    const char * base = (const char *) src0_dd;

    const size_t  total      = (size_t) ne0 * ne1 * ne2 * ne3;
    constexpr int BLOCK_SIZE = 256;
    const int     num_blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    const int   repeat_count = nr0 * nr1 * nr2 * nr3;

    const size_t ne_01  = (size_t) ne0 * ne1;
    const size_t ne_012 = ne_01 * ne2;

    queue_ptr stream = ctx.stream();

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * BLOCK_SIZE), sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item_ct1) {
            const size_t i = item_ct1.get_global_linear_id();
            if (i >= total) {
                return;
            }

            const int i3 = (int) (i / ne_012);
            const size_t r3 = i - (size_t) i3 * ne_012;
            const int i2 = (int) (r3 / ne_01);
            const size_t r2 = r3 - (size_t) i2 * ne_01;
            const int i1 = (int) (r2 / ne0);
            const int i0 = (int) (r2 - (size_t) i1 * ne0);

            int   j0 = 0, j1 = 0, j2 = 0, j3 = 0;
            float acc = 0.0f;

            for (int j = 0; j < repeat_count; ++j) {
                const size_t off0 = ((size_t) i0 + (size_t) j0 * ne0) * nb0;
                const size_t off1 = ((size_t) i1 + (size_t) j1 * ne1) * nb1;
                const size_t off2 = ((size_t) i2 + (size_t) j2 * ne2) * nb2;
                const size_t off3 = ((size_t) i3 + (size_t) j3 * ne3) * nb3;
                const float * ptr = (const float *) (base + off0 + off1 + off2 + off3);
                acc += *ptr;

                int carry = (++j0 >= nr0);
                j0 -= carry * nr0;
                carry = (carry && (++j1 >= nr1));
                j1 -= carry * nr1;
                carry = (carry && (++j2 >= nr2));
                j2 -= carry * nr2;
                j3 += carry;
            }
            dst_dd[i] = acc;
        });
}
