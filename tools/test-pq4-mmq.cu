// Minimal test: verify PQ4_0 mmq produces correct dot products.
// Quantize a known weight vector, do mmq matmul, compare with CPU reference.
#include <cstdio>
#include <cmath>
#include <cstring>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../ggml/src/ggml-common.h"

// Reproduce the quantize + dequant round-trip on CPU
static void fwht_128(float * x) {
    for (int s = 1; s < 128; s <<= 1)
        for (int i = 0; i < 128; i += 2*s)
            for (int j = 0; j < s; j++) {
                float a = x[i+j], b = x[i+j+s];
                x[i+j] = a + b; x[i+j+s] = a - b;
            }
    for (int j = 0; j < 128; j++) x[j] /= sqrtf(128.0f);
}

int main() {
    // Create a simple weight vector: w[i] = sin(i * 0.1)
    float w[128], x[128];
    for (int i = 0; i < 128; i++) {
        w[i] = sinf(i * 0.1f);
        x[i] = cosf(i * 0.07f);
    }

    // CPU reference dot product
    float ref_dot = 0;
    for (int i = 0; i < 128; i++) ref_dot += w[i] * x[i];
    printf("Reference dot product: %.6f\n", ref_dot);

    // PolarQuant quantize
    float tmp[128];
    float r2 = 0;
    for (int i = 0; i < 128; i++) r2 += w[i] * w[i];
    float r = sqrtf(r2);
    for (int i = 0; i < 128; i++) tmp[i] = w[i] / r;
    fwht_128(tmp);

    float amax = 0;
    for (int i = 0; i < 128; i++) if (fabsf(tmp[i]) > amax) amax = fabsf(tmp[i]);
    float d = amax / 7.5f;
    float id = d > 0 ? 1.0f/d : 0;

    // Pack nibbles (consecutive-pair)
    uint8_t qs[64];
    for (int j = 0; j < 64; j++) {
        int xi0 = (int)(tmp[2*j+0] * id + 8.0f + 0.5f);
        int xi1 = (int)(tmp[2*j+1] * id + 8.0f + 0.5f);
        xi0 = xi0 < 0 ? 0 : xi0 > 15 ? 15 : xi0;
        xi1 = xi1 < 0 ? 0 : xi1 > 15 ? 15 : xi1;
        qs[j] = xi0 | (xi1 << 4);
    }

    // Dequant (consecutive-pair) + IFWHT + denorm
    float dq[128];
    for (int j = 0; j < 64; j++) {
        dq[2*j+0] = ((int)(qs[j] & 0xF) - 8) * d;
        dq[2*j+1] = ((int)(qs[j] >> 4) - 8) * d;
    }
    fwht_128(dq);
    for (int i = 0; i < 128; i++) dq[i] *= r;

    // Dequant dot product
    float dq_dot = 0;
    for (int i = 0; i < 128; i++) dq_dot += dq[i] * x[i];
    printf("Dequant dot product:  %.6f (error: %.6f)\n", dq_dot, fabsf(dq_dot - ref_dot));

    // Now test: rotated dot product (what mmq should compute)
    // FWHT(activation)
    float x_rot[128];
    memcpy(x_rot, x, sizeof(x));
    fwht_128(x_rot);

    // Dequant rotated weights (no IFWHT)
    float wrot[128];
    for (int j = 0; j < 64; j++) {
        wrot[2*j+0] = ((int)(qs[j] & 0xF) - 8) * d;
        wrot[2*j+1] = ((int)(qs[j] >> 4) - 8) * d;
    }

    // dot(wrot, x_rot) * r should equal dot(w, x)
    float rot_dot = 0;
    for (int i = 0; i < 128; i++) rot_dot += wrot[i] * x_rot[i];
    rot_dot *= r;
    printf("Rotated dot product:  %.6f (error: %.6f)\n", rot_dot, fabsf(rot_dot - ref_dot));

    // Now simulate what the mmq tile does:
    // get_int_from_table_16 splits each 4 qs bytes into v.x (low nibbles) and v.y (high nibbles)
    // With consecutive-pair: byte j has element 2j (low) and 2j+1 (high)
    // v.x = {val[2*4k], val[2*4k+2], val[2*4k+4], val[2*4k+6]} for group k
    // v.y = {val[2*4k+1], val[2*4k+3], val[2*4k+5], val[2*4k+7]}

    // Tile layout (MMA even-then-odd, 8 sub-blocks):
    // Sub-block b (kbx=b): positions b*8..b*8+3 = v.x, b*8+4..b*8+7 = v.y
    int tile_x[64]; // 64 int32 = 256 INT8
    for (int kbx = 0; kbx < 8; kbx++) {
        int pq4_block = kbx / 4;
        int qs_group_base = (kbx % 4) * 4;
        for (int kqsx = 0; kqsx < 4; kqsx++) {
            int qs_group = qs_group_base + kqsx;
            // Simulate get_int_b2 + get_int_from_table_16
            int byte_off = qs_group * 4; // start byte of this group
            // Note: get_int_b2 on qs of block pq4_block
            // For this test, pq4_block=0 always (only 1 block)
            int vx = 0, vy = 0;
            for (int b = 0; b < 4; b++) {
                int lo = qs[byte_off + b] & 0xF;
                int hi = qs[byte_off + b] >> 4;
                int lo_signed = lo - 8; // kvalues_tq4
                int hi_signed = hi - 8;
                vx |= (lo_signed & 0xFF) << (8*b);
                vy |= (hi_signed & 0xFF) << (8*b);
            }
            tile_x[kbx*8 + kqsx + 0] = vx;
            tile_x[kbx*8 + kqsx + 4] = vy;
        }
    }

    // Simulate y tile (FWHT'd activation, Q8_1 quantized)
    // For simplicity, use float x_rot values directly (skip Q8_1 quantization noise)
    float scale_dr = d * r;

    // Compute dot product as mmq would: sum over all 64 tile positions
    // Each position k has 4 INT8 weight values paired with 4 Q8_1 activation values
    // The y values come from sequential Q8_1 groups: y[k] = {x_rot[4k..4k+3]}
    // But tile_x has 64 positions covering 256 INT8 values = 256 elements...
    // Wait: we only have 128 elements! 64 positions × 4 = 256 is wrong.
    // With 1 PQ4_0 block (128 elements): only positions 0-31 are valid (32 positions × 4 = 128).
    float mmq_dot = 0;
    for (int k = 0; k < 32; k++) { // only 32 valid positions for 128 elements
        int8_t wx[4];
        wx[0] = (int8_t)(tile_x[k] & 0xFF);
        wx[1] = (int8_t)((tile_x[k] >> 8) & 0xFF);
        wx[2] = (int8_t)((tile_x[k] >> 16) & 0xFF);
        wx[3] = (int8_t)((tile_x[k] >> 24) & 0xFF);

        float ay[4] = {x_rot[4*k+0], x_rot[4*k+1], x_rot[4*k+2], x_rot[4*k+3]};

        for (int b = 0; b < 4; b++) {
            mmq_dot += (float)wx[b] * ay[b];
        }
    }
    mmq_dot *= scale_dr;
    printf("Simulated mmq dot:    %.6f (error: %.6f)\n", mmq_dot, fabsf(mmq_dot - ref_dot));

    // Now check: which element does tile_x[0] byte 0 actually contain?
    int8_t first_byte = (int8_t)(tile_x[0] & 0xFF);
    printf("\ntile_x[0] byte 0 = %d (should be wrot[0] = %.1f = (qs[0]&0xF-8)*d = %d)\n",
           first_byte, wrot[0], (int)(qs[0]&0xF) - 8);
    printf("tile_x[4] byte 0 = %d (should be wrot[1] = %.1f = (qs[0]>>4-8)*d = %d)\n",
           (int8_t)(tile_x[4] & 0xFF), wrot[1], (int)(qs[0]>>4) - 8);
    printf("x_rot[0] = %.6f, x_rot[1] = %.6f, x_rot[16] = %.6f\n", x_rot[0], x_rot[1], x_rot[16]);

    // The mmq tile pairs tile_x[0] with y[0..3] (= x_rot[0..3])
    // tile_x[4] with y[16..19] (= x_rot[16..19])
    // So: tile_x[0]_byte0 * x_rot[0] = wrot[0] * x_rot[0] ✓
    //     tile_x[4]_byte0 * x_rot[16] = wrot[1] * x_rot[16] ✗ (should be wrot[1] * x_rot[1])

    printf("\nExpected pairing: wrot[1] * x_rot[1] = %.6f\n", wrot[1] * x_rot[1]);
    printf("Actual pairing:   wrot[1] * x_rot[16] = %.6f\n", wrot[1] * x_rot[16]);
    printf("This is the MMA element pairing issue.\n");
    printf("TQ4_0 has the SAME pairing and works — the MMA instruction internally remaps.\n");
    printf("If the remapping works for TQ4_0, it MUST work for PQ4_0 since the tile layout is identical.\n");

    return 0;
}
