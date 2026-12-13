// Test: does even-then-odd weight + sequential activation pairing matter?
// Compare: (1) correct pairing  (2) mismatched pairing  (3) check TQ4_0 baseline
#include <cstdio>
#include <cmath>
#include <cuda_fp16.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml/src/ggml-common.h"

static void fwht_cpu(float *x, int n) {
    for (int s = 1; s < n; s <<= 1)
        for (int i = 0; i < n; i += 2*s)
            for (int j = 0; j < s; j++) {
                float a = x[i+j], b = x[i+j+s]; x[i+j] = a+b; x[i+j+s] = a-b;
            }
    float inv = 1.0f/sqrtf((float)n);
    for (int j = 0; j < n; j++) x[j] *= inv;
}

int main() {
    // 32 elements (1 sub-block)
    float w_rot[32], a_rot[32], w_raw[32], a_raw[32];
    for (int i = 0; i < 32; i++) {
        w_raw[i] = sinf(i * 0.1f) * 0.05f;
        a_raw[i] = cosf(i * 0.03f) * 0.5f;
    }
    // FWHT versions
    memcpy(w_rot, w_raw, sizeof(w_raw)); fwht_cpu(w_rot, 32);
    memcpy(a_rot, a_raw, sizeof(a_raw)); fwht_cpu(a_rot, 32);

    // Correct dot (sequential pairing):
    float dot_correct = 0;
    for (int i = 0; i < 32; i++) dot_correct += w_rot[i] * a_rot[i];

    // Mismatched dot (even-then-odd weight, sequential activation):
    // Weight int32s: {w[0],w[2],w[4],w[6]}, {w[8],w[10],w[12],w[14]}, ...
    // Activ int32s:  {a[0],a[1],a[2],a[3]}, {a[4],a[5],a[6],a[7]}, ...
    // dp4a at pos 0: w[0]*a[0] + w[2]*a[1] + w[4]*a[2] + w[6]*a[3]
    float dot_mismatched = 0;
    for (int kqsx = 0; kqsx < 4; kqsx++) {
        // Even section: w elements 2*(4k+0..3), a elements 4k+0..3
        for (int b = 0; b < 4; b++) {
            int w_elem = 2*(4*kqsx + b);       // even weight element
            int a_elem = 4*kqsx + b;            // sequential activation element
            dot_mismatched += w_rot[w_elem] * a_rot[a_elem];
        }
        // Odd section: w elements 2*(4k+0..3)+1, a elements 16+4k+0..3
        for (int b = 0; b < 4; b++) {
            int w_elem = 2*(4*kqsx + b) + 1;   // odd weight element
            int a_elem = 16 + 4*kqsx + b;      // sequential activation (offset by 16 for odd section)
            dot_mismatched += w_rot[w_elem] * a_rot[a_elem];
        }
    }

    // Reference: raw (non-rotated) dot
    float dot_raw = 0;
    for (int i = 0; i < 32; i++) dot_raw += w_raw[i] * a_raw[i];

    printf("Correct rotated dot:     %.6f\n", dot_correct);
    printf("Mismatched rotated dot:  %.6f\n", dot_mismatched);
    printf("Raw (non-rotated) dot:   %.6f\n", dot_raw);
    printf("Correct == Raw? (Parseval): %s (diff=%.9f)\n",
        fabsf(dot_correct - dot_raw) < 1e-5 ? "YES" : "NO", fabsf(dot_correct - dot_raw));
    printf("Mismatched error: %.6f (%.2f%%)\n",
        fabsf(dot_mismatched - dot_raw), fabsf(dot_mismatched - dot_raw) / fabsf(dot_raw) * 100);

    // Now with FULL 5120-element row using actual model weights
    printf("\n=== Full row with real weights ===\n");
    block_pq4_0 h_pq4[160];
    FILE *fp = fopen("/path/to/models/Qwen3-14B-PQ4_0.gguf", "rb");
    if (!fp) { printf("Can't open model\n"); return 1; }
    fseek(fp, 1676759712, SEEK_SET);
    fread(h_pq4, 1, sizeof(h_pq4), fp); fclose(fp);

    float act[5120];
    srand(42);
    for (int i = 0; i < 5120; i++) act[i] = ((float)rand()/RAND_MAX - 0.5f) * 2.0f;

    // FWHT the activation
    float act_fwht[5120];
    memcpy(act_fwht, act, sizeof(act));
    for (int g = 0; g < 40; g++) fwht_cpu(act_fwht + g*128, 128);

    // Correct: sequential pairing
    float full_correct = 0;
    for (int b = 0; b < 160; b++) {
        float dr = __half2float(h_pq4[b].dr);
        for (int j = 0; j < 16; j++) {
            float w0 = (float)((int)(h_pq4[b].qs[j] & 0xF) - 8) * dr;
            float w1 = (float)((int)(h_pq4[b].qs[j] >> 4) - 8) * dr;
            full_correct += w0 * act_fwht[b*32 + 2*j];
            full_correct += w1 * act_fwht[b*32 + 2*j + 1];
        }
    }

    // Mismatched: even-then-odd weight vs sequential activation
    float full_mismatched = 0;
    for (int b = 0; b < 160; b++) {
        float dr = __half2float(h_pq4[b].dr);
        // Simulate what happens when MMA pairs even-then-odd weight with sequential activation
        // Weight tile for block b: v.x at pos 0..3, v.y at pos 4..7
        // v.x = {w[0],w[2],w[4],w[6]}, {w[8],w[10],w[12],w[14]}, {w[16],...}, {w[24],...}
        // v.y = {w[1],w[3],w[5],w[7]}, {w[9],w[11],w[13],w[15]}, {w[17],...}, {w[25],...}
        // Activation (sequential): {a[0..3]}, {a[4..7]}, ..., {a[28..31]}
        // dp4a pairings:
        //   pos 0: dp4a({w0,w2,w4,w6}, {a0,a1,a2,a3})
        //   pos 1: dp4a({w8,w10,w12,w14}, {a4,a5,a6,a7})
        //   pos 2: dp4a({w16,w18,w20,w22}, {a8,a9,a10,a11})
        //   pos 3: dp4a({w24,w26,w28,w30}, {a12,a13,a14,a15})
        //   pos 4: dp4a({w1,w3,w5,w7}, {a16,a17,a18,a19})
        //   pos 5: dp4a({w9,w11,w13,w15}, {a20,a21,a22,a23})
        //   pos 6: dp4a({w17,w19,w21,w23}, {a24,a25,a26,a27})
        //   pos 7: dp4a({w25,w27,w29,w31}, {a28,a29,a30,a31})

        for (int kqsx = 0; kqsx < 4; kqsx++) {
            // Even section (tile pos kqsx): w[2*(4k+b)] * a[4k+b]
            for (int byte = 0; byte < 4; byte++) {
                int w_idx = 2*(4*kqsx + byte);
                int a_local = 4*kqsx + byte;
                float w_val = (float)((int)(h_pq4[b].qs[w_idx/2] >> ((w_idx%2)*4)) & 0xF) - 8;
                full_mismatched += w_val * dr * act_fwht[b*32 + a_local];
            }
            // Odd section (tile pos kqsx+4): w[2*(4k+b)+1] * a[16+4k+b]
            for (int byte = 0; byte < 4; byte++) {
                int w_idx = 2*(4*kqsx + byte) + 1;
                int a_local = 16 + 4*kqsx + byte;
                float w_val = (float)((int)(h_pq4[b].qs[w_idx/2] >> ((w_idx%2)*4)) & 0xF) - 8;
                full_mismatched += w_val * dr * act_fwht[b*32 + a_local];
            }
        }
    }

    // Reference
    float full_ref = 0;
    for (int g = 0; g < 40; g++) {
        float dr = __half2float(h_pq4[g*4].dr);
        float buf[128];
        for (int s = 0; s < 4; s++) for (int j = 0; j < 16; j++) {
            buf[s*32+2*j]   = (float)((int)(h_pq4[g*4+s].qs[j] & 0xF) - 8);
            buf[s*32+2*j+1] = (float)((int)(h_pq4[g*4+s].qs[j] >> 4) - 8);
        }
        fwht_cpu(buf, 128);
        for (int j = 0; j < 128; j++) full_ref += buf[j] * dr * act[g*128+j];
    }

    printf("Reference (spatial):     %.6f\n", full_ref);
    printf("Correct (sequential):    %.6f  err=%.6f (%.4f%%)\n",
        full_correct, fabsf(full_correct - full_ref), fabsf(full_correct - full_ref)/fabsf(full_ref)*100);
    printf("Mismatched (even/odd):   %.6f  err=%.6f (%.4f%%)\n",
        full_mismatched, fabsf(full_mismatched - full_ref), fabsf(full_mismatched - full_ref)/fabsf(full_ref)*100);

    return 0;
}
