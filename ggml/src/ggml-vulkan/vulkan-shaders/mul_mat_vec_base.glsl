#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require

#if USE_SUBGROUP_ADD || USE_SUBGROUP_ADD_NO_SHMEM
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif

#ifdef MUL_MAT_ID
#define EXPERT_COUNT 8
#endif

#include "mul_mat_vec_iface.glsl"

layout (push_constant) uniform parameter
{
    uint ncols;
    uint stride_a;
    uint stride_b;
    uint stride_d;

    uint batch_stride_a;
    uint batch_stride_b;
    uint batch_stride_d;

    uint fusion_flags;

#ifdef MUL_MAT_ID
    uint nei0;
    uint ne11;
    uint expert_i1;   // token index (legacy) or token count (group_mode != 0)
    uint nbi1;
    uint glu_limit_bits;  // MMID_GLU: float bits of the swiglu limit
    uint group_mode;  // 0: one token per dispatch (expert_i1), 1: group exclusive, 2: group shared
#else
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
#endif
} p;

layout (constant_id = 0) const uint BLOCK_SIZE = 32;
layout (constant_id = 1) const uint NUM_ROWS = 1;
layout (constant_id = 2) const uint NUM_COLS = 1;

#ifdef MUL_MAT_ID
uint expert_id;
// Per-column output/input offsets relative to column 0 (modular uint arithmetic),
// and per-column write validity. Column 0 is always the workgroup's own
// (token, expert slot); extra columns are later tokens that selected the same expert.
uint col_boff[NUM_COLS];
uint col_doff[NUM_COLS];
bool col_valid[NUM_COLS];
bool mmid_skip;
bool mmid_zero;
// ids of all tokens in the group, staged once per workgroup (<= 64 entries, host-enforced)
shared int mmid_ids[64];
#define BOFF(j) (col_boff[j])
#define DOFF(j) (col_doff[j])
#define COL_VALID(j) (col_valid[j])
#define MMID_SKIP_RETURN if (mmid_skip) { if (mmid_zero && gl_LocalInvocationID.x < num_rows) { data_d[d_offset + first_row + gl_LocalInvocationID.x] = D_TYPE(0.0); } return; }
#else
#define BOFF(j) ((j)*p.batch_stride_b)
#define DOFF(j) ((j)*p.batch_stride_d)
#define COL_VALID(j) (true)
#define MMID_SKIP_RETURN
#endif

void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#ifdef MUL_MAT_ID
    mmid_skip = false;
    mmid_zero = false;
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        col_boff[j] = 0;
        col_doff[j] = 0;
        col_valid[j] = (j == 0);
    }

    uint tok;
    uint slot;
    if (p.group_mode == 0) {
        slot = gl_GlobalInvocationID.y;
        tok = p.expert_i1;
        const int eid_i = data_ids[slot + tok * p.nbi1];
        if (eid_i < 0) {
            mmid_skip = true;
            mmid_zero = true;
            expert_id = 0u;
        } else {
            expert_id = uint(eid_i);
        }
    } else {
        // stage every token's expert ids in shared memory with one parallel load, then scan locally
        {
            const uint n_ids = p.nei0 * p.expert_i1;
            for (uint i = gl_LocalInvocationID.x; i < n_ids; i += BLOCK_SIZE) {
                mmid_ids[i] = data_ids[(i % p.nei0) + (i / p.nei0) * p.nbi1];
            }
            barrier();
        }
        // grid y = ntok * nei0; y -> (token, slot)
        // gl_WorkGroupID is known workgroup-uniform (local_size_y == 1): keeps the id scan on the scalar unit
        tok = gl_WorkGroupID.y / p.nei0;
        slot = gl_WorkGroupID.y % p.nei0;
        const int eid_i = mmid_ids[slot + tok * p.nei0];
        if (eid_i < 0) {
            mmid_skip = true;
            mmid_zero = (p.group_mode == 1);
            expert_id = 0u;
        } else {
            expert_id = uint(eid_i);

            bool earlier = false;
            uint nlater = 0;
            for (uint t = 0; t < p.expert_i1; ++t) {
                if (t == tok) {
                    continue;
                }
                int found = -1;
                for (uint s = 0; s < p.nei0; ++s) {
                    if (mmid_ids[s + t * p.nei0] == eid_i) {
                        found = int(s);
                        break;
                    }
                }
                if (found < 0) {
                    continue;
                }
                if (t < tok) {
                    earlier = true;
                } else {
                    nlater++;
                    if (nlater < NUM_COLS) {
                        const uint j = nlater;
                        col_boff[j] = ((uint(found) % p.ne11) * p.stride_b + t * p.batch_stride_b) - ((slot % p.ne11) * p.stride_b + tok * p.batch_stride_b);
                        col_doff[j] = (uint(found) * p.stride_d + t * p.batch_stride_d) - (slot * p.stride_d + tok * p.batch_stride_d);
                        col_valid[j] = true;
                    }
                }
            }
            if (p.group_mode == 1) {
                // exclusive: only experts selected by exactly one token run here
                mmid_skip = earlier || nlater != 0;
            } else {
                // shared: run once per shared expert, at its first (owner) token
                mmid_skip = earlier || nlater == 0;
            }
        }
    }
#else
    const uint batch_idx = gl_GlobalInvocationID.y;
#endif

#ifndef MUL_MAT_ID
    uint batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint i13 = batch_idx / p.ne12;
        const uint i12 = batch_idx % p.ne12;

        const uint i03 = i13 / p.broadcast3;
        const uint i02 = i12 / p.broadcast2;

        batch_idx_a = i03 * p.ne02 + i02;
    }
#endif

    a_offset =
#ifdef MUL_MAT_ID
            expert_id * (p.batch_stride_a / QUANT_K);
#else
            batch_idx_a * (p.batch_stride_a / QUANT_K);
#endif
    b_offset =
#ifdef MUL_MAT_ID
            (slot % p.ne11) * p.stride_b + tok * p.batch_stride_b;
#else
            batch_idx * p.batch_stride_b;
#endif
    d_offset =
#ifdef MUL_MAT_ID
            slot * p.stride_d + tok * p.batch_stride_d;
#else
            batch_idx * p.batch_stride_d;
#endif
}

#ifdef USE_SUBGROUP_ADD_NO_SHMEM
void reduce_result(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                if (COL_VALID(j)) {
                    data_d[DOFF(j) + d_offset + first_row + n] = D_TYPE(temp[j][n]);
                }
            }
        }
    }
}
#else
shared FLOAT_TYPE tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE];

void reduce_result(FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    // subgroupAdd is probably faster on devices that support it,
    // particularly when the workgroup has more than one subgroup
#if USE_SUBGROUP_ADD
    // sum up partial sums within a subgroup
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // Go through shared memory to sum partials across subgroups
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp[j][n];
            }
        }
    }
    barrier();
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                temp[j][n] = FLOAT_TYPE(0);
                [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                    temp[j][n] += tmpsh[j][n][s];
                }
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                if (COL_VALID(j)) {
                    data_d[DOFF(j) + d_offset + first_row + n] = D_TYPE(temp[j][n]);
                }
            }
        }
    }
#else
    // sum up partial sums and write back result
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            tmpsh[j][n][tid] = temp[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    tmpsh[j][n][0] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    tmpsh[j][n][0] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                if (COL_VALID(j)) {
                    data_d[DOFF(j) + d_offset + first_row + n] = D_TYPE(tmpsh[j][n][0]);
                }
            }
        }
    }
#endif
}
#endif
