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
    uint expert_i1;       // group_mode 0: token index; 1/2: token count; 3: nbi1 (row stride in data_ids)
    uint ids_row_offset;  // group_mode 0/3: base offset in data_ids; 1/2: nbi1 (row stride)
    uint glu_limit_bits;  // MMID_GLU: float bits of the swiglu limit
    uint group_mode;      // 0: one token per dispatch, 1: group exclusive, 2: group shared, 3: batched multi-token
#else
    uint base_work_group_y;
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
#endif

#ifdef EPILOGUE
    // element offsets into the tensors a generated epilogue reads and writes (see store_hook.glsl)
    uint epilogue_offs[EPILOGUE_NUM_SLOTS];
#endif
} p;

layout (constant_id = 0) const uint BLOCK_SIZE = 32;
layout (constant_id = 1) const uint NUM_ROWS = 1;
layout (constant_id = 2) const uint NUM_COLS = 1;

#define STORE_DEFAULT(idx, v) data_d[idx] = FLOAT_TO_D(v)
#include "store_hook.glsl"
#ifdef MUL_MAT_ID
uint expert_id;
bool expert_skip; // an id of -1 skips the slot, the result row is zeroed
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
#define MMID_SKIP_RETURN if (mmid_skip) { if (mmid_zero && gl_LocalInvocationID.x < num_rows) { store_result(d_offset + first_row + gl_LocalInvocationID.x, FLOAT_TYPE(0.0)); } return; }
#else
#define BOFF(j) ((j)*p.batch_stride_b)
#define DOFF(j) ((j)*p.batch_stride_d)
#define COL_VALID(j) (true)
#define MMID_SKIP_RETURN
#endif

void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#ifdef MUL_MAT_ID
    expert_skip = false;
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
        slot = gl_WorkGroupID.y;
        tok = p.expert_i1;
        const int eid_i = data_ids[p.ids_row_offset + slot];
        if (eid_i < 0) {
            expert_skip = true;
            mmid_skip = true;
            mmid_zero = true;
            expert_id = 0u;
        } else {
            expert_id = uint(eid_i);
        }
    } else if (p.group_mode == 3) {
        tok = gl_WorkGroupID.y / p.nei0;
        slot = gl_WorkGroupID.y % p.nei0;
        const int eid_i = data_ids[p.ids_row_offset + tok * p.expert_i1 + slot];
        if (eid_i < 0) {
            expert_skip = true;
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
                mmid_ids[i] = data_ids[(i % p.nei0) + (i / p.nei0) * p.ids_row_offset];
            }
            barrier();
        }
        // grid y = ntok * nei0; y -> (token, slot)
        // gl_WorkGroupID is known workgroup-uniform (local_size_y == 1): keeps the id scan on the scalar unit
        tok = gl_WorkGroupID.y / p.nei0;
        slot = gl_WorkGroupID.y % p.nei0;
        const int eid_i = mmid_ids[slot + tok * p.nei0];
        if (eid_i < 0) {
            expert_skip = true;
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
    const uint batch_idx = gl_WorkGroupID.y + p.base_work_group_y;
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

#ifdef MUL_MAT_ID
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.stride_d + (row)) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? expert_id : 0u))
#else
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? (row) : 0u)
#endif
#define APPLY_WEIGHT_SCALE(acc, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc) *= FLOAT_TYPE(WEIGHT_SCALE_READ(WEIGHT_SCALE_INDEX(row))); \
    }

// Applies the fused ops to the result for column j and row first_row + n, and stores it.
void store_output(const uint j, const uint n, const uint d_offset, const uint first_row, FLOAT_TYPE value) {
    APPLY_WEIGHT_SCALE(value, first_row + n);
#ifdef MUL_MAT_ID
    if (!COL_VALID(j)) {
        return;
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
        value += FLOAT_TYPE(FUSE_READ(data_fuse0[expert_id*p.stride_d + first_row + n]));
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
        const uint expert_i0 = gl_GlobalInvocationID.y;
        value *= FLOAT_TYPE(FUSE_READ(data_fuse0[expert_i0]));
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
        const uint expert_i0 = gl_GlobalInvocationID.y;
        value *= FLOAT_TYPE(FUSE_READ(data_fuse1[expert_i0]));
    }
    if (expert_skip) {
        value = FLOAT_TYPE(0);
    }
    store_result(DOFF(j) + d_offset + first_row + n, value);
#else
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
        value += FLOAT_TYPE(FUSE_READ(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]));
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
        value += FLOAT_TYPE(FUSE_READ(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]));
    }
    store_result(j*p.batch_stride_d + d_offset + first_row + n, value);
#endif
}

// The reductions below spread the NUM_COLS x NUM_ROWS results over the invocations: result e is
// column e / NUM_ROWS, row e % NUM_ROWS, and invocation e % BLOCK_SIZE stores it. A generated
// epilogue loads its own operands, and this way those loads run in parallel.
const uint NUM_RESULTS = NUM_COLS * NUM_ROWS;

// The loops over results start at 0 rather than at tid, so their trip count is a constant and they
// can unroll. The bounds check folds away when NUM_RESULTS is a multiple of BLOCK_SIZE.
bool result_in_range(const uint e) {
    return NUM_RESULTS % BLOCK_SIZE == 0 || e < NUM_RESULTS;
}
#ifdef USE_SUBGROUP_ADD_NO_SHMEM
void reduce_result(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // The workgroup is one full subgroup in this mode, so every invocation has all the sums.
    [[unroll]] for (uint e0 = 0; e0 < NUM_RESULTS; e0 += BLOCK_SIZE) {
        const uint e = e0 + tid;
        const uint j = e / NUM_ROWS;
        const uint n = e % NUM_ROWS;
        if (result_in_range(e) && n < num_rows) {
            // Select the sum with constant indices, because a dynamic index can move temp to memory.
            FLOAT_TYPE value = FLOAT_TYPE(0);
            [[unroll]] for (uint jj = 0; jj < NUM_COLS; ++jj) {
                [[unroll]] for (uint nn = 0; nn < NUM_ROWS; ++nn) {
                    if (jj * NUM_ROWS + nn == e) {
                        value = temp[jj][nn];
                    }
                }
            }
            store_output(j, n, d_offset, first_row, value);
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
    [[unroll]] for (uint e0 = 0; e0 < NUM_RESULTS; e0 += BLOCK_SIZE) {
        const uint e = e0 + tid;
        const uint j = e / NUM_ROWS;
        const uint n = e % NUM_ROWS;
        if (result_in_range(e) && n < num_rows) {
            FLOAT_TYPE value = FLOAT_TYPE(0);
            [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                value += tmpsh[j][n][s];
            }
            store_output(j, n, d_offset, first_row, value);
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
    [[unroll]] for (uint e0 = 0; e0 < NUM_RESULTS; e0 += BLOCK_SIZE) {
        const uint e = e0 + tid;
        const uint j = e / NUM_ROWS;
        const uint n = e % NUM_ROWS;
        if (result_in_range(e) && n < num_rows) {
            store_output(j, n, d_offset, first_row, tmpsh[j][n][0]);
        }
    }
#endif
}
#endif

// Each row group uses num_blocks_per_row groups of 16 threads. Its row offset is rs = ix / num_blocks_per_row.
// temp[j][n] holds the partial sum of the row rs + n*row_groups. Move it to the slot of that row and reduce.
#define MMV_MOVE_ROW_GROUPS(G)                                                       \
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {                                 \
        [[unroll]] for (uint r = 0; r < NUM_ROWS; ++r) {                             \
            rows[j][r] = (r % G == rs) ? temp[j][r / G] : FLOAT_TYPE(0);              \
        }                                                                            \
    }

void reduce_result_row_groups(const in FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint row_groups, const in uint rs, const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t tid) {
    FLOAT_TYPE rows[NUM_COLS][NUM_ROWS];
    if (row_groups == 2) {
        MMV_MOVE_ROW_GROUPS(2)
    } else if (row_groups == 4) {
        MMV_MOVE_ROW_GROUPS(4)
    } else {
        MMV_MOVE_ROW_GROUPS(8)
    }
    reduce_result(rows, d_offset, first_row, NUM_ROWS, tid);
}

// Compare against specialization constants to avoid runtime division in the common path.
uint mmv_row_groups(const uint num_blocks_per_row, const uint it_size, const uint num_rows) {
    if (num_rows != NUM_ROWS) {
        return 1;
    }
    if (NUM_ROWS % 2 == 0 && it_size % 2 == 0 && num_blocks_per_row == it_size / 2) {
        return 2;
    }
    if (NUM_ROWS % 4 == 0 && it_size % 4 == 0 && num_blocks_per_row == it_size / 4) {
        return 4;
    }
    if (NUM_ROWS % 8 == 0 && it_size % 8 == 0 && num_blocks_per_row == it_size / 8) {
        return 8;
    }
    return 1;
}
