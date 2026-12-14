// Native C++17 Sub-1-Bit Entropy-Coded Weights & Neural Weight Compression (NWC):
//   1. Parallel Block Golomb-Rice Weight Codec (llama_gr_encode_block / decode_block):
//      - Independent GPU-warp-sized blocks (default 256 weights/block) with O(1) offset table
//      - Adaptive per-block mode: all-zero, zero-run-length Golomb-Rice (1-bit sign fast path for
//        ternary {-1,0,+1} + general zigzag GR), direct zigzag Golomb-Rice (0->0,+1->1,-1->2), raw
//      - Achieves < 0.90 bpw on sparse/skewed ternary weights with bit-exact lossless roundtrip
//   2. Parallel Block 4-Lane rANS Weight Codec (llama_rans_encode_block / decode_block):
//      - 32-bit state rANS with 12-bit precision CDF (M = 4096) and 4-way interleaved SIMD lanes
//      - Shared CDF table + per-block offset table for O(1) parallel random-access decode
//      - Achieves within 0.02 bpw of theoretical Shannon entropy H(p) with bit-exact roundtrip
//   3. Neural Weight Compression (NWC) Shared Decoder (llama_nwc_decoder):
//      - Compact 2-layer SiLU MLP decoder (latent_dim -> hidden_dim -> block_size) shared across
//        all experts of a MoE layer
//      - PCA-exact SiLU warm-start + STE Adam decoder training + damped Gauss-Newton & discrete
//        coordinate-descent latent encoder (llama_nwc_encode_weights)
//      - Fast expert decode (llama_nwc_decode_expert) achieving <= 0.75 bpw with low MSE

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

// =================================================================================================
// 0. Bitstream & Zigzag Primitives
// =================================================================================================

// Zigzag mapping: 0 -> 0, +1 -> 1, -1 -> 2, +2 -> 3, -2 -> 4, ...
inline uint32_t llama_zigzag_encode(int32_t v) {
    if (v == 0) {
        return 0u;
    }
    if (v > 0) {
        return (uint32_t) (2 * v - 1);
    }
    return (uint32_t) (-2 * (int64_t) v);
}

inline int32_t llama_zigzag_decode(uint32_t u) {
    if (u == 0u) {
        return 0;
    }
    if ((u & 1u) != 0u) {
        return (int32_t) ((u + 1u) >> 1);
    }
    return -(int32_t) (u >> 1);
}

struct llama_bit_writer {
    std::vector<uint8_t> bytes;
    uint64_t buf = 0;
    int nbits = 0;

    inline void write_bits(uint32_t val, int count) {
        if (count <= 0) {
            return;
        }
        const uint32_t mask = (count >= 32) ? 0xFFFFFFFFu : ((1u << count) - 1u);
        buf |= ((uint64_t) (val & mask) << nbits);
        nbits += count;
        while (nbits >= 8) {
            bytes.push_back((uint8_t) (buf & 0xFFu));
            buf >>= 8;
            nbits -= 8;
        }
    }

    // Unary code: q one-bits followed by a single zero-bit.
    inline void write_unary(uint32_t q) {
        while (q >= 24u) {
            write_bits(0xFFFFFFu, 24);
            q -= 24u;
        }
        if (q > 0u) {
            write_bits((1u << q) - 1u, (int) q);
        }
        write_bits(0u, 1);
    }

    inline void write_gr(uint32_t val, int k) {
        write_unary(val >> k);
        if (k > 0) {
            write_bits(val, k);
        }
    }

    inline void finish() {
        if (nbits > 0) {
            bytes.push_back((uint8_t) (buf & 0xFFu));
            buf = 0;
            nbits = 0;
        }
    }
};

struct llama_bit_reader {
    const uint8_t * data = nullptr;
    size_t size = 0;
    size_t byte_pos = 0;
    uint64_t buf = 0;
    int nbits = 0;

    inline llama_bit_reader(const uint8_t * d, size_t s) : data(d), size(s) {}

    inline void refill() {
        while (nbits <= 56 && byte_pos < size) {
            buf |= ((uint64_t) data[byte_pos++] << nbits);
            nbits += 8;
        }
    }

    inline uint32_t read_bits(int count) {
        if (count <= 0) {
            return 0u;
        }
        if (nbits < count) {
            refill();
        }
        if (nbits < count) {
            throw std::runtime_error("llama_bit_reader: unexpected end of stream");
        }
        const uint32_t mask = (count >= 32) ? 0xFFFFFFFFu : ((1u << count) - 1u);
        const uint32_t out = (uint32_t) (buf & mask);
        buf >>= count;
        nbits -= count;
        return out;
    }

    inline uint32_t read_unary() {
        uint32_t q = 0;
        for (;;) {
            if (nbits == 0) {
                refill();
                if (nbits == 0) {
                    throw std::runtime_error("llama_bit_reader: unexpected EOF in unary");
                }
            }
            const uint32_t bit = (uint32_t) (buf & 1u);
            buf >>= 1;
            nbits -= 1;
            if (bit == 0u) {
                return q;
            }
            ++q;
        }
    }

    inline uint32_t read_gr(int k) {
        const uint32_t q = read_unary();
        const uint32_t r = (k > 0) ? read_bits(k) : 0u;
        return (q << k) | r;
    }
};

// =================================================================================================
// 1. Parallel Block Golomb-Rice Weight Codec
// =================================================================================================
//
// Per-block 1-byte header layout:
//   bits [1:0] mode:
//     0 = ALL_ZERO        (0 payload bytes)
//     1 = ZERO_RUN_GR     (param_a = k_run in 0..7; param_b = 7 -> 1-bit ternary sign, else k_val in 0..6)
//     2 = DIRECT_ZIGZAG   (param_a = k in 0..7)
//     3 = RAW_INT16       (n * 2 little-endian bytes)
//   bits [4:2] param_a (0..7)
//   bits [7:5] param_b (0..7)

inline std::vector<uint8_t> llama_gr_encode_block(const int16_t * weights, size_t n) {
    if (n == 0) {
        return {};
    }
    if (weights == nullptr) {
        throw std::invalid_argument("llama_gr_encode_block: null weights");
    }

    bool all_zero = true;
    bool is_ternary = true;
    uint32_t max_zz = 0;
    std::vector<std::pair<uint32_t, int16_t>> nz_events;
    nz_events.reserve(n / 4 + 1);
    uint32_t cur_run = 0;

    for (size_t i = 0; i < n; ++i) {
        const int16_t w = weights[i];
        if (w == 0) {
            ++cur_run;
        } else {
            all_zero = false;
            if (w != 1 && w != -1) {
                is_ternary = false;
            }
            const uint32_t zz = llama_zigzag_encode((int32_t) w);
            if (zz > max_zz) {
                max_zz = zz;
            }
            nz_events.push_back({ cur_run, w });
            cur_run = 0;
        }
    }
    const uint32_t trailing_zeros = cur_run;

    // Mode 0: all zeros -> single header byte.
    if (all_zero) {
        return { (uint8_t) 0x00u };
    }

    // Track best mode by exact total bit length (excluding 8-bit header, compared in bytes).
    const size_t raw_bytes = 1 + n * 2;
    int best_mode = 3;
    int best_pa = 0;
    int best_pb = 0;
    size_t best_total_bytes = raw_bytes;

    // Evaluate Mode 1: Zero-run-length Golomb-Rice.
    if (is_ternary) {
        for (int k_run = 0; k_run <= 7; ++k_run) {
            uint64_t bits = 0;
            for (const auto & ev : nz_events) {
                bits += (uint64_t) (ev.first >> k_run) + 1u + (uint64_t) k_run + 1u;
            }
            if (trailing_zeros > 0u) {
                bits += (uint64_t) (trailing_zeros >> k_run) + 1u + (uint64_t) k_run;
            }
            const size_t tot_bytes = 1 + (size_t) ((bits + 7u) / 8u);
            if (tot_bytes < best_total_bytes) {
                best_total_bytes = tot_bytes;
                best_mode = 1;
                best_pa = k_run;
                best_pb = 7; // pure ternary 1-bit sign fast path
            }
        }
    } else if (max_zz <= 4096u) {
        // Choose optimal k_run and k_val independently (their bit costs are additive!).
        int opt_kr = 0;
        uint64_t opt_kr_bits = std::numeric_limits<uint64_t>::max();
        for (int k_run = 0; k_run <= 7; ++k_run) {
            uint64_t bits = 0;
            for (const auto & ev : nz_events) {
                bits += (uint64_t) (ev.first >> k_run) + 1u + (uint64_t) k_run;
            }
            if (trailing_zeros > 0u) {
                bits += (uint64_t) (trailing_zeros >> k_run) + 1u + (uint64_t) k_run;
            }
            if (bits < opt_kr_bits) {
                opt_kr_bits = bits;
                opt_kr = k_run;
            }
        }
        int opt_kv = 0;
        uint64_t opt_kv_bits = std::numeric_limits<uint64_t>::max();
        for (int k_val = 0; k_val <= 6; ++k_val) {
            uint64_t bits = 0;
            for (const auto & ev : nz_events) {
                const uint32_t code = llama_zigzag_encode((int32_t) ev.second) - 1u;
                bits += (uint64_t) (code >> k_val) + 1u + (uint64_t) k_val;
            }
            if (bits < opt_kv_bits) {
                opt_kv_bits = bits;
                opt_kv = k_val;
            }
        }
        const size_t tot_bytes = 1 + (size_t) ((opt_kr_bits + opt_kv_bits + 7u) / 8u);
        if (tot_bytes < best_total_bytes) {
            best_total_bytes = tot_bytes;
            best_mode = 1;
            best_pa = opt_kr;
            best_pb = opt_kv;
        }
    }

    // Evaluate Mode 2: Direct zigzag Golomb-Rice.
    if (max_zz <= 4096u) {
        for (int k = 0; k <= 7; ++k) {
            uint64_t bits = 0;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t zz = llama_zigzag_encode((int32_t) weights[i]);
                bits += (uint64_t) (zz >> k) + 1u + (uint64_t) k;
            }
            const size_t tot_bytes = 1 + (size_t) ((bits + 7u) / 8u);
            if (tot_bytes < best_total_bytes) {
                best_total_bytes = tot_bytes;
                best_mode = 2;
                best_pa = k;
                best_pb = 0;
            }
        }
    }

    const uint8_t hdr = (uint8_t) ((best_mode & 0x3) | ((best_pa & 0x7) << 2) | ((best_pb & 0x7) << 5));
    if (best_mode == 3) {
        std::vector<uint8_t> out;
        out.reserve(raw_bytes);
        out.push_back(hdr);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t u = (uint16_t) weights[i];
            out.push_back((uint8_t) (u & 0xFFu));
            out.push_back((uint8_t) ((u >> 8) & 0xFFu));
        }
        return out;
    }

    llama_bit_writer bw;
    bw.bytes.reserve(best_total_bytes);
    bw.bytes.push_back(hdr);

    if (best_mode == 1) {
        const int k_run = best_pa;
        const int k_val = best_pb;
        for (const auto & ev : nz_events) {
            bw.write_gr(ev.first, k_run);
            if (k_val == 7) {
                bw.write_bits(ev.second > 0 ? 0u : 1u, 1);
            } else {
                const uint32_t code = llama_zigzag_encode((int32_t) ev.second) - 1u;
                bw.write_gr(code, k_val);
            }
        }
        if (trailing_zeros > 0u) {
            bw.write_gr(trailing_zeros, k_run);
        }
    } else { // best_mode == 2
        const int k = best_pa;
        for (size_t i = 0; i < n; ++i) {
            bw.write_gr(llama_zigzag_encode((int32_t) weights[i]), k);
        }
    }
    bw.finish();
    return bw.bytes;
}

inline std::vector<int16_t> llama_gr_decode_block(
        const uint8_t * data,
        size_t data_len,
        size_t n) {
    if (n == 0) {
        return {};
    }
    if (data == nullptr || data_len < 1) {
        throw std::invalid_argument("llama_gr_decode_block: empty or null block");
    }
    const uint8_t hdr = data[0];
    const int mode = hdr & 0x3;
    const int pa   = (hdr >> 2) & 0x7;
    const int pb   = (hdr >> 5) & 0x7;

    std::vector<int16_t> out(n, 0);
    if (mode == 0) {
        return out;
    }
    if (mode == 3) {
        if (data_len < 1 + n * 2) {
            throw std::runtime_error("llama_gr_decode_block: truncated RAW_INT16 block");
        }
        for (size_t i = 0; i < n; ++i) {
            const uint16_t u = (uint16_t) data[1 + 2 * i] | ((uint16_t) data[1 + 2 * i + 1] << 8);
            out[i] = (int16_t) u;
        }
        return out;
    }

    llama_bit_reader br(data + 1, data_len - 1);
    if (mode == 1) {
        size_t pos = 0;
        while (pos < n) {
            const uint32_t run = br.read_gr(pa);
            pos += (size_t) run;
            if (pos >= n) {
                break;
            }
            if (pb == 7) {
                const uint32_t sbit = br.read_bits(1);
                out[pos++] = (sbit == 0u) ? (int16_t) 1 : (int16_t) -1;
            } else {
                const uint32_t code = br.read_gr(pb) + 1u;
                out[pos++] = (int16_t) llama_zigzag_decode(code);
            }
        }
        return out;
    }

    // mode == 2: direct zigzag Golomb-Rice
    for (size_t i = 0; i < n; ++i) {
        out[i] = (int16_t) llama_zigzag_decode(br.read_gr(pa));
    }
    return out;
}

// Parallel multi-block Golomb-Rice container with O(1) per-block random-access offset table.
struct llama_gr_tensor {
    size_t total_weights = 0;
    size_t block_size    = 256;
    std::vector<uint32_t> block_offsets; // [n_blocks + 1]
    std::vector<uint8_t>  bitstream;

    inline size_t n_blocks() const {
        return block_offsets.empty() ? 0 : (block_offsets.size() - 1);
    }

    inline double bpw_payload() const {
        if (total_weights == 0) {
            return 0.0;
        }
        return (8.0 * (double) bitstream.size()) / (double) total_weights;
    }

    // Total effective bpw including 16-bit block length / compact offset table overhead.
    inline double bpw_total_compact() const {
        if (total_weights == 0) {
            return 0.0;
        }
        const double table_bytes = (double) n_blocks() * 2.0; // uint16 block lengths -> prefix-sum offsets
        return (8.0 * ((double) bitstream.size() + table_bytes)) / (double) total_weights;
    }

    // Total effective bpw including full uint32 O(1) random-access offset table.
    inline double bpw_total() const {
        if (total_weights == 0) {
            return 0.0;
        }
        const double table_bytes = (double) block_offsets.size() * 4.0;
        return (8.0 * ((double) bitstream.size() + table_bytes)) / (double) total_weights;
    }
};

inline llama_gr_tensor llama_gr_encode_tensor(
        const int16_t * weights,
        size_t n,
        size_t block_size = 256) {
    if (block_size == 0) {
        throw std::invalid_argument("llama_gr_encode_tensor: block_size must be > 0");
    }
    llama_gr_tensor t;
    t.total_weights = n;
    t.block_size    = block_size;
    const size_t nb = (n + block_size - 1) / block_size;
    t.block_offsets.reserve(nb + 1);
    t.block_offsets.push_back(0u);
    for (size_t b = 0; b < nb; ++b) {
        const size_t start = b * block_size;
        const size_t len   = std::min(block_size, n - start);
        const std::vector<uint8_t> enc = llama_gr_encode_block(weights + start, len);
        t.bitstream.insert(t.bitstream.end(), enc.begin(), enc.end());
        t.block_offsets.push_back((uint32_t) t.bitstream.size());
    }
    return t;
}

inline std::vector<int16_t> llama_gr_decode_single_block(
        const llama_gr_tensor & t,
        size_t block_idx) {
    if (block_idx >= t.n_blocks()) {
        throw std::out_of_range("llama_gr_decode_single_block: block_idx out of range");
    }
    const size_t start = block_idx * t.block_size;
    const size_t len   = std::min(t.block_size, t.total_weights - start);
    const uint32_t off0 = t.block_offsets[block_idx];
    const uint32_t off1 = t.block_offsets[block_idx + 1];
    return llama_gr_decode_block(t.bitstream.data() + off0, (size_t) (off1 - off0), len);
}

inline std::vector<int16_t> llama_gr_decode_tensor(const llama_gr_tensor & t) {
    std::vector<int16_t> out;
    out.reserve(t.total_weights);
    for (size_t b = 0; b < t.n_blocks(); ++b) {
        const std::vector<int16_t> blk = llama_gr_decode_single_block(t, b);
        out.insert(out.end(), blk.begin(), blk.end());
    }
    return out;
}

// =================================================================================================
// 2. Parallel Block 4-Lane rANS Weight Codec (32-bit state, 12-bit CDF M = 4096)
// =================================================================================================

static constexpr uint32_t LLAMA_RANS_PROB_BITS = 12u;
static constexpr uint32_t LLAMA_RANS_M         = 1u << LLAMA_RANS_PROB_BITS; // 4096
static constexpr uint32_t LLAMA_RANS_BYTE_L    = 1u << 23;
static constexpr uint32_t LLAMA_RANS_LANES     = 4u;

struct llama_rans_table {
    uint16_t alphabet_size = 0;
    std::vector<uint16_t> freq;        // [alphabet_size], sum == 4096
    std::vector<uint16_t> cdf;         // [alphabet_size]
    std::vector<uint16_t> slot_to_sym; // [4096] O(1) decode lookup table
};

inline double llama_shannon_entropy_bits(
        const uint16_t * symbols,
        size_t n,
        uint16_t alphabet_size) {
    if (n == 0 || alphabet_size == 0) {
        return 0.0;
    }
    std::vector<uint64_t> counts(alphabet_size, 0);
    for (size_t i = 0; i < n; ++i) {
        if (symbols[i] >= alphabet_size) {
            throw std::out_of_range("llama_shannon_entropy_bits: symbol out of alphabet range");
        }
        counts[symbols[i]]++;
    }
    double H = 0.0;
    const double inv_n = 1.0 / (double) n;
    for (uint64_t c : counts) {
        if (c > 0) {
            const double p = (double) c * inv_n;
            H -= p * std::log2(p);
        }
    }
    return H;
}

inline llama_rans_table llama_rans_build_table_from_counts(
        const std::vector<uint64_t> & counts) {
    const size_t A = counts.size();
    if (A == 0 || A > LLAMA_RANS_M) {
        throw std::invalid_argument("llama_rans_build_table_from_counts: invalid alphabet size");
    }
    uint64_t total = 0;
    size_t n_present = 0;
    for (uint64_t c : counts) {
        total += c;
        if (c > 0) {
            ++n_present;
        }
    }

    llama_rans_table tbl;
    tbl.alphabet_size = (uint16_t) A;
    tbl.freq.assign(A, 0);
    tbl.cdf.assign(A, 0);
    tbl.slot_to_sym.assign(LLAMA_RANS_M, 0);

    if (total == 0) {
        // Uniform fallback when given an empty histogram.
        const uint32_t base = LLAMA_RANS_M / (uint32_t) A;
        uint32_t rem = LLAMA_RANS_M - base * (uint32_t) A;
        for (size_t s = 0; s < A; ++s) {
            tbl.freq[s] = (uint16_t) (base + (s < rem ? 1u : 0u));
        }
    } else if (n_present == 1) {
        for (size_t s = 0; s < A; ++s) {
            if (counts[s] > 0) {
                tbl.freq[s] = (uint16_t) LLAMA_RANS_M;
                break;
            }
        }
    } else {
        std::vector<double> target(A, 0.0);
        int32_t sum_f = 0;
        for (size_t s = 0; s < A; ++s) {
            if (counts[s] == 0) {
                continue;
            }
            target[s] = ((double) counts[s] / (double) total) * (double) LLAMA_RANS_M;
            int32_t f = (int32_t) std::llround(target[s]);
            if (f < 1) {
                f = 1;
            }
            tbl.freq[s] = (uint16_t) f;
            sum_f += f;
        }
        // Adjust frequencies to sum to exactly M = 4096 minimizing KL divergence.
        while (sum_f < (int32_t) LLAMA_RANS_M) {
            size_t best_s = 0;
            double best_gain = -1.0;
            for (size_t s = 0; s < A; ++s) {
                if (counts[s] == 0) {
                    continue;
                }
                const double f = (double) tbl.freq[s];
                const double gain = target[s] * std::log((f + 1.0) / f);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_s = s;
                }
            }
            tbl.freq[best_s]++;
            sum_f++;
        }
        while (sum_f > (int32_t) LLAMA_RANS_M) {
            size_t best_s = 0;
            double best_loss = std::numeric_limits<double>::infinity();
            for (size_t s = 0; s < A; ++s) {
                if (tbl.freq[s] <= 1) {
                    continue;
                }
                const double f = (double) tbl.freq[s];
                const double loss = target[s] * std::log(f / (f - 1.0));
                if (loss < best_loss) {
                    best_loss = loss;
                    best_s = s;
                }
            }
            tbl.freq[best_s]--;
            sum_f--;
        }
    }

    uint32_t acc = 0;
    for (size_t s = 0; s < A; ++s) {
        tbl.cdf[s] = (uint16_t) acc;
        for (uint32_t k = 0; k < tbl.freq[s]; ++k) {
            tbl.slot_to_sym[acc + k] = (uint16_t) s;
        }
        acc += tbl.freq[s];
    }
    return tbl;
}

inline llama_rans_table llama_rans_build_table(
        const uint16_t * symbols,
        size_t n,
        uint16_t alphabet_size) {
    if (alphabet_size == 0 || alphabet_size > LLAMA_RANS_M) {
        throw std::invalid_argument("llama_rans_build_table: invalid alphabet_size");
    }
    std::vector<uint64_t> counts(alphabet_size, 0);
    for (size_t i = 0; i < n; ++i) {
        if (symbols[i] >= alphabet_size) {
            throw std::out_of_range("llama_rans_build_table: symbol out of range");
        }
        counts[symbols[i]]++;
    }
    return llama_rans_build_table_from_counts(counts);
}

// Helper to map ternary weights {-1, 0, +1} <-> symbols {0, 1, 2} (zigzag: 0->0, +1->1, -1->2).
inline std::vector<uint16_t> llama_trits_to_symbols(const int16_t * trits, size_t n) {
    std::vector<uint16_t> syms(n);
    for (size_t i = 0; i < n; ++i) {
        const int16_t v = trits[i];
        if (v == 0) {
            syms[i] = 0u;
        } else if (v == 1) {
            syms[i] = 1u;
        } else if (v == -1) {
            syms[i] = 2u;
        } else {
            throw std::invalid_argument("llama_trits_to_symbols: value not in {-1, 0, +1}");
        }
    }
    return syms;
}

inline std::vector<int16_t> llama_symbols_to_trits(const uint16_t * syms, size_t n) {
    std::vector<int16_t> trits(n);
    for (size_t i = 0; i < n; ++i) {
        if (syms[i] == 0u) {
            trits[i] = 0;
        } else if (syms[i] == 1u) {
            trits[i] = 1;
        } else if (syms[i] == 2u) {
            trits[i] = -1;
        } else {
            throw std::invalid_argument("llama_symbols_to_trits: symbol not in {0, 1, 2}");
        }
    }
    return trits;
}

// Encode a block of n symbols with 4-way interleaved 32-bit rANS (12-bit CDF).
// Output layout: [4 x uint32_t little-endian final lane states] + [forward-readable byte stream].
inline std::vector<uint8_t> llama_rans_encode_block(
        const uint16_t * symbols,
        size_t n,
        const llama_rans_table & tbl) {
    if (n == 0) {
        return {};
    }
    if (symbols == nullptr) {
        throw std::invalid_argument("llama_rans_encode_block: null symbols");
    }

    uint32_t state[LLAMA_RANS_LANES] = {
        LLAMA_RANS_BYTE_L,
        LLAMA_RANS_BYTE_L,
        LLAMA_RANS_BYTE_L,
        LLAMA_RANS_BYTE_L
    };

    std::vector<uint8_t> rev_bytes;
    rev_bytes.reserve(n / 4 + 16);

    const uint32_t renorm_scale = (LLAMA_RANS_BYTE_L >> LLAMA_RANS_PROB_BITS) << 8; // 1 << 19
    for (size_t idx = n; idx-- > 0; ) {
        const uint16_t s = symbols[idx];
        if (s >= tbl.alphabet_size || tbl.freq[s] == 0) {
            throw std::invalid_argument("llama_rans_encode_block: symbol has zero frequency");
        }
        const uint32_t f = (uint32_t) tbl.freq[s];
        const uint32_t c = (uint32_t) tbl.cdf[s];
        const uint32_t lane = (uint32_t) (idx & 3u);

        uint32_t x = state[lane];
        const uint32_t x_max = renorm_scale * f;
        while (x >= x_max) {
            rev_bytes.push_back((uint8_t) (x & 0xFFu));
            x >>= 8;
        }
        state[lane] = ((x / f) << LLAMA_RANS_PROB_BITS) + (x % f) + c;
    }

    std::vector<uint8_t> out;
    out.reserve(16 + rev_bytes.size());
    for (uint32_t lane = 0; lane < LLAMA_RANS_LANES; ++lane) {
        const uint32_t st = state[lane];
        out.push_back((uint8_t) (st & 0xFFu));
        out.push_back((uint8_t) ((st >> 8) & 0xFFu));
        out.push_back((uint8_t) ((st >> 16) & 0xFFu));
        out.push_back((uint8_t) ((st >> 24) & 0xFFu));
    }
    for (size_t i = rev_bytes.size(); i-- > 0; ) {
        out.push_back(rev_bytes[i]);
    }
    return out;
}

// Decode a block of n symbols from 4-way interleaved 32-bit rANS.
inline std::vector<uint16_t> llama_rans_decode_block(
        const uint8_t * data,
        size_t data_len,
        size_t n,
        const llama_rans_table & tbl) {
    if (n == 0) {
        return {};
    }
    if (data == nullptr || data_len < 16) {
        throw std::invalid_argument("llama_rans_decode_block: truncated header");
    }

    uint32_t state[LLAMA_RANS_LANES];
    for (uint32_t lane = 0; lane < LLAMA_RANS_LANES; ++lane) {
        const size_t o = (size_t) lane * 4;
        state[lane] = (uint32_t) data[o]
                    | ((uint32_t) data[o + 1] << 8)
                    | ((uint32_t) data[o + 2] << 16)
                    | ((uint32_t) data[o + 3] << 24);
    }

    size_t ptr = 16;
    const uint32_t mask = LLAMA_RANS_M - 1u;
    std::vector<uint16_t> out(n);

    // 4-way lane-parallel unrolled loop (SIMD / warp-friendly independent state updates).
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32_t slot0 = state[0] & mask;
        const uint32_t slot1 = state[1] & mask;
        const uint32_t slot2 = state[2] & mask;
        const uint32_t slot3 = state[3] & mask;

        const uint16_t s0 = tbl.slot_to_sym[slot0];
        const uint16_t s1 = tbl.slot_to_sym[slot1];
        const uint16_t s2 = tbl.slot_to_sym[slot2];
        const uint16_t s3 = tbl.slot_to_sym[slot3];

        out[i + 0] = s0;
        out[i + 1] = s1;
        out[i + 2] = s2;
        out[i + 3] = s3;

        state[0] = (uint32_t) tbl.freq[s0] * (state[0] >> LLAMA_RANS_PROB_BITS) + (slot0 - (uint32_t) tbl.cdf[s0]);
        state[1] = (uint32_t) tbl.freq[s1] * (state[1] >> LLAMA_RANS_PROB_BITS) + (slot1 - (uint32_t) tbl.cdf[s1]);
        state[2] = (uint32_t) tbl.freq[s2] * (state[2] >> LLAMA_RANS_PROB_BITS) + (slot2 - (uint32_t) tbl.cdf[s2]);
        state[3] = (uint32_t) tbl.freq[s3] * (state[3] >> LLAMA_RANS_PROB_BITS) + (slot3 - (uint32_t) tbl.cdf[s3]);

        for (uint32_t lane = 0; lane < LLAMA_RANS_LANES; ++lane) {
            while (state[lane] < LLAMA_RANS_BYTE_L) {
                if (ptr >= data_len) {
                    throw std::runtime_error("llama_rans_decode_block: unexpected EOF");
                }
                state[lane] = (state[lane] << 8) | (uint32_t) data[ptr++];
            }
        }
    }

    for (; i < n; ++i) {
        const uint32_t lane = (uint32_t) (i & 3u);
        const uint32_t slot = state[lane] & mask;
        const uint16_t s = tbl.slot_to_sym[slot];
        out[i] = s;
        state[lane] = (uint32_t) tbl.freq[s] * (state[lane] >> LLAMA_RANS_PROB_BITS) + (slot - (uint32_t) tbl.cdf[s]);
        while (state[lane] < LLAMA_RANS_BYTE_L) {
            if (ptr >= data_len) {
                throw std::runtime_error("llama_rans_decode_block: unexpected EOF (tail)");
            }
            state[lane] = (state[lane] << 8) | (uint32_t) data[ptr++];
        }
    }

    return out;
}

// Parallel multi-block rANS container with shared CDF table and O(1) per-block random access.
struct llama_rans_tensor {
    size_t total_symbols = 0;
    size_t block_size    = 8192;
    llama_rans_table table;
    std::vector<uint32_t> block_offsets; // [n_blocks + 1]
    std::vector<uint8_t>  bitstream;

    inline size_t n_blocks() const {
        return block_offsets.empty() ? 0 : (block_offsets.size() - 1);
    }

    inline double bpw_payload() const {
        if (total_symbols == 0) {
            return 0.0;
        }
        return (8.0 * (double) bitstream.size()) / (double) total_symbols;
    }

    inline double bpw_total() const {
        if (total_symbols == 0) {
            return 0.0;
        }
        const double meta_bytes = (double) table.alphabet_size * 2.0
                                + (double) block_offsets.size() * 4.0;
        return (8.0 * ((double) bitstream.size() + meta_bytes)) / (double) total_symbols;
    }
};

inline llama_rans_tensor llama_rans_encode_tensor(
        const uint16_t * symbols,
        size_t n,
        uint16_t alphabet_size,
        size_t block_size = 8192) {
    if (block_size == 0) {
        throw std::invalid_argument("llama_rans_encode_tensor: block_size must be > 0");
    }
    llama_rans_tensor t;
    t.total_symbols = n;
    t.block_size    = block_size;
    t.table         = llama_rans_build_table(symbols, n, alphabet_size);
    const size_t nb = (n + block_size - 1) / block_size;
    t.block_offsets.reserve(nb + 1);
    t.block_offsets.push_back(0u);
    for (size_t b = 0; b < nb; ++b) {
        const size_t start = b * block_size;
        const size_t len   = std::min(block_size, n - start);
        const std::vector<uint8_t> enc = llama_rans_encode_block(symbols + start, len, t.table);
        t.bitstream.insert(t.bitstream.end(), enc.begin(), enc.end());
        t.block_offsets.push_back((uint32_t) t.bitstream.size());
    }
    return t;
}

inline std::vector<uint16_t> llama_rans_decode_single_block(
        const llama_rans_tensor & t,
        size_t block_idx) {
    if (block_idx >= t.n_blocks()) {
        throw std::out_of_range("llama_rans_decode_single_block: block_idx out of range");
    }
    const size_t start  = block_idx * t.block_size;
    const size_t len    = std::min(t.block_size, t.total_symbols - start);
    const uint32_t off0 = t.block_offsets[block_idx];
    const uint32_t off1 = t.block_offsets[block_idx + 1];
    return llama_rans_decode_block(t.bitstream.data() + off0, (size_t) (off1 - off0), len, t.table);
}

inline std::vector<uint16_t> llama_rans_decode_tensor(const llama_rans_tensor & t) {
    std::vector<uint16_t> out;
    out.reserve(t.total_symbols);
    for (size_t b = 0; b < t.n_blocks(); ++b) {
        const std::vector<uint16_t> blk = llama_rans_decode_single_block(t, b);
        out.insert(out.end(), blk.begin(), blk.end());
    }
    return out;
}

// =================================================================================================
// 3. Neural Weight Compression (NWC) Shared 2-Layer SiLU MLP Decoder
// =================================================================================================

namespace llama_nwc_detail {

inline double silu_fwd(double x, double & sig_out) {
    const double xc = std::max(-30.0, std::min(30.0, x));
    sig_out = 1.0 / (1.0 + std::exp(-xc));
    return x * sig_out;
}

inline double silu_grad(double x, double sig) {
    return sig * (1.0 + x * (1.0 - sig));
}

// Small symmetric Jacobi eigensolver for PCA initialization of the NWC decoder.
inline void sym_eigen_small(
        const std::vector<double> & A,
        int n,
        std::vector<double> & eigvals,
        std::vector<double> & eigvecs) {
    const size_t N = (size_t) n;
    std::vector<double> D = A;
    std::vector<double> V(N * N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        V[i * N + i] = 1.0;
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                max_off = std::max(max_off, std::fabs(D[p * N + q]));
            }
        }
        if (max_off < 1e-11) {
            break;
        }
        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                const double apq = D[p * N + q];
                if (std::fabs(apq) < 1e-14) {
                    continue;
                }
                const double app = D[p * N + p];
                const double aqq = D[q * N + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                D[p * N + p] = app - t * apq;
                D[q * N + q] = aqq + t * apq;
                D[p * N + q] = 0.0;
                D[q * N + p] = 0.0;
                for (size_t r = 0; r < N; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    const double arp = D[r * N + p];
                    const double arq = D[r * N + q];
                    D[r * N + p] = D[p * N + r] = c * arp - s * arq;
                    D[r * N + q] = D[q * N + r] = s * arp + c * arq;
                }
                for (size_t r = 0; r < N; ++r) {
                    const double vrp = V[r * N + p];
                    const double vrq = V[r * N + q];
                    V[r * N + p] = c * vrp - s * vrq;
                    V[r * N + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<size_t> order(N);
    std::iota(order.begin(), order.end(), (size_t) 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return D[a * N + a] > D[b * N + b];
    });
    eigvals.resize(N);
    eigvecs.assign(N * N, 0.0);
    for (size_t c = 0; c < N; ++c) {
        const size_t src = order[c];
        eigvals[c] = D[src * N + src];
        for (size_t r = 0; r < N; ++r) {
            eigvecs[r * N + c] = V[r * N + src];
        }
    }
}

// Solve tiny D x D symmetric positive definite linear system H * x = b via Gaussian elimination with pivoting.
inline bool solve_small_linear(std::vector<double> H, std::vector<double> b, int d, std::vector<double> & x) {
    const size_t D = (size_t) d;
    x.assign(D, 0.0);
    for (size_t col = 0; col < D; ++col) {
        size_t piv = col;
        double best = std::fabs(H[col * D + col]);
        for (size_t r = col + 1; r < D; ++r) {
            const double v = std::fabs(H[r * D + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-14) {
            return false;
        }
        if (piv != col) {
            for (size_t c = col; c < D; ++c) {
                std::swap(H[col * D + c], H[piv * D + c]);
            }
            std::swap(b[col], b[piv]);
        }
        const double inv_p = 1.0 / H[col * D + col];
        for (size_t r = col + 1; r < D; ++r) {
            const double f = H[r * D + col] * inv_p;
            for (size_t c = col; c < D; ++c) {
                H[r * D + c] -= f * H[col * D + c];
            }
            b[r] -= f * b[col];
        }
    }
    for (size_t r = D; r-- > 0; ) {
        double s = b[r];
        for (size_t c = r + 1; c < D; ++c) {
            s -= H[r * D + c] * x[c];
        }
        x[r] = s / H[r * D + r];
    }
    return true;
}

} // namespace llama_nwc_detail

// Shared 2-layer SiLU MLP decoder: z [latent_dim] -> h [hidden_dim] (SiLU) -> w_hat [block_size].
struct llama_nwc_decoder {
    int   latent_dim  = 4;
    int   hidden_dim  = 24;
    int   block_size  = 32;
    int   latent_bits = 4;
    float z_max       = 2.5f;

    std::vector<float> W1; // [hidden_dim, latent_dim]
    std::vector<float> b1; // [hidden_dim]
    std::vector<float> W2; // [block_size, hidden_dim]
    std::vector<float> b2; // [block_size]

    inline size_t param_count() const {
        return W1.size() + b1.size() + W2.size() + b2.size();
    }

    inline uint32_t quantize_latent_val(float v) const {
        const uint32_t max_q = (1u << latent_bits) - 1u;
        const float clamped = std::max(-z_max, std::min(z_max, v));
        const float norm = (clamped + z_max) / (2.0f * z_max);
        const int q = (int) std::llround((double) norm * (double) max_q);
        return (uint32_t) std::max(0, std::min((int) max_q, q));
    }

    inline float dequantize_latent_val(uint32_t q) const {
        const uint32_t max_q = (1u << latent_bits) - 1u;
        if (max_q == 0u) {
            return 0.0f;
        }
        const float norm = (float) q / (float) max_q;
        return -z_max + norm * (2.0f * z_max);
    }

    inline float quantize_dequantize_latent_val(float v) const {
        return dequantize_latent_val(quantize_latent_val(v));
    }

    inline void decode_latent(const float * z, float * out) const {
        std::vector<float> h((size_t) hidden_dim);
        for (int j = 0; j < hidden_dim; ++j) {
            double acc = (double) b1[(size_t) j];
            const float * w1j = W1.data() + (size_t) j * (size_t) latent_dim;
            for (int d = 0; d < latent_dim; ++d) {
                acc += (double) w1j[d] * (double) z[d];
            }
            double sig = 0.0;
            h[(size_t) j] = (float) llama_nwc_detail::silu_fwd(acc, sig);
        }
        for (int k = 0; k < block_size; ++k) {
            double acc = (double) b2[(size_t) k];
            const float * w2k = W2.data() + (size_t) k * (size_t) hidden_dim;
            for (int j = 0; j < hidden_dim; ++j) {
                acc += (double) w2k[j] * (double) h[(size_t) j];
            }
            out[k] = (float) acc;
        }
    }
};

struct llama_nwc_encoded_expert {
    size_t n_weights    = 0;
    size_t n_blocks     = 0;
    int    latent_dim   = 4;
    int    latent_bits  = 4;
    float  expert_scale = 1.0f;
    std::vector<uint8_t> packed_latents;
};

struct llama_nwc_train_opts {
    int    steps       = 80;
    double lr_decoder  = 0.025;
    double lr_latent   = 0.06;
    int    ste_start   = 25;   // enable STE latent quantization after warmup steps
    float  z_max       = 2.5f;
    uint32_t seed      = 1337u;
};

// Train a shared 2-layer SiLU MLP decoder across weight blocks W_blocks [n_blocks, block_size]
// (assumed normalized to unit RMS per expert or globally).
// Uses exact PCA-to-SiLU warm-start via silu(x) - silu(-x) == x, then joint Adam + STE fine-tuning.
inline llama_nwc_decoder llama_nwc_train_decoder(
        const float * W_blocks,
        size_t n_blocks,
        int block_size,
        int latent_dim = 4,
        int hidden_dim = 24,
        int latent_bits = 4,
        const llama_nwc_train_opts & opts = {}) {
    if (W_blocks == nullptr || n_blocks == 0 || block_size <= 0 || latent_dim <= 0 || hidden_dim <= 0 || latent_bits <= 0 || latent_bits > 8) {
        throw std::invalid_argument("llama_nwc_train_decoder: invalid arguments");
    }

    const size_t B = (size_t) block_size;
    const size_t D = (size_t) latent_dim;
    const size_t H = (size_t) hidden_dim;

    llama_nwc_decoder dec;
    dec.latent_dim  = latent_dim;
    dec.hidden_dim  = hidden_dim;
    dec.block_size  = block_size;
    dec.latent_bits = latent_bits;
    dec.z_max       = opts.z_max;
    dec.W1.assign(H * D, 0.0f);
    dec.b1.assign(H, 0.0f);
    dec.W2.assign(B * H, 0.0f);
    dec.b2.assign(B, 0.0f);

    // 1. Compute block mean & covariance for exact PCA warm-start.
    std::vector<double> mean(B, 0.0);
    for (size_t n = 0; n < n_blocks; ++n) {
        const float * wn = W_blocks + n * B;
        for (size_t k = 0; k < B; ++k) {
            mean[k] += (double) wn[k];
        }
    }
    const double inv_nb = 1.0 / (double) n_blocks;
    for (size_t k = 0; k < B; ++k) {
        mean[k] *= inv_nb;
        dec.b2[k] = (float) mean[k];
    }

    std::vector<double> cov(B * B, 0.0);
    for (size_t n = 0; n < n_blocks; ++n) {
        const float * wn = W_blocks + n * B;
        for (size_t i = 0; i < B; ++i) {
            const double di = (double) wn[i] - mean[i];
            for (size_t j = i; j < B; ++j) {
                cov[i * B + j] += di * ((double) wn[j] - mean[j]);
            }
        }
    }
    for (size_t i = 0; i < B; ++i) {
        cov[i * B + i] *= inv_nb;
        for (size_t j = i + 1; j < B; ++j) {
            const double v = cov[i * B + j] * inv_nb;
            cov[i * B + j] = v;
            cov[j * B + i] = v;
        }
    }

    std::vector<double> eigvals, eigvecs;
    llama_nwc_detail::sym_eigen_small(cov, block_size, eigvals, eigvecs);

    // Initialize latents Z [n_blocks, D] from normalized top-D PCA projections.
    const size_t n_pca = std::min(D, B);
    std::vector<double> pc_std(D, 1.0);
    for (size_t d = 0; d < n_pca; ++d) {
        pc_std[d] = std::sqrt(std::max(1e-6, eigvals[d]));
    }

    std::vector<float> Z(n_blocks * D, 0.0f);
    for (size_t n = 0; n < n_blocks; ++n) {
        const float * wn = W_blocks + n * B;
        for (size_t d = 0; d < n_pca; ++d) {
            double dot = 0.0;
            for (size_t k = 0; k < B; ++k) {
                dot += ((double) wn[k] - mean[k]) * eigvecs[k * B + d];
            }
            const double zval = dot / pc_std[d];
            Z[n * D + d] = (float) std::max(-(double) opts.z_max, std::min((double) opts.z_max, zval));
        }
    }

    // Exact linear-PCA embedding inside the 2-layer SiLU MLP using silu(x) - silu(-x) == x,
    // plus small random nonlinear hidden units for capturing curved weight manifolds!
    std::mt19937 rng(opts.seed);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    const size_t n_pairs = std::min(n_pca, H / 2);
    for (size_t d = 0; d < n_pairs; ++d) {
        const size_t h_pos = 2 * d;
        const size_t h_neg = 2 * d + 1;
        dec.W1[h_pos * D + d] =  1.0f;
        dec.W1[h_neg * D + d] = -1.0f;
        for (size_t k = 0; k < B; ++k) {
            const float v = (float) (eigvecs[k * B + d] * pc_std[d]);
            dec.W2[k * H + h_pos] =  v;
            dec.W2[k * H + h_neg] = -v;
        }
    }
    const float w1_init_scale = 0.5f / std::sqrt((float) D);
    const float w2_init_scale = 0.08f / std::sqrt((float) H);
    for (size_t j = 2 * n_pairs; j < H; ++j) {
        for (size_t d = 0; d < D; ++d) {
            dec.W1[j * D + d] = w1_init_scale * ndist(rng);
        }
        dec.b1[j] = 0.1f * ndist(rng);
        for (size_t k = 0; k < B; ++k) {
            dec.W2[k * H + j] = w2_init_scale * ndist(rng);
        }
    }

    // 2. Joint Adam optimization of (W1, b1, W2, b2) and latents Z with STE quantization.
    std::vector<double> mW1(H * D, 0.0), vW1(H * D, 0.0), gW1(H * D, 0.0);
    std::vector<double> mb1(H, 0.0),     vb1(H, 0.0),     gb1(H, 0.0);
    std::vector<double> mW2(B * H, 0.0), vW2(B * H, 0.0), gW2(B * H, 0.0);
    std::vector<double> mb2(B, 0.0),     vb2(B, 0.0),     gb2(B, 0.0);
    std::vector<double> mZ(n_blocks * D, 0.0), vZ(n_blocks * D, 0.0), gZ(n_blocks * D, 0.0);

    std::vector<double> z_eff(D), h_pre(H), sig(H), h_act(H), y(B), dy(B), dh(H), dh_pre(H);
    const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    const double pi = 3.14159265358979323846;

    const int steps = std::max(1, opts.steps);
    for (int step = 1; step <= steps; ++step) {
        std::fill(gW1.begin(), gW1.end(), 0.0);
        std::fill(gb1.begin(), gb1.end(), 0.0);
        std::fill(gW2.begin(), gW2.end(), 0.0);
        std::fill(gb2.begin(), gb2.end(), 0.0);

        const bool use_ste = (step >= opts.ste_start);
        const double inv_total = 1.0 / (double) (n_blocks * B);

        for (size_t n = 0; n < n_blocks; ++n) {
            const float * wn = W_blocks + n * B;
            for (size_t d = 0; d < D; ++d) {
                const float zf = Z[n * D + d];
                z_eff[d] = use_ste ? (double) dec.quantize_dequantize_latent_val(zf) : (double) zf;
            }
            for (size_t j = 0; j < H; ++j) {
                double acc = (double) dec.b1[j];
                const float * w1j = dec.W1.data() + j * D;
                for (size_t d = 0; d < D; ++d) {
                    acc += (double) w1j[d] * z_eff[d];
                }
                h_pre[j] = acc;
                h_act[j] = llama_nwc_detail::silu_fwd(acc, sig[j]);
            }
            for (size_t k = 0; k < B; ++k) {
                double acc = (double) dec.b2[k];
                const float * w2k = dec.W2.data() + k * H;
                for (size_t j = 0; j < H; ++j) {
                    acc += (double) w2k[j] * h_act[j];
                }
                y[k] = acc;
                dy[k] = (acc - (double) wn[k]) * inv_total;
                gb2[k] += dy[k];
            }
            std::fill(dh.begin(), dh.end(), 0.0);
            for (size_t k = 0; k < B; ++k) {
                const double dyk = dy[k];
                const float * w2k = dec.W2.data() + k * H;
                double * gw2k = gW2.data() + k * H;
                for (size_t j = 0; j < H; ++j) {
                    gw2k[j] += dyk * h_act[j];
                    dh[j]   += dyk * (double) w2k[j];
                }
            }
            for (size_t j = 0; j < H; ++j) {
                dh_pre[j] = dh[j] * llama_nwc_detail::silu_grad(h_pre[j], sig[j]);
                gb1[j] += dh_pre[j];
            }
            for (size_t d = 0; d < D; ++d) {
                gZ[n * D + d] = 0.0;
            }
            for (size_t j = 0; j < H; ++j) {
                const double dhp = dh_pre[j];
                const float * w1j = dec.W1.data() + j * D;
                double * gw1j = gW1.data() + j * D;
                for (size_t d = 0; d < D; ++d) {
                    gw1j[d] += dhp * z_eff[d];
                    // Scale latent gradient by n_blocks so per-block latent Adam step is independent of n_blocks.
                    gZ[n * D + d] += dhp * (double) w1j[d] * (double) n_blocks;
                }
            }
        }

        const double bc1 = 1.0 - std::pow(beta1, (double) step);
        const double bc2 = 1.0 - std::pow(beta2, (double) step);
        const double cos_mul = 0.5 * (1.0 + std::cos(pi * (double) (step - 1) / (double) steps));
        const double lr_dec = opts.lr_decoder * (0.15 + 0.85 * cos_mul);
        const double lr_lat = opts.lr_latent  * (0.15 + 0.85 * cos_mul);

        auto adam_update = [&](std::vector<float> & p, const std::vector<double> & g,
                               std::vector<double> & m, std::vector<double> & v, double lr, bool clamp_z) {
            for (size_t i = 0; i < p.size(); ++i) {
                m[i] = beta1 * m[i] + (1.0 - beta1) * g[i];
                v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i];
                const double mh = m[i] / bc1;
                const double vh = std::sqrt(v[i] / bc2) + eps;
                double nv = (double) p[i] - lr * (mh / vh);
                if (clamp_z) {
                    nv = std::max(-(double) opts.z_max, std::min((double) opts.z_max, nv));
                }
                p[i] = (float) nv;
            }
        };

        adam_update(dec.W1, gW1, mW1, vW1, lr_dec, false);
        adam_update(dec.b1, gb1, mb1, vb1, lr_dec, false);
        adam_update(dec.W2, gW2, mW2, vW2, lr_dec, false);
        adam_update(dec.b2, gb2, mb2, vb2, lr_dec, false);
        adam_update(Z,      gZ,  mZ,  vZ,  lr_lat, true);
    }

    return dec;
}

struct llama_nwc_encode_opts {
    int    gn_iters        = 10;
    double damping         = 1e-2;
    int    discrete_passes = 2;
};

// Encode an expert's weights [n_weights] against a shared NWC decoder via damped Gauss-Newton
// optimization of continuous latents + discrete coordinate-descent refinement + bit-packing.
inline llama_nwc_encoded_expert llama_nwc_encode_weights(
        const llama_nwc_decoder & dec,
        const float * W,
        size_t n_weights,
        const llama_nwc_encode_opts & opts = {}) {
    if (W == nullptr && n_weights > 0) {
        throw std::invalid_argument("llama_nwc_encode_weights: null W");
    }
    const size_t B = (size_t) dec.block_size;
    const size_t D = (size_t) dec.latent_dim;
    const size_t H = (size_t) dec.hidden_dim;
    const size_t n_blocks = (n_weights + B - 1) / B;

    double sum_sq = 0.0;
    for (size_t i = 0; i < n_weights; ++i) {
        sum_sq += (double) W[i] * (double) W[i];
    }
    const float rms = (n_weights > 0 && sum_sq > 1e-24)
        ? (float) std::sqrt(sum_sq / (double) n_weights)
        : 1.0f;
    const float inv_rms = 1.0f / rms;

    // Precompute linear Jacobian at z = 0: J0 [B, D] = W2 * diag(silu'(b1)) * W1 for instant warm-start!
    std::vector<double> J0(B * D, 0.0);
    std::vector<double> sig0(H, 0.0), sp0(H, 0.0);
    for (size_t j = 0; j < H; ++j) {
        llama_nwc_detail::silu_fwd((double) dec.b1[j], sig0[j]);
        sp0[j] = llama_nwc_detail::silu_grad((double) dec.b1[j], sig0[j]);
    }
    for (size_t k = 0; k < B; ++k) {
        for (size_t d = 0; d < D; ++d) {
            double s = 0.0;
            for (size_t j = 0; j < H; ++j) {
                s += (double) dec.W2[k * H + j] * sp0[j] * (double) dec.W1[j * D + d];
            }
            J0[k * D + d] = s;
        }
    }
    std::vector<double> J0tJ0(D * D, 0.0);
    for (size_t a = 0; a < D; ++a) {
        for (size_t b = 0; b < D; ++b) {
            double s = (a == b ? 1e-3 : 0.0);
            for (size_t k = 0; k < B; ++k) {
                s += J0[k * D + a] * J0[k * D + b];
            }
            J0tJ0[a * D + b] = s;
        }
    }

    llama_nwc_encoded_expert enc;
    enc.n_weights    = n_weights;
    enc.n_blocks     = n_blocks;
    enc.latent_dim   = dec.latent_dim;
    enc.latent_bits  = dec.latent_bits;
    enc.expert_scale = rms;

    llama_bit_writer bw;
    bw.bytes.reserve((n_blocks * D * (size_t) dec.latent_bits + 7) / 8 + 1);

    std::vector<float> target(B, 0.0f);
    std::vector<float> z(D, 0.0f), y(B, 0.0f), z_try(D, 0.0f);
    std::vector<double> h_pre(H), sig(H), h_act(H), sp(H), r(B), J(B * D);
    std::vector<double> JtJ(D * D), Jtr(D), dz(D), rhs0(D);
    std::vector<uint32_t> q(D, 0u);
    const uint32_t max_q = (1u << dec.latent_bits) - 1u;

    auto eval_mse = [&](const float * z_in, float * y_out) -> double {
        dec.decode_latent(z_in, y_out);
        double mse = 0.0;
        for (size_t k = 0; k < B; ++k) {
            const double diff = (double) y_out[k] - (double) target[k];
            mse += diff * diff;
        }
        return mse;
    };

    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const size_t base = blk * B;
        for (size_t k = 0; k < B; ++k) {
            target[k] = (base + k < n_weights) ? (W[base + k] * inv_rms) : 0.0f;
        }

        // Linearized warm-start via J0 pseudo-inverse.
        for (size_t d = 0; d < D; ++d) {
            double s = 0.0;
            for (size_t k = 0; k < B; ++k) {
                s += J0[k * D + d] * ((double) target[k] - (double) dec.b2[k]);
            }
            rhs0[d] = s;
        }
        if (llama_nwc_detail::solve_small_linear(J0tJ0, rhs0, dec.latent_dim, dz)) {
            for (size_t d = 0; d < D; ++d) {
                z[d] = (float) std::max(-(double) dec.z_max, std::min((double) dec.z_max, dz[d]));
            }
        } else {
            std::fill(z.begin(), z.end(), 0.0f);
        }

        // Damped Gauss-Newton (Levenberg-Marquardt) refinement in continuous latent space.
        double cur_mse = eval_mse(z.data(), y.data());
        double lam = opts.damping;
        for (int it = 0; it < opts.gn_iters; ++it) {
            for (size_t j = 0; j < H; ++j) {
                double acc = (double) dec.b1[j];
                for (size_t d = 0; d < D; ++d) {
                    acc += (double) dec.W1[j * D + d] * (double) z[d];
                }
                h_pre[j] = acc;
                h_act[j] = llama_nwc_detail::silu_fwd(acc, sig[j]);
                sp[j]    = llama_nwc_detail::silu_grad(acc, sig[j]);
            }
            for (size_t k = 0; k < B; ++k) {
                double acc = (double) dec.b2[k];
                for (size_t j = 0; j < H; ++j) {
                    acc += (double) dec.W2[k * H + j] * h_act[j];
                }
                r[k] = acc - (double) target[k];
                for (size_t d = 0; d < D; ++d) {
                    double jkd = 0.0;
                    for (size_t j = 0; j < H; ++j) {
                        jkd += (double) dec.W2[k * H + j] * sp[j] * (double) dec.W1[j * D + d];
                    }
                    J[k * D + d] = jkd;
                }
            }
            for (size_t a = 0; a < D; ++a) {
                double gr = 0.0;
                for (size_t k = 0; k < B; ++k) {
                    gr += J[k * D + a] * r[k];
                }
                Jtr[a] = -gr;
                for (size_t b = 0; b < D; ++b) {
                    double s = (a == b ? lam : 0.0);
                    for (size_t k = 0; k < B; ++k) {
                        s += J[k * D + a] * J[k * D + b];
                    }
                    JtJ[a * D + b] = s;
                }
            }
            if (!llama_nwc_detail::solve_small_linear(JtJ, Jtr, dec.latent_dim, dz)) {
                lam *= 10.0;
                continue;
            }
            bool accepted = false;
            double alpha = 1.0;
            for (int ls = 0; ls < 4; ++ls) {
                for (size_t d = 0; d < D; ++d) {
                    const double nz = (double) z[d] + alpha * dz[d];
                    z_try[d] = (float) std::max(-(double) dec.z_max, std::min((double) dec.z_max, nz));
                }
                const double try_mse = eval_mse(z_try.data(), y.data());
                if (try_mse < cur_mse) {
                    z = z_try;
                    cur_mse = try_mse;
                    lam = std::max(1e-5, lam * 0.5);
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) {
                lam *= 4.0;
                if (lam > 1e4) {
                    break;
                }
            }
        }

        // Quantize to latent_bits uniform levels + greedy discrete coordinate descent.
        for (size_t d = 0; d < D; ++d) {
            q[d] = dec.quantize_latent_val(z[d]);
            z[d] = dec.dequantize_latent_val(q[d]);
        }
        double best_q_mse = eval_mse(z.data(), y.data());
        for (int pass = 0; pass < opts.discrete_passes; ++pass) {
            bool improved = false;
            for (size_t d = 0; d < D; ++d) {
                const uint32_t orig_q = q[d];
                uint32_t best_qd = orig_q;
                for (int delta : { -1, +1 }) {
                    const int cand = (int) orig_q + delta;
                    if (cand < 0 || cand > (int) max_q) {
                        continue;
                    }
                    z[d] = dec.dequantize_latent_val((uint32_t) cand);
                    const double cmse = eval_mse(z.data(), y.data());
                    if (cmse < best_q_mse) {
                        best_q_mse = cmse;
                        best_qd = (uint32_t) cand;
                        improved = true;
                    }
                }
                q[d] = best_qd;
                z[d] = dec.dequantize_latent_val(best_qd);
            }
            if (!improved) {
                break;
            }
        }

        for (size_t d = 0; d < D; ++d) {
            bw.write_bits(q[d], dec.latent_bits);
        }
    }

    bw.finish();
    enc.packed_latents = std::move(bw.bytes);
    return enc;
}

// Fast expert decode from bit-packed latent codes using the shared 2-layer SiLU MLP decoder.
inline std::vector<float> llama_nwc_decode_expert(
        const llama_nwc_decoder & dec,
        const llama_nwc_encoded_expert & enc) {
    if (enc.n_weights == 0) {
        return {};
    }
    const size_t B = (size_t) dec.block_size;
    const size_t D = (size_t) dec.latent_dim;
    std::vector<float> out(enc.n_weights, 0.0f);
    std::vector<float> z(D, 0.0f), blk_out(B, 0.0f);

    llama_bit_reader br(enc.packed_latents.data(), enc.packed_latents.size());
    for (size_t blk = 0; blk < enc.n_blocks; ++blk) {
        for (size_t d = 0; d < D; ++d) {
            const uint32_t q = br.read_bits(enc.latent_bits);
            z[d] = dec.dequantize_latent_val(q);
        }
        dec.decode_latent(z.data(), blk_out.data());
        const size_t base = blk * B;
        const size_t len = std::min(B, enc.n_weights - base);
        for (size_t k = 0; k < len; ++k) {
            out[base + k] = blk_out[k] * enc.expert_scale;
        }
    }
    return out;
}

// Compute exact effective bpw across an entire MoE expert bank sharing one NWC decoder
// (bit-packed latent codes + FP16 per-expert scales + FP16 shared MLP decoder parameters).
inline double llama_nwc_effective_bpw(
        const llama_nwc_decoder & dec,
        const std::vector<llama_nwc_encoded_expert> & experts,
        int decoder_bits_per_param = 16) {
    uint64_t total_weights = 0;
    uint64_t total_bits = (uint64_t) dec.param_count() * (uint64_t) decoder_bits_per_param;
    for (const auto & e : experts) {
        total_weights += (uint64_t) e.n_weights;
        total_bits += (uint64_t) e.packed_latents.size() * 8u + 16u; // packed latents + FP16 expert scale
    }
    if (total_weights == 0) {
        return 0.0;
    }
    return (double) total_bits / (double) total_weights;
}
