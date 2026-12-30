#include "llama-hkv-l4.h"

#include "llama-impl.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

#if defined(__linux__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kHotStateMagicV1Legacy = LLAMA_HOT_STATE_MAGIC_HKL4_V1; // "HKL4"
constexpr uint32_t kHotStateMagicSlhs     = LLAMA_HOT_STATE_MAGIC_SLHS;    // "SLHS"
constexpr uint32_t kHotStateVersionV1     = LLAMA_HOT_STATE_VERSION_V1;
constexpr uint32_t kHotStateVersionV2     = LLAMA_HOT_STATE_VERSION_V2;

size_t align_up(size_t n, size_t align) {
    if (align == 0) return n;
    return (n + align - 1u) & ~(align - 1u);
}

void * alloc_aligned(size_t align, size_t size) {
    const size_t sz = std::max(align, align_up(size, align));
#if defined(__linux__) || defined(__APPLE__)
    void * ptr = nullptr;
    if (::posix_memalign(&ptr, align, sz) != 0) {
        return nullptr;
    }
    return ptr;
#else
    return std::malloc(sz);
#endif
}

struct aligned_buffer {
    uint8_t * ptr = nullptr;
    size_t    cap = 0;

    aligned_buffer(size_t align, size_t size) {
        cap = std::max(align, align_up(size, align));
        ptr = static_cast<uint8_t *>(alloc_aligned(align, cap));
    }
    ~aligned_buffer() {
        std::free(ptr);
    }
    aligned_buffer(const aligned_buffer &) = delete;
    aligned_buffer & operator=(const aligned_buffer &) = delete;
};

template <typename T>
void append_pod(std::vector<uint8_t> & buf, const T & v) {
    const auto * p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t * buf, size_t len, size_t & off, T & out) {
    if (off > len || sizeof(T) > len - off) {
        return false;
    }
    std::memcpy(&out, buf + off, sizeof(T));
    off += sizeof(T);
    return true;
}

bool pread_all(int fd, void * dst, size_t nbytes, uint64_t offset) {
#if defined(__linux__) || defined(__APPLE__)
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) {
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
#else
    (void) fd; (void) dst; (void) nbytes; (void) offset;
    return false;
#endif
}

bool pwrite_all(int fd, const void * src, size_t nbytes, uint64_t offset) {
#if defined(__linux__) || defined(__APPLE__)
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
#else
    (void) fd; (void) src; (void) nbytes; (void) offset;
    return false;
#endif
}

} // namespace

//
// Direct-syscall Linux io_uring batched I/O helper (zero liburing link dependency;
// cleanly falls back to pread/pwrite when unavailable or blocked by seccomp).
//

struct llama_hkv_l4_store::io_uring_ctx {
    struct op_desc {
        uint8_t * buf    = nullptr;
        size_t    len    = 0;
        uint64_t  offset = 0;
    };

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    int       ring_fd      = -1;
    void *    sq_ptr       = MAP_FAILED;
    size_t    sq_ring_sz   = 0;
    void *    cq_ptr       = MAP_FAILED;
    size_t    cq_ring_sz   = 0;
    bool      single_mmap  = false;
    struct io_uring_sqe * sqes    = nullptr;
    size_t                sqes_sz = 0;

    uint32_t * sq_head      = nullptr;
    uint32_t * sq_tail      = nullptr;
    uint32_t * sq_ring_mask = nullptr;
    uint32_t * sq_array     = nullptr;
    uint32_t   sq_entries   = 0;

    uint32_t * cq_head      = nullptr;
    uint32_t * cq_tail      = nullptr;
    uint32_t * cq_ring_mask = nullptr;
    struct io_uring_cqe * cqes = nullptr;
    bool       poisoned     = false;

    ~io_uring_ctx() {
        close_ring();
    }

    void close_ring() {
        if (sqes && sqes != MAP_FAILED) {
            ::munmap(sqes, sqes_sz);
            sqes = nullptr;
        }
        if (!single_mmap && cq_ptr != MAP_FAILED) {
            ::munmap(cq_ptr, cq_ring_sz);
            cq_ptr = MAP_FAILED;
        }
        if (sq_ptr != MAP_FAILED) {
            ::munmap(sq_ptr, sq_ring_sz);
            sq_ptr = MAP_FAILED;
            if (single_mmap) cq_ptr = MAP_FAILED;
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
            ring_fd = -1;
        }
    }

    bool init(uint32_t entries = 64) {
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        const long fd = ::syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) {
            return false;
        }
        ring_fd = static_cast<int>(fd);

        sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap) {
            const size_t max_sz = std::max(sq_ring_sz, cq_ring_sz);
            sq_ring_sz = max_sz;
            cq_ring_sz = max_sz;
        }

        sq_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            close_ring();
            return false;
        }
        if (single_mmap) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                close_ring();
                return false;
            }
        }

        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        void * sqe_map = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            close_ring();
            return false;
        }
        sqes = static_cast<struct io_uring_sqe *>(sqe_map);

        auto * sq_base = static_cast<uint8_t *>(sq_ptr);
        auto * cq_base = static_cast<uint8_t *>(cq_ptr);
        sq_head      = reinterpret_cast<uint32_t *>(sq_base + p.sq_off.head);
        sq_tail      = reinterpret_cast<uint32_t *>(sq_base + p.sq_off.tail);
        sq_ring_mask = reinterpret_cast<uint32_t *>(sq_base + p.sq_off.ring_mask);
        sq_array     = reinterpret_cast<uint32_t *>(sq_base + p.sq_off.array);
        sq_entries   = p.sq_entries;

        cq_head      = reinterpret_cast<uint32_t *>(cq_base + p.cq_off.head);
        cq_tail      = reinterpret_cast<uint32_t *>(cq_base + p.cq_off.tail);
        cq_ring_mask = reinterpret_cast<uint32_t *>(cq_base + p.cq_off.ring_mask);
        cqes         = reinterpret_cast<struct io_uring_cqe *>(cq_base + p.cq_off.cqes);
        return true;
    }

    // Drain all remaining in-flight CQEs (`reaped < submitted_total`) before returning on error
    // so kernel async DMA NEVER touches caller-owned buffers after return!
    void drain_inflight_cqes(size_t submitted_total, size_t & reaped) {
        if (ring_fd < 0 || !cq_head || !cq_tail || !cq_ring_mask || !cqes) {
            return;
        }
        auto reap_available = [&]() {
            uint32_t head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            const uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (head != ctail && reaped < submitted_total) {
                ++head;
                ++reaped;
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        };

        reap_available();
        while (reaped < submitted_total) {
            const uint32_t remaining = static_cast<uint32_t>(submitted_total - reaped);
            long dr = 0;
            do {
                dr = ::syscall(__NR_io_uring_enter, ring_fd, 0u, remaining, IORING_ENTER_GETEVENTS, nullptr, 0);
            } while (dr < 0 && errno == EINTR);
            reap_available();
            if (dr < 0) {
                break;
            }
        }
    }

    bool submit_batch(int fd, bool is_write, const std::vector<op_desc> & ops, uint64_t & out_batches, uint64_t & out_ops) {
        if (poisoned || ring_fd < 0 || fd < 0 || ops.empty()) {
            return false;
        }
        // Validate ALL ops up front before modifying sqes or sq_tail
        for (const auto & op : ops) {
            if (!op.buf || op.len == 0 || op.len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                return false;
            }
        }

        const uint32_t smask = *sq_ring_mask;
        const uint32_t cmask = *cq_ring_mask;
        const size_t   chunk_max = std::max<size_t>(1u, static_cast<size_t>(sq_entries));

        size_t pos = 0;
        while (pos < ops.size()) {
            const size_t count = std::min(chunk_max, ops.size() - pos);
            uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);

            for (size_t i = 0; i < count; ++i) {
                const auto & op = ops[pos + i];
                const uint32_t slot = tail & smask;
                struct io_uring_sqe & sqe = sqes[slot];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = is_write ? IORING_OP_WRITE : IORING_OP_READ;
                sqe.fd        = fd;
                sqe.off       = op.offset;
                sqe.addr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(op.buf));
                sqe.len       = static_cast<uint32_t>(op.len);
                sqe.user_data = static_cast<uint64_t>(pos + i);
                sq_array[slot] = slot;
                ++tail;
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

            // Submit and wait for all `count` completions in this batch, tracking `submitted_total`
            size_t   submitted_total = 0;
            size_t   reaped          = 0;
            uint32_t to_submit       = static_cast<uint32_t>(count);
            bool     batch_ok        = true;

            while (reaped < count) {
                const uint32_t min_complete = (to_submit > 0)
                        ? static_cast<uint32_t>(count - reaped)
                        : static_cast<uint32_t>(submitted_total > reaped ? (submitted_total - reaped) : 0u);
                long r = 0;
                do {
                    r = ::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, IORING_ENTER_GETEVENTS, nullptr, 0);
                } while (r < 0 && errno == EINTR);
                if (r < 0) {
                    // MUST drain any already-submitted in-flight CQEs before returning so kernel DMA
                    // never touches caller buffers after return, then poison & close the ring!
                    drain_inflight_cqes(submitted_total, reaped);
                    poisoned = true;
                    close_ring();
                    return false;
                }
                const uint32_t just_submitted = static_cast<uint32_t>(std::min<long>(r, static_cast<long>(to_submit)));
                submitted_total += static_cast<size_t>(just_submitted);
                to_submit       -= just_submitted;

                const size_t reaped_before = reaped;
                uint32_t head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
                const uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (head != ctail && reaped < count) {
                    const struct io_uring_cqe & cqe = cqes[head & cmask];
                    const size_t op_idx = static_cast<size_t>(cqe.user_data);
                    if (op_idx < ops.size()) {
                        const auto & op = ops[op_idx];
                        if (cqe.res < 0) {
                            // Clean fallback for individual op on e.g. O_DIRECT / EAGAIN quirk
                            const bool fb_ok = is_write
                                    ? pwrite_all(fd, op.buf, op.len, op.offset)
                                    : pread_all(fd, op.buf, op.len, op.offset);
                            if (!fb_ok) batch_ok = false;
                        } else if (static_cast<size_t>(cqe.res) < op.len) {
                            // Complete remaining tail bytes cleanly
                            const size_t done = static_cast<size_t>(cqe.res);
                            const bool fb_ok = is_write
                                    ? pwrite_all(fd, op.buf + done, op.len - done, op.offset + done)
                                    : pread_all(fd, op.buf + done, op.len - done, op.offset + done);
                            if (!fb_ok) batch_ok = false;
                        }
                    }
                    ++head;
                    ++reaped;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);

                // Guard against stalled partial-submit ring state: drain & poison if zero progress
                if (just_submitted == 0 && reaped == reaped_before) {
                    drain_inflight_cqes(submitted_total, reaped);
                    poisoned = true;
                    close_ring();
                    return false;
                }
            }

            if (!batch_ok) {
                return false;
            }
            ++out_batches;
            out_ops += static_cast<uint64_t>(count);
            pos += count;
        }
        return true;
    }
#else
    bool poisoned = false;
    bool init(uint32_t = 64) { return false; }
    bool submit_batch(int, bool, const std::vector<op_desc> &, uint64_t &, uint64_t &) { return false; }
#endif
};

//
// Level-2 DC-Box Super-Box
//

float llama_hkv_l4_dc_box::upper_bound_score(const float * q) const noexcept {
    float acc = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
        const float qd = q[d];
        const float a  = qd * k_min[d];
        const float b  = qd * k_max[d];
        acc += (a > b) ? a : b;
    }
    return acc;
}

//
// Q8_0 page codec (32 floats -> 4-byte float scale + 32 int8 = 36 bytes / block)
//

void llama_hkv_l4_store::encode_q8_0(const float * src, size_t n_floats, std::vector<uint8_t> & out) {
    constexpr size_t kBlk = 32;
    const size_t n_blk = (n_floats + kBlk - 1u) / kBlk;
    out.resize(n_blk * (sizeof(float) + kBlk));
    uint8_t * dst = out.data();

    for (size_t b = 0; b < n_blk; ++b) {
        const size_t start = b * kBlk;
        const size_t end   = std::min(start + kBlk, n_floats);
        float amax = 0.0f;
        for (size_t i = start; i < end; ++i) {
            const float av = std::fabs(src[i]);
            if (av > amax) amax = av;
        }
        const float d     = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

        std::memcpy(dst, &d, sizeof(float));
        dst += sizeof(float);

        for (size_t i = 0; i < kBlk; ++i) {
            if (start + i < end) {
                const int v = static_cast<int>(std::lrintf(src[start + i] * inv_d));
                const int clamped = std::max(-127, std::min(127, v));
                dst[i] = static_cast<uint8_t>(static_cast<int8_t>(clamped));
            } else {
                dst[i] = 0;
            }
        }
        dst += kBlk;
    }
}

void llama_hkv_l4_store::decode_q8_0(const uint8_t * src, size_t src_bytes, float * dst, size_t n_floats) {
    constexpr size_t kBlk      = 32;
    constexpr size_t kBlkBytes = sizeof(float) + kBlk;
    const size_t n_blk = std::min((n_floats + kBlk - 1u) / kBlk, src_bytes / kBlkBytes);

    for (size_t b = 0; b < n_blk; ++b) {
        const uint8_t * bp = src + b * kBlkBytes;
        float d = 0.0f;
        std::memcpy(&d, bp, sizeof(float));
        const int8_t * qs = reinterpret_cast<const int8_t *>(bp + sizeof(float));

        const size_t start = b * kBlk;
        const size_t end   = std::min(start + kBlk, n_floats);
        for (size_t i = start; i < end; ++i) {
            dst[i] = static_cast<float>(qs[i - start]) * d;
        }
    }
}

//
// llama_hkv_l4_store
//

llama_hkv_l4_store::llama_hkv_l4_store(const llama_hkv_l4_config & cfg)
    : cfg_(cfg) {
    if (cfg_.page_align_bytes < 512 || (cfg_.page_align_bytes & (cfg_.page_align_bytes - 1u)) != 0) {
        cfg_.page_align_bytes = 4096;
    }
    if (cfg_.super_box_fanout == 0) {
        cfg_.super_box_fanout = 16;
    }
    if (cfg_.coalesce_extent_bytes < cfg_.page_align_bytes) {
        cfg_.coalesce_extent_bytes = 256U << 10;
    }
    init_l4_backing_locked();
}

llama_hkv_l4_store::~llama_hkv_l4_store() {
    io_uring_.reset();
#if defined(__linux__) || defined(__APPLE__)
    if (l4_fd_ >= 0) {
        ::close(l4_fd_);
        l4_fd_ = -1;
    }
#endif
}

void llama_hkv_l4_store::init_l4_backing_locked() {
    if (cfg_.l4_dir.empty()) {
        return;
    }
    std::error_code ec;
    fs::create_directories(cfg_.l4_dir, ec);
    if (ec) {
        LLAMA_LOG_WARN("hkv-l4: cannot create l4_dir '%s': %s\n", cfg_.l4_dir.c_str(), ec.message().c_str());
        return;
    }

    auto try_init_io_uring = [&]() {
        bool use_io_uring = cfg_.prefer_io_uring;
        if (const char * env = std::getenv("LLAMA_HKV_L4_IO_URING")) {
            if (env[0] != '\0') {
                std::string val;
                for (const char * p = env; *p; ++p) {
                    val.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
                }
                if (val == "0" || val == "false" || val == "off" || val == "no") {
                    use_io_uring = false;
                } else if (val == "1" || val == "true" || val == "on" || val == "yes") {
                    use_io_uring = true;
                }
            }
        }
        if (!use_io_uring) {
            io_uring_active_ = false;
            return;
        }
        auto ring = std::make_unique<io_uring_ctx>();
        if (ring->init(64)) {
            io_uring_        = std::move(ring);
            io_uring_active_ = true;
        } else {
            io_uring_active_ = false;
        }
    };

#if defined(__linux__) || defined(__APPLE__)
    const std::string slab_path = (fs::path(cfg_.l4_dir) / "pages_l4.slab").string();
    int flags = O_RDWR | O_CREAT | O_TRUNC;
#if defined(__linux__) && defined(O_DIRECT)
    if (cfg_.prefer_o_direct) {
        int fd = ::open(slab_path.c_str(), flags | O_DIRECT, 0600);
        if (fd >= 0) {
            // Verify one aligned write actually succeeds on this filesystem
            aligned_buffer probe(cfg_.page_align_bytes, cfg_.page_align_bytes);
            if (probe.ptr) {
                std::memset(probe.ptr, 0, cfg_.page_align_bytes);
                if (pwrite_all(fd, probe.ptr, cfg_.page_align_bytes, 0) && ::ftruncate(fd, 0) == 0) {
                    l4_fd_           = fd;
                    l4_online_       = true;
                    o_direct_active_ = true;
                    try_init_io_uring();
                    return;
                }
            }
            ::close(fd);
        }
    }
#endif
    int fd = ::open(slab_path.c_str(), flags, 0600);
    if (fd >= 0) {
        l4_fd_           = fd;
        l4_online_       = true;
        o_direct_active_ = false;
        try_init_io_uring();
    }
#endif
}

uint64_t llama_hkv_l4_store::create_segment(uint64_t parent_segment_id) {
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t id = next_segment_id_++;
    if (parent_segment_id != 0) {
        seg_parents_[id] = parent_segment_id;
    }
    return id;
}

uint64_t llama_hkv_l4_store::parent_segment(uint64_t segment_id) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = seg_parents_.find(segment_id);
    return it == seg_parents_.end() ? 0 : it->second;
}

bool llama_hkv_l4_store::release_segment(uint64_t segment_id) {
    if (segment_id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    for (const auto & kv : seg_parents_) {
        if (kv.second == segment_id) {
            return false;
        }
    }
    for (auto it = l2_map_.begin(); it != l2_map_.end(); ) {
        if (it->first.segment_id == segment_id) {
            l2_pages_bytes_ -= it->second->bytes.size();
            l2_lru_.erase(it->second);
            it = l2_map_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = l3_map_.begin(); it != l3_map_.end(); ) {
        if (it->first.segment_id == segment_id) {
            l3_pages_bytes_ -= it->second->bytes.size();
            l3_lru_.erase(it->second);
            it = l3_map_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = l4_dir_map_.begin(); it != l4_dir_map_.end(); ) {
        if (it->first.segment_id == segment_id) {
            it = l4_dir_map_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = dc_boxes_.begin(); it != dc_boxes_.end(); ) {
        if (it->first.segment_id == segment_id) {
            it = dc_boxes_.erase(it);
        } else {
            ++it;
        }
    }
    seg_tombstones_.erase(segment_id);
    seg_parents_.erase(segment_id);
    if (!cfg_.l4_dir.empty()) {
        std::error_code ec;
        fs::remove(fs::path(cfg_.l4_dir) / ("hot_state_" + std::to_string(segment_id) + ".bin"), ec);
    }
    return true;
}

void llama_hkv_l4_store::tombstone_pool(uint64_t segment_id, uint32_t pool_idx) {
    std::lock_guard<std::mutex> lk(mtx_);
    seg_tombstones_[segment_id].insert(pool_idx);
}

void llama_hkv_l4_store::tombstone_pools(uint64_t segment_id, const std::vector<uint32_t> & pools) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto & set = seg_tombstones_[segment_id];
    for (uint32_t p : pools) {
        set.insert(p);
    }
}

bool llama_hkv_l4_store::is_tombstoned_locked(uint64_t segment_id, uint32_t pool_idx) const {
    uint64_t cur = segment_id;
    for (int depth = 0; cur != 0 && depth < 64; ++depth) {
        auto it = seg_tombstones_.find(cur);
        if (it != seg_tombstones_.end() && it->second.count(pool_idx) > 0) {
            return true;
        }
        auto pit = seg_parents_.find(cur);
        cur = (pit == seg_parents_.end()) ? 0 : pit->second;
    }
    return false;
}

bool llama_hkv_l4_store::is_tombstoned(uint64_t segment_id, uint32_t pool_idx) const {
    std::lock_guard<std::mutex> lk(mtx_);
    return is_tombstoned_locked(segment_id, pool_idx);
}

std::vector<uint32_t> llama_hkv_l4_store::list_tombstones(uint64_t segment_id) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::unordered_set<uint32_t> merged;
    uint64_t cur = segment_id;
    for (int depth = 0; cur != 0 && depth < 64; ++depth) {
        auto it = seg_tombstones_.find(cur);
        if (it != seg_tombstones_.end()) {
            merged.insert(it->second.begin(), it->second.end());
        }
        auto pit = seg_parents_.find(cur);
        cur = (pit == seg_parents_.end()) ? 0 : pit->second;
    }
    std::vector<uint32_t> out(merged.begin(), merged.end());
    std::sort(out.begin(), out.end());
    return out;
}

void llama_hkv_l4_store::update_dc_box(
        uint64_t      segment_id,
        uint32_t      layer_idx,
        uint32_t      pool_idx,
        const float * pooled_key,
        uint32_t      dim) {
    if (!pooled_key || dim == 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    const uint32_t fanout  = cfg_.super_box_fanout;
    const uint32_t box_idx = pool_idx / fanout;
    const box_key  bk      = { segment_id, layer_idx, box_idx };

    auto it = dc_boxes_.find(bk);
    if (it == dc_boxes_.end()) {
        llama_hkv_l4_dc_box box;
        box.segment_id = segment_id;
        box.layer_idx  = layer_idx;
        box.box_idx    = box_idx;
        box.pool_start = box_idx * fanout;
        box.pool_count = (pool_idx - box.pool_start) + 1u;
        box.dim        = dim;
        box.k_min.assign(pooled_key, pooled_key + dim);
        box.k_max.assign(pooled_key, pooled_key + dim);
        dc_boxes_.emplace(bk, std::move(box));
    } else {
        auto & box = it->second;
        if (box.dim != dim) {
            box.dim = dim;
            box.k_min.assign(pooled_key, pooled_key + dim);
            box.k_max.assign(pooled_key, pooled_key + dim);
        } else {
            for (uint32_t d = 0; d < dim; ++d) {
                if (pooled_key[d] < box.k_min[d]) box.k_min[d] = pooled_key[d];
                if (pooled_key[d] > box.k_max[d]) box.k_max[d] = pooled_key[d];
            }
        }
        const uint32_t end_rel = (pool_idx - box.pool_start) + 1u;
        if (end_rel > box.pool_count) {
            box.pool_count = end_rel;
        }
    }
}

std::vector<uint32_t> llama_hkv_l4_store::select_candidate_pools(
        uint64_t      segment_id,
        uint32_t      layer_idx,
        const float * q,
        uint32_t      dim,
        uint32_t      top_k_pools,
        float         min_threshold) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<uint32_t> candidates;
    if (!q || dim == 0 || top_k_pools == 0) {
        return candidates;
    }

    // Collect DC-Boxes along this segment's lineage (child boxes override parent boxes for same box_idx)
    std::unordered_map<uint32_t, const llama_hkv_l4_dc_box *> active_boxes;
    std::vector<uint64_t> lineage;
    uint64_t cur = segment_id;
    for (int depth = 0; cur != 0 && depth < 64; ++depth) {
        lineage.push_back(cur);
        auto pit = seg_parents_.find(cur);
        cur = (pit == seg_parents_.end()) ? 0 : pit->second;
    }
    // Walk oldest -> newest so child overrides parent
    for (auto rit = lineage.rbegin(); rit != lineage.rend(); ++rit) {
        for (const auto & [bk, box] : dc_boxes_) {
            if (bk.segment_id == *rit && bk.layer_idx == layer_idx && box.dim == dim) {
                active_boxes[bk.box_idx] = &box;
            }
        }
    }

    struct scored_box {
        float                            ub;
        const llama_hkv_l4_dc_box * box;
    };
    std::vector<scored_box> scored;
    scored.reserve(active_boxes.size());

    for (const auto & [bidx, box] : active_boxes) {
        (void) bidx;
        ++dc_boxes_evaluated_;
        const float ub = box->upper_bound_score(q);
        if (ub < min_threshold) {
            ++dc_boxes_pruned_;
            continue;
        }
        scored.push_back({ ub, box });
    }

    // Sort highest upper bound first so caller evaluates best super-boxes first
    std::sort(scored.begin(), scored.end(), [](const scored_box & a, const scored_box & b) {
        return a.ub > b.ub;
    });

    // If caller did not pass a tight lower bound, keep at least enough boxes to cover top_k_pools
    // (or all boxes above min_threshold when min_threshold is set).
    const bool has_tight_thresh = (min_threshold > -1e20f);
    for (const auto & sb : scored) {
        const auto * box = sb.box;
        for (uint32_t j = 0; j < box->pool_count; ++j) {
            const uint32_t p = box->pool_start + j;
            if (!is_tombstoned_locked(segment_id, p)) {
                candidates.push_back(p);
            }
        }
        if (!has_tight_thresh && candidates.size() >= (size_t) top_k_pools * 2u) {
            // Remaining boxes still counted as pruned if caller requested approximate top-2k cap
            break;
        }
    }
    return candidates;
}

bool llama_hkv_l4_store::spill_to_l4_locked(
        const llama_hkv_l4_page_key & key,
        const std::vector<uint8_t> &       data) {
    if (!l4_online_ || l4_fd_ < 0 || data.empty()) {
        return false;
    }
    // Already persisted on L4 with same size? Skip rewrite!
    auto it = l4_dir_map_.find(key);
    if (it != l4_dir_map_.end() && it->second.payload_bytes == data.size()) {
        return true;
    }

    const size_t aligned_len = align_up(data.size(), cfg_.page_align_bytes);
    aligned_buffer buf(cfg_.page_align_bytes, aligned_len);
    if (!buf.ptr) {
        return false;
    }
    std::memcpy(buf.ptr, data.data(), data.size());
    if (aligned_len > data.size()) {
        std::memset(buf.ptr + data.size(), 0, aligned_len - data.size());
    }

    const uint64_t off = l4_write_cursor_;
    if (!pwrite_all(l4_fd_, buf.ptr, aligned_len, off)) {
        return false;
    }
    l4_write_cursor_ += aligned_len;
    l4_dir_map_[key] = l4_disk_loc{ off, static_cast<uint32_t>(data.size()), static_cast<uint32_t>(aligned_len) };
    return true;
}

bool llama_hkv_l4_store::read_extent_from_l4_locked(
        uint64_t  offset,
        size_t    aligned_len,
        uint8_t * aligned_dst) {
    if (!l4_online_ || l4_fd_ < 0 || !aligned_dst || aligned_len == 0) {
        return false;
    }
    ++l4_pread_calls_;
    if (io_uring_active_ && io_uring_) {
        std::vector<io_uring_ctx::op_desc> ops(1);
        ops[0] = { aligned_dst, aligned_len, offset };
        if (io_uring_->submit_batch(l4_fd_, /*is_write=*/false, ops, io_uring_batches_, io_uring_ops_)) {
            return true;
        }
        if (io_uring_->poisoned) {
            io_uring_active_ = false;
            io_uring_.reset();
        }
    }
    return pread_all(l4_fd_, aligned_dst, aligned_len, offset);
}

bool llama_hkv_l4_store::read_extents_batch_from_l4_locked(const std::vector<l4_io_op> & ops) {
    if (!l4_online_ || l4_fd_ < 0 || ops.empty()) {
        return false;
    }
    if (io_uring_active_ && io_uring_) {
        std::vector<io_uring_ctx::op_desc> uops;
        uops.reserve(ops.size());
        for (const auto & op : ops) {
            uops.push_back({ op.buf, op.len, op.offset });
        }
        if (io_uring_->submit_batch(l4_fd_, /*is_write=*/false, uops, io_uring_batches_, io_uring_ops_)) {
            l4_pread_calls_ += static_cast<uint64_t>(ops.size());
            return true;
        }
        if (io_uring_->poisoned) {
            io_uring_active_ = false;
            io_uring_.reset();
        }
    }
    bool all_ok = true;
    for (const auto & op : ops) {
        ++l4_pread_calls_;
        if (!pread_all(l4_fd_, op.buf, op.len, op.offset)) {
            all_ok = false;
        }
    }
    return all_ok;
}

bool llama_hkv_l4_store::write_extents_batch_to_l4_locked(const std::vector<l4_io_op> & ops) {
    if (!l4_online_ || l4_fd_ < 0 || ops.empty()) {
        return false;
    }
    if (io_uring_active_ && io_uring_) {
        std::vector<io_uring_ctx::op_desc> uops;
        uops.reserve(ops.size());
        for (const auto & op : ops) {
            uops.push_back({ op.buf, op.len, op.offset });
        }
        if (io_uring_->submit_batch(l4_fd_, /*is_write=*/true, uops, io_uring_batches_, io_uring_ops_)) {
            return true;
        }
        if (io_uring_->poisoned) {
            io_uring_active_ = false;
            io_uring_.reset();
        }
    }
    for (const auto & op : ops) {
        if (!pwrite_all(l4_fd_, op.buf, op.len, op.offset)) {
            return false;
        }
    }
    return true;
}

void llama_hkv_l4_store::enforce_l3_budget_locked() {
    while (!l3_lru_.empty() && l3_pages_bytes_ > cfg_.l3_host_budget_bytes) {
        const auto & victim = l3_lru_.back();
        if (!spill_to_l4_locked(victim.key, victim.bytes)) {
            // Preserve page in L3 rather than silently dropping when L4 is offline or write fails.
            break;
        }
        l3_map_.erase(victim.key);
        l3_pages_bytes_ -= victim.bytes.size();
        l3_lru_.pop_back();
        ++l3_evictions_;
    }
}

void llama_hkv_l4_store::insert_l3_locked(page_entry && entry) {
    auto it = l3_map_.find(entry.key);
    if (it != l3_map_.end()) {
        l3_pages_bytes_ -= it->second->bytes.size();
        l3_lru_.erase(it->second);
        l3_map_.erase(it);
    }
    entry.pinned_l2 = false;
    const size_t sz = entry.bytes.size();
    if (sz > cfg_.l3_host_budget_bytes && spill_to_l4_locked(entry.key, entry.bytes)) {
        return;
    }
    l3_lru_.push_front(std::move(entry));
    l3_map_[l3_lru_.front().key] = l3_lru_.begin();
    l3_pages_bytes_ += sz;
    enforce_l3_budget_locked();
}

void llama_hkv_l4_store::enforce_l2_budget_locked() {
    const size_t max_page_bytes = (cfg_.l2_vram_budget_bytes > pinned_vram_bytes_)
            ? (cfg_.l2_vram_budget_bytes - pinned_vram_bytes_)
            : 0;

    // Walk from LRU back, evicting unpinned pages first to keep active VRAM strictly <= budget
    auto it = l2_lru_.end();
    while (l2_pages_bytes_ > max_page_bytes && it != l2_lru_.begin()) {
        --it;
        if (it->pinned_l2) {
            continue;
        }
        auto erase_it = it;
        ++it;
        page_entry victim = std::move(*erase_it);
        l2_map_.erase(victim.key);
        l2_pages_bytes_ -= victim.bytes.size();
        l2_lru_.erase(erase_it);
        ++l2_evictions_;
        insert_l3_locked(std::move(victim));
    }
}

void llama_hkv_l4_store::insert_l2_locked(page_entry && entry) {
    auto it = l2_map_.find(entry.key);
    if (it != l2_map_.end()) {
        l2_pages_bytes_ -= it->second->bytes.size();
        l2_lru_.erase(it->second);
        l2_map_.erase(it);
    }
    const size_t sz = entry.bytes.size();
    const size_t max_page_bytes = (cfg_.l2_vram_budget_bytes > pinned_vram_bytes_)
            ? (cfg_.l2_vram_budget_bytes - pinned_vram_bytes_)
            : 0;
    if (!entry.pinned_l2 && sz > max_page_bytes) {
        insert_l3_locked(std::move(entry));
        return;
    }
    l2_lru_.push_front(std::move(entry));
    l2_map_[l2_lru_.front().key] = l2_lru_.begin();
    l2_pages_bytes_ += sz;
    enforce_l2_budget_locked();
}

bool llama_hkv_l4_store::put_page(
        const llama_hkv_l4_page_key & key,
        const uint8_t *                    data,
        size_t                             nbytes,
        bool                               pin_l2) {
    if (!data || nbytes == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    page_entry e;
    e.key       = key;
    e.bytes.assign(data, data + nbytes);
    e.pinned_l2 = pin_l2;
    insert_l2_locked(std::move(e));
    return true;
}

size_t llama_hkv_l4_store::put_pages_batch(
        const std::vector<llama_hkv_l4_page_key> & keys,
        const std::vector<std::vector<uint8_t>> &       pages,
        bool                                            spill_directly_to_l4) {
    const size_t n = std::min(keys.size(), pages.size());
    if (n == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(mtx_);

    if (!spill_directly_to_l4 || !l4_online_ || l4_fd_ < 0) {
        size_t ok = 0;
        for (size_t i = 0; i < n; ++i) {
            if (pages[i].empty()) continue;
            page_entry e;
            e.key       = keys[i];
            e.bytes     = pages[i];
            e.pinned_l2 = false;
            insert_l2_locked(std::move(e));
            ++ok;
        }
        return ok;
    }

    // Direct batched L4 slab write via Linux io_uring (with automatic pwrite fallback)
    struct pending_write {
        size_t       src_idx;
        uint64_t     file_offset;
        uint32_t     payload_bytes;
        uint32_t     aligned_bytes;
    };
    std::vector<pending_write> pending;
    pending.reserve(n);
    size_t total_aligned = 0;

    for (size_t i = 0; i < n; ++i) {
        if (pages[i].empty()) continue;
        const size_t al = align_up(pages[i].size(), cfg_.page_align_bytes);
        if (pages[i].size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            al > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            continue;
        }
        pending.push_back({
            i,
            l4_write_cursor_ + total_aligned,
            static_cast<uint32_t>(pages[i].size()),
            static_cast<uint32_t>(al)
        });
        total_aligned += al;
    }
    if (pending.empty()) {
        return 0;
    }

    aligned_buffer slab_buf(cfg_.page_align_bytes, total_aligned);
    if (!slab_buf.ptr) {
        return 0;
    }
    std::vector<l4_io_op> ops;
    ops.reserve(pending.size());
    size_t buf_off = 0;
    for (const auto & pw : pending) {
        const auto & src = pages[pw.src_idx];
        std::memcpy(slab_buf.ptr + buf_off, src.data(), pw.payload_bytes);
        if (pw.aligned_bytes > pw.payload_bytes) {
            std::memset(slab_buf.ptr + buf_off + pw.payload_bytes, 0, pw.aligned_bytes - pw.payload_bytes);
        }
        ops.push_back({ slab_buf.ptr + buf_off, pw.aligned_bytes, pw.file_offset });
        buf_off += pw.aligned_bytes;
    }

    if (!write_extents_batch_to_l4_locked(ops)) {
        return 0;
    }
    l4_write_cursor_ += total_aligned;
    for (const auto & pw : pending) {
        l4_dir_map_[keys[pw.src_idx]] = l4_disk_loc{ pw.file_offset, pw.payload_bytes, pw.aligned_bytes };
    }
    return pending.size();
}

bool llama_hkv_l4_store::export_segment_pages(
        uint64_t                                       segment_id,
        std::vector<llama_hkv_l4_exported_page> & out_pages) {
    out_pages.clear();
    std::vector<llama_hkv_l4_page_key> keys_to_fetch;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        std::vector<uint64_t> lineage;
        uint64_t cur = segment_id;
        for (int depth = 0; cur != 0 && depth < 64; ++depth) {
            lineage.push_back(cur);
            auto pit = seg_parents_.find(cur);
            cur = (pit == seg_parents_.end()) ? 0 : pit->second;
        }
        std::unordered_set<uint64_t> lineage_set(lineage.begin(), lineage.end());

        // Map (layer_idx, pool_idx) -> newest segment_id in lineage
        std::unordered_map<uint64_t, llama_hkv_l4_page_key> unique_pages;
        auto consider = [&](const llama_hkv_l4_page_key & k) {
            if (!lineage_set.count(k.segment_id)) return;
            if (is_tombstoned_locked(segment_id, k.pool_idx)) return;
            const uint64_t lp = (static_cast<uint64_t>(k.layer_idx) << 32) | static_cast<uint64_t>(k.pool_idx);
            auto it = unique_pages.find(lp);
            if (it == unique_pages.end() || k.segment_id > it->second.segment_id) {
                unique_pages[lp] = k;
            }
        };
        for (const auto & kv : l2_map_) consider(kv.first);
        for (const auto & kv : l3_map_) consider(kv.first);
        for (const auto & kv : l4_dir_map_) consider(kv.first);

        keys_to_fetch.reserve(unique_pages.size());
        for (const auto & kv : unique_pages) {
            keys_to_fetch.push_back(kv.second);
        }
        std::sort(keys_to_fetch.begin(), keys_to_fetch.end(), [](const auto & a, const auto & b) {
            if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
            return a.pool_idx < b.pool_idx;
        });
    }

    if (keys_to_fetch.empty()) {
        return true;
    }

    std::vector<std::vector<uint8_t>> payloads;
    fetch_pages_coalesced(keys_to_fetch, payloads);
    out_pages.reserve(keys_to_fetch.size());
    for (size_t i = 0; i < keys_to_fetch.size(); ++i) {
        if (!payloads[i].empty()) {
            out_pages.push_back({ keys_to_fetch[i].layer_idx, keys_to_fetch[i].pool_idx, std::move(payloads[i]) });
        }
    }
    return true;
}

bool llama_hkv_l4_store::find_page_with_ancestors_locked(
        const llama_hkv_l4_page_key & key,
        llama_hkv_l4_page_key &       resolved_key) const {
    uint64_t cur = key.segment_id;
    for (int depth = 0; cur != 0 && depth < 64; ++depth) {
        llama_hkv_l4_page_key probe{ cur, key.layer_idx, key.pool_idx };
        if (l2_map_.count(probe) || l3_map_.count(probe) || l4_dir_map_.count(probe)) {
            resolved_key = probe;
            return true;
        }
        auto pit = seg_parents_.find(cur);
        cur = (pit == seg_parents_.end()) ? 0 : pit->second;
    }
    return false;
}

bool llama_hkv_l4_store::fetch_page(
        const llama_hkv_l4_page_key & key,
        std::vector<uint8_t> &             out_data) {
    std::vector<std::vector<uint8_t>> batch(1);
    const size_t got = fetch_pages_coalesced({ key }, batch);
    if (got == 1 && !batch[0].empty()) {
        out_data = std::move(batch[0]);
        return true;
    }
    return false;
}

size_t llama_hkv_l4_store::fetch_pages_coalesced(
        const std::vector<llama_hkv_l4_page_key> & keys,
        std::vector<std::vector<uint8_t>> &             out_pages) {
    std::lock_guard<std::mutex> lk(mtx_);
    out_pages.clear();
    out_pages.resize(keys.size());
    size_t found = 0;

    struct l4_miss {
        size_t                     req_idx;
        llama_hkv_l4_page_key resolved_key;
        l4_disk_loc                loc;
    };
    std::vector<l4_miss> misses;
    misses.reserve(keys.size());

    for (size_t i = 0; i < keys.size(); ++i) {
        if (is_tombstoned_locked(keys[i].segment_id, keys[i].pool_idx)) {
            continue;
        }
        llama_hkv_l4_page_key rk;
        if (!find_page_with_ancestors_locked(keys[i], rk)) {
            continue;
        }

        // L2 hit (O(1) MRU promotion)
        auto it2 = l2_map_.find(rk);
        if (it2 != l2_map_.end()) {
            l2_lru_.splice(l2_lru_.begin(), l2_lru_, it2->second);
            out_pages[i] = it2->second->bytes;
            ++l2_hits_;
            ++found;
            continue;
        }

        // L3 hit (promote to L2)
        auto it3 = l3_map_.find(rk);
        if (it3 != l3_map_.end()) {
            page_entry moved = std::move(*it3->second);
            l3_pages_bytes_ -= moved.bytes.size();
            l3_lru_.erase(it3->second);
            l3_map_.erase(it3);
            out_pages[i] = moved.bytes;
            insert_l2_locked(std::move(moved));
            ++l3_hits_;
            ++found;
            continue;
        }

        // L4 miss -> batch and extent-coalesce!
        auto it4 = l4_dir_map_.find(rk);
        if (it4 != l4_dir_map_.end()) {
            misses.push_back({ i, rk, it4->second });
        }
    }

    if (misses.empty()) {
        return found;
    }

    // Sort L4 misses by ascending 4 KiB-aligned disk offset for 256 KiB extent coalescing
    std::sort(misses.begin(), misses.end(), [](const l4_miss & a, const l4_miss & b) {
        return a.loc.file_offset < b.loc.file_offset;
    });

    // Build 256 KiB coalesced extents and submit ALL extents in a single io_uring batch!
    struct extent_plan {
        uint64_t ext_start;
        size_t   ext_len;
        size_t   miss_begin;
        size_t   miss_end;
        size_t   buf_off;
    };
    std::vector<extent_plan> extents;
    const size_t max_extent = cfg_.coalesce_extent_bytes;
    size_t total_ext_bytes = 0;
    size_t idx = 0;
    while (idx < misses.size()) {
        const uint64_t ext_start = misses[idx].loc.file_offset;
        uint64_t       ext_end   = ext_start + misses[idx].loc.aligned_bytes;
        size_t         end_idx   = idx + 1;

        while (end_idx < misses.size()) {
            const uint64_t next_end = misses[end_idx].loc.file_offset + misses[end_idx].loc.aligned_bytes;
            if (next_end - ext_start <= max_extent) {
                ext_end = std::max(ext_end, next_end);
                ++end_idx;
            } else {
                break;
            }
        }

        const size_t ext_len = static_cast<size_t>(ext_end - ext_start);
        extents.push_back({ ext_start, ext_len, idx, end_idx, total_ext_bytes });
        total_ext_bytes += align_up(ext_len, cfg_.page_align_bytes);
        idx = end_idx;
    }

    aligned_buffer batch_buf(cfg_.page_align_bytes, total_ext_bytes);
    if (!batch_buf.ptr) {
        return found;
    }

    std::vector<l4_io_op> io_ops;
    io_ops.reserve(extents.size());
    for (const auto & ep : extents) {
        io_ops.push_back({ batch_buf.ptr + ep.buf_off, ep.ext_len, ep.ext_start });
    }

    if (read_extents_batch_from_l4_locked(io_ops)) {
        for (const auto & ep : extents) {
            if (ep.miss_end - ep.miss_begin > 1) {
                l4_pages_coalesced_ += static_cast<uint64_t>(ep.miss_end - ep.miss_begin);
            }
            const uint8_t * ext_ptr = batch_buf.ptr + ep.buf_off;
            for (size_t j = ep.miss_begin; j < ep.miss_end; ++j) {
                const auto & m = misses[j];
                const size_t rel = static_cast<size_t>(m.loc.file_offset - ep.ext_start);
                std::vector<uint8_t> payload(
                        ext_ptr + rel,
                        ext_ptr + rel + m.loc.payload_bytes);
                out_pages[m.req_idx] = payload;

                page_entry promoted;
                promoted.key       = m.resolved_key;
                promoted.bytes     = std::move(payload);
                promoted.pinned_l2 = false;
                insert_l2_locked(std::move(promoted));

                ++l4_hits_;
                ++found;
            }
        }
    }

    return found;
}

void llama_hkv_l4_store::set_pinned_vram_bytes(size_t bytes) {
    std::lock_guard<std::mutex> lk(mtx_);
    pinned_vram_bytes_ = bytes;
    enforce_l2_budget_locked();
}

void llama_hkv_l4_store::release_idle_vram() {
    std::lock_guard<std::mutex> lk(mtx_);
    while (!l2_lru_.empty()) {
        page_entry victim = std::move(l2_lru_.back());
        l2_map_.erase(victim.key);
        l2_pages_bytes_ -= victim.bytes.size();
        l2_lru_.pop_back();
        ++l2_evictions_;
        insert_l3_locked(std::move(victim));
    }
    pinned_vram_bytes_ = 0;
}

bool llama_hkv_l4_store::save_hot_state(const llama_hkv_l4_hot_state & state, std::string & err) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (cfg_.l4_dir.empty()) {
        err = "hkv-l4: l4_dir is not configured";
        return false;
    }

    // Prepare DeltaNet SSM payload (compress via StateQuant when enabled & shape is provided)
    llama_statequant_mode eff_sq_mode =
            (state.statequant_mode != LLAMA_STATEQUANT_OFF) ? state.statequant_mode : cfg_.statequant_mode;
    std::vector<uint8_t> compressed_ssm;
    const uint8_t *      ssm_ptr       = state.deltanet_ssm.data();
    size_t               ssm_sz        = state.deltanet_ssm.size();
    uint64_t             ssm_raw_bytes = (state.ssm_raw_bytes > 0) ? state.ssm_raw_bytes : static_cast<uint64_t>(ssm_sz);
    uint32_t             ssm_heads     = state.ssm_heads;
    uint32_t             ssm_k_dim     = state.ssm_k_dim;
    uint32_t             ssm_v_dim     = state.ssm_v_dim;

    if (eff_sq_mode != LLAMA_STATEQUANT_OFF && !state.deltanet_ssm.empty()) {
        if (llama_statequant_is_blob(state.deltanet_ssm.data(), state.deltanet_ssm.size())) {
            // Already a serialized SLSQ StateQuant blob; keep verbatim
            llama_statequant_state parsed;
            if (llama_statequant_deserialize(state.deltanet_ssm.data(), state.deltanet_ssm.size(), parsed)) {
                eff_sq_mode   = parsed.cfg.mode;
                ssm_heads     = parsed.H;
                ssm_k_dim     = parsed.K;
                ssm_v_dim     = parsed.V;
                ssm_raw_bytes = static_cast<uint64_t>(parsed.H) * parsed.K * parsed.V * sizeof(float);
            }
        } else if (ssm_heads > 0 && ssm_k_dim > 0 && ssm_v_dim > 0 &&
                   static_cast<size_t>(ssm_heads) * ssm_k_dim * ssm_v_dim * sizeof(float) == state.deltanet_ssm.size()) {
            llama_statequant_config sq_cfg = llama_statequant_config_from_env();
            sq_cfg.mode = eff_sq_mode;
            llama_statequant_state sq_st;
            const auto * ssm_f32 = reinterpret_cast<const float *>(state.deltanet_ssm.data());
            if (!llama_statequant_encode(ssm_f32, ssm_heads, ssm_k_dim, ssm_v_dim, nullptr, sq_cfg, sq_st) ||
                !llama_statequant_serialize(sq_st, compressed_ssm)) {
                err = "hkv-l4: StateQuant encoding failed for hot_state.bin v2";
                return false;
            }
            ssm_raw_bytes = static_cast<uint64_t>(state.deltanet_ssm.size());
            ssm_ptr       = compressed_ssm.data();
            ssm_sz        = compressed_ssm.size();
        } else {
            // Opaque non-FP32 / unshaped SSM byte blob: store raw with statequant_mode = OFF
            eff_sq_mode = LLAMA_STATEQUANT_OFF;
        }
    } else if (llama_statequant_is_blob(state.deltanet_ssm.data(), state.deltanet_ssm.size())) {
        llama_statequant_state parsed;
        if (llama_statequant_deserialize(state.deltanet_ssm.data(), state.deltanet_ssm.size(), parsed)) {
            eff_sq_mode   = parsed.cfg.mode;
            ssm_heads     = parsed.H;
            ssm_k_dim     = parsed.K;
            ssm_v_dim     = parsed.V;
            ssm_raw_bytes = static_cast<uint64_t>(parsed.H) * parsed.K * parsed.V * sizeof(float);
        }
    }

    std::vector<uint8_t> blob;
    blob.reserve(64 * 1024 + ssm_sz + state.anchor_kv.size() + state.tail_kv.size());

    // SLHS v2 header
    append_pod(blob, kHotStateMagicSlhs);
    append_pod(blob, kHotStateVersionV2);
    append_pod(blob, state.segment_id);
    append_pod(blob, state.parent_segment_id);
    append_pod(blob, state.n_tokens);
    append_pod(blob, state.n_pools);
    append_pod(blob, static_cast<uint32_t>(state.page_dtype));
    append_pod(blob, static_cast<uint32_t>(eff_sq_mode));
    append_pod(blob, ssm_heads);
    append_pod(blob, ssm_k_dim);
    append_pod(blob, ssm_v_dim);
    append_pod(blob, ssm_raw_bytes);

    const uint64_t ssm_sz_u64 = static_cast<uint64_t>(ssm_sz);
    const uint64_t anc_sz     = state.anchor_kv.size();
    const uint64_t tai_sz     = state.tail_kv.size();
    append_pod(blob, ssm_sz_u64);
    append_pod(blob, anc_sz);
    append_pod(blob, tai_sz);

    if (ssm_sz) blob.insert(blob.end(), ssm_ptr, ssm_ptr + ssm_sz);
    if (anc_sz) blob.insert(blob.end(), state.anchor_kv.begin(), state.anchor_kv.end());
    if (tai_sz) blob.insert(blob.end(), state.tail_kv.begin(), state.tail_kv.end());

    const uint32_t n_boxes = static_cast<uint32_t>(state.super_boxes.size());
    append_pod(blob, n_boxes);
    for (const auto & b : state.super_boxes) {
        append_pod(blob, b.segment_id);
        append_pod(blob, b.layer_idx);
        append_pod(blob, b.box_idx);
        append_pod(blob, b.pool_start);
        append_pod(blob, b.pool_count);
        append_pod(blob, b.dim);
        if (b.dim > 0) {
            const auto * pmin = reinterpret_cast<const uint8_t *>(b.k_min.data());
            const auto * pmax = reinterpret_cast<const uint8_t *>(b.k_max.data());
            blob.insert(blob.end(), pmin, pmin + b.dim * sizeof(float));
            blob.insert(blob.end(), pmax, pmax + b.dim * sizeof(float));
        }
    }

    const uint32_t n_tombs = static_cast<uint32_t>(state.tombstoned_pools.size());
    append_pod(blob, n_tombs);
    if (n_tombs > 0) {
        const auto * pt = reinterpret_cast<const uint8_t *>(state.tombstoned_pools.data());
        blob.insert(blob.end(), pt, pt + n_tombs * sizeof(uint32_t));
    }

    // Trailing CRC32 integrity checksum over the entire SLHS v2 payload
    const uint32_t crc32 = llama_statequant_crc32(blob.data(), blob.size());
    append_pod(blob, crc32);

    // Store exact payload size in a 4 KiB-aligned header wrapper for single-read O_DIRECT restore
    const uint64_t payload_bytes = blob.size();
    const size_t   total_aligned = align_up(sizeof(uint64_t) + blob.size(), cfg_.page_align_bytes);
    aligned_buffer out_buf(cfg_.page_align_bytes, total_aligned);
    if (!out_buf.ptr) {
        err = "hkv-l4: aligned buffer allocation failed";
        return false;
    }
    std::memcpy(out_buf.ptr, &payload_bytes, sizeof(uint64_t));
    std::memcpy(out_buf.ptr + sizeof(uint64_t), blob.data(), blob.size());
    if (total_aligned > sizeof(uint64_t) + blob.size()) {
        std::memset(out_buf.ptr + sizeof(uint64_t) + blob.size(), 0, total_aligned - (sizeof(uint64_t) + blob.size()));
    }

    const fs::path dst = fs::path(cfg_.l4_dir) / ("hot_state_" + std::to_string(state.segment_id) + ".bin");
    const fs::path tmp = dst.string() + ".tmp";

#if defined(__linux__) || defined(__APPLE__)
    int flags = O_WRONLY | O_CREAT | O_TRUNC;
#if defined(__linux__) && defined(O_DIRECT)
    if (o_direct_active_) flags |= O_DIRECT;
#endif
    int fd = ::open(tmp.c_str(), flags, 0600);
    if (fd < 0 && o_direct_active_) {
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    }
    if (fd < 0) {
        err = "hkv-l4: failed to open " + tmp.string();
        return false;
    }
    const bool ok = pwrite_all(fd, out_buf.ptr, total_aligned, 0) && (::fsync(fd) == 0);
    ::close(fd);
    if (!ok) {
        ::unlink(tmp.c_str());
        err = "hkv-l4: failed writing " + tmp.string();
        return false;
    }
    if (::rename(tmp.c_str(), dst.c_str()) != 0) {
        ::unlink(tmp.c_str());
        err = "hkv-l4: failed renaming " + tmp.string();
        return false;
    }
    hot_state_ssm_raw_bytes_  = ssm_raw_bytes;
    hot_state_ssm_disk_bytes_ = ssm_sz_u64;
    return true;
#else
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        err = "hkv-l4: failed to open " + tmp.string();
        return false;
    }
    f.write(reinterpret_cast<const char *>(out_buf.ptr), (std::streamsize) total_aligned);
    f.flush();
    std::error_code ec;
    if (!f.good()) {
        f.close();
        fs::remove(tmp, ec);
        err = "hkv-l4: failed writing " + tmp.string();
        return false;
    }
    f.close();
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    hot_state_ssm_raw_bytes_  = ssm_raw_bytes;
    hot_state_ssm_disk_bytes_ = ssm_sz_u64;
    return true;
#endif
}

bool llama_hkv_l4_store::save_hot_state_v1_compat(
        const llama_hkv_l4_hot_state & state,
        bool                           use_slhs_magic,
        std::string &                  err) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (cfg_.l4_dir.empty()) {
        err = "hkv-l4: l4_dir is not configured";
        return false;
    }
    if (state.statequant_mode != LLAMA_STATEQUANT_OFF ||
        (!state.deltanet_ssm.empty() &&
         llama_statequant_is_blob(state.deltanet_ssm.data(), state.deltanet_ssm.size()))) {
        err = "hkv-l4: v1 hot_state format does not support StateQuant-compressed SSM payloads (use SLHS v2)";
        return false;
    }

    std::vector<uint8_t> blob;
    blob.reserve(64 * 1024 + state.deltanet_ssm.size() + state.anchor_kv.size() + state.tail_kv.size());

    const uint32_t magic = use_slhs_magic ? kHotStateMagicSlhs : kHotStateMagicV1Legacy;
    append_pod(blob, magic);
    append_pod(blob, kHotStateVersionV1);
    append_pod(blob, state.segment_id);
    append_pod(blob, state.parent_segment_id);
    append_pod(blob, state.n_tokens);
    append_pod(blob, state.n_pools);
    append_pod(blob, static_cast<uint32_t>(state.page_dtype));

    const uint64_t ssm_sz = state.deltanet_ssm.size();
    const uint64_t anc_sz = state.anchor_kv.size();
    const uint64_t tai_sz = state.tail_kv.size();
    append_pod(blob, ssm_sz);
    append_pod(blob, anc_sz);
    append_pod(blob, tai_sz);

    if (ssm_sz) blob.insert(blob.end(), state.deltanet_ssm.begin(), state.deltanet_ssm.end());
    if (anc_sz) blob.insert(blob.end(), state.anchor_kv.begin(), state.anchor_kv.end());
    if (tai_sz) blob.insert(blob.end(), state.tail_kv.begin(), state.tail_kv.end());

    const uint32_t n_boxes = static_cast<uint32_t>(state.super_boxes.size());
    append_pod(blob, n_boxes);
    for (const auto & b : state.super_boxes) {
        append_pod(blob, b.segment_id);
        append_pod(blob, b.layer_idx);
        append_pod(blob, b.box_idx);
        append_pod(blob, b.pool_start);
        append_pod(blob, b.pool_count);
        append_pod(blob, b.dim);
        if (b.dim > 0) {
            const auto * pmin = reinterpret_cast<const uint8_t *>(b.k_min.data());
            const auto * pmax = reinterpret_cast<const uint8_t *>(b.k_max.data());
            blob.insert(blob.end(), pmin, pmin + b.dim * sizeof(float));
            blob.insert(blob.end(), pmax, pmax + b.dim * sizeof(float));
        }
    }

    const uint32_t n_tombs = static_cast<uint32_t>(state.tombstoned_pools.size());
    append_pod(blob, n_tombs);
    if (n_tombs > 0) {
        const auto * pt = reinterpret_cast<const uint8_t *>(state.tombstoned_pools.data());
        blob.insert(blob.end(), pt, pt + n_tombs * sizeof(uint32_t));
    }

    const uint64_t payload_bytes = blob.size();
    const size_t   total_aligned = align_up(sizeof(uint64_t) + blob.size(), cfg_.page_align_bytes);
    aligned_buffer out_buf(cfg_.page_align_bytes, total_aligned);
    if (!out_buf.ptr) {
        err = "hkv-l4: aligned buffer allocation failed";
        return false;
    }
    std::memcpy(out_buf.ptr, &payload_bytes, sizeof(uint64_t));
    std::memcpy(out_buf.ptr + sizeof(uint64_t), blob.data(), blob.size());
    if (total_aligned > sizeof(uint64_t) + blob.size()) {
        std::memset(out_buf.ptr + sizeof(uint64_t) + blob.size(), 0, total_aligned - (sizeof(uint64_t) + blob.size()));
    }

    const fs::path dst = fs::path(cfg_.l4_dir) / ("hot_state_" + std::to_string(state.segment_id) + ".bin");
    const fs::path tmp = dst.string() + ".tmp";

#if defined(__linux__) || defined(__APPLE__)
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        err = "hkv-l4: failed to open " + tmp.string();
        return false;
    }
    const bool ok = pwrite_all(fd, out_buf.ptr, total_aligned, 0) && (::fsync(fd) == 0);
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), dst.c_str()) != 0) {
        ::unlink(tmp.c_str());
        err = "hkv-l4: failed writing v1 compat " + dst.string();
        return false;
    }
    return true;
#else
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        err = "hkv-l4: failed to open " + tmp.string();
        return false;
    }
    f.write(reinterpret_cast<const char *>(out_buf.ptr), (std::streamsize) total_aligned);
    f.flush();
    const bool write_ok = f.good();
    f.close();
    std::error_code ec;
    if (!write_ok) {
        fs::remove(tmp, ec);
        err = "hkv-l4: failed writing v1 compat " + dst.string();
        return false;
    }
    fs::rename(tmp, dst, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        err = "hkv-l4: failed renaming v1 compat " + dst.string();
        return false;
    }
    return true;
#endif
}

bool llama_hkv_l4_store::decode_hot_state_ssm(
        const llama_hkv_l4_hot_state & state,
        std::vector<float> &           out_f32) {
    out_f32.clear();
    if (state.deltanet_ssm.empty()) {
        return true;
    }
    if (llama_statequant_is_blob(state.deltanet_ssm.data(), state.deltanet_ssm.size())) {
        llama_statequant_state st;
        if (!llama_statequant_deserialize(state.deltanet_ssm.data(), state.deltanet_ssm.size(), st)) {
            return false;
        }
        out_f32.resize(static_cast<size_t>(st.H) * st.K * st.V);
        return llama_statequant_decode(st, out_f32.data());
    }
    if ((state.deltanet_ssm.size() % sizeof(float)) != 0) {
        return false;
    }
    const size_t n_floats = state.deltanet_ssm.size() / sizeof(float);
    out_f32.resize(n_floats);
    std::memcpy(out_f32.data(), state.deltanet_ssm.data(), state.deltanet_ssm.size());
    return true;
}

bool llama_hkv_l4_store::load_hot_state(
        uint64_t                      segment_id,
        llama_hkv_l4_hot_state & out_state,
        std::string &                 err) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (cfg_.l4_dir.empty()) {
        err = "hkv-l4: l4_dir is not configured";
        return false;
    }

    const fs::path src = fs::path(cfg_.l4_dir) / ("hot_state_" + std::to_string(segment_id) + ".bin");
    std::error_code ec;
    if (!fs::is_regular_file(src, ec)) {
        err = "hkv-l4: missing hot state file " + src.string();
        return false;
    }
    const size_t file_sz = static_cast<size_t>(fs::file_size(src, ec));
    if (ec || file_sz < cfg_.page_align_bytes) {
        err = "hkv-l4: invalid hot state file size";
        return false;
    }

    const size_t read_sz = align_up(file_sz, cfg_.page_align_bytes);
    aligned_buffer in_buf(cfg_.page_align_bytes, read_sz);
    if (!in_buf.ptr) {
        err = "hkv-l4: aligned read buffer allocation failed";
        return false;
    }

#if defined(__linux__) || defined(__APPLE__)
    int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    if (o_direct_active_ && (file_sz % cfg_.page_align_bytes) == 0) {
        flags |= O_DIRECT;
    }
#endif
    int fd = ::open(src.c_str(), flags);
    if (fd < 0) {
        fd = ::open(src.c_str(), O_RDONLY);
    }
    if (fd < 0) {
        err = "hkv-l4: failed to open " + src.string();
        return false;
    }
    const bool ok = pread_all(fd, in_buf.ptr, file_sz, 0);
    ::close(fd);
    if (!ok) {
        err = "hkv-l4: single-read pread failed on " + src.string();
        return false;
    }
#else
    std::ifstream f(src, std::ios::binary);
    if (!f.is_open()) {
        err = "hkv-l4: failed to open " + src.string();
        return false;
    }
    f.read(reinterpret_cast<char *>(in_buf.ptr), (std::streamsize) file_sz);
#endif

    uint64_t payload_bytes = 0;
    std::memcpy(&payload_bytes, in_buf.ptr, sizeof(uint64_t));
    if (file_sz < sizeof(uint64_t) || payload_bytes > file_sz - sizeof(uint64_t)) {
        err = "hkv-l4: corrupt hot state payload length";
        return false;
    }

    const uint8_t * p = in_buf.ptr + sizeof(uint64_t);
    size_t          n = static_cast<size_t>(payload_bytes);
    size_t          off = 0;

    uint32_t magic = 0, version = 0, dtype_u32 = 0;
    if (!read_pod(p, n, off, magic) || !read_pod(p, n, off, version)) {
        err = "hkv-l4: corrupt hot state header";
        return false;
    }

    const bool is_v2 = (magic == kHotStateMagicSlhs && version == kHotStateVersionV2);
    const bool is_v1 = ((magic == kHotStateMagicSlhs || magic == kHotStateMagicV1Legacy) && version == kHotStateVersionV1);
    if (!is_v2 && !is_v1) {
        err = "hkv-l4: unsupported hot state magic/version";
        return false;
    }

    out_state = llama_hkv_l4_hot_state{};
    out_state.format_version = version;

    if (is_v2) {
        if (n < sizeof(uint32_t) * 8u) {
            err = "hkv-l4: truncated SLHS v2 payload";
            return false;
        }
        uint32_t stored_crc = 0;
        std::memcpy(&stored_crc, p + n - sizeof(uint32_t), sizeof(uint32_t));
        const uint32_t calc_crc = llama_statequant_crc32(p, n - sizeof(uint32_t));
        if (stored_crc != calc_crc) {
            err = "hkv-l4: SLHS v2 CRC32 mismatch (corrupt hot_state.bin)";
            return false;
        }
        out_state.payload_crc32 = stored_crc;
        n -= sizeof(uint32_t);
    }

    if (!read_pod(p, n, off, out_state.segment_id) ||
        !read_pod(p, n, off, out_state.parent_segment_id) ||
        !read_pod(p, n, off, out_state.n_tokens) ||
        !read_pod(p, n, off, out_state.n_pools) ||
        !read_pod(p, n, off, dtype_u32)) {
        err = "hkv-l4: corrupt hot state header fields";
        return false;
    }
    out_state.page_dtype = static_cast<llama_hkv_page_dtype>(dtype_u32);

    if (is_v2) {
        uint32_t sq_mode_u32 = 0;
        if (!read_pod(p, n, off, sq_mode_u32) ||
            !read_pod(p, n, off, out_state.ssm_heads) ||
            !read_pod(p, n, off, out_state.ssm_k_dim) ||
            !read_pod(p, n, off, out_state.ssm_v_dim) ||
            !read_pod(p, n, off, out_state.ssm_raw_bytes)) {
            err = "hkv-l4: corrupt SLHS v2 StateQuant header";
            return false;
        }
        out_state.statequant_mode = static_cast<llama_statequant_mode>(sq_mode_u32);
    } else {
        out_state.statequant_mode = LLAMA_STATEQUANT_OFF;
    }

    static constexpr uint64_t kMaxHotStateBlobBytes  = 2ULL << 30; // 2 GiB cap per section
    static constexpr uint32_t kMaxHotStateBoxes      = 1u << 20;   // 1M super-boxes cap
    static constexpr uint32_t kMaxHotStateBoxDim     = 16384u;
    static constexpr uint32_t kMaxHotStateTombstones = 1u << 22;

    uint64_t ssm_sz = 0, anc_sz = 0, tai_sz = 0;
    if (!read_pod(p, n, off, ssm_sz) || !read_pod(p, n, off, anc_sz) || !read_pod(p, n, off, tai_sz)) {
        err = "hkv-l4: corrupt hot state blob sizes";
        return false;
    }
    if (ssm_sz > kMaxHotStateBlobBytes || anc_sz > kMaxHotStateBlobBytes || tai_sz > kMaxHotStateBlobBytes ||
        (anc_sz % 4u) != 0u || (tai_sz % 4u) != 0u) {
        err = "hkv-l4: invalid hot state blob size or alignment";
        return false;
    }
    if (ssm_sz > static_cast<uint64_t>(n - off)) {
        err = "hkv-l4: corrupt hot state ssm blob size";
        return false;
    }
    out_state.deltanet_ssm.assign(p + off, p + off + static_cast<size_t>(ssm_sz));
    off += static_cast<size_t>(ssm_sz);

    if (anc_sz > static_cast<uint64_t>(n - off)) {
        err = "hkv-l4: corrupt hot state anchor blob size";
        return false;
    }
    out_state.anchor_kv.assign(p + off, p + off + static_cast<size_t>(anc_sz));
    off += static_cast<size_t>(anc_sz);

    if (tai_sz > static_cast<uint64_t>(n - off)) {
        err = "hkv-l4: corrupt hot state tail blob size";
        return false;
    }
    out_state.tail_kv.assign(p + off, p + off + static_cast<size_t>(tai_sz));
    off += static_cast<size_t>(tai_sz);

    if (!is_v2) {
        out_state.ssm_raw_bytes = ssm_sz;
    } else if (out_state.statequant_mode != LLAMA_STATEQUANT_OFF &&
               cfg_.auto_decompress_ssm_on_load &&
               llama_statequant_is_blob(out_state.deltanet_ssm.data(), out_state.deltanet_ssm.size())) {
        std::vector<float> decoded_f32;
        if (!decode_hot_state_ssm(out_state, decoded_f32)) {
            err = "hkv-l4: failed to decode StateQuant SSM payload in SLHS v2";
            return false;
        }
        out_state.deltanet_ssm.resize(decoded_f32.size() * sizeof(float));
        std::memcpy(out_state.deltanet_ssm.data(), decoded_f32.data(), out_state.deltanet_ssm.size());
    }

    uint32_t n_boxes = 0;
    constexpr size_t kMinBoxHdrBytes = sizeof(uint64_t) + 5u * sizeof(uint32_t);
    if (!read_pod(p, n, off, n_boxes) || n_boxes > kMaxHotStateBoxes || n_boxes > (n - off) / kMinBoxHdrBytes) {
        err = "hkv-l4: corrupt DC-Box count";
        return false;
    }
    out_state.super_boxes.resize(n_boxes);
    for (uint32_t i = 0; i < n_boxes; ++i) {
        auto & b = out_state.super_boxes[i];
        if (!read_pod(p, n, off, b.segment_id) ||
            !read_pod(p, n, off, b.layer_idx) ||
            !read_pod(p, n, off, b.box_idx) ||
            !read_pod(p, n, off, b.pool_start) ||
            !read_pod(p, n, off, b.pool_count) ||
            !read_pod(p, n, off, b.dim) ||
            b.dim > kMaxHotStateBoxDim ||
            b.dim > (n - off) / (2u * sizeof(float))) {
            err = "hkv-l4: corrupt DC-Box entry";
            return false;
        }
        b.k_min.resize(b.dim);
        b.k_max.resize(b.dim);
        if (b.dim > 0) {
            std::memcpy(b.k_min.data(), p + off, b.dim * sizeof(float)); off += b.dim * sizeof(float);
            std::memcpy(b.k_max.data(), p + off, b.dim * sizeof(float)); off += b.dim * sizeof(float);
        }
    }

    uint32_t n_tombs = 0;
    if (!read_pod(p, n, off, n_tombs) || n_tombs > kMaxHotStateTombstones || n_tombs > (n - off) / sizeof(uint32_t)) {
        err = "hkv-l4: corrupt tombstone array";
        return false;
    }
    out_state.tombstoned_pools.resize(n_tombs);
    if (n_tombs > 0) {
        std::memcpy(out_state.tombstoned_pools.data(), p + off, n_tombs * sizeof(uint32_t));
    }

    // Commit parsed metadata into live store only after the entire blob validates cleanly.
    for (const auto & b : out_state.super_boxes) {
        dc_boxes_[{ b.segment_id, b.layer_idx, b.box_idx }] = b;
    }
    if (n_tombs > 0) {
        auto & set = seg_tombstones_[out_state.segment_id];
        set.insert(out_state.tombstoned_pools.begin(), out_state.tombstoned_pools.end());
    }
    if (out_state.parent_segment_id != 0) {
        seg_parents_[out_state.segment_id] = out_state.parent_segment_id;
    }
    return true;
}

llama_hkv_l4_stats llama_hkv_l4_store::get_stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    llama_hkv_l4_stats st;
    st.l4_online            = l4_online_;
    st.o_direct_active      = o_direct_active_;
    st.io_uring_active      = io_uring_active_;
    st.l2_active_vram_bytes = pinned_vram_bytes_ + l2_pages_bytes_;
    st.l2_budget_bytes      = cfg_.l2_vram_budget_bytes;
    st.l3_resident_bytes    = l3_pages_bytes_;
    st.l3_budget_bytes      = cfg_.l3_host_budget_bytes;
    st.l4_disk_bytes        = static_cast<size_t>(l4_write_cursor_);
    st.l2_page_count        = l2_lru_.size();
    st.l3_page_count        = l3_lru_.size();
    st.l4_page_count        = l4_dir_map_.size();
    st.dc_box_count         = dc_boxes_.size();
    size_t n_tombs = 0;
    for (const auto & [seg, s] : seg_tombstones_) {
        (void) seg;
        n_tombs += s.size();
    }
    st.tombstone_count      = n_tombs;
    st.l2_hits              = l2_hits_;
    st.l3_hits              = l3_hits_;
    st.l4_hits              = l4_hits_;
    st.l4_pread_calls       = l4_pread_calls_;
    st.l4_pages_coalesced   = l4_pages_coalesced_;
    st.io_uring_batches     = io_uring_batches_;
    st.io_uring_ops         = io_uring_ops_;
    st.l2_evictions         = l2_evictions_;
    st.l3_evictions         = l3_evictions_;
    st.dc_boxes_pruned          = dc_boxes_pruned_;
    st.dc_boxes_evaluated       = dc_boxes_evaluated_;
    st.hot_state_ssm_raw_bytes  = hot_state_ssm_raw_bytes_;
    st.hot_state_ssm_disk_bytes = hot_state_ssm_disk_bytes_;
    return st;
}

llama_hkv_l4_config llama_hkv_l4_store::get_config() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return cfg_;
}
