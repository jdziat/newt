#pragma once

// Optional libibverbs RDMA full-mesh fast path for llama-tp (USB4 / thunderbolt-ibverbs & RoCE).
// Activated at runtime when LLAMA_TP_RDMA=1 and built with LLAMA_HAVE_IBVERBS.
// Falls back cleanly to TCP mesh if RDMA devices are unavailable or handshake fails.
//
// Two isolated zero-CQ RDMA planes:
//   1. AllReduce mesh plane (Rail 0, RC or UC via LLAMA_TP_RDMA_UC=1):
//      - Plain IBV_WR_RDMA_WRITE + 16-byte salted trailing sequence words in a compact 4-slot
//        L3-resident ring (256 KiB slot, 128 KiB wire chunk; ~11.7 us 3-node 4 KiB RTT on UC).
//      - Zero ibv_post_recv, zero receive CQ syscalls, periodic send CQ signaling.
//   2. Star control + broadcast plane (Rail 1 RC when dual-rail USB4 is present, else 2nd RC QP):
//      - Routes tp_comm::broadcast (tp_embed), send_to, recv_from (CMD_DECODE / REPLY / PING /
//        topk logits), and poll_readable directly over USB4 RDMA (zero LAN packets during inference).
//      - 16-slot credit-based ring (64 KiB chunks) with 16-byte header + 8-byte end-of-write
//        salted sequence trailer and amortized 8-byte inline credit ACKs every 4 slots.
//      - Adaptive spin-then-sleep receive polling (25 ms hot spin, then 100 us sleep while idle).
//
// Auto-discovers multi-cable, multi-rail USB4 topology via /sys/class/infiniband/usb4_rdma*/device
// Thunderbolt domain peer hostnames + node_guid sorting with zero manual device configuration.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#ifdef LLAMA_HAVE_IBVERBS
#include <arpa/inet.h>
#include <dirent.h>
#include <infiniband/verbs.h>
#include <limits.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#endif

struct tp_rdma_mesh {
    // AllReduce ring constants
    static constexpr size_t   kSlotBytes     = 256u * 1024u;          // 256 KiB L3-resident slot
    static constexpr size_t   kChunkBytes    = 128u * 1024u;          // 128 KiB wire chunk (avoids USB4 RX ring overflow)
    static constexpr size_t   kTrailerSize   = 16u;                   // two 64-bit salted sequence words
    static constexpr size_t   kSlotStride    = kSlotBytes + 4096u;    // page-aligned per-slot stride
    static constexpr uint32_t kNumSlots      = 4u;                    // 4-slot ring makes overwrite impossible in sync allreduce

    // Control + broadcast ring constants (star topology: rank 0 <-> workers)
    static constexpr uint32_t kCtrlSlots     = 16u;                   // 16 credits in flight
    static constexpr size_t   kCtrlChunk     = 64u * 1024u;           // 64 KiB max chunk per control/bcast WR (1-in-flight RC paced)
    static constexpr size_t   kCtrlHdrSize   = 16u;                   // { uint64_t seq0; uint32_t len; uint32_t magic; }
    static constexpr size_t   kCtrlStride    = kCtrlChunk + 4096u;    // page-aligned slot stride
    static constexpr size_t   kCtrlAckOff    = (size_t) kCtrlSlots * kCtrlStride;
    static constexpr size_t   kCtrlRingBytes = kCtrlAckOff + 4096u;   // slots + 4 KiB ack/scratch page
    static constexpr uint32_t kCtrlMagic     = 0x4354524Cu;           // "CTRL"

    static constexpr uint64_t kSalt0         = 0x9E3779B97F4A7C15ull;
    static constexpr uint64_t kSalt1         = 0xBF58476D1CE4E5B9ull;

    bool        active      = false;
    bool        ctrl_active = false;
    int         rank        = 0;
    int         n_ranks     = 1;
    uint64_t    seq         = 0;
    std::string err;

#ifdef LLAMA_HAVE_IBVERBS
    struct peer_ep {
        int             peer_rank      = -1;
        std::string     peer_host;
        std::string     dev_name;
        std::string     node_guid;
        ibv_context *   ctx            = nullptr;
        ibv_pd *        pd             = nullptr;
        ibv_cq *        cq             = nullptr;
        ibv_qp *        qp             = nullptr;
        ibv_mr *        tx_mr          = nullptr;
        ibv_mr *        rx_mr          = nullptr;
        uint8_t *       rx_buf         = nullptr; // kNumSlots * kSlotStride
        uint32_t        max_inline     = 0;
        uint8_t         gid_idx        = 0;
        ibv_mtu         mtu            = IBV_MTU_4096;
        uint32_t        local_psn      = 0;
        uint64_t        remote_rx_addr = 0;
        uint32_t        remote_rkey    = 0;
        uint32_t        unsignaled     = 0;
        uint32_t        pending_sig    = 0;
        bool            connected      = false;

        uint8_t * rx_slot(int s) const { return rx_buf + (size_t) (s & (int) (kNumSlots - 1u)) * kSlotStride; }

        void destroy() {
            if (qp)    { ibv_destroy_qp(qp);    qp    = nullptr; }
            if (cq)    { ibv_destroy_cq(cq);    cq    = nullptr; }
            if (tx_mr) { ibv_dereg_mr(tx_mr);   tx_mr = nullptr; }
            if (rx_mr) { ibv_dereg_mr(rx_mr);   rx_mr = nullptr; }
            if (pd)    { ibv_dealloc_pd(pd);    pd    = nullptr; }
            if (ctx)   { ibv_close_device(ctx); ctx   = nullptr; }
            if (rx_buf){ free(rx_buf);          rx_buf = nullptr; }
            unsignaled  = 0;
            pending_sig = 0;
            connected   = false;
        }
    };

    struct ctrl_ep {
        int             peer_rank      = -1;
        std::string     dev_name;
        std::string     node_guid;
        ibv_context *   ctx            = nullptr;
        ibv_pd *        pd             = nullptr;
        ibv_cq *        cq             = nullptr;
        ibv_qp *        qp             = nullptr;
        ibv_mr *        tx_mr          = nullptr;
        ibv_mr *        rx_mr          = nullptr;
        uint8_t *       tx_buf         = nullptr; // kCtrlRingBytes
        uint8_t *       rx_buf         = nullptr; // kCtrlRingBytes
        uint32_t        max_inline     = 0;
        uint8_t         gid_idx        = 0;
        ibv_mtu         mtu            = IBV_MTU_4096;
        uint32_t        local_psn      = 0;
        uint64_t        remote_rx_addr = 0;
        uint32_t        remote_rkey    = 0;
        uint64_t        tx_seq         = 0;
        uint64_t        rx_seq         = 0;
        uint32_t        unsignaled     = 0;
        uint32_t        pending_sig    = 0;
        int64_t         last_active_us = 0;
        bool            connected      = false;

        uint8_t *  tx_slot(int s) const     { return tx_buf + (size_t) (s & (int) (kCtrlSlots - 1u)) * kCtrlStride; }
        uint8_t *  rx_slot(int s) const     { return rx_buf + (size_t) (s & (int) (kCtrlSlots - 1u)) * kCtrlStride; }
        uint64_t * remote_ack_ptr() const   { return (uint64_t *) (rx_buf + kCtrlAckOff); }
        uint64_t * tx_ack_scratch() const   { return (uint64_t *) (tx_buf + kCtrlAckOff + 64u); }

        void destroy() {
            if (qp)    { ibv_destroy_qp(qp);    qp    = nullptr; }
            if (cq)    { ibv_destroy_cq(cq);    cq    = nullptr; }
            if (tx_mr) { ibv_dereg_mr(tx_mr);   tx_mr = nullptr; }
            if (rx_mr) { ibv_dereg_mr(rx_mr);   rx_mr = nullptr; }
            if (pd)    { ibv_dealloc_pd(pd);    pd    = nullptr; }
            if (ctx)   { ibv_close_device(ctx); ctx   = nullptr; }
            if (tx_buf){ free(tx_buf);          tx_buf = nullptr; }
            if (rx_buf){ free(rx_buf);          rx_buf = nullptr; }
            tx_seq = rx_seq = 0;
            unsignaled = pending_sig = 0;
            connected = false;
        }
    };

    struct peer_hello {
        uint32_t magic;
        char     host[60];
    };
    static_assert(sizeof(peer_hello) == 64, "tp_rdma_mesh::peer_hello size");

    struct wire_info {
        uint32_t magic;
        uint32_t qpn;
        uint32_t psn;
        uint32_t rkey;
        uint32_t lid;
        uint32_t gid_idx;
        uint64_t rx_addr;
        uint8_t  gid[16];
    };
    static_assert(sizeof(wire_info) == 48, "tp_rdma_mesh::wire_info size");

    struct usb4_dev_info {
        std::string dev_name;
        std::string peer_host;
        std::string node_guid;
    };

    uint8_t *            tx_buf       = nullptr; // shared across all AllReduce peer PDs: kNumSlots * kSlotStride
    uint32_t             sig_interval = 16u;
    bool                 use_uc       = false;
    std::vector<peer_ep> peers;                  // AllReduce mesh peers (size n_ranks - 1)
    std::vector<ctrl_ep> ctrl_peers;             // Star control + bcast peers (rank 0: workers 1..N-1; worker: rank 0)

    uint8_t * tx_slot(int s) const { return tx_buf + (size_t) (s & (int) (kNumSlots - 1u)) * kSlotStride; }
    uint16_t * next_tx_buf(size_t nb) const {
        return (active && tx_buf && nb <= kChunkBytes) ? (uint16_t *) tx_slot((int) ((seq + 1u) & (kNumSlots - 1u))) : nullptr;
    }

    ~tp_rdma_mesh() { shutdown(); }

    void shutdown() {
        for (auto & c : ctrl_peers) {
            c.destroy();
        }
        ctrl_peers.clear();
        for (auto & p : peers) {
            p.destroy();
        }
        peers.clear();
        if (tx_buf) {
            free(tx_buf);
            tx_buf = nullptr;
        }
        active      = false;
        ctrl_active = false;
    }

    static inline int64_t rdma_now_us() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration_cast<std::chrono::microseconds>(clk::now().time_since_epoch()).count();
    }

    static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }

    static std::string read_sysfs_line(const std::string & path) {
        FILE * f = fopen(path.c_str(), "r");
        if (!f) return "";
        char buf[256] = {};
        if (!fgets(buf, sizeof(buf), f)) {
            fclose(f);
            return "";
        }
        fclose(f);
        size_t len = strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ')) {
            buf[--len] = '\0';
        }
        return std::string(buf, len);
    }

    static std::string find_usb4_peer_host(const std::string & dev_name) {
        std::string dev_link = "/sys/class/infiniband/" + dev_name + "/device";
        char pci_path[PATH_MAX];
        if (!realpath(dev_link.c_str(), pci_path)) {
            return "";
        }
        DIR * pci_dir = opendir(pci_path);
        if (!pci_dir) return "";
        std::string found;
        while (dirent * de = readdir(pci_dir)) {
            if (strncmp(de->d_name, "domain", 6) != 0) continue;
            std::string dom_idx = de->d_name + 6;
            std::string root_sw = std::string(pci_path) + "/" + de->d_name + "/" + dom_idx + "-0";
            DIR * sw_dir = opendir(root_sw.c_str());
            if (!sw_dir) continue;
            const std::string prefix = dom_idx + "-";
            while (dirent * se = readdir(sw_dir)) {
                if (strncmp(se->d_name, prefix.c_str(), prefix.size()) != 0) continue;
                std::string candidate = read_sysfs_line(root_sw + "/" + se->d_name + "/device_name");
                if (!candidate.empty()) {
                    found = candidate;
                    break;
                }
            }
            closedir(sw_dir);
            if (!found.empty()) break;
        }
        closedir(pci_dir);
        return found;
    }

    static std::vector<usb4_dev_info> discover_usb4_devs(ibv_device ** devs, int num_dev) {
        std::vector<usb4_dev_info> out;
        for (int i = 0; i < num_dev; ++i) {
            const char * nm = ibv_get_device_name(devs[i]);
            if (!nm || strncmp(nm, "usb4_rdma", 9) != 0) continue;
            usb4_dev_info info;
            info.dev_name  = nm;
            info.node_guid = read_sysfs_line(std::string("/sys/class/infiniband/") + nm + "/node_guid");
            info.peer_host = find_usb4_peer_host(info.dev_name);
            out.push_back(std::move(info));
        }
        std::sort(out.begin(), out.end(), [](const usb4_dev_info & a, const usb4_dev_info & b) {
            if (a.peer_host != b.peer_host) return a.peer_host < b.peer_host;
            if (a.node_guid != b.node_guid) return a.node_guid < b.node_guid;
            return a.dev_name < b.dev_name;
        });
        return out;
    }

    static std::string parse_dev_for_peer(int peer_rank) {
        const char * env = std::getenv("LLAMA_TP_RDMA_DEVS");
        if (!env || !env[0]) {
            return "";
        }
        std::string s(env);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            if (comma == std::string::npos) comma = s.size();
            std::string tok = s.substr(pos, comma - pos);
            size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                int r = std::atoi(tok.substr(0, eq).c_str());
                if (r == peer_rank) {
                    return tok.substr(eq + 1);
                }
            }
            pos = comma + 1;
        }
        return "";
    }

    static int pick_gid_index(ibv_context * ctx, uint8_t port, int gid_table_len, ibv_gid * out_gid) {
        if (const char * e = std::getenv("LLAMA_TP_RDMA_GID_IDX")) {
            int idx = std::atoi(e);
            if (idx >= 0 && idx < gid_table_len && ibv_query_gid(ctx, port, idx, out_gid) == 0) {
                return idx;
            }
        }
        int first_nz = -1;
        int ipv4_idx = -1;
        ibv_gid ipv4_gid{};
        for (int i = 0; i < gid_table_len; ++i) {
            ibv_gid g{};
            if (ibv_query_gid(ctx, port, i, &g) != 0) continue;
            bool nz = false;
            for (int b = 0; b < 16; ++b) {
                if (g.raw[b] != 0) { nz = true; break; }
            }
            if (!nz) continue;
            if (first_nz < 0) first_nz = i;
            bool is_v4_mapped = true;
            for (int b = 0; b < 10; ++b) {
                if (g.raw[b] != 0) { is_v4_mapped = false; break; }
            }
            if (is_v4_mapped && g.raw[10] == 0xff && g.raw[11] == 0xff && ipv4_idx < 0) {
                ipv4_idx = i;
                ipv4_gid = g;
            }
        }
        if (ipv4_idx >= 0) {
            *out_gid = ipv4_gid;
            return ipv4_idx;
        }
        if (first_nz >= 0 && ibv_query_gid(ctx, port, first_nz, out_gid) == 0) {
            return first_nz;
        }
        memset(out_gid, 0, sizeof(*out_gid));
        return 0;
    }

    template <typename Ep>
    bool drain_one_send_cq(Ep & ep, int64_t max_spins) {
        int64_t spins = 0;
        while (ep.pending_sig > 0) {
            ibv_wc wc{};
            const int nwc = ibv_poll_cq(ep.cq, 1, &wc);
            if (nwc < 0) {
                err = "ibv_poll_cq error on " + ep.dev_name;
                return false;
            }
            if (nwc > 0) {
                if (wc.status != IBV_WC_SUCCESS) {
                    err = "ibv_wc failed status=" + std::to_string((int) wc.status) + " on " + ep.dev_name;
                    return false;
                }
                ep.pending_sig--;
                return true;
            }
            if (++spins > max_spins) {
                err = "RDMA send CQ drain timeout on " + ep.dev_name;
                return false;
            }
            cpu_pause();
        }
        return true;
    }

    template <typename Ep>
    bool connect_qp(Ep & ep, ibv_device * dev, uint8_t * tx_ptr, uint8_t * rx_ptr, size_t mr_bytes,
                    int pr, uint32_t psn_base, bool qp_uc,
                    const std::function<bool(int, const void *, void *, size_t)> & exchange_fn) {
        ep.ctx = ibv_open_device(dev);
        if (!ep.ctx) { err = "ibv_open_device(" + ep.dev_name + ") failed"; return false; }

        ibv_port_attr pattr{};
        if (ibv_query_port(ep.ctx, 1, &pattr) != 0) {
            err = "ibv_query_port(" + ep.dev_name + ") failed";
            ep.destroy(); return false;
        }
        ep.mtu = pattr.active_mtu ? pattr.active_mtu : IBV_MTU_4096;

        ep.pd = ibv_alloc_pd(ep.ctx);
        ep.cq = ibv_create_cq(ep.ctx, 128, nullptr, nullptr, 0);
        if (!ep.pd || !ep.cq) {
            err = "ibv_alloc_pd/create_cq(" + ep.dev_name + ") failed";
            ep.destroy(); return false;
        }

        ep.tx_mr = ibv_reg_mr(ep.pd, tx_ptr, mr_bytes, IBV_ACCESS_LOCAL_WRITE);
        ep.rx_mr = ibv_reg_mr(ep.pd, rx_ptr, mr_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!ep.tx_mr || !ep.rx_mr) {
            err = "ibv_reg_mr(" + ep.dev_name + ") failed";
            ep.destroy(); return false;
        }

        ibv_qp_init_attr qia{};
        qia.send_cq = ep.cq;
        qia.recv_cq = ep.cq;
        qia.qp_type = qp_uc ? IBV_QPT_UC : IBV_QPT_RC;
        qia.sq_sig_all = 0;
        qia.cap.max_send_wr     = 64;
        qia.cap.max_recv_wr     = 4;
        qia.cap.max_send_sge    = 1;
        qia.cap.max_recv_sge    = 1;
        qia.cap.max_inline_data = 256;
        ep.qp = ibv_create_qp(ep.pd, &qia);
        if (!ep.qp) {
            qia.cap.max_inline_data = 0;
            ep.qp = ibv_create_qp(ep.pd, &qia);
        }
        if (!ep.qp) {
            err = "ibv_create_qp(" + ep.dev_name + ") failed";
            ep.destroy(); return false;
        }
        ep.max_inline = qia.cap.max_inline_data;

        ibv_qp_attr qa{};
        qa.qp_state        = IBV_QPS_INIT;
        qa.pkey_index      = 0;
        qa.port_num        = 1;
        qa.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(ep.qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            err = "ibv_modify_qp(INIT) failed on " + ep.dev_name;
            ep.destroy(); return false;
        }

        ibv_gid my_gid{};
        ep.gid_idx   = (uint8_t) pick_gid_index(ep.ctx, 1, std::max(1, pattr.gid_tbl_len), &my_gid);
        ep.local_psn = psn_base + (uint32_t) rank * 17u + (uint32_t) pr;

        wire_info local_w{};
        local_w.magic   = 0x52444d41u;
        local_w.qpn     = ep.qp->qp_num;
        local_w.psn     = ep.local_psn;
        local_w.rkey    = ep.rx_mr->rkey;
        local_w.lid     = pattr.lid;
        local_w.gid_idx = ep.gid_idx;
        local_w.rx_addr = (uint64_t) (uintptr_t) rx_ptr;
        memcpy(local_w.gid, my_gid.raw, 16);

        wire_info remote_w{};
        if (!exchange_fn(pr, &local_w, &remote_w, sizeof(wire_info)) || remote_w.magic != 0x52444d41u) {
            err = "RDMA wire_info exchange failed with rank " + std::to_string(pr);
            ep.destroy(); return false;
        }
        ep.remote_rx_addr = remote_w.rx_addr;
        ep.remote_rkey    = remote_w.rkey;

        ibv_qp_attr rtr{};
        rtr.qp_state              = IBV_QPS_RTR;
        rtr.path_mtu              = ep.mtu;
        rtr.dest_qp_num           = remote_w.qpn;
        rtr.rq_psn                = remote_w.psn;
        rtr.ah_attr.is_global     = 1;
        rtr.ah_attr.dlid          = (uint16_t) remote_w.lid;
        rtr.ah_attr.sl            = 0;
        rtr.ah_attr.src_path_bits = 0;
        rtr.ah_attr.port_num      = 1;
        rtr.ah_attr.grh.sgid_index = ep.gid_idx;
        rtr.ah_attr.grh.hop_limit  = 1;
        memcpy(rtr.ah_attr.grh.dgid.raw, remote_w.gid, 16);

        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
        if (!qp_uc) {
            rtr.max_dest_rd_atomic = 1;
            rtr.min_rnr_timer      = 12;
            rtr_mask |= IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        }
        if (ibv_modify_qp(ep.qp, &rtr, rtr_mask) != 0) {
            err = "ibv_modify_qp(RTR) failed on " + ep.dev_name + " -> rank " + std::to_string(pr);
            ep.destroy(); return false;
        }

        ibv_qp_attr rts{};
        rts.qp_state = IBV_QPS_RTS;
        rts.sq_psn   = ep.local_psn;
        int rts_mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
        if (!qp_uc) {
            int qp_to = 10; // ~4.2 ms (4.096 us * 2^10): avoids spurious 1 ms retries while recovering 16x faster than default 14 (~67 ms)
            if (const char * te = std::getenv("LLAMA_TP_RDMA_TIMEOUT")) {
                int v = std::atoi(te);
                if (v >= 1 && v <= 20) qp_to = v;
            }
            rts.timeout       = (uint8_t) qp_to;
            rts.retry_cnt     = 7;
            rts.rnr_retry     = 7;
            rts.max_rd_atomic = 1;
            rts_mask |= IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC;
        }
        if (ibv_modify_qp(ep.qp, &rts, rts_mask) != 0) {
            err = "ibv_modify_qp(RTS) failed on " + ep.dev_name + " -> rank " + std::to_string(pr);
            ep.destroy(); return false;
        }

        ep.connected = true;
        return true;
    }

    // Exchange wire_info with each peer via caller-provided TCP exchange callback:
    //   exchange_fn(peer_rank, send_buf, recv_buf, nbytes) -> bool
    bool init(int rank_, int n_ranks_,
              const std::function<bool(int, const void *, void *, size_t)> & exchange_fn) {
        shutdown();
        rank    = rank_;
        n_ranks = n_ranks_;
        seq     = 0;
        if (n_ranks < 2 || n_ranks > 3) {
            return false;
        }
        const char * en = std::getenv("LLAMA_TP_RDMA");
        if (!en || en[0] != '1') {
            return false;
        }

        use_uc = false;
        if (const char * uce = std::getenv("LLAMA_TP_RDMA_UC")) {
            use_uc = (uce[0] == '1');
        }
        sig_interval = 16u;
        if (const char * se = std::getenv("LLAMA_TP_RDMA_SIG_INTERVAL")) {
            int v = std::atoi(se);
            if (v >= 1 && v <= 32) {
                sig_interval = (uint32_t) v;
            }
        }
        bool want_ctrl = true;
        if (const char * ce = std::getenv("LLAMA_TP_RDMA_CTRL")) {
            want_ctrl = (ce[0] != '0');
        }
        int want_rail = 0;
        if (const char * re = std::getenv("LLAMA_TP_RDMA_RAIL")) {
            want_rail = std::max(0, std::atoi(re));
        }

        int num_dev = 0;
        ibv_device ** devs = ibv_get_device_list(&num_dev);
        if (!devs || num_dev <= 0) {
            err = "no ibverbs devices found";
            return false;
        }

        const size_t ring_bytes = (size_t) kNumSlots * kSlotStride;
        if (posix_memalign((void **) &tx_buf, 4096, ring_bytes) != 0 || !tx_buf) {
            ibv_free_device_list(devs);
            err = "posix_memalign(tx_buf) failed";
            return false;
        }
        memset(tx_buf, 0, ring_bytes);

        peer_hello local_h{};
        local_h.magic = 0x484F5354u;
        if (gethostname(local_h.host, sizeof(local_h.host) - 1) != 0) {
            local_h.host[0] = '\0';
        }
        local_h.host[sizeof(local_h.host) - 1] = '\0';
        if (char * dot = strchr(local_h.host, '.')) {
            *dot = '\0';
        }

        std::vector<usb4_dev_info> usb4_devs = discover_usb4_devs(devs, num_dev);
        std::vector<int> fallback_devs;
        for (int i = 0; i < num_dev; ++i) {
            const char * nm = ibv_get_device_name(devs[i]);
            if (nm && (strncmp(nm, "usb4_rdma", 9) == 0 || strncmp(nm, "mlx5_", 5) == 0)) {
                fallback_devs.push_back(i);
            }
        }

        auto find_ibv_device = [&](const std::string & name) -> ibv_device * {
            for (int i = 0; i < num_dev; ++i) {
                const char * nm = ibv_get_device_name(devs[i]);
                if (nm && name == nm) return devs[i];
            }
            return nullptr;
        };

        int fallback_cursor = 0;
        bool ok = true;
        bool ctrl_ok = want_ctrl;
        for (int pr = 0; pr < n_ranks; ++pr) {
            if (pr == rank) continue;

            peer_hello remote_h{};
            if (!exchange_fn(pr, &local_h, &remote_h, sizeof(peer_hello)) || remote_h.magic != 0x484F5354u) {
                err = "RDMA hostname exchange failed with rank " + std::to_string(pr);
                ok = false;
                break;
            }
            remote_h.host[sizeof(remote_h.host) - 1] = '\0';

            peer_ep ep;
            ep.peer_rank = pr;
            ep.peer_host = remote_h.host;

            std::string want = parse_dev_for_peer(pr);
            std::vector<const usb4_dev_info *> matches;
            if (!ep.peer_host.empty()) {
                for (const auto & u : usb4_devs) {
                    if (u.peer_host == ep.peer_host) {
                        matches.push_back(&u);
                    }
                }
            }

            ibv_device * chosen = nullptr;
            if (!want.empty()) {
                chosen = find_ibv_device(want);
                ep.dev_name = want;
                for (const auto & u : usb4_devs) {
                    if (u.dev_name == want) { ep.node_guid = u.node_guid; break; }
                }
            } else if (!matches.empty()) {
                const usb4_dev_info * pick = matches[(size_t) std::min<int>(want_rail, (int) matches.size() - 1)];
                chosen       = find_ibv_device(pick->dev_name);
                ep.dev_name  = pick->dev_name;
                ep.node_guid = pick->node_guid;
            }
            if (!chosen && fallback_cursor < (int) fallback_devs.size()) {
                chosen = devs[fallback_devs[fallback_cursor++]];
                ep.dev_name = ibv_get_device_name(chosen);
            }
            if (!chosen) {
                err = "no RDMA device for peer rank " + std::to_string(pr) + " (" + ep.peer_host + ")";
                ok = false;
                break;
            }

            if (posix_memalign((void **) &ep.rx_buf, 4096, ring_bytes) != 0 || !ep.rx_buf) {
                err = "posix_memalign(rx_buf) failed";
                ok = false;
                break;
            }
            memset(ep.rx_buf, 0, ring_bytes);

            if (!connect_qp(ep, chosen, tx_buf, ep.rx_buf, ring_bytes, pr, 0x123400u, use_uc, exchange_fn)) {
                ok = false;
                break;
            }

            fprintf(stderr, "[tp rank %d] USB4 RDMA peer rank %d (%s) -> %s (guid=%s, QP=%s, gid=%u, sig=%u)\n",
                    rank, pr, ep.peer_host.c_str(), ep.dev_name.c_str(),
                    ep.node_guid.empty() ? "?" : ep.node_guid.c_str(),
                    use_uc ? "UC" : "RC", (unsigned) ep.gid_idx, (unsigned) sig_interval);
            peers.push_back(std::move(ep));

            // Star control + broadcast QP (rank 0 <-> worker) on dedicated Rail 1 RC (or 2nd RC QP on single-rail)
            if (ctrl_ok && (rank == 0 || pr == 0)) {
                ctrl_ep cep;
                cep.peer_rank = pr;
                ibv_device * ctrl_dev = chosen;
                cep.dev_name  = peers.back().dev_name;
                cep.node_guid = peers.back().node_guid;
                // Prefer dedicated Rail 1 for the RC control/bcast QP when dual-rail USB4 is present
                // so control/embed traffic never contends with Rail 0 AllReduce rings (LLAMA_TP_RDMA_CTRL_RAIL1=0 disables).
                const char * r1_env = std::getenv("LLAMA_TP_RDMA_CTRL_RAIL1");
                const bool   want_r1 = (!r1_env || r1_env[0] != '0');
                uint32_t my_has_r1 = (want_r1 && want.empty() && matches.size() >= 2) ? 1u : 0u;
                uint32_t rm_has_r1 = 0u;
                if (!exchange_fn(pr, &my_has_r1, &rm_has_r1, sizeof(uint32_t))) {
                    ctrl_ok = false;
                } else {
                    if (my_has_r1 && rm_has_r1) {
                        const int r1_idx = (want_rail == 0) ? 1 : 0;
                        const usb4_dev_info * r1 = matches[(size_t) r1_idx];
                        if (ibv_device * d1 = find_ibv_device(r1->dev_name)) {
                            ctrl_dev      = d1;
                            cep.dev_name  = r1->dev_name;
                            cep.node_guid = r1->node_guid;
                        }
                    }
                    if (posix_memalign((void **) &cep.tx_buf, 4096, kCtrlRingBytes) != 0 ||
                        posix_memalign((void **) &cep.rx_buf, 4096, kCtrlRingBytes) != 0) {
                        cep.destroy();
                        ctrl_ok = false;
                    } else {
                        memset(cep.tx_buf, 0, kCtrlRingBytes);
                        memset(cep.rx_buf, 0, kCtrlRingBytes);
                        cep.last_active_us = rdma_now_us();
                        // Control/broadcast plane always uses RC for guaranteed delivery with fast 1 ms retry
                        if (!connect_qp(cep, ctrl_dev, cep.tx_buf, cep.rx_buf, kCtrlRingBytes, pr, 0x246800u, /*qp_uc=*/false, exchange_fn)) {
                            ctrl_ok = false;
                        } else {
                            fprintf(stderr, "[tp rank %d] USB4 RDMA ctrl/bcast peer rank %d -> %s (guid=%s, QP=RC, slots=%u)\n",
                                    rank, pr, cep.dev_name.c_str(),
                                    cep.node_guid.empty() ? "?" : cep.node_guid.c_str(), (unsigned) kCtrlSlots);
                            ctrl_peers.push_back(std::move(cep));
                        }
                    }
                }
            }
        }

        ibv_free_device_list(devs);
        if (!ok) {
            shutdown();
            return false;
        }

        // Barrier over TCP so every peer has transitioned all QPs to RTS before any RDMA_WRITE is posted
        for (size_t i = 0; i < peers.size(); ++i) {
            const uint32_t ready_tx = 0x52454144u;
            uint32_t       ready_rx = 0;
            if (!exchange_fn(peers[i].peer_rank, &ready_tx, &ready_rx, sizeof(ready_tx)) || ready_rx != ready_tx) {
                err = "RDMA RTS ready barrier failed with rank " + std::to_string(peers[i].peer_rank);
                shutdown();
                return false;
            }
        }

        // Self-test AllReduce plane (64 B)
        uint16_t dummy_in[32];
        for (int i = 0; i < 32; ++i) dummy_in[i] = (uint16_t) (0x3c00u + (uint16_t) rank * 100u + (uint16_t) i);
        const uint16_t * rx_ptrs[3] = { nullptr, nullptr, nullptr };
        if (!exchange_f16(dummy_in, sizeof(dummy_in), rx_ptrs, 2000000)) {
            err = "RDMA 64B self-test failed: " + err;
            shutdown();
            return false;
        }
        for (size_t i = 0; i < peers.size(); ++i) {
            const int pr = peers[i].peer_rank;
            const uint16_t * got = rx_ptrs[pr];
            for (int k = 0; k < 32; ++k) {
                const uint16_t expect = (uint16_t) (0x3c00u + (uint16_t) pr * 100u + (uint16_t) k);
                if (!got || got[k] != expect) {
                    err = "RDMA 64B self-test data mismatch from rank " + std::to_string(pr);
                    shutdown();
                    return false;
                }
            }
        }

        // Self-test Control + Broadcast plane (if enabled on all ranks)
        if (ctrl_ok && ((rank == 0 && (int) ctrl_peers.size() == n_ranks - 1) || (rank != 0 && ctrl_peers.size() == 1))) {
            ctrl_active = true;
            uint64_t btest = (rank == 0) ? 0x1122334455667788ull : 0ull;
            const int64_t dl = rdma_now_us() + 2000000;
            bool ct_ok = bcast_from_0(&btest, sizeof(btest), dl, nullptr) && btest == 0x1122334455667788ull;
            if (ct_ok) {
                if (rank == 0) {
                    for (int r = 1; r < n_ranks; ++r) {
                        uint64_t got = 0;
                        if (!ctrl_recv(r, &got, sizeof(got), dl, nullptr) || got != (0xA000ull + (uint64_t) r)) {
                            ct_ok = false;
                            break;
                        }
                    }
                } else {
                    uint64_t rep = 0xA000ull + (uint64_t) rank;
                    ct_ok = ctrl_send(0, &rep, sizeof(rep), dl, nullptr);
                }
            }
            if (!ct_ok) {
                fprintf(stderr, "[tp rank %d] USB4 RDMA ctrl/bcast self-test failed (%s); keeping AllReduce RDMA only\n",
                        rank, err.c_str());
                for (auto & c : ctrl_peers) c.destroy();
                ctrl_peers.clear();
                ctrl_active = false;
            }
        }

        active = true;
        fprintf(stderr, "[tp rank %d] USB4 RDMA zero-CQ mesh enabled (%zu peer QPs, %s, ctrl/bcast=%s, slot=%zu KiB, chunk=%zu KiB, sig=%u)\n",
                rank, peers.size(), use_uc ? "UC" : "RC", ctrl_active ? "RDMA" : "TCP",
                kSlotBytes / 1024u, kChunkBytes / 1024u, (unsigned) sig_interval);
        return true;
    }

    // ---- AllReduce fast path (Rail 0) ----

    bool exchange_f16(const uint16_t * in, size_t nb, const uint16_t * out_ptrs[3], int64_t timeout_us) {
        if (nb > kSlotBytes || peers.empty()) {
            return false;
        }
        const uint64_t s_id      = ++seq;
        const int      slot      = (int) (s_id & (kNumSlots - 1u));
        const size_t   tail_off  = (nb + 7u) & ~7ull;
        const size_t   wire_len  = tail_off + kTrailerSize;
        const uint64_t expect0   = s_id ^ kSalt0;
        const uint64_t expect1   = s_id ^ kSalt1;
        const size_t   np        = peers.size();
        const int64_t  max_spins = std::max<int64_t>(2000000, timeout_us * 200);
        const uint32_t eff_sig   = (nb >= 16384u) ? 1u : sig_interval;

        uint8_t * tx = tx_slot(slot);
        if ((const uint8_t *) in != tx) {
            memcpy(tx, in, nb);
        }
        if (tail_off > nb) {
            memset(tx + nb, 0, tail_off - nb);
        }
        uint64_t * tx_tail = (uint64_t *) (tx + tail_off);
        tx_tail[0] = expect0;
        tx_tail[1] = expect1;

        for (size_t i = 0; i < np; ++i) {
            peer_ep & ep = peers[i];
            const bool do_sig = (ep.unsignaled + 1u >= eff_sig);
            if (do_sig && ep.pending_sig > 0) {
                if (!drain_one_send_cq(ep, max_spins)) {
                    return false;
                }
            }

            ibv_sge sge{};
            sge.addr   = (uint64_t) (uintptr_t) tx;
            sge.length = (uint32_t) wire_len;
            sge.lkey   = ep.tx_mr->lkey;

            ibv_send_wr wr{};
            ibv_send_wr * bad = nullptr;
            wr.wr_id      = s_id;
            wr.sg_list    = &sge;
            wr.num_sge    = 1;
            wr.opcode     = IBV_WR_RDMA_WRITE;
            wr.send_flags = (do_sig ? (uint32_t) IBV_SEND_SIGNALED : 0u)
                          | (wire_len <= ep.max_inline ? (uint32_t) IBV_SEND_INLINE : 0u);
            wr.wr.rdma.remote_addr = ep.remote_rx_addr + (uint64_t) slot * kSlotStride;
            wr.wr.rdma.rkey        = ep.remote_rkey;

            if (ibv_post_send(ep.qp, &wr, &bad) != 0) {
                err = "ibv_post_send failed on " + ep.dev_name;
                return false;
            }
            if (do_sig) {
                ep.unsignaled = 0;
                ep.pending_sig++;
            } else {
                ep.unsignaled++;
            }
        }

        const uint64_t * rx_tail[2] = { nullptr, nullptr };
        for (size_t i = 0; i < np; ++i) {
            rx_tail[i] = (const uint64_t *) (peers[i].rx_slot(slot) + tail_off);
        }

        int64_t spins = 0;
        if (np == 1) {
            while (__atomic_load_n(&rx_tail[0][1], __ATOMIC_ACQUIRE) != expect1 ||
                   __atomic_load_n(&rx_tail[0][0], __ATOMIC_ACQUIRE) != expect0) {
                if (++spins > max_spins) {
                    err = "RDMA rx poll timeout from rank " + std::to_string(peers[0].peer_rank);
                    return false;
                }
                cpu_pause();
            }
        } else {
            while (__atomic_load_n(&rx_tail[0][1], __ATOMIC_ACQUIRE) != expect1 ||
                   __atomic_load_n(&rx_tail[1][1], __ATOMIC_ACQUIRE) != expect1 ||
                   __atomic_load_n(&rx_tail[0][0], __ATOMIC_ACQUIRE) != expect0 ||
                   __atomic_load_n(&rx_tail[1][0], __ATOMIC_ACQUIRE) != expect0) {
                if (++spins > max_spins) {
                    err = "RDMA rx poll timeout (s_id=" + std::to_string(s_id) + ")";
                    return false;
                }
                cpu_pause();
            }
        }

        out_ptrs[rank] = in;
        for (size_t i = 0; i < np; ++i) {
            out_ptrs[peers[i].peer_rank] = (const uint16_t *) peers[i].rx_slot(slot);
        }
        return true;
    }

    // ---- Star Control + Broadcast fast path (Rail 1 RC) ----

    ctrl_ep * find_ctrl(int pr) {
        for (auto & c : ctrl_peers) {
            if (c.peer_rank == pr) return &c;
        }
        return nullptr;
    }

    bool ctrl_post_write(ctrl_ep & ep, uint64_t laddr, uint32_t len, uint64_t raddr, bool /*force_sig*/) {
        // Keep at most 1 RC RDMA_WRITE in flight per ctrl QP: thunderbolt_ibverbs's native RC
        // state machine drops overlapping multi-frame writes and stalls ~100 ms on retransmit.
        if (ep.pending_sig > 0) {
            if (!drain_one_send_cq(ep, 20000000)) {
                return false;
            }
        }
        ibv_sge sge{};
        sge.addr   = laddr;
        sge.length = len;
        sge.lkey   = ep.tx_mr->lkey;

        ibv_send_wr wr{};
        ibv_send_wr * bad = nullptr;
        wr.wr_id      = ep.tx_seq;
        wr.sg_list    = &sge;
        wr.num_sge    = 1;
        wr.opcode     = IBV_WR_RDMA_WRITE;
        wr.send_flags = (uint32_t) IBV_SEND_SIGNALED
                      | (len <= ep.max_inline ? (uint32_t) IBV_SEND_INLINE : 0u);
        wr.wr.rdma.remote_addr = raddr;
        wr.wr.rdma.rkey        = ep.remote_rkey;

        if (ibv_post_send(ep.qp, &wr, &bad) != 0) {
            err = "RDMA ctrl ibv_post_send failed on " + ep.dev_name;
            return false;
        }
        ep.unsignaled = 0;
        ep.pending_sig++;
        return true;
    }

    bool ctrl_send_chunk(ctrl_ep & ep, const void * data, size_t len, int64_t deadline_us, const std::atomic<bool> * aborted) {
        const uint64_t s_id = ep.tx_seq + 1u;
        // Wait for ring credit if 16 chunks are already un-acked in flight
        uint32_t spins = 0;
        while (s_id - __atomic_load_n(ep.remote_ack_ptr(), __ATOMIC_ACQUIRE) > (uint64_t) kCtrlSlots) {
            if (aborted && aborted->load(std::memory_order_relaxed)) {
                err = "aborted";
                return false;
            }
            if ((++spins & 0x3ffu) == 0 && rdma_now_us() > deadline_us) {
                err = "RDMA ctrl send credit timeout to rank " + std::to_string(ep.peer_rank);
                return false;
            }
            cpu_pause();
        }
        ep.tx_seq = s_id;
        const int    slot     = (int) ((s_id - 1u) & (kCtrlSlots - 1u));
        const size_t tail_off = (len + 7u) & ~7ull;
        const size_t wire_len = kCtrlHdrSize + tail_off + 8u;
        uint8_t *    tx       = ep.tx_slot(slot);

        *(uint64_t *) (tx + 0)  = s_id ^ kSalt0;
        *(uint32_t *) (tx + 8)  = (uint32_t) len;
        *(uint32_t *) (tx + 12) = kCtrlMagic;
        if (len > 0) {
            memcpy(tx + kCtrlHdrSize, data, len);
        }
        if (tail_off > len) {
            memset(tx + kCtrlHdrSize + len, 0, tail_off - len);
        }
        *(uint64_t *) (tx + kCtrlHdrSize + tail_off) = s_id ^ kSalt1;

        ep.last_active_us = rdma_now_us();
        const uint64_t raddr = ep.remote_rx_addr + (uint64_t) slot * kCtrlStride;
        return ctrl_post_write(ep, (uint64_t) (uintptr_t) tx, (uint32_t) wire_len, raddr, /*force_sig=*/len >= 16384u);
    }

    bool ctrl_recv_chunk(ctrl_ep & ep, void * dst, size_t len, int64_t deadline_us, const std::atomic<bool> * aborted) {
        const uint64_t   s_id     = ep.rx_seq + 1u;
        const int        slot     = (int) ((s_id - 1u) & (kCtrlSlots - 1u));
        const size_t     tail_off = (len + 7u) & ~7ull;
        const uint8_t *  rx       = ep.rx_slot(slot);
        const uint64_t * rx_hdr0  = (const uint64_t *) rx;
        const uint64_t * rx_tail  = (const uint64_t *) (rx + kCtrlHdrSize + tail_off);
        const uint64_t   expect0  = s_id ^ kSalt0;
        const uint64_t   expect1  = s_id ^ kSalt1;

        uint32_t spins = 0;
        while (__atomic_load_n(rx_tail, __ATOMIC_ACQUIRE) != expect1 ||
               __atomic_load_n(rx_hdr0, __ATOMIC_ACQUIRE) != expect0) {
            if (aborted && aborted->load(std::memory_order_relaxed)) {
                err = "aborted";
                return false;
            }
            if ((++spins & 0x3ffu) == 0) {
                const int64_t now = rdma_now_us();
                if (now > deadline_us) {
                    err = "RDMA ctrl recv timeout from rank " + std::to_string(ep.peer_rank);
                    return false;
                }
                if (now - ep.last_active_us > 25000) {
                    usleep(100);
                    continue;
                }
            }
            cpu_pause();
        }

        const uint32_t got_len   = *(const uint32_t *) (rx + 8);
        const uint32_t got_magic = *(const uint32_t *) (rx + 12);
        if (got_magic != kCtrlMagic || got_len != (uint32_t) len) {
            err = "RDMA ctrl framing mismatch from rank " + std::to_string(ep.peer_rank) +
                  " (got len=" + std::to_string(got_len) + ", expect=" + std::to_string(len) + ")";
            return false;
        }
        if (len > 0) {
            memcpy(dst, rx + kCtrlHdrSize, len);
        }
        ep.rx_seq = s_id;
        ep.last_active_us = rdma_now_us();

        // Amortized credit ACK back to sender every 4 consumed chunks (1 inline 8B write)
        if ((ep.rx_seq & 3u) == 0) {
            uint64_t * ack_p = ep.tx_ack_scratch();
            *ack_p = ep.rx_seq;
            if (!ctrl_post_write(ep, (uint64_t) (uintptr_t) ack_p, sizeof(uint64_t), ep.remote_rx_addr + kCtrlAckOff, false)) {
                return false;
            }
        }
        return true;
    }

    bool ctrl_send(int pr, const void * buf, size_t bytes, int64_t deadline_us, const std::atomic<bool> * aborted) {
        if (!ctrl_active) return false;
        ctrl_ep * ep = find_ctrl(pr);
        if (!ep) { err = "RDMA ctrl_send: no peer " + std::to_string(pr); return false; }
        if (bytes == 0) {
            return ctrl_send_chunk(*ep, nullptr, 0, deadline_us, aborted);
        }
        const uint8_t * p = (const uint8_t *) buf;
        size_t off = 0;
        while (off < bytes) {
            const size_t n = std::min(kCtrlChunk, bytes - off);
            if (!ctrl_send_chunk(*ep, p + off, n, deadline_us, aborted)) return false;
            off += n;
        }
        return true;
    }

    bool ctrl_recv(int pr, void * buf, size_t bytes, int64_t deadline_us, const std::atomic<bool> * aborted) {
        if (!ctrl_active) return false;
        ctrl_ep * ep = find_ctrl(pr);
        if (!ep) { err = "RDMA ctrl_recv: no peer " + std::to_string(pr); return false; }
        if (bytes == 0) {
            return ctrl_recv_chunk(*ep, nullptr, 0, deadline_us, aborted);
        }
        uint8_t * p = (uint8_t *) buf;
        size_t off = 0;
        while (off < bytes) {
            const size_t n = std::min(kCtrlChunk, bytes - off);
            if (!ctrl_recv_chunk(*ep, p + off, n, deadline_us, aborted)) return false;
            off += n;
        }
        return true;
    }

    bool ctrl_poll_readable(int pr, int timeout_ms, const std::atomic<bool> * aborted) {
        if (!ctrl_active) return false;
        ctrl_ep * ep = find_ctrl(pr);
        if (!ep) return false;
        const uint64_t   next_s  = ep->rx_seq + 1u;
        const int        slot    = (int) ((next_s - 1u) & (kCtrlSlots - 1u));
        const uint64_t * rx_hdr0 = (const uint64_t *) ep->rx_slot(slot);
        const uint64_t   expect0 = next_s ^ kSalt0;
        const int64_t    dl      = rdma_now_us() + (int64_t) std::max(0, timeout_ms) * 1000;
        for (;;) {
            if (aborted && aborted->load(std::memory_order_relaxed)) return true;
            if (__atomic_load_n(rx_hdr0, __ATOMIC_ACQUIRE) == expect0) return true;
            if (rdma_now_us() >= dl) return false;
            usleep(100);
        }
    }

    bool bcast_from_0(void * buf, size_t bytes, int64_t deadline_us, const std::atomic<bool> * aborted) {
        if (!ctrl_active) return false;
        if (rank != 0) {
            return ctrl_recv(0, buf, bytes, deadline_us, aborted);
        }
        if (bytes == 0) {
            for (auto & c : ctrl_peers) {
                if (!ctrl_send_chunk(c, nullptr, 0, deadline_us, aborted)) return false;
            }
            return true;
        }
        const uint8_t * p = (const uint8_t *) buf;
        size_t off = 0;
        while (off < bytes) {
            const size_t n = std::min(kCtrlChunk, bytes - off);
            for (auto & c : ctrl_peers) {
                if (!ctrl_send_chunk(c, p + off, n, deadline_us, aborted)) return false;
            }
            off += n;
        }
        return true;
    }
#else
    ~tp_rdma_mesh() = default;
    void shutdown() { active = false; ctrl_active = false; }
    bool init(int, int, const std::function<bool(int, const void *, void *, size_t)> &) { return false; }
    bool exchange_f16(const uint16_t *, size_t, const uint16_t *[3], int64_t) { return false; }
    uint16_t * next_tx_buf(size_t) const { return nullptr; }
    bool ctrl_send(int, const void *, size_t, int64_t, const std::atomic<bool> *) { return false; }
    bool ctrl_recv(int, void *, size_t, int64_t, const std::atomic<bool> *) { return false; }
    bool ctrl_poll_readable(int, int, const std::atomic<bool> *) { return false; }
    bool bcast_from_0(void *, size_t, int64_t, const std::atomic<bool> *) { return false; }
#endif
};
