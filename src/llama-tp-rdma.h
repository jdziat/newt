#pragma once

// Optional libibverbs RDMA full-mesh fast path for llama-tp (USB4 / thunderbolt-ibverbs & RoCE).
// Activated at runtime when LLAMA_TP_RDMA=1 and built with LLAMA_HAVE_IBVERBS.
// Falls back cleanly to TCP mesh if RDMA devices are unavailable or handshake fails.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#ifdef LLAMA_HAVE_IBVERBS
#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

struct tp_rdma_mesh {
    static constexpr size_t   kSlotBytes = 512u * 1024u; // 512 KiB per double-buffer slot (covers up to M=128 F16)
    static constexpr uint32_t kRqDepth   = 32u;

    bool     active  = false;
    int      rank    = 0;
    int      n_ranks = 1;
    uint32_t seq     = 0;
    std::string err;

#ifdef LLAMA_HAVE_IBVERBS
    struct peer_ep {
        int             peer_rank = -1;
        std::string     dev_name;
        ibv_context *   ctx   = nullptr;
        ibv_pd *        pd    = nullptr;
        ibv_cq *        cq    = nullptr;
        ibv_qp *        qp    = nullptr;
        ibv_mr *        mr    = nullptr;
        uint8_t *       buf   = nullptr; // layout: [tx0 | tx1 | rx0 | rx1], 4 * kSlotBytes
        uint32_t        max_inline = 0;
        uint8_t         gid_idx    = 0;
        ibv_mtu         mtu        = IBV_MTU_4096;
        uint32_t        local_psn  = 0;
        uint64_t        remote_rx_addr = 0;
        uint32_t        remote_rkey    = 0;
        bool            connected      = false;

        uint8_t * tx_slot(int s) const { return buf + (size_t) (s & 1) * kSlotBytes; }
        uint8_t * rx_slot(int s) const { return buf + (size_t) (2 + (s & 1)) * kSlotBytes; }

        void destroy() {
            if (qp)  { ibv_destroy_qp(qp);  qp  = nullptr; }
            if (cq)  { ibv_destroy_cq(cq);  cq  = nullptr; }
            if (mr)  { ibv_dereg_mr(mr);    mr  = nullptr; }
            if (pd)  { ibv_dealloc_pd(pd);  pd  = nullptr; }
            if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
            if (buf) { free(buf);           buf = nullptr; }
            connected = false;
        }
    };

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

    std::vector<peer_ep> peers; // size n_ranks - 1

    ~tp_rdma_mesh() { shutdown(); }

    void shutdown() {
        for (auto & p : peers) {
            p.destroy();
        }
        peers.clear();
        active = false;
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
        // Prefer non-zero IPv4-mapped / RoCEv2 GID (index 1 is standard on thunderbolt_ibverbs), fall back to first non-zero
        int first_nz = -1;
        for (int i = 0; i < gid_table_len; ++i) {
            ibv_gid g{};
            if (ibv_query_gid(ctx, port, i, &g) != 0) continue;
            bool nz = false;
            for (int b = 0; b < 16; ++b) {
                if (g.raw[b] != 0) { nz = true; break; }
            }
            if (!nz) continue;
            if (first_nz < 0) first_nz = i;
            if (i == 1) {
                *out_gid = g;
                return i;
            }
        }
        if (first_nz >= 0 && ibv_query_gid(ctx, port, first_nz, out_gid) == 0) {
            return first_nz;
        }
        memset(out_gid, 0, sizeof(*out_gid));
        return 0;
    }

    static bool post_empty_recv(peer_ep & ep) {
        ibv_recv_wr wr{};
        ibv_recv_wr * bad = nullptr;
        wr.wr_id   = 0x2000ull;
        wr.sg_list = nullptr;
        wr.num_sge = 0;
        return ibv_post_recv(ep.qp, &wr, &bad) == 0;
    }

    // Exchange wire_info with each peer via caller-provided TCP exchange callback:
    //   exchange_fn(peer_rank, send_buf, recv_buf, nbytes) -> bool
    bool init(int rank_, int n_ranks_,
              const std::function<bool(int, const void *, void *, size_t)> & exchange_fn) {
        shutdown();
        rank    = rank_;
        n_ranks = n_ranks_;
        if (n_ranks < 2 || n_ranks > 3) {
            return false;
        }
        const char * en = std::getenv("LLAMA_TP_RDMA");
        if (!en || en[0] != '1') {
            return false;
        }

        int num_dev = 0;
        ibv_device ** devs = ibv_get_device_list(&num_dev);
        if (!devs || num_dev <= 0) {
            err = "no ibverbs devices found";
            return false;
        }

        // Collect candidate usb4_rdma* devices (or any active device if explicitly named)
        std::vector<int> auto_devs;
        for (int i = 0; i < num_dev; ++i) {
            const char * nm = ibv_get_device_name(devs[i]);
            if (nm && (strncmp(nm, "usb4_rdma", 9) == 0 || strncmp(nm, "mlx5_", 5) == 0)) {
                auto_devs.push_back(i);
            }
        }

        int auto_cursor = 0;
        bool ok = true;
        for (int pr = 0; pr < n_ranks; ++pr) {
            if (pr == rank) continue;
            peer_ep ep;
            ep.peer_rank = pr;

            std::string want = parse_dev_for_peer(pr);
            ibv_device * chosen = nullptr;
            if (!want.empty()) {
                for (int i = 0; i < num_dev; ++i) {
                    const char * nm = ibv_get_device_name(devs[i]);
                    if (nm && want == nm) {
                        chosen = devs[i];
                        ep.dev_name = nm;
                        break;
                    }
                }
            } else if (auto_cursor < (int) auto_devs.size()) {
                chosen = devs[auto_devs[auto_cursor++]];
                ep.dev_name = ibv_get_device_name(chosen);
            } else if (!auto_devs.empty()) {
                chosen = devs[auto_devs[0]];
                ep.dev_name = ibv_get_device_name(chosen);
            }
            if (!chosen) {
                err = "no RDMA device for peer rank " + std::to_string(pr) + (want.empty() ? "" : (" (" + want + ")"));
                ok = false;
                break;
            }

            ep.ctx = ibv_open_device(chosen);
            if (!ep.ctx) { err = "ibv_open_device(" + ep.dev_name + ") failed"; ok = false; break; }

            ibv_port_attr pattr{};
            if (ibv_query_port(ep.ctx, 1, &pattr) != 0) {
                err = "ibv_query_port(" + ep.dev_name + ") failed";
                ep.destroy(); ok = false; break;
            }
            ep.mtu = pattr.active_mtu ? pattr.active_mtu : IBV_MTU_4096;

            ep.pd = ibv_alloc_pd(ep.ctx);
            ep.cq = ibv_create_cq(ep.ctx, 128, nullptr, nullptr, 0);
            if (!ep.pd || !ep.cq) {
                err = "ibv_alloc_pd/create_cq(" + ep.dev_name + ") failed";
                ep.destroy(); ok = false; break;
            }

            const size_t total_bytes = 4u * kSlotBytes;
            if (posix_memalign((void **) &ep.buf, 4096, total_bytes) != 0 || !ep.buf) {
                err = "posix_memalign failed";
                ep.destroy(); ok = false; break;
            }
            memset(ep.buf, 0, total_bytes);
            ep.mr = ibv_reg_mr(ep.pd, ep.buf, total_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            if (!ep.mr) {
                err = "ibv_reg_mr(" + ep.dev_name + ") failed";
                ep.destroy(); ok = false; break;
            }

            ibv_qp_init_attr qia{};
            qia.send_cq = ep.cq;
            qia.recv_cq = ep.cq;
            qia.qp_type = IBV_QPT_RC;
            qia.sq_sig_all = 0;
            qia.cap.max_send_wr  = 32;
            qia.cap.max_recv_wr  = kRqDepth;
            qia.cap.max_send_sge = 1;
            qia.cap.max_recv_sge = 1;
            qia.cap.max_inline_data = 256;
            ep.qp = ibv_create_qp(ep.pd, &qia);
            if (!ep.qp) {
                qia.cap.max_inline_data = 0;
                ep.qp = ibv_create_qp(ep.pd, &qia);
            }
            if (!ep.qp) {
                err = "ibv_create_qp(" + ep.dev_name + ") failed";
                ep.destroy(); ok = false; break;
            }
            ep.max_inline = qia.cap.max_inline_data;

            ibv_qp_attr qa{};
            qa.qp_state        = IBV_QPS_INIT;
            qa.pkey_index      = 0;
            qa.port_num        = 1;
            qa.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
            if (ibv_modify_qp(ep.qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                err = "ibv_modify_qp(INIT) failed on " + ep.dev_name;
                ep.destroy(); ok = false; break;
            }

            for (uint32_t i = 0; i < kRqDepth; ++i) {
                if (!post_empty_recv(ep)) {
                    err = "ibv_post_recv init failed";
                    ep.destroy(); ok = false; break;
                }
            }
            if (!ok) break;

            ibv_gid my_gid{};
            ep.gid_idx   = (uint8_t) pick_gid_index(ep.ctx, 1, std::max(1, pattr.gid_tbl_len), &my_gid);
            ep.local_psn = (uint32_t) (0x123400u + (uint32_t) rank * 17u + (uint32_t) pr);

            wire_info local_w{};
            local_w.magic   = 0x52444d41u; // "RDMA"
            local_w.qpn     = ep.qp->qp_num;
            local_w.psn     = ep.local_psn;
            local_w.rkey    = ep.mr->rkey;
            local_w.lid     = pattr.lid;
            local_w.gid_idx = ep.gid_idx;
            local_w.rx_addr = (uint64_t) (uintptr_t) ep.rx_slot(0);
            memcpy(local_w.gid, my_gid.raw, 16);

            wire_info remote_w{};
            if (!exchange_fn(pr, &local_w, &remote_w, sizeof(wire_info)) || remote_w.magic != 0x52444d41u) {
                err = "RDMA wire_info exchange failed with rank " + std::to_string(pr);
                ep.destroy(); ok = false; break;
            }
            ep.remote_rx_addr = remote_w.rx_addr;
            ep.remote_rkey    = remote_w.rkey;

            ibv_qp_attr rtr{};
            rtr.qp_state              = IBV_QPS_RTR;
            rtr.path_mtu              = ep.mtu;
            rtr.dest_qp_num           = remote_w.qpn;
            rtr.rq_psn                = remote_w.psn;
            rtr.max_dest_rd_atomic    = 1;
            rtr.min_rnr_timer         = 12;
            rtr.ah_attr.is_global     = 1;
            rtr.ah_attr.dlid          = (uint16_t) remote_w.lid;
            rtr.ah_attr.sl            = 0;
            rtr.ah_attr.src_path_bits = 0;
            rtr.ah_attr.port_num      = 1;
            rtr.ah_attr.grh.sgid_index = ep.gid_idx;
            rtr.ah_attr.grh.hop_limit  = 1;
            memcpy(rtr.ah_attr.grh.dgid.raw, remote_w.gid, 16);

            if (ibv_modify_qp(ep.qp, &rtr,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                    IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                err = "ibv_modify_qp(RTR) failed on " + ep.dev_name + " -> rank " + std::to_string(pr);
                ep.destroy(); ok = false; break;
            }

            ibv_qp_attr rts{};
            rts.qp_state      = IBV_QPS_RTS;
            rts.timeout       = 14;
            rts.retry_cnt     = 7;
            rts.rnr_retry     = 7;
            rts.sq_psn        = ep.local_psn;
            rts.max_rd_atomic = 1;
            if (ibv_modify_qp(ep.qp, &rts,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                    IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                err = "ibv_modify_qp(RTS) failed on " + ep.dev_name + " -> rank " + std::to_string(pr);
                ep.destroy(); ok = false; break;
            }

            ep.connected = true;
            peers.push_back(ep);
        }

        ibv_free_device_list(devs);
        if (!ok) {
            shutdown();
            return false;
        }

        // Barrier over TCP so every peer has transitioned to RTS before any RDMA_WRITE is posted
        for (size_t i = 0; i < peers.size(); ++i) {
            const uint32_t ready_tx = 0x52454144u; // "READ"
            uint32_t       ready_rx = 0;
            if (!exchange_fn(peers[i].peer_rank, &ready_tx, &ready_rx, sizeof(ready_tx)) || ready_rx != ready_tx) {
                err = "RDMA RTS ready barrier failed with rank " + std::to_string(peers[i].peer_rank);
                shutdown();
                return false;
            }
        }

        // 64-byte self-test across all peers to prove data plane works before enabling
        uint16_t dummy_in[32];
        for (int i = 0; i < 32; ++i) dummy_in[i] = (uint16_t) (0x3c00u + rank);
        const uint16_t * rx_ptrs[3] = { nullptr, nullptr, nullptr };
        if (!exchange_f16(dummy_in, sizeof(dummy_in), rx_ptrs, 2000000)) {
            err = "RDMA 64B self-test failed: " + err;
            shutdown();
            return false;
        }
        active = true;
        fprintf(stderr, "[tp rank %d] USB4 RDMA mesh enabled (%zu peer QPs, slot=%zu KiB)\n",
                rank, peers.size(), kSlotBytes / 1024u);
        return true;
    }

    // Exchange `nb` bytes (<= kSlotBytes) with all peers via RDMA_WRITE_WITH_IMM.
    // On success, out_ptrs[r] points to rank r's data (in for self, rx_slot for peers).
    bool exchange_f16(const uint16_t * in, size_t nb, const uint16_t * out_ptrs[3], int64_t timeout_us) {
        if (nb > kSlotBytes || peers.empty()) {
            return false;
        }
        const uint32_t s_id = ++seq;
        const int      slot = (int) (s_id & 1u);
        const uint32_t imm  = htonl(s_id);
        const size_t   np   = peers.size();

        for (size_t i = 0; i < np; ++i) {
            peer_ep & ep = peers[i];
            uint8_t * tx = ep.tx_slot(slot);
            memcpy(tx, in, nb);

            ibv_sge sge{};
            sge.addr   = (uint64_t) (uintptr_t) tx;
            sge.length = (uint32_t) nb;
            sge.lkey   = ep.mr->lkey;

            ibv_send_wr wr{};
            ibv_send_wr * bad = nullptr;
            wr.wr_id      = 0x1000ull | i;
            wr.sg_list    = &sge;
            wr.num_sge    = 1;
            wr.opcode     = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.imm_data   = imm;
            wr.send_flags = (uint32_t) IBV_SEND_SIGNALED | (nb <= ep.max_inline ? (uint32_t) IBV_SEND_INLINE : 0u);
            wr.wr.rdma.remote_addr = ep.remote_rx_addr + (uint64_t) slot * kSlotBytes;
            wr.wr.rdma.rkey        = ep.remote_rkey;

            if (ibv_post_send(ep.qp, &wr, &bad) != 0) {
                err = "ibv_post_send failed on " + ep.dev_name;
                return false;
            }
        }

        bool send_done[2] = { false, false };
        bool recv_done[2] = { false, false };
        size_t rem = np * 2;
        int64_t spins = 0;
        const int64_t max_spins = std::max<int64_t>(1000000, timeout_us * 50);

        while (rem > 0) {
            for (size_t i = 0; i < np; ++i) {
                if (send_done[i] && recv_done[i]) continue;
                ibv_wc wcs[4];
                const int nwc = ibv_poll_cq(peers[i].cq, 4, wcs);
                if (nwc < 0) {
                    err = "ibv_poll_cq error on " + peers[i].dev_name;
                    return false;
                }
                for (int w = 0; w < nwc; ++w) {
                    if (wcs[w].status != IBV_WC_SUCCESS) {
                        err = "ibv_wc failed status=" + std::to_string((int) wcs[w].status) + " on " + peers[i].dev_name;
                        return false;
                    }
                    if (wcs[w].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                        if (!post_empty_recv(peers[i])) {
                            err = "ibv_post_recv refill failed";
                            return false;
                        }
                        const uint32_t got_imm = ntohl(wcs[w].imm_data);
                        if (got_imm != s_id) {
                            err = "RDMA imm_data mismatch on " + peers[i].dev_name +
                                  " (expected " + std::to_string(s_id) + ", got " + std::to_string(got_imm) + ")";
                            return false;
                        }
                        if (!recv_done[i]) {
                            recv_done[i] = true;
                            rem--;
                        }
                    } else {
                        if (!send_done[i]) {
                            send_done[i] = true;
                            rem--;
                        }
                    }
                }
            }
            if (rem > 0 && ++spins > max_spins) {
                err = "RDMA exchange timeout";
                return false;
            }
        }

        out_ptrs[rank] = in;
        for (size_t i = 0; i < np; ++i) {
            out_ptrs[peers[i].peer_rank] = (const uint16_t *) peers[i].rx_slot(slot);
        }
        return true;
    }
#else
    ~tp_rdma_mesh() = default;
    void shutdown() { active = false; }
    bool init(int, int, const std::function<bool(int, const void *, void *, size_t)> &) { return false; }
    bool exchange_f16(const uint16_t *, size_t, const uint16_t *[3], int64_t) { return false; }
#endif
};
