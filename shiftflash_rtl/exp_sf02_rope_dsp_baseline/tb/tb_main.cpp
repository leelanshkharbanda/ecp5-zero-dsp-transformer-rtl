#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "Vdut.h"
#include "verilated.h"

namespace {

#pragma pack(push, 1)
struct Header {
    uint32_t n_override;
    uint32_t n_ctx;
    uint32_t n_pos;
    uint32_t n_heads_per_pos;
    uint32_t n_stream;
    uint32_t n_endurance;
    double k10;
};

struct OverrideRec {
    int16_t x;
    int16_t y;
    uint16_t bam16;
    int16_t gx;
    int16_t gy;
    double fx;
    double fy;
};

struct CtxRec {
    uint8_t pos_idx;
    uint8_t pair_idx;
    uint16_t bam16_q;
    uint16_t bam16_k;
    int16_t qx;
    int16_t qy;
    int16_t gqx;
    int16_t gqy;
    int16_t kx;
    int16_t ky;
    int16_t gkx;
    int16_t gky;
    double fqx;
    double fqy;
    double fkx;
    double fky;
};

struct StreamRec {
    uint8_t pair_idx;
    uint8_t flags;  // bit0=phase_adv, bit1=phase_clr, bit2=valid_in
    int16_t x;
    int16_t y;
    int16_t gx;
    int16_t gy;
    uint16_t bam16;
};

struct EnduranceRec {
    uint32_t pair_idx;
    uint32_t pos;
    int16_t x;
    int16_t y;
    int16_t gx;
    int16_t gy;
};
#pragma pack(pop)

struct ErrStats {
    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    uint64_t count = 0;

    void add(double actual, double expected) {
        double err = std::fabs(actual - expected);
        if (err > max_abs_err) max_abs_err = err;
        sum_sq_err += err * err;
        dot += actual * expected;
        norm_a += actual * actual;
        norm_b += expected * expected;
        count++;
    }

    double mse() const { return count ? (sum_sq_err / static_cast<double>(count)) : 0.0; }
    double cosine() const {
        double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        return (denom > 0.0) ? (dot / denom) : 1.0;
    }
};

void read_exact(FILE* fp, void* buf, size_t nbytes) {
    size_t got = std::fread(buf, 1, nbytes, fp);
    if (got != nbytes) {
        throw std::runtime_error("short read from python reference.py --emit-binary");
    }
}

void tick(Vdut& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

void clear_inputs(Vdut& dut) {
    dut.valid_in = 0;
    dut.x_i = 0;
    dut.y_i = 0;
    dut.pair_idx_i = 0;
    dut.phase_adv_i = 0;
    dut.phase_clr_i = 0;
    dut.use_override_i = 0;
    dut.bam16_override_i = 0;
}

void sync_reset(Vdut& dut) {
    dut.rst_n = 0;
    clear_inputs(dut);
    tick(dut);
    dut.rst_n = 1;
}

int detect_latency(Vdut& dut) {
    dut.rst_n = 0;
    clear_inputs(dut);
    for (int i = 0; i < 4; ++i) tick(dut);

    dut.rst_n = 1;
    dut.valid_in = 1;
    dut.use_override_i = 1;
    dut.bam16_override_i = 8192;
    dut.x_i = 1024;
    dut.y_i = 0;
    tick(dut);
    if (dut.valid_out) return 1;

    dut.valid_in = 0;
    for (int cyc = 2; cyc <= 64; ++cyc) {
        tick(dut);
        if (dut.valid_out) return cyc;
    }
    throw std::runtime_error("DUT never asserted valid_out within 64 cycles");
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    FILE* pipe = popen("python reference.py --emit-binary", "r");
    if (!pipe) {
        std::cerr << "Failed to invoke python reference.py --emit-binary\n";
        return 1;
    }

    Header hdr{};
    std::vector<uint32_t> positions;
    std::vector<OverrideRec> override_vecs;
    std::vector<CtxRec> ctx_vecs;
    std::vector<StreamRec> stream_vecs;
    std::vector<EnduranceRec> endurance_vecs;

    try {
        read_exact(pipe, &hdr, sizeof(hdr));
        positions.resize(hdr.n_pos);
        override_vecs.resize(hdr.n_override);
        ctx_vecs.resize(hdr.n_ctx);
        stream_vecs.resize(hdr.n_stream);
        endurance_vecs.resize(hdr.n_endurance);

        read_exact(pipe, positions.data(), positions.size() * sizeof(uint32_t));
        read_exact(pipe, override_vecs.data(), override_vecs.size() * sizeof(OverrideRec));
        read_exact(pipe, ctx_vecs.data(), ctx_vecs.size() * sizeof(CtxRec));
        read_exact(pipe, stream_vecs.data(), stream_vecs.size() * sizeof(StreamRec));
        read_exact(pipe, endurance_vecs.data(), endurance_vecs.size() * sizeof(EnduranceRec));
    } catch (const std::exception& e) {
        pclose(pipe);
        std::cerr << "Error reading golden vectors: " << e.what() << "\n";
        return 1;
    }

    int rc = pclose(pipe);
    if (rc != 0) {
        std::cerr << "reference.py exited with nonzero status " << rc << "\n";
        return 1;
    }

    Vdut dut;
    const int latency = detect_latency(dut);
    constexpr double SCALE = 1024.0;
    const double inv_k10 = 1.0 / hdr.k10;
    const double inv_k10_sq = inv_k10 * inv_k10;

    uint64_t mismatches = 0;
    uint64_t total_vectors = 0;
    bool ii1_pass = true;

    // -------------------------------------------------------------------------
    // Suite 1: Direct BAM-16 override continuous II=1 sweep (32,768 vectors)
    // -------------------------------------------------------------------------
    sync_reset(dut);
    {
        const size_t n = override_vecs.size();
        size_t out_idx = 0;
        for (size_t cyc = 0; cyc < n + static_cast<size_t>(latency); ++cyc) {
            if (cyc < n) {
                dut.valid_in = 1;
                dut.use_override_i = 1;
                dut.phase_adv_i = 0;
                dut.phase_clr_i = 0;
                dut.pair_idx_i = static_cast<uint8_t>(cyc & 31);
                dut.bam16_override_i = override_vecs[cyc].bam16;
                dut.x_i = static_cast<uint16_t>(override_vecs[cyc].x);
                dut.y_i = static_cast<uint16_t>(override_vecs[cyc].y);
            } else {
                dut.valid_in = 0;
            }
            tick(dut);

            const bool expect_valid =
                (cyc + 1 >= static_cast<size_t>(latency)) &&
                (cyc + 1 < n + static_cast<size_t>(latency));
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                ii1_pass = false;
            }
            if (dut.valid_out && out_idx < n) {
                int16_t got_x = static_cast<int16_t>(dut.x_o);
                int16_t got_y = static_cast<int16_t>(dut.y_o);
                if (got_x != override_vecs[out_idx].gx || got_y != override_vecs[out_idx].gy) {
                    mismatches++;
                }
                total_vectors++;
                out_idx++;
            }
        }
        if (out_idx != n) ii1_pass = false;
    }

    // -------------------------------------------------------------------------
    // Suite 2: 1M-Context (7 positions x 64 Q/K heads x 32 pairs = 28,672 pairs)
    // Computes exact rotated-vector FP64 metrics + QK^T/sqrt(64) with 1/K_10^2
    // -------------------------------------------------------------------------
    std::vector<ErrStats> pos_vec_stats(hdr.n_pos);
    std::vector<double> pos_qkt_max_err(hdr.n_pos, 0.0);
    std::vector<double> pos_qkt_sq_err(hdr.n_pos, 0.0);
    ErrStats agg_vec_stats;
    double agg_qkt_max_err = 0.0;
    double agg_qkt_sq_err = 0.0;
    uint64_t agg_qkt_count = 0;

    // Flatten Q and K pairs into a single continuous II=1 stream of 2 * n_ctx vectors
    const size_t n_ctx = ctx_vecs.size();
    std::vector<int16_t> got_qx(n_ctx), got_qy(n_ctx), got_kx(n_ctx), got_ky(n_ctx);

    sync_reset(dut);
    {
        const size_t total_qk = 2 * n_ctx;
        size_t out_idx = 0;
        for (size_t cyc = 0; cyc < total_qk + static_cast<size_t>(latency); ++cyc) {
            if (cyc < total_qk) {
                const size_t ridx = cyc >> 1;
                const bool is_k = (cyc & 1) != 0;
                const CtxRec& r = ctx_vecs[ridx];
                dut.valid_in = 1;
                dut.use_override_i = 1;
                dut.phase_adv_i = 0;
                dut.phase_clr_i = 0;
                dut.pair_idx_i = r.pair_idx;
                dut.bam16_override_i = is_k ? r.bam16_k : r.bam16_q;
                dut.x_i = static_cast<uint16_t>(is_k ? r.kx : r.qx);
                dut.y_i = static_cast<uint16_t>(is_k ? r.ky : r.qy);
            } else {
                dut.valid_in = 0;
            }
            tick(dut);

            const bool expect_valid =
                (cyc + 1 >= static_cast<size_t>(latency)) &&
                (cyc + 1 < total_qk + static_cast<size_t>(latency));
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                ii1_pass = false;
            }
            if (dut.valid_out && out_idx < total_qk) {
                const size_t ridx = out_idx >> 1;
                const bool is_k = (out_idx & 1) != 0;
                int16_t gx = static_cast<int16_t>(dut.x_o);
                int16_t gy = static_cast<int16_t>(dut.y_o);
                if (!is_k) {
                    got_qx[ridx] = gx;
                    got_qy[ridx] = gy;
                    if (gx != ctx_vecs[ridx].gqx || gy != ctx_vecs[ridx].gqy) mismatches++;
                } else {
                    got_kx[ridx] = gx;
                    got_ky[ridx] = gy;
                    if (gx != ctx_vecs[ridx].gkx || gy != ctx_vecs[ridx].gky) mismatches++;
                }
                total_vectors++;
                out_idx++;
            }
        }
        if (out_idx != total_qk) ii1_pass = false;
    }

    // Evaluate rotated-vector fidelity and QK^T/sqrt(64) scores per position
    const size_t pairs_per_head = 32;
    for (uint32_t p = 0; p < hdr.n_pos; ++p) {
        for (uint32_t h = 0; h < hdr.n_heads_per_pos; ++h) {
            double hw_score = 0.0;
            double fp_score = 0.0;
            const size_t base = (static_cast<size_t>(p) * hdr.n_heads_per_pos + h) * pairs_per_head;
            for (size_t k = 0; k < pairs_per_head; ++k) {
                const size_t idx = base + k;
                const CtxRec& r = ctx_vecs[idx];
                double qx_raw = static_cast<double>(got_qx[idx]) / SCALE;
                double qy_raw = static_cast<double>(got_qy[idx]) / SCALE;
                double kx_raw = static_cast<double>(got_kx[idx]) / SCALE;
                double ky_raw = static_cast<double>(got_ky[idx]) / SCALE;

                double qx_cal = qx_raw * inv_k10;
                double qy_cal = qy_raw * inv_k10;
                double kx_cal = kx_raw * inv_k10;
                double ky_cal = ky_raw * inv_k10;

                pos_vec_stats[p].add(qx_cal, r.fqx);
                pos_vec_stats[p].add(qy_cal, r.fqy);
                pos_vec_stats[p].add(kx_cal, r.fkx);
                pos_vec_stats[p].add(ky_cal, r.fky);

                agg_vec_stats.add(qx_cal, r.fqx);
                agg_vec_stats.add(qy_cal, r.fqy);
                agg_vec_stats.add(kx_cal, r.fkx);
                agg_vec_stats.add(ky_cal, r.fky);

                // Offline 1/K_10^2 folded into 1/sqrt(64) = 1/8
                hw_score += (qx_raw * kx_raw + qy_raw * ky_raw) * inv_k10_sq / 8.0;
                fp_score += (r.fqx * r.fkx + r.fqy * r.fky) / 8.0;
            }
            double se = std::fabs(hw_score - fp_score);
            if (se > pos_qkt_max_err[p]) pos_qkt_max_err[p] = se;
            pos_qkt_sq_err[p] += se * se;
            if (se > agg_qkt_max_err) agg_qkt_max_err = se;
            agg_qkt_sq_err += se * se;
            agg_qkt_count++;
        }
    }

    // -------------------------------------------------------------------------
    // Suite 3: Continuous II=1 Hardware Phase-Accumulator Streaming (67,584+ vecs)
    // Tests 2,048 continuous tokens x 32 pairs + phase_clr + Q(adv=0)/K(adv=1)
    // -------------------------------------------------------------------------
    sync_reset(dut);
    {
        const size_t n = stream_vecs.size();
        std::vector<uint8_t> exp_valid_ring(static_cast<size_t>(latency), 0);
        std::vector<int16_t> exp_gx_ring(static_cast<size_t>(latency), 0);
        std::vector<int16_t> exp_gy_ring(static_cast<size_t>(latency), 0);

        for (size_t cyc = 0; cyc < n + static_cast<size_t>(latency); ++cyc) {
            uint8_t vin = 0;
            int16_t egx = 0, egy = 0;
            if (cyc < n) {
                const StreamRec& r = stream_vecs[cyc];
                vin = (r.flags & 0x4) ? 1 : 0;
                dut.valid_in = vin;
                dut.use_override_i = 0;
                dut.phase_adv_i = (r.flags & 0x1) ? 1 : 0;
                dut.phase_clr_i = (r.flags & 0x2) ? 1 : 0;
                dut.pair_idx_i = r.pair_idx;
                dut.bam16_override_i = 0;
                dut.x_i = static_cast<uint16_t>(r.x);
                dut.y_i = static_cast<uint16_t>(r.y);
                egx = r.gx;
                egy = r.gy;
            } else {
                clear_inputs(dut);
            }
            tick(dut);

            const size_t slot = cyc % static_cast<size_t>(latency);
            // Record current input into pipeline delay queue
            // Output observed after tick(cyc) corresponds to input from tick(cyc + 1 - latency)
            exp_valid_ring[slot] = vin;
            exp_gx_ring[slot] = egx;
            exp_gy_ring[slot] = egy;

            const size_t out_slot = (cyc + 1) % static_cast<size_t>(latency);
            const bool exp_v_now = (cyc + 1 >= static_cast<size_t>(latency)) && (exp_valid_ring[out_slot] != 0);
            if (static_cast<bool>(dut.valid_out) != exp_v_now) {
                ii1_pass = false;
            }
            if (exp_v_now) {
                int16_t got_x = static_cast<int16_t>(dut.x_o);
                int16_t got_y = static_cast<int16_t>(dut.y_o);
                if (got_x != exp_gx_ring[out_slot] || got_y != exp_gy_ring[out_slot]) {
                    mismatches++;
                }
                total_vectors++;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Suite 4: Real Hardware 1,048,575-Step BAM-32 Phase-Accumulator Endurance
    // Actually clocks phase_acc for k in {0, 1, 15, 31} from pos=0 to 1,048,575!
    // -------------------------------------------------------------------------
    bool endurance_1m_pass = true;
    {
        // Group endurance_vecs by pair_idx (each has 7 sorted checkpoints)
        size_t idx = 0;
        while (idx < endurance_vecs.size()) {
            const uint32_t k = endurance_vecs[idx].pair_idx;
            size_t end = idx;
            while (end < endurance_vecs.size() && endurance_vecs[end].pair_idx == k) end++;

            sync_reset(dut);
            uint32_t cur_pos = 0;
            for (size_t c = idx; c < end; ++c) {
                const EnduranceRec& rec = endurance_vecs[c];
                // Fast-forward hardware phase_acc[k] with valid_in=1, use_override_i=0, phase_adv_i=1
                dut.valid_in = 1;
                dut.use_override_i = 0;
                dut.phase_adv_i = 1;
                dut.phase_clr_i = 0;
                dut.pair_idx_i = static_cast<uint8_t>(k);
                dut.x_i = 0;
                dut.y_i = 0;
                while (cur_pos < rec.pos) {
                    tick(dut);
                    cur_pos++;
                }
                // Now phase_acc[k] is at exact position rec.pos!
                // Inject test vector without advancing (phase_adv_i = 0), drain latency cycles
                dut.valid_in = 1;
                dut.use_override_i = 0;
                dut.phase_adv_i = 0;
                dut.pair_idx_i = static_cast<uint8_t>(k);
                dut.x_i = static_cast<uint16_t>(rec.x);
                dut.y_i = static_cast<uint16_t>(rec.y);
                tick(dut);
                dut.valid_in = 0;
                for (int d = 1; d < latency; ++d) tick(dut);

                int16_t got_x = static_cast<int16_t>(dut.x_o);
                int16_t got_y = static_cast<int16_t>(dut.y_o);
                if (!dut.valid_out || got_x != rec.gx || got_y != rec.gy) {
                    mismatches++;
                    endurance_1m_pass = false;
                }
                total_vectors++;
            }
            idx = end;
        }
    }

    // -------------------------------------------------------------------------
    // Suite 5: Mid-Stream 1-Cycle Synchronous Reset Verification
    // -------------------------------------------------------------------------
    bool reset_1cycle_pass = true;
    {
        sync_reset(dut);
        // Fill all 12 pipeline stages and advance phase_acc[0]
        for (int cyc = 0; cyc < 40; ++cyc) {
            dut.valid_in = 1;
            dut.use_override_i = 0;
            dut.phase_adv_i = 1;
            dut.phase_clr_i = 0;
            dut.pair_idx_i = 0;
            dut.x_i = 2048;
            dut.y_i = 1024;
            tick(dut);
        }
        if (!dut.valid_out) reset_1cycle_pass = false;

        // Assert rst_n = 0 for EXACTLY ONE clock cycle
        dut.rst_n = 0;
        clear_inputs(dut);
        tick(dut);
        if (dut.valid_out != 0) reset_1cycle_pass = false;

        // Release rst_n = 1 with valid_in = 0 for 20 cycles: ZERO phantom valid_out pulses!
        dut.rst_n = 1;
        for (int cyc = 0; cyc < 20; ++cyc) {
            tick(dut);
            if (dut.valid_out != 0) reset_1cycle_pass = false;
        }

        // Verify phase_acc[0] was also cleared to 0 in that single reset cycle:
        // Send (1024, 0) at pair_idx=0 with use_override_i=0 -> must equal bam16=0 CORDIC output
        dut.valid_in = 1;
        dut.use_override_i = 0;
        dut.phase_adv_i = 0;
        dut.pair_idx_i = 0;
        dut.x_i = 1024;
        dut.y_i = 0;
        tick(dut);
        dut.valid_in = 0;
        for (int d = 1; d < latency; ++d) tick(dut);
        // Check against bam16=0 override output
        int16_t post_rst_x = static_cast<int16_t>(dut.x_o);
        int16_t post_rst_y = static_cast<int16_t>(dut.y_o);
        if (!dut.valid_out) reset_1cycle_pass = false;

        dut.valid_in = 1;
        dut.use_override_i = 1;
        dut.bam16_override_i = 0;
        dut.x_i = 1024;
        dut.y_i = 0;
        tick(dut);
        dut.valid_in = 0;
        for (int d = 1; d < latency; ++d) tick(dut);
        if (post_rst_x != static_cast<int16_t>(dut.x_o) ||
            post_rst_y != static_cast<int16_t>(dut.y_o)) {
            reset_1cycle_pass = false;
        }
    }

    const bool bit_exact = (mismatches == 0);
    const double agg_qkt_rmse = agg_qkt_count ? std::sqrt(agg_qkt_sq_err / static_cast<double>(agg_qkt_count)) : 0.0;

    std::cout << std::setprecision(12);
    std::cout << "{\n";
    std::cout << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n";
    std::cout << "  \"mismatches\": " << mismatches << ",\n";
    std::cout << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n";
    std::cout << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n";
    std::cout << "  \"endurance_1m_pass\": " << (endurance_1m_pass ? "true" : "false") << ",\n";
    std::cout << "  \"latency\": " << latency << ",\n";
    std::cout << "  \"vectors_tested\": " << total_vectors << ",\n";
    std::cout << "  \"max_abs_err\": " << agg_vec_stats.max_abs_err << ",\n";
    std::cout << "  \"mse\": " << agg_vec_stats.mse() << ",\n";
    std::cout << "  \"cosine\": " << agg_vec_stats.cosine() << ",\n";
    std::cout << "  \"qkt_score_max_err\": " << agg_qkt_max_err << ",\n";
    std::cout << "  \"qkt_score_rmse\": " << agg_qkt_rmse << ",\n";
    std::cout << "  \"per_position_1m\": {\n";
    for (uint32_t p = 0; p < hdr.n_pos; ++p) {
        double p_rmse = std::sqrt(pos_qkt_sq_err[p] / static_cast<double>(hdr.n_heads_per_pos));
        std::cout << "    \"" << positions[p] << "\": {"
                  << "\"rot_cosine\": " << pos_vec_stats[p].cosine() << ", "
                  << "\"rot_mse\": " << pos_vec_stats[p].mse() << ", "
                  << "\"rot_max_abs_err\": " << pos_vec_stats[p].max_abs_err << ", "
                  << "\"qkt_max_err\": " << pos_qkt_max_err[p] << ", "
                  << "\"qkt_rmse\": " << p_rmse << "}";
        if (p + 1 < hdr.n_pos) std::cout << ",";
        std::cout << "\n";
    }
    std::cout << "  }\n";
    std::cout << "}\n";

    return (bit_exact && ii1_pass && reset_1cycle_pass && endurance_1m_pass) ? 0 : 1;
}
