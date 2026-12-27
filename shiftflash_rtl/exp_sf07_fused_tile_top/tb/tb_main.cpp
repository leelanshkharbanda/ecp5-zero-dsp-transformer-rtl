#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Vdut.h"
#include "verilated.h"

namespace {

constexpr int NUM_LANES = 32;
constexpr int W_ROWS = 16;
constexpr int VEC_LEN = 576;
constexpr int TILE_BC = 32;
constexpr int D_HEAD = 64;
constexpr double SCALE_Q610 = 1024.0;

constexpr int RMS_MIG_LAT = 1;
constexpr int FUSED_GEMM_LAT = 4;      // 1 (u_nongemm x_mig) + 3 (sf_ecp5_2x_w4a8_pe)
constexpr int FUSED_GEMM_DONE_LAT = 5; // 4 + 1 (acc_snap_r latch on eof)
constexpr int RMS_SCALAR_LAT = 10;     // concurrent 0-DSP inv_rms scalar latency from eof
constexpr int ROPE_LAT = 12;
constexpr int SWIGLU_LAT = 7;

#pragma pack(push, 1)
struct FileHeader {
    uint32_t magic;
    uint32_t num_lanes;
    uint32_t w_rows;
    uint32_t vec_len;
    uint32_t tile_bc;
    uint32_t d_head;
    double k10;
};

struct RopeRec {
    uint8_t pair_idx;
    uint8_t phase_adv;
    uint8_t use_override;
    int16_t x_q610;
    int16_t y_q610;
    uint16_t bam16;
    int16_t gold_x;
    int16_t gold_y;
    double fp_x;
    double fp_y;
};

struct TileMetaRec {
    uint8_t tile_v_skip;
    uint8_t rescale_en;
    uint8_t dm;
};

struct WeightRec {
    uint16_t w_o;
    uint8_t flags;
};

struct AttnNormRec {
    uint16_t mant;
    uint16_t rshift;
    uint32_t l_acc;
    uint32_t rescales;
};

struct SwigluRec {
    uint8_t submode;
    uint8_t is_active;
    int16_t gate;
    int16_t up;
    int16_t gold;
    double fp64;
};
#pragma pack(pop)

struct FusedRmsCase {
    std::string name;
    uint32_t s_tok;
    uint16_t ref_mant;
    uint16_t ref_rshift;
    std::vector<int32_t> x_wide;
    std::vector<int8_t> e_dyadic;
    std::vector<uint8_t> w_rows;
    std::vector<int16_t> ref_x_mig;
    std::vector<int32_t> ref_acc_lanes;
    std::vector<double> gemm_fp64;
};

struct AttnCase {
    std::string name;
    uint32_t n;
    uint32_t tau;
    std::vector<uint32_t> tile_order;
    std::vector<int16_t> streamed_scores;
    std::vector<int16_t> v_flat;
    std::vector<double> fp64_out;
    std::vector<TileMetaRec> tile_metas;
    std::vector<WeightRec> weights_out;
    AttnNormRec norm;
    std::vector<int64_t> ref_o_q10;
};

struct SuiteData {
    double k10 = 1.6467602581210656;
    int8_t w_bank[W_ROWS][NUM_LANES];
    std::vector<FusedRmsCase> syn_rms;
    std::vector<FusedRmsCase> real_rms;
    std::vector<RopeRec> rope_acc;
    std::vector<RopeRec> rope_ovr;
    std::vector<AttnCase> attn_cases;
    std::vector<SwigluRec> swiglu_recs;
};

void read_exact(FILE *fp, void *dst, size_t bytes) {
    if (bytes == 0) return;
    if (std::fread(dst, 1, bytes, fp) != bytes) {
        throw std::runtime_error("Unexpected EOF reading binary stream from reference.py");
    }
}

std::vector<FusedRmsCase> read_fused_rms_list(FILE *fp) {
    uint32_t count = 0;
    read_exact(fp, &count, sizeof(count));
    std::vector<FusedRmsCase> items(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nlen = 0;
        read_exact(fp, &nlen, sizeof(uint32_t));
        read_exact(fp, &items[i].s_tok, sizeof(uint32_t));
        read_exact(fp, &items[i].ref_mant, sizeof(uint16_t));
        read_exact(fp, &items[i].ref_rshift, sizeof(uint16_t));
        items[i].name.resize(nlen);
        read_exact(fp, items[i].name.data(), nlen);
        items[i].x_wide.resize(VEC_LEN);
        items[i].e_dyadic.resize(VEC_LEN);
        items[i].w_rows.resize(VEC_LEN);
        items[i].ref_x_mig.resize(VEC_LEN);
        items[i].ref_acc_lanes.resize(NUM_LANES);
        items[i].gemm_fp64.resize(NUM_LANES);
        read_exact(fp, items[i].x_wide.data(), VEC_LEN * sizeof(int32_t));
        read_exact(fp, items[i].e_dyadic.data(), VEC_LEN * sizeof(int8_t));
        read_exact(fp, items[i].w_rows.data(), VEC_LEN * sizeof(uint8_t));
        read_exact(fp, items[i].ref_x_mig.data(), VEC_LEN * sizeof(int16_t));
        read_exact(fp, items[i].ref_acc_lanes.data(), NUM_LANES * sizeof(int32_t));
        read_exact(fp, items[i].gemm_fp64.data(), NUM_LANES * sizeof(double));
    }
    return items;
}

SuiteData load_suite() {
    FILE *pipe = popen("python3 reference.py --emit-binary", "r");
    if (!pipe) {
        throw std::runtime_error("Failed to launch python3 reference.py --emit-binary");
    }
    SuiteData s;
    FileHeader hdr{};
    read_exact(pipe, &hdr, sizeof(hdr));
    if (hdr.magic != 0x53463037u || hdr.num_lanes != NUM_LANES || hdr.w_rows != W_ROWS ||
        hdr.vec_len != VEC_LEN || hdr.tile_bc != TILE_BC || hdr.d_head != D_HEAD) {
        pclose(pipe);
        throw std::runtime_error("Invalid binary header from reference.py");
    }
    s.k10 = hdr.k10;
    read_exact(pipe, s.w_bank, W_ROWS * NUM_LANES * sizeof(int8_t));
    s.syn_rms = read_fused_rms_list(pipe);
    s.real_rms = read_fused_rms_list(pipe);

    uint32_t cnt = 0;
    read_exact(pipe, &cnt, sizeof(cnt));
    s.rope_acc.resize(cnt);
    read_exact(pipe, s.rope_acc.data(), cnt * sizeof(RopeRec));

    read_exact(pipe, &cnt, sizeof(cnt));
    s.rope_ovr.resize(cnt);
    read_exact(pipe, s.rope_ovr.data(), cnt * sizeof(RopeRec));

    read_exact(pipe, &cnt, sizeof(cnt));
    s.attn_cases.resize(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t nlen = 0, num_tiles = 0;
        read_exact(pipe, &nlen, sizeof(uint32_t));
        read_exact(pipe, &s.attn_cases[i].n, sizeof(uint32_t));
        read_exact(pipe, &s.attn_cases[i].tau, sizeof(uint32_t));
        read_exact(pipe, &num_tiles, sizeof(uint32_t));
        s.attn_cases[i].name.resize(nlen);
        read_exact(pipe, s.attn_cases[i].name.data(), nlen);
        s.attn_cases[i].tile_order.resize(num_tiles);
        read_exact(pipe, s.attn_cases[i].tile_order.data(), num_tiles * sizeof(uint32_t));
        s.attn_cases[i].streamed_scores.resize(s.attn_cases[i].n);
        read_exact(pipe, s.attn_cases[i].streamed_scores.data(), s.attn_cases[i].n * sizeof(int16_t));
        s.attn_cases[i].v_flat.resize(s.attn_cases[i].n * D_HEAD);
        read_exact(pipe, s.attn_cases[i].v_flat.data(), s.attn_cases[i].v_flat.size() * sizeof(int16_t));
        s.attn_cases[i].fp64_out.resize(D_HEAD);
        read_exact(pipe, s.attn_cases[i].fp64_out.data(), D_HEAD * sizeof(double));
        uint32_t n_meta = 0;
        read_exact(pipe, &n_meta, sizeof(n_meta));
        s.attn_cases[i].tile_metas.resize(n_meta);
        read_exact(pipe, s.attn_cases[i].tile_metas.data(), n_meta * sizeof(TileMetaRec));
        uint32_t n_w = 0;
        read_exact(pipe, &n_w, sizeof(n_w));
        s.attn_cases[i].weights_out.resize(n_w);
        read_exact(pipe, s.attn_cases[i].weights_out.data(), n_w * sizeof(WeightRec));
        read_exact(pipe, &s.attn_cases[i].norm, sizeof(AttnNormRec));
        s.attn_cases[i].ref_o_q10.resize(D_HEAD);
        read_exact(pipe, s.attn_cases[i].ref_o_q10.data(), D_HEAD * sizeof(int64_t));
    }

    read_exact(pipe, &cnt, sizeof(cnt));
    s.swiglu_recs.resize(cnt);
    read_exact(pipe, s.swiglu_recs.data(), cnt * sizeof(SwigluRec));

    int rc = pclose(pipe);
    if (rc != 0) {
        throw std::runtime_error("reference.py exited non-zero");
    }
    return s;
}

inline int32_t sext20(uint32_t raw) {
    raw &= 0xFFFFFu;
    return (raw & 0x80000u) ? static_cast<int32_t>(raw | 0xFFF00000u) : static_cast<int32_t>(raw);
}

inline int64_t round_rshift_s64(int64_t val, int sh) {
    if (sh <= 0) return val;
    if (sh >= 62) return 0;
    return (val + (int64_t(1) << (sh - 1))) >> sh;
}

inline void drive_idle(Vdut *dut) {
    dut->valid_i = 0;
    dut->op_mode_i = 0;
    dut->w_wr_en_i = 0;
    dut->lane_sel_i = 0;
    dut->acc_snap_sel_i = 0;
    dut->data_a_i = 0;
    dut->data_b_i = 0;
    dut->ctrl_i = 0;
}

inline void tick(Vdut *dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

struct VecMetrics {
    double cosine = 1.0;
    double rmse = 0.0;
    double mse = 0.0;
    double max_abs_err = 0.0;
};

VecMetrics compute_vec_metrics(const std::vector<double> &a, const std::vector<double> &b) {
    VecMetrics m;
    double dot = 0.0, na2 = 0.0, nb2 = 0.0, sq = 0.0, mae = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na2 += a[i] * a[i];
        nb2 += b[i] * b[i];
        double e = std::abs(a[i] - b[i]);
        if (e > mae) mae = e;
        sq += e * e;
    }
    m.cosine = (na2 > 0.0 && nb2 > 0.0) ? (dot / (std::sqrt(na2) * std::sqrt(nb2))) : 1.0;
    m.mse = a.empty() ? 0.0 : (sq / static_cast<double>(a.size()));
    m.rmse = std::sqrt(m.mse);
    m.max_abs_err = mae;
    return m;
}

// -----------------------------------------------------------------------------
// Load 16-row x 32-lane W4 Distributed Weight Bank (0 EBR) via w_wr_en_i
// -----------------------------------------------------------------------------
bool load_weight_bank(Vdut *dut, const int8_t w_bank[W_ROWS][NUM_LANES]) {
    bool ok = true;
    for (int row = 0; row < W_ROWS; ++row) {
        for (int seg = 0; seg < 4; ++seg) {
            uint32_t word32 = 0;
            for (int b = 0; b < 4; ++b) {
                int pe = seg * 4 + b;
                uint32_t w0 = static_cast<uint32_t>(w_bank[row][2 * pe]) & 0xFu;
                uint32_t w1 = static_cast<uint32_t>(w_bank[row][2 * pe + 1]) & 0xFu;
                uint32_t byte = (w1 << 4) | w0;
                word32 |= (byte << (b * 8));
            }
            dut->w_wr_en_i = 1;
            dut->valid_i = 1; // intentionally assert valid_i=1 to verify w_wr_en_i isolation!
            dut->op_mode_i = 0;
            dut->lane_sel_i = 0;
            dut->acc_snap_sel_i = 0;
            dut->data_a_i = static_cast<uint16_t>(word32 & 0xFFFFu);
            dut->data_b_i = static_cast<uint16_t>((word32 >> 16) & 0xFFFFu);
            dut->ctrl_i = (static_cast<uint32_t>(row) << 2) | static_cast<uint32_t>(seg);
            tick(dut);
            if (dut->valid_o != 0 || dut->gemm_valid_o != 0 || dut->scalar_valid_o != 0) {
                std::cerr << "Weight write isolation failed at row=" << row << " seg=" << seg << "\n";
                ok = false;
            }
        }
    }
    drive_idle(dut);
    return ok;
}

// -----------------------------------------------------------------------------
// Mode 0: Back-to-Back II=1 Fused Deferred RMSNorm -> 32-Ch W4xA8 GEMM + Epilogue
// -----------------------------------------------------------------------------
struct FusedRunResult {
    int64_t mismatches = 0;
    int64_t gemm_lane_mismatches = 0;
    int64_t gemm_lanes_checked = 0;
    int64_t vectors = 0;
    bool ii1_ok = true;
    int scalar_lead_cycles = 0; // cycles gemm_done_o leads inv_rms scalar_valid_o
};

FusedRunResult run_fused_rmsnorm_gemm_batch(Vdut *dut, const std::vector<FusedRmsCase> &cases) {
    FusedRunResult res;
    const int n_tok = static_cast<int>(cases.size());
    const int total = n_tok * VEC_LEN;
    const int drain = RMS_SCALAR_LAT + 6;

    int mig_seen = 0;
    int gemm_valid_seen = 0;
    int gemm_done_seen = 0;
    int scalar_seen = 0;
    int last_done_cyc = -1;

    for (int cyc = 0; cyc < total + drain; ++cyc) {
        if (cyc < total) {
            int t = cyc / VEC_LEN;
            int k = cyc % VEC_LEN;
            uint32_t xw = static_cast<uint32_t>(cases[t].x_wide[k]);
            uint32_t ctrl = (cases[t].s_tok & 0xFu)
                          | ((static_cast<uint32_t>(cases[t].e_dyadic[k]) & 0x7u) << 4)
                          | ((k == 0 ? 1u : 0u) << 7)
                          | ((k == VEC_LEN - 1 ? 1u : 0u) << 8)
                          | ((static_cast<uint32_t>(cases[t].w_rows[k]) & 0xFu) << 9);
            dut->valid_i = 1;
            dut->w_wr_en_i = 0;
            dut->op_mode_i = 0;
            dut->lane_sel_i = 0;
            dut->acc_snap_sel_i = 1;
            dut->data_a_i = static_cast<uint16_t>(xw & 0xFFFFu);
            dut->data_b_i = static_cast<uint16_t>((xw >> 16) & 0xFFFFu);
            dut->ctrl_i = ctrl;
        } else {
            drive_idle(dut);
            dut->acc_snap_sel_i = 1;
        }

        tick(dut);

        // 1. Check 1-cycle latency x_mig_o (direct zero-BRAM wire source!)
        if (cyc < total) {
            int t = cyc / VEC_LEN;
            int k = cyc % VEC_LEN;
            if (!dut->valid_o || dut->out_mode_o != 0) {
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                int16_t got_mig = static_cast<int16_t>(dut->out_a_o);
                if (got_mig != cases[t].ref_x_mig[k]) {
                    if (res.mismatches < 10) {
                        std::cerr << "Fused x_mig mismatch tok=" << cases[t].name
                                  << " k=" << k << " got=" << got_mig
                                  << " ref=" << cases[t].ref_x_mig[k] << "\n";
                    }
                    ++res.mismatches;
                }
                ++mig_seen;
            }
        } else if (dut->valid_o) {
            ++res.mismatches;
            res.ii1_ok = false;
        }

        // 2. Check 4-cycle latency continuous II=1 gemm_valid_o across ALL 16 packed DSPs
        int gemm_idx = cyc - (FUSED_GEMM_LAT - 1);
        if (gemm_idx >= 0 && gemm_idx < total) {
            if (!dut->gemm_valid_o) {
                if (res.mismatches < 10) {
                    std::cerr << "Fused gemm_valid_o missing at cyc=" << cyc << "\n";
                }
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                ++gemm_valid_seen;
            }
            // Also verify LIVE PE accumulators (acc_snap_sel_i = 0) on exact eof MAC cycle!
            if ((gemm_idx % VEC_LEN) == (VEC_LEN - 1)) {
                int t = gemm_idx / VEC_LEN;
                dut->acc_snap_sel_i = 0;
                for (int ch = 0; ch < NUM_LANES; ++ch) {
                    dut->lane_sel_i = static_cast<uint8_t>(ch);
                    dut->eval();
                    int32_t got_live = sext20(dut->acc_bus_o);
                    if (got_live != cases[t].ref_acc_lanes[ch]) {
                        if (res.mismatches < 10) {
                            std::cerr << "Fused LIVE GEMM acc mismatch tok=" << cases[t].name
                                      << " ch=" << ch << " got=" << got_live
                                      << " ref=" << cases[t].ref_acc_lanes[ch] << "\n";
                        }
                        ++res.mismatches;
                        ++res.gemm_lane_mismatches;
                    }
                    ++res.gemm_lanes_checked;
                }
                dut->acc_snap_sel_i = 1;
            }
        } else if (dut->gemm_valid_o) {
            ++res.mismatches;
            res.ii1_ok = false;
        }

        // 3. Check gemm_done_o (latched 32-channel epilogue snapshot at eof + 5 cycles!)
        int done_idx = cyc - (FUSED_GEMM_DONE_LAT - 1);
        bool expect_done = (done_idx >= 0 && done_idx < total && ((done_idx % VEC_LEN) == (VEC_LEN - 1)));
        if (expect_done) {
            int t = done_idx / VEC_LEN;
            if (!dut->gemm_done_o) {
                std::cerr << "Fused gemm_done_o missing for tok=" << cases[t].name << "\n";
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                ++gemm_done_seen;
                last_done_cyc = cyc;
                dut->acc_snap_sel_i = 1;
                for (int ch = 0; ch < NUM_LANES; ++ch) {
                    dut->lane_sel_i = static_cast<uint8_t>(ch);
                    dut->eval();
                    int32_t got_snap = sext20(dut->acc_bus_o);
                    if (got_snap != cases[t].ref_acc_lanes[ch]) {
                        if (res.mismatches < 10) {
                            std::cerr << "Fused SNAP GEMM acc mismatch tok=" << cases[t].name
                                      << " ch=" << ch << " got=" << got_snap
                                      << " ref=" << cases[t].ref_acc_lanes[ch] << "\n";
                        }
                        ++res.mismatches;
                        ++res.gemm_lane_mismatches;
                    }
                    ++res.gemm_lanes_checked;
                }
            }
        } else if (dut->gemm_done_o) {
            std::cerr << "Spurious gemm_done_o at cyc=" << cyc << "\n";
            ++res.mismatches;
            res.ii1_ok = false;
        }

        // 4. Check concurrent 0-DSP (inv_rms_mant_o, inv_rms_rshift_o) at eof + 10 cycles!
        int sc_idx = cyc - (RMS_SCALAR_LAT - 1);
        bool expect_sc = (sc_idx >= 0 && sc_idx < total && ((sc_idx % VEC_LEN) == (VEC_LEN - 1)));
        if (expect_sc) {
            int t = sc_idx / VEC_LEN;
            if (!dut->scalar_valid_o || dut->scalar_is_attn_o != 0) {
                std::cerr << "Fused inv_rms scalar_valid_o missing for tok=" << cases[t].name << "\n";
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                ++scalar_seen;
                res.scalar_lead_cycles = cyc - last_done_cyc;
                uint16_t got_m = static_cast<uint16_t>(dut->inv_rms_mant_o);
                uint8_t got_rs = static_cast<uint8_t>(dut->inv_rms_rshift_o);
                if (got_m != cases[t].ref_mant || got_rs != cases[t].ref_rshift) {
                    std::cerr << "Fused inv_rms mismatch tok=" << cases[t].name
                              << " got=(" << got_m << "," << int(got_rs) << ") ref=("
                              << cases[t].ref_mant << "," << cases[t].ref_rshift << ")\n";
                    ++res.mismatches;
                }
                // Verify acc_snap_r STILL holds Token t's exact 32 accumulators when inv_rms arrives
                // (even though Token t+1 has ALREADY been streaming into the 16 DSPs for 9 cycles!)
                dut->acc_snap_sel_i = 1;
                for (int ch = 0; ch < NUM_LANES; ++ch) {
                    dut->lane_sel_i = static_cast<uint8_t>(ch);
                    dut->eval();
                    int32_t got_epilogue = sext20(dut->acc_bus_o);
                    if (got_epilogue != cases[t].ref_acc_lanes[ch]) {
                        std::cerr << "Fused epilogue acc stability mismatch tok=" << cases[t].name
                                  << " ch=" << ch << "\n";
                        ++res.mismatches;
                        ++res.gemm_lane_mismatches;
                    }
                    ++res.gemm_lanes_checked;
                }
            }
        } else if (dut->scalar_valid_o) {
            ++res.mismatches;
            res.ii1_ok = false;
        }
    }

    if (mig_seen != total || gemm_valid_seen != total ||
        gemm_done_seen != n_tok || scalar_seen != n_tok) {
        res.ii1_ok = false;
        ++res.mismatches;
    }
    res.vectors = total;
    return res;
}

// -----------------------------------------------------------------------------
// Mode 2: CORDIC-RoPE (Phase Accumulator + Compact Override via ctrl_i[16])
// -----------------------------------------------------------------------------
struct RopeRunResult {
    int64_t mismatches = 0;
    int64_t vectors = 0;
    bool ii1_ok = true;
    std::vector<int16_t> obs_x;
    std::vector<int16_t> obs_y;
};

RopeRunResult run_rope_batch(Vdut *dut, const std::vector<RopeRec> &recs, bool clear_phase_first) {
    RopeRunResult res;
    const int n = static_cast<int>(recs.size());
    res.obs_x.assign(n, 0);
    res.obs_y.assign(n, 0);

    if (clear_phase_first) {
        drive_idle(dut);
        dut->op_mode_i = 2;
        dut->ctrl_i = (1u << 6); // phase_clr (use_override=0)
        tick(dut);
        drive_idle(dut);
    }

    int seen = 0;
    const int drain = ROPE_LAT + 4;
    for (int cyc = 0; cyc < n + drain; ++cyc) {
        if (cyc < n) {
            const auto &r = recs[cyc];
            uint32_t ctrl = 0;
            if (r.use_override) {
                ctrl = (1u << 16) | static_cast<uint32_t>(r.bam16);
            } else {
                ctrl = (static_cast<uint32_t>(r.pair_idx) & 0x1Fu)
                     | ((static_cast<uint32_t>(r.phase_adv) & 1u) << 5);
            }
            dut->valid_i = 1;
            dut->w_wr_en_i = 0;
            dut->op_mode_i = 2;
            dut->data_a_i = static_cast<uint16_t>(r.x_q610);
            dut->data_b_i = static_cast<uint16_t>(r.y_q610);
            dut->ctrl_i = ctrl;
        } else {
            drive_idle(dut);
        }

        tick(dut);

        int out_idx = cyc - (ROPE_LAT - 1);
        if (out_idx >= 0 && out_idx < n) {
            if (!dut->valid_o || dut->out_mode_o != 2) {
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                int16_t gx = static_cast<int16_t>(dut->out_a_o);
                int16_t gy = static_cast<int16_t>(dut->out_b_o);
                res.obs_x[out_idx] = gx;
                res.obs_y[out_idx] = gy;
                if (gx != recs[out_idx].gold_x || gy != recs[out_idx].gold_y) {
                    if (res.mismatches < 10) {
                        std::cerr << "RoPE mismatch idx=" << out_idx
                                  << " got=(" << gx << "," << gy << ") ref=("
                                  << recs[out_idx].gold_x << "," << recs[out_idx].gold_y << ")\n";
                    }
                    ++res.mismatches;
                }
                ++seen;
            }
        } else if (dut->valid_o) {
            ++res.mismatches;
            res.ii1_ok = false;
        }
    }

    if (seen != n) {
        res.ii1_ok = false;
        ++res.mismatches;
    }
    res.vectors = n;
    return res;
}

// -----------------------------------------------------------------------------
// Mode 1: Dual-Anchor Shift-FlashAttn (unpacked from out_b_o & tile_meta_valid_o)
// -----------------------------------------------------------------------------
struct AttnRowObs {
    std::vector<TileMetaRec> metas;
    std::vector<WeightRec> weights;
    uint16_t mant = 0;
    uint8_t rshift = 0;
    bool got_norm = false;
    std::vector<int64_t> hw_o_q10;
};

struct AttnRunResult {
    int64_t mismatches = 0;
    int64_t vectors = 0;
    bool ii1_ok = true;
    std::vector<AttnRowObs> rows;
};

AttnRunResult run_attn_batch(Vdut *dut, const std::vector<AttnCase> &cases) {
    AttnRunResult res;
    const int n_rows = static_cast<int>(cases.size());
    res.rows.resize(n_rows);

    struct InputBeat {
        int16_t score;
        uint32_t ctrl;
    };
    std::vector<InputBeat> beats;
    for (int r = 0; r < n_rows; ++r) {
        const auto &ac = cases[r];
        int n = static_cast<int>(ac.n);
        for (int i = 0; i < n; ++i) {
            uint32_t tstart = (i % TILE_BC == 0) ? 1u : 0u;
            uint32_t tend = (i % TILE_BC == TILE_BC - 1) ? 1u : 0u;
            uint32_t rstart = (i == 0) ? 1u : 0u;
            uint32_t rend = (i == n - 1) ? 1u : 0u;
            uint32_t ctrl = (ac.tau & 0xFu)
                          | (tstart << 4) | (tend << 5) | (rstart << 6) | (rend << 7);
            beats.push_back({ac.streamed_scores[i], ctrl});
        }
    }

    int meta_row = 0;
    int w_row = 0;
    int norm_row = 0;
    const int total = static_cast<int>(beats.size());
    const int drain = 64;

    for (int cyc = 0; cyc < total + drain; ++cyc) {
        if (cyc < total) {
            dut->valid_i = 1;
            dut->w_wr_en_i = 0;
            dut->op_mode_i = 1;
            dut->data_a_i = static_cast<uint16_t>(beats[cyc].score);
            dut->data_b_i = 0;
            dut->ctrl_i = beats[cyc].ctrl;
        } else {
            drive_idle(dut);
        }

        tick(dut);

        uint16_t ob = static_cast<uint16_t>(dut->out_b_o);
        if (dut->tile_meta_valid_o) {
            while (meta_row < n_rows && res.rows[meta_row].metas.size() >= cases[meta_row].tile_metas.size()) {
                ++meta_row;
            }
            if (meta_row < n_rows) {
                TileMetaRec m{
                    static_cast<uint8_t>((ob >> 14) & 1u),
                    static_cast<uint8_t>((ob >> 13) & 1u),
                    static_cast<uint8_t>((ob >> 8) & 0x1Fu)
                };
                res.rows[meta_row].metas.push_back(m);
            } else {
                ++res.mismatches;
                res.ii1_ok = false;
            }
        }

        if (dut->valid_o) {
            if (dut->out_mode_o != 1) {
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                while (w_row < n_rows && res.rows[w_row].weights.size() >= cases[w_row].weights_out.size()) {
                    ++w_row;
                }
                if (w_row < n_rows) {
                    WeightRec wr{
                        static_cast<uint16_t>(dut->out_a_o),
                        static_cast<uint8_t>(ob & 0x1Fu)
                    };
                    res.rows[w_row].weights.push_back(wr);
                } else {
                    ++res.mismatches;
                    res.ii1_ok = false;
                }
            }
        }

        if (dut->scalar_valid_o) {
            if (dut->scalar_is_attn_o != 1) {
                ++res.mismatches;
                res.ii1_ok = false;
            } else if (norm_row < n_rows) {
                res.rows[norm_row].mant = static_cast<uint16_t>(dut->inv_rms_mant_o);
                res.rows[norm_row].rshift = static_cast<uint8_t>(dut->inv_rms_rshift_o);
                res.rows[norm_row].got_norm = true;
                ++norm_row;
            } else {
                ++res.mismatches;
                res.ii1_ok = false;
            }
        }
    }

    for (int r = 0; r < n_rows; ++r) {
        const auto &ac = cases[r];
        auto &obs = res.rows[r];
        if (obs.metas.size() != ac.tile_metas.size() ||
            obs.weights.size() != ac.weights_out.size() || !obs.got_norm) {
            std::cerr << "Attn count mismatch row=" << ac.name << "\n";
            ++res.mismatches;
            res.ii1_ok = false;
            continue;
        }
        for (size_t i = 0; i < ac.tile_metas.size(); ++i) {
            if (obs.metas[i].tile_v_skip != ac.tile_metas[i].tile_v_skip ||
                obs.metas[i].rescale_en != ac.tile_metas[i].rescale_en ||
                obs.metas[i].dm != ac.tile_metas[i].dm) {
                ++res.mismatches;
            }
        }
        for (size_t i = 0; i < ac.weights_out.size(); ++i) {
            if (obs.weights[i].w_o != ac.weights_out[i].w_o ||
                obs.weights[i].flags != ac.weights_out[i].flags) {
                ++res.mismatches;
            }
        }
        if (obs.mant != ac.norm.mant || obs.rshift != ac.norm.rshift) {
            ++res.mismatches;
        }

        // Reconstruct O_acc from RTL outputs and verify bit-exact match
        std::vector<int64_t> o_acc(D_HEAD, 0);
        size_t w_idx = 0;
        for (size_t step = 0; step < ac.tile_order.size(); ++step) {
            uint32_t tid = ac.tile_order[step];
            const auto &tm = obs.metas[step];
            if (tm.tile_v_skip) continue;
            if (step == 0) {
                std::fill(o_acc.begin(), o_acc.end(), 0);
            } else if (tm.rescale_en) {
                for (int c = 0; c < D_HEAD; ++c) {
                    o_acc[c] = round_rshift_s64(o_acc[c], tm.dm);
                }
            }
            for (int j = 0; j < TILE_BC; ++j) {
                const auto &wr = obs.weights[w_idx++];
                if ((wr.flags & 1u) == 0u) {
                    int row_v = static_cast<int>(tid * TILE_BC + j);
                    for (int c = 0; c < D_HEAD; ++c) {
                        o_acc[c] += static_cast<int64_t>(wr.w_o) * static_cast<int64_t>(ac.v_flat[row_v * D_HEAD + c]);
                    }
                }
            }
        }
        obs.hw_o_q10.resize(D_HEAD);
        for (int c = 0; c < D_HEAD; ++c) {
            obs.hw_o_q10[c] = round_rshift_s64(o_acc[c] * static_cast<int64_t>(obs.mant), obs.rshift);
            if (obs.hw_o_q10[c] != ac.ref_o_q10[c]) {
                ++res.mismatches;
            }
        }
    }

    res.vectors = total;
    return res;
}

// -----------------------------------------------------------------------------
// Mode 3: Unified SwiGLU / GELU / SiLU / GEGLU
// -----------------------------------------------------------------------------
struct SwigluRunResult {
    int64_t mismatches = 0;
    int64_t vectors = 0;
    bool ii1_ok = true;
    std::vector<int16_t> obs_y;
};

SwigluRunResult run_swiglu_batch(Vdut *dut, const std::vector<SwigluRec> &recs) {
    SwigluRunResult res;
    const int n = static_cast<int>(recs.size());
    res.obs_y.assign(n, 0);

    int seen = 0;
    const int drain = SWIGLU_LAT + 4;
    for (int cyc = 0; cyc < n + drain; ++cyc) {
        if (cyc < n) {
            dut->valid_i = 1;
            dut->w_wr_en_i = 0;
            dut->op_mode_i = 3;
            dut->data_a_i = static_cast<uint16_t>(recs[cyc].gate);
            dut->data_b_i = static_cast<uint16_t>(recs[cyc].up);
            dut->ctrl_i = recs[cyc].submode & 0x3u;
        } else {
            drive_idle(dut);
        }

        tick(dut);

        int out_idx = cyc - (SWIGLU_LAT - 1);
        if (out_idx >= 0 && out_idx < n) {
            if (!dut->valid_o || dut->out_mode_o != 3) {
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                int16_t got = static_cast<int16_t>(dut->out_a_o);
                res.obs_y[out_idx] = got;
                if (got != recs[out_idx].gold) {
                    if (res.mismatches < 10) {
                        std::cerr << "SwiGLU mismatch idx=" << out_idx
                                  << " got=" << got << " ref=" << recs[out_idx].gold << "\n";
                    }
                    ++res.mismatches;
                }
                ++seen;
            }
        } else if (dut->valid_o) {
            ++res.mismatches;
            res.ii1_ok = false;
        }
    }

    if (seen != n) {
        res.ii1_ok = false;
        ++res.mismatches;
    }
    res.vectors = n;
    return res;
}

// -----------------------------------------------------------------------------
// Mid-Stream 1-Cycle Synchronous Reset Verification across 16-DSP GEMM + Non-GEMM
// -----------------------------------------------------------------------------
bool run_midstream_1cycle_reset_test(Vdut *dut, const SuiteData &suite) {
    bool pass = true;

    // 1. Prime ALL engines + actively accumulate non-zero values in all 32 GEMM lanes
    const auto &tok = suite.real_rms[0]; // massive_activation_peak s_tok=11
    for (int k = 0; k < 48; ++k) {
        uint32_t xw = static_cast<uint32_t>(tok.x_wide[k]);
        uint32_t ctrl = (tok.s_tok & 0xFu)
                      | ((static_cast<uint32_t>(tok.e_dyadic[k]) & 0x7u) << 4)
                      | ((k == 0 ? 1u : 0u) << 7)
                      | ((static_cast<uint32_t>(tok.w_rows[k]) & 0xFu) << 9);
        dut->valid_i = 1;
        dut->w_wr_en_i = 0;
        dut->op_mode_i = 0;
        dut->data_a_i = static_cast<uint16_t>(xw & 0xFFFFu);
        dut->data_b_i = static_cast<uint16_t>((xw >> 16) & 0xFFFFu);
        dut->ctrl_i = ctrl;
        tick(dut);
    }

    // Confirm GEMM pipeline is actively firing right before reset
    if (!dut->valid_o || !dut->gemm_valid_o) {
        std::cerr << "Mid-stream pre-reset check failed: pipeline not active!\n";
        pass = false;
    }

    // 2. Assert rst_n = 0 for EXACTLY 1 clock cycle while valid_i stays 1!
    dut->rst_n = 0;
    tick(dut);

    // Verify immediate 1-cycle synchronous clearing of ALL outputs and ALL 32 GEMM lanes!
    if (dut->valid_o != 0 || dut->scalar_valid_o != 0 || dut->tile_meta_valid_o != 0 ||
        dut->gemm_valid_o != 0 || dut->gemm_done_o != 0) {
        std::cerr << "1-cycle rst_n failed to clear valid outputs immediately!\n";
        pass = false;
    }
    for (int sel = 0; sel < 2; ++sel) {
        dut->acc_snap_sel_i = static_cast<uint8_t>(sel);
        for (int ch = 0; ch < NUM_LANES; ++ch) {
            dut->lane_sel_i = static_cast<uint8_t>(ch);
            dut->eval();
            if (sext20(dut->acc_bus_o) != 0) {
                std::cerr << "1-cycle rst_n failed to clear acc lane=" << ch
                          << " sel=" << sel << " got=" << sext20(dut->acc_bus_o) << "\n";
                pass = false;
            }
        }
    }

    // 3. Release rst_n = 1 and hold idle for 24 cycles: ZERO phantom outputs permitted!
    dut->rst_n = 1;
    drive_idle(dut);
    for (int k = 0; k < 24; ++k) {
        tick(dut);
        if (dut->valid_o != 0 || dut->scalar_valid_o != 0 || dut->tile_meta_valid_o != 0 ||
            dut->gemm_valid_o != 0 || dut->gemm_done_o != 0) {
            std::cerr << "Phantom valid output at cycle " << k << " after 1-cycle reset!\n";
            pass = false;
        }
    }

    // 4. Post-reset recovery check on real massive_activation_peak (s_tok=11) + SwiGLU
    auto rec_fused = run_fused_rmsnorm_gemm_batch(dut, {suite.real_rms[0]});
    auto rec_sw = run_swiglu_batch(dut, std::vector<SwigluRec>(suite.swiglu_recs.begin(), suite.swiglu_recs.begin() + 64));
    if (rec_fused.mismatches != 0 || !rec_fused.ii1_ok ||
        rec_sw.mismatches != 0 || !rec_sw.ii1_ok) {
        std::cerr << "Post-reset recovery failed!\n";
        pass = false;
    }
    return pass;
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    SuiteData suite;
    try {
        suite = load_suite();
    } catch (const std::exception &e) {
        std::cerr << "tb_main fatal: " << e.what() << "\n";
        return 1;
    }

    auto *dut = new Vdut;
    dut->clk = 0;
    dut->rst_n = 0;
    drive_idle(dut);
    tick(dut);
    tick(dut);
    dut->rst_n = 1;

    int64_t total_mismatches = 0;
    int64_t total_vectors = 0;
    bool ii1_pass = true;

    // 0. Load 16-row x 32-lane W4 distributed weight bank (0 EBR)
    if (!load_weight_bank(dut, suite.w_bank)) {
        ++total_mismatches;
        ii1_pass = false;
    }

    // 1. Back-to-back II=1 Fused Deferred-RMSNorm + 32-Ch W4A8 GEMM (Synthetic + Real SmolLM2 incl. s_tok=11!)
    auto syn_fused = run_fused_rmsnorm_gemm_batch(dut, suite.syn_rms);
    auto real_fused = run_fused_rmsnorm_gemm_batch(dut, suite.real_rms);

    // 2. CORDIC-RoPE (phase accumulator + override + real SmolLM2 Q pairs)
    auto rope_acc_res = run_rope_batch(dut, suite.rope_acc, true);
    auto rope_ovr_res = run_rope_batch(dut, suite.rope_ovr, true);

    // 3. Dual-Anchor Shift-FlashAttn (real SmolLM2 rows)
    auto attn_res = run_attn_batch(dut, suite.attn_cases);

    // 4. Unified SwiGLU / GELU / SiLU / GEGLU
    auto sw_res = run_swiglu_batch(dut, suite.swiglu_recs);

    total_mismatches += syn_fused.mismatches + real_fused.mismatches
                      + rope_acc_res.mismatches + rope_ovr_res.mismatches
                      + attn_res.mismatches + sw_res.mismatches;
    total_vectors += syn_fused.vectors + real_fused.vectors
                   + rope_acc_res.vectors + rope_ovr_res.vectors
                   + attn_res.vectors + sw_res.vectors;
    ii1_pass = ii1_pass && syn_fused.ii1_ok && real_fused.ii1_ok
            && rope_acc_res.ii1_ok && rope_ovr_res.ii1_ok
            && attn_res.ii1_ok && sw_res.ii1_ok;

    // 5. Mid-stream 1-cycle synchronous reset verification across 16-DSP GEMM + Non-GEMM
    bool reset_1cycle_pass = run_midstream_1cycle_reset_test(dut, suite);

    // Aggregate FP64 accuracy metrics across Non-GEMM active outputs (RoPE + FlashAttn + SwiGLU)
    std::vector<double> agg_hw, agg_fp;
    const double inv_k10 = 1.0 / suite.k10;
    for (size_t i = 0; i < suite.rope_ovr.size(); ++i) {
        agg_hw.push_back((static_cast<double>(rope_ovr_res.obs_x[i]) / SCALE_Q610) * inv_k10);
        agg_hw.push_back((static_cast<double>(rope_ovr_res.obs_y[i]) / SCALE_Q610) * inv_k10);
        agg_fp.push_back(suite.rope_ovr[i].fp_x);
        agg_fp.push_back(suite.rope_ovr[i].fp_y);
    }
    for (size_t r = 0; r < suite.attn_cases.size(); ++r) {
        for (int c = 0; c < D_HEAD; ++c) {
            agg_hw.push_back(static_cast<double>(attn_res.rows[r].hw_o_q10[c]) / SCALE_Q610);
            agg_fp.push_back(suite.attn_cases[r].fp64_out[c]);
        }
    }
    for (size_t i = 0; i < suite.swiglu_recs.size(); ++i) {
        if (suite.swiglu_recs[i].is_active) {
            agg_hw.push_back(static_cast<double>(sw_res.obs_y[i]) / SCALE_Q610);
            agg_fp.push_back(suite.swiglu_recs[i].fp64);
        }
    }
    VecMetrics overall_m = compute_vec_metrics(agg_hw, agg_fp);

    bool bit_exact = (total_mismatches == 0);
    int64_t total_gemm_lanes_checked = syn_fused.gemm_lanes_checked + real_fused.gemm_lanes_checked;
    int64_t total_gemm_lane_mismatches = syn_fused.gemm_lane_mismatches + real_fused.gemm_lane_mismatches;

    std::cout << std::setprecision(12);
    std::cout << "{\n"
              << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n"
              << "  \"mismatches\": " << total_mismatches << ",\n"
              << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n"
              << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n"
              << "  \"latency\": " << FUSED_GEMM_LAT << ",\n"
              << "  \"per_mode_latency\": {\"rmsnorm_mig\": " << RMS_MIG_LAT
              << ", \"fused_gemm_mac\": " << FUSED_GEMM_LAT
              << ", \"fused_gemm_done_eof\": " << FUSED_GEMM_DONE_LAT
              << ", \"rmsnorm_scalar_eof\": " << RMS_SCALAR_LAT
              << ", \"cordic_rope\": " << ROPE_LAT
              << ", \"swiglu\": " << SWIGLU_LAT << "},\n"
              << "  \"vectors_tested\": " << total_vectors << ",\n"
              << "  \"fused_gemm_tokens_tested\": " << (suite.syn_rms.size() + suite.real_rms.size()) << ",\n"
              << "  \"fused_gemm_lanes_checked\": " << total_gemm_lanes_checked << ",\n"
              << "  \"fused_gemm_lane_mismatches\": " << total_gemm_lane_mismatches << ",\n"
              << "  \"real_smollm2_peak_s_tok\": " << suite.real_rms[0].s_tok << ",\n"
              << "  \"gemm_done_leads_inv_rms_cycles\": " << real_fused.scalar_lead_cycles << ",\n"
              << "  \"max_abs_err\": " << overall_m.max_abs_err << ",\n"
              << "  \"mse\": " << overall_m.mse << ",\n"
              << "  \"cosine\": " << overall_m.cosine << "\n"
              << "}\n";

    delete dut;
    return (bit_exact && ii1_pass && reset_1cycle_pass) ? 0 : 1;
}
