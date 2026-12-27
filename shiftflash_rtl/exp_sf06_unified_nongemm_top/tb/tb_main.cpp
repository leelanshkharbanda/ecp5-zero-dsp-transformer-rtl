#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Vdut.h"
#include "verilated.h"

namespace {

constexpr int VEC_LEN = 576;
constexpr int TILE_BC = 32;
constexpr int D_HEAD = 64;
constexpr double SCALE_Q610 = 1024.0;

constexpr int RMS_MIG_LAT = 1;
constexpr int RMS_SCALAR_LAT = 10;
constexpr int ROPE_LAT = 12;
constexpr int SWIGLU_LAT = 7;

#pragma pack(push, 1)
struct FileHeader {
    uint32_t magic;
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

struct RmsCase {
    std::string name;
    uint32_t s_tok;
    uint16_t ref_mant;
    uint16_t ref_rshift;
    std::vector<int32_t> x_wide;
    std::vector<int8_t> e_dyadic;
    std::vector<int16_t> ref_x_mig;
    std::vector<int16_t> ref_x_sh;
    std::vector<double> gamma_res;
    std::vector<double> y_fp_plain;
    std::vector<double> y_fp_gamma;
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

struct RealSwigluGroup {
    std::string name;
    uint32_t layer;
    uint32_t pos;
    std::vector<SwigluRec> recs;
};

struct SuiteData {
    double k10 = 1.6467602581210656;
    std::vector<RmsCase> syn_rms;
    std::vector<RopeRec> syn_rope_acc;
    std::vector<RopeRec> syn_rope_ovr;
    std::vector<AttnCase> syn_attn;
    std::vector<SwigluRec> syn_swiglu;

    std::vector<RmsCase> real_rms;
    std::vector<RopeRec> real_rope;
    std::vector<AttnCase> real_attn;
    std::vector<RealSwigluGroup> real_swiglu;
};

void read_exact(FILE *fp, void *dst, size_t bytes) {
    if (bytes == 0) return;
    if (std::fread(dst, 1, bytes, fp) != bytes) {
        throw std::runtime_error("Unexpected EOF reading binary stream from reference.py");
    }
}

std::vector<RmsCase> read_rms_list(FILE *fp) {
    uint32_t count = 0;
    read_exact(fp, &count, sizeof(count));
    std::vector<RmsCase> items(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nlen = 0;
        read_exact(fp, &nlen, sizeof(nlen));
        read_exact(fp, &items[i].s_tok, sizeof(uint32_t));
        read_exact(fp, &items[i].ref_mant, sizeof(uint16_t));
        read_exact(fp, &items[i].ref_rshift, sizeof(uint16_t));
        items[i].name.resize(nlen);
        read_exact(fp, items[i].name.data(), nlen);
        items[i].x_wide.resize(VEC_LEN);
        items[i].e_dyadic.resize(VEC_LEN);
        items[i].ref_x_mig.resize(VEC_LEN);
        items[i].ref_x_sh.resize(VEC_LEN);
        items[i].gamma_res.resize(VEC_LEN);
        items[i].y_fp_plain.resize(VEC_LEN);
        items[i].y_fp_gamma.resize(VEC_LEN);
        read_exact(fp, items[i].x_wide.data(), VEC_LEN * sizeof(int32_t));
        read_exact(fp, items[i].e_dyadic.data(), VEC_LEN * sizeof(int8_t));
        read_exact(fp, items[i].ref_x_mig.data(), VEC_LEN * sizeof(int16_t));
        read_exact(fp, items[i].ref_x_sh.data(), VEC_LEN * sizeof(int16_t));
        read_exact(fp, items[i].gamma_res.data(), VEC_LEN * sizeof(double));
        read_exact(fp, items[i].y_fp_plain.data(), VEC_LEN * sizeof(double));
        read_exact(fp, items[i].y_fp_gamma.data(), VEC_LEN * sizeof(double));
    }
    return items;
}

std::vector<RopeRec> read_rope_list(FILE *fp) {
    uint32_t count = 0;
    read_exact(fp, &count, sizeof(count));
    std::vector<RopeRec> items(count);
    read_exact(fp, items.data(), count * sizeof(RopeRec));
    return items;
}

std::vector<AttnCase> read_attn_list(FILE *fp) {
    uint32_t count = 0;
    read_exact(fp, &count, sizeof(count));
    std::vector<AttnCase> items(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nlen = 0, num_tiles = 0;
        read_exact(fp, &nlen, sizeof(uint32_t));
        read_exact(fp, &items[i].n, sizeof(uint32_t));
        read_exact(fp, &items[i].tau, sizeof(uint32_t));
        read_exact(fp, &num_tiles, sizeof(uint32_t));
        items[i].name.resize(nlen);
        read_exact(fp, items[i].name.data(), nlen);
        items[i].tile_order.resize(num_tiles);
        read_exact(fp, items[i].tile_order.data(), num_tiles * sizeof(uint32_t));
        items[i].streamed_scores.resize(items[i].n);
        read_exact(fp, items[i].streamed_scores.data(), items[i].n * sizeof(int16_t));
        items[i].v_flat.resize(items[i].n * D_HEAD);
        read_exact(fp, items[i].v_flat.data(), items[i].v_flat.size() * sizeof(int16_t));
        items[i].fp64_out.resize(D_HEAD);
        read_exact(fp, items[i].fp64_out.data(), D_HEAD * sizeof(double));
        uint32_t n_meta = 0;
        read_exact(fp, &n_meta, sizeof(n_meta));
        items[i].tile_metas.resize(n_meta);
        read_exact(fp, items[i].tile_metas.data(), n_meta * sizeof(TileMetaRec));
        uint32_t n_w = 0;
        read_exact(fp, &n_w, sizeof(n_w));
        items[i].weights_out.resize(n_w);
        read_exact(fp, items[i].weights_out.data(), n_w * sizeof(WeightRec));
        read_exact(fp, &items[i].norm, sizeof(AttnNormRec));
        items[i].ref_o_q10.resize(D_HEAD);
        read_exact(fp, items[i].ref_o_q10.data(), D_HEAD * sizeof(int64_t));
    }
    return items;
}

std::vector<SwigluRec> read_swiglu_list(FILE *fp) {
    uint32_t count = 0;
    read_exact(fp, &count, sizeof(count));
    std::vector<SwigluRec> items(count);
    read_exact(fp, items.data(), count * sizeof(SwigluRec));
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
    if (hdr.magic != 0x53463036u || hdr.vec_len != VEC_LEN || hdr.tile_bc != TILE_BC || hdr.d_head != D_HEAD) {
        pclose(pipe);
        throw std::runtime_error("Invalid binary header from reference.py");
    }
    s.k10 = hdr.k10;
    s.syn_rms = read_rms_list(pipe);
    s.syn_rope_acc = read_rope_list(pipe);
    s.syn_rope_ovr = read_rope_list(pipe);
    s.syn_attn = read_attn_list(pipe);
    s.syn_swiglu = read_swiglu_list(pipe);

    s.real_rms = read_rms_list(pipe);
    s.real_rope = read_rope_list(pipe);
    s.real_attn = read_attn_list(pipe);

    uint32_t n_sw_grp = 0;
    read_exact(pipe, &n_sw_grp, sizeof(n_sw_grp));
    s.real_swiglu.resize(n_sw_grp);
    for (uint32_t i = 0; i < n_sw_grp; ++i) {
        uint32_t nlen = 0;
        read_exact(pipe, &nlen, sizeof(uint32_t));
        read_exact(pipe, &s.real_swiglu[i].layer, sizeof(uint32_t));
        read_exact(pipe, &s.real_swiglu[i].pos, sizeof(uint32_t));
        s.real_swiglu[i].name.resize(nlen);
        read_exact(pipe, s.real_swiglu[i].name.data(), nlen);
        s.real_swiglu[i].recs = read_swiglu_list(pipe);
    }

    int rc = pclose(pipe);
    if (rc != 0) {
        throw std::runtime_error("reference.py --emit-binary exited nonzero");
    }
    return s;
}

inline int64_t round_rshift_s64(int64_t val, int sh) {
    if (sh <= 0) return val;
    if (sh >= 62) return 0;
    return (val + (int64_t(1) << (sh - 1))) >> sh;
}

inline void drive_idle(Vdut *dut) {
    dut->valid_i = 0;
    dut->op_mode_i = 0;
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

struct RmsRunResult {
    int64_t mismatches = 0;
    int64_t vectors = 0;
    bool ii1_ok = true;
    std::vector<uint16_t> obs_mant;
    std::vector<uint8_t> obs_rshift;
    std::vector<std::vector<int16_t>> obs_x_mig;
};

RmsRunResult run_rmsnorm_batch(Vdut *dut, const std::vector<RmsCase> &cases) {
    RmsRunResult res;
    const int n_tok = static_cast<int>(cases.size());
    const int total = n_tok * VEC_LEN;
    const int drain = RMS_SCALAR_LAT + 4;
    res.obs_mant.assign(n_tok, 0);
    res.obs_rshift.assign(n_tok, 0);
    res.obs_x_mig.assign(n_tok, std::vector<int16_t>(VEC_LEN, 0));

    int mig_seen = 0;
    int scalar_seen = 0;

    for (int cyc = 0; cyc < total + drain; ++cyc) {
        if (cyc < total) {
            int t = cyc / VEC_LEN;
            int idx = cyc % VEC_LEN;
            uint32_t xw = static_cast<uint32_t>(cases[t].x_wide[idx]);
            uint32_t ctrl = (cases[t].s_tok & 0xFu)
                          | ((static_cast<uint32_t>(cases[t].e_dyadic[idx]) & 0x7u) << 4)
                          | ((idx == 0 ? 1u : 0u) << 7)
                          | ((idx == VEC_LEN - 1 ? 1u : 0u) << 8);
            dut->valid_i = 1;
            dut->op_mode_i = 0;
            dut->data_a_i = static_cast<uint16_t>(xw & 0xFFFFu);
            dut->data_b_i = static_cast<uint16_t>((xw >> 16) & 0xFFFFu);
            dut->ctrl_i = ctrl;
        } else {
            drive_idle(dut);
        }

        tick(dut);

        // Check Mode 0 x_mig output (latency = 1)
        if (cyc < total) {
            int t = cyc / VEC_LEN;
            int idx = cyc % VEC_LEN;
            if (!dut->valid_o || dut->out_mode_o != 0) {
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                int16_t got = static_cast<int16_t>(dut->out_a_o);
                res.obs_x_mig[t][idx] = got;
                if (got != cases[t].ref_x_mig[idx]) {
                    if (res.mismatches < 10) {
                        std::cerr << "RMS x_mig mismatch tok=" << cases[t].name << " idx=" << idx
                                  << " got=" << got << " ref=" << cases[t].ref_x_mig[idx] << "\n";
                    }
                    ++res.mismatches;
                }
                ++mig_seen;
            }
        } else {
            if (dut->valid_o) {
                ++res.mismatches;
                res.ii1_ok = false;
            }
        }

        // Check shared LOD+ROM scalar output (latency = 10 cycles from eof)
        bool expect_sc = false;
        int exp_t = -1;
        if (cyc >= (VEC_LEN - 1) + (RMS_SCALAR_LAT - 1)) {
            int src = cyc - (RMS_SCALAR_LAT - 1);
            if (src < total && (src % VEC_LEN) == (VEC_LEN - 1)) {
                expect_sc = true;
                exp_t = src / VEC_LEN;
            }
        }
        if (expect_sc) {
            if (!dut->scalar_valid_o || dut->scalar_is_attn_o != 0) {
                std::cerr << "RMS missing/corrupt scalar_valid_o tok=" << cases[exp_t].name << "\n";
                ++res.mismatches;
                res.ii1_ok = false;
            } else {
                uint16_t gm = static_cast<uint16_t>(dut->scalar_mant_o);
                uint8_t gr = static_cast<uint8_t>(dut->scalar_rshift_o);
                res.obs_mant[exp_t] = gm;
                res.obs_rshift[exp_t] = gr;
                if (gm != cases[exp_t].ref_mant || gr != cases[exp_t].ref_rshift) {
                    std::cerr << "RMS scalar mismatch tok=" << cases[exp_t].name
                              << " got=(" << gm << "," << int(gr) << ") ref=("
                              << cases[exp_t].ref_mant << "," << cases[exp_t].ref_rshift << ")\n";
                    ++res.mismatches;
                }
                ++scalar_seen;
            }
        } else if (dut->scalar_valid_o) {
            std::cerr << "RMS unexpected scalar_valid_o at cyc=" << cyc << "\n";
            ++res.mismatches;
            res.ii1_ok = false;
        }
    }

    if (mig_seen != total || scalar_seen != n_tok) {
        res.ii1_ok = false;
        ++res.mismatches;
    }
    res.vectors = total;
    return res;
}

struct RopeRunResult {
    int64_t mismatches = 0;
    int64_t vectors = 0;
    bool ii1_ok = true;
    std::vector<int16_t> obs_x;
    std::vector<int16_t> obs_y;
};

RopeRunResult run_rope_batch(Vdut *dut, const std::vector<RopeRec> &recs, bool pulse_clr_first) {
    RopeRunResult res;
    if (pulse_clr_first) {
        dut->valid_i = 0;
        dut->op_mode_i = 2;
        dut->data_a_i = 0;
        dut->data_b_i = 0;
        dut->ctrl_i = (1u << 6);  // phase_clr = 1
        tick(dut);
        if (dut->valid_o || dut->scalar_valid_o) {
            ++res.mismatches;
            res.ii1_ok = false;
        }
    }

    const int n = static_cast<int>(recs.size());
    const int drain = ROPE_LAT + 2;
    res.obs_x.assign(n, 0);
    res.obs_y.assign(n, 0);
    int seen = 0;

    for (int cyc = 0; cyc < n + drain; ++cyc) {
        if (cyc < n) {
            const auto &r = recs[cyc];
            uint32_t ctrl = (static_cast<uint32_t>(r.pair_idx) & 0x1Fu)
                          | ((static_cast<uint32_t>(r.phase_adv) & 1u) << 5)
                          | ((static_cast<uint32_t>(r.use_override) & 1u) << 7)
                          | (static_cast<uint32_t>(r.bam16) << 8);
            dut->valid_i = 1;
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

struct AttnRowObs {
    std::vector<TileMetaRec> metas;
    std::vector<WeightRec> weights;
    uint16_t mant = 0;
    uint8_t rshift = 0;
    bool got_norm = false;
    std::vector<int64_t> hw_o_q10;
    int tiles_skipped = 0;
    int rescales = 0;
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

    // Stream ALL rows back-to-back at continuous II=1 with ZERO bubbles between rows!
    struct InputBeat {
        int row;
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
            beats.push_back({r, ac.streamed_scores[i], ctrl});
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
            dut->op_mode_i = 1;
            dut->data_a_i = static_cast<uint16_t>(beats[cyc].score);
            dut->data_b_i = 0;
            dut->ctrl_i = beats[cyc].ctrl;
        } else {
            drive_idle(dut);
        }

        tick(dut);

        if (dut->tile_meta_valid_o) {
            while (meta_row < n_rows && res.rows[meta_row].metas.size() >= cases[meta_row].tile_metas.size()) {
                ++meta_row;
            }
            if (meta_row < n_rows) {
                TileMetaRec m{
                    static_cast<uint8_t>(dut->tile_v_skip_o),
                    static_cast<uint8_t>(dut->rescale_en_o),
                    static_cast<uint8_t>(dut->dM_o)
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
                        static_cast<uint8_t>(dut->out_flags_o & 0x1Fu)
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
                std::cerr << "Attn scalar_is_attn_o != 1!\n";
                ++res.mismatches;
                res.ii1_ok = false;
            } else if (norm_row < n_rows) {
                res.rows[norm_row].mant = static_cast<uint16_t>(dut->scalar_mant_o);
                res.rows[norm_row].rshift = static_cast<uint8_t>(dut->scalar_rshift_o);
                res.rows[norm_row].got_norm = true;
                ++norm_row;
            } else {
                ++res.mismatches;
                res.ii1_ok = false;
            }
        }
    }

    // Verify every tile meta, weight, flag, scalar norm, and RTL-reconstructed O_acc!
    for (int r = 0; r < n_rows; ++r) {
        const auto &ac = cases[r];
        auto &obs = res.rows[r];

        if (obs.metas.size() != ac.tile_metas.size()) {
            std::cerr << "Attn meta count mismatch row=" << ac.name
                      << " got=" << obs.metas.size() << " ref=" << ac.tile_metas.size() << "\n";
            ++res.mismatches;
            res.ii1_ok = false;
        } else {
            for (size_t i = 0; i < ac.tile_metas.size(); ++i) {
                if (obs.metas[i].tile_v_skip != ac.tile_metas[i].tile_v_skip ||
                    obs.metas[i].rescale_en != ac.tile_metas[i].rescale_en ||
                    obs.metas[i].dm != ac.tile_metas[i].dm) {
                    ++res.mismatches;
                }
            }
        }

        if (obs.weights.size() != ac.weights_out.size()) {
            std::cerr << "Attn weight count mismatch row=" << ac.name
                      << " got=" << obs.weights.size() << " ref=" << ac.weights_out.size() << "\n";
            ++res.mismatches;
            res.ii1_ok = false;
        } else {
            for (size_t i = 0; i < ac.weights_out.size(); ++i) {
                if (obs.weights[i].w_o != ac.weights_out[i].w_o ||
                    obs.weights[i].flags != ac.weights_out[i].flags) {
                    if (res.mismatches < 10) {
                        std::cerr << "Attn weight mismatch row=" << ac.name << " i=" << i
                                  << " got=(" << obs.weights[i].w_o << "," << int(obs.weights[i].flags)
                                  << ") ref=(" << ac.weights_out[i].w_o << "," << int(ac.weights_out[i].flags) << ")\n";
                    }
                    ++res.mismatches;
                }
            }
        }

        if (!obs.got_norm || obs.mant != ac.norm.mant || obs.rshift != ac.norm.rshift) {
            std::cerr << "Attn norm mismatch row=" << ac.name
                      << " got=(" << obs.mant << "," << int(obs.rshift)
                      << ") ref=(" << ac.norm.mant << "," << ac.norm.rshift << ")\n";
            ++res.mismatches;
        }

        // Reconstruct O_acc directly from observed RTL outputs (tile_metas + weights + scalar mant/rshift)
        std::vector<int64_t> o_acc(D_HEAD, 0);
        size_t w_idx = 0;
        for (size_t step = 0; step < obs.metas.size() && step < ac.tile_order.size(); ++step) {
            const auto &tm = obs.metas[step];
            if (tm.tile_v_skip) {
                obs.tiles_skipped++;
                continue;
            }
            if (tm.rescale_en) {
                obs.rescales++;
                for (int c = 0; c < D_HEAD; ++c) {
                    o_acc[c] = round_rshift_s64(o_acc[c], tm.dm);
                }
            }
            uint32_t base = ac.tile_order[step] * TILE_BC;
            for (int j = 0; j < TILE_BC && w_idx < obs.weights.size(); ++j, ++w_idx) {
                uint16_t w = obs.weights[w_idx].w_o;
                bool eskip = (obs.weights[w_idx].flags & 1u) != 0;
                if (!eskip && w != 0) {
                    const int16_t *vj = &ac.v_flat[(base + j) * D_HEAD];
                    for (int c = 0; c < D_HEAD; ++c) {
                        o_acc[c] += static_cast<int64_t>(w) * static_cast<int64_t>(vj[c]);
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

struct SwigluRunResult {
    int64_t mismatches = 0;
    int64_t vectors = 0;
    bool ii1_ok = true;
    std::vector<int16_t> obs_y;
};

SwigluRunResult run_swiglu_batch(Vdut *dut, const std::vector<SwigluRec> &recs) {
    SwigluRunResult res;
    const int n = static_cast<int>(recs.size());
    const int drain = SWIGLU_LAT + 2;
    res.obs_y.assign(n, 0);
    int seen = 0;

    for (int cyc = 0; cyc < n + drain; ++cyc) {
        if (cyc < n) {
            dut->valid_i = 1;
            dut->op_mode_i = 3;
            dut->data_a_i = static_cast<uint16_t>(recs[cyc].gate);
            dut->data_b_i = static_cast<uint16_t>(recs[cyc].up);
            dut->ctrl_i = static_cast<uint32_t>(recs[cyc].submode & 0x3u);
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
                int16_t gy = static_cast<int16_t>(dut->out_a_o);
                res.obs_y[out_idx] = gy;
                if (gy != recs[out_idx].gold) {
                    if (res.mismatches < 10) {
                        std::cerr << "SwiGLU mismatch idx=" << out_idx
                                  << " sub=" << int(recs[out_idx].submode)
                                  << " g=" << recs[out_idx].gate << " u=" << recs[out_idx].up
                                  << " got=" << gy << " ref=" << recs[out_idx].gold << "\n";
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

bool run_midstream_1cycle_reset_test(Vdut *dut, const SuiteData &suite) {
    bool pass = true;

    // Populate pipelines across ALL 4 engines + shared LOD/ROM simultaneously!
    for (int k = 0; k < 16; ++k) {
        dut->rst_n = 1;
        dut->valid_i = 1;
        int m = k % 4;
        dut->op_mode_i = static_cast<uint8_t>(m);
        dut->data_a_i = static_cast<uint16_t>(4096 + k * 13);
        dut->data_b_i = static_cast<uint16_t>(2048);
        if (m == 0) {
            dut->ctrl_i = (1u << 8) | (k == 0 ? (1u << 7) : 0u);  // eof=1 to saturate LOD!
        } else if (m == 1) {
            dut->ctrl_i = 10u | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7);
        } else if (m == 2) {
            dut->ctrl_i = (k & 31) | (1u << 5);
        } else {
            dut->ctrl_i = 2u;
        }
        tick(dut);
    }

    // Assert rst_n = 0 for EXACTLY 1 cycle (even while valid_i remains asserted!)
    dut->rst_n = 0;
    dut->valid_i = 1;
    dut->op_mode_i = 0;
    dut->ctrl_i = (1u << 8);
    tick(dut);

    if (dut->valid_o != 0 || dut->scalar_valid_o != 0 ||
        dut->tile_meta_valid_o != 0 || dut->tile_v_skip_o != 0 || dut->rescale_en_o != 0) {
        std::cerr << "1-cycle reset failed to clear valid outputs immediately!\n";
        pass = false;
    }

    // Deassert rst_n, hold valid_i=0 for 24 cycles -> ZERO phantom outputs allowed!
    dut->rst_n = 1;
    drive_idle(dut);
    for (int k = 0; k < 24; ++k) {
        tick(dut);
        if (dut->valid_o != 0 || dut->scalar_valid_o != 0 ||
            dut->tile_meta_valid_o != 0 || dut->tile_v_skip_o != 0 || dut->rescale_en_o != 0) {
            std::cerr << "Phantom valid output detected at cycle " << k << " after 1-cycle reset!\n";
            pass = false;
        }
    }

    // Post-reset functional recovery check across all 4 engines
    auto rec_rms = run_rmsnorm_batch(dut, {suite.real_rms[0]});
    auto rec_sw = run_swiglu_batch(dut, std::vector<SwigluRec>(suite.syn_swiglu.begin(), suite.syn_swiglu.begin() + 64));
    if (rec_rms.mismatches != 0 || !rec_rms.ii1_ok || rec_sw.mismatches != 0 || !rec_sw.ii1_ok) {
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

    // -------------------------------------------------------------------------
    // Phase A: Synthetic Full-Layer Back-to-Back Sequence
    //          RMSNorm -> RoPE -> ShiftFlashAttn -> RMSNorm(2) -> SwiGLU
    // -------------------------------------------------------------------------
    auto syn_rms1 = run_rmsnorm_batch(dut, suite.syn_rms);
    auto syn_rope_acc = run_rope_batch(dut, suite.syn_rope_acc, true);
    auto syn_rope_ovr = run_rope_batch(dut, suite.syn_rope_ovr, true);
    auto syn_attn = run_attn_batch(dut, suite.syn_attn);
    // Second RMSNorm stage right after Shift-FlashAttn (proves clean shared LOD+ROM turn-around!)
    std::vector<RmsCase> syn_rms2_cases(suite.syn_rms.begin(), suite.syn_rms.begin() + 2);
    auto syn_rms2 = run_rmsnorm_batch(dut, syn_rms2_cases);
    auto syn_sw = run_swiglu_batch(dut, suite.syn_swiglu);

    total_mismatches += syn_rms1.mismatches + syn_rope_acc.mismatches + syn_rope_ovr.mismatches
                      + syn_attn.mismatches + syn_rms2.mismatches + syn_sw.mismatches;
    total_vectors += syn_rms1.vectors + syn_rope_acc.vectors + syn_rope_ovr.vectors
                   + syn_attn.vectors + syn_rms2.vectors + syn_sw.vectors;
    ii1_pass = ii1_pass && syn_rms1.ii1_ok && syn_rope_acc.ii1_ok && syn_rope_ovr.ii1_ok
            && syn_attn.ii1_ok && syn_rms2.ii1_ok && syn_sw.ii1_ok;

    // -------------------------------------------------------------------------
    // Phase B: REAL SmolLM2-135M Tensor Replay (RTL-in-the-Loop!)
    // -------------------------------------------------------------------------
    auto real_rms = run_rmsnorm_batch(dut, suite.real_rms);
    auto real_rope = run_rope_batch(dut, suite.real_rope, true);
    auto real_attn = run_attn_batch(dut, suite.real_attn);

    int64_t real_sw_mismatches = 0;
    int64_t real_sw_vectors = 0;
    bool real_sw_ii1 = true;
    std::vector<SwigluRunResult> real_sw_runs;
    for (const auto &grp : suite.real_swiglu) {
        auto rr = run_swiglu_batch(dut, grp.recs);
        real_sw_mismatches += rr.mismatches;
        real_sw_vectors += rr.vectors;
        real_sw_ii1 = real_sw_ii1 && rr.ii1_ok;
        real_sw_runs.push_back(std::move(rr));
    }

    int64_t real_total_mismatches = real_rms.mismatches + real_rope.mismatches
                                  + real_attn.mismatches + real_sw_mismatches;
    int64_t real_total_vectors = real_rms.vectors + real_rope.vectors
                               + real_attn.vectors + real_sw_vectors;
    total_mismatches += real_total_mismatches;
    total_vectors += real_total_vectors;
    ii1_pass = ii1_pass && real_rms.ii1_ok && real_rope.ii1_ok && real_attn.ii1_ok && real_sw_ii1;

    // -------------------------------------------------------------------------
    // Phase C: Mid-Stream 1-Cycle Synchronous Reset Check
    // -------------------------------------------------------------------------
    bool reset_1cycle_pass = run_midstream_1cycle_reset_test(dut, suite);

    // -------------------------------------------------------------------------
    // Compute Exact FP64 Accuracy Metrics on REAL SmolLM2-135M RTL Outputs
    // -------------------------------------------------------------------------
    // 1. Real RMSNorm
    std::vector<VecMetrics> real_rms_plain_m, real_rms_gamma_m;
    std::vector<double> all_real_hw, all_real_fp;
    for (size_t t = 0; t < suite.real_rms.size(); ++t) {
        const auto &tc = suite.real_rms[t];
        double scale = static_cast<double>(real_rms.obs_mant[t]) / std::ldexp(1.0, real_rms.obs_rshift[t]);
        std::vector<double> y_plain(VEC_LEN), y_gam(VEC_LEN);
        for (int j = 0; j < VEC_LEN; ++j) {
            y_plain[j] = (static_cast<double>(tc.ref_x_sh[j]) * scale) / SCALE_Q610;
            y_gam[j] = (static_cast<double>(real_rms.obs_x_mig[t][j]) * tc.gamma_res[j] * scale) / SCALE_Q610;
            all_real_hw.push_back(y_gam[j]);
            all_real_fp.push_back(tc.y_fp_gamma[j]);
        }
        real_rms_plain_m.push_back(compute_vec_metrics(y_plain, tc.y_fp_plain));
        real_rms_gamma_m.push_back(compute_vec_metrics(y_gam, tc.y_fp_gamma));
    }

    // 2. Real CORDIC-RoPE
    std::vector<double> rope_hw_vec, rope_fp_vec;
    const double inv_k10 = 1.0 / suite.k10;
    for (size_t i = 0; i < suite.real_rope.size(); ++i) {
        rope_hw_vec.push_back((static_cast<double>(real_rope.obs_x[i]) / SCALE_Q610) * inv_k10);
        rope_hw_vec.push_back((static_cast<double>(real_rope.obs_y[i]) / SCALE_Q610) * inv_k10);
        rope_fp_vec.push_back(suite.real_rope[i].fp_x);
        rope_fp_vec.push_back(suite.real_rope[i].fp_y);
    }
    VecMetrics real_rope_m = compute_vec_metrics(rope_hw_vec, rope_fp_vec);

    // 3. Real Shift-FlashAttn
    std::vector<VecMetrics> real_attn_m;
    std::vector<double> attn_all_hw, attn_all_fp;
    for (size_t r = 0; r < suite.real_attn.size(); ++r) {
        std::vector<double> o_hw(D_HEAD);
        for (int c = 0; c < D_HEAD; ++c) {
            o_hw[c] = static_cast<double>(real_attn.rows[r].hw_o_q10[c]) / SCALE_Q610;
            attn_all_hw.push_back(o_hw[c]);
            attn_all_fp.push_back(suite.real_attn[r].fp64_out[c]);
        }
        real_attn_m.push_back(compute_vec_metrics(o_hw, suite.real_attn[r].fp64_out));
    }
    VecMetrics real_attn_agg = compute_vec_metrics(attn_all_hw, attn_all_fp);

    // 4. Real SwiGLU
    std::vector<VecMetrics> real_sw_inrange_m, real_sw_full_m;
    std::vector<double> sw_inrange_hw, sw_inrange_fp;
    for (size_t g = 0; g < suite.real_swiglu.size(); ++g) {
        std::vector<double> hw_act, fp_act, hw_all, fp_all;
        for (size_t i = 0; i < suite.real_swiglu[g].recs.size(); ++i) {
            double h = static_cast<double>(real_sw_runs[g].obs_y[i]) / SCALE_Q610;
            double f = suite.real_swiglu[g].recs[i].fp64;
            hw_all.push_back(h);
            fp_all.push_back(f);
            if (suite.real_swiglu[g].recs[i].is_active) {
                hw_act.push_back(h);
                fp_act.push_back(f);
                sw_inrange_hw.push_back(h);
                sw_inrange_fp.push_back(f);
            }
        }
        real_sw_inrange_m.push_back(compute_vec_metrics(hw_act, fp_act));
        real_sw_full_m.push_back(compute_vec_metrics(hw_all, fp_all));
    }
    VecMetrics real_sw_agg = compute_vec_metrics(sw_inrange_hw, sw_inrange_fp);

    // Aggregate top-level active FP64 metrics across all 4 engines on REAL SmolLM2 tensors
    std::vector<double> agg_hw, agg_fp;
    agg_hw.insert(agg_hw.end(), all_real_hw.begin(), all_real_hw.end());
    agg_fp.insert(agg_fp.end(), all_real_fp.begin(), all_real_fp.end());
    agg_hw.insert(agg_hw.end(), rope_hw_vec.begin(), rope_hw_vec.end());
    agg_fp.insert(agg_fp.end(), rope_fp_vec.begin(), rope_fp_vec.end());
    agg_hw.insert(agg_hw.end(), attn_all_hw.begin(), attn_all_hw.end());
    agg_fp.insert(agg_fp.end(), attn_all_fp.begin(), attn_all_fp.end());
    agg_hw.insert(agg_hw.end(), sw_inrange_hw.begin(), sw_inrange_hw.end());
    agg_fp.insert(agg_fp.end(), sw_inrange_fp.begin(), sw_inrange_fp.end());
    VecMetrics overall_real_m = compute_vec_metrics(agg_hw, agg_fp);

    // Write real_smollm2_rtl_verification.json directly from Verilator RTL replay!
    {
        std::ofstream jf("real_smollm2_rtl_verification.json");
        jf << std::setprecision(10);
        jf << "{\n"
           << "  \"model\": \"HuggingFaceTB/SmolLM2-135M\",\n"
           << "  \"rtl_top\": \"sf_unified_nongemm_top\",\n"
           << "  \"bit_exact\": " << (real_total_mismatches == 0 ? "true" : "false") << ",\n"
           << "  \"total_mismatches\": " << real_total_mismatches << ",\n"
           << "  \"total_real_vectors\": " << real_total_vectors << ",\n"
           << "  \"overall_cosine\": " << overall_real_m.cosine << ",\n"
           << "  \"overall_rmse\": " << overall_real_m.rmse << ",\n"
           << "  \"overall_max_abs_err\": " << overall_real_m.max_abs_err << ",\n"
           << "  \"rmsnorm\": {\n"
           << "    \"mismatches\": " << real_rms.mismatches << ",\n"
           << "    \"vectors\": " << real_rms.vectors << ",\n"
           << "    \"tokens\": [\n";
        for (size_t t = 0; t < suite.real_rms.size(); ++t) {
            jf << "      {\n"
               << "        \"name\": \"" << suite.real_rms[t].name << "\",\n"
               << "        \"s_tok\": " << suite.real_rms[t].s_tok << ",\n"
               << "        \"obs_mant\": " << real_rms.obs_mant[t] << ",\n"
               << "        \"obs_rshift\": " << static_cast<int>(real_rms.obs_rshift[t]) << ",\n"
               << "        \"plain_cosine\": " << real_rms_plain_m[t].cosine << ",\n"
               << "        \"plain_rmse\": " << real_rms_plain_m[t].rmse << ",\n"
               << "        \"dyadic_gamma_cosine\": " << real_rms_gamma_m[t].cosine << ",\n"
               << "        \"dyadic_gamma_rmse\": " << real_rms_gamma_m[t].rmse << "\n"
               << "      }" << (t + 1 < suite.real_rms.size() ? "," : "") << "\n";
        }
        jf << "    ]\n"
           << "  },\n"
           << "  \"cordic_rope\": {\n"
           << "    \"mismatches\": " << real_rope.mismatches << ",\n"
           << "    \"pairs_tested\": " << real_rope.vectors << ",\n"
           << "    \"cosine\": " << real_rope_m.cosine << ",\n"
           << "    \"rmse\": " << real_rope_m.rmse << ",\n"
           << "    \"max_abs_err\": " << real_rope_m.max_abs_err << "\n"
           << "  },\n"
           << "  \"shift_flash_attn\": {\n"
           << "    \"mismatches\": " << real_attn.mismatches << ",\n"
           << "    \"scores_tested\": " << real_attn.vectors << ",\n"
           << "    \"aggregate_cosine\": " << real_attn_agg.cosine << ",\n"
           << "    \"aggregate_rmse\": " << real_attn_agg.rmse << ",\n"
           << "    \"rows\": [\n";
        for (size_t r = 0; r < suite.real_attn.size(); ++r) {
            jf << "      {\n"
               << "        \"name\": \"" << suite.real_attn[r].name << "\",\n"
               << "        \"tau\": " << suite.real_attn[r].tau << ",\n"
               << "        \"tiles_skipped\": " << real_attn.rows[r].tiles_skipped << ",\n"
               << "        \"tiles_total\": " << suite.real_attn[r].tile_order.size() << ",\n"
               << "        \"rescales\": " << real_attn.rows[r].rescales << ",\n"
               << "        \"obs_mant\": " << real_attn.rows[r].mant << ",\n"
               << "        \"obs_rshift\": " << static_cast<int>(real_attn.rows[r].rshift) << ",\n"
               << "        \"cosine\": " << real_attn_m[r].cosine << ",\n"
               << "        \"rmse\": " << real_attn_m[r].rmse << ",\n"
               << "        \"max_abs_err\": " << real_attn_m[r].max_abs_err << "\n"
               << "      }" << (r + 1 < suite.real_attn.size() ? "," : "") << "\n";
        }
        jf << "    ]\n"
           << "  },\n"
           << "  \"swiglu\": {\n"
           << "    \"mismatches\": " << real_sw_mismatches << ",\n"
           << "    \"pairs_tested\": " << real_sw_vectors << ",\n"
           << "    \"in_range_aggregate_cosine\": " << real_sw_agg.cosine << ",\n"
           << "    \"in_range_aggregate_rmse\": " << real_sw_agg.rmse << ",\n"
           << "    \"vectors\": [\n";
        for (size_t g = 0; g < suite.real_swiglu.size(); ++g) {
            jf << "      {\n"
               << "        \"name\": \"" << suite.real_swiglu[g].name << "\",\n"
               << "        \"layer\": " << suite.real_swiglu[g].layer << ",\n"
               << "        \"pos\": " << suite.real_swiglu[g].pos << ",\n"
               << "        \"in_range_cosine\": " << real_sw_inrange_m[g].cosine << ",\n"
               << "        \"in_range_rmse\": " << real_sw_inrange_m[g].rmse << ",\n"
               << "        \"full_cosine\": " << real_sw_full_m[g].cosine << ",\n"
               << "        \"full_rmse\": " << real_sw_full_m[g].rmse << "\n"
               << "      }" << (g + 1 < suite.real_swiglu.size() ? "," : "") << "\n";
        }
        jf << "    ]\n"
           << "  }\n"
           << "}\n";
    }

    bool bit_exact = (total_mismatches == 0);

    // Emit canonical shiftflash_hw_v1.py JSON report on stdout
    std::cout << std::setprecision(12);
    std::cout << "{\n"
              << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n"
              << "  \"mismatches\": " << total_mismatches << ",\n"
              << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n"
              << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n"
              << "  \"latency\": " << ROPE_LAT << ",\n"
              << "  \"per_mode_latency\": {\"rmsnorm_mig\": " << RMS_MIG_LAT
              << ", \"rmsnorm_scalar_eof\": " << RMS_SCALAR_LAT
              << ", \"cordic_rope\": " << ROPE_LAT
              << ", \"swiglu\": " << SWIGLU_LAT << "},\n"
              << "  \"vectors_tested\": " << total_vectors << ",\n"
              << "  \"max_abs_err\": " << overall_real_m.max_abs_err << ",\n"
              << "  \"mse\": " << overall_real_m.mse << ",\n"
              << "  \"cosine\": " << overall_real_m.cosine << ",\n"
              << "  \"real_smollm2_mismatches\": " << real_total_mismatches << ",\n"
              << "  \"real_smollm2_vectors\": " << real_total_vectors << ",\n"
              << "  \"real_smollm2_peak_rmsnorm_s_tok\": " << suite.real_rms[0].s_tok << ",\n"
              << "  \"real_smollm2_peak_rmsnorm_plain_cosine\": " << real_rms_plain_m[0].cosine << ",\n"
              << "  \"real_smollm2_peak_rmsnorm_dyadic_cosine\": " << real_rms_gamma_m[0].cosine << ",\n"
              << "  \"real_smollm2_rope_cosine\": " << real_rope_m.cosine << ",\n"
              << "  \"real_smollm2_attn_cosine\": " << real_attn_agg.cosine << ",\n"
              << "  \"real_smollm2_swiglu_in_range_cosine\": " << real_sw_agg.cosine << "\n"
              << "}\n";

    delete dut;
    return (bit_exact && ii1_pass && reset_1cycle_pass) ? 0 : 1;
}
