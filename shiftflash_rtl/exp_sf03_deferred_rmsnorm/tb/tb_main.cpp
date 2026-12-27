#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "Vdut.h"
#include "verilated.h"

namespace {

constexpr int VEC_LEN = 576;
constexpr int NUM_TOKENS = 32;
constexpr int GEMM_FEED_LAT = 1;
constexpr int SCALAR_EOF_LAT = 10;
constexpr double EPS_FP64 = 1e-5;

std::array<uint16_t, 128> build_rsqrt_lut() {
    std::array<uint16_t, 128> lut{};
    for (int parity = 0; parity < 2; ++parity) {
        for (int r = 0; r < 64; ++r) {
            double val = (1.0 + (static_cast<double>(r) + 0.5) / 64.0) * (parity ? 2.0 : 1.0);
            int q = static_cast<int>(std::llround(4096.0 / std::sqrt(val)));
            lut[static_cast<size_t>((parity << 6) | r)] = static_cast<uint16_t>(q);
        }
    }
    return lut;
}

inline int16_t sat16(int64_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

inline int16_t arith_rshift16(int16_t x, int sh) {
    // Portable arithmetic right shift matching SystemVerilog >>>
    if (sh <= 0) return x;
    if (x >= 0) return static_cast<int16_t>(x >> sh);
    // Floor division by 2^sh for negative values
    int32_t xv = static_cast<int32_t>(x);
    int32_t div = 1 << sh;
    return static_cast<int16_t>((xv - (div - 1)) / div);
}

inline int16_t dyadic_migrate_ref(int16_t x_i, int s_tok, int e_dyadic, int16_t &x_sh_out) {
    int16_t x_sh = arith_rshift16(x_i, s_tok);
    x_sh_out = x_sh;
    int64_t shifted = 0;
    if (e_dyadic >= 0) {
        shifted = static_cast<int64_t>(x_sh) << e_dyadic;
    } else {
        shifted = static_cast<int64_t>(arith_rshift16(x_sh, -e_dyadic));
    }
    return sat16(shifted);
}

inline uint32_t dyn_compress_sq_ref(uint32_t u) {
    if (u == 0) return 0;
    int p = 31 - __builtin_clz(u);
    uint32_t m = 0;
    uint32_t sh = 0;
    if (p <= 5) {
        m = u;
        sh = 0;
    } else {
        sh = static_cast<uint32_t>(p - 5);
        uint32_t m_raw = (u + (1u << (sh - 1u))) >> sh;
        if (m_raw == 64u) {
            m = 32u;
            sh = sh + 1u;
        } else {
            m = m_raw;
        }
    }
    return (m * m) << (2u * sh);
}

struct TokenCase {
    std::string regime;
    int s_in;
    int s_tok;
    std::vector<double> x_real;
    std::vector<int16_t> x_i;
    std::vector<int8_t> e_dyadic;
    std::vector<int16_t> ref_x_sh;
    std::vector<int16_t> ref_x_mig;
    uint16_t ref_mant;
    uint8_t ref_rshift;
};

struct RegimeStats {
    int tokens = 0;
    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double sum_dot = 0.0;
    double sum_na2 = 0.0;
    double sum_nb2 = 0.0;
    double sum_gdot = 0.0;
    double sum_gna2 = 0.0;
    double sum_gnb2 = 0.0;
    int64_t elems = 0;
    double min_cos = 1.0;
    double min_dyadic_cos = 1.0;
};

TokenCase make_token(
    const std::string &regime,
    int s_in,
    int s_tok,
    double sigma,
    double spike,
    bool force_zero,
    bool force_sat_edges,
    std::mt19937_64 &rng,
    const std::array<uint16_t, 128> &lut
) {
    TokenCase tc;
    tc.regime = regime;
    tc.s_in = s_in;
    tc.s_tok = s_tok;
    tc.x_real.resize(VEC_LEN);
    tc.x_i.resize(VEC_LEN);
    tc.e_dyadic.resize(VEC_LEN);
    tc.ref_x_sh.resize(VEC_LEN);
    tc.ref_x_mig.resize(VEC_LEN);

    std::normal_distribution<double> nd(0.0, sigma);
    std::uniform_int_distribution<int> ed_dist(-3, 3);

    for (int j = 0; j < VEC_LEN; ++j) {
        double xr = force_zero ? 0.0 : nd(rng);
        tc.x_real[j] = xr;
        tc.e_dyadic[j] = static_cast<int8_t>(ed_dist(rng));
    }

    if (spike > 0.0) {
        tc.x_real[0] = spike;
        tc.x_real[137] = -0.62 * spike;
        tc.x_real[311] = 0.41 * spike;
    }

    for (int j = 0; j < VEC_LEN; ++j) {
        double scaled = (tc.x_real[j] / static_cast<double>(1 << s_in)) * 1024.0;
        tc.x_i[j] = sat16(static_cast<int64_t>(std::llround(scaled)));
    }

    if (force_sat_edges) {
        // Stress signed 16-bit extremes and dyadic saturation while keeping x_real consistent
        tc.x_i[10] = -32768;
        tc.x_real[10] = (-32768.0 / 1024.0) * static_cast<double>(1 << s_in);
        tc.e_dyadic[10] = 3;
        tc.x_i[11] = 32767;
        tc.x_real[11] = (32767.0 / 1024.0) * static_cast<double>(1 << s_in);
        tc.e_dyadic[11] = 3;
        tc.x_i[12] = -32768;
        tc.x_real[12] = (-32768.0 / 1024.0) * static_cast<double>(1 << s_in);
        tc.e_dyadic[12] = -3;
    }

    uint64_t sum_sq = 0;
    for (int j = 0; j < VEC_LEN; ++j) {
        int16_t x_sh = 0;
        tc.ref_x_mig[j] = dyadic_migrate_ref(tc.x_i[j], s_tok, tc.e_dyadic[j], x_sh);
        tc.ref_x_sh[j] = x_sh;
        uint32_t u = (x_sh < 0) ? static_cast<uint32_t>(-static_cast<int32_t>(x_sh))
                                : static_cast<uint32_t>(x_sh);
        sum_sq += static_cast<uint64_t>(dyn_compress_sq_ref(u));
    }

    // Exact 4-term CSD shift-add division by 576
    __uint128_t s128 = static_cast<__uint128_t>(sum_sq);
    uint64_t mean_sq = static_cast<uint64_t>(
        ((s128 << 10) - (s128 << 7) + (s128 << 4) - (s128 << 1) + (static_cast<__uint128_t>(1) << 18)) >> 19
    );
    uint64_t eps_q20 = std::max<uint64_t>(1ULL, 10ULL >> (2 * s_tok));
    uint32_t v_stat = static_cast<uint32_t>(mean_sq + eps_q20);
    int e = 31 - __builtin_clz(v_stat);
    uint32_t v_norm = v_stat << (31 - e);
    uint32_t r_idx = (v_norm >> 25) & 0x3Fu;
    uint32_t parity = static_cast<uint32_t>((e - 20) & 1);
    tc.ref_mant = lut[static_cast<size_t>((parity << 6) | r_idx)];
    tc.ref_rshift = static_cast<uint8_t>(2 + (e >> 1));
    return tc;
}

void tick(Vdut *dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    auto lut = build_rsqrt_lut();
    std::mt19937_64 rng(20260326ULL);

    // Build 32 diverse D=576 tokens across 4 regimes (18,432 streaming elements)
    std::vector<TokenCase> tokens;
    tokens.reserve(NUM_TOKENS);

    // 8 normal tokens (varying s_tok 0..2, including extreme value saturation check on token 7)
    for (int i = 0; i < 8; ++i) {
        int s_tok = (i < 4) ? 0 : ((i < 6) ? 1 : 2);
        double sigma = (i == 7) ? 2.5 : (0.6 + 0.3 * i);
        tokens.push_back(make_token("normal", 0, s_tok, sigma, 0.0, false, (i == 7), rng, lut));
    }
    // 8 near-zero tokens (token 8 is exact all-zeros; tokens 9..15 have tiny std)
    for (int i = 0; i < 8; ++i) {
        double sigma = 0.008 + 0.006 * i;
        tokens.push_back(make_token("near_zero", 0, 0, sigma, 0.0, (i == 0), false, rng, lut));
    }
    // 8 moderate outlier tokens (|x| = 45.0)
    for (int i = 0; i < 8; ++i) {
        int s_tok = (i < 4) ? 2 : 3;
        tokens.push_back(make_token("outlier_45", 1, s_tok, 1.2 + 0.1 * i, 45.0, false, false, rng, lut));
    }
    // 8 massive activation spike tokens (|x| = 220.0, SmolLM2-135M BOS / peak outlier regime)
    for (int i = 0; i < 8; ++i) {
        int s_tok = 3;
        tokens.push_back(make_token("massive_spike_220", 3, s_tok, 1.4 + 0.15 * i, 220.0, false, false, rng, lut));
    }

    auto *dut = new Vdut;
    dut->clk = 0;
    dut->rst_n = 0;
    dut->x_i = 0;
    dut->s_tok_i = 0;
    dut->e_dyadic_i = 0;
    dut->sof_i = 0;
    dut->eof_i = 0;
    dut->valid_i = 0;

    // Initial synchronous reset (2 cycles)
    tick(dut);
    tick(dut);
    dut->rst_n = 1;

    // -------------------------------------------------------------------------
    // Test 1: Continuous Back-to-Back II=1 Streaming of 32 Tokens (18,432 cycles)
    // Zero idle bubbles between token t eof and token t+1 sof!
    // -------------------------------------------------------------------------
    const int total_elems = NUM_TOKENS * VEC_LEN;
    const int drain_cycles = SCALAR_EOF_LAT + 4;
    int64_t mismatches = 0;
    int64_t mig_checked = 0;
    int64_t scalar_checked = 0;
    bool ii1_pass = true;

    std::vector<uint16_t> obs_mant(NUM_TOKENS, 0);
    std::vector<uint8_t> obs_rshift(NUM_TOKENS, 0);

    for (int cyc = 0; cyc < total_elems + drain_cycles; ++cyc) {
        if (cyc < total_elems) {
            int tok = cyc / VEC_LEN;
            int idx = cyc % VEC_LEN;
            dut->valid_i = 1;
            dut->sof_i = (idx == 0) ? 1 : 0;
            dut->eof_i = (idx == VEC_LEN - 1) ? 1 : 0;
            dut->s_tok_i = static_cast<uint8_t>(tokens[tok].s_tok & 0x7);
            dut->e_dyadic_i = static_cast<uint8_t>(tokens[tok].e_dyadic[idx] & 0x7);
            dut->x_i = static_cast<uint16_t>(tokens[tok].x_i[idx]);
        } else {
            dut->valid_i = 0;
            dut->sof_i = 0;
            dut->eof_i = 0;
            dut->s_tok_i = 0;
            dut->e_dyadic_i = 0;
            dut->x_i = 0;
        }

        tick(dut);

        // Check Parallel GEMM Feed output (latency = 1 cycle -> available on same tick after rising edge!)
        if (cyc < total_elems) {
            int tok = cyc / VEC_LEN;
            int idx = cyc % VEC_LEN;
            if (!dut->x_mig_valid_o) {
                ++mismatches;
                ii1_pass = false;
            } else {
                int16_t got_mig = static_cast<int16_t>(dut->x_mig_o);
                if (got_mig != tokens[tok].ref_x_mig[idx]) {
                    if (mismatches < 10) {
                        std::cerr << "MIG mismatch tok=" << tok << " idx=" << idx
                                  << " got=" << got_mig << " ref=" << tokens[tok].ref_x_mig[idx] << "\n";
                    }
                    ++mismatches;
                }
                ++mig_checked;
            }
        } else {
            if (dut->x_mig_valid_o) {
                ++mismatches;
                ii1_pass = false;
            }
        }

        // Check Scalar RMSNorm output (latency = 9 cycles from eof_i -> cyc_eof + 8 after tick)
        // Because cycle `c` inputs are sampled on tick `c`, Stage 1 updates on tick `c`,
        // Stage 9 (`inv_rms_valid_o`) updates on tick `c + 8` (9th posedge from input valid_i)!
        bool expect_scalar = false;
        int exp_tok = -1;
        if (cyc >= (VEC_LEN - 1) + (SCALAR_EOF_LAT - 1)) {
            int src_cyc = cyc - (SCALAR_EOF_LAT - 1);
            if (src_cyc < total_elems && (src_cyc % VEC_LEN) == (VEC_LEN - 1)) {
                expect_scalar = true;
                exp_tok = src_cyc / VEC_LEN;
            }
        }

        if (expect_scalar) {
            if (!dut->inv_rms_valid_o) {
                std::cerr << "Missing inv_rms_valid_o at cyc=" << cyc << " tok=" << exp_tok << "\n";
                ++mismatches;
                ii1_pass = false;
            } else {
                uint16_t got_m = static_cast<uint16_t>(dut->inv_rms_mant_o);
                uint8_t got_r = static_cast<uint8_t>(dut->inv_rms_rshift_o);
                obs_mant[exp_tok] = got_m;
                obs_rshift[exp_tok] = got_r;
                if (got_m != tokens[exp_tok].ref_mant || got_r != tokens[exp_tok].ref_rshift) {
                    std::cerr << "SCALAR mismatch tok=" << exp_tok
                              << " got=(" << got_m << "," << static_cast<int>(got_r) << ")"
                              << " ref=(" << tokens[exp_tok].ref_mant << ","
                              << static_cast<int>(tokens[exp_tok].ref_rshift) << ")\n";
                    ++mismatches;
                }
                ++scalar_checked;
            }
        } else {
            if (dut->inv_rms_valid_o) {
                std::cerr << "Unexpected inv_rms_valid_o at cyc=" << cyc << "\n";
                ++mismatches;
                ii1_pass = false;
            }
        }
    }

    if (mig_checked != total_elems || scalar_checked != NUM_TOKENS) {
        ii1_pass = false;
        ++mismatches;
    }

    // -------------------------------------------------------------------------
    // Test 2: Mid-Stream 1-Cycle Synchronous Reset Check
    // Fill ALL pipeline stages with active valid + eof pulses, assert rst_n=0
    // for EXACTLY 1 cycle, verify immediate clearing + zero phantom outputs!
    // -------------------------------------------------------------------------
    bool reset_1cycle_pass = true;
    for (int k = 0; k < 12; ++k) {
        dut->rst_n = 1;
        dut->valid_i = 1;
        dut->sof_i = (k == 0) ? 1 : 0;
        dut->eof_i = 1;  // Saturate EVERY post-EOF stage with valid pulses!
        dut->s_tok_i = 0;
        dut->e_dyadic_i = 1;
        dut->x_i = static_cast<uint16_t>(4096);
        tick(dut);
    }
    // Sanity: both outputs should currently be high before reset
    if (!dut->x_mig_valid_o || !dut->inv_rms_valid_o) {
        reset_1cycle_pass = false;
    }
    // Assert rst_n = 0 for EXACTLY 1 cycle (even while inputs remain asserted!)
    dut->rst_n = 0;
    dut->valid_i = 1;
    dut->eof_i = 1;
    tick(dut);
    if (dut->x_mig_valid_o != 0 || dut->inv_rms_valid_o != 0) {
        reset_1cycle_pass = false;
    }
    // Deassert rst_n, drop valid_i, verify ZERO phantom outputs for 16 cycles
    dut->rst_n = 1;
    dut->valid_i = 0;
    dut->sof_i = 0;
    dut->eof_i = 0;
    for (int k = 0; k < 16; ++k) {
        tick(dut);
        if (dut->x_mig_valid_o != 0 || dut->inv_rms_valid_o != 0) {
            reset_1cycle_pass = false;
        }
    }
    // Post-reset recovery token check (verify sum_acc cleared cleanly on reset)
    const TokenCase &rec_tok = tokens[0];
    for (int cyc = 0; cyc < VEC_LEN + SCALAR_EOF_LAT + 2; ++cyc) {
        if (cyc < VEC_LEN) {
            dut->valid_i = 1;
            dut->sof_i = (cyc == 0) ? 1 : 0;
            dut->eof_i = (cyc == VEC_LEN - 1) ? 1 : 0;
            dut->s_tok_i = static_cast<uint8_t>(rec_tok.s_tok & 0x7);
            dut->e_dyadic_i = static_cast<uint8_t>(rec_tok.e_dyadic[cyc] & 0x7);
            dut->x_i = static_cast<uint16_t>(rec_tok.x_i[cyc]);
        } else {
            dut->valid_i = 0;
            dut->sof_i = 0;
            dut->eof_i = 0;
        }
        tick(dut);
        if (cyc == (VEC_LEN - 1) + (SCALAR_EOF_LAT - 1)) {
            if (!dut->inv_rms_valid_o ||
                dut->inv_rms_mant_o != rec_tok.ref_mant ||
                dut->inv_rms_rshift_o != rec_tok.ref_rshift) {
                reset_1cycle_pass = false;
            }
        }
    }

    // -------------------------------------------------------------------------
    // FP64 End-to-End Accuracy Analysis across All 32 Tokens & Per Regime
    // -------------------------------------------------------------------------
    RegimeStats overall;
    std::array<std::string, 4> regime_names = {
        "normal", "near_zero", "outlier_45", "massive_spike_220"
    };
    std::array<RegimeStats, 4> rstats;

    for (int t = 0; t < NUM_TOKENS; ++t) {
        const auto &tc = tokens[t];
        int r_idx = 0;
        for (int r = 0; r < 4; ++r) {
            if (tc.regime == regime_names[r]) r_idx = r;
        }

        double sum_x2 = 0.0;
        for (double v : tc.x_real) sum_x2 += v * v;
        double rms = std::sqrt(sum_x2 / static_cast<double>(VEC_LEN) + EPS_FP64);
        double scale = static_cast<double>(obs_mant[t]) / static_cast<double>(1u << obs_rshift[t]);

        double tok_dot = 0.0, tok_na2 = 0.0, tok_nb2 = 0.0;
        double tok_gdot = 0.0, tok_gna2 = 0.0, tok_gnb2 = 0.0;

        for (int j = 0; j < VEC_LEN; ++j) {
            double y_ref = tc.x_real[j] / rms;
            double y_hw = (static_cast<double>(tc.ref_x_sh[j]) * scale) / 1024.0;
            double err = std::abs(y_ref - y_hw);

            overall.max_abs_err = std::max(overall.max_abs_err, err);
            overall.sum_sq_err += err * err;
            overall.sum_dot += y_ref * y_hw;
            overall.sum_na2 += y_ref * y_ref;
            overall.sum_nb2 += y_hw * y_hw;
            overall.elems++;

            rstats[r_idx].max_abs_err = std::max(rstats[r_idx].max_abs_err, err);
            rstats[r_idx].sum_sq_err += err * err;
            rstats[r_idx].sum_dot += y_ref * y_hw;
            rstats[r_idx].sum_na2 += y_ref * y_ref;
            rstats[r_idx].sum_nb2 += y_hw * y_hw;
            rstats[r_idx].elems++;

            tok_dot += y_ref * y_hw;
            tok_na2 += y_ref * y_ref;
            tok_nb2 += y_hw * y_hw;

            // Dyadic gamma-migrated output accuracy (skip saturated extreme token 7 from unclipped dyadic check? No, include all honestly!)
            double g_pow = std::ldexp(1.0, tc.e_dyadic[j]);
            double yg_ref = y_ref * g_pow;
            double yg_hw = (static_cast<double>(tc.ref_x_mig[j]) * scale) / 1024.0;
            overall.sum_gdot += yg_ref * yg_hw;
            overall.sum_gna2 += yg_ref * yg_ref;
            overall.sum_gnb2 += yg_hw * yg_hw;
            rstats[r_idx].sum_gdot += yg_ref * yg_hw;
            rstats[r_idx].sum_gna2 += yg_ref * yg_ref;
            rstats[r_idx].sum_gnb2 += yg_hw * yg_hw;
            tok_gdot += yg_ref * yg_hw;
            tok_gna2 += yg_ref * yg_ref;
            tok_gnb2 += yg_hw * yg_hw;
        }

        double tok_cos = (tok_na2 > 0.0 && tok_nb2 > 0.0)
                             ? (tok_dot / (std::sqrt(tok_na2) * std::sqrt(tok_nb2)))
                             : 1.0;
        double tok_gcos = (tok_gna2 > 0.0 && tok_gnb2 > 0.0)
                              ? (tok_gdot / (std::sqrt(tok_gna2) * std::sqrt(tok_gnb2)))
                              : 1.0;
        rstats[r_idx].min_cos = std::min(rstats[r_idx].min_cos, tok_cos);
        rstats[r_idx].min_dyadic_cos = std::min(rstats[r_idx].min_dyadic_cos, tok_gcos);
        rstats[r_idx].tokens++;
        overall.tokens++;
    }

    auto safe_cos = [](double dot, double na2, double nb2) -> double {
        if (na2 <= 0.0 || nb2 <= 0.0) return 1.0;
        return dot / (std::sqrt(na2) * std::sqrt(nb2));
    };

    double overall_mse = overall.sum_sq_err / static_cast<double>(overall.elems);
    double overall_cos = safe_cos(overall.sum_dot, overall.sum_na2, overall.sum_nb2);
    double overall_gcos = safe_cos(overall.sum_gdot, overall.sum_gna2, overall.sum_gnb2);

    bool bit_exact = (mismatches == 0);

    std::cout << std::setprecision(12);
    std::cout << "{\n"
              << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n"
              << "  \"mismatches\": " << mismatches << ",\n"
              << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n"
              << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n"
              << "  \"latency\": " << GEMM_FEED_LAT << ",\n"
              << "  \"gemm_feed_latency\": " << GEMM_FEED_LAT << ",\n"
              << "  \"scalar_eof_latency\": " << SCALAR_EOF_LAT << ",\n"
              << "  \"vec_len\": " << VEC_LEN << ",\n"
              << "  \"tokens_tested\": " << NUM_TOKENS << ",\n"
              << "  \"vectors_tested\": " << total_elems << ",\n"
              << "  \"max_abs_err\": " << overall.max_abs_err << ",\n"
              << "  \"mse\": " << overall_mse << ",\n"
              << "  \"cosine\": " << overall_cos << ",\n"
              << "  \"dyadic_cosine\": " << overall_gcos << ",\n"
              << "  \"per_regime\": {\n";
    for (int r = 0; r < 4; ++r) {
        double r_mse = rstats[r].sum_sq_err / static_cast<double>(rstats[r].elems);
        double r_cos = safe_cos(rstats[r].sum_dot, rstats[r].sum_na2, rstats[r].sum_nb2);
        double r_gcos = safe_cos(rstats[r].sum_gdot, rstats[r].sum_gna2, rstats[r].sum_gnb2);
        std::cout << "    \"" << regime_names[r] << "\": {\n"
                  << "      \"tokens\": " << rstats[r].tokens << ",\n"
                  << "      \"elements\": " << rstats[r].elems << ",\n"
                  << "      \"max_abs_err\": " << rstats[r].max_abs_err << ",\n"
                  << "      \"mse\": " << r_mse << ",\n"
                  << "      \"cosine\": " << r_cos << ",\n"
                  << "      \"min_token_cosine\": " << rstats[r].min_cos << ",\n"
                  << "      \"dyadic_cosine\": " << r_gcos << "\n"
                  << "    }" << (r < 3 ? "," : "") << "\n";
    }
    std::cout << "  }\n"
              << "}\n";

    delete dut;
    return (bit_exact && ii1_pass && reset_1cycle_pass) ? 0 : 1;
}
