#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "Vdut.h"
#include "verilated.h"

namespace {

constexpr int VEC_LEN = 576;
constexpr int NUM_TOKENS = 32;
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

inline int64_t arith_rshift64(int64_t x, int sh) {
    if (sh <= 0) return x;
    if (x >= 0) return x >> sh;
    int64_t div = 1LL << sh;
    return (x - (div - 1)) / div;
}

inline int16_t arith_rshift16(int16_t x, int sh) {
    return static_cast<int16_t>(arith_rshift64(static_cast<int64_t>(x), sh));
}

struct TokenCase {
    std::string regime;
    int s_in;
    int s_tok;
    std::vector<double> x_real;
    std::vector<int16_t> x_i;
    std::vector<int16_t> gamma_q;
    std::vector<double> gamma_real;
    std::vector<int16_t> ref_y;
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
    int64_t elems = 0;
    double min_cos = 1.0;
};

TokenCase make_token(
    const std::string &regime,
    int s_in,
    int s_tok,
    double sigma,
    double spike,
    bool force_zero,
    std::mt19937_64 &rng,
    const std::array<uint16_t, 128> &lut
) {
    TokenCase tc;
    tc.regime = regime;
    tc.s_in = s_in;
    tc.s_tok = s_tok;
    tc.x_real.resize(VEC_LEN);
    tc.x_i.resize(VEC_LEN);
    tc.gamma_q.resize(VEC_LEN);
    tc.gamma_real.resize(VEC_LEN);
    tc.ref_y.resize(VEC_LEN);

    std::normal_distribution<double> nd(0.0, sigma);
    std::uniform_real_distribution<double> gd(0.5, 2.0);

    for (int j = 0; j < VEC_LEN; ++j) {
        tc.x_real[j] = force_zero ? 0.0 : nd(rng);
        double gr = gd(rng);
        int16_t gq = sat16(static_cast<int64_t>(std::llround(gr * 1024.0)));
        tc.gamma_q[j] = gq;
        tc.gamma_real[j] = static_cast<double>(gq) / 1024.0;
    }

    if (spike > 0.0) {
        tc.x_real[0] = spike;
        tc.x_real[137] = -0.62 * spike;
        tc.x_real[311] = 0.41 * spike;
    }

    uint64_t sum_sq = 0;
    std::vector<int16_t> x_sh_vec(VEC_LEN);
    for (int j = 0; j < VEC_LEN; ++j) {
        double scaled = (tc.x_real[j] / static_cast<double>(1 << s_in)) * 1024.0;
        tc.x_i[j] = sat16(static_cast<int64_t>(std::llround(scaled)));
        int16_t x_sh = arith_rshift16(tc.x_i[j], s_tok);
        x_sh_vec[j] = x_sh;
        int64_t sq = static_cast<int64_t>(x_sh) * static_cast<int64_t>(x_sh);
        sum_sq += static_cast<uint64_t>(sq);
    }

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

    for (int j = 0; j < VEC_LEN; ++j) {
        int64_t prod_norm = static_cast<int64_t>(x_sh_vec[j]) * static_cast<int64_t>(tc.ref_mant);
        int16_t x_norm = sat16(arith_rshift64(prod_norm, tc.ref_rshift));
        int64_t prod_gamma = static_cast<int64_t>(x_norm) * static_cast<int64_t>(tc.gamma_q[j]);
        int16_t y_q = sat16(arith_rshift64(prod_gamma + 512, 10));
        tc.ref_y[j] = y_q;
    }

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

    std::vector<TokenCase> tokens;
    tokens.reserve(NUM_TOKENS);

    for (int i = 0; i < 8; ++i) {
        int s_tok = (i < 4) ? 0 : ((i < 6) ? 1 : 2);
        tokens.push_back(make_token("normal", 0, s_tok, 0.6 + 0.3 * i, 0.0, false, rng, lut));
    }
    for (int i = 0; i < 8; ++i) {
        tokens.push_back(make_token("near_zero", 0, 0, 0.008 + 0.006 * i, 0.0, (i == 0), rng, lut));
    }
    for (int i = 0; i < 8; ++i) {
        int s_tok = (i < 4) ? 2 : 3;
        tokens.push_back(make_token("outlier_45", 1, s_tok, 1.2 + 0.1 * i, 45.0, false, rng, lut));
    }
    for (int i = 0; i < 8; ++i) {
        tokens.push_back(make_token("massive_spike_220", 3, 3, 1.4 + 0.15 * i, 220.0, false, rng, lut));
    }

    auto *dut = new Vdut;
    dut->clk = 0;
    dut->rst_n = 0;
    dut->x_i = 0;
    dut->s_tok_i = 0;
    dut->sof_i = 0;
    dut->eof_i = 0;
    dut->valid_i = 0;
    dut->gamma_i = 1024;

    tick(dut);
    tick(dut);
    dut->rst_n = 1;

    int64_t mismatches = 0;
    bool ii1_pass = true;
    int measured_first_out_latency = -1;
    std::vector<std::vector<int16_t>> obs_y(NUM_TOKENS);

    for (int t = 0; t < NUM_TOKENS; ++t) {
        const auto &tc = tokens[t];
        obs_y[t].reserve(VEC_LEN);

        // Wait until ready_o is high
        int wait_guard = 0;
        while (!dut->ready_o && wait_guard < 32) {
            dut->valid_i = 0;
            dut->sof_i = 0;
            dut->eof_i = 0;
            tick(dut);
            ++wait_guard;
        }
        if (!dut->ready_o) {
            ii1_pass = false;
            ++mismatches;
            break;
        }

        // Pass 1: stream all 576 elements back-to-back at II=1 (no idle bubbles)
        int cyc_from_sof = 0;
        for (int j = 0; j < VEC_LEN; ++j) {
            if (!dut->ready_o) {
                ii1_pass = false;
                ++mismatches;
            }
            dut->valid_i = 1;
            dut->sof_i = (j == 0) ? 1 : 0;
            dut->eof_i = (j == VEC_LEN - 1) ? 1 : 0;
            dut->s_tok_i = static_cast<uint8_t>(tc.s_tok & 0x7);
            dut->x_i = static_cast<uint16_t>(tc.x_i[j]);
            dut->gamma_i = static_cast<uint16_t>(tc.gamma_q[0]);
            tick(dut);
            ++cyc_from_sof;

            // During Pass 1, y_valid_o may still be draining from previous token? No, we wait for full token drain below.
            if (dut->y_valid_o) {
                ii1_pass = false;
                ++mismatches;
            }
        }

        // Deassert valid_i and wait through ST_WAIT_RSQRT + ST_PASS2 replay
        dut->valid_i = 0;
        dut->sof_i = 0;
        dut->eof_i = 0;
        dut->x_i = 0;

        int out_cnt = 0;
        int prev_valid_cyc = -1;
        int guard = 0;
        while (out_cnt < VEC_LEN && guard < VEC_LEN + 64) {
            // Supply gamma_i indexed by combinational gamma_addr_o before clock edge
            uint16_t gaddr = dut->gamma_addr_o;
            dut->gamma_i = static_cast<uint16_t>(
                (gaddr < VEC_LEN) ? tc.gamma_q[gaddr] : 1024
            );
            tick(dut);
            ++cyc_from_sof;
            ++guard;

            if (dut->y_valid_o) {
                if (out_cnt == 0) {
                    if (measured_first_out_latency < 0) {
                        measured_first_out_latency = cyc_from_sof;
                    }
                    if (!dut->y_sof_o) {
                        ii1_pass = false;
                        ++mismatches;
                    }
                } else {
                    // Must stream at II=1 with ZERO bubbles across all 576 outputs!
                    if (cyc_from_sof != prev_valid_cyc + 1) {
                        ii1_pass = false;
                        ++mismatches;
                    }
                }
                if (out_cnt == VEC_LEN - 1 && !dut->y_eof_o) {
                    ii1_pass = false;
                    ++mismatches;
                }
                int16_t got_y = static_cast<int16_t>(dut->y_o);
                obs_y[t].push_back(got_y);
                if (got_y != tc.ref_y[out_cnt]) {
                    if (mismatches < 10) {
                        std::cerr << "Y mismatch tok=" << t << " idx=" << out_cnt
                                  << " got=" << got_y << " ref=" << tc.ref_y[out_cnt] << "\n";
                    }
                    ++mismatches;
                }
                prev_valid_cyc = cyc_from_sof;
                ++out_cnt;
            }
        }
        if (out_cnt != VEC_LEN) {
            ii1_pass = false;
            ++mismatches;
        }
    }

    // -------------------------------------------------------------------------
    // Mid-Stream 1-Cycle Synchronous Reset Check (during active Pass 2 replay!)
    // -------------------------------------------------------------------------
    bool reset_1cycle_pass = true;
    const auto &rt = tokens[0];
    for (int j = 0; j < VEC_LEN; ++j) {
        dut->valid_i = 1;
        dut->sof_i = (j == 0) ? 1 : 0;
        dut->eof_i = (j == VEC_LEN - 1) ? 1 : 0;
        dut->s_tok_i = static_cast<uint8_t>(rt.s_tok & 0x7);
        dut->x_i = static_cast<uint16_t>(rt.x_i[j]);
        tick(dut);
    }
    dut->valid_i = 0;
    dut->sof_i = 0;
    dut->eof_i = 0;

    // Advance until Pass 2 is actively streaming y_valid_o == 1
    int saw_active_p2 = 0;
    for (int k = 0; k < 40; ++k) {
        uint16_t gaddr = dut->gamma_addr_o;
        dut->gamma_i = static_cast<uint16_t>((gaddr < VEC_LEN) ? rt.gamma_q[gaddr] : 1024);
        tick(dut);
        if (dut->y_valid_o) {
            ++saw_active_p2;
            if (saw_active_p2 >= 5) break;
        }
    }
    if (saw_active_p2 < 5) {
        reset_1cycle_pass = false;
    }

    // Assert rst_n = 0 for EXACTLY 1 cycle mid-Pass-2!
    dut->rst_n = 0;
    tick(dut);
    if (dut->y_valid_o != 0 || dut->y_sof_o != 0 || dut->y_eof_o != 0 || dut->ready_o != 1) {
        reset_1cycle_pass = false;
    }

    // Deassert rst_n, keep valid_i = 0, verify ZERO phantom y_valid_o for 20 cycles
    dut->rst_n = 1;
    for (int k = 0; k < 20; ++k) {
        tick(dut);
        if (dut->y_valid_o != 0) {
            reset_1cycle_pass = false;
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
        if (static_cast<int>(obs_y[t].size()) != VEC_LEN) continue;
        int r_idx = 0;
        for (int r = 0; r < 4; ++r) {
            if (tc.regime == regime_names[r]) r_idx = r;
        }

        double sum_x2 = 0.0;
        for (double v : tc.x_real) sum_x2 += v * v;
        double rms = std::sqrt(sum_x2 / static_cast<double>(VEC_LEN) + EPS_FP64);

        double tok_dot = 0.0, tok_na2 = 0.0, tok_nb2 = 0.0;
        for (int j = 0; j < VEC_LEN; ++j) {
            double y_ref = (tc.x_real[j] / rms) * tc.gamma_real[j];
            double y_hw = static_cast<double>(obs_y[t][j]) / 1024.0;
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
        }
        double tok_cos = (tok_na2 > 0.0 && tok_nb2 > 0.0)
                             ? (tok_dot / (std::sqrt(tok_na2) * std::sqrt(tok_nb2)))
                             : 1.0;
        rstats[r_idx].min_cos = std::min(rstats[r_idx].min_cos, tok_cos);
        rstats[r_idx].tokens++;
        overall.tokens++;
    }

    auto safe_cos = [](double dot, double na2, double nb2) -> double {
        if (na2 <= 0.0 || nb2 <= 0.0) return 1.0;
        return dot / (std::sqrt(na2) * std::sqrt(nb2));
    };

    double overall_mse = overall.sum_sq_err / static_cast<double>(overall.elems);
    double overall_cos = safe_cos(overall.sum_dot, overall.sum_na2, overall.sum_nb2);
    bool bit_exact = (mismatches == 0);

    std::cout << std::setprecision(12);
    std::cout << "{\n"
              << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n"
              << "  \"mismatches\": " << mismatches << ",\n"
              << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n"
              << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n"
              << "  \"latency\": " << measured_first_out_latency << ",\n"
              << "  \"stall_before_first_gemm_elem\": " << measured_first_out_latency << ",\n"
              << "  \"vec_len\": " << VEC_LEN << ",\n"
              << "  \"tokens_tested\": " << NUM_TOKENS << ",\n"
              << "  \"vectors_tested\": " << (NUM_TOKENS * VEC_LEN) << ",\n"
              << "  \"max_abs_err\": " << overall.max_abs_err << ",\n"
              << "  \"mse\": " << overall_mse << ",\n"
              << "  \"cosine\": " << overall_cos << ",\n"
              << "  \"per_regime\": {\n";
    for (int r = 0; r < 4; ++r) {
        double r_mse = rstats[r].sum_sq_err / static_cast<double>(rstats[r].elems);
        double r_cos = safe_cos(rstats[r].sum_dot, rstats[r].sum_na2, rstats[r].sum_nb2);
        std::cout << "    \"" << regime_names[r] << "\": {\n"
                  << "      \"tokens\": " << rstats[r].tokens << ",\n"
                  << "      \"elements\": " << rstats[r].elems << ",\n"
                  << "      \"max_abs_err\": " << rstats[r].max_abs_err << ",\n"
                  << "      \"mse\": " << r_mse << ",\n"
                  << "      \"cosine\": " << r_cos << ",\n"
                  << "      \"min_token_cosine\": " << rstats[r].min_cos << "\n"
                  << "    }" << (r < 3 ? "," : "") << "\n";
    }
    std::cout << "  }\n"
              << "}\n";

    delete dut;
    return (bit_exact && ii1_pass && reset_1cycle_pass) ? 0 : 1;
}
