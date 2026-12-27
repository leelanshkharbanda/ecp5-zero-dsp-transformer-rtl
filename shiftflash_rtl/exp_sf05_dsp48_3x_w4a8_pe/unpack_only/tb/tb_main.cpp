#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>

#include "Vdut.h"
#include "verilated.h"

namespace {

inline int32_t sext(uint32_t val, int bits) {
    uint32_t mask = (1u << bits) - 1u;
    uint32_t v = val & mask;
    uint32_t sign = 1u << (bits - 1);
    return (v & sign) ? static_cast<int32_t>(v - (1u << bits)) : static_cast<int32_t>(v);
}

inline void tick(Vdut& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

inline void sync_reset(Vdut& dut) {
    dut.rst_n = 0;
    dut.valid_i = 0;
    dut.prod_i = 0;
    tick(dut);
    dut.rst_n = 1;
}

inline void decode_index(uint64_t idx, int& w0, int& w1, int& w2, int& a) {
    w0 = static_cast<int>(idx & 15u) - 8;
    w1 = static_cast<int>((idx >> 4) & 15u) - 8;
    w2 = static_cast<int>((idx >> 8) & 15u) - 8;
    a  = static_cast<int>(idx >> 12) - 127;
}

inline uint64_t pack_prod34(int w0, int w1, int w2, int a) {
    int64_t w_pack = (static_cast<int64_t>(w2) << 22) +
                     (static_cast<int64_t>(w1) << 11) +
                      static_cast<int64_t>(w0);
    int64_t prod = w_pack * static_cast<int64_t>(a);
    return static_cast<uint64_t>(prod) & ((1ull << 34) - 1ull);
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vdut dut;

    constexpr int kLatency = 2;  // REG_INPUT = 1: input reg + output reg
    constexpr uint64_t kExhaustiveTotal = 255ull * 16ull * 16ull * 16ull;  // 1,044,480

    uint64_t mismatches = 0;
    bool ii1_pass = true;
    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double dot_xy = 0.0;
    double norm_x = 0.0;
    double norm_y = 0.0;

    // 1. Exhaustive 1,044,480-vector II = 1 streaming pass
    {
        sync_reset(dut);
        uint64_t out_idx = 0;
        for (uint64_t cyc = 0; cyc < kExhaustiveTotal + static_cast<uint64_t>(kLatency); ++cyc) {
            if (cyc < kExhaustiveTotal) {
                int w0, w1, w2, a;
                decode_index(cyc, w0, w1, w2, a);
                dut.rst_n = 1;
                dut.valid_i = 1;
                dut.prod_i = pack_prod34(w0, w1, w2, a);
            } else {
                dut.valid_i = 0;
            }
            tick(dut);

            bool expect_valid = (cyc >= static_cast<uint64_t>(kLatency - 1)) && (out_idx < kExhaustiveTotal);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                ii1_pass = false;
            }
            if (dut.valid_out && out_idx < kExhaustiveTotal) {
                int w0, w1, w2, a;
                decode_index(out_idx, w0, w1, w2, a);
                const int32_t g0 = w0 * a;
                const int32_t g1 = w1 * a;
                const int32_t g2 = w2 * a;
                const int32_t p0 = sext(dut.p0_o, 11);
                const int32_t p1 = sext(dut.p1_o, 11);
                const int32_t p2 = sext(dut.p2_o, 11);

                if (p0 != g0 || p1 != g1 || p2 != g2) {
                    if (mismatches < 10) {
                        std::cerr << "Unpack mismatch idx=" << out_idx << "\n";
                    }
                    ++mismatches;
                }
                const double e0 = std::abs(static_cast<double>(p0 - g0));
                const double e1 = std::abs(static_cast<double>(p1 - g1));
                const double e2 = std::abs(static_cast<double>(p2 - g2));
                if (e0 > max_abs_err) max_abs_err = e0;
                if (e1 > max_abs_err) max_abs_err = e1;
                if (e2 > max_abs_err) max_abs_err = e2;
                sum_sq_err += e0 * e0 + e1 * e1 + e2 * e2;
                dot_xy += static_cast<double>(p0) * g0 + static_cast<double>(p1) * g1 + static_cast<double>(p2) * g2;
                norm_x += static_cast<double>(p0) * p0 + static_cast<double>(p1) * p1 + static_cast<double>(p2) * p2;
                norm_y += static_cast<double>(g0) * g0 + static_cast<double>(g1) * g1 + static_cast<double>(g2) * g2;
                ++out_idx;
            }
        }
        if (out_idx != kExhaustiveTotal) ii1_pass = false;
    }

    // 2. Mid-stream 1-cycle rst_n = 0 check
    bool reset_1cycle_pass = true;
    {
        sync_reset(dut);
        for (int cyc = 0; cyc < kLatency + 6; ++cyc) {
            dut.rst_n = 1;
            dut.valid_i = 1;
            dut.prod_i = pack_prod34(-8, 7, -5, -127);
            tick(dut);
        }
        if (!dut.valid_out) reset_1cycle_pass = false;

        dut.rst_n = 0;
        dut.valid_i = 1;
        tick(dut);
        if (dut.valid_out != 0 || dut.p0_o != 0 || dut.p1_o != 0 || dut.p2_o != 0) {
            reset_1cycle_pass = false;
        }

        dut.rst_n = 1;
        dut.valid_i = 0;
        for (int cyc = 0; cyc < kLatency + 6; ++cyc) {
            tick(dut);
            if (dut.valid_out != 0) reset_1cycle_pass = false;
        }
    }

    const bool bit_exact = (mismatches == 0);
    const double mse = sum_sq_err / static_cast<double>(3ull * kExhaustiveTotal);
    const double cosine = (norm_x > 0.0 && norm_y > 0.0) ? (dot_xy / std::sqrt(norm_x * norm_y)) : 1.0;

    std::cout << std::setprecision(12)
              << "{\n"
              << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n"
              << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n"
              << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n"
              << "  \"latency\": " << kLatency << ",\n"
              << "  \"vectors_tested\": " << kExhaustiveTotal << ",\n"
              << "  \"mismatches\": " << mismatches << ",\n"
              << "  \"max_abs_err\": " << max_abs_err << ",\n"
              << "  \"mse\": " << mse << ",\n"
              << "  \"cosine\": " << cosine << "\n"
              << "}\n";

    return (bit_exact && ii1_pass && reset_1cycle_pass) ? 0 : 1;
}
