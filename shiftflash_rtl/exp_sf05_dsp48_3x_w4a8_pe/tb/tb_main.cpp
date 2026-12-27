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
    dut.w0_i = 0;
    dut.w1_i = 0;
    dut.w2_i = 0;
    dut.a_i = 0;
    tick(dut);
    dut.rst_n = 1;
}

inline void decode_index(uint64_t idx, int& w0, int& w1, int& w2, int& a) {
    w0 = static_cast<int>(idx & 15u) - 8;
    w1 = static_cast<int>((idx >> 4) & 15u) - 8;
    w2 = static_cast<int>((idx >> 8) & 15u) - 8;
    a  = static_cast<int>(idx >> 12) - 127;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vdut dut;

    constexpr int kLatency = 3;
    constexpr uint64_t kExhaustiveTotal = 255ull * 16ull * 16ull * 16ull;  // 1,044,480

    uint64_t mismatches = 0;
    bool ii1_pass = true;
    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double dot_xy = 0.0;
    double norm_x = 0.0;
    double norm_y = 0.0;

    // -------------------------------------------------------------------------
    // Test 1: EXHAUSTIVE 1,044,480-combination back-to-back II = 1 streaming
    // -------------------------------------------------------------------------
    {
        sync_reset(dut);
        uint64_t out_idx = 0;
        for (uint64_t cyc = 0; cyc < kExhaustiveTotal + static_cast<uint64_t>(kLatency); ++cyc) {
            if (cyc < kExhaustiveTotal) {
                int w0, w1, w2, a;
                decode_index(cyc, w0, w1, w2, a);
                dut.rst_n = 1;
                dut.valid_i = 1;
                dut.w0_i = static_cast<uint8_t>(w0) & 0xFu;
                dut.w1_i = static_cast<uint8_t>(w1) & 0xFu;
                dut.w2_i = static_cast<uint8_t>(w2) & 0xFu;
                dut.a_i  = static_cast<uint8_t>(static_cast<int8_t>(a));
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
                        std::cerr << "Mismatch idx=" << out_idx
                                  << " a=" << a << " w=(" << w0 << "," << w1 << "," << w2 << ")"
                                  << " got=(" << p0 << "," << p1 << "," << p2 << ")"
                                  << " gold=(" << g0 << "," << g1 << "," << g2 << ")\n";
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
        if (out_idx != kExhaustiveTotal) {
            ii1_pass = false;
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Negative-control boundary verification (a = -128, w0 = -8)
    // Confirms +1024 overflows 11-bit signed to -1024 and shifts p1 by +1.
    // -------------------------------------------------------------------------
    bool neg_control_confirmed = false;
    {
        sync_reset(dut);
        dut.valid_i = 1;
        dut.w0_i = static_cast<uint8_t>(-8) & 0xFu;
        dut.w1_i = 0;
        dut.w2_i = 0;
        dut.a_i  = static_cast<uint8_t>(static_cast<int8_t>(-128));
        tick(dut);
        dut.valid_i = 0;
        tick(dut);
        tick(dut);
        const int32_t nc_p0 = sext(dut.p0_o, 11);
        const int32_t nc_p1 = sext(dut.p1_o, 11);
        const int32_t nc_p2 = sext(dut.p2_o, 11);
        neg_control_confirmed = (dut.valid_out == 1) && (nc_p0 == -1024) && (nc_p1 == 1) && (nc_p2 == 0);
    }

    // -------------------------------------------------------------------------
    // Test 3: Mid-stream 1-cycle rst_n = 0 check (zero phantom valid outputs)
    // -------------------------------------------------------------------------
    bool reset_1cycle_pass = true;
    {
        sync_reset(dut);
        for (int cyc = 0; cyc < kLatency + 10; ++cyc) {
            dut.rst_n = 1;
            dut.valid_i = 1;
            dut.w0_i = static_cast<uint8_t>(-8) & 0xFu;
            dut.w1_i = static_cast<uint8_t>(7) & 0xFu;
            dut.w2_i = static_cast<uint8_t>(-5) & 0xFu;
            dut.a_i  = static_cast<uint8_t>(static_cast<int8_t>(-127));
            tick(dut);
        }
        if (!dut.valid_out) {
            reset_1cycle_pass = false;
        }

        // Assert rst_n = 0 for EXACTLY ONE cycle while valid_i stays 1
        dut.rst_n = 0;
        dut.valid_i = 1;
        tick(dut);
        if (dut.valid_out != 0 || dut.p0_o != 0 || dut.p1_o != 0 || dut.p2_o != 0) {
            std::cerr << "1-cycle reset failed to clear outputs immediately!\n";
            reset_1cycle_pass = false;
        }

        // Release rst_n = 1 with valid_i = 0 for latency + 8 cycles: ZERO phantoms
        dut.rst_n = 1;
        dut.valid_i = 0;
        for (int cyc = 0; cyc < kLatency + 8; ++cyc) {
            tick(dut);
            if (dut.valid_out != 0) {
                std::cerr << "Phantom valid_out " << (cyc + 1) << " cycles after 1-cycle rst_n!\n";
                reset_1cycle_pass = false;
            }
        }

        // Resume clean II = 1 streaming post-reset
        constexpr uint64_t resume_n = 32;
        uint64_t seen = 0;
        for (uint64_t cyc = 0; cyc < resume_n + static_cast<uint64_t>(kLatency); ++cyc) {
            if (cyc < resume_n) {
                int w0, w1, w2, a;
                decode_index(cyc * 31337ull % kExhaustiveTotal, w0, w1, w2, a);
                dut.valid_i = 1;
                dut.w0_i = static_cast<uint8_t>(w0) & 0xFu;
                dut.w1_i = static_cast<uint8_t>(w1) & 0xFu;
                dut.w2_i = static_cast<uint8_t>(w2) & 0xFu;
                dut.a_i  = static_cast<uint8_t>(static_cast<int8_t>(a));
            } else {
                dut.valid_i = 0;
            }
            tick(dut);
            bool expect_valid = (cyc >= static_cast<uint64_t>(kLatency - 1)) && (seen < resume_n);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                reset_1cycle_pass = false;
            }
            if (dut.valid_out && seen < resume_n) {
                int w0, w1, w2, a;
                decode_index(seen * 31337ull % kExhaustiveTotal, w0, w1, w2, a);
                if (sext(dut.p0_o, 11) != w0 * a ||
                    sext(dut.p1_o, 11) != w1 * a ||
                    sext(dut.p2_o, 11) != w2 * a) {
                    reset_1cycle_pass = false;
                }
                ++seen;
            }
        }
        if (seen != resume_n) {
            reset_1cycle_pass = false;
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
              << "  \"negative_control_overflow_confirmed\": " << (neg_control_confirmed ? "true" : "false") << ",\n"
              << "  \"latency\": " << kLatency << ",\n"
              << "  \"vectors_tested\": " << kExhaustiveTotal << ",\n"
              << "  \"mismatches\": " << mismatches << ",\n"
              << "  \"max_abs_err\": " << max_abs_err << ",\n"
              << "  \"mse\": " << mse << ",\n"
              << "  \"cosine\": " << cosine << "\n"
              << "}\n";

    return (bit_exact && ii1_pass && reset_1cycle_pass && neg_control_confirmed) ? 0 : 1;
}
