#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

#include "Vdut.h"
#include "verilated.h"

namespace {

inline int32_t sext(uint32_t val, int bits) {
    uint32_t mask = (1u << bits) - 1u;
    uint32_t v = val & mask;
    uint32_t sign = 1u << (bits - 1);
    return (v & sign) ? static_cast<int32_t>(v - (1u << bits)) : static_cast<int32_t>(v);
}

inline int32_t wrap20(int64_t val) {
    return sext(static_cast<uint32_t>(val & 0xFFFFFu), 20);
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
    dut.acc_clear_i = 0;
    dut.w0_i = 0;
    dut.w1_i = 0;
    dut.a_i = 0;
    tick(dut);
    dut.rst_n = 1;
}

struct Vec {
    int8_t w0;
    int8_t w1;
    int8_t a;
    uint8_t acc_clear;
    int32_t p0_gold;
    int32_t p1_gold;
    int32_t acc0_gold;
    int32_t acc1_gold;
};

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vdut dut;

    constexpr int kLatency = 3;
    constexpr size_t kExhaustiveTotal = 256u * 16u * 16u;  // 65,536

    // Build exhaustive 65,536-vector table with periodic acc_clear every 64 beats
    // (1,024 consecutive dot products at II = 1, zero idle bubbles).
    std::vector<Vec> vecs;
    vecs.reserve(kExhaustiveTotal);

    int32_t run_acc0 = 0;
    int32_t run_acc1 = 0;
    size_t idx = 0;
    for (int a = -128; a <= 127; ++a) {
        for (int w1 = -8; w1 <= 7; ++w1) {
            for (int w0 = -8; w0 <= 7; ++w0) {
                uint8_t clr = ((idx % 64u) == 0u) ? 1u : 0u;
                int32_t p0 = w0 * a;
                int32_t p1 = w1 * a;
                run_acc0 = clr ? wrap20(p0) : wrap20(static_cast<int64_t>(run_acc0) + p0);
                run_acc1 = clr ? wrap20(p1) : wrap20(static_cast<int64_t>(run_acc1) + p1);
                vecs.push_back(Vec{
                    static_cast<int8_t>(w0),
                    static_cast<int8_t>(w1),
                    static_cast<int8_t>(a),
                    clr,
                    p0,
                    p1,
                    run_acc0,
                    run_acc1,
                });
                ++idx;
            }
        }
    }

    uint64_t prod_mismatches = 0;
    uint64_t acc_mismatches = 0;
    bool ii1_pass = true;
    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double dot_xy = 0.0;
    double norm_x = 0.0;
    double norm_y = 0.0;

    // -------------------------------------------------------------------------
    // Test 1: Exhaustive 65,536-combination back-to-back II = 1 streaming
    // -------------------------------------------------------------------------
    {
        sync_reset(dut);
        size_t out_idx = 0;
        const size_t n = vecs.size();
        for (size_t cyc = 0; cyc < n + static_cast<size_t>(kLatency); ++cyc) {
            if (cyc < n) {
                dut.rst_n = 1;
                dut.valid_i = 1;
                dut.acc_clear_i = vecs[cyc].acc_clear;
                dut.w0_i = static_cast<uint8_t>(vecs[cyc].w0) & 0xFu;
                dut.w1_i = static_cast<uint8_t>(vecs[cyc].w1) & 0xFu;
                dut.a_i = static_cast<uint8_t>(vecs[cyc].a);
            } else {
                dut.valid_i = 0;
                dut.acc_clear_i = 0;
            }
            tick(dut);

            bool expect_valid = (cyc >= static_cast<size_t>(kLatency - 1)) && (out_idx < n);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                ii1_pass = false;
            }
            if (dut.valid_out && out_idx < n) {
                const Vec& v = vecs[out_idx];
                int32_t got_p0 = sext(dut.p0_o, 12);
                int32_t got_p1 = sext(dut.p1_o, 12);
                int32_t got_acc0 = sext(dut.acc0_o, 20);
                int32_t got_acc1 = sext(dut.acc1_o, 20);

                if (got_p0 != v.p0_gold || got_p1 != v.p1_gold) {
                    if (prod_mismatches < 10) {
                        std::cerr << "Product mismatch at idx=" << out_idx
                                  << " w0=" << int(v.w0) << " w1=" << int(v.w1)
                                  << " a=" << int(v.a)
                                  << " got=(" << got_p0 << "," << got_p1 << ")"
                                  << " gold=(" << v.p0_gold << "," << v.p1_gold << ")\n";
                    }
                    ++prod_mismatches;
                }
                if (got_acc0 != v.acc0_gold || got_acc1 != v.acc1_gold) {
                    if (acc_mismatches < 10) {
                        std::cerr << "Acc mismatch at idx=" << out_idx
                                  << " got=(" << got_acc0 << "," << got_acc1 << ")"
                                  << " gold=(" << v.acc0_gold << "," << v.acc1_gold << ")\n";
                    }
                    ++acc_mismatches;
                }

                const double e0 = std::abs(static_cast<double>(got_p0 - v.p0_gold));
                const double e1 = std::abs(static_cast<double>(got_p1 - v.p1_gold));
                if (e0 > max_abs_err) max_abs_err = e0;
                if (e1 > max_abs_err) max_abs_err = e1;
                sum_sq_err += e0 * e0 + e1 * e1;

                dot_xy += static_cast<double>(got_p0) * v.p0_gold + static_cast<double>(got_p1) * v.p1_gold;
                norm_x += static_cast<double>(got_p0) * got_p0 + static_cast<double>(got_p1) * got_p1;
                norm_y += static_cast<double>(v.p0_gold) * v.p0_gold + static_cast<double>(v.p1_gold) * v.p1_gold;

                ++out_idx;
            }
        }
        if (out_idx != n) {
            ii1_pass = false;
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Mid-stream 1-cycle rst_n = 0 check (zero phantom valid outputs)
    // -------------------------------------------------------------------------
    bool reset_1cycle_pass = true;
    {
        sync_reset(dut);
        // Fill entire pipeline and accumulate non-zero values
        for (int cyc = 0; cyc < kLatency + 10; ++cyc) {
            dut.rst_n = 1;
            dut.valid_i = 1;
            dut.acc_clear_i = (cyc == 0) ? 1 : 0;
            dut.w0_i = static_cast<uint8_t>(-8) & 0xFu;
            dut.w1_i = static_cast<uint8_t>(7) & 0xFu;
            dut.a_i = static_cast<uint8_t>(-128);
            tick(dut);
        }
        if (!dut.valid_out || sext(dut.acc0_o, 20) == 0 || sext(dut.acc1_o, 20) == 0) {
            reset_1cycle_pass = false;
        }

        // Assert rst_n = 0 for EXACTLY ONE clock cycle while valid_i stays 1
        dut.rst_n = 0;
        dut.valid_i = 1;
        dut.acc_clear_i = 0;
        dut.w0_i = static_cast<uint8_t>(-8) & 0xFu;
        dut.w1_i = static_cast<uint8_t>(-8) & 0xFu;
        dut.a_i = static_cast<uint8_t>(-128);
        tick(dut);
        if (dut.valid_out != 0 || dut.acc0_o != 0 || dut.acc1_o != 0 || dut.p0_o != 0 || dut.p1_o != 0) {
            std::cerr << "1-cycle reset did not immediately clear outputs!\n";
            reset_1cycle_pass = false;
        }

        // Release rst_n = 1 with valid_i = 0 for latency + 8 cycles: ZERO phantoms allowed
        dut.rst_n = 1;
        dut.valid_i = 0;
        dut.acc_clear_i = 0;
        for (int cyc = 0; cyc < kLatency + 8; ++cyc) {
            tick(dut);
            if (dut.valid_out != 0 || dut.acc0_o != 0 || dut.acc1_o != 0) {
                std::cerr << "Phantom output detected " << (cyc + 1) << " cycles after 1-cycle rst_n!\n";
                reset_1cycle_pass = false;
            }
        }

        // Resume clean II = 1 streaming post-reset and verify exact outputs
        const size_t resume_n = 32;
        size_t seen = 0;
        for (size_t cyc = 0; cyc < resume_n + static_cast<size_t>(kLatency); ++cyc) {
            if (cyc < resume_n) {
                dut.valid_i = 1;
                dut.acc_clear_i = vecs[cyc].acc_clear;
                dut.w0_i = static_cast<uint8_t>(vecs[cyc].w0) & 0xFu;
                dut.w1_i = static_cast<uint8_t>(vecs[cyc].w1) & 0xFu;
                dut.a_i = static_cast<uint8_t>(vecs[cyc].a);
            } else {
                dut.valid_i = 0;
                dut.acc_clear_i = 0;
            }
            tick(dut);
            bool expect_valid = (cyc >= static_cast<size_t>(kLatency - 1)) && (seen < resume_n);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                reset_1cycle_pass = false;
            }
            if (dut.valid_out && seen < resume_n) {
                const Vec& v = vecs[seen];
                if (sext(dut.p0_o, 12) != v.p0_gold ||
                    sext(dut.p1_o, 12) != v.p1_gold ||
                    sext(dut.acc0_o, 20) != v.acc0_gold ||
                    sext(dut.acc1_o, 20) != v.acc1_gold) {
                    reset_1cycle_pass = false;
                }
                ++seen;
            }
        }
        if (seen != resume_n) {
            reset_1cycle_pass = false;
        }
    }

    const bool bit_exact = (prod_mismatches == 0 && acc_mismatches == 0);
    const double mse = sum_sq_err / static_cast<double>(2u * kExhaustiveTotal);
    const double cosine = (norm_x > 0.0 && norm_y > 0.0) ? (dot_xy / std::sqrt(norm_x * norm_y)) : 1.0;

    std::cout << std::setprecision(12)
              << "{\n"
              << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n"
              << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n"
              << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n"
              << "  \"latency\": " << kLatency << ",\n"
              << "  \"vectors_tested\": " << kExhaustiveTotal << ",\n"
              << "  \"prod_mismatches\": " << prod_mismatches << ",\n"
              << "  \"acc_mismatches\": " << acc_mismatches << ",\n"
              << "  \"max_abs_err\": " << max_abs_err << ",\n"
              << "  \"mse\": " << mse << ",\n"
              << "  \"cosine\": " << cosine << "\n"
              << "}\n";

    return (bit_exact && ii1_pass && reset_1cycle_pass) ? 0 : 1;
}
