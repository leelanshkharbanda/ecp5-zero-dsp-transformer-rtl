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
    uint32_t n_silu;
    uint32_t n_gelu;
    uint32_t n_swiglu;
    uint32_t n_stream;
};

struct ActRec {
    int16_t gate;
    int16_t gold;
    double fp64;
};

struct SwigluRec {
    int16_t gate;
    int16_t up;
    int16_t gold;
    uint16_t active;
    double fp64;
};

struct StreamRec {
    uint8_t mode;
    uint8_t pad;
    int16_t gate;
    int16_t up;
    int16_t gold;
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

int detect_latency(Vdut& dut) {
    dut.rst_n = 0;
    dut.valid_in = 0;
    dut.mode_i = 0;
    dut.gate_i = 0;
    dut.up_i = 0;
    for (int i = 0; i < 4; ++i) tick(dut);

    dut.rst_n = 1;
    dut.valid_in = 1;
    dut.mode_i = 0;
    dut.gate_i = 1024;
    dut.up_i = 1024;
    tick(dut);
    if (dut.valid_out) return 1;

    dut.valid_in = 0;
    for (int cyc = 2; cyc <= 64; ++cyc) {
        tick(dut);
        if (dut.valid_out) return cyc;
    }
    throw std::runtime_error("DUT never asserted valid_out within 64 cycles");
}

void sync_reset(Vdut& dut) {
    dut.rst_n = 0;
    dut.valid_in = 0;
    dut.mode_i = 0;
    dut.gate_i = 0;
    dut.up_i = 0;
    tick(dut);
    dut.rst_n = 1;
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
    std::vector<ActRec> silu_vecs;
    std::vector<ActRec> gelu_vecs;
    std::vector<SwigluRec> swiglu_vecs;
    std::vector<StreamRec> stream_vecs;

    try {
        read_exact(pipe, &hdr, sizeof(hdr));
        silu_vecs.resize(hdr.n_silu);
        gelu_vecs.resize(hdr.n_gelu);
        swiglu_vecs.resize(hdr.n_swiglu);
        stream_vecs.resize(hdr.n_stream);

        read_exact(pipe, silu_vecs.data(), silu_vecs.size() * sizeof(ActRec));
        read_exact(pipe, gelu_vecs.data(), gelu_vecs.size() * sizeof(ActRec));
        read_exact(pipe, swiglu_vecs.data(), swiglu_vecs.size() * sizeof(SwigluRec));
        read_exact(pipe, stream_vecs.data(), stream_vecs.size() * sizeof(StreamRec));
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

    uint64_t mismatches = 0;
    uint64_t total_vectors = 0;
    bool ii1_pass = true;

    ErrStats silu_stats, gelu_stats, swiglu_stats, agg_stats;

    auto run_act_sweep = [&](uint8_t mode, const std::vector<ActRec>& vecs, ErrStats& stats) {
        sync_reset(dut);
        const size_t n = vecs.size();
        size_t out_idx = 0;
        for (size_t cyc = 0; cyc < n + static_cast<size_t>(latency); ++cyc) {
            if (cyc < n) {
                dut.valid_in = 1;
                dut.mode_i = mode;
                dut.gate_i = static_cast<uint16_t>(vecs[cyc].gate);
                dut.up_i = 0;
            } else {
                dut.valid_in = 0;
            }
            tick(dut);

            bool expect_valid = (cyc >= static_cast<size_t>(latency - 1)) && (out_idx < n);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                ii1_pass = false;
            }
            if (dut.valid_out && out_idx < n) {
                int16_t got = static_cast<int16_t>(dut.y_o);
                if (got != vecs[out_idx].gold) {
                    if (mismatches < 10) {
                        std::cerr << "Mismatch mode=" << static_cast<int>(mode)
                                  << " gate=" << vecs[out_idx].gate
                                  << " got=" << got << " gold=" << vecs[out_idx].gold << "\n";
                    }
                    mismatches++;
                }
                if (vecs[out_idx].gate >= -8192 && vecs[out_idx].gate <= 8192) {
                    double got_f = static_cast<double>(got) / SCALE;
                    stats.add(got_f, vecs[out_idx].fp64);
                    agg_stats.add(got_f, vecs[out_idx].fp64);
                }
                out_idx++;
                total_vectors++;
            }
        }
        if (out_idx != n) ii1_pass = false;
    };

    // 1. Exhaustive 65,536 SiLU (mode 0)
    run_act_sweep(0, silu_vecs, silu_stats);

    // 2. Exhaustive 65,536 GELU (mode 1)
    run_act_sweep(1, gelu_vecs, gelu_stats);

    // 3. 16,384 SwiGLU pairs (mode 2)
    {
        sync_reset(dut);
        const size_t n = swiglu_vecs.size();
        size_t out_idx = 0;
        for (size_t cyc = 0; cyc < n + static_cast<size_t>(latency); ++cyc) {
            if (cyc < n) {
                dut.valid_in = 1;
                dut.mode_i = 2;
                dut.gate_i = static_cast<uint16_t>(swiglu_vecs[cyc].gate);
                dut.up_i = static_cast<uint16_t>(swiglu_vecs[cyc].up);
            } else {
                dut.valid_in = 0;
            }
            tick(dut);

            bool expect_valid = (cyc >= static_cast<size_t>(latency - 1)) && (out_idx < n);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                ii1_pass = false;
            }
            if (dut.valid_out && out_idx < n) {
                int16_t got = static_cast<int16_t>(dut.y_o);
                if (got != swiglu_vecs[out_idx].gold) {
                    if (mismatches < 10) {
                        std::cerr << "Mismatch SwiGLU gate=" << swiglu_vecs[out_idx].gate
                                  << " up=" << swiglu_vecs[out_idx].up
                                  << " got=" << got << " gold=" << swiglu_vecs[out_idx].gold << "\n";
                    }
                    mismatches++;
                }
                if (swiglu_vecs[out_idx].active) {
                    double got_f = static_cast<double>(got) / SCALE;
                    swiglu_stats.add(got_f, swiglu_vecs[out_idx].fp64);
                    agg_stats.add(got_f, swiglu_vecs[out_idx].fp64);
                }
                out_idx++;
                total_vectors++;
            }
        }
        if (out_idx != n) ii1_pass = false;
    }

    // 4. Back-to-back II=1 interleaved mode streaming (0, 1, 2) with zero bubbles
    {
        sync_reset(dut);
        const size_t n = stream_vecs.size();
        size_t out_idx = 0;
        for (size_t cyc = 0; cyc < n + static_cast<size_t>(latency); ++cyc) {
            if (cyc < n) {
                dut.valid_in = 1;
                dut.mode_i = stream_vecs[cyc].mode;
                dut.gate_i = static_cast<uint16_t>(stream_vecs[cyc].gate);
                dut.up_i = static_cast<uint16_t>(stream_vecs[cyc].up);
            } else {
                dut.valid_in = 0;
            }
            tick(dut);

            bool expect_valid = (cyc >= static_cast<size_t>(latency - 1)) && (out_idx < n);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                ii1_pass = false;
            }
            if (dut.valid_out && out_idx < n) {
                int16_t got = static_cast<int16_t>(dut.y_o);
                if (got != stream_vecs[out_idx].gold) {
                    if (mismatches < 10) {
                        std::cerr << "Mismatch II=1 stream idx=" << out_idx
                                  << " mode=" << static_cast<int>(stream_vecs[out_idx].mode)
                                  << " got=" << got << " gold=" << stream_vecs[out_idx].gold << "\n";
                    }
                    mismatches++;
                }
                out_idx++;
                total_vectors++;
            }
        }
        if (out_idx != n) ii1_pass = false;
    }

    // 5. Mid-stream 1-cycle rst_n = 0 assertion proving zero phantom valid outputs
    bool reset_1cycle_pass = true;
    {
        sync_reset(dut);
        // Fill entire pipeline completely
        for (int cyc = 0; cyc < latency + 16; ++cyc) {
            dut.rst_n = 1;
            dut.valid_in = 1;
            dut.mode_i = cyc % 3;
            dut.gate_i = static_cast<uint16_t>(1024 + cyc * 17);
            dut.up_i = static_cast<uint16_t>(2048 - cyc * 13);
            tick(dut);
        }
        if (!dut.valid_out) {
            reset_1cycle_pass = false;
        }

        // Assert rst_n = 0 for EXACTLY ONE clock cycle while valid_in stays 1!
        dut.rst_n = 0;
        dut.valid_in = 1;
        dut.mode_i = 2;
        dut.gate_i = 4096;
        dut.up_i = 4096;
        tick(dut);
        if (dut.valid_out != 0) {
            reset_1cycle_pass = false;
        }

        // Release rst_n = 1 with valid_in = 0 for latency + 6 cycles: ZERO phantom valids allowed!
        dut.rst_n = 1;
        dut.valid_in = 0;
        for (int cyc = 0; cyc < latency + 6; ++cyc) {
            tick(dut);
            if (dut.valid_out != 0) {
                std::cerr << "PHANTOM valid_out detected " << (cyc + 1)
                          << " cycles after 1-cycle rst_n!\n";
                reset_1cycle_pass = false;
            }
        }

        // Resume clean streaming post-reset and verify exact latency & bit-exactness
        const int resume_n = 16;
        int out_seen = 0;
        for (int cyc = 0; cyc < resume_n + latency; ++cyc) {
            if (cyc < resume_n) {
                dut.valid_in = 1;
                dut.mode_i = stream_vecs[cyc].mode;
                dut.gate_i = static_cast<uint16_t>(stream_vecs[cyc].gate);
                dut.up_i = static_cast<uint16_t>(stream_vecs[cyc].up);
            } else {
                dut.valid_in = 0;
            }
            tick(dut);
            bool expect_valid = (cyc >= latency - 1) && (out_seen < resume_n);
            if (static_cast<bool>(dut.valid_out) != expect_valid) {
                reset_1cycle_pass = false;
            }
            if (dut.valid_out && out_seen < resume_n) {
                int16_t got = static_cast<int16_t>(dut.y_o);
                if (got != stream_vecs[out_seen].gold) {
                    reset_1cycle_pass = false;
                    mismatches++;
                }
                out_seen++;
            }
        }
        if (out_seen != resume_n) reset_1cycle_pass = false;
    }

    const bool bit_exact = (mismatches == 0);

    std::cout << std::setprecision(12)
              << "{\n"
              << "  \"bit_exact\": " << (bit_exact ? "true" : "false") << ",\n"
              << "  \"mismatches\": " << mismatches << ",\n"
              << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n"
              << "  \"reset_1cycle_pass\": " << (reset_1cycle_pass ? "true" : "false") << ",\n"
              << "  \"latency\": " << latency << ",\n"
              << "  \"vectors_tested\": " << total_vectors << ",\n"
              << "  \"max_abs_err\": " << agg_stats.max_abs_err << ",\n"
              << "  \"mse\": " << agg_stats.mse() << ",\n"
              << "  \"cosine\": " << agg_stats.cosine() << ",\n"
              << "  \"per_mode\": {\n"
              << "    \"silu\": {\n"
              << "      \"vectors\": " << silu_vecs.size() << ",\n"
              << "      \"active_vectors\": " << silu_stats.count << ",\n"
              << "      \"max_abs_err\": " << silu_stats.max_abs_err << ",\n"
              << "      \"mse\": " << silu_stats.mse() << ",\n"
              << "      \"cosine\": " << silu_stats.cosine() << "\n"
              << "    },\n"
              << "    \"gelu\": {\n"
              << "      \"vectors\": " << gelu_vecs.size() << ",\n"
              << "      \"active_vectors\": " << gelu_stats.count << ",\n"
              << "      \"max_abs_err\": " << gelu_stats.max_abs_err << ",\n"
              << "      \"mse\": " << gelu_stats.mse() << ",\n"
              << "      \"cosine\": " << gelu_stats.cosine() << "\n"
              << "    },\n"
              << "    \"swiglu\": {\n"
              << "      \"vectors\": " << swiglu_vecs.size() << ",\n"
              << "      \"active_vectors\": " << swiglu_stats.count << ",\n"
              << "      \"max_abs_err\": " << swiglu_stats.max_abs_err << ",\n"
              << "      \"mse\": " << swiglu_stats.mse() << ",\n"
              << "      \"cosine\": " << swiglu_stats.cosine() << "\n"
              << "    }\n"
              << "  }\n"
              << "}\n";

    return (bit_exact && ii1_pass && reset_1cycle_pass) ? 0 : 1;
}
