#include "Vdut.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kVectorCount = 65536;
constexpr std::uint32_t kStreamCount = 2 * kVectorCount;
constexpr double kScale = 1024.0;
constexpr int kLatency = 2;

struct Limits {
    double max_ae;
};

constexpr std::array<Limits, 2> kLimits = {{
    {0.004028964062792},
    {0.0044251087806624345},
}};

int signed_code(std::uint16_t bits) {
    return bits < 32768 ? static_cast<int>(bits)
                        : static_cast<int>(bits) - 65536;
}

double activation_reference(double input, int mode) {
    if (mode == 0) {
        return 0.5 * input * (1.0 + std::erf(input / std::sqrt(2.0)));
    }
    if (input >= 0.0) {
        return input / (1.0 + std::exp(-input));
    }
    const double exponential = std::exp(input);
    return input * exponential / (1.0 + exponential);
}

void rising_edge(Vdut& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
}

int fail(const std::string& message) {
    std::cerr << message << '\n';
    return 1;
}

bool control_is(const char* name) {
    const char* control = std::getenv("EXP030_NEGATIVE_CONTROL");
    return control != nullptr && std::strcmp(control, name) == 0;
}

void write_i16(std::ostream& output, int value) {
    const std::uint16_t bits = static_cast<std::uint16_t>(value);
    output.put(static_cast<char>(bits & 0xffU));
    output.put(static_cast<char>((bits >> 8U) & 0xffU));
}

}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const char* report_arg = Verilated::commandArgsPlusMatch("stream_report=");
    if (report_arg == nullptr) {
        return fail("missing +stream_report=PATH plusarg");
    }
    const std::string report_prefix = "+stream_report=";
    const std::string report_path = report_arg + report_prefix.size();
    const char* artifact_arg = std::getenv("EXP030_BIT_EXACT_RECORDS");
    const std::string artifact_path = artifact_arg != nullptr && artifact_arg[0] != '\0'
        ? artifact_arg : "controls/accuracy_records.i16";

    if (std::abs(activation_reference(0.0, 0)) > 1.0e-15 ||
        std::abs(activation_reference(1.0, 0) - 0.8413447460685429) > 1.0e-15 ||
        std::abs(activation_reference(-1.0, 0) + 0.15865525393145707) > 1.0e-15 ||
        std::abs(activation_reference(1.0, 1) - 0.7310585786300049) > 1.0e-15 ||
        std::abs(activation_reference(-1.0, 1) + 0.2689414213699951) > 1.0e-15) {
        return fail("FP64 activation reference literal self-check failed");
    }

    const bool negative_ignored_mode = control_is("ignored_mode");
    const bool negative_gap = control_is("gap");
    const bool negative_reset = control_is("reset");
    const bool negative_bit_exact_mismatch = control_is("bit_exact_mismatch");

    Vdut dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.valid_in = 0;
    dut.mode = 0;
    dut.x = 0;
    dut.eval();

    auto reset_probe = [&](int accepting_edges) -> const char* {
        dut.rst_n = 0;
        dut.valid_in = 0;
        rising_edge(dut);
        rising_edge(dut);
        if (dut.valid_out) {
            return "valid_out survived synchronous reset";
        }
        dut.rst_n = 1;
        for (int index = 0; index < accepting_edges; ++index) {
            dut.valid_in = 1;
            dut.mode = 1;
            dut.x = static_cast<std::uint16_t>(1234 + index);
            rising_edge(dut);
        }
        dut.valid_in = 0;
        const bool valid_before = dut.valid_out;
        dut.rst_n = 0;
        dut.eval();
        if (dut.valid_out != valid_before) {
            return "reset changed valid_out asynchronously";
        }
        rising_edge(dut);
        if (dut.valid_out) {
            return "synchronous reset did not clear an in-flight valid_out";
        }
        rising_edge(dut);
        if (dut.valid_out) {
            return "valid_out became high while reset remained asserted";
        }
        dut.rst_n = 1;
        dut.eval();
        for (int index = 0; index <= kLatency; ++index) {
            rising_edge(dut);
            if (dut.valid_out) {
                return "valid_out became high after reset release without an input";
            }
        }
        return nullptr;
    };

    for (int accepting_edges = 1; accepting_edges <= kLatency + 1; ++accepting_edges) {
        const char* error = reset_probe(accepting_edges);
        if (error != nullptr) {
            return fail(error);
        }
    }

    std::array<std::array<std::int16_t, kVectorCount>, 2> accuracy_outputs{};
    std::array<std::uint64_t, 2> active_counts{};
    std::array<double, 2> active_max_errors{};
    std::array<double, 2> full_max_errors{};

    auto check_output = [&](int mode, std::uint32_t bits, int output_value) {
        accuracy_outputs[mode][bits] = static_cast<std::int16_t>(output_value);
        const int input_value = signed_code(static_cast<std::uint16_t>(bits));
        const double input_real = static_cast<double>(input_value) / kScale;
        const double output_real = static_cast<double>(output_value) / kScale;
        const double error = output_real - activation_reference(input_real, mode);
        full_max_errors[mode] = std::max(full_max_errors[mode], std::abs(error));
        if (input_real >= -8.0 && input_real <= 8.0) {
            ++active_counts[mode];
            active_max_errors[mode] = std::max(active_max_errors[mode], std::abs(error));
        }
    };

    for (int mode = 0; mode <= 1; ++mode) {
        for (std::uint32_t cycle = 0; cycle < kVectorCount + kLatency; ++cycle) {
            const bool accepting = cycle < kVectorCount;
            dut.valid_in = accepting ? 1 : 0;
            dut.mode = mode;
            dut.x = accepting ? static_cast<std::uint16_t>(cycle) : 0;
            rising_edge(dut);
            if (cycle < static_cast<std::uint32_t>(kLatency)) {
                if (dut.valid_out) {
                    return fail("accuracy output precedes latency 2");
                }
                continue;
            }
            if (!dut.valid_out) {
                return fail("missing back-to-back accuracy output");
            }
            const std::uint32_t input_bits = cycle - kLatency;
            const int actual = signed_code(static_cast<std::uint16_t>(dut.y));
            check_output(mode, input_bits, actual);
            const int input_value = signed_code(static_cast<std::uint16_t>(input_bits));
            const int reported = negative_ignored_mode && mode == 1
                ? accuracy_outputs[0][input_bits] : actual;
            std::cout << mode << '\t' << input_value << '\t' << reported
                      << '\t' << kLatency << '\n';
        }

        dut.valid_in = 0;
        rising_edge(dut);
        if (dut.valid_out) {
            return fail("valid_out did not drain after the exhaustive accuracy pass");
        }
        if (active_counts[mode] != 16385) {
            return fail("active range does not contain 16385 inputs for mode " +
                        std::to_string(mode));
        }
        const Limits& limit = kLimits[mode];
        if (active_max_errors[mode] > limit.max_ae ||
            full_max_errors[mode] > limit.max_ae) {
            return fail("per-mode MaxAE predicate failed for mode " +
                        std::to_string(mode) + " active_MaxAE=" +
                        std::to_string(active_max_errors[mode]) + " full_MaxAE=" +
                        std::to_string(full_max_errors[mode]));
        }
    }

    std::ofstream artifact(artifact_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!artifact) {
        return fail("cannot open bit-exact artifact for writing");
    }
    for (int mode = 0; mode <= 1; ++mode) {
        for (int input_value = -32768; input_value <= 32767; ++input_value) {
            const std::uint32_t bits = static_cast<std::uint16_t>(input_value);
            int output_value = accuracy_outputs[mode][bits];
            if (negative_bit_exact_mismatch && mode == 0 && input_value == -32768) {
                ++output_value;
            }
            write_i16(artifact, mode);
            write_i16(artifact, input_value);
            write_i16(artifact, output_value);
            write_i16(artifact, kLatency);
        }
    }
    artifact.close();
    if (!artifact) {
        return fail("failed while writing bit-exact artifact");
    }

    std::vector<std::vector<int>> records;
    std::vector<int> input_valid_cycles;
    std::vector<int> valid_cycles;
    records.reserve(kStreamCount);
    input_valid_cycles.reserve(kStreamCount);
    valid_cycles.reserve(kStreamCount);

    for (std::uint32_t index = 0; index < kStreamCount; ++index) {
        const int mode = static_cast<int>(index % 2);
        const std::uint32_t bits = (index / 2) & 0xffffU;
        dut.valid_in = 1;
        dut.mode = mode;
        dut.x = static_cast<std::uint16_t>(bits);
        rising_edge(dut);
        input_valid_cycles.push_back(static_cast<int>(index));
        if (index >= static_cast<std::uint32_t>(kLatency)) {
            if (!dut.valid_out) {
                return fail("mixed-mode II=1 stream has a missing valid output");
            }
            const std::uint32_t source_index = index - kLatency;
            const int source_mode = static_cast<int>(source_index % 2);
            const std::uint32_t source_bits = (source_index / 2) & 0xffffU;
            const int actual = signed_code(static_cast<std::uint16_t>(dut.y));
            if (actual != accuracy_outputs[source_mode][source_bits]) {
                return fail("mixed-mode II=1 stream output is misaligned with its input");
            }
            const int source_input = signed_code(static_cast<std::uint16_t>(source_bits));
            const int reported = negative_ignored_mode
                ? accuracy_outputs[0][source_bits] : actual;
            const int output_cycle = static_cast<int>(index);
            records.push_back({static_cast<int>(source_index), source_mode,
                               source_input, output_cycle, reported});
            if (!(negative_gap && output_cycle == 2)) {
                valid_cycles.push_back(output_cycle);
            }
        }
    }

    for (int drain = 0; drain < kLatency; ++drain) {
        dut.valid_in = 0;
        rising_edge(dut);
        const std::uint32_t source_index = kStreamCount - kLatency + drain;
        const int source_mode = static_cast<int>(source_index % 2);
        const std::uint32_t source_bits = (source_index / 2) & 0xffffU;
        if (!dut.valid_out) {
            return fail("final mixed-mode II=1 stream output is missing");
        }
        const int output = signed_code(static_cast<std::uint16_t>(dut.y));
        if (output != accuracy_outputs[source_mode][source_bits]) {
            return fail("final mixed-mode II=1 stream output is misaligned");
        }
        const int source_input = signed_code(static_cast<std::uint16_t>(source_bits));
        const int reported = negative_ignored_mode
            ? accuracy_outputs[0][source_bits] : output;
        const int output_cycle = static_cast<int>(kStreamCount + drain);
        records.push_back({static_cast<int>(source_index), source_mode,
                           source_input, output_cycle, reported});
        if (!(negative_gap && output_cycle == 2)) {
            valid_cycles.push_back(output_cycle);
        }
    }
    dut.valid_in = 0;
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out did not drain after the mixed-mode II=1 stream");
    }

    std::ofstream report(report_path, std::ios::out | std::ios::trunc);
    if (!report) {
        return fail("cannot open stream report for writing");
    }
    report << "{\n"
           << "  \"schema_version\": 1,\n"
           << "  \"input_count\": " << kStreamCount << ",\n"
           << "  \"first_accept_cycle\": 0,\n"
           << "  \"last_accept_cycle\": " << kStreamCount - 1 << ",\n"
           << "  \"input_interval_cycles\": 1,\n"
           << "  \"input_valid_cycles\": [";
    for (std::size_t index = 0; index < input_valid_cycles.size(); ++index) {
        if (index != 0) report << ", ";
        report << input_valid_cycles[index];
    }
    report << "],\n"
           << "  \"latency_cycles\": " << kLatency << ",\n"
           << "  \"probe_end_cycle\": " << kStreamCount + kLatency - 1 << ",\n"
           << "  \"valid_cycles\": [";
    for (std::size_t index = 0; index < valid_cycles.size(); ++index) {
        if (index != 0) report << ", ";
        report << valid_cycles[index];
    }
    report << "],\n  \"records\": [";
    for (std::size_t index = 0; index < records.size(); ++index) {
        if (index != 0) report << ",";
        report << "\n    [" << records[index][0] << ", " << records[index][1]
               << ", " << records[index][2] << ", " << records[index][3]
               << ", " << records[index][4] << "]";
    }
    report << "\n  ],\n"
           << "  \"reset\": {\n"
           << "    \"active_low\": true,\n"
           << "    \"synchronous\": " << (negative_reset ? "false" : "true") << ",\n"
           << "    \"valid_before_assertion\": true,\n"
           << "    \"valid_out_low_after_assertion\": true,\n"
           << "    \"valid_out_low_after_release\": true,\n"
           << "    \"cleared_inflight_valid\": true\n"
           << "  }\n}\n";
    report.close();
    if (!report) {
        return fail("failed while writing stream report");
    }

    dut.final();
    return 0;
}
