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
constexpr int kLatency = 1;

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
    const char* control = std::getenv("UNIFIED_Q610_NEGATIVE_CONTROL");
    return control != nullptr && std::strcmp(control, name) == 0;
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

    Vdut dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.valid_in = 0;
    dut.mode = 0;
    dut.x = 0;
    dut.eval();

    rising_edge(dut);
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out survived synchronous reset");
    }

    dut.rst_n = 1;
    dut.valid_in = 1;
    dut.mode = 1;
    dut.x = 1234;
    rising_edge(dut);
    rising_edge(dut);
    if (!dut.valid_out) {
        return fail("reset probe did not create an in-flight valid output");
    }
    dut.valid_in = 0;
    dut.rst_n = 0;
    dut.eval();
    if (!dut.valid_out) {
        return fail("reset cleared valid_out asynchronously");
    }
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("synchronous reset did not clear an in-flight valid_out");
    }
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out became high while reset remained asserted");
    }
    dut.rst_n = 1;
    dut.eval();
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out became high on reset release without an input");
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
        for (std::uint32_t bits = 0; bits < kVectorCount; ++bits) {
            dut.valid_in = 1;
            dut.mode = mode;
            dut.x = static_cast<std::uint16_t>(bits);
            rising_edge(dut);
            if (bits == 0) {
                if (dut.valid_out) {
                    return fail("unexpected accuracy output before the first input");
                }
                continue;
            }
            if (!dut.valid_out) {
                return fail("missing back-to-back accuracy output");
            }
            const std::uint32_t input_bits = bits - 1;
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
        if (!dut.valid_out) {
            return fail("final exhaustive accuracy output is missing");
        }
        const int final_actual = signed_code(static_cast<std::uint16_t>(dut.y));
        check_output(mode, kVectorCount - 1, final_actual);
        const int final_reported = negative_ignored_mode && mode == 1
            ? accuracy_outputs[0][kVectorCount - 1] : final_actual;
        std::cout << mode << '\t' << -1 << '\t' << final_reported
                  << '\t' << kLatency << '\n';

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

    std::vector<std::vector<int>> records;
    std::vector<int> input_valid_cycles;
    std::vector<int> valid_cycles;
    records.reserve(kStreamCount);
    input_valid_cycles.reserve(kStreamCount);
    valid_cycles.reserve(kStreamCount);
    int previous_mode = 0;
    std::uint32_t previous_bits = 0;

    for (std::uint32_t index = 0; index < kStreamCount; ++index) {
        const int mode = static_cast<int>(index % 2);
        const std::uint32_t bits = (index / 2) & 0xffffU;
        dut.valid_in = 1;
        dut.mode = mode;
        dut.x = static_cast<std::uint16_t>(bits);
        rising_edge(dut);
        input_valid_cycles.push_back(static_cast<int>(index));
        if (index != 0) {
            if (!dut.valid_out) {
                return fail("mixed-mode II=1 stream has a missing valid output");
            }
            const int actual = signed_code(static_cast<std::uint16_t>(dut.y));
            if (actual != accuracy_outputs[previous_mode][previous_bits]) {
                return fail("mixed-mode II=1 stream output is misaligned with its input");
            }
            const int previous_input = signed_code(static_cast<std::uint16_t>(previous_bits));
            const int reported = negative_ignored_mode
                ? accuracy_outputs[0][previous_bits] : actual;
            const int output_cycle = static_cast<int>(index);
            records.push_back({static_cast<int>(index - 1), previous_mode,
                               previous_input, output_cycle, reported});
            if (!(negative_gap && output_cycle == 2)) {
                valid_cycles.push_back(output_cycle);
            }
        }
        previous_mode = mode;
        previous_bits = bits;
    }

    dut.valid_in = 0;
    rising_edge(dut);
    if (!dut.valid_out) {
        return fail("final mixed-mode II=1 stream output is missing");
    }
    const int final_output = signed_code(static_cast<std::uint16_t>(dut.y));
    if (final_output != accuracy_outputs[previous_mode][previous_bits]) {
        return fail("final mixed-mode II=1 stream output is misaligned");
    }
    const int final_input = signed_code(static_cast<std::uint16_t>(previous_bits));
    const int final_reported = negative_ignored_mode
        ? accuracy_outputs[0][previous_bits] : final_output;
    records.push_back({static_cast<int>(kStreamCount - 1), previous_mode,
                       final_input, static_cast<int>(kStreamCount), final_reported});
    valid_cycles.push_back(static_cast<int>(kStreamCount));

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
           << "  \"latency_cycles\": 1,\n"
           << "  \"probe_end_cycle\": " << kStreamCount << ",\n"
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
