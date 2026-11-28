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
constexpr int kMaxLatency = 1;
constexpr double kActiveMseLimits[2] = {
    4.6883068405997194e-05, 8.594727284559059e-05
};
constexpr double kFullMseLimits[2] = {
    2.9309071542262345e-06, 5.404762947379886e-06
};
constexpr double kMaxAeLimits[2] = {
    0.024675350701685, 0.02754041421009347
};
constexpr double kDwmseLimits[2] = {
    0.00012650115821159766, 9.616062486562985e-05
};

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

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const char* report_arg = Verilated::commandArgsPlusMatch("stream_report=");
    if (report_arg == nullptr) {
        return fail("missing +stream_report=PATH plusarg");
    }
    const std::string report_prefix = "+stream_report=";
    const std::string report_path = report_arg + report_prefix.size();
    const char* negative_control = std::getenv("UNIFIED_Q88_NEGATIVE_CONTROL");
    const bool negative_passthrough =
        negative_control != nullptr &&
        std::strcmp(negative_control, "passthrough") == 0;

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
    std::array<double, 2> active_error_sums{};
    std::array<double, 2> full_error_sums{};
    std::array<double, 2> weighted_error_sums{};
    std::array<double, 2> weight_sums{};
    std::array<double, 2> active_max_errors{};
    std::array<double, 2> full_max_errors{};
    std::array<std::uint64_t, 2> raw_failures{};

    for (int mode = 0; mode <= 1; ++mode) {
        for (std::uint32_t bits = 0; bits < kVectorCount; ++bits) {
            while (dut.valid_out) {
                rising_edge(dut);
            }

            const int input_value = signed_code(static_cast<std::uint16_t>(bits));
            const double input_real = static_cast<double>(input_value) / 256.0;
            const double expected_real = activation_reference(input_real, mode);
            const int expected_code = static_cast<int>(std::lround(expected_real * 256.0));

            dut.mode = mode;
            dut.x = static_cast<std::uint16_t>(bits);
            dut.valid_in = 1;
            rising_edge(dut);
            dut.valid_in = 0;

            int latency = 0;
            while (!dut.valid_out) {
                if (latency >= kMaxLatency) {
                    return fail("valid output missing within 1 cycle for mode " +
                                std::to_string(mode) + " input " +
                                std::to_string(input_value));
                }
                rising_edge(dut);
                ++latency;
            }

            const int output_value = signed_code(static_cast<std::uint16_t>(dut.y));
            accuracy_outputs[mode][bits] = static_cast<std::int16_t>(output_value);
            const double output_real = static_cast<double>(output_value) / 256.0;
            const double error = output_real - expected_real;
            const double squared_error = error * error;
            full_error_sums[mode] += squared_error;
            full_max_errors[mode] = std::max(full_max_errors[mode], std::abs(error));
            if (input_real >= -8.0 && input_real <= 8.0) {
                ++active_counts[mode];
                active_error_sums[mode] += squared_error;
                active_max_errors[mode] = std::max(active_max_errors[mode], std::abs(error));
                const double weight = std::exp(-0.5 * std::pow(input_real / 1.5, 2.0));
                weighted_error_sums[mode] += squared_error * weight;
                weight_sums[mode] += weight;
            }
            if (std::abs(output_value - expected_code) > 8) {
                if (raw_failures[mode] < 5) {
                    std::cerr << "mismatch mode=" << mode
                              << " input=" << input_value
                              << " expected_code=" << expected_code
                              << " actual=" << output_value << '\n';
                }
                ++raw_failures[mode];
            }

            const int reported_output = negative_passthrough ? input_value : output_value;
            std::cout << mode << '\t' << input_value << '\t' << reported_output
                      << '\t' << latency << '\n';
        }

        if (active_counts[mode] != 4097) {
            return fail("active range does not contain 4097 inputs for mode " +
                        std::to_string(mode));
        }
        const double active_mse = active_error_sums[mode] / active_counts[mode];
        const double full_mse = full_error_sums[mode] / kVectorCount;
        const double dwmse = weighted_error_sums[mode] / weight_sums[mode];
        if (active_mse > kActiveMseLimits[mode] ||
            full_mse > kFullMseLimits[mode] ||
            active_max_errors[mode] > kMaxAeLimits[mode] ||
            full_max_errors[mode] > kMaxAeLimits[mode] ||
            dwmse > kDwmseLimits[mode]) {
            return fail("per-mode accuracy predicate failed for mode " +
                        std::to_string(mode) + " active_MSE=" +
                        std::to_string(active_mse) + " full_MSE=" +
                        std::to_string(full_mse) + " MaxAE=" +
                        std::to_string(active_max_errors[mode]) + " DWMSE=" +
                        std::to_string(dwmse));
        }
        if (raw_failures[mode] != 0) {
            return fail(std::to_string(raw_failures[mode]) +
                        " outputs exceeded the copied absolute error bound for mode " +
                        std::to_string(mode));
        }
    }

    while (dut.valid_out) {
        rising_edge(dut);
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
        const int input_value = signed_code(static_cast<std::uint16_t>(bits));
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
            const int expected = accuracy_outputs[previous_mode][previous_bits];
            if (actual != expected) {
                return fail("mixed-mode II=1 stream output is misaligned with its input");
            }
            const int previous_input = signed_code(static_cast<std::uint16_t>(previous_bits));
            const int reported_output = negative_passthrough ? previous_input : actual;
            const int output_cycle = static_cast<int>(index);
            records.push_back({static_cast<int>(index - 1), previous_mode,
                               previous_input, output_cycle, reported_output});
            valid_cycles.push_back(output_cycle);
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
    records.push_back({static_cast<int>(kStreamCount - 1), previous_mode,
                       final_input, static_cast<int>(kStreamCount),
                       negative_passthrough ? final_input : final_output});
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
           << "    \"synchronous\": true,\n"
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
