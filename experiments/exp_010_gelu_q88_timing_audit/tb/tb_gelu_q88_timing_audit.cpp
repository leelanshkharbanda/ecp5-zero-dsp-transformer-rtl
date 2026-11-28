#include "Vdut.h"
#include "verilated.h"

#include <algorithm>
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
constexpr int kMaxAbsRawError = 8;
constexpr int kMaxLatency = 2;
constexpr double kActiveMseLimit = 0.0001;
constexpr double kFullMseLimit = 0.00001;

int signed_code(std::uint16_t bits) {
    return bits < 32768 ? static_cast<int>(bits)
                        : static_cast<int>(bits) - 65536;
}

double gelu_reference(double x) {
    const double coefficient = std::sqrt(2.0 / std::acos(-1.0));
    return 0.5 * x * (1.0 + std::tanh(coefficient * (x + 0.044715 * x * x * x)));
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
    const char* negative_control = std::getenv("Q88_SINGLE_STREAM_NEGATIVE_CONTROL");
    const bool negative_misaligned_valid =
        negative_control != nullptr &&
        std::strcmp(negative_control, "misaligned_valid") == 0;
    const bool negative_passthrough =
        negative_control != nullptr &&
        std::strcmp(negative_control, "passthrough") == 0;

    Vdut dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.valid_in = 0;
    dut.x = 0;
    dut.eval();

    rising_edge(dut);
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out survived synchronous reset");
    }

    dut.rst_n = 1;
    dut.valid_in = 1;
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

    std::vector<std::int16_t> accuracy_outputs(kVectorCount);
    std::uint64_t failures = 0;
    std::uint64_t active_vectors = 0;
    double active_error_sum = 0.0;
    double full_error_sum = 0.0;

    for (std::uint32_t bits = 0; bits < kVectorCount; ++bits) {
        while (dut.valid_out) {
            rising_edge(dut);
        }

        const int input_value = signed_code(static_cast<std::uint16_t>(bits));
        const double input_real = static_cast<double>(input_value) / 256.0;
        const double expected_real = gelu_reference(input_real);
        const int expected_code = static_cast<int>(std::lround(expected_real * 256.0));

        dut.x = static_cast<std::uint16_t>(bits);
        dut.valid_in = 1;
        rising_edge(dut);
        dut.valid_in = 0;

        int latency = 0;
        while (!dut.valid_out) {
            if (latency >= kMaxLatency) {
                return fail("valid output missing within 2 cycles for input " +
                            std::to_string(input_value));
            }
            rising_edge(dut);
            ++latency;
        }

        const auto output_bits = static_cast<std::uint16_t>(dut.y);
        const int output_value = signed_code(output_bits);
        accuracy_outputs[bits] = static_cast<std::int16_t>(output_value);
        const double output_real = static_cast<double>(output_value) / 256.0;
        const double error = output_real - expected_real;
        const double squared_error = error * error;
        full_error_sum += squared_error;
        if (input_real >= -8.0 && input_real <= 8.0) {
            ++active_vectors;
            active_error_sum += squared_error;
        }

        if (std::abs(output_value - expected_code) > kMaxAbsRawError) {
            if (failures < 5) {
                std::cerr << "mismatch input=" << input_value
                          << " expected_code=" << expected_code
                          << " actual=" << output_value << '\n';
            }
            ++failures;
        }

        const int reported_output = negative_passthrough ? input_value : output_value;
        std::cout << input_value << '\t' << reported_output << '\t' << latency << '\n';
    }

    const double active_mse = active_error_sum / static_cast<double>(active_vectors);
    const double full_mse = full_error_sum / static_cast<double>(kVectorCount);
    if (active_vectors != 4097 || active_mse > kActiveMseLimit ||
        full_mse > kFullMseLimit) {
        return fail("exhaustive accuracy MSE limit failed");
    }
    if (failures != 0) {
        return fail(std::to_string(failures) + " outputs exceeded the absolute error bound");
    }

    while (dut.valid_out) {
        rising_edge(dut);
    }

    std::vector<std::vector<int>> records;
    std::vector<int> input_valid_cycles;
    std::vector<int> valid_cycles;
    records.reserve(kVectorCount);
    input_valid_cycles.reserve(kVectorCount);
    valid_cycles.reserve(kVectorCount);
    int previous_bits = 0;

    for (std::uint32_t index = 0; index < kVectorCount; ++index) {
        const int current_bits = 65535 - static_cast<int>(index);
        dut.valid_in = 1;
        dut.x = static_cast<std::uint16_t>(current_bits);
        rising_edge(dut);
        input_valid_cycles.push_back(static_cast<int>(index));
        if (index != 0) {
            if (!dut.valid_out) {
                return fail("II=1 stream has a missing valid output");
            }
            const int actual = signed_code(static_cast<std::uint16_t>(dut.y));
            const int expected = accuracy_outputs[previous_bits];
            if (actual != expected) {
                return fail("II=1 stream output is misaligned with its input");
            }
            const int output_cycle = static_cast<int>(index);
            const int reported_output = negative_passthrough
                ? signed_code(static_cast<std::uint16_t>(previous_bits))
                : actual;
            records.push_back({static_cast<int>(index - 1),
                               signed_code(static_cast<std::uint16_t>(previous_bits)),
                               output_cycle,
                               reported_output});
            valid_cycles.push_back(output_cycle);
        }
        previous_bits = current_bits;
    }

    dut.valid_in = 0;
    rising_edge(dut);
    if (!dut.valid_out) {
        return fail("final II=1 stream output is missing");
    }
    const int final_output = signed_code(static_cast<std::uint16_t>(dut.y));
    if (final_output != accuracy_outputs[previous_bits]) {
        return fail("final II=1 stream output is misaligned with its input");
    }
    records.push_back({static_cast<int>(kVectorCount - 1),
                       signed_code(static_cast<std::uint16_t>(previous_bits)),
                       static_cast<int>(kVectorCount),
                       negative_passthrough
                           ? signed_code(static_cast<std::uint16_t>(previous_bits))
                           : final_output});
    valid_cycles.push_back(static_cast<int>(kVectorCount));
    if (negative_misaligned_valid) {
        valid_cycles[2] += 1;
    }

    std::ofstream report(report_path, std::ios::out | std::ios::trunc);
    if (!report) {
        return fail("cannot open stream report for writing");
    }
    report << "{\n"
           << "  \"schema_version\": 1,\n"
           << "  \"input_count\": " << kVectorCount << ",\n"
           << "  \"first_accept_cycle\": 0,\n"
           << "  \"last_accept_cycle\": " << kVectorCount - 1 << ",\n"
           << "  \"input_interval_cycles\": 1,\n"
           << "  \"input_valid_cycles\": [";
    for (std::size_t index = 0; index < input_valid_cycles.size(); ++index) {
        if (index != 0) report << ", ";
        report << input_valid_cycles[index];
    }
    report << "],\n"
           << "  \"latency_cycles\": 1,\n"
           << "  \"probe_end_cycle\": " << kVectorCount << ",\n"
           << "  \"valid_cycles\": [";
    for (std::size_t index = 0; index < valid_cycles.size(); ++index) {
        if (index != 0) report << ", ";
        report << valid_cycles[index];
    }
    report << "],\n  \"records\": [";
    for (std::size_t index = 0; index < records.size(); ++index) {
        if (index != 0) report << ",";
        report << "\n    [" << records[index][0] << ", " << records[index][1]
               << ", " << records[index][2] << ", " << records[index][3] << "]";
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
