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
constexpr double kScale = 1024.0;
constexpr double kMaxAbsError = 0.005;
constexpr double kActiveMseLimit = 2.0e-6;
constexpr double kFullMseLimit = 5.0e-7;
constexpr double kDwmseLimit = 5.0e-6;
constexpr double kDwmseSigma = 1.5;
constexpr int kLatency = 1;

int signed_code(std::uint16_t bits) {
    return bits < 32768 ? static_cast<int>(bits)
                        : static_cast<int>(bits) - 65536;
}

double gelu_reference(double x) {
    return 0.5 * x * std::erfc(-x / std::sqrt(2.0));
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
    const char* control = std::getenv("Q610_GELU_ROM_NEGATIVE_CONTROL");
    return control != nullptr && std::strcmp(control, name) == 0;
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
    if (std::abs(gelu_reference(0.0)) > 1.0e-15 ||
        std::abs(gelu_reference(1.0) - 0.8413447460685429) > 1.0e-15 ||
        std::abs(gelu_reference(-1.0) + 0.15865525393145707) > 1.0e-15) {
        return fail("FP64 GELU reference literal self-check failed");
    }
    const bool negative_passthrough = control_is("passthrough");
    const bool negative_gap = control_is("gap");
    const bool negative_reset = control_is("reset");

    Vdut dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.in_valid = 0;
    dut.in_code = 0;
    dut.eval();

    rising_edge(dut);
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out survived synchronous reset");
    }

    dut.rst_n = 1;
    dut.in_valid = 1;
    dut.in_code = 1234;
    rising_edge(dut);
    rising_edge(dut);
    if (!dut.valid_out) {
        return fail("reset probe did not create an in-flight valid output");
    }
    dut.in_valid = 0;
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
    std::uint64_t active_vectors = 0;
    double active_error_sum = 0.0;
    double full_error_sum = 0.0;
    double weighted_error_sum = 0.0;
    double weight_sum = 0.0;
    double max_abs_error = 0.0;

    for (std::uint32_t bits = 0; bits < kVectorCount; ++bits) {
        dut.in_valid = 1;
        dut.in_code = static_cast<std::uint16_t>(bits);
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
        const int input_value = signed_code(static_cast<std::uint16_t>(bits - 1));
        const int actual = signed_code(static_cast<std::uint16_t>(dut.out_code));
        accuracy_outputs[bits - 1] = static_cast<std::int16_t>(actual);
        const double input_real = static_cast<double>(input_value) / kScale;
        const double output_real = static_cast<double>(actual) / kScale;
        const double error = output_real - gelu_reference(input_real);
        const double squared_error = error * error;
        full_error_sum += squared_error;
        max_abs_error = std::max(max_abs_error, std::abs(error));
        if (input_real >= -8.0 && input_real <= 8.0) {
            ++active_vectors;
            active_error_sum += squared_error;
            const double weight = std::exp(-0.5 * std::pow(input_real / kDwmseSigma, 2));
            weighted_error_sum += squared_error * weight;
            weight_sum += weight;
        }
        if (std::abs(error) > kMaxAbsError) {
            return fail("active or full MaxAE limit failed at input " +
                        std::to_string(input_value));
        }
        const int reported_output = negative_passthrough ? input_value : actual;
        std::cout << input_value << '\t' << reported_output << '\t' << kLatency << '\n';
    }

    dut.in_valid = 0;
    rising_edge(dut);
    if (!dut.valid_out) {
        return fail("final exhaustive accuracy output is missing");
    }
    const int final_actual = signed_code(static_cast<std::uint16_t>(dut.out_code));
    accuracy_outputs[kVectorCount - 1] = static_cast<std::int16_t>(final_actual);
    const double final_error = static_cast<double>(final_actual) / kScale -
                               gelu_reference(-1.0 / kScale);
    full_error_sum += final_error * final_error;
    max_abs_error = std::max(max_abs_error, std::abs(final_error));
    ++active_vectors;
    active_error_sum += final_error * final_error;
    const double final_weight = std::exp(-0.5 * std::pow((-1.0 / kScale) / kDwmseSigma, 2));
    weighted_error_sum += final_error * final_error * final_weight;
    weight_sum += final_weight;
    if (std::abs(final_error) > kMaxAbsError) {
        return fail("active or full MaxAE limit failed at input -1");
    }
    std::cout << "-1\t" << (negative_passthrough ? -1 : final_actual)
              << '\t' << kLatency << '\n';

    const double active_mse = active_error_sum / static_cast<double>(active_vectors);
    const double full_mse = full_error_sum / static_cast<double>(kVectorCount);
    const double dwmse = weighted_error_sum / weight_sum;
    if (active_vectors != 16385 || active_mse > kActiveMseLimit ||
        full_mse > kFullMseLimit || dwmse > kDwmseLimit ||
        max_abs_error > kMaxAbsError) {
        return fail("exhaustive accuracy limits failed");
    }

    std::vector<std::vector<int>> records;
    std::vector<int> valid_cycles;
    records.reserve(kVectorCount);
    valid_cycles.reserve(kVectorCount);
    int previous_code = 0;
    for (std::uint32_t index = 0; index < kVectorCount; ++index) {
        const int current_code = 32767 - static_cast<int>(index);
        dut.in_valid = 1;
        dut.in_code = static_cast<std::uint16_t>(current_code);
        rising_edge(dut);
        if (index != 0) {
            if (!dut.valid_out) {
                return fail("II=1 stream has a missing valid output");
            }
            const int actual = signed_code(static_cast<std::uint16_t>(dut.out_code));
            if (actual != accuracy_outputs[static_cast<std::uint16_t>(previous_code)]) {
                return fail("II=1 stream output is misaligned with its input");
            }
            const int output_cycle = static_cast<int>(index);
            records.push_back({static_cast<int>(index - 1), previous_code,
                               output_cycle, negative_passthrough ? previous_code : actual});
            if (!(negative_gap && output_cycle == 2)) {
                valid_cycles.push_back(output_cycle);
            }
        }
        previous_code = current_code;
    }
    dut.in_valid = 0;
    rising_edge(dut);
    if (!dut.valid_out) {
        return fail("final II=1 stream output is missing");
    }
    const int stream_final = signed_code(static_cast<std::uint16_t>(dut.out_code));
    if (stream_final != accuracy_outputs[static_cast<std::uint16_t>(previous_code)]) {
        return fail("final II=1 stream output is misaligned with its input");
    }
    records.push_back({static_cast<int>(kVectorCount - 1), previous_code,
                       static_cast<int>(kVectorCount),
                       negative_passthrough ? previous_code : stream_final});
    valid_cycles.push_back(static_cast<int>(kVectorCount));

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
           << "  \"latency_cycles\": " << kLatency << ",\n"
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
           << "    \"synchronous\": " << (negative_reset ? "false" : "true") << ",\n"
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
