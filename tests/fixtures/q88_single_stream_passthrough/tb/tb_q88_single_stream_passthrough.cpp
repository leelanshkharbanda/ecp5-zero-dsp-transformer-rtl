#include "Vdut.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kVectorCount = 65536;

int signed_code(std::uint16_t bits) {
    return bits < 32768 ? static_cast<int>(bits)
                        : static_cast<int>(bits) - 65536;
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
    const bool negative_gap =
        negative_control != nullptr &&
        std::strcmp(negative_control, "gap") == 0;
    const bool negative_misaligned =
        negative_control != nullptr &&
        std::strcmp(negative_control, "misaligned") == 0;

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

    // Create an in-flight valid and prove active-low reset clears it only on
    // the synchronous clock edge, not when rst_n is first asserted.
    dut.rst_n = 1;
    dut.in_valid = 1;
    dut.in_code = 1234;
    rising_edge(dut);
    rising_edge(dut);
    if (!dut.valid_out || signed_code(dut.out_code) != 1234) {
        return fail("registered passthrough did not produce an in-flight valid output");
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

    // Accuracy evidence: every signed 16-bit code exactly once, checked every
    // cycle while inputs arrive back-to-back.
    std::uint32_t accuracy_records = 0;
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
        const int expected = signed_code(static_cast<std::uint16_t>(bits - 1));
        const int actual = signed_code(static_cast<std::uint16_t>(dut.out_code));
        if (actual != expected) {
            return fail("accuracy output is misaligned with its input");
        }
        std::cout << expected << '\t' << actual << "\t1\n";
        ++accuracy_records;
    }
    dut.in_valid = 0;
    rising_edge(dut);
    if (!dut.valid_out || signed_code(static_cast<std::uint16_t>(dut.out_code)) != -1) {
        return fail("final exhaustive accuracy output is missing or misaligned");
    }
    std::cout << "-1\t-1\t1\n";
    ++accuracy_records;
    if (accuracy_records != kVectorCount) {
        return fail("accuracy phase did not emit exactly 65536 records");
    }

    // Independent II=1 evidence: a second exhaustive burst in reverse order,
    // one accepted input every cycle and no idle draining inside the burst.
    std::vector<std::vector<int>> records;
    std::vector<int> input_valid_cycles;
    std::vector<int> valid_cycles;
    records.reserve(kVectorCount);
    input_valid_cycles.reserve(kVectorCount);
    valid_cycles.reserve(kVectorCount);
    int previous_code = 0;
    for (std::uint32_t index = 0; index < kVectorCount; ++index) {
        const int current_code = 32767 - static_cast<int>(index);
        dut.in_valid = 1;
        dut.in_code = static_cast<std::uint16_t>(current_code);
        rising_edge(dut);
        input_valid_cycles.push_back(static_cast<int>(index));
        if (index != 0) {
            if (!dut.valid_out) {
                return fail("II=1 stream has a missing valid output");
            }
            const int actual = signed_code(static_cast<std::uint16_t>(dut.out_code));
            if (actual != previous_code) {
                return fail("II=1 stream output is misaligned with its input");
            }
            const int output_cycle = static_cast<int>(index);
            const int reported_output =
                actual + (negative_misaligned && output_cycle == 3 ? 1 : 0);
            records.push_back({static_cast<int>(index - 1), previous_code,
                               output_cycle, reported_output});
            if (!(negative_gap && output_cycle == 2)) {
                valid_cycles.push_back(output_cycle);
            }
        }
        previous_code = current_code;
    }
    dut.in_valid = 0;
    rising_edge(dut);
    if (!dut.valid_out || signed_code(static_cast<std::uint16_t>(dut.out_code)) != -32768) {
        return fail("final II=1 stream output is missing or misaligned");
    }
    records.push_back({static_cast<int>(kVectorCount - 1), previous_code,
                       static_cast<int>(kVectorCount), -32768});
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
