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
constexpr std::uint32_t kStreamCount = 2 * kVectorCount;

int signed_code(std::uint16_t bits) {
    return bits < 32768 ? static_cast<int>(bits)
                        : static_cast<int>(bits) - 65536;
}

int selected_code(int input_value, int mode) {
    const std::uint16_t raw = static_cast<std::uint16_t>(input_value);
    return signed_code(mode == 0 ? raw : static_cast<std::uint16_t>(raw ^ 1U));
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
    const char* negative_control = std::getenv("MULTI_MODE_NEGATIVE_CONTROL");
    const bool negative_gap =
        negative_control != nullptr &&
        std::strcmp(negative_control, "gap") == 0;
    const bool negative_ignored_mode =
        negative_control != nullptr &&
        std::strcmp(negative_control, "mode") == 0;

    Vdut dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.in_valid = 0;
    dut.mode = 0;
    dut.in_code = 0;
    dut.eval();

    rising_edge(dut);
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out survived synchronous reset");
    }

    // Create an in-flight valid, then prove reset is active-low, synchronous,
    // and clears valid_out on the clock edge rather than asynchronously.
    dut.rst_n = 1;
    dut.in_valid = 1;
    dut.mode = 1;
    dut.in_code = 1234;
    rising_edge(dut);
    if (!dut.valid_out || signed_code(dut.out_code) != selected_code(1234, 1)) {
        return fail("registered mode-selected passthrough did not produce a valid output");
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

    // Accuracy evidence: every signed 16-bit code once per mode.  The fixture
    // checks mode selection independently; these are not activation outputs.
    std::uint32_t accuracy_records = 0;
    for (int mode = 0; mode <= 1; ++mode) {
        for (std::uint32_t bits = 0; bits < kVectorCount; ++bits) {
            const int input_value = signed_code(static_cast<std::uint16_t>(bits));
            const int expected = selected_code(
                input_value, negative_ignored_mode ? 0 : mode
            );
            dut.in_valid = 1;
            dut.mode = mode;
            dut.in_code = static_cast<std::uint16_t>(bits);
            rising_edge(dut);
            if (!dut.valid_out) {
                return fail("accuracy pass has a missing valid output");
            }
            const int actual = signed_code(dut.out_code);
            if (actual != expected) {
                return fail("accuracy output ignored mode or is misaligned with its input");
            }
            std::cout << mode << '\t' << input_value << '\t' << actual << "\t0\n";
            ++accuracy_records;
        }
    }
    dut.in_valid = 0;
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out remained high after the accuracy burst");
    }
    if (accuracy_records != kStreamCount) {
        return fail("accuracy phase did not emit exactly 65536 records per mode");
    }

    // Mixed-mode evidence: mode toggles every cycle and each mode receives all
    // 65,536 codes.  There are no idle input cycles anywhere inside the burst.
    std::vector<std::vector<int>> records;
    std::vector<int> input_valid_cycles;
    std::vector<int> valid_cycles;
    records.reserve(kStreamCount);
    input_valid_cycles.reserve(kStreamCount);
    valid_cycles.reserve(kStreamCount);
    for (std::uint32_t index = 0; index < kStreamCount; ++index) {
        const int mode = static_cast<int>(index % 2);
        const std::uint32_t bits = (index / 2) & 0xffffU;
        const int input_value = signed_code(static_cast<std::uint16_t>(bits));
        const int expected = selected_code(input_value, mode);
        dut.in_valid = 1;
        dut.mode = mode;
        dut.in_code = static_cast<std::uint16_t>(bits);
        rising_edge(dut);
        if (!dut.valid_out) {
            return fail("mixed-mode II=1 stream has a missing valid output");
        }
        const int actual = signed_code(dut.out_code);
        if (actual != expected) {
            return fail("mixed-mode II=1 stream ignored mode or is misaligned");
        }
        records.push_back(
            {static_cast<int>(index), mode, input_value, static_cast<int>(index), actual}
        );
        input_valid_cycles.push_back(static_cast<int>(index));
        if (!(negative_gap && index == 2)) {
            valid_cycles.push_back(static_cast<int>(index));
        }
    }
    dut.in_valid = 0;
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out remained high after the mixed-mode burst");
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
           << "  \"latency_cycles\": 0,\n"
           << "  \"probe_end_cycle\": " << kStreamCount - 1 << ",\n"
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
