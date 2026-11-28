#include "Vtrack_d_activation_top.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kVectorCount = 65536;
constexpr std::uint32_t kInputCount = kVectorCount * 2;

struct Record {
    int mode;
    int input;
    std::uint32_t accept_cycle;
    std::uint32_t output_cycle = 0;
    int output = 0;
};

struct PassResult {
    std::uint32_t output_count = 0;
    std::uint32_t first_output_cycle = 0;
    std::uint32_t last_output_cycle = 0;
    std::uint32_t latency_min = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t latency_max = 0;
    std::uint32_t probe_end_cycle = 0;
};

int fail(const std::string& message) {
    std::cerr << message << '\n';
    return 1;
}

const char* plusarg(const char* name) {
    return Verilated::commandArgsPlusMatch(name);
}

std::string plusarg_path(const char* name) {
    const char* value = plusarg(name);
    if (value == nullptr) {
        fail(std::string("missing plusarg ") + name);
        std::exit(1);
    }
    const std::string prefix = std::string("+") + name;
    const std::string full(value);
    if (full.rfind(prefix, 0) != 0) {
        fail(std::string("invalid plusarg ") + name);
        std::exit(1);
    }
    return full.substr(prefix.size());
}

int signed_code(std::uint16_t bits) {
    return bits < 32768 ? static_cast<int>(bits)
                        : static_cast<int>(bits) - 65536;
}

void rising_edge(Vtrack_d_activation_top& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
}

bool reset_probe(Vtrack_d_activation_top& dut) {
    dut.clk = 0;
    dut.rst_n = 0;
    dut.valid_in = 0;
    dut.mode = 0;
    dut.x = 0;
    dut.eval();
    rising_edge(dut);
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out survived synchronous reset") == 0;
    }

    dut.rst_n = 1;
    dut.valid_in = 1;
    dut.mode = 1;
    dut.x = 1234;
    bool observed_valid = false;
    for (int cycle = 0; cycle < 1024; ++cycle) {
        rising_edge(dut);
        if (dut.valid_out) {
            observed_valid = true;
            break;
        }
    }
    if (!observed_valid) {
        return fail("reset probe did not produce a valid output") == 0;
    }

    dut.valid_in = 0;
    dut.rst_n = 0;
    dut.eval();
    if (!dut.valid_out) {
        return fail("reset cleared valid_out asynchronously") == 0;
    }
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("synchronous reset did not clear an in-flight valid_out") == 0;
    }
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out became high while reset remained asserted") == 0;
    }
    dut.rst_n = 1;
    dut.eval();
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("valid_out became high on reset release without an input") == 0;
    }
    return true;
}

bool run_pass(
    Vtrack_d_activation_top& dut,
    bool interleaved,
    std::ostream* table,
    std::vector<int>* accuracy,
    std::vector<Record>* stream_records,
    std::vector<std::uint32_t>* input_valid_cycles,
    std::vector<std::uint32_t>* valid_cycles,
    PassResult* result) {
    std::deque<Record> pending;
    std::uint32_t cycle = 0;
    std::uint32_t previous_output_cycle = 0;

    auto consume_output = [&]() {
        if (!dut.valid_out) {
            return true;
        }
        if (pending.empty()) {
            return fail("valid_out appeared without a pending input") == 0;
        }
        Record record = pending.front();
        pending.pop_front();
        if (result->output_count != 0 && cycle != previous_output_cycle + 1) {
            return fail("valid_out gap in back-to-back export") == 0;
        }
        if (result->output_count == 0) {
            result->first_output_cycle = cycle;
        }
        previous_output_cycle = cycle;
        result->last_output_cycle = cycle;
        record.output_cycle = cycle;
        record.output = signed_code(static_cast<std::uint16_t>(dut.y));
        const std::uint32_t latency = cycle - record.accept_cycle;
        result->latency_min = std::min(result->latency_min, latency);
        result->latency_max = std::max(result->latency_max, latency);
        if (table != nullptr) {
            *table << record.mode << '\t' << record.input << '\t' << record.output << '\n';
        }
        if (accuracy != nullptr) {
            const std::size_t index = static_cast<std::size_t>(record.mode) * kVectorCount
                                      + static_cast<std::size_t>(record.input + 32768);
            (*accuracy)[index] = record.output;
        }
        if (stream_records != nullptr) {
            stream_records->push_back(record);
            valid_cycles->push_back(cycle);
        }
        ++result->output_count;
        return true;
    };

    for (std::uint32_t index = 0; index < kInputCount; ++index) {
        const int mode = interleaved ? static_cast<int>(index % 2)
                                     : static_cast<int>(index / kVectorCount);
        const int input_value = static_cast<int>(interleaved ? index / 2 : index % kVectorCount)
                                + (-32768);
        const std::uint16_t bits = static_cast<std::uint16_t>(input_value);
        dut.valid_in = 1;
        dut.mode = mode;
        dut.x = bits;
        pending.push_back({mode, input_value, cycle});
        if (input_valid_cycles != nullptr) {
            input_valid_cycles->push_back(cycle);
        }
        rising_edge(dut);
        if (!consume_output()) {
            return false;
        }
        ++cycle;
    }

    dut.valid_in = 0;
    while (!pending.empty()) {
        rising_edge(dut);
        if (!consume_output()) {
            return false;
        }
        ++cycle;
        if (cycle > kInputCount + 1024) {
            return fail("pipeline did not drain after exhaustive input") == 0;
        }
    }
    result->probe_end_cycle = cycle - 1;
    rising_edge(dut);
    if (dut.valid_out) {
        return fail("unexpected valid_out after pipeline drain") == 0;
    }
    return result->output_count == kInputCount
           || fail("table export record count mismatch") == 0;
}

}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const std::string table_path = plusarg_path("table=");
    const std::string report_path = plusarg_path("report=");

    Vtrack_d_activation_top dut;
    if (!reset_probe(dut)) {
        return 1;
    }

    std::ofstream table(table_path, std::ios::out | std::ios::trunc);
    if (!table) {
        return fail("cannot open table export for writing");
    }
    std::vector<int> accuracy(kInputCount, 0);
    PassResult accuracy_result;
    if (!run_pass(dut, false, &table, &accuracy, nullptr, nullptr, nullptr, &accuracy_result)) {
        return 1;
    }
    table.close();
    if (!table) {
        return fail("failed while writing the ordered accuracy table");
    }

    dut.rst_n = 0;
    dut.valid_in = 0;
    dut.eval();
    rising_edge(dut);
    rising_edge(dut);
    dut.rst_n = 1;
    dut.eval();

    std::vector<Record> stream_records;
    std::vector<std::uint32_t> input_valid_cycles;
    std::vector<std::uint32_t> valid_cycles;
    stream_records.reserve(kInputCount);
    input_valid_cycles.reserve(kInputCount);
    valid_cycles.reserve(kInputCount);
    PassResult stream_result;
    if (!run_pass(
            dut,
            true,
            nullptr,
            nullptr,
            &stream_records,
            &input_valid_cycles,
            &valid_cycles,
            &stream_result)) {
        return 1;
    }
    if (accuracy_result.latency_min != stream_result.latency_min
        || accuracy_result.latency_max != stream_result.latency_max) {
        return fail("accuracy and stream latencies differ");
    }
    for (const Record& record : stream_records) {
        const std::size_t index = static_cast<std::size_t>(record.mode) * kVectorCount
                                  + static_cast<std::size_t>(record.input + 32768);
        if (accuracy[index] != record.output) {
            return fail("accuracy/stream output mismatch");
        }
    }

    std::ofstream report(report_path, std::ios::out | std::ios::trunc);
    if (!report) {
        return fail("cannot open export report for writing");
    }
    report << "{\n"
           << "  \"schema_version\": 1,\n"
           << "  \"input_count\": " << kInputCount << ",\n"
           << "  \"first_accept_cycle\": 0,\n"
           << "  \"last_accept_cycle\": " << kInputCount - 1 << ",\n"
           << "  \"input_interval_cycles\": 1,\n"
           << "  \"input_valid_cycles\": [";
    for (std::size_t index = 0; index < input_valid_cycles.size(); ++index) {
        if (index != 0) {
            report << ',';
        }
        report << input_valid_cycles[index];
    }
    report << "],\n"
           << "  \"output_count\": " << stream_result.output_count << ",\n"
           << "  \"first_output_cycle\": " << stream_result.first_output_cycle << ",\n"
           << "  \"last_output_cycle\": " << stream_result.last_output_cycle << ",\n"
           << "  \"output_interval_cycles\": 1,\n"
           << "  \"latency_cycles_min\": " << stream_result.latency_min << ",\n"
           << "  \"latency_cycles_max\": " << stream_result.latency_max << ",\n"
           << "  \"probe_end_cycle\": " << stream_result.probe_end_cycle << ",\n"
           << "  \"valid_cycles\": [";
    for (std::size_t index = 0; index < valid_cycles.size(); ++index) {
        if (index != 0) {
            report << ',';
        }
        report << valid_cycles[index];
    }
    report << "],\n"
           << "  \"records\": [";
    for (std::size_t index = 0; index < stream_records.size(); ++index) {
        if (index != 0) {
            report << ',';
        }
        const Record& record = stream_records[index];
        report << '[' << record.accept_cycle << ',' << record.mode << ','
               << record.input << ',' << record.output_cycle << ',' << record.output << ']';
    }
    report << "],\n"
           << "  \"reset\": {\n"
           << "    \"active_low\": true,\n"
           << "    \"synchronous\": true,\n"
           << "    \"valid_before_assertion\": true,\n"
           << "    \"valid_out_low_after_assertion\": true,\n"
           << "    \"valid_out_low_after_release\": true,\n"
           << "    \"cleared_inflight_valid\": true\n"
           << "  }\n"
           << "}\n";
    report.close();
    if (!report) {
        return fail("failed while writing export report");
    }

    dut.final();
    return 0;
}
