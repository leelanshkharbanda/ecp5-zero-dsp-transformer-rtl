#include "Vdut.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Row {
    int index;
    int length;
    std::string regime;
    int seed;
    std::vector<int> logits;
};

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const std::size_t end = line.find('\t', start);
        fields.push_back(line.substr(start, end == std::string::npos
                                               ? std::string::npos
                                               : end - start));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return fields;
}

int parse_int(const std::string& text, const std::string& context) {
    std::size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size()) throw std::runtime_error(context + " is not an integer");
    return value;
}

std::vector<Row> read_rows(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open vector file");
    std::string line;
    if (!std::getline(input, line) ||
        line != "row_index\trow_length\tregime\tseed\telement\tlogit") {
        throw std::runtime_error("vector file header is invalid");
    }
    const std::vector<int> lengths = {64, 64, 64, 256, 256, 256};
    const std::vector<std::string> regimes = {
        "normal", "near_zero", "outlier", "normal", "near_zero", "outlier"
    };
    const std::vector<int> seeds = {6401, 6402, 6403, 25601, 25602, 25603};
    std::vector<Row> rows(6);
    for (int index = 0; index < 6; ++index) {
        rows[index] = {index, lengths[index], regimes[index], seeds[index], {}};
    }
    while (std::getline(input, line)) {
        const auto fields = split_tabs(line);
        if (fields.size() != 6) throw std::runtime_error("vector line is not six-field TSV");
        const int index = parse_int(fields[0], "row index");
        const int length = parse_int(fields[1], "row length");
        const int seed = parse_int(fields[3], "seed");
        const int element = parse_int(fields[4], "element");
        const int logit = parse_int(fields[5], "logit");
        if (index < 0 || index >= 6) throw std::runtime_error("vector row index is invalid");
        if (index < static_cast<int>(rows.size()) && !rows[index].logits.empty() &&
            rows[index].logits.size() == static_cast<std::size_t>(length)) {
            throw std::runtime_error("vector row continued after completion");
        }
        const int expected_element = static_cast<int>(rows[index].logits.size());
        if (length != lengths[index] || fields[2] != regimes[index] ||
            seed != seeds[index] || logit < -32768 || logit > 32767 ||
            element != expected_element) {
            throw std::runtime_error("vector metadata or element order is invalid");
        }
        rows[index].logits.push_back(logit);
    }
    for (const Row& row : rows) {
        if (static_cast<int>(row.logits.size()) != row.length) {
            throw std::runtime_error("vector row has the wrong element count");
        }
    }
    return rows;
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

bool control_enabled(const char* name) {
    const char* value = std::getenv("STREAMING_SOFTMAX_NEGATIVE_CONTROL");
    return value != nullptr && std::strcmp(value, name) == 0;
}

int uniform_code(int length) {
    return length == 64 ? 4 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const char* vectors_arg = Verilated::commandArgsPlusMatch("vectors=");
    if (vectors_arg == nullptr || vectors_arg[0] == '\0') {
        return fail("missing +vectors=PATH plusarg");
    }
    const std::string vectors_path = vectors_arg + std::strlen("+vectors=");
    const char* report_arg = Verilated::commandArgsPlusMatch("stream_report=");
    if (report_arg == nullptr || report_arg[0] == '\0') {
        return fail("missing +stream_report=PATH plusarg");
    }
    const std::string report_path = report_arg + std::strlen("+stream_report=");
    std::vector<Row> rows;
    try {
        rows = read_rows(vectors_path);
    } catch (const std::exception& error) {
        return fail(error.what());
    }

    Vdut dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.in_valid = 0;
    dut.logit = 0;
    dut.row_len = 64;
    dut.eval();
    std::int64_t cycle = 0;
    rising_edge(dut);
    ++cycle;
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("valid_out survived initial synchronous reset");
    dut.rst_n = 1;
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("valid_out became high on reset release");

    // Create an in-flight probability, then prove active-low reset clears it
    // only on a synchronous clock edge.
    for (const int logit : rows[0].logits) {
        dut.in_valid = 1;
        dut.row_len = rows[0].length;
        dut.logit = static_cast<std::uint16_t>(logit);
        rising_edge(dut);
        ++cycle;
    }
    dut.in_valid = 0;
    while (!dut.valid_out) {
        rising_edge(dut);
        ++cycle;
        if (cycle > 1000) return fail("reset probe did not produce an in-flight valid");
    }
    if (dut.probability != uniform_code(rows[0].length)) {
        return fail("reset probe probability is not uniform");
    }
    const std::int64_t assertion_cycle = cycle;
    dut.rst_n = 0;
    dut.eval();
    if (!dut.valid_out) return fail("reset cleared valid_out asynchronously");
    rising_edge(dut);
    ++cycle;
    const std::int64_t clearing_cycle = cycle;
    if (dut.valid_out) return fail("synchronous reset did not clear in-flight valid_out");
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("valid_out became high while reset remained asserted");
    const std::int64_t release_cycle = cycle;
    dut.rst_n = 1;
    dut.eval();
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("valid_out became high on release without an input");

    // Accuracy pass: each row is checked independently while its probabilities
    // drain. The fixture's literal oracle is uniform Q8.8 output.
    for (const Row& row : rows) {
        std::int64_t last_accept_cycle = 0;
        for (const int logit : row.logits) {
            dut.in_valid = 1;
            dut.row_len = row.length;
            dut.logit = static_cast<std::uint16_t>(logit);
            rising_edge(dut);
            ++cycle;
            last_accept_cycle = cycle;
            if (dut.valid_out) return fail("accuracy output appeared before row completion");
        }
        dut.in_valid = 0;
        std::int64_t latency = 0;
        std::int64_t previous_output_cycle = 0;
        for (std::size_t element = 0; element < row.logits.size(); ++element) {
            rising_edge(dut);
            ++cycle;
            if (!dut.valid_out) return fail("accuracy row has a missing probability");
            if (dut.probability != uniform_code(row.length)) {
                return fail("accuracy probability is not the expected uniform Q8.8 code");
            }
            if (element == 0) {
                latency = cycle - last_accept_cycle;
            } else if (cycle != previous_output_cycle + 1) {
                return fail("accuracy row probabilities are not back-to-back");
            }
            previous_output_cycle = cycle;
            std::cout << row.index << '\t' << element << '\t' << row.logits[element]
                      << '\t' << static_cast<int>(dut.probability) << '\t'
                      << latency << '\n';
        }
        rising_edge(dut);
        ++cycle;
        if (dut.valid_out) return fail("accuracy row emitted an extra stale probability");
    }

    // Reset between accuracy and the independent II=1 evidence pass.
    dut.rst_n = 0;
    rising_edge(dut);
    rising_edge(dut);
    dut.rst_n = 1;
    rising_edge(dut);
    if (dut.valid_out) return fail("valid_out became high before the II=1 burst");
    cycle = 0;

    struct Record {
        std::int64_t accept_cycle;
        int row;
        int element;
        int logit;
        std::int64_t output_cycle;
        int probability;
    };
    std::vector<Record> records;
    std::vector<std::int64_t> input_valid_cycles;
    std::vector<std::int64_t> valid_cycles;
    std::size_t output_row = 0;
    std::size_t output_element = 0;
    auto capture_output = [&]() -> bool {
        if (!dut.valid_out) return true;
        if (output_row >= rows.size()) return false;
        const Row& row = rows[output_row];
        const int actual = static_cast<int>(dut.probability);
        if (actual != uniform_code(row.length)) {
            std::cerr << "II=1 probability is stale or misaligned at row " << output_row
                      << " element " << output_element << '\n';
            return false;
        }
        std::int64_t accept_cycle = 1;
        for (std::size_t previous = 0; previous < output_row; ++previous) {
            accept_cycle += rows[previous].length;
        }
        accept_cycle += output_element;
        records.push_back({accept_cycle, row.index, static_cast<int>(output_element),
                           row.logits[output_element], cycle, actual});
        valid_cycles.push_back(cycle);
        ++output_element;
        if (output_element == row.logits.size()) {
            output_element = 0;
            ++output_row;
        }
        return true;
    };

    for (const Row& row : rows) {
        for (const int logit : row.logits) {
            dut.in_valid = 1;
            dut.row_len = row.length;
            dut.logit = static_cast<std::uint16_t>(logit);
            rising_edge(dut);
            ++cycle;
            input_valid_cycles.push_back(cycle);
            if (!capture_output()) return fail("II=1 stream probability validation failed");
        }
    }
    dut.in_valid = 0;
    while (output_row < rows.size()) {
        rising_edge(dut);
        ++cycle;
        if (!capture_output()) return fail("II=1 drain probability validation failed");
        if (cycle > 10000) return fail("II=1 drain did not emit every probability");
    }
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("II=1 stream emitted an extra stale probability");
    if (records.size() != 960 || input_valid_cycles.size() != 960) {
        return fail("II=1 stream did not emit exactly 960 records");
    }

    std::vector<int> row_lengths;
    for (const Row& row : rows) row_lengths.push_back(row.length);
    if (control_enabled("row_length")) row_lengths[0] = 65;
    if (control_enabled("gap")) valid_cycles.erase(valid_cycles.begin() + 2);
    if (control_enabled("misaligned")) ++records[0].probability;

    std::vector<Record> report_records = records;
    if (control_enabled("dropped")) report_records.erase(report_records.begin() + 3);
    if (control_enabled("duplicate")) {
        const Record duplicate = report_records[2];
        report_records.insert(report_records.begin() + 3, duplicate);
    }

    std::ofstream report(report_path, std::ios::out | std::ios::trunc);
    if (!report) return fail("cannot open stream report for writing");
    report << "{\n  \"schema_version\": 1,\n"
           << "  \"input_count\": 960,\n"
           << "  \"first_accept_cycle\": 1,\n"
           << "  \"last_accept_cycle\": 960,\n"
           << "  \"input_interval_cycles\": 1,\n"
           << "  \"input_valid_cycles\": [";
    for (std::size_t index = 0; index < input_valid_cycles.size(); ++index) {
        if (index) report << ", ";
        report << input_valid_cycles[index];
    }
    report << "],\n  \"row_lengths\": [";
    for (std::size_t index = 0; index < row_lengths.size(); ++index) {
        if (index) report << ", ";
        report << row_lengths[index];
    }
    report << "],\n  \"rows\": [\n";
    std::size_t record_offset = 0;
    std::int64_t input_offset = 1;
    for (const Row& row : rows) {
        const Record& first = records[record_offset];
        const Record& last = records[record_offset + row.logits.size() - 1];
        report << "    {\"row_index\": " << row.index
               << ", \"row_length\": " << row.length
               << ", \"regime\": \"" << row.regime << "\""
               << ", \"seed\": " << row.seed
               << ", \"first_accept_cycle\": " << input_offset
               << ", \"last_accept_cycle\": " << input_offset + row.length - 1
               << ", \"first_output_cycle\": " << first.output_cycle
               << ", \"last_output_cycle\": " << last.output_cycle
               << ", \"latency_cycles\": " << first.output_cycle - (input_offset + row.length - 1)
               << ", \"output_interval_cycles\": 1}";
        if (row.index != 5) report << ",";
        report << "\n";
        record_offset += row.logits.size();
        input_offset += row.length;
    }
    report << "  ],\n  \"valid_cycles\": [";
    for (std::size_t index = 0; index < valid_cycles.size(); ++index) {
        if (index) report << ", ";
        report << valid_cycles[index];
    }
    report << "],\n  \"records\": [";
    for (std::size_t index = 0; index < report_records.size(); ++index) {
        if (index) report << ",";
        report << "\n    [" << report_records[index].accept_cycle << ", " << report_records[index].row
               << ", " << report_records[index].element << ", " << report_records[index].logit
               << ", " << report_records[index].output_cycle << ", "
               << report_records[index].probability << "]";
    }
    report << "\n  ],\n  \"probe_end_cycle\": " << valid_cycles.back()
           << ",\n  \"reset\": {\n"
           << "    \"active_low\": true,\n"
           << "    \"synchronous\": true,\n"
           << "    \"valid_out_low_after_assertion\": true,\n"
           << "    \"valid_out_low_after_release\": true,\n"
           << "    \"cleared_inflight_valid\": "
           << (control_enabled("reset") ? "false" : "true") << ",\n"
           << "    \"valid_before_assertion\": true,\n"
           << "    \"assertion_cycle\": " << assertion_cycle << ",\n"
           << "    \"clearing_cycle\": " << clearing_cycle << ",\n"
           << "    \"release_cycle\": " << release_cycle << "\n  }\n}\n";
    report.close();
    if (!report) return fail("failed while writing stream report");
    dut.final();
    return 0;
}
