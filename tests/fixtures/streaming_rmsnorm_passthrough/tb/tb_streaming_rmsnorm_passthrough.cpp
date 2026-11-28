#include "Vdut.h"
#include "verilated.h"

#include <algorithm>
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

struct Vector {
    int index;
    int length;
    std::string regime;
    int seed;
    std::vector<int> inputs;
};

struct Record {
    std::int64_t accept_cycle;
    int vector;
    int element;
    int input;
    std::int64_t output_cycle;
    int output;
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

std::vector<Vector> read_vectors(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open vector file");
    std::string line;
    if (!std::getline(input, line) ||
        line != "vector_index\tvector_length\tregime\tseed\telement\tinput") {
        throw std::runtime_error("vector file header is invalid");
    }
    const std::vector<int> lengths = {64, 64, 64, 64};
    const std::vector<std::string> regimes = {"normal", "outlier", "near_zero", "low_variance"};
    const std::vector<int> seeds = {6401, 6402, 6403, 6404};
    std::vector<Vector> vectors(4);
    for (int index = 0; index < 4; ++index) {
        vectors[index] = {index, lengths[index], regimes[index], seeds[index], {}};
    }
    while (std::getline(input, line)) {
        const auto fields = split_tabs(line);
        if (fields.size() != 6) throw std::runtime_error("vector line is not six-field TSV");
        const int index = parse_int(fields[0], "vector index");
        const int length = parse_int(fields[1], "vector length");
        const int seed = parse_int(fields[3], "seed");
        const int element = parse_int(fields[4], "element");
        const int value = parse_int(fields[5], "input");
        if (index < 0 || index >= 4) throw std::runtime_error("vector index is invalid");
        if (index < static_cast<int>(vectors.size()) && !vectors[index].inputs.empty() &&
            vectors[index].inputs.size() == static_cast<std::size_t>(length)) {
            throw std::runtime_error("vector continued after completion");
        }
        const int expected_element = static_cast<int>(vectors[index].inputs.size());
        if (length != lengths[index] || fields[2] != regimes[index] ||
            seed != seeds[index] || value < -32768 || value > 32767 ||
            element != expected_element) {
            throw std::runtime_error("vector metadata or element order is invalid");
        }
        vectors[index].inputs.push_back(value);
    }
    for (const Vector& vector : vectors) {
        if (static_cast<int>(vector.inputs.size()) != vector.length) {
            throw std::runtime_error("vector has the wrong element count");
        }
    }
    return vectors;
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
    const char* value = std::getenv("STREAMING_RMSNORM_NEGATIVE_CONTROL");
    return value != nullptr && std::strcmp(value, name) == 0;
}

int signed_output(Vdut& dut) {
    return static_cast<int>(static_cast<std::int16_t>(dut.y));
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
    std::vector<Vector> vectors;
    try {
        vectors = read_vectors(vectors_path);
    } catch (const std::exception& error) {
        return fail(error.what());
    }

    Vdut dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.in_valid = 0;
    dut.x = 0;
    dut.vector_len = 64;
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

    // Produce an in-flight identity output, then prove active-low reset clears
    // valid_out only on a synchronous clock edge.
    dut.in_valid = 1;
    dut.x = static_cast<std::uint16_t>(vectors[0].inputs[0]);
    dut.vector_len = 64;
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("identity fixture did not register one-cycle latency");
    dut.in_valid = 0;
    rising_edge(dut);
    ++cycle;
    if (!dut.valid_out || signed_output(dut) != vectors[0].inputs[0]) {
        return fail("reset probe did not produce the expected in-flight output");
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

    // Accuracy pass: each 64-element vector is checked independently while its
    // registered identity outputs drain. The profile compares this trace with
    // the selected FP64 reference.
    dut.rst_n = 0;
    rising_edge(dut);
    ++cycle;
    rising_edge(dut);
    ++cycle;
    dut.rst_n = 1;
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("valid_out became high before the accuracy pass");

    for (const Vector& vector : vectors) {
        std::vector<std::int64_t> accept_cycles(vector.length, 0);
        std::size_t output_element = 0;
        auto capture_accuracy_output = [&]() {
            if (!dut.valid_out) return true;
            if (output_element >= vector.inputs.size()) {
                std::cerr << "accuracy vector emitted an extra stale output\n";
                return false;
            }
            if (signed_output(dut) != vector.inputs[output_element]) {
                std::cerr << "accuracy output is stale or misaligned at vector "
                          << vector.index << " element " << output_element << '\n';
                return false;
            }
            const std::int64_t latency = cycle - accept_cycles[output_element];
            if (latency != 1) {
                std::cerr << "identity fixture latency is not one cycle\n";
                return false;
            }
            std::cout << vector.index << '\t' << output_element << '\t'
                      << vector.inputs[output_element] << '\t' << signed_output(dut)
                      << '\t' << latency << '\n';
            ++output_element;
            return true;
        };
        for (int element = 0; element < vector.length; ++element) {
            dut.in_valid = 1;
            dut.vector_len = vector.length;
            dut.x = static_cast<std::uint16_t>(vector.inputs[element]);
            rising_edge(dut);
            ++cycle;
            accept_cycles[element] = cycle;
            if (!capture_accuracy_output()) return 1;
        }
        dut.in_valid = 0;
        while (output_element < vector.inputs.size()) {
            rising_edge(dut);
            ++cycle;
            if (!capture_accuracy_output()) return 1;
            if (cycle > 10000) return fail("accuracy drain did not emit every element");
        }
        rising_edge(dut);
        ++cycle;
        if (dut.valid_out) return fail("accuracy vector emitted an extra stale output");
    }

    // Independent II=1 evidence pass: all 256 inputs are accepted on adjacent
    // cycles across vector boundaries, with no idle input or draining cycles.
    dut.rst_n = 0;
    rising_edge(dut);
    rising_edge(dut);
    dut.rst_n = 1;
    rising_edge(dut);
    if (dut.valid_out) return fail("valid_out became high before the II=1 burst");
    cycle = 0;

    std::vector<Record> records;
    std::vector<std::int64_t> input_valid_cycles;
    std::vector<std::int64_t> valid_cycles;
    std::vector<std::int64_t> accept_cycles(256, 0);
    std::size_t output_index = 0;
    auto capture_stream_output = [&]() {
        if (!dut.valid_out) return true;
        if (output_index >= 256) {
            std::cerr << "II=1 stream emitted an extra stale output\n";
            return false;
        }
        const int vector_index = static_cast<int>(output_index / 64);
        const int element = static_cast<int>(output_index % 64);
        const int expected = vectors[vector_index].inputs[element];
        if (signed_output(dut) != expected) {
            std::cerr << "II=1 output is stale or misaligned at vector "
                      << vector_index << " element " << element << '\n';
            return false;
        }
        if (cycle - accept_cycles[output_index] != 1) {
            std::cerr << "II=1 identity output latency is not one cycle\n";
            return false;
        }
        records.push_back({accept_cycles[output_index], vector_index, element,
                           expected, cycle, signed_output(dut)});
        valid_cycles.push_back(cycle);
        ++output_index;
        return true;
    };

    for (int flat_index = 0; flat_index < 256; ++flat_index) {
        const int vector_index = flat_index / 64;
        const int element = flat_index % 64;
        dut.in_valid = 1;
        dut.vector_len = 64;
        dut.x = static_cast<std::uint16_t>(vectors[vector_index].inputs[element]);
        rising_edge(dut);
        ++cycle;
        accept_cycles[flat_index] = cycle;
        input_valid_cycles.push_back(cycle);
        if (!capture_stream_output()) return 1;
    }
    dut.in_valid = 0;
    while (output_index < 256) {
        rising_edge(dut);
        ++cycle;
        if (!capture_stream_output()) return 1;
        if (cycle > 10000) return fail("II=1 drain did not emit every element");
    }
    rising_edge(dut);
    ++cycle;
    if (dut.valid_out) return fail("II=1 stream emitted an extra stale output");
    if (records.size() != 256 || input_valid_cycles.size() != 256) {
        return fail("II=1 stream did not emit exactly 256 records");
    }
    for (int index = 0; index < 256; ++index) {
        if (input_valid_cycles[index] != index + 1) {
            return fail("II=1 input acceptance cycles are not contiguous");
        }
    }

    std::vector<int> vector_lengths;
    for (const Vector& vector : vectors) vector_lengths.push_back(vector.length);
    if (control_enabled("vector_length")) vector_lengths[0] = 63;
    if (control_enabled("gap")) valid_cycles.erase(valid_cycles.begin() + 2);

    std::vector<Record> report_records = records;
    if (control_enabled("misaligned")) ++report_records[0].output;
    if (control_enabled("dropped")) report_records.erase(report_records.begin() + 3);
    if (control_enabled("duplicate")) {
        const Record duplicate = report_records[2];
        report_records.insert(report_records.begin() + 3, duplicate);
    }

    std::ofstream report(report_path, std::ios::out | std::ios::trunc);
    if (!report) return fail("cannot open stream report for writing");
    report << "{\n  \"schema_version\": 1,\n"
           << "  \"input_count\": 256,\n"
           << "  \"first_accept_cycle\": 1,\n"
           << "  \"last_accept_cycle\": 256,\n"
           << "  \"input_interval_cycles\": 1,\n"
           << "  \"input_valid_cycles\": [";
    for (std::size_t index = 0; index < input_valid_cycles.size(); ++index) {
        if (index) report << ", ";
        report << input_valid_cycles[index];
    }
    report << "],\n  \"vector_lengths\": [";
    for (std::size_t index = 0; index < vector_lengths.size(); ++index) {
        if (index) report << ", ";
        report << vector_lengths[index];
    }
    report << "],\n  \"vectors\": [\n";
    std::size_t record_offset = 0;
    std::int64_t input_offset = 1;
    for (const Vector& vector : vectors) {
        const Record& first = records[record_offset];
        const Record& last = records[record_offset + vector.inputs.size() - 1];
        report << "    {\"vector_index\": " << vector.index
               << ", \"vector_length\": " << vector.length
               << ", \"regime\": \"" << vector.regime << "\""
               << ", \"seed\": " << vector.seed
               << ", \"first_accept_cycle\": " << input_offset
               << ", \"last_accept_cycle\": " << input_offset + vector.length - 1
               << ", \"first_output_cycle\": " << first.output_cycle
               << ", \"last_output_cycle\": " << last.output_cycle
               << ", \"latency_cycles_min\": 1"
               << ", \"latency_cycles_max\": 1"
               << ", \"output_interval_cycles\": 1}";
        if (vector.index != 3) report << ",";
        report << "\n";
        record_offset += vector.length;
        input_offset += vector.length;
    }
    report << "  ],\n  \"valid_cycles\": [";
    for (std::size_t index = 0; index < valid_cycles.size(); ++index) {
        if (index) report << ", ";
        report << valid_cycles[index];
    }
    report << "],\n  \"records\": [";
    for (std::size_t index = 0; index < report_records.size(); ++index) {
        if (index) report << ",";
        report << "\n    [" << report_records[index].accept_cycle << ", "
               << report_records[index].vector << ", " << report_records[index].element
               << ", " << report_records[index].input << ", "
               << report_records[index].output_cycle << ", "
               << report_records[index].output << "]";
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
