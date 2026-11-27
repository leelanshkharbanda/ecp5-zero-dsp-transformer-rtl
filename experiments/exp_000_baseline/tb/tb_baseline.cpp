#include "Vdut.h"

#include <cstdint>
#include <iostream>

int main() {
    Vdut dut;
    dut.clk = 0;
    dut.x = 0;
    dut.eval();

    dut.x = 0;
    for (int cycle = 0; cycle < 2; ++cycle) {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
    dut.clk = 0;
    dut.eval();

    constexpr int probe_input = 12345;
    dut.x = static_cast<std::uint16_t>(probe_input);
    dut.eval();
    dut.clk = 1;
    dut.eval();
    if (static_cast<std::uint16_t>(dut.y) != 0) {
        std::cerr << "latency check failed after first edge\n";
        return 1;
    }
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    if (static_cast<std::uint16_t>(dut.y) != probe_input) {
        std::cerr << "latency check failed after second edge\n";
        return 1;
    }
    dut.clk = 0;
    dut.eval();

    std::uint64_t failures = 0;
    for (std::uint32_t bits = 0; bits < 65536; ++bits) {
        const int input_value = bits <= 32767
            ? static_cast<int>(bits)
            : static_cast<int>(bits) - 65536;
        const int expected = input_value < 0 ? 0 : input_value;

        dut.clk = 0;
        dut.x = static_cast<std::uint16_t>(bits);
        dut.eval();
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();

        const auto output_bits = static_cast<std::uint16_t>(dut.y);
        const int output_value = output_bits >= 32768
            ? static_cast<int>(output_bits) - 65536
            : static_cast<int>(output_bits);
        if (output_value != expected) {
            if (failures < 5) {
                std::cerr << "mismatch input=" << input_value
                          << " expected=" << expected
                          << " actual=" << output_value << '\n';
            }
            ++failures;
        }

        std::cout << input_value << '\t' << output_value << "\t2\n";
        dut.clk = 0;
        dut.eval();
    }

    dut.final();
    if (failures != 0) {
        std::cerr << failures << " mismatches\n";
        return 1;
    }
    return 0;
}
