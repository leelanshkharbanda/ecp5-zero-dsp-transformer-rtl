#include "Vdut.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {

constexpr std::uint32_t kVectorCount = 65536;
constexpr int kMaxAbsRawError = 8;
constexpr int kMaxLatency = 3;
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

}  // namespace

int main() {
    Vdut dut;
    dut.clk = 0;
    dut.valid_in = 0;
    dut.x = 0;
    dut.eval();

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

        int latency = 1;
        while (!dut.valid_out && latency < kMaxLatency) {
            rising_edge(dut);
            ++latency;
        }

        if (!dut.valid_out) {
            std::cerr << "valid output missing within " << kMaxLatency
                      << " cycles for input " << input_value << '\n';
            return 1;
        }

        const auto output_bits = static_cast<std::uint16_t>(dut.y);
        const int output_value = signed_code(output_bits);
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

        std::cout << input_value << '\t' << output_value << '\t' << latency << '\n';
    }

    const double active_mse = active_error_sum / static_cast<double>(active_vectors);
    const double full_mse = full_error_sum / static_cast<double>(kVectorCount);
    if (active_vectors != 4097 || active_mse > kActiveMseLimit ||
        full_mse > kFullMseLimit) {
        std::cerr << "exhaustive accuracy limit failed\n";
        return 1;
    }

    dut.final();
    if (failures != 0) {
        std::cerr << failures << " outputs exceeded the absolute error bound\n";
        return 1;
    }
    return 0;
}
