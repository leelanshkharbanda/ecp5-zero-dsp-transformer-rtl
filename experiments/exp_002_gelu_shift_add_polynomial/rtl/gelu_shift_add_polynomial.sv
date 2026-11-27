`timescale 1ns/1ps

module gelu_shift_add_polynomial (
    input  logic        clk,
    input  logic        valid_in,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] magnitude_comb;
    logic        sign_comb;
    logic [9:0]  clipped_magnitude_comb;
    logic [19:0] square_comb;
    logic [15:0] u_comb;
    logic [31:0] u_squared_product_comb;
    logic [15:0] u_squared_comb;
    logic [31:0] u_cubed_product_comb;
    logic [15:0] u_cubed_comb;

    logic [15:0] magnitude_reg;
    logic        sign_reg;
    logic        valid_reg;
    logic [15:0] u_reg;
    logic [15:0] u_squared_reg;
    logic [15:0] u_cubed_reg;

    logic signed [25:0] c1_product_comb;
    logic signed [25:0] c2_product_comb;
    logic signed [25:0] c3_product_comb;
    logic signed [27:0] polynomial_sum_comb;
    logic signed [27:0] correction_scaled_comb;
    logic [9:0]  correction_reg;
    logic [15:0] magnitude_result_reg;
    logic        sign_result_reg;
    logic        valid_result_reg;

    logic [10:0] positive_result_comb;
    logic [15:0] output_comb;

    function automatic logic [19:0] square_q10(input logic [9:0] value);
        logic [19:0] accumulator;
        begin
            accumulator = 20'd0;
            for (int i = 0; i < 10; ++i) begin
                if (value[i]) begin
                    accumulator = accumulator + ({{10{1'b0}}, value} << i);
                end
            end
            square_q10 = accumulator;
        end
    endfunction

    function automatic logic [31:0] multiply_shift_add(
        input logic [15:0] left,
        input logic [15:0] right
    );
        logic [31:0] accumulator;
        begin
            accumulator = 32'd0;
            for (int i = 0; i < 16; ++i) begin
                if (right[i]) begin
                    accumulator = accumulator + ({16'd0, left} << i);
                end
            end
            multiply_shift_add = accumulator;
        end
    endfunction

    function automatic logic signed [25:0] coefficient_c1(
        input logic [15:0] value
    );
        logic signed [25:0] extended;
        begin
            extended = {10'd0, value};
            coefficient_c1 = (extended <<< 8) + (extended <<< 7)
                           + (extended <<< 3) + extended;
        end
    endfunction

    function automatic logic signed [25:0] coefficient_c2(
        input logic [15:0] value
    );
        logic signed [25:0] extended;
        begin
            extended = {10'd0, value};
            coefficient_c2 = -(extended <<< 8) + (extended <<< 6)
                             - (extended <<< 3) + extended;
        end
    endfunction

    function automatic logic signed [25:0] coefficient_c3(
        input logic [15:0] value
    );
        logic signed [25:0] extended;
        begin
            extended = {10'd0, value};
            coefficient_c3 = (extended <<< 6) - (extended <<< 4)
                           + (extended <<< 1);
        end
    endfunction

    assign sign_comb = x[15];
    assign magnitude_comb = sign_comb ? (~x + 16'd1) : x;
    assign clipped_magnitude_comb = magnitude_comb > 16'd640
                                  ? 10'd640 : magnitude_comb[9:0];
    assign square_comb = square_q10(clipped_magnitude_comb);
    assign u_comb = square_comb[19:4];
    assign u_squared_product_comb = multiply_shift_add(u_comb, u_comb);
    assign u_squared_comb = u_squared_product_comb[29:14];
    assign u_cubed_product_comb = multiply_shift_add(u_squared_comb, u_comb);
    assign u_cubed_comb = u_cubed_product_comb[29:14];

    assign c1_product_comb = coefficient_c1(u_reg);
    assign c2_product_comb = coefficient_c2(u_squared_reg);
    assign c3_product_comb = coefficient_c3(u_cubed_reg);
    assign polynomial_sum_comb = {{2{c1_product_comb[25]}}, c1_product_comb}
                               + {{2{c2_product_comb[25]}}, c2_product_comb}
                               + {{2{c3_product_comb[25]}}, c3_product_comb};
    assign correction_scaled_comb = (polynomial_sum_comb + 28'sd8192) >>> 14;

    assign positive_result_comb = {1'b0, magnitude_result_reg[9:0]}
                                + {correction_reg, 1'b0} + 11'd1;
    always_comb begin
        if (magnitude_result_reg >= 16'd640) begin
            output_comb = sign_result_reg ? 16'd0 : magnitude_result_reg;
        end else begin
            output_comb = sign_result_reg
                        ? {6'd0, positive_result_comb[10:1]} - {6'd0, magnitude_result_reg[9:0]}
                        : {6'd0, positive_result_comb[10:1]};
        end
    end

    always_ff @(posedge clk) begin
        magnitude_reg <= magnitude_comb;
        sign_reg <= sign_comb;
        valid_reg <= valid_in;
        u_reg <= u_comb;
        u_squared_reg <= u_squared_comb;
        u_cubed_reg <= u_cubed_comb;

        correction_reg <= correction_scaled_comb[9:0];
        magnitude_result_reg <= magnitude_reg;
        sign_result_reg <= sign_reg;
        valid_result_reg <= valid_reg;

        y <= output_comb;
        valid_out <= valid_result_reg;
    end

endmodule
