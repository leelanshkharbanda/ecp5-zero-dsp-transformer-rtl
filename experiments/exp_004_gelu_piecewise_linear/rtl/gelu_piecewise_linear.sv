`timescale 1ns/1ps

module gelu_piecewise_linear (
    input  logic        clk,
    input  logic        valid_in,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] magnitude_comb;
    logic        sign_comb;
    logic [15:0] magnitude_reg;
    logic        sign_reg;
    logic        valid_reg;

    logic [1:0]  segment;
    logic [5:0]  local_t;
    logic signed [7:0] intercept;
    logic signed [12:0] slope_product_raw;
    logic signed [12:0] slope_rounded;
    logic signed [7:0] slope_term;
    logic signed [7:0] correction_comb;
    logic signed [7:0] correction_reg;

    logic [15:0] magnitude_result_reg;
    logic        sign_result_reg;
    logic        valid_result_reg;
    logic [15:0] base_comb;
    logic signed [15:0] active_result_comb;

    assign sign_comb = x[15];
    assign magnitude_comb = sign_comb ? (~x + 16'd1) : x;

    function automatic logic signed [12:0] slope_product(
        input logic [1:0] segment_value,
        input logic [5:0] value
    );
        logic signed [12:0] v;
        begin
            v = {7'd0, value};
            case (segment_value)
                2'd0: slope_product = (v <<< 5) + (v <<< 3);
                2'd1: slope_product = v;
                2'd2: slope_product = -(v <<< 5) + (v <<< 1);
                2'd3: slope_product = -(v <<< 3) - v;
                default: slope_product = 13'sd0;
            endcase
        end
    endfunction

    always_comb begin
        segment = magnitude_reg[9] ? 2'd3
                : magnitude_reg[8] ? 2'd2
                : magnitude_reg[7] ? 2'd1
                : 2'd0;
        case (segment)
            2'd0, 2'd1: local_t = magnitude_reg[6:1];
            2'd2: local_t = magnitude_reg[7:2];
            default: local_t = magnitude_reg[8:3];
        endcase

        case (segment)
            2'd0: intercept = 8'sd4;
            2'd1: intercept = 8'sd42;
            2'd2: intercept = 8'sd41;
            default: intercept = 8'sd7;
        endcase

        slope_product_raw = slope_product(segment, local_t);
        slope_rounded = slope_product_raw + 13'sd16;
        slope_term = {slope_rounded[12], slope_rounded[12:6]};
        correction_comb = intercept + slope_term;
    end

    assign base_comb = sign_result_reg ? 16'd0 : magnitude_result_reg;
    assign active_result_comb = base_comb
        - $signed({{8{correction_reg[7]}}, correction_reg});

    always_ff @(posedge clk) begin
        magnitude_reg <= magnitude_comb;
        sign_reg <= sign_comb;
        valid_reg <= valid_in;

        correction_reg <= correction_comb;
        magnitude_result_reg <= magnitude_reg;
        sign_result_reg <= sign_reg;
        valid_result_reg <= valid_reg;

        if (|magnitude_result_reg[15:10]) begin
            y <= sign_result_reg ? 16'd0 : magnitude_result_reg;
        end else begin
            y <= active_result_comb;
        end
        valid_out <= valid_result_reg;
    end

endmodule
