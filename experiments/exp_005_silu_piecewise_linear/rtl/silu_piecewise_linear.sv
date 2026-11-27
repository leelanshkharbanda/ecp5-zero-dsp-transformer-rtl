`timescale 1ns/1ps

module silu_piecewise_linear (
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

    logic [2:0]  segment;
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
    logic signed [15:0] correction_extended;
    logic signed [15:0] active_result_comb;

    assign sign_comb = x[15];
    assign magnitude_comb = sign_comb ? (~x + 16'd1) : x;
    assign correction_extended = {{8{correction_reg[7]}}, correction_reg};
    assign active_result_comb = sign_result_reg ? -correction_extended
        : $signed(magnitude_result_reg) - correction_extended;

    function automatic logic signed [12:0] slope_product(
        input logic [2:0] segment_value,
        input logic [5:0] value
    );
        logic signed [12:0] v;
        begin
            v = {7'd0, value};
            case (segment_value)
                3'd0: slope_product = (v <<< 5) + (v <<< 4);
                3'd1: slope_product = (v <<< 4) + (v <<< 2);
                3'd2: slope_product = -(v <<< 3);
                3'd3: slope_product = -(v <<< 5) - (v <<< 3);
                3'd4: slope_product = -(v <<< 4);
                default: slope_product = 13'sd0;
            endcase
        end
    endfunction

    always_comb begin
        if (magnitude_reg[11]) begin
            segment = 3'd5;
        end else if (magnitude_reg[10]) begin
            segment = 3'd4;
        end else if (magnitude_reg[9]) begin
            segment = 3'd3;
        end else if (magnitude_reg[8]) begin
            segment = 3'd2;
        end else if (magnitude_reg[7]) begin
            segment = 3'd1;
        end else begin
            segment = 3'd0;
        end

        case (segment)
            3'd0, 3'd1: local_t = magnitude_reg[6:1];
            3'd2: local_t = magnitude_reg[7:2];
            3'd3: local_t = magnitude_reg[8:3];
            3'd4: local_t = magnitude_reg[9:4];
            default: local_t = 6'd0;
        endcase

        case (segment)
            3'd0: intercept = 8'sd3;
            3'd1: intercept = 8'sd51;
            3'd2: intercept = 8'sd72;
            3'd3: intercept = 8'sd57;
            3'd4: intercept = 8'sd13;
            default: intercept = 8'sd0;
        endcase

        slope_product_raw = slope_product(segment, local_t);
        slope_rounded = slope_product_raw + 13'sd32;
        slope_term = {slope_rounded[12], slope_rounded[12:6]};
        correction_comb = intercept + slope_term;
    end

    always_ff @(posedge clk) begin
        magnitude_reg <= magnitude_comb;
        sign_reg <= sign_comb;
        valid_reg <= valid_in;

        correction_reg <= correction_comb;
        magnitude_result_reg <= magnitude_reg;
        sign_result_reg <= sign_reg;
        valid_result_reg <= valid_reg;

        if (|magnitude_result_reg[15:11]) begin
            y <= sign_result_reg ? 16'd0 : magnitude_result_reg;
        end else begin
            y <= active_result_comb[15:0];
        end
        valid_out <= valid_result_reg;
    end

endmodule
