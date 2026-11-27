`timescale 1ns/1ps

module silu_piecewise_linear_narrow (
    input  logic        clk,
    input  logic        valid_in,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] magnitude_comb;
    logic [2:0] segment;
    logic [5:0] local_t;
    logic signed [7:0] intercept;
    logic signed [13:0] slope_product_raw;
    logic signed [13:0] slope_rounded;
    logic signed [7:0] slope_term;
    logic signed [7:0] correction_comb;
    logic [9:0] correction_raw;
    logic signed [11:0] positive_result_comb;
    logic signed [11:0] negative_result_comb;
    logic [15:0] result_comb;
    logic [15:0] input_stage1;
    logic [15:0] result_stage1;
    logic valid_stage1;
    logic valid_stage2;

    assign magnitude_comb = input_stage1[15]
                         ? (~input_stage1 + 16'd1) : input_stage1;

    always_comb begin
        if (magnitude_comb[11]) begin
            segment = 3'd5;
        end else if (magnitude_comb[10]) begin
            segment = 3'd4;
        end else if (magnitude_comb[9]) begin
            segment = 3'd3;
        end else if (magnitude_comb[8]) begin
            segment = 3'd2;
        end else if (magnitude_comb[7]) begin
            segment = 3'd1;
        end else begin
            segment = 3'd0;
        end

        case (segment)
            3'd0, 3'd1: local_t = magnitude_comb[6:1];
            3'd2: local_t = magnitude_comb[7:2];
            3'd3: local_t = magnitude_comb[8:3];
            3'd4: local_t = magnitude_comb[9:4];
            default: local_t = 6'd0;
        endcase

        case (segment)
            3'd0: intercept = 8'sd1;
            3'd1: intercept = 8'sd13;
            3'd2: intercept = 8'sd18;
            3'd3: intercept = 8'sd14;
            3'd4: intercept = 8'sd3;
            default: intercept = 8'sd0;
        endcase
    end

    always_comb begin
        case (segment)
            3'd0: slope_product_raw = ($signed({8'd0, local_t}) <<< 3)
                                        + ($signed({8'd0, local_t}) <<< 2);
            3'd1: slope_product_raw = $signed({8'd0, local_t}) <<< 2;
            3'd2: slope_product_raw = -($signed({8'd0, local_t}) <<< 1);
            3'd3: slope_product_raw = -($signed({8'd0, local_t}) <<< 3)
                                        - ($signed({8'd0, local_t}) <<< 1);
            default: slope_product_raw = -($signed({8'd0, local_t}) <<< 1)
                                        - $signed({8'd0, local_t});
        endcase
        slope_rounded = slope_product_raw + 14'sd32;
        slope_term = slope_rounded[13:6];
        correction_comb = intercept + slope_term;
    end

    assign correction_raw = {correction_comb, 2'b00};
    assign positive_result_comb = $signed({1'b0, magnitude_comb[10:0]})
                                - $signed({2'b00, correction_raw});
    assign negative_result_comb = -$signed({2'b00, correction_raw});

    always_comb begin
        if (|magnitude_comb[15:11]) begin
            result_comb = input_stage1[15] ? 16'd0 : magnitude_comb;
        end else if (input_stage1[15]) begin
            result_comb = {{4{negative_result_comb[11]}}, negative_result_comb};
        end else begin
            result_comb = {{4{positive_result_comb[11]}}, positive_result_comb};
        end
    end

    always_ff @(posedge clk) begin
        input_stage1 <= x;
        valid_stage1 <= valid_in;
        result_stage1 <= result_comb;
        valid_stage2 <= valid_stage1;
        y <= result_stage1;
        valid_out <= valid_stage2;
    end

endmodule
