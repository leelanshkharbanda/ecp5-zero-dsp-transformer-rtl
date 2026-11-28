`timescale 1ns/1ps

module silu_q88_timing_audit (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] magnitude_comb;
    logic [2:0]  segment;
    logic [10:0] segment_base;
    logic [10:0] local_offset;
    logic [4:0]  local_t;
    logic signed [11:0] slope_product_raw;
    logic signed [11:0] intercept_aligned;
    logic signed [11:0] line_sum;
    logic signed [11:0] line_rounded;
    logic signed [5:0]  correction_comb;
    logic [8:0]  correction_raw;
    logic signed [11:0] positive_result_comb;
    logic signed [11:0] negative_result_comb;
    logic [15:0] result_comb;
    (* keep *) logic [15:0] input_stage1;
    (* keep *) logic        valid_stage1;

    assign magnitude_comb = input_stage1[15]
                         ? (~input_stage1 + 16'd1) : input_stage1;

    always_comb begin
        if (magnitude_comb >= 16'd1280) begin
            segment = 3'd7;
        end else if (magnitude_comb >= 16'd1024) begin
            segment = 3'd6;
        end else if (magnitude_comb >= 16'd832) begin
            segment = 3'd5;
        end else if (magnitude_comb >= 16'd640) begin
            segment = 3'd4;
        end else if (magnitude_comb >= 16'd384) begin
            segment = 3'd3;
        end else if (magnitude_comb >= 16'd192) begin
            segment = 3'd2;
        end else if (magnitude_comb >= 16'd64) begin
            segment = 3'd1;
        end else begin
            segment = 3'd0;
        end

        case (segment)
            3'd0: segment_base = 11'd0;
            3'd1: segment_base = 11'd64;
            3'd2: segment_base = 11'd192;
            3'd3: segment_base = 11'd384;
            3'd4: segment_base = 11'd640;
            3'd5: segment_base = 11'd832;
            3'd6: segment_base = 11'd1024;
            default: segment_base = 11'd1280;
        endcase
    end

    assign local_offset = magnitude_comb[10:0] - segment_base;
    assign local_t = local_offset[7:3];

    always_comb begin
        case (segment)
            3'd0: slope_product_raw = $signed({7'd0, local_t}) <<< 4;
            3'd1: slope_product_raw = $signed({7'd0, local_t}) <<< 3;
            3'd2: slope_product_raw = $signed({7'd0, local_t}) <<< 1;
            3'd3, 3'd4, 3'd5: begin
                slope_product_raw = -($signed({7'd0, local_t}) <<< 1)
                                  - $signed({7'd0, local_t});
            end
            3'd6: slope_product_raw = -$signed({7'd0, local_t});
            default: slope_product_raw = 12'sd0;
        endcase

        case (segment)
            3'd0: intercept_aligned = 12'sd0;
            3'd1: intercept_aligned = 12'sd128;
            3'd2: intercept_aligned = 12'sd256;
            3'd3: intercept_aligned = 12'sd288;
            3'd4: intercept_aligned = 12'sd192;
            3'd5: intercept_aligned = 12'sd128;
            3'd6: intercept_aligned = 12'sd64;
            default: intercept_aligned = 12'sd32;
        endcase
    end

    assign line_sum = slope_product_raw + intercept_aligned;
    assign line_rounded = line_sum + 12'sd16;
    assign correction_comb = line_rounded[10:5];
    assign correction_raw = {correction_comb, 3'b000};

    assign positive_result_comb = $signed({1'b0, magnitude_comb[10:0]})
                                - $signed({{3{correction_raw[8]}}, correction_raw});
    assign negative_result_comb = -$signed({{3{correction_raw[8]}}, correction_raw});

    always_comb begin
        if (magnitude_comb >= 16'd1536) begin
            result_comb = input_stage1[15] ? 16'd0 : magnitude_comb;
        end else if (input_stage1[15]) begin
            result_comb = {{4{negative_result_comb[11]}}, negative_result_comb};
        end else begin
            result_comb = {{4{positive_result_comb[11]}}, positive_result_comb};
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_stage1 <= 1'b0;
            valid_out <= 1'b0;
            input_stage1 <= 16'd1;
        end else begin
            valid_stage1 <= valid_in;
            valid_out <= valid_stage1;
            input_stage1 <= x;
        end
        y <= result_comb;
    end

endmodule
