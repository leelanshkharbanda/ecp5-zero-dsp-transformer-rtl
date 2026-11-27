`timescale 1ns/1ps

module gelu_piecewise_linear_narrow (
    input  logic        clk,
    input  logic        valid_in,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] magnitude_comb;
    logic [1:0] segment;
    logic [5:0] local_t;
    logic signed [6:0] intercept;
    logic signed [6:0] slope;
    logic signed [12:0] slope_product_raw;
    logic signed [12:0] slope_rounded;
    logic signed [6:0] slope_term;
    logic signed [6:0] correction_comb;
    logic [9:0] correction_raw;
    logic signed [10:0] positive_result_comb;
    logic signed [10:0] negative_result_comb;
    logic [15:0] result_comb;
    logic [15:0] input_stage1;
    logic [15:0] result_stage1;
    logic valid_stage1;
    logic valid_stage2;

    assign magnitude_comb = input_stage1[15]
                         ? (~input_stage1 + 16'd1) : input_stage1;

    always_comb begin
        segment = magnitude_comb[9] ? 2'd3
                : magnitude_comb[8] ? 2'd2
                : magnitude_comb[7] ? 2'd1
                : 2'd0;
        case (segment)
            2'd0, 2'd1: local_t = magnitude_comb[6:1];
            2'd2: local_t = magnitude_comb[7:2];
            default: local_t = magnitude_comb[8:3];
        endcase

        case (segment)
            2'd0: begin
                intercept = 7'sd0;
                slope = 7'sd5;
            end
            2'd1: begin
                intercept = 7'sd5;
                slope = -7'sd1;
            end
            2'd2: begin
                intercept = 7'sd5;
                slope = -7'sd4;
            end
            default: begin
                intercept = 7'sd1;
                slope = -7'sd2;
            end
        endcase
    end

    always_comb begin
        case (slope)
            7'sd5: slope_product_raw = $signed({7'd0, local_t})
                                            + ($signed({7'd0, local_t}) <<< 2);
            -7'sd1: slope_product_raw = -$signed({7'd0, local_t});
            -7'sd4: slope_product_raw = -($signed({7'd0, local_t}) <<< 2);
            default: slope_product_raw = -($signed({7'd0, local_t}) <<< 1);
        endcase
        slope_rounded = slope_product_raw + 13'sd63;
        slope_term = slope_rounded[12:6];
        correction_comb = intercept + slope_term;
    end

    assign correction_raw = {correction_comb, 3'b000};
    assign positive_result_comb = $signed({1'b0, magnitude_comb[9:0]})
                                - $signed({1'b0, correction_raw});
    assign negative_result_comb = -$signed({1'b0, correction_raw});

    always_comb begin
        if (|magnitude_comb[15:10]) begin
            result_comb = input_stage1[15] ? 16'd0 : magnitude_comb;
        end else if (input_stage1[15]) begin
            result_comb = {{5{negative_result_comb[10]}}, negative_result_comb};
        end else begin
            result_comb = {{5{positive_result_comb[10]}}, positive_result_comb};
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
