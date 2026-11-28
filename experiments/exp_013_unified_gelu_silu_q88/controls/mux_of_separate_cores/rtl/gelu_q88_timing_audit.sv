`timescale 1ns/1ps

module gelu_q88_timing_audit (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] magnitude_comb;
    logic [2:0]  segment;
    logic [7:0]  local_offset1;
    logic [9:0]  local_offset3;
    logic [4:0]  local_t;
    logic signed [10:0] slope_product_raw;
    logic signed [10:0] slope_rounded;
    logic signed [5:0]  slope_term;
    logic signed [5:0]  correction_comb;
    logic [8:0]  correction_raw;
    logic signed [10:0] positive_result_comb;
    logic signed [10:0] negative_result_comb;
    logic [15:0] result_comb;
    (* keep *) logic [15:0] input_stage1;
    (* keep *) logic        valid_stage1;

    assign magnitude_comb = input_stage1[15]
                         ? (~input_stage1 + 16'd1) : input_stage1;
    assign local_offset1 = magnitude_comb[7:0] - 8'd64;
    assign local_offset3 = magnitude_comb[9:0] - 10'd384;

    always_comb begin
        if (magnitude_comb >= 16'd640) begin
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
            3'd0: local_t = magnitude_comb[5:1];
            3'd1: local_t = local_offset1[6:2];
            3'd3: local_t = local_offset3[7:3];
            default: local_t = 5'd0;
        endcase
    end

    always_comb begin
        case (segment)
            3'd0: begin
                slope_product_raw = $signed({6'd0, local_t})
                                  + ($signed({6'd0, local_t}) <<< 1);
            end
            3'd1: begin
                slope_product_raw = $signed({6'd0, local_t}) <<< 1;
            end
            3'd3: begin
                slope_product_raw = -($signed({6'd0, local_t})
                                  + ($signed({6'd0, local_t}) <<< 1));
            end
            default: slope_product_raw = 11'sd0;
        endcase
        slope_rounded = slope_product_raw + 11'sd16;
        slope_term = slope_rounded[10:5];
    end

    always_comb begin
        case (segment)
            3'd0: correction_comb = slope_term;
            3'd1: correction_comb = 6'sd4 + slope_term;
            3'd2: begin
                correction_comb = (magnitude_comb >= 16'd294)
                                ? 6'sd4 : 6'sd5;
            end
            3'd3: correction_comb = 6'sd3 + slope_term;
            default: correction_comb = 6'sd0;
        endcase
    end

    assign correction_raw = {correction_comb, 3'b000};
    assign positive_result_comb = $signed({1'b0, magnitude_comb[9:0]})
                                - $signed({{2{correction_raw[8]}}, correction_raw});
    assign negative_result_comb = -$signed({{2{correction_raw[8]}}, correction_raw});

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
        if (!rst_n) begin
            valid_stage1 <= 1'b0;
            valid_out <= 1'b0;
            input_stage1 <= 16'd0;
        end else begin
            valid_stage1 <= valid_in;
            valid_out <= valid_stage1;
            input_stage1 <= x;
        end
        y <= result_comb;
    end

endmodule
