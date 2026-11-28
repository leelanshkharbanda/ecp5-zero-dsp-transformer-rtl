`timescale 1ns/1ps

module gelu_q610_rom_interp (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [15:0] in_code,
    output logic [15:0] out_code,
    output logic        valid_out
);

    logic [15:0] input_stage1;
    logic        valid_stage1;
    logic [15:0] magnitude;
    logic [4:0]  segment_index;
    logic [3:0]  fraction;
    logic [5:0]  value_rom [0:31];
    logic signed [4:0] delta_rom [0:31];
    logic [5:0]  value_comb;
    logic signed [4:0] delta_comb;
    logic signed [8:0] delta_wide;
    logic signed [8:0] product;
    logic [9:0]  value_aligned;
    logic signed [10:0] numerator;
    logic signed [10:0] rounded;
    logic [8:0]  correction_comb;
    logic [15:0] positive_result;
    logic [15:0] negative_result;
    logic [15:0] result_comb;

    initial begin
        value_rom[0] = 6'd0;
        value_rom[1] = 6'd15;
        value_rom[2] = 6'd26;
        value_rom[3] = 6'd34;
        value_rom[4] = 6'd40;
        value_rom[5] = 6'd43;
        value_rom[6] = 6'd44;
        value_rom[7] = 6'd43;
        value_rom[8] = 6'd40;
        value_rom[9] = 6'd38;
        value_rom[10] = 6'd34;
        value_rom[11] = 6'd29;
        value_rom[12] = 6'd26;
        value_rom[13] = 6'd21;
        value_rom[14] = 6'd18;
        value_rom[15] = 6'd14;
        value_rom[16] = 6'd12;
        value_rom[17] = 6'd9;
        value_rom[18] = 6'd7;
        value_rom[19] = 6'd5;
        value_rom[20] = 6'd4;
        value_rom[21] = 6'd3;
        value_rom[22] = 6'd2;
        value_rom[23] = 6'd1;
        value_rom[24] = 6'd1;
        value_rom[25] = 6'd1;
        value_rom[26] = 6'd0;
        value_rom[27] = 6'd0;
        value_rom[28] = 6'd0;
        value_rom[29] = 6'd0;
        value_rom[30] = 6'd0;
        value_rom[31] = 6'd0;
        delta_rom[0] = 5'sd15;
        delta_rom[1] = 5'sd11;
        delta_rom[2] = 5'sd8;
        delta_rom[3] = 5'sd6;
        delta_rom[4] = 5'sd3;
        delta_rom[5] = 5'sd1;
        delta_rom[6] = -5'sd1;
        delta_rom[7] = -5'sd3;
        delta_rom[8] = -5'sd2;
        delta_rom[9] = -5'sd4;
        delta_rom[10] = -5'sd5;
        delta_rom[11] = -5'sd3;
        delta_rom[12] = -5'sd5;
        delta_rom[13] = -5'sd3;
        delta_rom[14] = -5'sd4;
        delta_rom[15] = -5'sd2;
        delta_rom[16] = -5'sd3;
        delta_rom[17] = -5'sd2;
        delta_rom[18] = -5'sd2;
        delta_rom[19] = -5'sd1;
        delta_rom[20] = -5'sd1;
        delta_rom[21] = -5'sd1;
        delta_rom[22] = -5'sd1;
        delta_rom[23] = 5'sd0;
        delta_rom[24] = 5'sd0;
        delta_rom[25] = -5'sd1;
        delta_rom[26] = 5'sd0;
        delta_rom[27] = 5'sd0;
        delta_rom[28] = 5'sd0;
        delta_rom[29] = 5'sd0;
        delta_rom[30] = 5'sd0;
        delta_rom[31] = 5'sd0;
    end

    assign magnitude = input_stage1[15]
                     ? (~input_stage1 + 16'd1) : input_stage1;
    assign segment_index = magnitude[11:7];
    assign fraction = magnitude[6:3];
    assign value_comb = value_rom[segment_index];
    assign delta_comb = delta_rom[segment_index];
    assign delta_wide = {{4{delta_comb[4]}}, delta_comb};

    assign product = (fraction[3] ? (delta_wide <<< 3) : 9'sd0)
                   + (fraction[2] ? (delta_wide <<< 2) : 9'sd0)
                   + (fraction[1] ? (delta_wide <<< 1) : 9'sd0)
                   + (fraction[0] ? delta_wide : 9'sd0);

    assign value_aligned = {value_comb, 4'b0000};
    assign numerator = $signed({1'b0, value_aligned})
                     + $signed({{2{product[8]}}, product});
    assign rounded = numerator + 11'sd2;
    assign correction_comb = {1'b0, rounded[9:2]};
    assign positive_result = magnitude - {{7{1'b0}}, correction_comb};
    assign negative_result = -{{7{1'b0}}, correction_comb};

    assign result_comb = (magnitude >= 16'd4096)
                       ? (input_stage1[15] ? 16'd0 : input_stage1)
                       : (input_stage1[15] ? negative_result : positive_result);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_stage1 <= 1'b0;
            valid_out <= 1'b0;
        end else begin
            input_stage1 <= in_code;
            valid_stage1 <= in_valid;
            out_code <= result_comb;
            valid_out <= valid_stage1;
        end
    end

endmodule
