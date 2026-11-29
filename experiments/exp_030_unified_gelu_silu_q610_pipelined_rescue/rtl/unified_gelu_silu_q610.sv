`timescale 1ns/1ps

module unified_gelu_silu_q610 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic        mode,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] input_stage1;
    logic        mode_stage1;
    logic        valid_stage1;
    logic [6:0]  value_stage2;
    logic signed [4:0] delta_stage2;
    logic [3:0]  fraction_stage2;
    logic [15:0] magnitude_stage2;
    logic        negative_stage2;
    logic        tail_stage2;
    logic        valid_stage2;
    logic [15:0] magnitude;
    logic [5:0]  segment_index;
    logic [3:0]  fraction;
    logic        tail_comb;
    logic [6:0]  gelu_value_rom [0:31];
    logic [6:0]  silu_value_rom [0:63];
    logic signed [4:0] gelu_delta_rom [0:31];
    logic signed [4:0] silu_delta_rom [0:63];
    logic [6:0]  value_comb;
    logic signed [4:0] delta_comb;
    logic signed [8:0] delta_wide;
    logic signed [8:0] product;
    logic [10:0] value_aligned;
    logic signed [11:0] numerator;
    logic signed [11:0] rounded;
    logic [8:0]  correction_comb;
    logic [15:0] positive_result;
    logic [15:0] negative_result;
    logic [15:0] result_comb;

    initial begin
        gelu_value_rom[0] = 7'd0;
        gelu_value_rom[1] = 7'd15;
        gelu_value_rom[2] = 7'd26;
        gelu_value_rom[3] = 7'd34;
        gelu_value_rom[4] = 7'd40;
        gelu_value_rom[5] = 7'd43;
        gelu_value_rom[6] = 7'd44;
        gelu_value_rom[7] = 7'd43;
        gelu_value_rom[8] = 7'd41;
        gelu_value_rom[9] = 7'd37;
        gelu_value_rom[10] = 7'd34;
        gelu_value_rom[11] = 7'd29;
        gelu_value_rom[12] = 7'd26;
        gelu_value_rom[13] = 7'd21;
        gelu_value_rom[14] = 7'd18;
        gelu_value_rom[15] = 7'd14;
        gelu_value_rom[16] = 7'd12;
        gelu_value_rom[17] = 7'd9;
        gelu_value_rom[18] = 7'd7;
        gelu_value_rom[19] = 7'd5;
        gelu_value_rom[20] = 7'd4;
        gelu_value_rom[21] = 7'd3;
        gelu_value_rom[22] = 7'd2;
        gelu_value_rom[23] = 7'd1;
        gelu_value_rom[24] = 7'd1;
        gelu_value_rom[25] = 7'd1;
        gelu_value_rom[26] = 7'd0;
        gelu_value_rom[27] = 7'd0;
        gelu_value_rom[28] = 7'd0;
        gelu_value_rom[29] = 7'd0;
        gelu_value_rom[30] = 7'd0;
        gelu_value_rom[31] = 7'd0;
        gelu_delta_rom[0] = 5'sd15;
        gelu_delta_rom[1] = 5'sd11;
        gelu_delta_rom[2] = 5'sd8;
        gelu_delta_rom[3] = 5'sd6;
        gelu_delta_rom[4] = 5'sd3;
        gelu_delta_rom[5] = 5'sd1;
        gelu_delta_rom[6] = -5'sd1;
        gelu_delta_rom[7] = -5'sd2;
        gelu_delta_rom[8] = -5'sd4;
        gelu_delta_rom[9] = -5'sd3;
        gelu_delta_rom[10] = -5'sd5;
        gelu_delta_rom[11] = -5'sd3;
        gelu_delta_rom[12] = -5'sd5;
        gelu_delta_rom[13] = -5'sd3;
        gelu_delta_rom[14] = -5'sd4;
        gelu_delta_rom[15] = -5'sd2;
        gelu_delta_rom[16] = -5'sd3;
        gelu_delta_rom[17] = -5'sd2;
        gelu_delta_rom[18] = -5'sd2;
        gelu_delta_rom[19] = -5'sd1;
        gelu_delta_rom[20] = -5'sd1;
        gelu_delta_rom[21] = -5'sd1;
        gelu_delta_rom[22] = -5'sd1;
        gelu_delta_rom[23] = 5'sd0;
        gelu_delta_rom[24] = 5'sd0;
        gelu_delta_rom[25] = -5'sd1;
        gelu_delta_rom[26] = 5'sd0;
        gelu_delta_rom[27] = 5'sd0;
        gelu_delta_rom[28] = 5'sd0;
        gelu_delta_rom[29] = 5'sd0;
        gelu_delta_rom[30] = 5'sd0;
        gelu_delta_rom[31] = 5'sd0;
        silu_value_rom[0] = 7'd0;
        silu_value_rom[1] = 7'd15;
        silu_value_rom[2] = 7'd28;
        silu_value_rom[3] = 7'd39;
        silu_value_rom[4] = 7'd48;
        silu_value_rom[5] = 7'd56;
        silu_value_rom[6] = 7'd62;
        silu_value_rom[7] = 7'd66;
        silu_value_rom[8] = 7'd69;
        silu_value_rom[9] = 7'd71;
        silu_value_rom[10] = 7'd71;
        silu_value_rom[11] = 7'd71;
        silu_value_rom[12] = 7'd70;
        silu_value_rom[13] = 7'd68;
        silu_value_rom[14] = 7'd66;
        silu_value_rom[15] = 7'd64;
        silu_value_rom[16] = 7'd61;
        silu_value_rom[17] = 7'd58;
        silu_value_rom[18] = 7'd55;
        silu_value_rom[19] = 7'd52;
        silu_value_rom[20] = 7'd49;
        silu_value_rom[21] = 7'd45;
        silu_value_rom[22] = 7'd42;
        silu_value_rom[23] = 7'd39;
        silu_value_rom[24] = 7'd36;
        silu_value_rom[25] = 7'd34;
        silu_value_rom[26] = 7'd31;
        silu_value_rom[27] = 7'd29;
        silu_value_rom[28] = 7'd26;
        silu_value_rom[29] = 7'd24;
        silu_value_rom[30] = 7'd22;
        silu_value_rom[31] = 7'd20;
        silu_value_rom[32] = 7'd18;
        silu_value_rom[33] = 7'd17;
        silu_value_rom[34] = 7'd15;
        silu_value_rom[35] = 7'd14;
        silu_value_rom[36] = 7'd13;
        silu_value_rom[37] = 7'd11;
        silu_value_rom[38] = 7'd10;
        silu_value_rom[39] = 7'd9;
        silu_value_rom[40] = 7'd9;
        silu_value_rom[41] = 7'd8;
        silu_value_rom[42] = 7'd7;
        silu_value_rom[43] = 7'd6;
        silu_value_rom[44] = 7'd6;
        silu_value_rom[45] = 7'd5;
        silu_value_rom[46] = 7'd5;
        silu_value_rom[47] = 7'd4;
        silu_value_rom[48] = 7'd4;
        silu_value_rom[49] = 7'd3;
        silu_value_rom[50] = 7'd3;
        silu_value_rom[51] = 7'd3;
        silu_value_rom[52] = 7'd2;
        silu_value_rom[53] = 7'd2;
        silu_value_rom[54] = 7'd2;
        silu_value_rom[55] = 7'd2;
        silu_value_rom[56] = 7'd2;
        silu_value_rom[57] = 7'd1;
        silu_value_rom[58] = 7'd1;
        silu_value_rom[59] = 7'd1;
        silu_value_rom[60] = 7'd1;
        silu_value_rom[61] = 7'd1;
        silu_value_rom[62] = 7'd1;
        silu_value_rom[63] = 7'd1;
        silu_delta_rom[0] = 5'sd15;
        silu_delta_rom[1] = 5'sd13;
        silu_delta_rom[2] = 5'sd11;
        silu_delta_rom[3] = 5'sd9;
        silu_delta_rom[4] = 5'sd8;
        silu_delta_rom[5] = 5'sd6;
        silu_delta_rom[6] = 5'sd4;
        silu_delta_rom[7] = 5'sd3;
        silu_delta_rom[8] = 5'sd2;
        silu_delta_rom[9] = 5'sd0;
        silu_delta_rom[10] = 5'sd0;
        silu_delta_rom[11] = -5'sd1;
        silu_delta_rom[12] = -5'sd2;
        silu_delta_rom[13] = -5'sd2;
        silu_delta_rom[14] = -5'sd2;
        silu_delta_rom[15] = -5'sd3;
        silu_delta_rom[16] = -5'sd3;
        silu_delta_rom[17] = -5'sd3;
        silu_delta_rom[18] = -5'sd3;
        silu_delta_rom[19] = -5'sd3;
        silu_delta_rom[20] = -5'sd4;
        silu_delta_rom[21] = -5'sd3;
        silu_delta_rom[22] = -5'sd3;
        silu_delta_rom[23] = -5'sd3;
        silu_delta_rom[24] = -5'sd2;
        silu_delta_rom[25] = -5'sd3;
        silu_delta_rom[26] = -5'sd2;
        silu_delta_rom[27] = -5'sd3;
        silu_delta_rom[28] = -5'sd2;
        silu_delta_rom[29] = -5'sd2;
        silu_delta_rom[30] = -5'sd2;
        silu_delta_rom[31] = -5'sd2;
        silu_delta_rom[32] = -5'sd1;
        silu_delta_rom[33] = -5'sd2;
        silu_delta_rom[34] = -5'sd1;
        silu_delta_rom[35] = -5'sd1;
        silu_delta_rom[36] = -5'sd2;
        silu_delta_rom[37] = -5'sd1;
        silu_delta_rom[38] = -5'sd1;
        silu_delta_rom[39] = 5'sd0;
        silu_delta_rom[40] = -5'sd1;
        silu_delta_rom[41] = -5'sd1;
        silu_delta_rom[42] = -5'sd1;
        silu_delta_rom[43] = 5'sd0;
        silu_delta_rom[44] = -5'sd1;
        silu_delta_rom[45] = 5'sd0;
        silu_delta_rom[46] = -5'sd1;
        silu_delta_rom[47] = 5'sd0;
        silu_delta_rom[48] = -5'sd1;
        silu_delta_rom[49] = 5'sd0;
        silu_delta_rom[50] = 5'sd0;
        silu_delta_rom[51] = -5'sd1;
        silu_delta_rom[52] = 5'sd0;
        silu_delta_rom[53] = 5'sd0;
        silu_delta_rom[54] = 5'sd0;
        silu_delta_rom[55] = 5'sd0;
        silu_delta_rom[56] = -5'sd1;
        silu_delta_rom[57] = 5'sd0;
        silu_delta_rom[58] = 5'sd0;
        silu_delta_rom[59] = 5'sd0;
        silu_delta_rom[60] = 5'sd0;
        silu_delta_rom[61] = 5'sd0;
        silu_delta_rom[62] = 5'sd0;
        silu_delta_rom[63] = -5'sd1;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_stage1 <= 1'b0;
            valid_stage2 <= 1'b0;
            valid_out <= 1'b0;
        end else begin
            valid_stage1 <= valid_in;
            valid_out <= valid_stage2;
        end
        input_stage1 <= x;
        mode_stage1 <= mode;
        y <= result_comb;
        value_stage2 <= value_comb;
        delta_stage2 <= delta_comb;
        fraction_stage2 <= fraction;
        magnitude_stage2 <= magnitude;
        negative_stage2 <= input_stage1[15];
        tail_stage2 <= tail_comb;
        valid_stage2 <= valid_stage1;
    end

    assign magnitude = input_stage1[15]
                     ? (~input_stage1 + 16'd1) : input_stage1;
    assign segment_index = magnitude[12:7];
    assign fraction = magnitude[6:3];
    assign value_comb = mode_stage1
                      ? silu_value_rom[segment_index]
                      : gelu_value_rom[segment_index[4:0]];
    assign delta_comb = mode_stage1
                      ? silu_delta_rom[segment_index]
                      : gelu_delta_rom[segment_index[4:0]];
    assign tail_comb = magnitude >= (mode_stage1 ? 16'd8192 : 16'd4096);
    assign delta_wide = {{4{delta_stage2[4]}}, delta_stage2};

    assign product = (fraction_stage2[3] ? (delta_wide <<< 3) : 9'sd0)
                   + (fraction_stage2[2] ? (delta_wide <<< 2) : 9'sd0)
                   + (fraction_stage2[1] ? (delta_wide <<< 1) : 9'sd0)
                   + (fraction_stage2[0] ? delta_wide : 9'sd0);

    assign value_aligned = {value_stage2, 4'b0000};
    assign numerator = $signed({1'b0, value_aligned})
                     + $signed({{3{product[8]}}, product});
    assign rounded = numerator + 12'sd2;
    assign correction_comb = rounded[10:2];
    assign positive_result = magnitude_stage2 - {{7{1'b0}}, correction_comb};
    assign negative_result = -{{7{1'b0}}, correction_comb};

    assign result_comb = tail_stage2
                       ? (negative_stage2 ? 16'd0 : magnitude_stage2)
                       : (negative_stage2 ? negative_result : positive_result);

endmodule
