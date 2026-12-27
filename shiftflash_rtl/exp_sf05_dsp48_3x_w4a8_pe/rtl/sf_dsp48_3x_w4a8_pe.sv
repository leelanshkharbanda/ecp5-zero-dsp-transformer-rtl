`timescale 1ns / 1ps

// AMD/Xilinx DSP48E2-Architecture 3x (W4 x A8) Packed Processing Element
// Clean portable SystemVerilog modeling exact 27x18 signed DSP multiplier packing:
//   - Inputs:  w0_i, w1_i, w2_i in [-8, +7] (signed 4-bit)
//              a_i in [-127, +127] (symmetric signed 8-bit, a_i != -128)
//   - Packing: W_pack = (sext27(w2_i) <<< 22) + (sext27(w1_i) <<< 11) + sext27(w0_i)
//              Range: [-33,570,824, +29,374,471] (fits 27-bit signed [-67108864, +67108863])
//   - Product: P = W_pack * sext18(a_i) (45-bit signed, 1 DSP48E2 on UltraScale/+)
//   - Unpack:  p0   = P[10:0]
//              rem1 = P[33:11] + P[10]
//              p1   = rem1[10:0]
//              p2   = rem1[21:11] + rem1[10]
//
// NEGATIVE CONTROL BOUNDARY (why symmetric INT8 a_i != -128 is mandatory):
//   When a_i == -128 and w0_i == -8, the true product is (-8)*(-128) = +1024,
//   which exceeds 11-bit signed max (+1023) and wraps to 11'b100_0000_0000 (-1024).
//   Because P[10] becomes 1, the borrow-correction adder also injects a spurious
//   +1 into p1. Under symmetric INT8 (a_i in [-127, +127]), every product lies
//   strictly in [-1016, +1016] subset [-1024, +1023], guaranteeing exact algebra
//   across all 255 * 16 * 16 * 16 = 1,044,480 input states.
//
// Pipelined at II = 1 (latency = 3 cycles) with 1-cycle synchronous active-low rst_n.
module sf_dsp48_3x_w4a8_pe (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_i,
    input  logic signed [3:0]  w0_i,
    input  logic signed [3:0]  w1_i,
    input  logic signed [3:0]  w2_i,
    input  logic signed [7:0]  a_i,
    output logic               valid_out,
    output logic signed [10:0] p0_o,
    output logic signed [10:0] p1_o,
    output logic signed [10:0] p2_o
);

    // -------------------------------------------------------------------------
    // Stage 1: Compact 27-bit signed weight packing + input registers
    //   Algebraically identical to (w2 <<< 22) + (w1 <<< 11) + sext27(w0),
    //   requiring only two 5-bit decrementers.
    // -------------------------------------------------------------------------
    logic signed [4:0]  w1_adj_c;
    logic signed [4:0]  w2_adj_c;
    logic signed [26:0] w_pack_c;
    logic signed [17:0] a_ext_c;

    always_comb begin
        w1_adj_c = {w1_i[3], w1_i} - {4'b0000, w0_i[3]};
        w2_adj_c = {w2_i[3], w2_i} - {4'b0000, w1_adj_c[4]};
        w_pack_c = {w2_adj_c, {7{w1_adj_c[4]}}, w1_adj_c[3:0], {7{w0_i[3]}}, w0_i};
        a_ext_c  = {{10{a_i[7]}}, a_i};
    end

    logic signed [26:0] w_pack_s1;
    logic signed [17:0] a_ext_s1;
    logic               valid_s1;

    // -------------------------------------------------------------------------
    // Stage 2: 27x18 signed multiply -> 45-bit signed product register
    // -------------------------------------------------------------------------
    logic signed [44:0] prod_s2;
    logic               valid_s2;

    always_ff @(posedge clk) begin
        w_pack_s1 <= w_pack_c;
        a_ext_s1  <= a_ext_c;
        prod_s2   <= w_pack_s1 * a_ext_s1;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_s1 <= 1'b0;
            valid_s2 <= 1'b0;
        end else begin
            valid_s1 <= valid_i;
            valid_s2 <= valid_s1;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3: Two 1-bit borrow-correction unpacker (registered output)
    // -------------------------------------------------------------------------
    sf_dsp48_3x_unpack #(
        .REG_INPUT(1'b0)
    ) u_unpack (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_i   (valid_s2),
        .prod_i    (prod_s2[33:0]),
        .valid_out (valid_out),
        .p0_o      (p0_o),
        .p1_o      (p1_o),
        .p2_o      (p2_o)
    );

`ifdef FORMAL
    // -------------------------------------------------------------------------
    // Formal Verification: Unbounded k-Induction Proof (mode prove)
    // Under symmetric INT8 activation assumption (a_i != -8'sd128), proves:
    //   1. w_pack_c == (sext27(w2_i) <<< 22) + (sext27(w1_i) <<< 11) + sext27(w0_i)
    //   2. p0_o == w0_d * a_d, p1_o == w1_d * a_d, p2_o == w2_d * a_d
    //      simultaneously for ALL 1,044,480 input states!
    //   3. 1-cycle synchronous rst_n clears valid_s1, valid_s2, valid_out, p*_o
    //      with zero phantom valid outputs.
    // -------------------------------------------------------------------------
    always_comb begin
        // Symmetric INT8 range [-127, +127]; removing this assumption immediately
        // yields the exact SMT counterexample a_i == -128, w0_i == -8 (p0=+1024).
        assume (a_i != -8'sd128);
    end

    logic [3:0]         f_past_cnt;
    logic [2:0]         f_rst_hist;
    logic [2:0]         f_vin_hist;

    logic signed [3:0]  f_w0_d1, f_w0_d2, f_w0_d3;
    logic signed [3:0]  f_w1_d1, f_w1_d2, f_w1_d3;
    logic signed [3:0]  f_w2_d1, f_w2_d2, f_w2_d3;
    logic signed [7:0]  f_a_d1,  f_a_d2,  f_a_d3;

    logic signed [26:0] f_w_pack_ref_c;
    logic signed [26:0] f_w_pack_d1_ref;
    logic signed [26:0] f_w_pack_d2_ref;
    logic signed [17:0] f_a_d1_ext;
    logic signed [17:0] f_a_d2_ext;
    logic signed [44:0] f_prod_d2_ref;
    logic signed [10:0] f_p0_d3_ref;
    logic signed [10:0] f_p1_d3_ref;
    logic signed [10:0] f_p2_d3_ref;

    always_comb begin
        f_w_pack_ref_c  = ($signed({{23{w2_i[3]}}, w2_i}) <<< 22)
                        + ($signed({{23{w1_i[3]}}, w1_i}) <<< 11)
                        +  $signed({{23{w0_i[3]}}, w0_i});
        f_w_pack_d1_ref = ($signed({{23{f_w2_d1[3]}}, f_w2_d1}) <<< 22)
                        + ($signed({{23{f_w1_d1[3]}}, f_w1_d1}) <<< 11)
                        +  $signed({{23{f_w0_d1[3]}}, f_w0_d1});
        f_w_pack_d2_ref = ($signed({{23{f_w2_d2[3]}}, f_w2_d2}) <<< 22)
                        + ($signed({{23{f_w1_d2[3]}}, f_w1_d2}) <<< 11)
                        +  $signed({{23{f_w0_d2[3]}}, f_w0_d2});

        f_a_d1_ext      = $signed({{10{f_a_d1[7]}}, f_a_d1});
        f_a_d2_ext      = $signed({{10{f_a_d2[7]}}, f_a_d2});
        f_prod_d2_ref   = f_w_pack_d2_ref * f_a_d2_ext;

        f_p0_d3_ref     = $signed({{7{f_w0_d3[3]}}, f_w0_d3}) * $signed({{3{f_a_d3[7]}}, f_a_d3});
        f_p1_d3_ref     = $signed({{7{f_w1_d3[3]}}, f_w1_d3}) * $signed({{3{f_a_d3[7]}}, f_a_d3});
        f_p2_d3_ref     = $signed({{7{f_w2_d3[3]}}, f_w2_d3}) * $signed({{3{f_a_d3[7]}}, f_a_d3});
    end

    initial begin
        f_past_cnt = 4'd0;
        f_rst_hist = 3'b000;
        f_vin_hist = 3'b000;
        f_w0_d1 = 4'sd0; f_w0_d2 = 4'sd0; f_w0_d3 = 4'sd0;
        f_w1_d1 = 4'sd0; f_w1_d2 = 4'sd0; f_w1_d3 = 4'sd0;
        f_w2_d1 = 4'sd0; f_w2_d2 = 4'sd0; f_w2_d3 = 4'sd0;
        f_a_d1  = 8'sd0; f_a_d2  = 8'sd0; f_a_d3  = 8'sd0;
        valid_s1 = 1'b0;
        valid_s2 = 1'b0;
        w_pack_s1 = 27'sd0;
        a_ext_s1  = 18'sd0;
        prod_s2   = 45'sd0;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 4'd10)
            f_past_cnt <= f_past_cnt + 4'd1;

        f_rst_hist <= {f_rst_hist[1:0], rst_n};
        f_vin_hist <= {f_vin_hist[1:0], valid_i};

        f_w0_d1 <= w0_i; f_w0_d2 <= f_w0_d1; f_w0_d3 <= f_w0_d2;
        f_w1_d1 <= w1_i; f_w1_d2 <= f_w1_d1; f_w1_d3 <= f_w1_d2;
        f_w2_d1 <= w2_i; f_w2_d2 <= f_w2_d1; f_w2_d3 <= f_w2_d2;
        f_a_d1  <= a_i;  f_a_d2  <= f_a_d1;  f_a_d3  <= f_a_d2;
    end

    always_comb begin
        assert (w_pack_c == f_w_pack_ref_c);
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt >= 4'd1) begin
            assert (f_a_d1 != -8'sd128);
            assert (w_pack_s1 == f_w_pack_d1_ref);
            assert (a_ext_s1  == f_a_d1_ext);

            if (!f_rst_hist[0]) begin
                assert (valid_s1  == 1'b0);
                assert (valid_s2  == 1'b0);
                assert (valid_out == 1'b0);
                assert (p0_o == 11'sd0 && p1_o == 11'sd0 && p2_o == 11'sd0);
            end else begin
                assert (valid_s1  == f_vin_hist[0]);
                assert (valid_s2  == $past(valid_s1));
                assert (valid_out == $past(valid_s2));
            end
        end

        if (f_past_cnt >= 4'd2) begin
            assert (f_a_d2 != -8'sd128);
            assert (prod_s2 == f_prod_d2_ref);
            if (!f_rst_hist[1]) begin
                assert (valid_s2  == 1'b0);
                assert (valid_out == 1'b0);
            end
        end

        // UNBOUNDED ALGEBRAIC EQUIVALENCE ACROSS ALL 1,044,480 SYMMETRIC STATES
        if (f_past_cnt >= 4'd3 && f_rst_hist[0]) begin
            assert (f_a_d3 != -8'sd128);
            assert (p0_o == f_p0_d3_ref);
            assert (p1_o == f_p1_d3_ref);
            assert (p2_o == f_p2_d3_ref);
        end

        if (f_past_cnt >= 4'd3 && (&f_rst_hist)) begin
            assert (valid_out == f_vin_hist[2]);
        end

        if (f_past_cnt >= 4'd3 && !f_rst_hist[2]) begin
            assert (valid_out == 1'b0);
        end
    end
`endif

endmodule
