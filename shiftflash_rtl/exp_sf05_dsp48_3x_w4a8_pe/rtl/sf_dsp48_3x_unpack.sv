`timescale 1ns / 1ps

// Exact 3x (W4 x A8) Two-Adder 1-Bit Borrow-Correction Unpacker
// Unpacks three exact 11-bit signed products (p0, p1, p2 in [-1016, +1016])
// from the low 34 bits of a 27x18 packed product P = W_pack * a (a in [-127, 127]):
//   p0   = P[10:0]
//   rem1 = P[33:11] + P[10]
//   p1   = rem1[10:0]
//   p2   = rem1[21:11] + rem1[10]
//
// Parameter REG_INPUT:
//   - 1'b1 (default): includes input pipeline register (latency = 2 cycles) for
//     standalone FF-to-FF timing characterization on FPGA.
//   - 1'b0: omits input register (latency = 1 cycle) when driven directly by an
//     already-registered DSP product (prod_s2) inside sf_dsp48_3x_w4a8_pe.
module sf_dsp48_3x_unpack #(
    parameter bit REG_INPUT = 1'b1
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_i,
    input  logic signed [33:0] prod_i,
    output logic               valid_out,
    output logic signed [10:0] p0_o,
    output logic signed [10:0] p1_o,
    output logic signed [10:0] p2_o
);

    logic signed [33:0] prod_use;
    logic               valid_use;

    generate
        if (REG_INPUT) begin : gen_in_reg
            logic signed [33:0] prod_s1;
            logic               valid_s1;

            always_ff @(posedge clk) begin
                prod_s1 <= prod_i;
            end

            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    valid_s1 <= 1'b0;
                end else begin
                    valid_s1 <= valid_i;
                end
            end

            assign prod_use  = prod_s1;
            assign valid_use = valid_s1;
        end else begin : gen_no_in_reg
            assign prod_use  = prod_i;
            assign valid_use = valid_i;
        end
    endgenerate

    // Exact two 1-bit borrow-correction adders
    logic signed [10:0] p0_c;
    logic signed [22:0] rem1_c;
    logic signed [10:0] p1_c;
    logic signed [10:0] p2_c;

    always_comb begin
        p0_c   = $signed(prod_use[10:0]);
        rem1_c = $signed(prod_use[33:11]) + $signed({22'b0, prod_use[10]});
        p1_c   = $signed(rem1_c[10:0]);
        p2_c   = $signed(rem1_c[21:11]) + $signed({10'b0, rem1_c[10]});
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            p0_o      <= 11'sd0;
            p1_o      <= 11'sd0;
            p2_o      <= 11'sd0;
        end else begin
            valid_out <= valid_use;
            p0_o      <= p0_c;
            p1_o      <= p1_c;
            p2_o      <= p2_c;
        end
    end

`ifdef FORMAL_UNPACK_TOP
    // Standalone formal proof of 1-cycle synchronous rst_n, latency = 2, and
    // exact algebraic unpacking for any valid packed product of (p2, p1, p0) in [-1016, +1016].
    (* anyseq *) logic signed [10:0] f_exp_p0;
    (* anyseq *) logic signed [10:0] f_exp_p1;
    (* anyseq *) logic signed [10:0] f_exp_p2;

    logic [2:0]         f_past_cnt;
    logic [1:0]         f_rst_hist;
    logic [1:0]         f_vin_hist;
    logic signed [10:0] f_p0_d1, f_p0_d2;
    logic signed [10:0] f_p1_d1, f_p1_d2;
    logic signed [10:0] f_p2_d1, f_p2_d2;
    logic signed [33:0] f_packed_in;
    logic signed [33:0] f_packed_d1;

    always_comb begin
        f_packed_in = ($signed({{23{f_exp_p2[10]}}, f_exp_p2}) <<< 22)
                    + ($signed({{23{f_exp_p1[10]}}, f_exp_p1}) <<< 11)
                    +  $signed({{23{f_exp_p0[10]}}, f_exp_p0});
        f_packed_d1 = ($signed({{23{f_p2_d1[10]}}, f_p2_d1}) <<< 22)
                    + ($signed({{23{f_p1_d1[10]}}, f_p1_d1}) <<< 11)
                    +  $signed({{23{f_p0_d1[10]}}, f_p0_d1});
    end

    always_comb begin
        assume (f_exp_p0 >= -11'sd1016 && f_exp_p0 <= 11'sd1016);
        assume (f_exp_p1 >= -11'sd1016 && f_exp_p1 <= 11'sd1016);
        assume (f_exp_p2 >= -11'sd1016 && f_exp_p2 <= 11'sd1016);
        assume (prod_i == f_packed_in);
    end

    initial begin
        f_past_cnt = 3'd0;
        f_rst_hist = 2'b00;
        f_vin_hist = 2'b00;
        f_p0_d1 = 11'sd0; f_p0_d2 = 11'sd0;
        f_p1_d1 = 11'sd0; f_p1_d2 = 11'sd0;
        f_p2_d1 = 11'sd0; f_p2_d2 = 11'sd0;
        valid_out = 1'b0;
        p0_o = 11'sd0; p1_o = 11'sd0; p2_o = 11'sd0;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 3'd6)
            f_past_cnt <= f_past_cnt + 3'd1;
        f_rst_hist <= {f_rst_hist[0], rst_n};
        f_vin_hist <= {f_vin_hist[0], valid_i};

        f_p0_d1 <= f_exp_p0; f_p0_d2 <= f_p0_d1;
        f_p1_d1 <= f_exp_p1; f_p1_d2 <= f_p1_d1;
        f_p2_d1 <= f_exp_p2; f_p2_d2 <= f_p2_d1;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt >= 3'd1) begin
            assert (f_p0_d1 >= -11'sd1016 && f_p0_d1 <= 11'sd1016);
            assert (f_p1_d1 >= -11'sd1016 && f_p1_d1 <= 11'sd1016);
            assert (f_p2_d1 >= -11'sd1016 && f_p2_d1 <= 11'sd1016);
            assert (prod_use == f_packed_d1);

            if (!f_rst_hist[0]) begin
                assert (valid_use == 1'b0);
                assert (valid_out == 1'b0);
                assert (p0_o == 11'sd0 && p1_o == 11'sd0 && p2_o == 11'sd0);
            end else begin
                assert (valid_use == f_vin_hist[0]);
                assert (valid_out == $past(valid_use));
            end
        end

        if (f_past_cnt >= 3'd2 && f_rst_hist[0]) begin
            assert (p0_o == f_p0_d2);
            assert (p1_o == f_p1_d2);
            assert (p2_o == f_p2_d2);
        end

        if (f_past_cnt >= 3'd2 && (&f_rst_hist)) begin
            assert (valid_out == f_vin_hist[1]);
        end

        if (f_past_cnt >= 3'd2 && !f_rst_hist[1]) begin
            assert (valid_out == 1'b0);
        end
    end
`endif

endmodule
