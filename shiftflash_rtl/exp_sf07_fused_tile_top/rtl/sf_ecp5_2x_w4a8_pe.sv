`timescale 1ns / 1ps

// Lattice ECP5 2x (W4 x A8) Packed MULT18X18D Processing Element
// Packs two signed 4-bit weights (w0_i, w1_i in [-8, 7]) with a shared signed
// 8-bit activation (a_i in [-128, 127]) into a single 18x18 signed DSP multiply:
//   W_pack = (sext18(w1_i) <<< 12) + sext18(w0_i)   in [-32776, +28679]
//   P      = W_pack * sext18(a_i)                   in [-4162552, +4195328]
// Exact 12-bit signed product unpacking with 1-bit borrow correction:
//   p0 = P[11:0]                                    in [-1016, +1024]
//   p1 = P[23:12] + P[11]                           in [-1016, +1024]
// Pipelined at II = 1 (latency = 3 cycles) with 1-cycle synchronous active-low rst_n
// and dual 20-bit signed accumulators (acc0_o, acc1_o).
module sf_ecp5_2x_w4a8_pe (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_i,
    input  logic               acc_clear_i,
    input  logic signed [3:0]  w0_i,
    input  logic signed [3:0]  w1_i,
    input  logic signed [7:0]  a_i,
    output logic               valid_out,
    output logic signed [11:0] p0_o,
    output logic signed [11:0] p1_o,
    output logic signed [19:0] acc0_o,
    output logic signed [19:0] acc1_o
`ifdef FORMAL
    , output logic             f_pe_empty_o
`endif
);

    // -------------------------------------------------------------------------
    // Stage 1: Compact 18-bit signed weight packing + input registers
    //   Algebraically identical to (sext18(w1_i) <<< 12) + sext18(w0_i),
    //   requiring only a 5-bit decrementer for w1_i - w0_i[3].
    // -------------------------------------------------------------------------
    logic signed [4:0]  w1_adj_c;
    logic signed [17:0] w_pack_c;
    logic signed [17:0] a_ext_c;

    always_comb begin
        w1_adj_c = {w1_i[3], w1_i} - {4'b0000, w0_i[3]};
        w_pack_c = {w1_adj_c[4], w1_adj_c, {8{w0_i[3]}}, w0_i};
        a_ext_c  = {{10{a_i[7]}}, a_i};
    end

    logic signed [17:0] w_pack_s1;
    logic signed [17:0] a_ext_s1;
    logic               valid_s1;
    logic               acc_clear_s1;

    // -------------------------------------------------------------------------
    // Stage 2: Single 18x18 signed multiply -> maps to 1 MULT18X18D on ECP5
    // -------------------------------------------------------------------------
    logic signed [35:0] prod_s2;
    logic               valid_s2;
    logic               acc_clear_s2;

    // -------------------------------------------------------------------------
    // Stage 3: Exact 1-bit borrow-correction unpack + parallel 20-bit MAC
    // -------------------------------------------------------------------------
    logic signed [11:0] p0_c;
    logic signed [11:0] p1_c;
    logic signed [19:0] acc0_base_c;
    logic signed [19:0] acc1_base_c;
    logic signed [19:0] acc0_next_c;
    logic signed [19:0] acc1_next_c;

    always_comb begin
        p0_c        = $signed(prod_s2[11:0]);
        p1_c        = $signed(prod_s2[23:12]) + $signed({11'b0, prod_s2[11]});

        // Since p1 in [-1016, +1024], prod_s2[23:12] in [-1017, +1024] never
        // overflows 12-bit signed, so sext20(p1_c) == sext20(prod_s2[23:12]) + prod_s2[11].
        // Running the borrow-fix in parallel with the 20-bit accumulator avoids
        // cascading two carry chains in Stage 3.
        acc0_base_c = acc_clear_s2 ? 20'sd0 : acc0_o;
        acc1_base_c = acc_clear_s2 ? 20'sd0 : acc1_o;
        acc0_next_c = acc0_base_c + {{8{prod_s2[11]}}, prod_s2[11:0]};
        acc1_next_c = acc1_base_c + {{8{prod_s2[23]}}, prod_s2[23:12]} + {19'b0, prod_s2[11]};
    end

    // Datapath pipeline registers (clean MULT18X18D inference & absorption)
    always_ff @(posedge clk) begin
        w_pack_s1 <= w_pack_c;
        a_ext_s1  <= a_ext_c;
        prod_s2   <= w_pack_s1 * a_ext_s1;
    end

    // Control + output registers with mandatory 1-cycle synchronous rst_n
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_s1     <= 1'b0;
            acc_clear_s1 <= 1'b0;
            valid_s2     <= 1'b0;
            acc_clear_s2 <= 1'b0;
            valid_out    <= 1'b0;
            p0_o         <= 12'sd0;
            p1_o         <= 12'sd0;
            acc0_o       <= 20'sd0;
            acc1_o       <= 20'sd0;
        end else begin
            valid_s1     <= valid_i;
            acc_clear_s1 <= acc_clear_i;
            valid_s2     <= valid_s1;
            acc_clear_s2 <= acc_clear_s1;
            valid_out    <= valid_s2;
            p0_o         <= p0_c;
            p1_o         <= p1_c;

            if (valid_s2) begin
                acc0_o <= acc0_next_c;
                acc1_o <= acc1_next_c;
            end else if (acc_clear_s2) begin
                acc0_o <= 20'sd0;
                acc1_o <= 20'sd0;
            end
        end
    end

`ifdef FORMAL
    assign f_pe_empty_o = (!valid_s1) && (!valid_s2) && (!valid_out) &&
                          (!acc_clear_s1) && (!acc_clear_s2) &&
                          (acc0_o == 20'sd0) && (acc1_o == 20'sd0);

`ifndef FORMAL_PE_STANDALONE
    initial begin
        valid_s1     = 1'b0;
        acc_clear_s1 = 1'b0;
        valid_s2     = 1'b0;
        acc_clear_s2 = 1'b0;
        valid_out    = 1'b0;
        p0_o         = 12'sd0;
        p1_o         = 12'sd0;
        acc0_o       = 20'sd0;
        acc1_o       = 20'sd0;
    end
`else
    // -------------------------------------------------------------------------
    // Formal Verification: Unbounded k-Induction Proof of:
    //   1. Exact algebraic equivalence for ALL 65,536 signed (w0, w1, a) states:
    //        p0_o == w0_delayed * a_delayed
    //        p1_o == w1_delayed * a_delayed
    //   2. Exact 20-bit accumulator tracking against independent golden model.
    //   3. 1-cycle synchronous rst_n clearing of valid_out, all valid_s*, acc*.
    //   4. Exact 3-cycle pipeline latency with zero phantom valid outputs.
    // -------------------------------------------------------------------------
    logic [3:0]         f_past_cnt;
    logic [2:0]         f_rst_hist;
    logic [2:0]         f_vin_hist;
    logic [2:0]         f_clr_hist;

    logic signed [3:0]  f_w0_d1, f_w0_d2, f_w0_d3;
    logic signed [3:0]  f_w1_d1, f_w1_d2, f_w1_d3;
    logic signed [7:0]  f_a_d1,  f_a_d2,  f_a_d3;
    logic signed [19:0] f_acc0,  f_acc1;

    logic signed [17:0] f_w_pack_ref_c;
    logic signed [17:0] f_w_pack_d1_ref;
    logic signed [17:0] f_w_pack_d2_ref;
    logic signed [17:0] f_a_d1_ext;
    logic signed [17:0] f_a_d2_ext;
    logic signed [35:0] f_prod_d2_ref;
    logic signed [11:0] f_p0_d2_ref, f_p1_d2_ref;
    logic signed [11:0] f_p0_d3_ref, f_p1_d3_ref;

    always_comb begin
        f_w_pack_ref_c  = ($signed({{14{w1_i[3]}}, w1_i}) <<< 12) + $signed({{14{w0_i[3]}}, w0_i});
        f_w_pack_d1_ref = ($signed({{14{f_w1_d1[3]}}, f_w1_d1}) <<< 12) + $signed({{14{f_w0_d1[3]}}, f_w0_d1});
        f_w_pack_d2_ref = ($signed({{14{f_w1_d2[3]}}, f_w1_d2}) <<< 12) + $signed({{14{f_w0_d2[3]}}, f_w0_d2});

        f_a_d1_ext      = $signed({{10{f_a_d1[7]}}, f_a_d1});
        f_a_d2_ext      = $signed({{10{f_a_d2[7]}}, f_a_d2});
        f_prod_d2_ref   = f_w_pack_d2_ref * f_a_d2_ext;

        f_p0_d2_ref     = $signed({{8{f_w0_d2[3]}}, f_w0_d2}) * $signed({{4{f_a_d2[7]}}, f_a_d2});
        f_p1_d2_ref     = $signed({{8{f_w1_d2[3]}}, f_w1_d2}) * $signed({{4{f_a_d2[7]}}, f_a_d2});
        f_p0_d3_ref     = $signed({{8{f_w0_d3[3]}}, f_w0_d3}) * $signed({{4{f_a_d3[7]}}, f_a_d3});
        f_p1_d3_ref     = $signed({{8{f_w1_d3[3]}}, f_w1_d3}) * $signed({{4{f_a_d3[7]}}, f_a_d3});
    end

    initial begin
        f_past_cnt   = 4'd0;
        f_rst_hist   = 3'b000;
        f_vin_hist   = 3'b000;
        f_clr_hist   = 3'b000;
        f_w0_d1      = 4'sd0; f_w0_d2 = 4'sd0; f_w0_d3 = 4'sd0;
        f_w1_d1      = 4'sd0; f_w1_d2 = 4'sd0; f_w1_d3 = 4'sd0;
        f_a_d1       = 8'sd0; f_a_d2  = 8'sd0; f_a_d3  = 8'sd0;
        f_acc0       = 20'sd0;
        f_acc1       = 20'sd0;
        valid_s1     = 1'b0;
        acc_clear_s1 = 1'b0;
        valid_s2     = 1'b0;
        acc_clear_s2 = 1'b0;
        valid_out    = 1'b0;
        p0_o         = 12'sd0;
        p1_o         = 12'sd0;
        acc0_o       = 20'sd0;
        acc1_o       = 20'sd0;
        w_pack_s1    = 18'sd0;
        a_ext_s1     = 18'sd0;
        prod_s2      = 36'sd0;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 4'd10)
            f_past_cnt <= f_past_cnt + 4'd1;

        f_rst_hist <= {f_rst_hist[1:0], rst_n};
        f_vin_hist <= {f_vin_hist[1:0], valid_i};
        f_clr_hist <= {f_clr_hist[1:0], acc_clear_i};

        f_w0_d1 <= w0_i;    f_w0_d2 <= f_w0_d1; f_w0_d3 <= f_w0_d2;
        f_w1_d1 <= w1_i;    f_w1_d2 <= f_w1_d1; f_w1_d3 <= f_w1_d2;
        f_a_d1  <= a_i;     f_a_d2  <= f_a_d1;  f_a_d3  <= f_a_d2;

        if (!rst_n) begin
            f_acc0 <= 20'sd0;
            f_acc1 <= 20'sd0;
        end else if (valid_s2) begin
            f_acc0 <= (acc_clear_s2 ? 20'sd0 : f_acc0) + $signed({{8{f_p0_d2_ref[11]}}, f_p0_d2_ref});
            f_acc1 <= (acc_clear_s2 ? 20'sd0 : f_acc1) + $signed({{8{f_p1_d2_ref[11]}}, f_p1_d2_ref});
        end else if (acc_clear_s2) begin
            f_acc0 <= 20'sd0;
            f_acc1 <= 20'sd0;
        end
    end

    // Combinational packer equivalence (holds unconditionally every cycle)
    always_comb begin
        assert (w_pack_c == f_w_pack_ref_c);
    end

    // Inductive pipeline invariants & end-to-end equivalence assertions
    always_ff @(posedge clk) begin
        // Startup validity invariants (needed for k-induction base/step alignment)
        if (f_past_cnt == 4'd0) begin
            assert (!valid_s1 && !valid_s2 && !valid_out);
            assert (!acc_clear_s1 && !acc_clear_s2);
            assert (acc0_o == 20'sd0 && acc1_o == 20'sd0);
        end
        if (f_past_cnt == 4'd1) begin
            assert (!valid_s2 && !valid_out);
            assert (!acc_clear_s2);
        end
        if (f_past_cnt == 4'd2) begin
            assert (!valid_out);
        end

        // Stage 1 inductive invariant
        if (f_past_cnt >= 4'd1) begin
            assert (w_pack_s1 == f_w_pack_d1_ref);
            assert (a_ext_s1  == f_a_d1_ext);

            // 1-cycle synchronous reset safety
            if (!f_rst_hist[0]) begin
                assert (valid_s1     == 1'b0);
                assert (acc_clear_s1 == 1'b0);
                assert (valid_s2     == 1'b0);
                assert (acc_clear_s2 == 1'b0);
                assert (valid_out    == 1'b0);
                assert (p0_o         == 12'sd0);
                assert (p1_o         == 12'sd0);
                assert (acc0_o       == 20'sd0);
                assert (acc1_o       == 20'sd0);
            end else begin
                assert (valid_s1     == f_vin_hist[0]);
                assert (acc_clear_s1 == f_clr_hist[0]);
                assert (valid_s2     == $past(valid_s1));
                assert (acc_clear_s2 == $past(acc_clear_s1));
                assert (valid_out    == $past(valid_s2));
            end
        end

        // Stage 2 inductive invariant (exact 18x18 packed product)
        if (f_past_cnt >= 4'd2) begin
            assert (prod_s2 == f_prod_d2_ref);
            if (!f_rst_hist[1]) begin
                assert (valid_s2  == 1'b0);
                assert (valid_out == 1'b0);
            end
        end

        // Stage 3: UNBOUNDED ALGEBRAIC EQUIVALENCE OF UNPACKED PRODUCTS
        // Proved for ALL 65,536 signed combinations of (w0, w1, a) simultaneously!
        if (f_past_cnt >= 4'd3 && f_rst_hist[0]) begin
            assert (p0_o == f_p0_d3_ref);
            assert (p1_o == f_p1_d3_ref);
        end

        // Exact 3-cycle end-to-end valid latency when reset is inactive
        if (f_past_cnt >= 4'd3 && (&f_rst_hist)) begin
            assert (valid_out == f_vin_hist[2]);
        end

        // Zero phantom valid_out 2 or 3 cycles after any 1-cycle reset
        if (f_past_cnt >= 4'd3 && !f_rst_hist[2]) begin
            assert (valid_out == 1'b0);
        end

        // Accumulator exact equivalence invariant (holds every cycle!)
        assert (acc0_o == f_acc0);
        assert (acc1_o == f_acc1);
    end
`endif
`endif

endmodule
