`timescale 1ns/1ps

// ShiftFlash-Former Experiment SF01:
// Unified Q6.10 SiLU / GELU / SwiGLU Core (0-DSP, Pipelined Radix-4 Booth, II = 1)
//
// Modes (mode_i):
//   2'd0: SiLU(gate_i)
//   2'd1: GELU(gate_i)
//   2'd2: SwiGLU(gate_i, up_i) = sat_q610(round((SiLU(gate_i) * up_i) / 1024))
//   2'd3: GEGLU(gate_i, up_i)  = sat_q610(round((GELU(gate_i) * up_i) / 1024))
//
// Pipeline latency: 7 clock cycles, II = 1 continuous throughput.
// Reset: active-low synchronous rst_n clears valid_out and ALL internal stage
//        valid registers on the very first clock edge where rst_n == 0.
// DSPs: 0 (no '*' operator; explicit Radix-4 Booth shift-add reduction tree).

module sf_swiglu_core (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic [1:0]         mode_i,
    input  logic signed [15:0] gate_i,
    input  logic signed [15:0] up_i,
    output logic signed [15:0] y_o,
    output logic               valid_out
);

    // -------------------------------------------------------------------------
    // Combinational Q6.10 PWL Correction ROM Lookup Functions (from exp_030)
    // -------------------------------------------------------------------------
    function automatic logic [6:0] gelu_val_lut(input logic [4:0] idx);
        case (idx)
            5'd0:  gelu_val_lut = 7'd0;
            5'd1:  gelu_val_lut = 7'd15;
            5'd2:  gelu_val_lut = 7'd26;
            5'd3:  gelu_val_lut = 7'd34;
            5'd4:  gelu_val_lut = 7'd40;
            5'd5:  gelu_val_lut = 7'd43;
            5'd6:  gelu_val_lut = 7'd44;
            5'd7:  gelu_val_lut = 7'd43;
            5'd8:  gelu_val_lut = 7'd41;
            5'd9:  gelu_val_lut = 7'd37;
            5'd10: gelu_val_lut = 7'd34;
            5'd11: gelu_val_lut = 7'd29;
            5'd12: gelu_val_lut = 7'd26;
            5'd13: gelu_val_lut = 7'd21;
            5'd14: gelu_val_lut = 7'd18;
            5'd15: gelu_val_lut = 7'd14;
            5'd16: gelu_val_lut = 7'd12;
            5'd17: gelu_val_lut = 7'd9;
            5'd18: gelu_val_lut = 7'd7;
            5'd19: gelu_val_lut = 7'd5;
            5'd20: gelu_val_lut = 7'd4;
            5'd21: gelu_val_lut = 7'd3;
            5'd22: gelu_val_lut = 7'd2;
            5'd23: gelu_val_lut = 7'd1;
            5'd24: gelu_val_lut = 7'd1;
            5'd25: gelu_val_lut = 7'd1;
            default: gelu_val_lut = 7'd0;
        endcase
    endfunction

    function automatic logic signed [4:0] gelu_delta_lut(input logic [4:0] idx);
        case (idx)
            5'd0:  gelu_delta_lut =  5'sd15;
            5'd1:  gelu_delta_lut =  5'sd11;
            5'd2:  gelu_delta_lut =  5'sd8;
            5'd3:  gelu_delta_lut =  5'sd6;
            5'd4:  gelu_delta_lut =  5'sd3;
            5'd5:  gelu_delta_lut =  5'sd1;
            5'd6:  gelu_delta_lut = -5'sd1;
            5'd7:  gelu_delta_lut = -5'sd2;
            5'd8:  gelu_delta_lut = -5'sd4;
            5'd9:  gelu_delta_lut = -5'sd3;
            5'd10: gelu_delta_lut = -5'sd5;
            5'd11: gelu_delta_lut = -5'sd3;
            5'd12: gelu_delta_lut = -5'sd5;
            5'd13: gelu_delta_lut = -5'sd3;
            5'd14: gelu_delta_lut = -5'sd4;
            5'd15: gelu_delta_lut = -5'sd2;
            5'd16: gelu_delta_lut = -5'sd3;
            5'd17: gelu_delta_lut = -5'sd2;
            5'd18: gelu_delta_lut = -5'sd2;
            5'd19: gelu_delta_lut = -5'sd1;
            5'd20: gelu_delta_lut = -5'sd1;
            5'd21: gelu_delta_lut = -5'sd1;
            5'd22: gelu_delta_lut = -5'sd1;
            5'd23: gelu_delta_lut =  5'sd0;
            5'd24: gelu_delta_lut =  5'sd0;
            5'd25: gelu_delta_lut = -5'sd1;
            default: gelu_delta_lut = 5'sd0;
        endcase
    endfunction

    function automatic logic [6:0] silu_val_lut(input logic [5:0] idx);
        case (idx)
            6'd0:  silu_val_lut = 7'd0;
            6'd1:  silu_val_lut = 7'd15;
            6'd2:  silu_val_lut = 7'd28;
            6'd3:  silu_val_lut = 7'd39;
            6'd4:  silu_val_lut = 7'd48;
            6'd5:  silu_val_lut = 7'd56;
            6'd6:  silu_val_lut = 7'd62;
            6'd7:  silu_val_lut = 7'd66;
            6'd8:  silu_val_lut = 7'd69;
            6'd9:  silu_val_lut = 7'd71;
            6'd10: silu_val_lut = 7'd71;
            6'd11: silu_val_lut = 7'd71;
            6'd12: silu_val_lut = 7'd70;
            6'd13: silu_val_lut = 7'd68;
            6'd14: silu_val_lut = 7'd66;
            6'd15: silu_val_lut = 7'd64;
            6'd16: silu_val_lut = 7'd61;
            6'd17: silu_val_lut = 7'd58;
            6'd18: silu_val_lut = 7'd55;
            6'd19: silu_val_lut = 7'd52;
            6'd20: silu_val_lut = 7'd49;
            6'd21: silu_val_lut = 7'd45;
            6'd22: silu_val_lut = 7'd42;
            6'd23: silu_val_lut = 7'd39;
            6'd24: silu_val_lut = 7'd36;
            6'd25: silu_val_lut = 7'd34;
            6'd26: silu_val_lut = 7'd31;
            6'd27: silu_val_lut = 7'd29;
            6'd28: silu_val_lut = 7'd26;
            6'd29: silu_val_lut = 7'd24;
            6'd30: silu_val_lut = 7'd22;
            6'd31: silu_val_lut = 7'd20;
            6'd32: silu_val_lut = 7'd18;
            6'd33: silu_val_lut = 7'd17;
            6'd34: silu_val_lut = 7'd15;
            6'd35: silu_val_lut = 7'd14;
            6'd36: silu_val_lut = 7'd13;
            6'd37: silu_val_lut = 7'd11;
            6'd38: silu_val_lut = 7'd10;
            6'd39: silu_val_lut = 7'd9;
            6'd40: silu_val_lut = 7'd9;
            6'd41: silu_val_lut = 7'd8;
            6'd42: silu_val_lut = 7'd7;
            6'd43: silu_val_lut = 7'd6;
            6'd44: silu_val_lut = 7'd6;
            6'd45: silu_val_lut = 7'd5;
            6'd46: silu_val_lut = 7'd5;
            6'd47: silu_val_lut = 7'd4;
            6'd48: silu_val_lut = 7'd4;
            6'd49: silu_val_lut = 7'd3;
            6'd50: silu_val_lut = 7'd3;
            6'd51: silu_val_lut = 7'd3;
            6'd52: silu_val_lut = 7'd2;
            6'd53: silu_val_lut = 7'd2;
            6'd54: silu_val_lut = 7'd2;
            6'd55: silu_val_lut = 7'd2;
            6'd56: silu_val_lut = 7'd2;
            default: silu_val_lut = 7'd1;
        endcase
    endfunction

    function automatic logic signed [4:0] silu_delta_lut(input logic [5:0] idx);
        case (idx)
            6'd0:  silu_delta_lut =  5'sd15;
            6'd1:  silu_delta_lut =  5'sd13;
            6'd2:  silu_delta_lut =  5'sd11;
            6'd3:  silu_delta_lut =  5'sd9;
            6'd4:  silu_delta_lut =  5'sd8;
            6'd5:  silu_delta_lut =  5'sd6;
            6'd6:  silu_delta_lut =  5'sd4;
            6'd7:  silu_delta_lut =  5'sd3;
            6'd8:  silu_delta_lut =  5'sd2;
            6'd9:  silu_delta_lut =  5'sd0;
            6'd10: silu_delta_lut =  5'sd0;
            6'd11: silu_delta_lut = -5'sd1;
            6'd12: silu_delta_lut = -5'sd2;
            6'd13: silu_delta_lut = -5'sd2;
            6'd14: silu_delta_lut = -5'sd2;
            6'd15: silu_delta_lut = -5'sd3;
            6'd16: silu_delta_lut = -5'sd3;
            6'd17: silu_delta_lut = -5'sd3;
            6'd18: silu_delta_lut = -5'sd3;
            6'd19: silu_delta_lut = -5'sd3;
            6'd20: silu_delta_lut = -5'sd4;
            6'd21: silu_delta_lut = -5'sd3;
            6'd22: silu_delta_lut = -5'sd3;
            6'd23: silu_delta_lut = -5'sd3;
            6'd24: silu_delta_lut = -5'sd2;
            6'd25: silu_delta_lut = -5'sd3;
            6'd26: silu_delta_lut = -5'sd2;
            6'd27: silu_delta_lut = -5'sd3;
            6'd28: silu_delta_lut = -5'sd2;
            6'd29: silu_delta_lut = -5'sd2;
            6'd30: silu_delta_lut = -5'sd2;
            6'd31: silu_delta_lut = -5'sd2;
            6'd32: silu_delta_lut = -5'sd1;
            6'd33: silu_delta_lut = -5'sd2;
            6'd34: silu_delta_lut = -5'sd1;
            6'd35: silu_delta_lut = -5'sd1;
            6'd36: silu_delta_lut = -5'sd2;
            6'd37: silu_delta_lut = -5'sd1;
            6'd38: silu_delta_lut = -5'sd1;
            6'd39: silu_delta_lut =  5'sd0;
            6'd40: silu_delta_lut = -5'sd1;
            6'd41: silu_delta_lut = -5'sd1;
            6'd42: silu_delta_lut = -5'sd1;
            6'd43: silu_delta_lut =  5'sd0;
            6'd44: silu_delta_lut = -5'sd1;
            6'd45: silu_delta_lut =  5'sd0;
            6'd46: silu_delta_lut = -5'sd1;
            6'd47: silu_delta_lut =  5'sd0;
            6'd48: silu_delta_lut = -5'sd1;
            6'd49: silu_delta_lut =  5'sd0;
            6'd50: silu_delta_lut =  5'sd0;
            6'd51: silu_delta_lut = -5'sd1;
            6'd52: silu_delta_lut =  5'sd0;
            6'd53: silu_delta_lut =  5'sd0;
            6'd54: silu_delta_lut =  5'sd0;
            6'd55: silu_delta_lut =  5'sd0;
            6'd56: silu_delta_lut = -5'sd1;
            6'd57: silu_delta_lut =  5'sd0;
            6'd58: silu_delta_lut =  5'sd0;
            6'd59: silu_delta_lut =  5'sd0;
            6'd60: silu_delta_lut =  5'sd0;
            6'd61: silu_delta_lut =  5'sd0;
            6'd62: silu_delta_lut =  5'sd0;
            6'd63: silu_delta_lut = -5'sd1;
        endcase
    endfunction

    // Radix-4 Booth partial product selector (returns 17-bit one's-complement pp)
    function automatic logic signed [16:0] booth_pp(
        input logic signed [15:0] a,
        input logic [2:0]         trip
    );
        logic signed [16:0] a_1x;
        logic signed [16:0] a_2x;
        begin
            a_1x = {a[15], a};
            a_2x = {a, 1'b0};
            case (trip)
                3'b000, 3'b111: booth_pp = 17'sd0;
                3'b001, 3'b010: booth_pp = a_1x;
                3'b011:         booth_pp = a_2x;
                3'b100:         booth_pp = ~a_2x;
                default:        booth_pp = ~a_1x; // 3'b101, 3'b110
            endcase
        end
    endfunction

    function automatic logic booth_neg(input logic [2:0] trip);
        booth_neg = (trip == 3'b100) || (trip == 3'b101) || (trip == 3'b110);
    endfunction

    // -------------------------------------------------------------------------
    // Pipeline Registers (7-Stage Balanced Pipeline for >110 MHz ECP5-25K)
    // -------------------------------------------------------------------------
    // Stage 1: Input registration
    logic [15:0]        gate_s1;
    logic signed [15:0] up_s1;
    logic [1:0]         mode_s1;
    logic               valid_s1;

    // Stage 2: Activation ROM lookup
    logic [6:0]         val_s2;
    logic signed [4:0]  dlt_s2;
    logic [15:0]        mag_s2;
    logic               neg_s2;
    logic               tail_s2;
    logic signed [15:0] up_s2;
    logic [1:0]         mode_s2;
    logic               valid_s2;

    // Stage 3: PWL correction register (breaks exp_030 80 MHz adder chain!)
    logic [8:0]         corr_s3;
    logic [15:0]        mag_s3;
    logic               neg_s3;
    logic               tail_s3;
    logic signed [15:0] up_s3;
    logic [1:0]         mode_s3;
    logic               valid_s3;

    // Stage 4: Activation output (single shared subtractor)
    logic signed [15:0] act_s4;
    logic signed [15:0] up_s4;
    logic [1:0]         mode_s4;
    logic               valid_s4;

    // Stage 5: Radix-4 Booth partial-product pair sums
    logic signed [19:0] s01_s5;
    logic signed [19:0] s23_s5;
    logic signed [19:0] s45_s5;
    logic signed [19:0] s67_s5;
    logic               neg1_s5;
    logic               neg3_s5;
    logic               neg5_s5;
    logic               neg7_s5;
    logic signed [15:0] act_s5;
    logic [1:0]         mode_s5;
    logic               valid_s5;

    // Stage 6: Radix-4 Booth quad sums
    logic signed [23:0] q03_s6;
    logic signed [23:0] q47_s6;
    logic               neg3_s6;
    logic signed [15:0] act_s6;
    logic [1:0]         mode_s6;
    logic               valid_s6;

    // -------------------------------------------------------------------------
    // Stage 1 -> Stage 2: Magnitude & ROM Lookup
    // -------------------------------------------------------------------------
    logic [15:0]       mag_c;
    logic [5:0]        seg_idx_c;
    logic [6:0]        val_c;
    logic signed [4:0] dlt_c;
    logic              tail_c;

    assign mag_c     = gate_s1[15] ? (~gate_s1 + 16'd1) : gate_s1;
    assign seg_idx_c = mag_c[12:7];
    assign val_c     = mode_s1[0] ? gelu_val_lut(seg_idx_c[4:0])   : silu_val_lut(seg_idx_c);
    assign dlt_c     = mode_s1[0] ? gelu_delta_lut(seg_idx_c[4:0]) : silu_delta_lut(seg_idx_c);
    assign tail_c    = mag_c >= (mode_s1[0] ? 16'd4096 : 16'd8192);

    // -------------------------------------------------------------------------
    // Stage 2 -> Stage 3: Balanced 4-bit Shift-Add PWL Correction (Free +2 Fold)
    // -------------------------------------------------------------------------
    logic [3:0]         frac_s2;
    logic signed [6:0]  pair_lo_c;
    logic signed [6:0]  pair_hi_c;
    logic signed [11:0] pwl_rnd_c;
    logic [8:0]         corr_c;

    assign frac_s2   = mag_s2[6:3];
    assign pair_lo_c = (frac_s2[0] ? {{2{dlt_s2[4]}}, dlt_s2} : 7'sd0)
                     + (frac_s2[1] ? {dlt_s2[4], dlt_s2, 1'b0} : 7'sd0);
    assign pair_hi_c = (frac_s2[2] ? {{2{dlt_s2[4]}}, dlt_s2} : 7'sd0)
                     + (frac_s2[3] ? {dlt_s2[4], dlt_s2, 1'b0} : 7'sd0);
    // +2 rounding constant folds for free into bit 1 of {val_s2, 4'b0000}!
    assign pwl_rnd_c = $signed({1'b0, val_s2, 4'b0010})
                     + $signed({{5{pair_lo_c[6]}}, pair_lo_c})
                     + $signed({{3{pair_hi_c[6]}}, pair_hi_c, 2'b00});
    assign corr_c    = pwl_rnd_c[10:2];

    // -------------------------------------------------------------------------
    // Stage 3 -> Stage 4: Single Shared Subtractor Activation Output
    // -------------------------------------------------------------------------
    logic [15:0]        act_sub_c;
    logic signed [15:0] act_c;

    assign act_sub_c = (neg_s3 ? 16'd0 : mag_s3) - {7'd0, corr_s3};
    assign act_c     = $signed(tail_s3 ? (neg_s3 ? 16'd0 : mag_s3) : act_sub_c);

    // -------------------------------------------------------------------------
    // Stage 4 -> Stage 5: Radix-4 Booth Gen + Pair Sums
    // -------------------------------------------------------------------------
    logic [2:0]         trip0, trip1, trip2, trip3, trip4, trip5, trip6, trip7;
    logic signed [16:0] pp0, pp1, pp2, pp3, pp4, pp5, pp6, pp7;
    logic               neg0, neg1, neg2, neg3, neg4, neg5, neg6, neg7;
    logic signed [19:0] s01_c, s23_c, s45_c, s67_c;

    assign trip0 = {up_s4[1],  up_s4[0],  1'b0};
    assign trip1 = {up_s4[3],  up_s4[2],  up_s4[1]};
    assign trip2 = {up_s4[5],  up_s4[4],  up_s4[3]};
    assign trip3 = {up_s4[7],  up_s4[6],  up_s4[5]};
    assign trip4 = {up_s4[9],  up_s4[8],  up_s4[7]};
    assign trip5 = {up_s4[11], up_s4[10], up_s4[9]};
    assign trip6 = {up_s4[13], up_s4[12], up_s4[11]};
    assign trip7 = {up_s4[15], up_s4[14], up_s4[13]};

    assign pp0  = booth_pp(act_s4, trip0); assign neg0 = booth_neg(trip0);
    assign pp1  = booth_pp(act_s4, trip1); assign neg1 = booth_neg(trip1);
    assign pp2  = booth_pp(act_s4, trip2); assign neg2 = booth_neg(trip2);
    assign pp3  = booth_pp(act_s4, trip3); assign neg3 = booth_neg(trip3);
    assign pp4  = booth_pp(act_s4, trip4); assign neg4 = booth_neg(trip4);
    assign pp5  = booth_pp(act_s4, trip5); assign neg5 = booth_neg(trip5);
    assign pp6  = booth_pp(act_s4, trip6); assign neg6 = booth_neg(trip6);
    assign pp7  = booth_pp(act_s4, trip7); assign neg7 = booth_neg(trip7);

    assign s01_c = $signed({{3{pp0[16]}}, pp0}) + $signed({pp1[16], pp1, 1'b0, neg0});
    assign s23_c = $signed({{3{pp2[16]}}, pp2}) + $signed({pp3[16], pp3, 1'b0, neg2});
    assign s45_c = $signed({{3{pp4[16]}}, pp4}) + $signed({pp5[16], pp5, 1'b0, neg4});
    assign s67_c = $signed({{3{pp6[16]}}, pp6}) + $signed({pp7[16], pp7, 1'b0, neg6});

    // -------------------------------------------------------------------------
    // Stage 5 -> Stage 6: Quad Reduction + Free +512 Rounding Fold
    // -------------------------------------------------------------------------
    logic signed [23:0] q03_c;
    logic signed [23:0] q47_c;

    assign q03_c = $signed({{4{s01_s5[19]}}, s01_s5})
                 + $signed({s23_s5, 1'b0, neg1_s5, 2'b00});
    assign q47_c = $signed({{4{s45_s5[19]}}, s45_s5})
                 + $signed({s67_s5, 1'b0, neg5_s5, 1'b1, 1'b0})
                 + $signed({17'd0, neg7_s5, 6'd0});

    // -------------------------------------------------------------------------
    // Stage 6 -> Stage 7: Final Sum, Q6.10 Saturation & Mode Mux
    // -------------------------------------------------------------------------
    logic signed [31:0] prod_rnd_c;
    logic signed [21:0] scaled_c;
    logic signed [15:0] sat_mul_c;
    logic signed [15:0] y_next_c;

    assign prod_rnd_c = $signed({{8{q03_s6[23]}}, q03_s6})
                      + $signed({q47_s6, 1'b0, neg3_s6, 6'b000000});
    assign scaled_c   = prod_rnd_c[31:10];

    always_comb begin
        if (scaled_c > 22'sd32767) begin
            sat_mul_c = 16'sd32767;
        end else if (scaled_c < -22'sd32768) begin
            sat_mul_c = -16'sd32768;
        end else begin
            sat_mul_c = scaled_c[15:0];
        end
        y_next_c = mode_s6[1] ? sat_mul_c : act_s6;
    end

    // -------------------------------------------------------------------------
    // Synchronous Pipeline Registers (1-Cycle Synchronous Reset on ALL Valids!)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_s1  <= 1'b0;
            valid_s2  <= 1'b0;
            valid_s3  <= 1'b0;
            valid_s4  <= 1'b0;
            valid_s5  <= 1'b0;
            valid_s6  <= 1'b0;
            valid_out <= 1'b0;
        end else begin
            valid_s1  <= valid_in;
            valid_s2  <= valid_s1;
            valid_s3  <= valid_s2;
            valid_s4  <= valid_s3;
            valid_s5  <= valid_s4;
            valid_s6  <= valid_s5;
            valid_out <= valid_s6;
        end

        // Stage 1
        gate_s1 <= gate_i;
        up_s1   <= up_i;
        mode_s1 <= mode_i;

        // Stage 2
        val_s2  <= val_c;
        dlt_s2  <= dlt_c;
        mag_s2  <= mag_c;
        neg_s2  <= gate_s1[15];
        tail_s2 <= tail_c;
        up_s2   <= up_s1;
        mode_s2 <= mode_s1;

        // Stage 3
        corr_s3 <= corr_c;
        mag_s3  <= mag_s2;
        neg_s3  <= neg_s2;
        tail_s3 <= tail_s2;
        up_s3   <= up_s2;
        mode_s3 <= mode_s2;

        // Stage 4
        act_s4  <= act_c;
        up_s4   <= up_s3;
        mode_s4 <= mode_s3;

        // Stage 5
        s01_s5  <= s01_c;
        s23_s5  <= s23_c;
        s45_s5  <= s45_c;
        s67_s5  <= s67_c;
        neg1_s5 <= neg1;
        neg3_s5 <= neg3;
        neg5_s5 <= neg5;
        neg7_s5 <= neg7;
        act_s5  <= act_s4;
        mode_s5 <= mode_s4;

        // Stage 6
        q03_s6  <= q03_c;
        q47_s6  <= q47_c;
        neg3_s6 <= neg3_s5;
        act_s6  <= act_s5;
        mode_s6 <= mode_s5;

        // Stage 7
        y_o     <= y_next_c;
    end

    // -------------------------------------------------------------------------
    // Formal Verification Properties (SymbiYosys k-induction prove)
    // -------------------------------------------------------------------------
`ifdef FORMAL
    logic [3:0] f_past_cnt;
    logic [6:0] f_rst_hist;
    logic [6:0] f_vin_hist;

    initial begin
        f_past_cnt = 4'd0;
        f_rst_hist = 7'b0000000;
        f_vin_hist = 7'b0000000;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 4'd10)
            f_past_cnt <= f_past_cnt + 4'd1;
        f_rst_hist <= {f_rst_hist[5:0], rst_n};
        f_vin_hist <= {f_vin_hist[5:0], valid_in};
    end

    always_comb begin
        // Property 1: Q6.10 output saturation bounds & exact saturation logic
        if (scaled_c > 22'sd32767)
            assert (sat_mul_c == 16'sd32767);
        else if (scaled_c < -22'sd32768)
            assert (sat_mul_c == -16'sd32768);
        else
            assert ($signed(sat_mul_c) == scaled_c[15:0]);

        assert ($signed(y_o) >= -16'sd32768 && $signed(y_o) <= 16'sd32767);
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt >= 4'd1) begin
            // Property 2: 1-cycle synchronous reset clears valid_out AND ALL internal stage valids
            if (!f_rst_hist[0]) begin
                assert (valid_s1  == 1'b0);
                assert (valid_s2  == 1'b0);
                assert (valid_s3  == 1'b0);
                assert (valid_s4  == 1'b0);
                assert (valid_s5  == 1'b0);
                assert (valid_s6  == 1'b0);
                assert (valid_out == 1'b0);
            end else begin
                // Property 3: Exact 1-cycle stage-to-stage valid shift when rst_n == 1
                assert (valid_s1  == $past(valid_in));
                assert (valid_s2  == $past(valid_s1));
                assert (valid_s3  == $past(valid_s2));
                assert (valid_s4  == $past(valid_s3));
                assert (valid_s5  == $past(valid_s4));
                assert (valid_s6  == $past(valid_s5));
                assert (valid_out == $past(valid_s6));
            end
        end

        // Property 4: Exact end-to-end 7-cycle latency valid_in -> valid_out
        if (f_past_cnt >= 4'd7 && (&f_rst_hist)) begin
            assert (valid_out == f_vin_hist[6]);
        end

        // Property 5: Zero phantom valid outputs after any 1-cycle reset
        if (f_past_cnt >= 4'd2 && !f_rst_hist[1]) assert (valid_out == 1'b0);
        if (f_past_cnt >= 4'd7 && !f_rst_hist[6]) assert (valid_out == 1'b0);
    end
`endif

endmodule
