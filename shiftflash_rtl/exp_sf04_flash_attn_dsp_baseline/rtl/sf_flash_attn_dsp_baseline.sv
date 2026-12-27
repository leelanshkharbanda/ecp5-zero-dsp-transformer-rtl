// =============================================================================
// sf_flash_attn_dsp_baseline.sv
// Apples-to-Apples Conventional Multiplier-Rescaled Online FlashAttention Baseline
//
// Uses 4x ECP5 MULT18X18D DSP multipliers (0 EBRs):
//   - DSP #1: z = (s * log2e_q12 + 2048) >>> 12        (score scaling)
//   - DSP #2: l_acc_rescaled = l_acc * exp_diff         (fractional l_acc rescale)
//   - DSP #3: o_lane0_rescaled = o_lane0 * exp_diff     (parallel O_acc lane 0)
//   - DSP #4: o_lane1_rescaled = o_lane1 * exp_diff     (parallel O_acc lane 1)
//
// No integer-ceiling shift rescaling, no whole-tile V-skipping.
// Continuous II = 1 streaming, strict 1-cycle active-low synchronous reset.
// =============================================================================

`default_nettype none

module sf_flash_attn_dsp_baseline #(
    parameter int TILE_BC      = 32,
    parameter int O_GUARD_BITS = 4
) (
    input  wire                clk,
    input  wire                rst_n,

    // Pass 1 streaming score interface (II = 1)
    input  wire                valid_i,
    input  wire signed [15:0]  s_q10_i,
    input  wire signed [15:0]  log2e_q12_i,
    input  wire                tile_start_i,
    input  wire                tile_end_i,
    input  wire                row_start_i,
    input  wire                row_end_i,

    // Parallel 2-lane O_acc DSP rescaler interface (II = 1)
    input  wire                o_valid_i,
    input  wire signed [17:0]  o_lane0_i,
    input  wire signed [17:0]  o_lane1_i,
    input  wire        [11:0]  o_exp_diff_i,

    // Tile metadata output (fractional exp_diff rescale factor, NO whole-tile V-skip)
    output logic               tile_meta_valid_o,
    output logic               rescale_en_o,
    output logic       [11:0]  exp_diff_o,

    // Pass 2 streaming weight output (II = 1)
    output logic               w_valid_o,
    output logic       [15:0]  w_o,
    output logic               w_tile_start_o,
    output logic               w_tile_end_o,
    output logic               w_row_start_o,
    output logic               w_row_end_o,

    // Parallel 2-lane O_acc DSP rescaler outputs
    output logic               o_rescale_valid_o,
    output logic signed [17:0] o_lane0_rescaled_o,
    output logic signed [17:0] o_lane1_rescaled_o,

    // Once-per-row final normalization output
    output logic               inv_l_valid_o,
    output logic       [11:0]  inv_l_mant_o,
    output logic       [5:0]   inv_l_rshift_o
);

    // -------------------------------------------------------------------------
    // Distributed ROMs: 32x12b 2^-f & 64x12b 1/m (identical to ShiftFlash)
    // -------------------------------------------------------------------------
    function automatic logic [11:0] exp2_frac_lut(input logic [4:0] idx);
        case (idx)
            5'd0:  exp2_frac_lut = 12'd4052;
            5'd1:  exp2_frac_lut = 12'd3965;
            5'd2:  exp2_frac_lut = 12'd3880;
            5'd3:  exp2_frac_lut = 12'd3797;
            5'd4:  exp2_frac_lut = 12'd3716;
            5'd5:  exp2_frac_lut = 12'd3636;
            5'd6:  exp2_frac_lut = 12'd3558;
            5'd7:  exp2_frac_lut = 12'd3482;
            5'd8:  exp2_frac_lut = 12'd3407;
            5'd9:  exp2_frac_lut = 12'd3334;
            5'd10: exp2_frac_lut = 12'd3263;
            5'd11: exp2_frac_lut = 12'd3193;
            5'd12: exp2_frac_lut = 12'd3124;
            5'd13: exp2_frac_lut = 12'd3057;
            5'd14: exp2_frac_lut = 12'd2992;
            5'd15: exp2_frac_lut = 12'd2928;
            5'd16: exp2_frac_lut = 12'd2865;
            5'd17: exp2_frac_lut = 12'd2804;
            5'd18: exp2_frac_lut = 12'd2744;
            5'd19: exp2_frac_lut = 12'd2685;
            5'd20: exp2_frac_lut = 12'd2627;
            5'd21: exp2_frac_lut = 12'd2571;
            5'd22: exp2_frac_lut = 12'd2516;
            5'd23: exp2_frac_lut = 12'd2462;
            5'd24: exp2_frac_lut = 12'd2409;
            5'd25: exp2_frac_lut = 12'd2358;
            5'd26: exp2_frac_lut = 12'd2307;
            5'd27: exp2_frac_lut = 12'd2258;
            5'd28: exp2_frac_lut = 12'd2209;
            5'd29: exp2_frac_lut = 12'd2162;
            5'd30: exp2_frac_lut = 12'd2116;
            default: exp2_frac_lut = 12'd2070;
        endcase
    endfunction

    function automatic logic [11:0] recip_mant_lut(input logic [5:0] idx);
        case (idx)
            6'd0:  recip_mant_lut = 12'd4064;
            6'd1:  recip_mant_lut = 12'd4002;
            6'd2:  recip_mant_lut = 12'd3942;
            6'd3:  recip_mant_lut = 12'd3884;
            6'd4:  recip_mant_lut = 12'd3827;
            6'd5:  recip_mant_lut = 12'd3772;
            6'd6:  recip_mant_lut = 12'd3718;
            6'd7:  recip_mant_lut = 12'd3666;
            6'd8:  recip_mant_lut = 12'd3616;
            6'd9:  recip_mant_lut = 12'd3567;
            6'd10: recip_mant_lut = 12'd3519;
            6'd11: recip_mant_lut = 12'd3472;
            6'd12: recip_mant_lut = 12'd3427;
            6'd13: recip_mant_lut = 12'd3383;
            6'd14: recip_mant_lut = 12'd3339;
            6'd15: recip_mant_lut = 12'd3297;
            6'd16: recip_mant_lut = 12'd3256;
            6'd17: recip_mant_lut = 12'd3216;
            6'd18: recip_mant_lut = 12'd3178;
            6'd19: recip_mant_lut = 12'd3139;
            6'd20: recip_mant_lut = 12'd3102;
            6'd21: recip_mant_lut = 12'd3066;
            6'd22: recip_mant_lut = 12'd3031;
            6'd23: recip_mant_lut = 12'd2996;
            6'd24: recip_mant_lut = 12'd2962;
            6'd25: recip_mant_lut = 12'd2929;
            6'd26: recip_mant_lut = 12'd2897;
            6'd27: recip_mant_lut = 12'd2865;
            6'd28: recip_mant_lut = 12'd2834;
            6'd29: recip_mant_lut = 12'd2804;
            6'd30: recip_mant_lut = 12'd2774;
            6'd31: recip_mant_lut = 12'd2745;
            6'd32: recip_mant_lut = 12'd2717;
            6'd33: recip_mant_lut = 12'd2689;
            6'd34: recip_mant_lut = 12'd2661;
            6'd35: recip_mant_lut = 12'd2635;
            6'd36: recip_mant_lut = 12'd2608;
            6'd37: recip_mant_lut = 12'd2583;
            6'd38: recip_mant_lut = 12'd2558;
            6'd39: recip_mant_lut = 12'd2533;
            6'd40: recip_mant_lut = 12'd2509;
            6'd41: recip_mant_lut = 12'd2485;
            6'd42: recip_mant_lut = 12'd2461;
            6'd43: recip_mant_lut = 12'd2439;
            6'd44: recip_mant_lut = 12'd2416;
            6'd45: recip_mant_lut = 12'd2394;
            6'd46: recip_mant_lut = 12'd2372;
            6'd47: recip_mant_lut = 12'd2351;
            6'd48: recip_mant_lut = 12'd2330;
            6'd49: recip_mant_lut = 12'd2310;
            6'd50: recip_mant_lut = 12'd2289;
            6'd51: recip_mant_lut = 12'd2270;
            6'd52: recip_mant_lut = 12'd2250;
            6'd53: recip_mant_lut = 12'd2231;
            6'd54: recip_mant_lut = 12'd2212;
            6'd55: recip_mant_lut = 12'd2194;
            6'd56: recip_mant_lut = 12'd2175;
            6'd57: recip_mant_lut = 12'd2158;
            6'd58: recip_mant_lut = 12'd2140;
            6'd59: recip_mant_lut = 12'd2123;
            6'd60: recip_mant_lut = 12'd2106;
            6'd61: recip_mant_lut = 12'd2089;
            6'd62: recip_mant_lut = 12'd2072;
            default: recip_mant_lut = 12'd2056;
        endcase
    endfunction

    function automatic logic [4:0] tree_lod32(input logic [31:0] x);
        logic [15:0] v16;
        logic [7:0]  v8;
        logic [3:0]  v4;
        logic [1:0]  v2;
        logic [4:0]  pos;
        begin
            pos[4] = |x[31:16];
            v16    = pos[4] ? x[31:16] : x[15:0];
            pos[3] = |v16[15:8];
            v8     = pos[3] ? v16[15:8] : v16[7:0];
            pos[2] = |v8[7:4];
            v4     = pos[2] ? v8[7:4] : v8[3:0];
            pos[1] = |v4[3:2];
            v2     = pos[1] ? v4[3:2] : v4[1:0];
            pos[0] = v2[1];
            tree_lod32 = pos;
        end
    endfunction

    // -------------------------------------------------------------------------
    // Ping-Pong 2x32 Distributed LUTRAM Tile Score Buffer (0 EBRs)
    // -------------------------------------------------------------------------
    (* ram_style = "distributed" *)
    logic signed [17:0] z_buf [0:63];

    // -------------------------------------------------------------------------
    // Pass 1 Pipeline: DSP #1 (s * log2e_q12 -> z_q10) + LUTRAM + Running Max
    // -------------------------------------------------------------------------
    logic               v_s1, tstart_s1, tend_s1, rstart_s1, rend_s1;
    logic signed [15:0] s_s1;
    logic signed [15:0] log2e_s1;

    logic               v_s2, tstart_s2, tend_s2, rstart_s2, rend_s2;
    logic signed [31:0] z_prod_s2;

    logic               v_s3, tstart_s3, tend_s3, rstart_s3, rend_s3;
    logic signed [17:0] z_s3;

    logic               wr_bank_q;
    logic        [4:0]  wr_ptr_q;
    logic signed [17:0] z_max_q;
    logic               tile_rstart_q;

    // Meta stage (2 stages for clean fractional exp_diff ROM + shift timing)
    logic               m1_v_q;
    logic signed [17:0] m1_zmax_q;
    logic        [4:0]  m1_last_idx_q;
    logic               m1_bank_q;
    logic               m1_rstart_q;
    logic               m1_rend_q;

    logic signed [17:0] m_cur_q;

    logic               m2_v_q;
    logic               m2_rescale_q;
    logic signed [17:0] m2_m_new_q;
    logic        [7:0]  m2_dk_q;
    logic        [4:0]  m2_df_q;
    logic        [4:0]  m2_last_idx_q;
    logic               m2_bank_q;
    logic               m2_rstart_q;
    logic               m2_rend_q;

    // -------------------------------------------------------------------------
    // Pass 2 Drain Controller + 1-Entry Pending Tile Latch
    // -------------------------------------------------------------------------
    logic               rd_active_q;
    logic               rd_bank_q;
    logic        [4:0]  rd_ptr_q;
    logic        [4:0]  rd_last_idx_q;
    logic signed [17:0] rd_m_cur_q;
    logic               rd_rstart_q;
    logic               rd_rend_q;
    logic               rd_rescale_en_q;
    logic        [11:0] rd_exp_diff_q;

    logic               pend_valid_q;
    logic               pend_bank_q;
    logic        [4:0]  pend_last_idx_q;
    logic signed [17:0] pend_m_cur_q;
    logic               pend_rstart_q;
    logic               pend_rend_q;
    logic               pend_rescale_en_q;
    logic        [11:0] pend_exp_diff_q;

    // -------------------------------------------------------------------------
    // Pass 2 Pipeline Registers
    // -------------------------------------------------------------------------
    logic               p2_s1_valid;
    logic signed [17:0] p2_s1_z;
    logic signed [17:0] p2_s1_m_cur;
    logic               p2_s1_tstart, p2_s1_tend, p2_s1_rstart, p2_s1_rend;
    logic               p2_s1_rescale_en;
    logic        [11:0] p2_s1_exp_diff;

    logic               p2_s2_valid;
    logic        [7:0]  p2_s2_k;
    logic        [4:0]  p2_s2_f_idx;
    logic               p2_s2_tstart, p2_s2_tend, p2_s2_rstart, p2_s2_rend;
    logic               p2_s2_rescale_en;
    logic        [11:0] p2_s2_exp_diff;

    logic               p2_s3_valid;
    logic        [11:0] p2_s3_exp;
    logic        [7:0]  p2_s3_k;
    logic               p2_s3_tstart, p2_s3_tend, p2_s3_rstart, p2_s3_rend;
    logic               p2_s3_rescale_en;
    logic        [11:0] p2_s3_exp_diff;

    // -------------------------------------------------------------------------
    // l_acc Accumulator + DSP #2 Rescaler Pipeline (l_tile_acc + l_row_acc)
    // -------------------------------------------------------------------------
    logic               l_valid_q;
    logic        [15:0] l_w_q;
    logic               l_tstart_q, l_tend_q, l_rstart_q, l_rend_q;
    logic               l_rescale_en_q;
    logic        [11:0] l_exp_diff_q;

    logic        [20:0] l_tile_acc_q;
    logic        [27:0] l_row_acc_q;

    // DSP #2 pipeline for l_row_acc * exp_diff (runs during cycles 0..2 of tile)
    logic               lmul_s1_v;
    logic signed [17:0] lmul_s1_mant;
    logic signed [13:0] lmul_s1_ed;
    logic        [1:0]  lmul_s1_shsel;

    logic               lmul_s2_v;
    logic signed [31:0] lmul_s2_prod;
    logic        [1:0]  lmul_s2_shsel;

    // -------------------------------------------------------------------------
    // Parallel 2-Lane O_acc DSP Rescaler Pipeline (DSP #3 & DSP #4)
    // -------------------------------------------------------------------------
    logic               ov_s1, ov_s2;
    logic signed [17:0] ol0_s1, ol1_s1;
    logic signed [13:0] oed_s1;
    logic signed [31:0] op0_s2, op1_s2;

    // -------------------------------------------------------------------------
    // Once-Per-Row Final Normalization Pipeline (32-bit LOD + 64x12b 1/m ROM)
    // -------------------------------------------------------------------------
    logic               n1_valid_q;
    logic        [31:0] n1_l_acc_q;

    logic               n2_valid_q;
    logic        [4:0]  n2_e_q;
    logic        [31:0] n2_l_acc_q;

    logic               n3_valid_q;
    logic        [4:0]  n3_e_q;
    logic        [5:0]  n3_r_idx_q;

    // -------------------------------------------------------------------------
    // Combinational Datapath: DSP #1 (s * log2e_q12)
    // -------------------------------------------------------------------------
    logic signed [31:0] z_prod_c;
    logic signed [31:0] z_prod_rnd_c;

    assign z_prod_c     = s_s1 * log2e_s1;  // DSP #1 (MULT18X18D)
    assign z_prod_rnd_c = z_prod_s2 + 32'sd2048;

    logic        [4:0]  wr_ptr_cur_c;
    logic signed [17:0] z_max_cur_c;
    logic               tile_rstart_cur_c;

    assign wr_ptr_cur_c      = tstart_s3 ? 5'd0 : (wr_ptr_q + 5'd1);
    assign z_max_cur_c       = tstart_s3 ? z_s3 : ((z_s3 > z_max_q) ? z_s3 : z_max_q);
    assign tile_rstart_cur_c = tstart_s3 ? rstart_s3 : tile_rstart_q;

    // -------------------------------------------------------------------------
    // Combinational Datapath: Exact Fractional Max & exp_diff
    // -------------------------------------------------------------------------
    logic               m1_rescale_c;
    logic signed [17:0] m1_m_new_c;
    logic signed [18:0] m1_delta_c;

    always_comb begin
        if (m1_rstart_q) begin
            m1_rescale_c = 1'b0;
            m1_m_new_c   = m1_zmax_q;
            m1_delta_c   = 19'sd0;
        end else if (m1_zmax_q > m_cur_q) begin
            m1_rescale_c = 1'b1;
            m1_m_new_c   = m1_zmax_q;
            m1_delta_c   = {m1_zmax_q[17], m1_zmax_q} - {m_cur_q[17], m_cur_q};
        end else begin
            m1_rescale_c = 1'b0;
            m1_m_new_c   = m_cur_q;
            m1_delta_c   = 19'sd0;
        end
    end

    logic [11:0] ed_rom_c;
    logic [11:0] ed_val_c;
    assign ed_rom_c = exp2_frac_lut(m2_df_q);

    always_comb begin
        if (!m2_rescale_q) begin
            ed_val_c = 12'd4095;
        end else if (m2_dk_q >= 8'd12) begin
            ed_val_c = 12'd0;
        end else if (m2_dk_q[3:0] == 4'd0) begin
            ed_val_c = ed_rom_c;
        end else begin
            ed_val_c = (ed_rom_c >> m2_dk_q[3:0]) + {11'd0, ed_rom_c[m2_dk_q[3:0] - 4'd1]};
        end
    end

    // -------------------------------------------------------------------------
    // Combinational Datapath: Pass 2 Weights
    // -------------------------------------------------------------------------
    logic signed [17:0] z_rd_c;
    assign z_rd_c = z_buf[{rd_bank_q, rd_ptr_q}];

    logic signed [18:0] d_q10_raw_c;
    logic        [17:0] d_q10_pos_c;
    logic        [7:0]  k_c;
    logic        [4:0]  f_idx_c;

    assign d_q10_raw_c = {p2_s1_m_cur[17], p2_s1_m_cur} - {p2_s1_z[17], p2_s1_z};
    assign d_q10_pos_c = d_q10_raw_c[18] ? 18'd0 : d_q10_raw_c[17:0];
    assign k_c         = d_q10_pos_c[17:10];
    assign f_idx_c     = d_q10_pos_c[9:5];

    logic [11:0] exp_rom_c;
    assign exp_rom_c = exp2_frac_lut(p2_s2_f_idx);

    logic [15:0] w_raw_c;
    logic [15:0] w_next_c;
    assign w_raw_c = {p2_s3_exp, {O_GUARD_BITS{1'b0}}};

    always_comb begin
        if (p2_s3_k >= 8'd16) begin
            w_next_c = 16'd0;
        end else if (p2_s3_k[3:0] == 4'd0) begin
            w_next_c = w_raw_c;
        end else begin
            w_next_c = (w_raw_c >> p2_s3_k[3:0]) + {15'd0, w_raw_c[p2_s3_k[3:0] - 4'd1]};
        end
    end

    // -------------------------------------------------------------------------
    // Combinational Datapath: DSP #2 (l_row_acc * exp_diff)
    // -------------------------------------------------------------------------
    logic [16:0] l_mant_c;
    logic [1:0]  l_shsel_c;

    always_comb begin
        if (|l_row_acc_q[27:25]) begin
            l_shsel_c = 2'd3;
            l_mant_c  = {1'b0, l_row_acc_q[27:12]};
        end else if (|l_row_acc_q[24:21]) begin
            l_shsel_c = 2'd2;
            l_mant_c  = l_row_acc_q[24:8];
        end else if (|l_row_acc_q[20:17]) begin
            l_shsel_c = 2'd1;
            l_mant_c  = l_row_acc_q[20:4];
        end else begin
            l_shsel_c = 2'd0;
            l_mant_c  = l_row_acc_q[16:0];
        end
    end

    logic signed [31:0] lmul_prod_c;
    logic        [31:0] lmul_rnd_c;
    logic        [19:0] lmul_q0_c;
    logic        [27:0] lmul_shifted_c;

    assign lmul_prod_c = lmul_s1_mant * lmul_s1_ed;  // DSP #2 (MULT18X18D)
    assign lmul_rnd_c  = $unsigned(lmul_s2_prod) + 32'd2048;
    assign lmul_q0_c   = lmul_rnd_c[31:12];

    always_comb begin
        case (lmul_s2_shsel)
            2'd3:    lmul_shifted_c = {lmul_q0_c[15:0], 12'd0};
            2'd2:    lmul_shifted_c = {lmul_q0_c[19:0], 8'd0};
            2'd1:    lmul_shifted_c = {4'd0, lmul_q0_c[19:0], 4'd0};
            default: lmul_shifted_c = {8'd0, lmul_q0_c[19:0]};
        endcase
    end

    logic [20:0] l_tile_next_c;
    logic [27:0] l_row_done_c;
    assign l_tile_next_c = l_tstart_q ? {5'd0, l_w_q} : (l_tile_acc_q + {5'd0, l_w_q});
    assign l_row_done_c  = l_row_acc_q + {7'd0, l_tile_next_c};

    // -------------------------------------------------------------------------
    // Combinational Datapath: DSP #3 & DSP #4 (Parallel 2-Lane O_acc Rescaler)
    // -------------------------------------------------------------------------
    logic signed [31:0] op0_c, op1_c;
    logic signed [31:0] op0_rnd_c, op1_rnd_c;
    logic signed [19:0] op0_sc_c, op1_sc_c;
    logic signed [17:0] ol0_sat_c, ol1_sat_c;

    assign op0_c     = ol0_s1 * oed_s1;  // DSP #3 (MULT18X18D)
    assign op1_c     = ol1_s1 * oed_s1;  // DSP #4 (MULT18X18D)
    assign op0_rnd_c = op0_s2 + 32'sd2048;
    assign op1_rnd_c = op1_s2 + 32'sd2048;
    assign op0_sc_c  = op0_rnd_c[31:12];
    assign op1_sc_c  = op1_rnd_c[31:12];

    always_comb begin
        if (op0_sc_c > 20'sd131071)       ol0_sat_c = 18'sd131071;
        else if (op0_sc_c < -20'sd131072) ol0_sat_c = -18'sd131072;
        else                              ol0_sat_c = op0_sc_c[17:0];

        if (op1_sc_c > 20'sd131071)       ol1_sat_c = 18'sd131071;
        else if (op1_sc_c < -20'sd131072) ol1_sat_c = -18'sd131072;
        else                              ol1_sat_c = op1_sc_c[17:0];
    end

    // -------------------------------------------------------------------------
    // Combinational Datapath: Final Normalization
    // -------------------------------------------------------------------------
    logic [4:0]  lod_e_c;
    logic [4:0]  norm_lshift_c;
    logic [31:0] l_norm_c;
    logic [11:0] recip_rom_c;

    assign lod_e_c       = tree_lod32(n1_l_acc_q);
    assign norm_lshift_c = 5'd31 - n2_e_q;
    assign l_norm_c      = n2_l_acc_q << norm_lshift_c;
    assign recip_rom_c   = recip_mant_lut(n3_r_idx_q);

    logic rd_finishing_c;
    logic rd_free_next_c;
    assign rd_finishing_c = rd_active_q && (rd_ptr_q == rd_last_idx_q);
    assign rd_free_next_c = !rd_active_q || rd_finishing_c;

    // -------------------------------------------------------------------------
    // Sequential Logic (1-Cycle Active-Low Synchronous Reset on ALL Valids!)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            v_s1              <= 1'b0;
            tstart_s1         <= 1'b0;
            tend_s1           <= 1'b0;
            rstart_s1         <= 1'b0;
            rend_s1           <= 1'b0;
            v_s2              <= 1'b0;
            tstart_s2         <= 1'b0;
            tend_s2           <= 1'b0;
            rstart_s2         <= 1'b0;
            rend_s2           <= 1'b0;
            v_s3              <= 1'b0;
            tstart_s3         <= 1'b0;
            tend_s3           <= 1'b0;
            rstart_s3         <= 1'b0;
            rend_s3           <= 1'b0;
            wr_bank_q         <= 1'b0;
            wr_ptr_q          <= 5'd0;
            z_max_q           <= 18'sd0;
            tile_rstart_q     <= 1'b0;

            m1_v_q            <= 1'b0;
            m1_rstart_q       <= 1'b0;
            m1_rend_q         <= 1'b0;
            m_cur_q           <= 18'sd0;
            m2_v_q            <= 1'b0;
            m2_rescale_q      <= 1'b0;
            m2_rstart_q       <= 1'b0;
            m2_rend_q         <= 1'b0;
            tile_meta_valid_o <= 1'b0;
            rescale_en_o      <= 1'b0;
            exp_diff_o        <= 12'd4095;

            rd_active_q       <= 1'b0;
            rd_bank_q         <= 1'b0;
            rd_ptr_q          <= 5'd0;
            rd_last_idx_q     <= 5'd0;
            rd_rstart_q       <= 1'b0;
            rd_rend_q         <= 1'b0;
            rd_rescale_en_q   <= 1'b0;
            rd_exp_diff_q     <= 12'd4095;
            pend_valid_q      <= 1'b0;
            pend_rstart_q     <= 1'b0;
            pend_rend_q       <= 1'b0;
            pend_rescale_en_q <= 1'b0;
            pend_exp_diff_q   <= 12'd4095;

            p2_s1_valid       <= 1'b0;
            p2_s2_valid       <= 1'b0;
            p2_s3_valid       <= 1'b0;
            w_valid_o         <= 1'b0;
            w_o               <= 16'd0;
            w_tile_start_o    <= 1'b0;
            w_tile_end_o      <= 1'b0;
            w_row_start_o     <= 1'b0;
            w_row_end_o       <= 1'b0;

            l_valid_q         <= 1'b0;
            l_w_q             <= 16'd0;
            l_tstart_q        <= 1'b0;
            l_tend_q          <= 1'b0;
            l_rstart_q        <= 1'b0;
            l_rend_q          <= 1'b0;
            l_rescale_en_q    <= 1'b0;
            l_exp_diff_q      <= 12'd4095;
            l_tile_acc_q      <= 21'd0;
            l_row_acc_q       <= 28'd0;
            lmul_s1_v         <= 1'b0;
            lmul_s2_v         <= 1'b0;

            ov_s1              <= 1'b0;
            ov_s2              <= 1'b0;
            o_rescale_valid_o  <= 1'b0;
            o_lane0_rescaled_o <= 18'sd0;
            o_lane1_rescaled_o <= 18'sd0;

            n1_valid_q        <= 1'b0;
            n2_valid_q        <= 1'b0;
            n3_valid_q        <= 1'b0;
            inv_l_valid_o     <= 1'b0;
            inv_l_mant_o      <= 12'd0;
            inv_l_rshift_o    <= 6'd12;
        end else begin
            // Pass 1 Pipeline
            v_s1      <= valid_i;
            tstart_s1 <= valid_i & tile_start_i;
            tend_s1   <= valid_i & tile_end_i;
            rstart_s1 <= valid_i & row_start_i;
            rend_s1   <= valid_i & row_end_i;

            v_s2      <= v_s1;
            tstart_s2 <= tstart_s1;
            tend_s2   <= tend_s1;
            rstart_s2 <= rstart_s1;
            rend_s2   <= rend_s1;

            v_s3      <= v_s2;
            tstart_s3 <= tstart_s2;
            tend_s3   <= tend_s2;
            rstart_s3 <= rstart_s2;
            rend_s3   <= rend_s2;

            if (v_s3) begin
                z_buf[{wr_bank_q, wr_ptr_cur_c}] <= z_s3;
                wr_ptr_q      <= wr_ptr_cur_c;
                z_max_q       <= z_max_cur_c;
                tile_rstart_q <= tile_rstart_cur_c;
                if (tend_s3) begin
                    m1_v_q        <= 1'b1;
                    m1_zmax_q     <= z_max_cur_c;
                    m1_last_idx_q <= wr_ptr_cur_c;
                    m1_bank_q     <= wr_bank_q;
                    m1_rstart_q   <= tile_rstart_cur_c;
                    m1_rend_q     <= rend_s3;
                    wr_bank_q     <= ~wr_bank_q;
                end else begin
                    m1_v_q        <= 1'b0;
                end
            end else begin
                m1_v_q <= 1'b0;
            end

            // Meta Stage 1 -> Stage 2
            m2_v_q <= m1_v_q;
            if (m1_v_q) begin
                m_cur_q       <= m1_m_new_c;
                m2_rescale_q  <= m1_rescale_c;
                m2_m_new_q    <= m1_m_new_c;
                m2_dk_q       <= m1_delta_c[17:10];
                m2_df_q       <= m1_delta_c[9:5];
                m2_last_idx_q <= m1_last_idx_q;
                m2_bank_q     <= m1_bank_q;
                m2_rstart_q   <= m1_rstart_q;
                m2_rend_q     <= m1_rend_q;
            end

            // Meta Stage 2 -> Outputs & Pass 2 Launch (NO tile skip!)
            tile_meta_valid_o <= m2_v_q;
            rescale_en_o      <= m2_v_q ? m2_rescale_q : 1'b0;
            exp_diff_o        <= m2_v_q ? ed_val_c     : 12'd4095;

            if (rd_free_next_c) begin
                if (pend_valid_q) begin
                    rd_active_q     <= 1'b1;
                    rd_bank_q       <= pend_bank_q;
                    rd_ptr_q        <= 5'd0;
                    rd_last_idx_q   <= pend_last_idx_q;
                    rd_m_cur_q      <= pend_m_cur_q;
                    rd_rstart_q     <= pend_rstart_q;
                    rd_rend_q       <= pend_rend_q;
                    rd_rescale_en_q <= pend_rescale_en_q;
                    rd_exp_diff_q   <= pend_exp_diff_q;
                    if (m2_v_q) begin
                        pend_valid_q      <= 1'b1;
                        pend_bank_q       <= m2_bank_q;
                        pend_last_idx_q   <= m2_last_idx_q;
                        pend_m_cur_q      <= m2_m_new_q;
                        pend_rstart_q     <= m2_rstart_q;
                        pend_rend_q       <= m2_rend_q;
                        pend_rescale_en_q <= m2_rescale_q;
                        pend_exp_diff_q   <= ed_val_c;
                    end else begin
                        pend_valid_q <= 1'b0;
                    end
                end else if (m2_v_q) begin
                    rd_active_q     <= 1'b1;
                    rd_bank_q       <= m2_bank_q;
                    rd_ptr_q        <= 5'd0;
                    rd_last_idx_q   <= m2_last_idx_q;
                    rd_m_cur_q      <= m2_m_new_q;
                    rd_rstart_q     <= m2_rstart_q;
                    rd_rend_q       <= m2_rend_q;
                    rd_rescale_en_q <= m2_rescale_q;
                    rd_exp_diff_q   <= ed_val_c;
                end else begin
                    rd_active_q <= 1'b0;
                end
            end else begin
                rd_ptr_q <= rd_ptr_q + 5'd1;
                if (m2_v_q) begin
                    pend_valid_q      <= 1'b1;
                    pend_bank_q       <= m2_bank_q;
                    pend_last_idx_q   <= m2_last_idx_q;
                    pend_m_cur_q      <= m2_m_new_q;
                    pend_rstart_q     <= m2_rstart_q;
                    pend_rend_q       <= m2_rend_q;
                    pend_rescale_en_q <= m2_rescale_q;
                    pend_exp_diff_q   <= ed_val_c;
                end
            end

            // Pass 2 Pipeline
            p2_s1_valid    <= rd_active_q;
            p2_s2_valid    <= p2_s1_valid;
            p2_s3_valid    <= p2_s2_valid;

            w_valid_o      <= p2_s3_valid;
            w_o            <= p2_s3_valid ? w_next_c     : 16'd0;
            w_tile_start_o <= p2_s3_valid ? p2_s3_tstart : 1'b0;
            w_tile_end_o   <= p2_s3_valid ? p2_s3_tend   : 1'b0;
            w_row_start_o  <= p2_s3_valid ? p2_s3_rstart : 1'b0;
            w_row_end_o    <= p2_s3_valid ? p2_s3_rend   : 1'b0;

            l_valid_q      <= p2_s3_valid;
            l_w_q          <= w_next_c;
            l_tstart_q     <= p2_s3_tstart;
            l_tend_q       <= p2_s3_tend;
            l_rstart_q     <= p2_s3_rstart;
            l_rend_q       <= p2_s3_rend;
            l_rescale_en_q <= p2_s3_rescale_en;
            l_exp_diff_q   <= p2_s3_exp_diff;

            // DSP #2 l_row_acc Rescale Pipeline + l_tile_acc Accumulation
            lmul_s1_v <= 1'b0;
            lmul_s2_v <= lmul_s1_v;
            n1_valid_q <= 1'b0;

            if (l_valid_q) begin
                l_tile_acc_q <= l_tile_next_c;
                if (l_tstart_q && l_rstart_q) begin
                    l_row_acc_q <= 28'd0;
                end else if (l_tstart_q && l_rescale_en_q) begin
                    lmul_s1_v <= 1'b1;
                end
            end

            if (lmul_s2_v) begin
                l_row_acc_q <= lmul_shifted_c;
            end

            if (l_valid_q && l_tend_q) begin
                l_row_acc_q <= l_row_done_c;
                if (l_rend_q) begin
                    n1_valid_q <= 1'b1;
                    n1_l_acc_q <= {4'd0, l_row_done_c};
                end
            end

            // Parallel 2-Lane O_acc DSP Rescaler (DSP #3 & DSP #4)
            ov_s1              <= o_valid_i;
            ov_s2              <= ov_s1;
            o_rescale_valid_o  <= ov_s2;
            o_lane0_rescaled_o <= ol0_sat_c;
            o_lane1_rescaled_o <= ol1_sat_c;

            // Final Normalization Pipeline
            n2_valid_q     <= n1_valid_q;
            n3_valid_q     <= n2_valid_q;
            inv_l_valid_o  <= n3_valid_q;
            inv_l_mant_o   <= recip_rom_c;
            inv_l_rshift_o <= {1'b0, n3_e_q} + 6'd12;
        end

        // Non-reset datapath pipeline registers
        s_s1             <= s_q10_i;
        log2e_s1         <= log2e_q12_i;
        z_prod_s2        <= z_prod_c;
        z_s3             <= z_prod_rnd_c[29:12];

        p2_s1_z          <= z_rd_c;
        p2_s1_m_cur      <= rd_m_cur_q;
        p2_s1_tstart     <= (rd_ptr_q == 5'd0);
        p2_s1_tend       <= (rd_ptr_q == rd_last_idx_q);
        p2_s1_rstart     <= rd_rstart_q && (rd_ptr_q == 5'd0);
        p2_s1_rend       <= rd_rend_q   && (rd_ptr_q == rd_last_idx_q);
        p2_s1_rescale_en <= rd_rescale_en_q;
        p2_s1_exp_diff   <= rd_exp_diff_q;

        p2_s2_k          <= k_c;
        p2_s2_f_idx      <= f_idx_c;
        p2_s2_tstart     <= p2_s1_tstart;
        p2_s2_tend       <= p2_s1_tend;
        p2_s2_rstart     <= p2_s1_rstart;
        p2_s2_rend       <= p2_s1_rend;
        p2_s2_rescale_en <= p2_s1_rescale_en;
        p2_s2_exp_diff   <= p2_s1_exp_diff;

        p2_s3_exp        <= exp_rom_c;
        p2_s3_k          <= p2_s2_k;
        p2_s3_tstart     <= p2_s2_tstart;
        p2_s3_tend       <= p2_s2_tend;
        p2_s3_rstart     <= p2_s2_rstart;
        p2_s3_rend       <= p2_s2_rend;
        p2_s3_rescale_en <= p2_s2_rescale_en;
        p2_s3_exp_diff   <= p2_s2_exp_diff;

        lmul_s1_mant     <= $signed({1'b0, l_mant_c});
        lmul_s1_ed       <= $signed({2'b00, l_exp_diff_q});
        lmul_s1_shsel    <= l_shsel_c;
        lmul_s2_prod     <= lmul_prod_c;
        lmul_s2_shsel    <= lmul_s1_shsel;

        ol0_s1           <= o_lane0_i;
        ol1_s1           <= o_lane1_i;
        oed_s1           <= $signed({2'b00, o_exp_diff_i});
        op0_s2           <= op0_c;
        op1_s2           <= op1_c;

        n2_e_q           <= lod_e_c;
        n2_l_acc_q       <= n1_l_acc_q;
        n3_e_q           <= n2_e_q;
        n3_r_idx_q       <= l_norm_c[30:25];
    end

    // -------------------------------------------------------------------------
    // Formal Verification Properties (SymbiYosys k-induction prove)
    // -------------------------------------------------------------------------
`ifdef FORMAL
    logic f_past_valid;
    logic f_idle_after_rst;

    initial begin
        f_past_valid     = 1'b0;
        f_idle_after_rst = 1'b0;
    end

    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;

        if (!rst_n) begin
            f_idle_after_rst <= 1'b1;
        end else if (valid_i || o_valid_i) begin
            f_idle_after_rst <= 1'b0;
        end

        if (f_past_valid) begin
            // Property 1: 1-cycle synchronous reset clears ALL output & internal valids
            if (!$past(rst_n)) begin
                assert (tile_meta_valid_o == 1'b0);
                assert (rescale_en_o      == 1'b0);
                assert (w_valid_o         == 1'b0);
                assert (o_rescale_valid_o == 1'b0);
                assert (inv_l_valid_o     == 1'b0);
                assert (v_s1              == 1'b0);
                assert (v_s2              == 1'b0);
                assert (v_s3              == 1'b0);
                assert (m1_v_q            == 1'b0);
                assert (m2_v_q            == 1'b0);
                assert (pend_valid_q      == 1'b0);
                assert (rd_active_q       == 1'b0);
                assert (p2_s1_valid       == 1'b0);
                assert (p2_s2_valid       == 1'b0);
                assert (p2_s3_valid       == 1'b0);
                assert (l_valid_q         == 1'b0);
                assert (lmul_s1_v         == 1'b0);
                assert (lmul_s2_v         == 1'b0);
                assert (ov_s1             == 1'b0);
                assert (ov_s2             == 1'b0);
                assert (n1_valid_q        == 1'b0);
                assert (n2_valid_q        == 1'b0);
                assert (n3_valid_q        == 1'b0);
            end

            // Property 2: Valid reciprocal shift is always in [12, 43]
            if (inv_l_valid_o) begin
                assert (inv_l_rshift_o >= 6'd12 && inv_l_rshift_o <= 6'd43);
            end

            // Property 3: 2-lane O_acc DSP rescaler exact 3-cycle pipeline valid shift
            if ($past(rst_n)) begin
                assert (ov_s1             == $past(o_valid_i));
                assert (ov_s2             == $past(ov_s1));
                assert (o_rescale_valid_o == $past(ov_s2));
            end
        end

        // Property 4: Zero phantom outputs while idle after reset (1-inductive)
        if (f_idle_after_rst) begin
            assert (v_s1              == 1'b0);
            assert (v_s2              == 1'b0);
            assert (v_s3              == 1'b0);
            assert (m1_v_q            == 1'b0);
            assert (m2_v_q            == 1'b0);
            assert (pend_valid_q      == 1'b0);
            assert (rd_active_q       == 1'b0);
            assert (p2_s1_valid       == 1'b0);
            assert (p2_s2_valid       == 1'b0);
            assert (p2_s3_valid       == 1'b0);
            assert (l_valid_q         == 1'b0);
            assert (lmul_s1_v         == 1'b0);
            assert (lmul_s2_v         == 1'b0);
            assert (ov_s1             == 1'b0);
            assert (ov_s2             == 1'b0);
            assert (n1_valid_q        == 1'b0);
            assert (n2_valid_q        == 1'b0);
            assert (n3_valid_q        == 1'b0);
            assert (tile_meta_valid_o == 1'b0);
            assert (w_valid_o         == 1'b0);
            assert (o_rescale_valid_o == 1'b0);
            assert (inv_l_valid_o     == 1'b0);
        end
    end
`endif

endmodule

`default_nettype wire
