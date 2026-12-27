// =============================================================================
// sf_shift_flash_attn.sv
// Zero-DSP, Zero-EBR Dual-Anchor Shift-Rescaled FlashAttention Softmax & Rescaler
//
// Features:
//   - TILE_BC = 32, O_GUARD_BITS = 4, continuous II = 1 streaming
//   - 0 DSPs (MULT18X18D == 0), 0 EBRs (DP16KD == 0; 2x32 distributed LUTRAM)
//   - Pass 1 (II=1): 4-term CSD log2(e) -> ping-pong LUTRAM + running tile max
//   - Tile Meta: integer-ceiling M_tile, Whole-Tile V-Skip early abort, or
//     exact power-of-2 rescale dM = clamp(M_tile - M_int, 0, 31)
//   - Pass 2 (II=1): d_q10 = (M_int<<10) - z_j, element-wise skip (k >= tau),
//     32x12b midpoint 2^-f distributed ROM, shift-left O_GUARD_BITS & shift-right k
//     (round-to-nearest), barrel-shifted l_acc accumulation
//   - Final Normalization (0 DSPs): 32-bit Tree LOD + 64x12b 1/m reciprocal ROM
//   - Strict 1-cycle active-low synchronous reset (rst_n) clearing all valids
// =============================================================================

`default_nettype none

module sf_shift_flash_attn #(
    parameter int TILE_BC      = 32,
    parameter int O_GUARD_BITS = 4
) (
    input  wire                clk,
    input  wire                rst_n,

    // Pass 1 streaming score interface (II = 1)
    input  wire                valid_i,
    input  wire signed [15:0]  s_q10_i,
    input  wire                tile_start_i,
    input  wire                tile_end_i,
    input  wire                row_start_i,
    input  wire                row_end_i,
    input  wire        [3:0]   tau_i,

    // Tile metadata output (early V-skip abort / exact power-of-2 O_acc rescale)
    output logic               tile_meta_valid_o,
    output logic               tile_v_skip_o,
    output logic               rescale_en_o,
    output logic       [4:0]   dM_o,

    // Pass 2 streaming weight output (II = 1)
    output logic               w_valid_o,
    output logic       [15:0]  w_o,
    output logic               elem_v_skip_o,
    output logic               w_tile_start_o,
    output logic               w_tile_end_o,
    output logic               w_row_start_o,
    output logic               w_row_end_o,

    // Once-per-row final normalization output (0 DSPs)
    output logic               inv_l_valid_o,
    output logic       [11:0]  inv_l_mant_o,
    output logic       [5:0]   inv_l_rshift_o
);

    // -------------------------------------------------------------------------
    // Distributed ROMs: 32x12b 2^-f (midpoint) & 64x12b 1/m (midpoint)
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

    // -------------------------------------------------------------------------
    // 32-bit Binary Tree Leading-One Detector (0 DSPs, ~3 LUT4 levels)
    // -------------------------------------------------------------------------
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
    // Ping-Pong 2x32 Distributed LUTRAM Tile Score Buffer (0 EBRs!)
    // -------------------------------------------------------------------------
    (* ram_style = "distributed" *)
    logic signed [17:0] z_buf [0:63];

    // -------------------------------------------------------------------------
    // Pass 1 Pipeline Registers (Score Ingest -> CSD log2e -> LUTRAM + Max)
    // -------------------------------------------------------------------------
    // P1S1: Input registration
    logic               v_s1, tstart_s1, tend_s1, rstart_s1, rend_s1;
    logic signed [15:0] s_s1;
    logic        [3:0]  tau_s1;

    // P1S2: Split 4-term CSD log2(e) partial sums
    logic               v_s2, tstart_s2, tend_s2, rstart_s2, rend_s2;
    logic signed [17:0] z_a_s2;
    logic signed [14:0] z_b_s2;
    logic        [3:0]  tau_s2;

    // P1S3: Final z_q10
    logic               v_s3, tstart_s3, tend_s3, rstart_s3, rend_s3;
    logic signed [17:0] z_s3;
    logic        [3:0]  tau_s3;

    // P1S4: LUTRAM write + running tile max state
    logic               wr_bank_q;
    logic        [4:0]  wr_ptr_q;
    logic signed [17:0] z_max_q;
    logic               tile_rstart_q;
    logic        [3:0]  tile_tau_q;

    // Meta stage input latch (fires 1 cycle at end of each tile)
    logic               meta_v_q;
    logic signed [17:0] meta_zmax_q;
    logic        [4:0]  meta_last_idx_q;
    logic               meta_bank_q;
    logic               meta_rstart_q;
    logic               meta_rend_q;
    logic        [3:0]  meta_tau_q;

    // Running row max integer ceiling M_int
    logic signed [8:0]  m_int_q;

    // -------------------------------------------------------------------------
    // Pass 2 Drain Controller + 1-Entry Pending Tile Latch (Zero-Bubble II=1)
    // -------------------------------------------------------------------------
    logic               rd_active_q;
    logic               rd_flush_rend_q;
    logic               rd_bank_q;
    logic        [4:0]  rd_ptr_q;
    logic        [4:0]  rd_last_idx_q;
    logic signed [8:0]  rd_m_int_q;
    logic        [3:0]  rd_tau_q;
    logic               rd_rstart_q;
    logic               rd_rend_q;
    logic               rd_rescale_en_q;
    logic        [4:0]  rd_dm_q;

    // 1-entry pending tile descriptor (only used if a partial tile finishes early)
    logic               pend_valid_q;
    logic               pend_v_skip_q;
    logic               pend_bank_q;
    logic        [4:0]  pend_last_idx_q;
    logic signed [8:0]  pend_m_int_q;
    logic        [3:0]  pend_tau_q;
    logic               pend_rstart_q;
    logic               pend_rend_q;
    logic               pend_rescale_en_q;
    logic        [4:0]  pend_dm_q;

    // -------------------------------------------------------------------------
    // Pass 2 Pipeline Registers (LUTRAM Rd -> d_q10 -> ROM -> Shift -> l_acc)
    // -------------------------------------------------------------------------
    // P2S1: Registered LUTRAM read data
    logic               p2_s1_valid;
    logic               p2_s1_flush_rend;
    logic signed [17:0] p2_s1_z;
    logic signed [8:0]  p2_s1_m_int;
    logic        [3:0]  p2_s1_tau;
    logic               p2_s1_tstart, p2_s1_tend, p2_s1_rstart, p2_s1_rend;
    logic               p2_s1_rescale_en;
    logic        [4:0]  p2_s1_dm;

    // P2S2: d_q10 -> k, f_idx, elem_skip
    logic               p2_s2_valid;
    logic               p2_s2_flush_rend;
    logic        [7:0]  p2_s2_k;
    logic        [4:0]  p2_s2_f_idx;
    logic               p2_s2_skip;
    logic               p2_s2_tstart, p2_s2_tend, p2_s2_rstart, p2_s2_rend;
    logic               p2_s2_rescale_en;
    logic        [4:0]  p2_s2_dm;

    // P2S3: 32x12b exp_lut output
    logic               p2_s3_valid;
    logic               p2_s3_flush_rend;
    logic        [11:0] p2_s3_exp;
    logic        [7:0]  p2_s3_k;
    logic               p2_s3_skip;
    logic               p2_s3_tstart, p2_s3_tend, p2_s3_rstart, p2_s3_rend;
    logic               p2_s3_rescale_en;
    logic        [4:0]  p2_s3_dm;

    // P2S4: Registered w_o + aligned l_acc control
    logic               l_valid_q;
    logic               l_flush_rend_q;
    logic        [15:0] l_w_q;
    logic               l_tstart_q, l_tend_q, l_rstart_q, l_rend_q;
    logic               l_rescale_en_q;
    logic        [4:0]  l_dm_q;

    // P2S5: Split per-tile accumulator (21b) + row accumulator (32b) + 2-stage barrel shifter
    logic        [20:0] l_tile_acc_q;
    logic        [31:0] l_row_acc_q;
    logic               l_add_v_q;
    logic               l_add_rend_q;
    logic               lsh_s1_v_q;
    logic        [4:0]  lsh_s1_dm_q;
    logic               lsh_s2_v_q;
    logic        [31:0] lsh_s2_val_q;
    logic        [2:0]  lsh_s2_rem_q;
    logic               lsh_s2_rbit_q;

    // -------------------------------------------------------------------------
    // Once-Per-Row Final Normalization Pipeline (N1: Capture -> N2: LOD -> N3: Shift -> Out: ROM)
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
    // Combinational Datapath: Pass 1 CSD log2(e)
    // -------------------------------------------------------------------------
    logic signed [17:0] s_ext_c;
    logic signed [17:0] z_a_c;
    logic signed [14:0] z_b_c;
    logic signed [17:0] z_sum_c;

    assign s_ext_c = {{2{s_s1[15]}}, s_s1};
    assign z_a_c   = s_ext_c + (s_ext_c >>> 1);
    assign z_b_c   = $signed({{4{s_ext_c[17]}}, s_ext_c[17:7]})
                   - $signed({s_ext_c[17], s_ext_c[17:4]})
                   - $signed({{6{s_ext_c[17]}}, s_ext_c[17:9]});
    assign z_sum_c = z_a_s2 + {{3{z_b_s2[14]}}, z_b_s2};

    // Pass 1 write pointer & running tile max
    logic        [4:0]  wr_ptr_cur_c;
    logic signed [17:0] z_max_cur_c;
    logic               tile_rstart_cur_c;
    logic        [3:0]  tile_tau_cur_c;

    assign wr_ptr_cur_c      = tstart_s3 ? 5'd0 : (wr_ptr_q + 5'd1);
    assign z_max_cur_c       = tstart_s3 ? z_s3 : ((z_s3 > z_max_q) ? z_s3 : z_max_q);
    assign tile_rstart_cur_c = tstart_s3 ? rstart_s3 : tile_rstart_q;
    assign tile_tau_cur_c    = tstart_s3 ? tau_s3    : tile_tau_q;

    // -------------------------------------------------------------------------
    // Combinational Datapath: Tile Meta Decision (M_tile, Skip, Rescale, dM)
    // -------------------------------------------------------------------------
    logic signed [17:0] zmax_ceil_sum_c;
    logic signed [8:0]  m_tile_c;
    logic signed [9:0]  diff_old_new_c;
    logic signed [9:0]  diff_new_old_c;
    logic               tile_v_skip_c;
    logic               rescale_en_c;
    logic        [4:0]  dm_c;
    logic signed [8:0]  m_int_next_c;

    assign zmax_ceil_sum_c = meta_zmax_q + 18'sd1023;
    assign m_tile_c        = {zmax_ceil_sum_c[17], zmax_ceil_sum_c[17:10]};
    assign diff_old_new_c  = {m_int_q[8], m_int_q} - {m_tile_c[8], m_tile_c};
    assign diff_new_old_c  = {m_tile_c[8], m_tile_c} - {m_int_q[8], m_int_q};

    always_comb begin
        tile_v_skip_c = 1'b0;
        rescale_en_c  = 1'b0;
        dm_c          = 5'd0;
        m_int_next_c  = m_int_q;

        if (meta_rstart_q) begin
            tile_v_skip_c = 1'b0;
            rescale_en_c  = 1'b0;
            dm_c          = 5'd0;
            m_int_next_c  = m_tile_c;
        end else if (diff_old_new_c >= $signed({6'd0, meta_tau_q})) begin
            tile_v_skip_c = 1'b1;
            rescale_en_c  = 1'b0;
            dm_c          = 5'd0;
            m_int_next_c  = m_int_q;
        end else if (m_tile_c > m_int_q) begin
            tile_v_skip_c = 1'b0;
            rescale_en_c  = 1'b1;
            dm_c          = (diff_new_old_c > 10'sd31) ? 5'd31 : diff_new_old_c[4:0];
            m_int_next_c  = m_tile_c;
        end else begin
            tile_v_skip_c = 1'b0;
            rescale_en_c  = 1'b0;
            dm_c          = 5'd0;
            m_int_next_c  = m_int_q;
        end
    end

    // -------------------------------------------------------------------------
    // Combinational Datapath: Pass 2 (d_q10 -> exp_lut -> barrel shift -> w_o)
    // -------------------------------------------------------------------------
    logic signed [17:0] z_rd_c;
    assign z_rd_c = z_buf[{rd_bank_q, rd_ptr_q}];

    logic signed [19:0] d_q10_raw_c;
    logic        [17:0] d_q10_pos_c;
    logic        [7:0]  k_c;
    logic        [4:0]  f_idx_c;
    logic               elem_skip_c;

    assign d_q10_raw_c = $signed({p2_s1_m_int[8], p2_s1_m_int, 10'd0})
                       - $signed({{2{p2_s1_z[17]}}, p2_s1_z});
    assign d_q10_pos_c = d_q10_raw_c[19] ? 18'd0 : d_q10_raw_c[17:0];
    assign k_c         = d_q10_pos_c[17:10];
    assign f_idx_c     = d_q10_pos_c[9:5];
    assign elem_skip_c = (k_c >= {4'd0, p2_s1_tau});

    logic [11:0] exp_rom_c;
    assign exp_rom_c = exp2_frac_lut(p2_s2_f_idx);

    // Barrel shift w_raw = (exp << O_GUARD_BITS) >> k with round-to-nearest
    logic [15:0] w_raw_c;
    logic [15:0] w_shifted_c;
    logic        w_round_bit_c;
    logic [15:0] w_next_c;

    assign w_raw_c = {p2_s3_exp, {O_GUARD_BITS{1'b0}}};

    always_comb begin
        if (p2_s3_skip || (p2_s3_k >= 8'd16)) begin
            w_shifted_c   = 16'd0;
            w_round_bit_c = 1'b0;
            w_next_c      = 16'd0;
        end else if (p2_s3_k[3:0] == 4'd0) begin
            w_shifted_c   = w_raw_c;
            w_round_bit_c = 1'b0;
            w_next_c      = w_raw_c;
        end else begin
            w_shifted_c   = w_raw_c >> p2_s3_k[3:0];
            w_round_bit_c = w_raw_c[p2_s3_k[3:0] - 4'd1];
            w_next_c      = w_shifted_c + {15'd0, w_round_bit_c};
        end
    end

    // -------------------------------------------------------------------------
    // Combinational Datapath: Split l_tile_acc + l_row_acc + 2-Stage Barrel Shift
    // -------------------------------------------------------------------------
    logic [20:0] l_tile_next_c;
    logic [31:0] l_row_sum_c;
    logic [31:0] lsh_coarse_c;
    logic        lsh_rbit_c;
    logic [31:0] lsh_final_c;

    assign l_tile_next_c = l_tstart_q ? {5'd0, l_w_q} : (l_tile_acc_q + {5'd0, l_w_q});
    assign l_row_sum_c   = l_row_acc_q + {11'd0, l_tile_acc_q};

    always_comb begin
        case (lsh_s1_dm_q[4:3])
            2'd3:    lsh_coarse_c = {24'd0, l_row_acc_q[31:24]};
            2'd2:    lsh_coarse_c = {16'd0, l_row_acc_q[31:16]};
            2'd1:    lsh_coarse_c = {8'd0,  l_row_acc_q[31:8]};
            default: lsh_coarse_c = l_row_acc_q;
        endcase
    end
    assign lsh_rbit_c  = (lsh_s1_dm_q == 5'd0) ? 1'b0 : l_row_acc_q[lsh_s1_dm_q - 5'd1];
    assign lsh_final_c = (lsh_s2_val_q >> lsh_s2_rem_q) + {31'd0, lsh_s2_rbit_q};

    // -------------------------------------------------------------------------
    // Combinational Datapath: Final Normalization (LOD -> Left Shift -> ROM)
    // -------------------------------------------------------------------------
    logic [4:0]  lod_e_c;
    logic [4:0]  norm_lshift_c;
    logic [31:0] l_norm_c;
    logic [11:0] recip_rom_c;

    assign lod_e_c       = tree_lod32(n1_l_acc_q);
    assign norm_lshift_c = 5'd31 - n2_e_q;
    assign l_norm_c      = n2_l_acc_q << norm_lshift_c;
    assign recip_rom_c   = recip_mant_lut(n3_r_idx_q);

    // -------------------------------------------------------------------------
    // Pass 2 Launch Control Helper
    // -------------------------------------------------------------------------
    logic rd_finishing_c;
    logic rd_free_next_c;

    assign rd_finishing_c = rd_active_q && (rd_ptr_q == rd_last_idx_q);
    assign rd_free_next_c = !rd_active_q || rd_finishing_c;

    // -------------------------------------------------------------------------
    // Sequential Logic (1-Cycle Synchronous Reset on ALL Valids & State!)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            // Pass 1 valids & state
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
            tile_tau_q        <= 4'd0;

            // Meta stage & outputs
            meta_v_q          <= 1'b0;
            meta_rstart_q     <= 1'b0;
            meta_rend_q       <= 1'b0;
            m_int_q           <= 9'sd0;
            tile_meta_valid_o <= 1'b0;
            tile_v_skip_o     <= 1'b0;
            rescale_en_o      <= 1'b0;
            dM_o              <= 5'd0;

            // Pass 2 drain & pending latch
            rd_active_q       <= 1'b0;
            rd_flush_rend_q   <= 1'b0;
            rd_ptr_q          <= 5'd0;
            rd_last_idx_q     <= 5'd0;
            rd_bank_q         <= 1'b0;
            rd_rstart_q       <= 1'b0;
            rd_rend_q         <= 1'b0;
            rd_rescale_en_q   <= 1'b0;
            rd_dm_q           <= 5'd0;
            pend_valid_q      <= 1'b0;
            pend_v_skip_q     <= 1'b0;
            pend_rstart_q     <= 1'b0;
            pend_rend_q       <= 1'b0;
            pend_rescale_en_q <= 1'b0;
            pend_dm_q         <= 5'd0;

            // Pass 2 pipeline valids & outputs
            p2_s1_valid       <= 1'b0;
            p2_s1_flush_rend  <= 1'b0;
            p2_s2_valid       <= 1'b0;
            p2_s2_flush_rend  <= 1'b0;
            p2_s3_valid       <= 1'b0;
            p2_s3_flush_rend  <= 1'b0;
            w_valid_o         <= 1'b0;
            w_o               <= 16'd0;
            elem_v_skip_o     <= 1'b0;
            w_tile_start_o    <= 1'b0;
            w_tile_end_o      <= 1'b0;
            w_row_start_o     <= 1'b0;
            w_row_end_o       <= 1'b0;

            // l_acc & Final Normalization valids & outputs
            l_valid_q         <= 1'b0;
            l_flush_rend_q    <= 1'b0;
            l_w_q             <= 16'd0;
            l_tstart_q        <= 1'b0;
            l_tend_q          <= 1'b0;
            l_rstart_q        <= 1'b0;
            l_rend_q          <= 1'b0;
            l_rescale_en_q    <= 1'b0;
            l_dm_q            <= 5'd0;
            l_tile_acc_q      <= 21'd0;
            l_row_acc_q       <= 32'd0;
            l_add_v_q         <= 1'b0;
            l_add_rend_q      <= 1'b0;
            lsh_s1_v_q        <= 1'b0;
            lsh_s1_dm_q       <= 5'd0;
            lsh_s2_v_q        <= 1'b0;
            lsh_s2_val_q      <= 32'd0;
            lsh_s2_rem_q      <= 3'd0;
            lsh_s2_rbit_q     <= 1'b0;
            n1_valid_q        <= 1'b0;
            n2_valid_q        <= 1'b0;
            n3_valid_q        <= 1'b0;
            inv_l_valid_o     <= 1'b0;
            inv_l_mant_o      <= 12'd0;
            inv_l_rshift_o    <= 6'd12;
        end else begin
            // -----------------------------------------------------------------
            // Pass 1 Pipeline
            // -----------------------------------------------------------------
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

            // P1S4: LUTRAM write & running max
            if (v_s3) begin
                z_buf[{wr_bank_q, wr_ptr_cur_c}] <= z_s3;
                wr_ptr_q      <= wr_ptr_cur_c;
                z_max_q       <= z_max_cur_c;
                tile_rstart_q <= tile_rstart_cur_c;
                tile_tau_q    <= tile_tau_cur_c;
                if (tend_s3) begin
                    meta_v_q        <= 1'b1;
                    meta_zmax_q     <= z_max_cur_c;
                    meta_last_idx_q <= wr_ptr_cur_c;
                    meta_bank_q     <= wr_bank_q;
                    meta_rstart_q   <= tile_rstart_cur_c;
                    meta_rend_q     <= rend_s3;
                    meta_tau_q      <= tile_tau_cur_c;
                    wr_bank_q       <= ~wr_bank_q;
                end else begin
                    meta_v_q        <= 1'b0;
                end
            end else begin
                meta_v_q <= 1'b0;
            end

            // -----------------------------------------------------------------
            // Tile Meta Decision Output & M_int Update
            // -----------------------------------------------------------------
            tile_meta_valid_o <= meta_v_q;
            tile_v_skip_o     <= meta_v_q ? tile_v_skip_c : 1'b0;
            rescale_en_o      <= meta_v_q ? rescale_en_c  : 1'b0;
            dM_o              <= meta_v_q ? dm_c          : 5'd0;
            if (meta_v_q) begin
                m_int_q <= m_int_next_c;
            end

            // -----------------------------------------------------------------
            // Pass 2 Drain & 1-Entry Pending Queue
            // -----------------------------------------------------------------
            rd_flush_rend_q <= 1'b0;
            if (rd_free_next_c) begin
                if (pend_valid_q) begin
                    // Launch pending tile
                    if (pend_v_skip_q) begin
                        rd_active_q     <= 1'b0;
                        rd_flush_rend_q <= pend_rend_q;
                    end else begin
                        rd_active_q     <= 1'b1;
                        rd_bank_q       <= pend_bank_q;
                        rd_ptr_q        <= 5'd0;
                        rd_last_idx_q   <= pend_last_idx_q;
                        rd_m_int_q      <= pend_m_int_q;
                        rd_tau_q        <= pend_tau_q;
                        rd_rstart_q     <= pend_rstart_q;
                        rd_rend_q       <= pend_rend_q;
                        rd_rescale_en_q <= pend_rescale_en_q;
                        rd_dm_q         <= pend_dm_q;
                    end
                    // Simultaneously accept new meta tile into pending if present
                    if (meta_v_q) begin
                        pend_valid_q      <= 1'b1;
                        pend_v_skip_q     <= tile_v_skip_c;
                        pend_bank_q       <= meta_bank_q;
                        pend_last_idx_q   <= meta_last_idx_q;
                        pend_m_int_q      <= m_int_next_c;
                        pend_tau_q        <= meta_tau_q;
                        pend_rstart_q     <= meta_rstart_q;
                        pend_rend_q       <= meta_rend_q;
                        pend_rescale_en_q <= rescale_en_c;
                        pend_dm_q         <= dm_c;
                    end else begin
                        pend_valid_q <= 1'b0;
                    end
                end else if (meta_v_q) begin
                    // Launch incoming meta tile directly (0-bubble II=1 path!)
                    if (tile_v_skip_c) begin
                        rd_active_q     <= 1'b0;
                        rd_flush_rend_q <= meta_rend_q;
                    end else begin
                        rd_active_q     <= 1'b1;
                        rd_bank_q       <= meta_bank_q;
                        rd_ptr_q        <= 5'd0;
                        rd_last_idx_q   <= meta_last_idx_q;
                        rd_m_int_q      <= m_int_next_c;
                        rd_tau_q        <= meta_tau_q;
                        rd_rstart_q     <= meta_rstart_q;
                        rd_rend_q       <= meta_rend_q;
                        rd_rescale_en_q <= rescale_en_c;
                        rd_dm_q         <= dm_c;
                    end
                end else begin
                    rd_active_q <= 1'b0;
                end
            end else begin
                // Continue active drain
                rd_ptr_q <= rd_ptr_q + 5'd1;
                if (meta_v_q) begin
                    pend_valid_q      <= 1'b1;
                    pend_v_skip_q     <= tile_v_skip_c;
                    pend_bank_q       <= meta_bank_q;
                    pend_last_idx_q   <= meta_last_idx_q;
                    pend_m_int_q      <= m_int_next_c;
                    pend_tau_q        <= meta_tau_q;
                    pend_rstart_q     <= meta_rstart_q;
                    pend_rend_q       <= meta_rend_q;
                    pend_rescale_en_q <= rescale_en_c;
                    pend_dm_q         <= dm_c;
                end
            end

            // -----------------------------------------------------------------
            // Pass 2 Pipeline Stages (P2S1 -> P2S2 -> P2S3 -> Out + l_acc)
            // -----------------------------------------------------------------
            p2_s1_valid      <= rd_active_q;
            p2_s1_flush_rend <= rd_flush_rend_q;

            p2_s2_valid      <= p2_s1_valid;
            p2_s2_flush_rend <= p2_s1_flush_rend;

            p2_s3_valid      <= p2_s2_valid;
            p2_s3_flush_rend <= p2_s2_flush_rend;

            // P2S4: Weight output stage
            w_valid_o        <= p2_s3_valid;
            w_o              <= p2_s3_valid ? w_next_c : 16'd0;
            elem_v_skip_o    <= p2_s3_valid ? p2_s3_skip : 1'b0;
            w_tile_start_o   <= p2_s3_valid ? p2_s3_tstart : 1'b0;
            w_tile_end_o     <= p2_s3_valid ? p2_s3_tend   : 1'b0;
            w_row_start_o    <= p2_s3_valid ? p2_s3_rstart : 1'b0;
            w_row_end_o      <= p2_s3_valid ? p2_s3_rend   : 1'b0;

            l_valid_q        <= p2_s3_valid;
            l_flush_rend_q   <= p2_s3_flush_rend;
            l_w_q            <= w_next_c;
            l_tstart_q       <= p2_s3_tstart;
            l_tend_q         <= p2_s3_tend;
            l_rstart_q       <= p2_s3_rstart;
            l_rend_q         <= p2_s3_rend;
            l_rescale_en_q   <= p2_s3_rescale_en;
            l_dm_q           <= p2_s3_dm;

            // P2S5: Split l_tile_acc (21b) + l_row_acc (32b) + 2-Stage Barrel Shifter
            l_add_v_q    <= 1'b0;
            l_add_rend_q <= 1'b0;
            lsh_s1_v_q   <= 1'b0;
            lsh_s2_v_q   <= lsh_s1_v_q;
            n1_valid_q   <= 1'b0;

            if (l_valid_q) begin
                l_tile_acc_q <= l_tile_next_c;
                if (l_tend_q) begin
                    l_add_v_q    <= 1'b1;
                    l_add_rend_q <= l_rend_q;
                end
                if (l_tstart_q && !l_rstart_q && l_rescale_en_q) begin
                    lsh_s1_v_q  <= 1'b1;
                    lsh_s1_dm_q <= l_dm_q;
                end
            end

            // Stage 1 -> Stage 2 of 32-bit barrel shifter
            if (lsh_s1_v_q) begin
                lsh_s2_val_q  <= lsh_coarse_c;
                lsh_s2_rem_q  <= lsh_s1_dm_q[2:0];
                lsh_s2_rbit_q <= lsh_rbit_c;
            end

            // Update l_row_acc_q: new-row clear takes priority on first element of new row
            if (l_valid_q && l_tstart_q && l_rstart_q) begin
                l_row_acc_q <= 32'd0;
            end else if (l_add_v_q) begin
                l_row_acc_q <= l_row_sum_c;
            end else if (lsh_s2_v_q) begin
                l_row_acc_q <= lsh_final_c;
            end

            // Trigger Final Normalization on row_end (normal tile or skipped end-of-row tile)
            if (l_add_v_q && l_add_rend_q) begin
                n1_valid_q <= 1'b1;
                n1_l_acc_q <= l_row_sum_c;
            end else if (l_flush_rend_q) begin
                n1_valid_q <= 1'b1;
                n1_l_acc_q <= l_add_v_q ? l_row_sum_c : l_row_acc_q;
            end

            // Final Normalization Pipeline (N1 -> N2 -> N3 -> Out)
            n2_valid_q     <= n1_valid_q;
            n3_valid_q     <= n2_valid_q;
            inv_l_valid_o  <= n3_valid_q;
            inv_l_mant_o   <= recip_rom_c;
            inv_l_rshift_o <= {1'b0, n3_e_q} + 6'd12;
        end

        // Non-reset datapath pipeline registers (keeps FF reset fanout minimal)
        s_s1             <= s_q10_i;
        tau_s1           <= tau_i;

        z_a_s2           <= z_a_c;
        z_b_s2           <= z_b_c;
        tau_s2           <= tau_s1;

        z_s3             <= z_sum_c;
        tau_s3           <= tau_s2;

        p2_s1_z          <= z_rd_c;
        p2_s1_m_int      <= rd_m_int_q;
        p2_s1_tau        <= rd_tau_q;
        p2_s1_tstart     <= (rd_ptr_q == 5'd0);
        p2_s1_tend       <= (rd_ptr_q == rd_last_idx_q);
        p2_s1_rstart     <= rd_rstart_q && (rd_ptr_q == 5'd0);
        p2_s1_rend       <= rd_rend_q   && (rd_ptr_q == rd_last_idx_q);
        p2_s1_rescale_en <= rd_rescale_en_q;
        p2_s1_dm         <= rd_dm_q;

        p2_s2_k          <= k_c;
        p2_s2_f_idx      <= f_idx_c;
        p2_s2_skip       <= elem_skip_c;
        p2_s2_tstart     <= p2_s1_tstart;
        p2_s2_tend       <= p2_s1_tend;
        p2_s2_rstart     <= p2_s1_rstart;
        p2_s2_rend       <= p2_s1_rend;
        p2_s2_rescale_en <= p2_s1_rescale_en;
        p2_s2_dm         <= p2_s1_dm;

        p2_s3_exp        <= exp_rom_c;
        p2_s3_k          <= p2_s2_k;
        p2_s3_skip       <= p2_s2_skip;
        p2_s3_tstart     <= p2_s2_tstart;
        p2_s3_tend       <= p2_s2_tend;
        p2_s3_rstart     <= p2_s2_rstart;
        p2_s3_rend       <= p2_s2_rend;
        p2_s3_rescale_en <= p2_s2_rescale_en;
        p2_s3_dm         <= p2_s2_dm;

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
        end else if (valid_i) begin
            f_idle_after_rst <= 1'b0;
        end

        if (f_past_valid) begin
            // Property 1: 1-cycle synchronous reset clears ALL outputs & internal valids immediately
            if (!$past(rst_n)) begin
                assert (tile_meta_valid_o == 1'b0);
                assert (tile_v_skip_o     == 1'b0);
                assert (rescale_en_o      == 1'b0);
                assert (w_valid_o         == 1'b0);
                assert (elem_v_skip_o     == 1'b0);
                assert (inv_l_valid_o     == 1'b0);
                assert (v_s1              == 1'b0);
                assert (v_s2              == 1'b0);
                assert (v_s3              == 1'b0);
                assert (meta_v_q          == 1'b0);
                assert (pend_valid_q      == 1'b0);
                assert (rd_active_q       == 1'b0);
                assert (rd_flush_rend_q   == 1'b0);
                assert (p2_s1_valid       == 1'b0);
                assert (p2_s2_valid       == 1'b0);
                assert (p2_s3_valid       == 1'b0);
                assert (l_valid_q         == 1'b0);
                assert (l_add_v_q         == 1'b0);
                assert (lsh_s1_v_q        == 1'b0);
                assert (lsh_s2_v_q        == 1'b0);
                assert (n1_valid_q        == 1'b0);
                assert (n2_valid_q        == 1'b0);
                assert (n3_valid_q        == 1'b0);
            end

            // Property 2: Tile-skip and Rescale mutual exclusion invariant
            if (tile_meta_valid_o) begin
                assert (!(tile_v_skip_o && rescale_en_o));
            end
            assert (!(tile_v_skip_o && rescale_en_o));

            // Property 3: Element-wise V-skip guarantees zero weight
            if (w_valid_o && elem_v_skip_o) begin
                assert (w_o == 16'd0);
            end

            // Property 4: Valid reciprocal shift is always in [12, 43]
            if (inv_l_valid_o) begin
                assert (inv_l_rshift_o >= 6'd12 && inv_l_rshift_o <= 6'd43);
            end
        end

        // Property 5: Zero phantom outputs while idle after reset (1-inductive)
        if (f_idle_after_rst) begin
            assert (v_s1              == 1'b0);
            assert (v_s2              == 1'b0);
            assert (v_s3              == 1'b0);
            assert (meta_v_q          == 1'b0);
            assert (pend_valid_q      == 1'b0);
            assert (rd_active_q       == 1'b0);
            assert (rd_flush_rend_q   == 1'b0);
            assert (p2_s1_valid       == 1'b0);
            assert (p2_s1_flush_rend  == 1'b0);
            assert (p2_s2_valid       == 1'b0);
            assert (p2_s2_flush_rend  == 1'b0);
            assert (p2_s3_valid       == 1'b0);
            assert (p2_s3_flush_rend  == 1'b0);
            assert (l_valid_q         == 1'b0);
            assert (l_flush_rend_q    == 1'b0);
            assert (l_add_v_q         == 1'b0);
            assert (lsh_s1_v_q        == 1'b0);
            assert (lsh_s2_v_q        == 1'b0);
            assert (n1_valid_q        == 1'b0);
            assert (n2_valid_q        == 1'b0);
            assert (n3_valid_q        == 1'b0);
            assert (tile_meta_valid_o == 1'b0);
            assert (w_valid_o         == 1'b0);
            assert (inv_l_valid_o     == 1'b0);
        end
    end
`endif

endmodule

`default_nettype wire
