// =============================================================================
// sf_flash_attn_core.sv
// Dual-Anchor Shift-Rescaled FlashAttention Softmax & Rescaler Engine
// (Unified Top Submodule)
//
// Physically shares with sibling engines in sf_unified_nongemm_top:
//   - Final Normalization 32b Tree LOD + 32b Barrel Shifter + 192x12b LUT
//     (shared via sf_shared_lod_rom with Deferred RMSNorm)
//   - Pass 2 streaming weight output registers (shared unified top output bus)
//
// Preserves exact cycle-for-cycle & bit-for-bit behavior, 0 DSPs, 0 EBRs.
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

module sf_flash_attn_core #(
    parameter int TILE_BC      = 32,
    parameter int O_GUARD_BITS = 4
) (
    input  wire                clk,
    input  wire                rst_n,

    // Pass 1 streaming score interface (II = 1)
    input  wire                valid_i,
    input  wire  signed [15:0] s_q10_i,
    input  wire                tile_start_i,
    input  wire                tile_end_i,
    input  wire                row_start_i,
    input  wire                row_end_i,
    input  wire         [3:0]  tau_i,

    // Tile metadata output (early V-skip abort / exact power-of-2 O_acc rescale)
    output logic               tile_meta_valid_o,
    output logic               tile_v_skip_o,
    output logic               rescale_en_o,
    output logic        [4:0]  dM_o,

    // Pass 2 combinational weight stage -> unified top output registers
    // w_flags_c_o = {w_row_end, w_row_start, w_tile_end, w_tile_start, elem_v_skip}
    output logic               w_valid_c_o,
    output logic        [15:0] w_next_c_o,
    output logic        [4:0]  w_flags_c_o,

    // Registered N1 row-sum output -> sf_shared_lod_rom
    output logic               lod_valid_o,
    output logic        [31:0] lod_val_o
`ifdef FORMAL
    , output logic             f_pipe_empty_o
`endif
);

    // -------------------------------------------------------------------------
    // Distributed ROM: 32x12b 2^-f (midpoint-centered)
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

    // -------------------------------------------------------------------------
    // Ping-Pong 2x32 Distributed LUTRAM Tile Score Buffer (0 EBRs!)
    // -------------------------------------------------------------------------
    (* ram_style = "distributed" *)
    logic signed [17:0] z_buf [0:63];

    // -------------------------------------------------------------------------
    // Pass 1 Pipeline Registers (Score Ingest -> CSD log2e -> LUTRAM + Max)
    // -------------------------------------------------------------------------
    logic               v_s1, tstart_s1, tend_s1, rstart_s1, rend_s1;
    logic signed [15:0] s_s1;
    logic        [3:0]  tau_s1;

    logic               v_s2, tstart_s2, tend_s2, rstart_s2, rend_s2;
    logic signed [17:0] z_a_s2;
    logic signed [14:0] z_b_s2;
    logic        [3:0]  tau_s2;

    logic               v_s3, tstart_s3, tend_s3, rstart_s3, rend_s3;
    logic signed [17:0] z_s3;
    logic        [3:0]  tau_s3;

    logic               wr_bank_q;
    logic        [4:0]  wr_ptr_q;
    logic signed [17:0] z_max_q;
    logic               tile_rstart_q;
    logic        [3:0]  tile_tau_q;

    logic               meta_v_q;
    logic signed [17:0] meta_zmax_q;
    logic        [4:0]  meta_last_idx_q;
    logic               meta_bank_q;
    logic               meta_rstart_q;
    logic               meta_rend_q;
    logic        [3:0]  meta_tau_q;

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
    logic               p2_s1_valid;
    logic               p2_s1_flush_rend;
    logic signed [17:0] p2_s1_z;
    logic signed [8:0]  p2_s1_m_int;
    logic        [3:0]  p2_s1_tau;
    logic               p2_s1_tstart, p2_s1_tend, p2_s1_rstart, p2_s1_rend;
    logic               p2_s1_rescale_en;
    logic        [4:0]  p2_s1_dm;

    logic               p2_s2_valid;
    logic               p2_s2_flush_rend;
    logic        [7:0]  p2_s2_k;
    logic        [4:0]  p2_s2_f_idx;
    logic               p2_s2_skip;
    logic               p2_s2_tstart, p2_s2_tend, p2_s2_rstart, p2_s2_rend;
    logic               p2_s2_rescale_en;
    logic        [4:0]  p2_s2_dm;

    logic               p2_s3_valid;
    logic               p2_s3_flush_rend;
    logic        [11:0] p2_s3_exp;
    logic        [7:0]  p2_s3_k;
    logic               p2_s3_skip;
    logic               p2_s3_tstart, p2_s3_tend, p2_s3_rstart, p2_s3_rend;
    logic               p2_s3_rescale_en;
    logic        [4:0]  p2_s3_dm;

    // P2S4: Internal aligned l_acc feed registers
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

    // N1 Capture register -> feeds sf_shared_lod_rom
    logic               n1_valid_q;
    logic        [31:0] n1_l_acc_q;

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

    // Expose combinational Pass 2 weight stage to unified top output registers
    assign w_valid_c_o = p2_s3_valid;
    assign w_next_c_o  = w_next_c;
    assign w_flags_c_o = {p2_s3_rend, p2_s3_rstart, p2_s3_tend, p2_s3_tstart, p2_s3_skip};

    // Expose N1 captured row sum to sf_shared_lod_rom
    assign lod_valid_o = n1_valid_q;
    assign lod_val_o   = n1_l_acc_q;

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

    logic rd_finishing_c;
    logic rd_free_next_c;

    assign rd_finishing_c = rd_active_q && (rd_ptr_q == rd_last_idx_q);
    assign rd_free_next_c = !rd_active_q || rd_finishing_c;

    // -------------------------------------------------------------------------
    // Sequential Logic (1-Cycle Synchronous Reset on ALL Valids & State!)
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
            tile_tau_q        <= 4'd0;

            meta_v_q          <= 1'b0;
            meta_rstart_q     <= 1'b0;
            meta_rend_q       <= 1'b0;
            m_int_q           <= 9'sd0;
            tile_meta_valid_o <= 1'b0;
            tile_v_skip_o     <= 1'b0;
            rescale_en_o      <= 1'b0;
            dM_o              <= 5'd0;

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

            p2_s1_valid       <= 1'b0;
            p2_s1_flush_rend  <= 1'b0;
            p2_s2_valid       <= 1'b0;
            p2_s2_flush_rend  <= 1'b0;
            p2_s3_valid       <= 1'b0;
            p2_s3_flush_rend  <= 1'b0;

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

            // Tile Meta Decision Output & M_int Update
            tile_meta_valid_o <= meta_v_q;
            tile_v_skip_o     <= meta_v_q ? tile_v_skip_c : 1'b0;
            rescale_en_o      <= meta_v_q ? rescale_en_c  : 1'b0;
            dM_o              <= meta_v_q ? dm_c          : 5'd0;
            if (meta_v_q) begin
                m_int_q <= m_int_next_c;
            end

            // Pass 2 Drain & 1-Entry Pending Queue
            rd_flush_rend_q <= 1'b0;
            if (rd_free_next_c) begin
                if (pend_valid_q) begin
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

            // Pass 2 Pipeline Stages
            p2_s1_valid      <= rd_active_q;
            p2_s1_flush_rend <= rd_flush_rend_q;

            p2_s2_valid      <= p2_s1_valid;
            p2_s2_flush_rend <= p2_s1_flush_rend;

            p2_s3_valid      <= p2_s2_valid;
            p2_s3_flush_rend <= p2_s2_flush_rend;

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

            if (lsh_s1_v_q) begin
                lsh_s2_val_q  <= lsh_coarse_c;
                lsh_s2_rem_q  <= lsh_s1_dm_q[2:0];
                lsh_s2_rbit_q <= lsh_rbit_c;
            end

            if (l_valid_q && l_tstart_q && l_rstart_q) begin
                l_row_acc_q <= 32'd0;
            end else if (l_add_v_q) begin
                l_row_acc_q <= l_row_sum_c;
            end else if (lsh_s2_v_q) begin
                l_row_acc_q <= lsh_final_c;
            end

            if (l_add_v_q && l_add_rend_q) begin
                n1_valid_q <= 1'b1;
                n1_l_acc_q <= l_row_sum_c;
            end else if (l_flush_rend_q) begin
                n1_valid_q <= 1'b1;
                n1_l_acc_q <= l_add_v_q ? l_row_sum_c : l_row_acc_q;
            end
        end

        // Non-reset datapath pipeline registers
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
    end

`ifdef FORMAL
    assign f_pipe_empty_o = (~v_s1) & (~v_s2) & (~v_s3) & (~meta_v_q) &
                            (~pend_valid_q) & (~rd_active_q) & (~rd_flush_rend_q) &
                            (~p2_s1_valid) & (~p2_s1_flush_rend) &
                            (~p2_s2_valid) & (~p2_s2_flush_rend) &
                            (~p2_s3_valid) & (~p2_s3_flush_rend) &
                            (~l_valid_q) & (~l_flush_rend_q) &
                            (~l_add_v_q) & (~lsh_s1_v_q) & (~lsh_s2_v_q) &
                            (~n1_valid_q) & (~tile_meta_valid_o);
`endif

endmodule

`default_nettype wire
