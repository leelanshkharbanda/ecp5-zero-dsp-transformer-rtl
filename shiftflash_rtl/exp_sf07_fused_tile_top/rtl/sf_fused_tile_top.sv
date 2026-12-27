// =============================================================================
// sf_fused_tile_top.sv
// ShiftFlash-Former Experiment SF07 (Phase 8C):
// Real Fused Streaming Tile Integration Proof
//   16x sf_ecp5_2x_w4a8_pe (32 parallel W4 x A8 MAC lanes, 16 MULT18X18D DSPs)
// + 1x  sf_unified_nongemm_top (Deferred RMSNorm, Shift-FlashAttn,
//                               CORDIC-RoPE, SwiGLU/GELU — 0 DSPs, 0 EBRs)
//
// Architectural Highlights:
//   - Direct Zero-BRAM Fusion Wire: In op_mode_i == 2'd0 (Deferred RMSNorm +
//     W4A8 GEMM), sf_unified_nongemm_top's 1-cycle x_mig_o is symmetrically
//     clamped to signed 8-bit a_gemm = clamp(x_mig_o[15:8], -127, 127) and
//     broadcast directly on the very next cycle to all 16 packed 2x W4A8 PEs
//     (32 parallel W4 x A8 MACs/cycle, 0 replay BRAM, 0 stall cycles!).
//   - Concurrent 0-DSP Epilogue Scalar: sf_unified_nongemm_top finishes
//     computing (inv_rms_mant_o, inv_rms_rshift_o) concurrently while the
//     32 GEMM accumulators latch cleanly on eof (gemm_done_o) into acc_snap_r,
//     enabling continuous back-to-back II=1 token streaming with zero bubbles.
//   - Zero-EBR Distributed Weight Bank: 16-row x 32-lane x 4-bit distributed
//     LUTRAM (32x TRELLIS_DPR16X4, 0 DP16KD EBRs) feeds 128 weight bits/cycle
//     at II=1 to all 16 packed DSPs, loaded via w_wr_en_i reusing data_a/b.
//   - CABGA381-Friendly Pin Budget: 139 total IOs (<= 140, well under 197).
//   - Strict 1-cycle synchronous active-low rst_n across ALL non-GEMM and
//     16-DSP GEMM pipelines, accumulators, and epilogue snapshot registers.
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

module sf_fused_tile_top #(
    parameter int NUM_PACKED_DSP = 16,
    parameter int VEC_LEN        = 576,
    parameter int TILE_BC        = 32,
    parameter int O_GUARD_BITS   = 4
) (
    input  wire                clk,
    input  wire                rst_n,

    // Unified II = 1 Streaming Input Interface (61 input pins total)
    input  wire                valid_i,
    input  wire         [1:0]  op_mode_i,
    input  wire                w_wr_en_i,
    input  wire         [4:0]  lane_sel_i,
    input  wire                acc_snap_sel_i,
    input  wire  signed [15:0] data_a_i,
    input  wire  signed [15:0] data_b_i,
    // Compact 17-bit control word ctrl_i[16:0]:
    //   w_wr_en_i == 1 (Weight Load, 8x W4 weights in {data_b_i, data_a_i}):
    //     [1:0]  = w_seg (0..3 -> 4 PEs / 8 lanes per write)
    //     [5:2]  = w_row (0..15)
    //   op_mode_i == 2'd0 (Fused Deferred RMSNorm + 32-Ch W4A8 GEMM):
    //     [3:0]  = s_tok (0..15)
    //     [6:4]  = e_dyadic (signed 3-bit, -4..+3)
    //     [7]    = sof (token start -> clears all 32 GEMM accumulators)
    //     [8]    = eof (token end -> triggers inv_rms + snapshots 32 accumulators)
    //     [12:9] = w_row (0..15, read row for 32 parallel W4 weights)
    //   op_mode_i == 2'd1 (Shift-FlashAttn):
    //     [3:0]=tau, [4]=tile_start, [5]=tile_end, [6]=row_start, [7]=row_end
    //   op_mode_i == 2'd2 (CORDIC-RoPE):
    //     [16]=use_override;
    //     if [16]==0: [4:0]=pair_idx, [5]=phase_adv, [6]=phase_clr
    //     if [16]==1: [15:0]=bam16_override
    //   op_mode_i == 2'd3 (SwiGLU/GELU/SiLU/GEGLU):
    //     [1:0]=swiglu_submode
    input  wire         [16:0] ctrl_i,

    // Unified Non-GEMM + Fused GEMM Epilogue Outputs (78 output pins total)
    output logic               valid_o,
    output logic        [1:0]  out_mode_o,
    output logic signed [15:0] out_a_o,
    // Mode 2 (RoPE): y_rot[15:0];
    // Modes 0/1/3:   {1'b0, tile_v_skip, rescale_en, dM[4:0], 3'b000, out_flags[4:0]}
    output logic signed [15:0] out_b_o,
    output logic               tile_meta_valid_o,

    // Concurrent 0-DSP Scalar Output (inv_rms in Mode 0, 1/m in Mode 1)
    output logic               scalar_valid_o,
    output logic               scalar_is_attn_o,
    output logic        [11:0] inv_rms_mant_o,
    output logic        [5:0]  inv_rms_rshift_o,

    // 16-DSP (32-Lane) Packed W4 x A8 GEMM Engine Outputs
    output logic               gemm_valid_o,
    output logic               gemm_done_o,
    output logic signed [19:0] acc_bus_o
);

    localparam int NUM_LANES = 2 * NUM_PACKED_DSP;

    // -------------------------------------------------------------------------
    // Input Control Expansion & Weight-Load Isolation
    // -------------------------------------------------------------------------
    logic        ng_valid_i;
    logic [23:0] ng_ctrl_i;

    always_comb begin
        ng_valid_i = valid_i && !w_wr_en_i;
        ng_ctrl_i  = 24'd0;
        if (!w_wr_en_i) begin
            unique case (op_mode_i)
                2'd0: ng_ctrl_i = {15'd0, ctrl_i[8:0]};
                2'd1: ng_ctrl_i = {16'd0, ctrl_i[7:0]};
                2'd2: begin
                    if (ctrl_i[16]) begin
                        ng_ctrl_i = {ctrl_i[15:0], 1'b1, 7'd0};
                    end else begin
                        ng_ctrl_i = {16'd0, 1'b0, ctrl_i[6:0]};
                    end
                end
                2'd3: ng_ctrl_i = {22'd0, ctrl_i[1:0]};
                default: ng_ctrl_i = 24'd0;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Submodule 1: Unified Zero-DSP, Zero-EBR Non-GEMM Engine
    // -------------------------------------------------------------------------
    logic               ng_valid_o;
    logic        [1:0]  ng_out_mode_o;
    logic signed [15:0] ng_out_a_o;
    logic signed [15:0] ng_out_b_o;
    logic        [4:0]  ng_out_flags_o;
    logic               ng_tile_meta_valid_o;
    logic               ng_tile_v_skip_o;
    logic               ng_rescale_en_o;
    logic        [4:0]  ng_dM_o;
`ifdef FORMAL
    logic               f_ng_empty;
`endif

    sf_unified_nongemm_top #(
        .VEC_LEN      (VEC_LEN),
        .TILE_BC      (TILE_BC),
        .O_GUARD_BITS (O_GUARD_BITS)
    ) u_nongemm (
        .clk               (clk),
        .rst_n             (rst_n),
        .valid_i           (ng_valid_i),
        .op_mode_i         (op_mode_i),
        .data_a_i          (data_a_i),
        .data_b_i          (data_b_i),
        .ctrl_i            (ng_ctrl_i),
        .valid_o           (ng_valid_o),
        .out_mode_o        (ng_out_mode_o),
        .out_a_o           (ng_out_a_o),
        .out_b_o           (ng_out_b_o),
        .out_flags_o       (ng_out_flags_o),
        .scalar_valid_o    (scalar_valid_o),
        .scalar_is_attn_o  (scalar_is_attn_o),
        .scalar_mant_o     (inv_rms_mant_o),
        .scalar_rshift_o   (inv_rms_rshift_o),
        .tile_meta_valid_o (ng_tile_meta_valid_o),
        .tile_v_skip_o     (ng_tile_v_skip_o),
        .rescale_en_o      (ng_rescale_en_o),
        .dM_o              (ng_dM_o)
`ifdef FORMAL
        , .f_ng_empty_o    (f_ng_empty)
`endif
    );

    // Top-level Non-GEMM output bus mapping (zero collision across modes)
    assign valid_o           = ng_valid_o;
    assign out_mode_o        = ng_out_mode_o;
    assign out_a_o           = ng_out_a_o;
    assign tile_meta_valid_o = ng_tile_meta_valid_o;
    assign out_b_o           = (ng_valid_o && (ng_out_mode_o == 2'd2))
                             ? ng_out_b_o
                             : $signed({1'b0, ng_tile_v_skip_o, ng_rescale_en_o,
                                        ng_dM_o, 3'b000, ng_out_flags_o});

    // -------------------------------------------------------------------------
    // Direct Zero-BRAM Fusion Wire: x_mig_o -> symmetric 8-bit a_gemm [-127, 127]
    // Fires on the VERY NEXT cycle after u_nongemm emits x_mig_o (0 replay BRAM!)
    // -------------------------------------------------------------------------
    logic signed [7:0] a_gemm_raw_c;
    logic signed [7:0] a_gemm_c;
    logic              gemm_pe_valid_c;
    logic              gemm_pe_clr_c;

    logic              rms_sof_d1;
    logic              rms_eof_d1;
    logic              gemm_eof_s1;
    logic              gemm_eof_s2;
    logic              gemm_eof_s3;

    assign a_gemm_raw_c    = $signed(ng_out_a_o[15:8]);
    assign a_gemm_c        = (a_gemm_raw_c == -8'sd128) ? -8'sd127 : a_gemm_raw_c;
    assign gemm_pe_valid_c = ng_valid_o && (ng_out_mode_o == 2'd0);
    assign gemm_pe_clr_c   = gemm_pe_valid_c && rms_sof_d1;

    // -------------------------------------------------------------------------
    // Submodule 2: 16x Packed 2x (W4 x A8) MULT18X18D GEMM Bank (32 Channels/cycle)
    // + Distributed Zero-EBR 16-row x 32-lane W4 Weight Bank (TRELLIS_DPR16X4)
    // -------------------------------------------------------------------------
    logic [1:0]  w_wr_seg_c;
    logic [3:0]  w_wr_row_c;
    logic [3:0]  w_rd_row_c;
    logic [31:0] w_wr_word_c;

    assign w_wr_seg_c  = ctrl_i[1:0];
    assign w_wr_row_c  = ctrl_i[5:2];
    assign w_rd_row_c  = ctrl_i[12:9];
    assign w_wr_word_c = {data_b_i, data_a_i};

    logic [NUM_PACKED_DSP-1:0] pe_valid_out;
    logic signed [19:0]        pe_acc [0:NUM_LANES-1];
    logic signed [19:0]        acc_snap_r [0:NUM_LANES-1];
`ifdef FORMAL
    logic [NUM_PACKED_DSP-1:0] f_pe_empty;
`endif

    genvar g;
    generate
        for (g = 0; g < NUM_PACKED_DSP; g++) begin : gen_pe
            localparam logic [1:0] SEG_ID   = 2'(g / 4);
            localparam int         BYTE_OFF = (g % 4) * 8;

            (* ram_style = "distributed", syn_ramstyle = "distributed" *)
            logic [7:0] w_mem [0:15];
            logic [7:0] w_pair_d1;

            // Async distributed LUTRAM read registered on Cycle 0->1 to align
            // 1:1 with sf_unified_nongemm_top's 1-cycle x_mig_o output!
            always_ff @(posedge clk) begin
                if (w_wr_en_i && (w_wr_seg_c == SEG_ID)) begin
                    w_mem[w_wr_row_c] <= w_wr_word_c[BYTE_OFF +: 8];
                end
                w_pair_d1 <= w_mem[w_rd_row_c];
            end

            logic signed [11:0] unused_p0;
            logic signed [11:0] unused_p1;

            sf_ecp5_2x_w4a8_pe u_pe (
                .clk         (clk),
                .rst_n       (rst_n),
                .valid_i     (gemm_pe_valid_c),
                .acc_clear_i (gemm_pe_clr_c),
                .w0_i        ($signed(w_pair_d1[3:0])),
                .w1_i        ($signed(w_pair_d1[7:4])),
                .a_i         (a_gemm_c),
                .valid_out   (pe_valid_out[g]),
                .p0_o        (unused_p0),
                .p1_o        (unused_p1),
                .acc0_o      (pe_acc[2 * g]),
                .acc1_o      (pe_acc[2 * g + 1])
`ifdef FORMAL
                , .f_pe_empty_o (f_pe_empty[g])
`endif
            );
        end
    endgenerate

    assign gemm_valid_o = pe_valid_out[0];

    // -------------------------------------------------------------------------
    // Fusion Control Pipeline & Concurrent Epilogue Accumulator Snapshot Bank
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rms_sof_d1  <= 1'b0;
            rms_eof_d1  <= 1'b0;
            gemm_eof_s1 <= 1'b0;
            gemm_eof_s2 <= 1'b0;
            gemm_eof_s3 <= 1'b0;
            gemm_done_o <= 1'b0;
            for (int i = 0; i < NUM_LANES; i++) begin
                acc_snap_r[i] <= 20'sd0;
            end
        end else begin
            rms_sof_d1  <= (ng_valid_i && (op_mode_i == 2'd0)) ? ctrl_i[7] : 1'b0;
            rms_eof_d1  <= (ng_valid_i && (op_mode_i == 2'd0)) ? ctrl_i[8] : 1'b0;
            gemm_eof_s1 <= gemm_pe_valid_c && rms_eof_d1;
            gemm_eof_s2 <= gemm_eof_s1;
            gemm_eof_s3 <= gemm_eof_s2;
            gemm_done_o <= gemm_eof_s3;

            if (gemm_eof_s3) begin
                for (int i = 0; i < NUM_LANES; i++) begin
                    acc_snap_r[i] <= pe_acc[i];
                end
            end
        end
    end

    // 32-to-1 Selectable Lane Readout (live PE acc or latched epilogue snapshot)
    logic signed [19:0] acc_live_mux_c;
    logic signed [19:0] acc_snap_mux_c;

    assign acc_live_mux_c = pe_acc[lane_sel_i];
    assign acc_snap_mux_c = acc_snap_r[lane_sel_i];
    assign acc_bus_o      = acc_snap_sel_i ? acc_snap_mux_c : acc_live_mux_c;

    // -------------------------------------------------------------------------
    // Formal Verification Properties (SymbiYosys BMC depth 16, smtbmc bitwuzla)
    // Proves 1-cycle synchronous rst_n safety across BOTH the 16-DSP GEMM bank
    // and sf_unified_nongemm_top, direct-wire clamp safety, and zero phantoms!
    // -------------------------------------------------------------------------
`ifdef FORMAL
    logic       f_past_valid;
    logic       f_idle_after_rst;
    logic [2:0] f_rst_hist;
    logic [2:0] f_gv_hist;
    logic       f_all_snap_zero;

    always_comb begin
        f_all_snap_zero = 1'b1;
        for (int i = 0; i < NUM_LANES; i++) begin
            if (acc_snap_r[i] != 20'sd0)
                f_all_snap_zero = 1'b0;
        end
    end

    initial begin
        f_past_valid     = 1'b0;
        f_idle_after_rst = 1'b0;
        f_rst_hist       = 3'b000;
        f_gv_hist        = 3'b000;
        rms_sof_d1       = 1'b0;
        rms_eof_d1       = 1'b0;
        gemm_eof_s1      = 1'b0;
        gemm_eof_s2      = 1'b0;
        gemm_eof_s3      = 1'b0;
        gemm_done_o      = 1'b0;
        for (int i = 0; i < NUM_LANES; i++) begin
            acc_snap_r[i] = 20'sd0;
        end
    end

    always_comb begin
        // Property 1: Direct zero-BRAM fusion wire symmetric clamp [-127, +127]
        assert (a_gemm_c >= -8'sd127);
        assert (a_gemm_c <= 8'sd127);

        // Property 2: Weight-load cycles never inject spurious tokens into Non-GEMM
        if (w_wr_en_i) begin
            assert (ng_valid_i == 1'b0);
            assert (ng_ctrl_i  == 24'd0);
        end

        // Property 3: All 16 packed DSP PEs stay in exact lockstep on valid_out
        assert (pe_valid_out == {NUM_PACKED_DSP{pe_valid_out[0]}});
    end

    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;
        f_rst_hist   <= {f_rst_hist[1:0], rst_n};
        f_gv_hist    <= {f_gv_hist[1:0], gemm_pe_valid_c};

        if (!rst_n) begin
            f_idle_after_rst <= 1'b1;
        end else if (ng_valid_i) begin
            f_idle_after_rst <= 1'b0;
        end

        if (f_past_valid) begin
            // Property 4: Strict 1-cycle synchronous rst_n clears EVERY output,
            // EVERY fusion control reg, ALL 32 snapshot accumulators, ALL 16
            // packed DSP PEs, AND the entire sf_unified_nongemm_top pipeline!
            if (!$past(rst_n)) begin
                assert (valid_o           == 1'b0);
                assert (scalar_valid_o    == 1'b0);
                assert (tile_meta_valid_o == 1'b0);
                assert (gemm_valid_o      == 1'b0);
                assert (gemm_done_o       == 1'b0);
                assert (acc_bus_o         == 20'sd0);
                assert (rms_sof_d1        == 1'b0);
                assert (rms_eof_d1        == 1'b0);
                assert (gemm_eof_s1       == 1'b0);
                assert (gemm_eof_s2       == 1'b0);
                assert (gemm_eof_s3       == 1'b0);
                assert (f_all_snap_zero   == 1'b1);
                assert ((&f_pe_empty)     == 1'b1);
                assert (f_ng_empty        == 1'b1);
            end

            // Property 5: Exact 3-cycle GEMM PE latency from x_mig_o fusion wire
            if (&f_rst_hist) begin
                assert (gemm_valid_o == f_gv_hist[2]);
            end
        end

        // Property 6: Zero phantom outputs anywhere while idle after reset
        if (f_idle_after_rst) begin
            assert (valid_o           == 1'b0);
            assert (scalar_valid_o    == 1'b0);
            assert (tile_meta_valid_o == 1'b0);
            assert (gemm_valid_o      == 1'b0);
            assert (gemm_done_o       == 1'b0);
            assert (acc_bus_o         == 20'sd0);
            assert (f_all_snap_zero   == 1'b1);
            assert ((&f_pe_empty)     == 1'b1);
            assert (f_ng_empty        == 1'b1);
        end
    end
`endif

endmodule

`default_nettype wire
