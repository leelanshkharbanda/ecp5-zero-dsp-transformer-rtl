// =============================================================================
// sf_unified_nongemm_top.sv
// ShiftFlash-Former Experiment SF06:
// Physically Resource-Shared Unified Zero-DSP Transformer Non-GEMM Engine
//
// Integrates all 4 Zero-DSP, Zero-EBR non-GEMM Transformer primitives behind a
// unified II=1 streaming interface with genuine physical resource sharing:
//   - op_mode_i == 2'd0 : Deferred RMSNorm + Dyadic Gamma-Migration (sf_rmsnorm_core)
//   - op_mode_i == 2'd1 : Dual-Anchor Shift-FlashAttn (sf_flash_attn_core)
//   - op_mode_i == 2'd2 : BAM-32 10-Stage CORDIC-RoPE (sf_cordic_rope_core)
//   - op_mode_i == 2'd3 : Unified SiLU / GELU / SwiGLU / GEGLU (sf_swiglu_core_u)
//
// Physical Shared Resources:
//   1. sf_shared_lod_rom : ONE 32-bit Tree LOD + 32-bit Left Barrel Shifter +
//      Unified 192x12b Distributed LUT ([0..63] even rsqrt, [64..127] odd rsqrt,
//      [128..191] 1/m reciprocal) time-shared between RMSNorm and Shift-FlashAttn.
//   2. sf_shared_sat16 + Unified Registered Output Bus: ONE dual-lane 22b->16b
//      Q6.10 zero-CCU2C saturator & unified output FF bank shared across RMSNorm,
//      CORDIC-RoPE, SwiGLU, and Shift-FlashAttn.
//   3. Shared Stage-1 Preshift + abs16 + shared_abs_s1 Register: time-shared
//      between RMSNorm (abs(x_i >>> s_tok)) and SwiGLU (abs(gate_i)).
//
// Reset: Strict 1-cycle active-low synchronous rst_n clears ALL top-level valid
//        outputs and ALL internal stage valid registers across all 4 engines.
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

module sf_unified_nongemm_top #(
    parameter int VEC_LEN      = 576,
    parameter int TILE_BC      = 32,
    parameter int O_GUARD_BITS = 4
) (
    input  wire                clk,
    input  wire                rst_n,

    // Unified II = 1 Streaming Input Interface
    input  wire                valid_i,
    input  wire         [1:0]  op_mode_i,
    input  wire  signed [15:0] data_a_i,
    input  wire  signed [15:0] data_b_i,
    // Packed control word ctrl_i[23:0]:
    //   mode 0 (RMSNorm):    [3:0]=s_tok (0..15, covers |x| up to 1,048,576),
    //                        [6:4]=e_dyadic(s3), [7]=sof, [8]=eof
    //                        {data_b_i, data_a_i} = signed 32-bit Q22.10 residual
    //                        (for standard Q6.10 s_tok=0, data_b_i is don't-care)
    //   mode 1 (FlashAttn):  [3:0]=tau, [4]=tile_start, [5]=tile_end, [6]=row_start, [7]=row_end
    //   mode 2 (CORDIC-RoPE):[4:0]=pair_idx, [5]=phase_adv, [6]=phase_clr, [7]=use_override, [23:8]=bam16_override
    //   mode 3 (SwiGLU):     [1:0]=swiglu_submode (0=SiLU, 1=GELU, 2=SwiGLU, 3=GEGLU)
    input  wire         [23:0] ctrl_i,

    // Unified Primary Streaming Output Bus
    output logic               valid_o,
    output logic        [1:0]  out_mode_o,
    output logic signed [15:0] out_a_o,
    output logic signed [15:0] out_b_o,
    // Shift-FlashAttn Pass 2 element flags: {w_row_end, w_row_start, w_tile_end, w_tile_start, elem_v_skip}
    output logic        [4:0]  out_flags_o,

    // Shared Scalar Normalization Output Bus (directly from sf_shared_lod_rom)
    output logic               scalar_valid_o,
    output logic               scalar_is_attn_o,
    output logic        [11:0] scalar_mant_o,
    output logic        [5:0]  scalar_rshift_o,

    // Shift-FlashAttn Early Tile-Metadata / Skip Sideband
    output logic               tile_meta_valid_o,
    output logic               tile_v_skip_o,
    output logic               rescale_en_o,
    output logic        [4:0]  dM_o
`ifdef FORMAL
    , output logic             f_ng_empty_o
`endif
);

    // -------------------------------------------------------------------------
    // Per-Engine Mode Decode (Strict One-Hot Input Gating)
    // -------------------------------------------------------------------------
    logic v_rms_i;
    logic v_attn_i;
    logic v_rope_i;
    logic v_sw_i;
    logic rope_phase_clr_i;

    assign v_rms_i          = valid_i && (op_mode_i == 2'd0);
    assign v_attn_i         = valid_i && (op_mode_i == 2'd1);
    assign v_rope_i         = valid_i && (op_mode_i == 2'd2);
    assign v_sw_i           = valid_i && (op_mode_i == 2'd3);
    assign rope_phase_clr_i = (op_mode_i == 2'd2) && ctrl_i[6];

    // -------------------------------------------------------------------------
    // Shared Resource #3: Stage-1 4-bit Preshift (32b->16b) + abs16 + shared_abs_s1
    // Zero-mux trick: when op_mode_i != 0, effective s_tok = 0 so x_sh == data_a_i!
    // In mode 0 (RMSNorm), {data_b_i, data_a_i} carries the full 32-bit Q22.10
    // residual stream so 4-bit s_tok (0..15) shifts massive activations up to
    // |x| = 1,048,576 (including SmolLM2-135M's 20,049.58 spike!) with ZERO clipping.
    // -------------------------------------------------------------------------
    logic        [3:0]  s_tok_eff_c;
    logic signed [31:0] x_wide_c;
    logic signed [31:0] x_sh_wide_c;
    logic signed [15:0] x_sh_c;
    logic        [15:0] abs_out_c;
    logic        [15:0] shared_abs_s1;

    assign s_tok_eff_c = (op_mode_i == 2'd0) ? ctrl_i[3:0] : 4'd0;
    assign x_wide_c    = $signed({data_b_i, data_a_i});
    assign x_sh_wide_c = x_wide_c >>> s_tok_eff_c;
    assign x_sh_c      = x_sh_wide_c[15:0];
    assign abs_out_c   = x_sh_c[15] ? (~x_sh_c + 16'd1) : x_sh_c;

    always_ff @(posedge clk) begin
        shared_abs_s1 <= abs_out_c;
    end

    // -------------------------------------------------------------------------
    // Engine 0: Deferred RMSNorm + Dyadic Gamma-Migration
    // -------------------------------------------------------------------------
    logic signed [21:0] rms_x_mig_wide_c;
    logic               rms_lod_valid;
    logic        [31:0] rms_lod_val;
`ifdef FORMAL
    logic               f_rms_empty;
`endif

    sf_rmsnorm_core #(
        .VEC_LEN (VEC_LEN)
    ) u_rmsnorm (
        .clk           (clk),
        .rst_n         (rst_n),
        .x_sh_i        (x_sh_c),
        .u_s1_i        (shared_abs_s1),
        .s_tok_i       (ctrl_i[3:0]),
        .e_dyadic_i    ($signed(ctrl_i[6:4])),
        .sof_i         (ctrl_i[7]),
        .eof_i         (ctrl_i[8]),
        .valid_i       (v_rms_i),
        .x_mig_wide_o  (rms_x_mig_wide_c),
        .lod_valid_o   (rms_lod_valid),
        .lod_val_o     (rms_lod_val)
`ifdef FORMAL
        , .f_pipe_empty_o (f_rms_empty)
`endif
    );

    // -------------------------------------------------------------------------
    // Engine 1: Dual-Anchor Shift-FlashAttn Softmax & Rescaler
    // -------------------------------------------------------------------------
    logic        attn_w_v_c;
    logic [15:0] attn_w_next_c;
    logic [4:0]  attn_w_flags_c;
    logic        attn_lod_valid;
    logic [31:0] attn_lod_val;
`ifdef FORMAL
    logic        f_attn_empty;
`endif

    sf_flash_attn_core #(
        .TILE_BC      (TILE_BC),
        .O_GUARD_BITS (O_GUARD_BITS)
    ) u_flash_attn (
        .clk               (clk),
        .rst_n             (rst_n),
        .valid_i           (v_attn_i),
        .s_q10_i           (data_a_i),
        .tile_start_i      (ctrl_i[4]),
        .tile_end_i        (ctrl_i[5]),
        .row_start_i       (ctrl_i[6]),
        .row_end_i         (ctrl_i[7]),
        .tau_i             (ctrl_i[3:0]),
        .tile_meta_valid_o (tile_meta_valid_o),
        .tile_v_skip_o     (tile_v_skip_o),
        .rescale_en_o      (rescale_en_o),
        .dM_o              (dM_o),
        .w_valid_c_o       (attn_w_v_c),
        .w_next_c_o        (attn_w_next_c),
        .w_flags_c_o       (attn_w_flags_c),
        .lod_valid_o       (attn_lod_valid),
        .lod_val_o         (attn_lod_val)
`ifdef FORMAL
        , .f_pipe_empty_o  (f_attn_empty)
`endif
    );

    // -------------------------------------------------------------------------
    // Engine 2: BAM-32 10-Stage Circular CORDIC-RoPE
    // -------------------------------------------------------------------------
    logic               rope_v_c;
    logic signed [21:0] rope_x_rnd_c;
    logic signed [21:0] rope_y_rnd_c;
`ifdef FORMAL
    logic               f_rope_empty;
`endif

    sf_cordic_rope_core u_cordic_rope (
        .clk              (clk),
        .rst_n            (rst_n),
        .valid_in         (v_rope_i),
        .x_i              (data_a_i),
        .y_i              (data_b_i),
        .pair_idx_i       (ctrl_i[4:0]),
        .phase_adv_i      (ctrl_i[5]),
        .phase_clr_i      (rope_phase_clr_i),
        .use_override_i   (ctrl_i[7]),
        .bam16_override_i (ctrl_i[23:8]),
        .valid_c_o        (rope_v_c),
        .x_rnd_c_o        (rope_x_rnd_c),
        .y_rnd_c_o        (rope_y_rnd_c)
`ifdef FORMAL
        , .f_pipe_empty_o (f_rope_empty)
`endif
    );

    // -------------------------------------------------------------------------
    // Engine 3: Unified Q6.10 SiLU / GELU / SwiGLU / GEGLU
    // -------------------------------------------------------------------------
    logic               sw_v_c;
    logic               sw_is_mul_c;
    logic signed [21:0] sw_scaled_c;
    logic signed [15:0] sw_act_c;
`ifdef FORMAL
    logic               f_sw_empty;
`endif

    sf_swiglu_core_u u_swiglu (
        .clk            (clk),
        .rst_n          (rst_n),
        .valid_in       (v_sw_i),
        .mode_i         (ctrl_i[1:0]),
        .gate_sign_i    (data_a_i[15]),
        .mag_s1_i       (shared_abs_s1),
        .up_i           (data_b_i),
        .valid_c_o      (sw_v_c),
        .is_mul_c_o     (sw_is_mul_c),
        .scaled_c_o     (sw_scaled_c),
        .act_c_o        (sw_act_c)
`ifdef FORMAL
        , .f_pipe_empty_o (f_sw_empty)
`endif
    );

    // -------------------------------------------------------------------------
    // Shared Resource #1: 32-bit Tree LOD + Barrel Shifter + Unified 192x12b LUT
    // Time-shared between RMSNorm (rsqrt) and Shift-FlashAttn (1/m reciprocal)
    // -------------------------------------------------------------------------
    logic        lod_valid_c;
    logic        lod_mode_recip_c;
    logic [31:0] lod_val_c;
`ifdef FORMAL
    logic        f_lod_empty;
    logic        f_lod_v_s1;
    logic        f_lod_m_s1;
    logic        f_lod_v_s2;
    logic        f_lod_m_s2;
`endif

    assign lod_valid_c      = rms_lod_valid | attn_lod_valid;
    assign lod_mode_recip_c = attn_lod_valid && !rms_lod_valid;
    assign lod_val_c        = rms_lod_valid ? rms_lod_val : attn_lod_val;

    sf_shared_lod_rom u_shared_lod_rom (
        .clk          (clk),
        .rst_n        (rst_n),
        .valid_i      (lod_valid_c),
        .mode_recip_i (lod_mode_recip_c),
        .val_i        (lod_val_c),
        .valid_o      (scalar_valid_o),
        .is_recip_o   (scalar_is_attn_o),
        .mant_o       (scalar_mant_o),
        .rshift_o     (scalar_rshift_o)
`ifdef FORMAL
        , .f_pipe_empty_o (f_lod_empty)
        , .f_v_s1_o       (f_lod_v_s1)
        , .f_mode_s1_o    (f_lod_m_s1)
        , .f_v_s2_o       (f_lod_v_s2)
        , .f_mode_s2_o    (f_lod_m_s2)
`endif
    );

    // -------------------------------------------------------------------------
    // Shared Resource #2: Dual-Lane Q6.10 22b->16b Saturator + Unified Output Stage
    // -------------------------------------------------------------------------
    logic signed [21:0] sat_in_a_c;
    logic signed [21:0] sat_in_b_c;
    logic signed [15:0] sat_out_a_c;
    logic signed [15:0] sat_out_b_c;

    always_comb begin
        if (sw_v_c) begin
            sat_in_a_c = sw_scaled_c;
        end else if (rope_v_c) begin
            sat_in_a_c = rope_x_rnd_c;
        end else begin
            sat_in_a_c = rms_x_mig_wide_c;
        end
        sat_in_b_c = rope_y_rnd_c;
    end

    sf_shared_sat16 u_shared_sat16 (
        .in_a_i  (sat_in_a_c),
        .in_b_i  (sat_in_b_c),
        .out_a_o (sat_out_a_c),
        .out_b_o (sat_out_b_c)
    );

    logic               out_valid_next_c;
    logic        [1:0]  out_mode_next_c;
    logic signed [15:0] out_a_next_c;
    logic signed [15:0] out_b_next_c;
    logic        [4:0]  out_flags_next_c;

    always_comb begin
        out_valid_next_c = 1'b0;
        out_mode_next_c  = 2'd0;
        out_a_next_c     = 16'sd0;
        out_b_next_c     = 16'sd0;
        out_flags_next_c = 5'd0;

        if (sw_v_c) begin
            out_valid_next_c = 1'b1;
            out_mode_next_c  = 2'd3;
            out_a_next_c     = sw_is_mul_c ? sat_out_a_c : sw_act_c;
            out_b_next_c     = 16'sd0;
        end else if (rope_v_c) begin
            out_valid_next_c = 1'b1;
            out_mode_next_c  = 2'd2;
            out_a_next_c     = sat_out_a_c;
            out_b_next_c     = sat_out_b_c;
        end else if (attn_w_v_c) begin
            out_valid_next_c = 1'b1;
            out_mode_next_c  = 2'd1;
            out_a_next_c     = $signed(attn_w_next_c);
            out_b_next_c     = 16'sd0;
            out_flags_next_c = attn_w_flags_c;
        end else if (v_rms_i) begin
            out_valid_next_c = 1'b1;
            out_mode_next_c  = 2'd0;
            out_a_next_c     = sat_out_a_c;
            out_b_next_c     = 16'sd0;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_o     <= 1'b0;
            out_mode_o  <= 2'd0;
            out_a_o     <= 16'sd0;
            out_b_o     <= 16'sd0;
            out_flags_o <= 5'd0;
        end else begin
            valid_o     <= out_valid_next_c;
            out_mode_o  <= out_mode_next_c;
            out_a_o     <= out_a_next_c;
            out_b_o     <= out_b_next_c;
            out_flags_o <= out_flags_next_c;
        end
    end

    // -------------------------------------------------------------------------
    // Formal Verification Properties (SymbiYosys k-induction prove)
    // -------------------------------------------------------------------------
`ifdef FORMAL
    assign f_ng_empty_o = f_rms_empty && f_attn_empty && f_rope_empty &&
                          f_sw_empty && f_lod_empty &&
                          (!valid_o) && (!scalar_valid_o) &&
                          (!tile_meta_valid_o) && (!tile_v_skip_o) && (!rescale_en_o);

    logic f_past_valid;
    logic f_idle_after_rst;

    initial begin
        f_past_valid     = 1'b0;
        f_idle_after_rst = 1'b0;
    end

    always_comb begin
        // Property 1: Exact Q6.10 shared saturator bounds
        if (sat_in_a_c > 22'sd32767)
            assert (sat_out_a_c == 16'sd32767);
        else if (sat_in_a_c < -22'sd32768)
            assert (sat_out_a_c == -16'sd32768);
        else
            assert (sat_out_a_c == sat_in_a_c[15:0]);

        if (sat_in_b_c > 22'sd32767)
            assert (sat_out_b_c == 16'sd32767);
        else if (sat_in_b_c < -22'sd32768)
            assert (sat_out_b_c == -16'sd32768);
        else
            assert (sat_out_b_c == sat_in_b_c[15:0]);
    end

    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;

        if (!rst_n) begin
            f_idle_after_rst <= 1'b1;
        end else if (valid_i) begin
            f_idle_after_rst <= 1'b0;
        end

        if (f_past_valid) begin
            // Property 2: Strict 1-cycle synchronous reset clears ALL top-level valid outputs
            // AND ALL internal valid stages across all 4 engines + shared LOD/ROM!
            if (!$past(rst_n)) begin
                assert (valid_o           == 1'b0);
                assert (scalar_valid_o    == 1'b0);
                assert (tile_meta_valid_o == 1'b0);
                assert (tile_v_skip_o     == 1'b0);
                assert (rescale_en_o      == 1'b0);
                assert (f_rms_empty       == 1'b1);
                assert (f_attn_empty      == 1'b1);
                assert (f_rope_empty      == 1'b1);
                assert (f_sw_empty        == 1'b1);
                assert (f_lod_empty       == 1'b1);
            end

            // Property 3: FlashAttn tile-skip & rescale mutual exclusion
            assert (!(tile_v_skip_o && rescale_en_o));

            // Property 4: Element-wise V-skip guarantees zero attention weight
            if (valid_o && (out_mode_o == 2'd1) && out_flags_o[0]) begin
                assert (out_a_o == 16'sd0);
            end

            // Property 5: Shared LOD/ROM output exponent & mantissa safety ranges
            // AND exact stage-by-stage arbiter mode propagation (zero mode corruption!)
            if (scalar_valid_o) begin
                if (!scalar_is_attn_o) begin
                    assert (scalar_rshift_o >= 6'd2 && scalar_rshift_o <= 6'd17);
                    assert (scalar_mant_o   >= 12'd2052 && scalar_mant_o <= 12'd4080);
                end else begin
                    assert (scalar_rshift_o >= 6'd12 && scalar_rshift_o <= 6'd43);
                    assert (scalar_mant_o   >= 12'd2056 && scalar_mant_o <= 12'd4064);
                end
            end

            if ($past(rst_n)) begin
                assert (f_lod_v_s1       == $past(lod_valid_c));
                assert (f_lod_m_s1       == $past(lod_mode_recip_c));
                assert (f_lod_v_s2       == $past(f_lod_v_s1));
                assert (f_lod_m_s2       == $past(f_lod_m_s1));
                assert (scalar_valid_o   == $past(f_lod_v_s2));
                assert (scalar_is_attn_o == $past(f_lod_m_s2));
                if ($past(rms_lod_valid) && !$past(attn_lod_valid)) begin
                    assert (f_lod_v_s1 == 1'b1 && f_lod_m_s1 == 1'b0);
                end
                if ($past(attn_lod_valid) && !$past(rms_lod_valid)) begin
                    assert (f_lod_v_s1 == 1'b1 && f_lod_m_s1 == 1'b1);
                end
            end
        end

        // Property 6: 1-inductive zero phantom outputs across ALL engines while idle after reset
        if (f_idle_after_rst) begin
            assert (valid_o           == 1'b0);
            assert (scalar_valid_o    == 1'b0);
            assert (tile_meta_valid_o == 1'b0);
            assert (tile_v_skip_o     == 1'b0);
            assert (rescale_en_o      == 1'b0);
            assert (f_rms_empty       == 1'b1);
            assert (f_attn_empty      == 1'b1);
            assert (f_rope_empty      == 1'b1);
            assert (f_sw_empty        == 1'b1);
            assert (f_lod_empty       == 1'b1);
        end
    end
`endif

endmodule

`default_nettype wire
