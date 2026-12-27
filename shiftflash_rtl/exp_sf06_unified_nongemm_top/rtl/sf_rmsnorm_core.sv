// =============================================================================
// sf_rmsnorm_core.sv
// Deferred Zero-DSP RMSNorm + Dyadic Gamma-Migration Engine (Unified Top Submodule)
//
// Physically shares with sibling engines in sf_unified_nongemm_top:
//   - Stage 1 preshift + abs16 + shared_abs_s1 register (shared with SwiGLU)
//   - Stage 1 x_mig 22b->16b saturator & output FF (shared via sf_shared_sat16)
//   - Stages 7-9 32b Tree LOD + 32b Barrel Shifter + 192x12b LUT (shared via
//     sf_shared_lod_rom with Shift-FlashAttn)
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

module sf_rmsnorm_core #(
    parameter int VEC_LEN = 576
) (
    input  wire                clk,
    input  wire                rst_n,

    // Streaming II=1 input interface (x_sh_i & u_s1_i from shared Stage-1 abs16)
    input  wire  signed [15:0] x_sh_i,
    input  wire         [15:0] u_s1_i,
    input  wire         [3:0]  s_tok_i,
    input  wire  signed [2:0]  e_dyadic_i,
    input  wire                sof_i,
    input  wire                eof_i,
    input  wire                valid_i,

    // Combinational Stage-1 Dyadic Gamma-Migration wide output -> sf_shared_sat16
    output logic signed [21:0] x_mig_wide_o,

    // Registered Stage-6 variance statistic -> sf_shared_lod_rom
    output logic               lod_valid_o,
    output logic        [31:0] lod_val_o
`ifdef FORMAL
    , output logic             f_pipe_empty_o
`endif
);

    // -------------------------------------------------------------------------
    // 16-bit Balanced Tree LOD + 6x6 Logic-Only Squarer ROM
    // -------------------------------------------------------------------------
    function automatic logic [2:0] lod4_fn(input logic [3:0] v);
        logic any_bit;
        logic [1:0] pos;
        begin
            any_bit = |v;
            pos[1]  = v[3] | v[2];
            pos[0]  = v[3] | (~v[2] & v[1]);
            lod4_fn = {any_bit, pos};
        end
    endfunction

    function automatic logic [4:0] lod16_fn(input logic [15:0] v);
        logic [2:0] n0, n1, n2, n3;
        logic       hi8_any, lo8_any, any16;
        logic [2:0] hi8_pos, lo8_pos;
        logic [3:0] pos16;
        begin
            n0 = lod4_fn(v[3:0]);
            n1 = lod4_fn(v[7:4]);
            n2 = lod4_fn(v[11:8]);
            n3 = lod4_fn(v[15:12]);

            lo8_any = n1[2] | n0[2];
            lo8_pos = n1[2] ? {1'b1, n1[1:0]} : {1'b0, n0[1:0]};

            hi8_any = n3[2] | n2[2];
            hi8_pos = n3[2] ? {1'b1, n3[1:0]} : {1'b0, n2[1:0]};

            any16    = hi8_any | lo8_any;
            pos16    = hi8_any ? {1'b1, hi8_pos} : {1'b0, lo8_pos};
            lod16_fn = {any16, pos16};
        end
    endfunction

    function automatic logic [11:0] sq6_lut(input logic [5:0] m);
        begin
            case (m)
                6'd 0: sq6_lut = 12'd   0; 6'd 1: sq6_lut = 12'd   1;
                6'd 2: sq6_lut = 12'd   4; 6'd 3: sq6_lut = 12'd   9;
                6'd 4: sq6_lut = 12'd  16; 6'd 5: sq6_lut = 12'd  25;
                6'd 6: sq6_lut = 12'd  36; 6'd 7: sq6_lut = 12'd  49;
                6'd 8: sq6_lut = 12'd  64; 6'd 9: sq6_lut = 12'd  81;
                6'd10: sq6_lut = 12'd 100; 6'd11: sq6_lut = 12'd 121;
                6'd12: sq6_lut = 12'd 144; 6'd13: sq6_lut = 12'd 169;
                6'd14: sq6_lut = 12'd 196; 6'd15: sq6_lut = 12'd 225;
                6'd16: sq6_lut = 12'd 256; 6'd17: sq6_lut = 12'd 289;
                6'd18: sq6_lut = 12'd 324; 6'd19: sq6_lut = 12'd 361;
                6'd20: sq6_lut = 12'd 400; 6'd21: sq6_lut = 12'd 441;
                6'd22: sq6_lut = 12'd 484; 6'd23: sq6_lut = 12'd 529;
                6'd24: sq6_lut = 12'd 576; 6'd25: sq6_lut = 12'd 625;
                6'd26: sq6_lut = 12'd 676; 6'd27: sq6_lut = 12'd 729;
                6'd28: sq6_lut = 12'd 784; 6'd29: sq6_lut = 12'd 841;
                6'd30: sq6_lut = 12'd 900; 6'd31: sq6_lut = 12'd 961;
                6'd32: sq6_lut = 12'd1024; 6'd33: sq6_lut = 12'd1089;
                6'd34: sq6_lut = 12'd1156; 6'd35: sq6_lut = 12'd1225;
                6'd36: sq6_lut = 12'd1296; 6'd37: sq6_lut = 12'd1369;
                6'd38: sq6_lut = 12'd1444; 6'd39: sq6_lut = 12'd1521;
                6'd40: sq6_lut = 12'd1600; 6'd41: sq6_lut = 12'd1681;
                6'd42: sq6_lut = 12'd1764; 6'd43: sq6_lut = 12'd1849;
                6'd44: sq6_lut = 12'd1936; 6'd45: sq6_lut = 12'd2025;
                6'd46: sq6_lut = 12'd2116; 6'd47: sq6_lut = 12'd2209;
                6'd48: sq6_lut = 12'd2304; 6'd49: sq6_lut = 12'd2401;
                6'd50: sq6_lut = 12'd2500; 6'd51: sq6_lut = 12'd2601;
                6'd52: sq6_lut = 12'd2704; 6'd53: sq6_lut = 12'd2809;
                6'd54: sq6_lut = 12'd2916; 6'd55: sq6_lut = 12'd3025;
                6'd56: sq6_lut = 12'd3136; 6'd57: sq6_lut = 12'd3249;
                6'd58: sq6_lut = 12'd3364; 6'd59: sq6_lut = 12'd3481;
                6'd60: sq6_lut = 12'd3600; 6'd61: sq6_lut = 12'd3721;
                6'd62: sq6_lut = 12'd3844; 6'd63: sq6_lut = 12'd3969;
                default: sq6_lut = 12'd0;
            endcase
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 1: Dyadic Gamma-Migration Shift (feeds shared sf_shared_sat16)
    // -------------------------------------------------------------------------
    logic signed [18:0] x_sh_ext_c;
    logic signed [18:0] x_mig_19_c;

    always_comb begin
        x_sh_ext_c = {{3{x_sh_i[15]}}, x_sh_i};
        case (e_dyadic_i)
            3'sd3:   x_mig_19_c = x_sh_ext_c <<< 3;
            3'sd2:   x_mig_19_c = x_sh_ext_c <<< 2;
            3'sd1:   x_mig_19_c = x_sh_ext_c <<< 1;
            3'sd0:   x_mig_19_c = x_sh_ext_c;
            -3'sd1:  x_mig_19_c = x_sh_ext_c >>> 1;
            -3'sd2:  x_mig_19_c = x_sh_ext_c >>> 2;
            -3'sd3:  x_mig_19_c = x_sh_ext_c >>> 3;
            default: x_mig_19_c = x_sh_ext_c >>> 4;
        endcase
        x_mig_wide_o = {{3{x_mig_19_c[18]}}, x_mig_19_c};
    end

    logic [3:0]  s_tok_s1;
    logic        sof_s1, eof_s1, valid_s1;

    // -------------------------------------------------------------------------
    // Stage 2a: 16-bit Tree LOD (consumes shared_abs_s1 = u_s1_i!)
    // -------------------------------------------------------------------------
    logic       u_nz_c;
    logic [3:0] p_c;

    always_comb begin
        {u_nz_c, p_c} = lod16_fn(u_s1_i);
    end

    logic [15:0] u_s2a;
    logic [3:0]  p_s2a;
    logic        u_nz_s2a;
    logic [3:0]  s_tok_s2a;
    logic        sof_s2a, eof_s2a, valid_s2a;

    // -------------------------------------------------------------------------
    // Stage 2b: Barrel-Shift Normalization + 6-bit Dynamic Compression Rounding
    // -------------------------------------------------------------------------
    logic [15:0] u_norm_c;
    logic [3:0]  sh_raw_c;
    logic [6:0]  m_raw_c;
    logic [5:0]  m_c;
    logic [3:0]  sh_c;

    always_comb begin
        u_norm_c = u_s2a << (4'd15 - p_s2a);
        sh_raw_c = 4'd0;
        m_raw_c  = 7'd0;

        if (!u_nz_s2a) begin
            m_c  = 6'd0;
            sh_c = 4'd0;
        end else if (p_s2a <= 4'd5) begin
            m_c  = u_s2a[5:0];
            sh_c = 4'd0;
        end else begin
            sh_raw_c = p_s2a - 4'd5;
            m_raw_c  = {1'b0, u_norm_c[15:10]} + {6'd0, u_norm_c[9]};
            if (m_raw_c[6]) begin
                m_c  = 6'd32;
                sh_c = sh_raw_c + 4'd1;
            end else begin
                m_c  = m_raw_c[5:0];
                sh_c = sh_raw_c;
            end
        end
    end

    logic [5:0]  m_s2;
    logic [3:0]  sh_s2;
    logic [3:0]  s_tok_s2;
    logic        sof_s2, eof_s2, valid_s2;

    // -------------------------------------------------------------------------
    // Stage 3: 6x6 Logic-Only Squarer ROM + Left Shift by 2*sh
    // -------------------------------------------------------------------------
    logic [11:0] sq12_c;
    logic [30:0] x_sq_c;

    always_comb begin
        sq12_c = sq6_lut(m_s2);
        x_sq_c = {19'd0, sq12_c} << {sh_s2, 1'b0};
    end

    logic [30:0] x_sq_s3;
    logic [3:0]  s_tok_s3;
    logic        sof_s3, eof_s3, valid_s3;

    // -------------------------------------------------------------------------
    // Stage 4: 40-bit Accumulator (Seamless II=1 Reset on sof_s3)
    // -------------------------------------------------------------------------
    logic [39:0] sum_acc;
    logic [39:0] sum_next_c;
    logic [39:0] sum_eof_s4;
    logic [3:0]  s_tok_s4;
    logic        eof_v_s4;

    assign sum_next_c = sof_s3 ? {9'd0, x_sq_s3} : (sum_acc + {9'd0, x_sq_s3});

    // -------------------------------------------------------------------------
    // Stage 5-6: Exact 4-Term CSD Division by VEC_LEN + Scaled eps_q20
    // -------------------------------------------------------------------------
    logic [3:0]  eps_q20_c;
    logic [3:0]  eps_q20_s5;
    logic [42:0] t7_s5;
    logic        eof_v_s5;
    logic [31:0] v_stat_s6;
    logic        eof_v_s6;

    always_comb begin
        case (s_tok_s4)
            4'd0:    eps_q20_c = 4'd10;
            4'd1:    eps_q20_c = 4'd2;
            default: eps_q20_c = 4'd1;
        endcase
    end

    logic [42:0] t7_next_c;
    logic [42:0] prod_hi_c;
    logic [31:0] v_stat_next_c;

    generate
        if (VEC_LEN == 64) begin : gen_div64
            assign t7_next_c     = {3'd0, (sum_eof_s4 + 40'd32) >> 6};
            assign prod_hi_c     = 43'd0;
            assign v_stat_next_c = t7_s5[31:0] + {28'd0, eps_q20_s5};
        end else begin : gen_div576
            assign t7_next_c     = {sum_eof_s4, 3'b000} - {3'b000, sum_eof_s4};
            assign prod_hi_c     = t7_s5 + {6'd0, t7_s5[42:6]} + {27'd0, eps_q20_s5, 12'h800};
            assign v_stat_next_c = {1'b0, prod_hi_c[42:12]};
        end
    endgenerate

    assign lod_valid_o = eof_v_s6;
    assign lod_val_o   = v_stat_s6;

    // -------------------------------------------------------------------------
    // Sequential Pipeline (1-Cycle Synchronous Active-Low Reset)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_s1  <= 1'b0;
            sof_s1    <= 1'b0;
            eof_s1    <= 1'b0;

            valid_s2a <= 1'b0;
            sof_s2a   <= 1'b0;
            eof_s2a   <= 1'b0;

            valid_s2  <= 1'b0;
            sof_s2    <= 1'b0;
            eof_s2    <= 1'b0;

            valid_s3  <= 1'b0;
            sof_s3    <= 1'b0;
            eof_s3    <= 1'b0;

            sum_acc   <= 40'd0;
            eof_v_s4  <= 1'b0;
            eof_v_s5  <= 1'b0;
            eof_v_s6  <= 1'b0;
        end else begin
            valid_s1  <= valid_i;
            sof_s1    <= valid_i & sof_i;
            eof_s1    <= valid_i & eof_i;

            valid_s2a <= valid_s1;
            sof_s2a   <= sof_s1;
            eof_s2a   <= eof_s1;

            valid_s2  <= valid_s2a;
            sof_s2    <= sof_s2a;
            eof_s2    <= eof_s2a;

            valid_s3  <= valid_s2;
            sof_s3    <= sof_s2;
            eof_s3    <= eof_s2;

            if (valid_s3) begin
                sum_acc <= sum_next_c;
            end
            eof_v_s4  <= valid_s3 & eof_s3;

            eof_v_s5  <= eof_v_s4;
            eof_v_s6  <= eof_v_s5;
        end
    end

    // Datapath registers (ungated by reset for compact ECP5 FF packing)
    always_ff @(posedge clk) begin
        s_tok_s1   <= s_tok_i;

        u_s2a      <= u_s1_i;
        p_s2a      <= p_c;
        u_nz_s2a   <= u_nz_c;
        s_tok_s2a  <= s_tok_s1;

        m_s2       <= m_c;
        sh_s2      <= sh_c;
        s_tok_s2   <= s_tok_s2a;

        x_sq_s3    <= x_sq_c;
        s_tok_s3   <= s_tok_s2;

        if (valid_s3 && eof_s3) begin
            sum_eof_s4 <= sum_next_c;
            s_tok_s4   <= s_tok_s3;
        end

        t7_s5      <= t7_next_c;
        eps_q20_s5 <= eps_q20_c;

        v_stat_s6  <= v_stat_next_c;
    end

`ifdef FORMAL
    assign f_pipe_empty_o = (~valid_s1) & (~valid_s2a) & (~valid_s2) & (~valid_s3) &
                            (~eof_v_s4) & (~eof_v_s5) & (~eof_v_s6);
`endif

endmodule

`default_nettype wire
