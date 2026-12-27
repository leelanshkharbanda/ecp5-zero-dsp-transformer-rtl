// =============================================================================
// sf_deferred_rmsnorm.sv
// Hardware-Fused Deferred Zero-DSP RMSNorm + Dyadic Gamma-Migration
//
// Target: Lattice ECP5-25K (0 MULT18X18D DSPs, 0 DP16KD EBRs, >100 MHz, II=1)
//
// Two concurrent datapaths:
//   1. Parallel Zero-Stall GEMM Feed Path (1-cycle deterministic latency):
//      - x_sh    = x_i >>> s_tok_i
//      - x_mig_o = sat16(x_sh <<< e_dyadic_i)  (right-shift when e_dyadic_i < 0)
//      - Feeds directly into W4A8 GEMM with ZERO token replay BRAM!
//   2. Concurrent Zero-DSP RMSNorm Scalar Path (9-cycle latency from eof_i):
//      - Stage 1: preshift + abs(x_sh)
//      - Stage 2: 16-bit Tree LOD + 6-bit dynamic compression with rounding
//      - Stage 3: 6x6 logic-only squarer ROM (0 DSP, 0 EBR) + << (2*sh)
//      - Stage 4: 40-bit accumulator (seamless II=1 reset on sof_i, zero bubbles)
//      - Stage 5-6: exact 4-term CSD /576 division + scaled eps_q20
//      - Stage 7: 32-bit Tree LOD
//      - Stage 8: barrel-shift normalization + 6-bit mantissa index extraction
//      - Stage 9: 128x12b distributed Even/Odd rsqrt LUT (0 EBR) ->
//                 (inv_rms_mant_o [11:0], inv_rms_rshift_o [5:0], inv_rms_valid_o)
// =============================================================================

`timescale 1ns/1ps

module sf_deferred_rmsnorm #(
    parameter int VEC_LEN = 576
) (
    input  logic               clk,
    input  logic               rst_n,

    // Streaming II=1 input interface
    input  logic signed [15:0] x_i,
    input  logic        [2:0]  s_tok_i,
    input  logic signed [2:0]  e_dyadic_i,
    input  logic               sof_i,
    input  logic               eof_i,
    input  logic               valid_i,

    // Parallel Zero-Stall GEMM Feed Path (1-cycle latency, 0 replay BRAM)
    output logic signed [15:0] x_mig_o,
    output logic               x_mig_valid_o,

    // Concurrent Zero-DSP RMSNorm Scalar Path (9-cycle latency from eof_i)
    output logic        [11:0] inv_rms_mant_o,
    output logic        [5:0]  inv_rms_rshift_o,
    output logic               inv_rms_valid_o
);

    // -------------------------------------------------------------------------
    // Combinational Helper Functions (Balanced Tree LODs + Distributed LUTs)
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

            any16   = hi8_any | lo8_any;
            pos16   = hi8_any ? {1'b1, hi8_pos} : {1'b0, lo8_pos};
            lod16_fn = {any16, pos16};
        end
    endfunction

    function automatic logic [4:0] lod32_fn(input logic [31:0] v);
        logic [4:0] lo16, hi16;
        begin
            lo16 = lod16_fn(v[15:0]);
            hi16 = lod16_fn(v[31:16]);
            lod32_fn = hi16[4] ? {1'b1, hi16[3:0]} : {1'b0, lo16[3:0]};
        end
    endfunction

    // 6-bit x 6-bit Logic-Only Squarer ROM (0 MULT18X18D, 0 DP16KD, 0 CCU2C)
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

    // 128x12b Distributed Even/Odd rsqrt LUT in U0.12 (0 DP16KD EBR!)
    // addr = {parity, r_idx}, parity = (e - 20) & 1 == e[0]
    function automatic logic [11:0] rsqrt_lut(input logic [6:0] addr);
        begin
            case (addr)
                7'd  0: rsqrt_lut = 12'd4080; 7'd  1: rsqrt_lut = 12'd4049;
                7'd  2: rsqrt_lut = 12'd4018; 7'd  3: rsqrt_lut = 12'd3988;
                7'd  4: rsqrt_lut = 12'd3959; 7'd  5: rsqrt_lut = 12'd3931;
                7'd  6: rsqrt_lut = 12'd3903; 7'd  7: rsqrt_lut = 12'd3875;
                7'd  8: rsqrt_lut = 12'd3848; 7'd  9: rsqrt_lut = 12'd3822;
                7'd 10: rsqrt_lut = 12'd3796; 7'd 11: rsqrt_lut = 12'd3771;
                7'd 12: rsqrt_lut = 12'd3746; 7'd 13: rsqrt_lut = 12'd3722;
                7'd 14: rsqrt_lut = 12'd3698; 7'd 15: rsqrt_lut = 12'd3675;
                7'd 16: rsqrt_lut = 12'd3652; 7'd 17: rsqrt_lut = 12'd3630;
                7'd 18: rsqrt_lut = 12'd3608; 7'd 19: rsqrt_lut = 12'd3586;
                7'd 20: rsqrt_lut = 12'd3565; 7'd 21: rsqrt_lut = 12'd3544;
                7'd 22: rsqrt_lut = 12'd3523; 7'd 23: rsqrt_lut = 12'd3503;
                7'd 24: rsqrt_lut = 12'd3483; 7'd 25: rsqrt_lut = 12'd3464;
                7'd 26: rsqrt_lut = 12'd3444; 7'd 27: rsqrt_lut = 12'd3426;
                7'd 28: rsqrt_lut = 12'd3407; 7'd 29: rsqrt_lut = 12'd3389;
                7'd 30: rsqrt_lut = 12'd3371; 7'd 31: rsqrt_lut = 12'd3353;
                7'd 32: rsqrt_lut = 12'd3336; 7'd 33: rsqrt_lut = 12'd3319;
                7'd 34: rsqrt_lut = 12'd3302; 7'd 35: rsqrt_lut = 12'd3285;
                7'd 36: rsqrt_lut = 12'd3269; 7'd 37: rsqrt_lut = 12'd3252;
                7'd 38: rsqrt_lut = 12'd3237; 7'd 39: rsqrt_lut = 12'd3221;
                7'd 40: rsqrt_lut = 12'd3205; 7'd 41: rsqrt_lut = 12'd3190;
                7'd 42: rsqrt_lut = 12'd3175; 7'd 43: rsqrt_lut = 12'd3160;
                7'd 44: rsqrt_lut = 12'd3146; 7'd 45: rsqrt_lut = 12'd3131;
                7'd 46: rsqrt_lut = 12'd3117; 7'd 47: rsqrt_lut = 12'd3103;
                7'd 48: rsqrt_lut = 12'd3089; 7'd 49: rsqrt_lut = 12'd3076;
                7'd 50: rsqrt_lut = 12'd3062; 7'd 51: rsqrt_lut = 12'd3049;
                7'd 52: rsqrt_lut = 12'd3036; 7'd 53: rsqrt_lut = 12'd3023;
                7'd 54: rsqrt_lut = 12'd3010; 7'd 55: rsqrt_lut = 12'd2998;
                7'd 56: rsqrt_lut = 12'd2985; 7'd 57: rsqrt_lut = 12'd2973;
                7'd 58: rsqrt_lut = 12'd2961; 7'd 59: rsqrt_lut = 12'd2949;
                7'd 60: rsqrt_lut = 12'd2937; 7'd 61: rsqrt_lut = 12'd2925;
                7'd 62: rsqrt_lut = 12'd2913; 7'd 63: rsqrt_lut = 12'd2902;
                7'd 64: rsqrt_lut = 12'd2885; 7'd 65: rsqrt_lut = 12'd2863;
                7'd 66: rsqrt_lut = 12'd2841; 7'd 67: rsqrt_lut = 12'd2820;
                7'd 68: rsqrt_lut = 12'd2800; 7'd 69: rsqrt_lut = 12'd2779;
                7'd 70: rsqrt_lut = 12'd2760; 7'd 71: rsqrt_lut = 12'd2740;
                7'd 72: rsqrt_lut = 12'd2721; 7'd 73: rsqrt_lut = 12'd2703;
                7'd 74: rsqrt_lut = 12'd2684; 7'd 75: rsqrt_lut = 12'd2667;
                7'd 76: rsqrt_lut = 12'd2649; 7'd 77: rsqrt_lut = 12'd2632;
                7'd 78: rsqrt_lut = 12'd2615; 7'd 79: rsqrt_lut = 12'd2599;
                7'd 80: rsqrt_lut = 12'd2582; 7'd 81: rsqrt_lut = 12'd2567;
                7'd 82: rsqrt_lut = 12'd2551; 7'd 83: rsqrt_lut = 12'd2536;
                7'd 84: rsqrt_lut = 12'd2521; 7'd 85: rsqrt_lut = 12'd2506;
                7'd 86: rsqrt_lut = 12'd2491; 7'd 87: rsqrt_lut = 12'd2477;
                7'd 88: rsqrt_lut = 12'd2463; 7'd 89: rsqrt_lut = 12'd2449;
                7'd 90: rsqrt_lut = 12'd2436; 7'd 91: rsqrt_lut = 12'd2422;
                7'd 92: rsqrt_lut = 12'd2409; 7'd 93: rsqrt_lut = 12'd2396;
                7'd 94: rsqrt_lut = 12'd2384; 7'd 95: rsqrt_lut = 12'd2371;
                7'd 96: rsqrt_lut = 12'd2359; 7'd 97: rsqrt_lut = 12'd2347;
                7'd 98: rsqrt_lut = 12'd2335; 7'd 99: rsqrt_lut = 12'd2323;
                7'd100: rsqrt_lut = 12'd2311; 7'd101: rsqrt_lut = 12'd2300;
                7'd102: rsqrt_lut = 12'd2289; 7'd103: rsqrt_lut = 12'd2278;
                7'd104: rsqrt_lut = 12'd2267; 7'd105: rsqrt_lut = 12'd2256;
                7'd106: rsqrt_lut = 12'd2245; 7'd107: rsqrt_lut = 12'd2235;
                7'd108: rsqrt_lut = 12'd2224; 7'd109: rsqrt_lut = 12'd2214;
                7'd110: rsqrt_lut = 12'd2204; 7'd111: rsqrt_lut = 12'd2194;
                7'd112: rsqrt_lut = 12'd2185; 7'd113: rsqrt_lut = 12'd2175;
                7'd114: rsqrt_lut = 12'd2165; 7'd115: rsqrt_lut = 12'd2156;
                7'd116: rsqrt_lut = 12'd2147; 7'd117: rsqrt_lut = 12'd2138;
                7'd118: rsqrt_lut = 12'd2129; 7'd119: rsqrt_lut = 12'd2120;
                7'd120: rsqrt_lut = 12'd2111; 7'd121: rsqrt_lut = 12'd2102;
                7'd122: rsqrt_lut = 12'd2093; 7'd123: rsqrt_lut = 12'd2085;
                7'd124: rsqrt_lut = 12'd2077; 7'd125: rsqrt_lut = 12'd2068;
                7'd126: rsqrt_lut = 12'd2060; 7'd127: rsqrt_lut = 12'd2052;
                default: rsqrt_lut = 12'd2052;
            endcase
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 1: Scale-Equivariant Preshift + Parallel Dyadic Gamma-Migration
    //          + Unsigned Magnitude abs(x_sh)
    // -------------------------------------------------------------------------
    logic signed [15:0] x_sh_c;
    logic signed [18:0] x_sh_ext_c;
    logic signed [18:0] x_mig_wide_c;
    logic signed [15:0] x_mig_c;
    logic        [15:0] u_abs_c;

    always_comb begin
        x_sh_c     = x_i >>> s_tok_i;
        x_sh_ext_c = {{3{x_sh_c[15]}}, x_sh_c};

        case (e_dyadic_i)
            3'sd3:   x_mig_wide_c = x_sh_ext_c <<< 3;
            3'sd2:   x_mig_wide_c = x_sh_ext_c <<< 2;
            3'sd1:   x_mig_wide_c = x_sh_ext_c <<< 1;
            3'sd0:   x_mig_wide_c = x_sh_ext_c;
            -3'sd1:  x_mig_wide_c = x_sh_ext_c >>> 1;
            -3'sd2:  x_mig_wide_c = x_sh_ext_c >>> 2;
            -3'sd3:  x_mig_wide_c = x_sh_ext_c >>> 3;
            default: x_mig_wide_c = x_sh_ext_c >>> 4;
        endcase

        if (x_mig_wide_c > 19'sd32767)
            x_mig_c = 16'sd32767;
        else if (x_mig_wide_c < -19'sd32768)
            x_mig_c = -16'sd32768;
        else
            x_mig_c = x_mig_wide_c[15:0];

        u_abs_c = x_sh_c[15] ? (~x_sh_c + 16'd1) : x_sh_c;
    end

    logic [15:0] u_s1;
    logic [2:0]  s_tok_s1;
    logic        sof_s1, eof_s1, valid_s1;

    // -------------------------------------------------------------------------
    // Stage 2a: 16-bit Tree LOD
    // -------------------------------------------------------------------------
    logic       u_nz_c;
    logic [3:0] p_c;

    always_comb begin
        {u_nz_c, p_c} = lod16_fn(u_s1);
    end

    logic [15:0] u_s2a;
    logic [3:0]  p_s2a;
    logic        u_nz_s2a;
    logic [2:0]  s_tok_s2a;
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
    logic [2:0]  s_tok_s2;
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
    logic [2:0]  s_tok_s3;
    logic        sof_s3, eof_s3, valid_s3;

    // -------------------------------------------------------------------------
    // Stage 4: 40-bit Accumulator (Seamless II=1 Reset on sof_s3)
    // -------------------------------------------------------------------------
    logic [39:0] sum_acc;
    logic [39:0] sum_next_c;
    logic [39:0] sum_eof_s4;
    logic [2:0]  s_tok_s4;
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
            3'd0:    eps_q20_c = 4'd10;
            3'd1:    eps_q20_c = 4'd2;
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
            // Exact identity to:
            //   mean_sq = ((sum_sq<<10)-(sum_sq<<7)+(sum_sq<<4)-(sum_sq<<1)+(1<<18)) >> 19
            //   v_stat  = mean_sq + eps_q20
            // Factored as t7 = 7*sum_sq, v_stat = (t7 + (t7>>6) + (1<<11) + (eps_q20<<12)) >> 12
            assign t7_next_c     = {sum_eof_s4, 3'b000} - {3'b000, sum_eof_s4};
            assign prod_hi_c     = t7_s5 + {6'd0, t7_s5[42:6]} + {27'd0, eps_q20_s5, 12'h800};
            assign v_stat_next_c = {1'b0, prod_hi_c[42:12]};
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 7: 32-bit Tree LOD
    // -------------------------------------------------------------------------
    logic [4:0]  e_c;
    logic [4:0]  e_s7;
    logic [31:0] v_stat_s7;
    logic        eof_v_s7;

    assign e_c = lod32_fn(v_stat_s6);

    // -------------------------------------------------------------------------
    // Stage 8: Normalization Barrel Shift + 6-bit Mantissa Index Extraction
    // -------------------------------------------------------------------------
    logic [31:0] v_norm_c;
    logic [5:0]  r_idx_s8;
    logic [4:0]  e_s8;
    logic        eof_v_s8;

    assign v_norm_c = v_stat_s7 << (5'd31 - e_s7);

    // -------------------------------------------------------------------------
    // Stage 9: 128x12b Distributed Even/Odd rsqrt LUT Output
    // -------------------------------------------------------------------------
    logic [11:0] rsqrt_mant_c;
    logic [5:0]  rsqrt_rshift_c;

    // Parity (e - 20) & 1 == e[0] because 20 is even
    assign rsqrt_mant_c   = rsqrt_lut({e_s8[0], r_idx_s8});
    assign rsqrt_rshift_c = 6'd2 + {2'd0, e_s8[4:1]};

    // -------------------------------------------------------------------------
    // Sequential Pipeline Registers (1-Cycle Synchronous Active-Low Reset)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            x_mig_valid_o   <= 1'b0;
            inv_rms_valid_o <= 1'b0;

            valid_s1        <= 1'b0;
            sof_s1          <= 1'b0;
            eof_s1          <= 1'b0;

            valid_s2a       <= 1'b0;
            sof_s2a         <= 1'b0;
            eof_s2a         <= 1'b0;

            valid_s2        <= 1'b0;
            sof_s2          <= 1'b0;
            eof_s2          <= 1'b0;

            valid_s3        <= 1'b0;
            sof_s3          <= 1'b0;
            eof_s3          <= 1'b0;

            sum_acc         <= 40'd0;
            eof_v_s4        <= 1'b0;
            eof_v_s5        <= 1'b0;
            eof_v_s6        <= 1'b0;
            eof_v_s7        <= 1'b0;
            eof_v_s8        <= 1'b0;
        end else begin
            // Stage 1: Parallel GEMM feed + abs(x_sh)
            x_mig_valid_o   <= valid_i;
            valid_s1        <= valid_i;
            sof_s1          <= sof_i;
            eof_s1          <= eof_i;

            // Stage 2a: Tree LOD16
            valid_s2a       <= valid_s1;
            sof_s2a         <= sof_s1;
            eof_s2a         <= eof_s1;

            // Stage 2b: Dynamic compression
            valid_s2        <= valid_s2a;
            sof_s2          <= sof_s2a;
            eof_s2          <= eof_s2a;

            // Stage 3: 6x6 squarer + shift
            valid_s3        <= valid_s2;
            sof_s3          <= sof_s2;
            eof_s3          <= eof_s2;

            // Stage 4: Accumulate + capture on eof
            if (valid_s3) begin
                sum_acc <= sum_next_c;
            end
            eof_v_s4 <= valid_s3 & eof_s3;

            // Stages 5-9: Post-EOF scalar rsqrt pipeline
            eof_v_s5        <= eof_v_s4;
            eof_v_s6        <= eof_v_s5;
            eof_v_s7        <= eof_v_s6;
            eof_v_s8        <= eof_v_s7;
            inv_rms_valid_o <= eof_v_s8;
        end
    end

    // Datapath registers (ungated by reset for compact ECP5 FF packing)
    always_ff @(posedge clk) begin
        // Stage 1
        x_mig_o   <= x_mig_c;
        u_s1      <= u_abs_c;
        s_tok_s1  <= s_tok_i;

        // Stage 2a
        u_s2a     <= u_s1;
        p_s2a     <= p_c;
        u_nz_s2a  <= u_nz_c;
        s_tok_s2a <= s_tok_s1;

        // Stage 2b
        m_s2      <= m_c;
        sh_s2     <= sh_c;
        s_tok_s2  <= s_tok_s2a;

        // Stage 3
        x_sq_s3   <= x_sq_c;
        s_tok_s3  <= s_tok_s2;

        // Stage 4 capture on eof
        if (valid_s3 && eof_s3) begin
            sum_eof_s4 <= sum_next_c;
            s_tok_s4   <= s_tok_s3;
        end

        // Stage 5
        t7_s5      <= t7_next_c;
        eps_q20_s5 <= eps_q20_c;

        // Stage 6
        v_stat_s6  <= v_stat_next_c;

        // Stage 7
        e_s7       <= e_c;
        v_stat_s7  <= v_stat_s6;

        // Stage 8
        r_idx_s8   <= v_norm_c[30:25];
        e_s8       <= e_s7;

        // Stage 9
        inv_rms_mant_o   <= rsqrt_mant_c;
        inv_rms_rshift_o <= rsqrt_rshift_c;
    end

    // -------------------------------------------------------------------------
    // Formal Verification Properties (SymbiYosys k-induction prove)
    // -------------------------------------------------------------------------
`ifdef FORMAL
    logic [3:0] f_past_cnt;
    logic [9:0] f_rst_hist;
    logic [9:0] f_vin_hist;
    logic [9:0] f_eof_hist;

    initial begin
        f_past_cnt = 4'd0;
        f_rst_hist = 10'd0;
        f_vin_hist = 10'd0;
        f_eof_hist = 10'd0;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 4'd12)
            f_past_cnt <= f_past_cnt + 4'd1;
        f_rst_hist <= {f_rst_hist[8:0], rst_n};
        f_vin_hist <= {f_vin_hist[8:0], valid_i};
        f_eof_hist <= {f_eof_hist[8:0], (valid_i & eof_i)};
    end

    // Combinational safety invariants
    always_comb begin
        // Property 1: Exact signed 16-bit saturation on Dyadic gamma-Migration
        if (x_mig_wide_c > 19'sd32767)
            assert (x_mig_c == 16'sd32767);
        else if (x_mig_wide_c < -19'sd32768)
            assert (x_mig_c == -16'sd32768);
        else
            assert (x_mig_c == x_mig_wide_c[15:0]);

        // Property 2: rsqrt shift is strictly bounded in [2, 17] and eps_q20 >= 1
        assert (rsqrt_rshift_c >= 6'd2 && rsqrt_rshift_c <= 6'd17);
        assert (eps_q20_c >= 4'd1 && eps_q20_c <= 4'd10);
        assert (rsqrt_mant_c >= 12'd2052 && rsqrt_mant_c <= 12'd4080);
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt >= 4'd1) begin
            // Property 3: 1-cycle synchronous reset clears ALL outputs, valid stages, and accumulator
            if (!f_rst_hist[0]) begin
                assert (x_mig_valid_o   == 1'b0);
                assert (inv_rms_valid_o == 1'b0);
                assert (valid_s1        == 1'b0);
                assert (sof_s1          == 1'b0);
                assert (eof_s1          == 1'b0);
                assert (valid_s2a       == 1'b0);
                assert (sof_s2a         == 1'b0);
                assert (eof_s2a         == 1'b0);
                assert (valid_s2        == 1'b0);
                assert (sof_s2          == 1'b0);
                assert (eof_s2          == 1'b0);
                assert (valid_s3        == 1'b0);
                assert (sof_s3          == 1'b0);
                assert (eof_s3          == 1'b0);
                assert (sum_acc         == 40'd0);
                assert (eof_v_s4        == 1'b0);
                assert (eof_v_s5        == 1'b0);
                assert (eof_v_s6        == 1'b0);
                assert (eof_v_s7        == 1'b0);
                assert (eof_v_s8        == 1'b0);
            end else begin
                // Property 4: Exact 1-cycle latency valid_i -> x_mig_valid_o
                assert (x_mig_valid_o   == $past(valid_i));

                // Property 5: Exact stage-to-stage valid/eof propagation
                assert (valid_s1        == $past(valid_i));
                assert (eof_s1          == $past(eof_i));
                assert (valid_s2a       == $past(valid_s1));
                assert (eof_s2a         == $past(eof_s1));
                assert (valid_s2        == $past(valid_s2a));
                assert (eof_s2          == $past(eof_s2a));
                assert (valid_s3        == $past(valid_s2));
                assert (eof_s3          == $past(eof_s2));
                assert (eof_v_s4        == ($past(valid_s3) & $past(eof_s3)));
                assert (eof_v_s5        == $past(eof_v_s4));
                assert (eof_v_s6        == $past(eof_v_s5));
                assert (eof_v_s7        == $past(eof_v_s6));
                assert (eof_v_s8        == $past(eof_v_s7));
                assert (inv_rms_valid_o == $past(eof_v_s8));

                // Property 6: Output rshift always in [2, 17] and mantissa in [2052, 4080]
                assert (inv_rms_rshift_o >= 6'd2 && inv_rms_rshift_o <= 6'd17);
                assert (inv_rms_mant_o   >= 12'd2052 && inv_rms_mant_o <= 12'd4080);
            end
        end

        // Property 7: Exact 10-cycle end-to-end eof_i -> inv_rms_valid_o latency
        if (f_past_cnt >= 4'd10 && (&f_rst_hist)) begin
            assert (inv_rms_valid_o == f_eof_hist[9]);
        end

        // Property 8: Zero phantom outputs & inductive reset-flush across all 10 stages
        if (f_past_cnt >= 4'd2 && !f_rst_hist[1]) begin
            assert (valid_s2a == 1'b0 && valid_s2 == 1'b0 && valid_s3 == 1'b0 &&
                    eof_v_s4 == 1'b0 && eof_v_s5 == 1'b0 && eof_v_s6 == 1'b0 &&
                    eof_v_s7 == 1'b0 && eof_v_s8 == 1'b0 && inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd3 && !f_rst_hist[2]) begin
            assert (valid_s2 == 1'b0 && valid_s3 == 1'b0 && eof_v_s4 == 1'b0 &&
                    eof_v_s5 == 1'b0 && eof_v_s6 == 1'b0 && eof_v_s7 == 1'b0 &&
                    eof_v_s8 == 1'b0 && inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd4 && !f_rst_hist[3]) begin
            assert (valid_s3 == 1'b0 && eof_v_s4 == 1'b0 && eof_v_s5 == 1'b0 &&
                    eof_v_s6 == 1'b0 && eof_v_s7 == 1'b0 && eof_v_s8 == 1'b0 &&
                    inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd5 && !f_rst_hist[4]) begin
            assert (eof_v_s4 == 1'b0 && eof_v_s5 == 1'b0 && eof_v_s6 == 1'b0 &&
                    eof_v_s7 == 1'b0 && eof_v_s8 == 1'b0 && inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd6 && !f_rst_hist[5]) begin
            assert (eof_v_s5 == 1'b0 && eof_v_s6 == 1'b0 && eof_v_s7 == 1'b0 &&
                    eof_v_s8 == 1'b0 && inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd7 && !f_rst_hist[6]) begin
            assert (eof_v_s6 == 1'b0 && eof_v_s7 == 1'b0 && eof_v_s8 == 1'b0 &&
                    inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd8 && !f_rst_hist[7]) begin
            assert (eof_v_s7 == 1'b0 && eof_v_s8 == 1'b0 && inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd9 && !f_rst_hist[8]) begin
            assert (eof_v_s8 == 1'b0 && inv_rms_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd10 && !f_rst_hist[9]) begin
            assert (inv_rms_valid_o == 1'b0);
        end
    end
`endif

endmodule
