// =============================================================================
// sf_shared_lod_rom.sv
// Physically Shared 32-bit Tree LOD + 32-bit Barrel Shifter + Unified 192x12b
// Distributed Normalization ROM (0 DSPs, 0 EBRs, 3-cycle latency, II = 1)
//
// Time-shared between:
//   - mode_recip_i == 1'b0 (Deferred RMSNorm):
//       addr = {1'b0, e[0], r_idx} -> [0..63] even rsqrt, [64..127] odd rsqrt
//       rshift = 2 + (e >> 1)  in [2, 17]
//   - mode_recip_i == 1'b1 (Dual-Anchor Shift-FlashAttn):
//       addr = {2'b10, r_idx}      -> [128..191] 1/m reciprocal
//       rshift = e + 12        in [12, 43]
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

module sf_shared_lod_rom (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        valid_i,
    input  wire        mode_recip_i,
    input  wire [31:0] val_i,

    output logic       valid_o,
    output logic       is_recip_o,
    output logic [11:0] mant_o,
    output logic [5:0]  rshift_o
`ifdef FORMAL
    , output logic      f_pipe_empty_o
    , output logic      f_v_s1_o
    , output logic      f_mode_s1_o
    , output logic      f_v_s2_o
    , output logic      f_mode_s2_o
`endif
);

    // -------------------------------------------------------------------------
    // Shared 32-bit Binary Tree Leading-One Detector (~3 LUT4 levels, 0 DSPs)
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
    // Unified 192x12b Distributed LUT (0 DP16KD EBRs — pure LUT4/PFUMX fabric!)
    //   - rsqrt_128x12_lut [0..63]:  Even-exponent RMSNorm rsqrt(1+(i+0.5)/64)*4096
    //   - rsqrt_128x12_lut [64..127]: Odd-exponent RMSNorm rsqrt(2*(1+(i+0.5)/64))*4096
    //   - recip_64x12_lut  [0..63]:  Shift-FlashAttn 1/(1+(i+0.5)/64)*4096
    // Split as 128+64 combinational functions so Yosys memory_libmap never
    // promotes the 192-entry table to a DP16KD EBR, while ABC9 jointly optimizes
    // all 12 output bits behind the mode_s2 mux!
    // -------------------------------------------------------------------------
    function automatic logic [11:0] rsqrt_128x12_lut(input logic [6:0] addr);
        begin
            case (addr)
                // Even rsqrt [0..63]
                7'd  0: rsqrt_128x12_lut = 12'd4080; 7'd  1: rsqrt_128x12_lut = 12'd4049;
                7'd  2: rsqrt_128x12_lut = 12'd4018; 7'd  3: rsqrt_128x12_lut = 12'd3988;
                7'd  4: rsqrt_128x12_lut = 12'd3959; 7'd  5: rsqrt_128x12_lut = 12'd3931;
                7'd  6: rsqrt_128x12_lut = 12'd3903; 7'd  7: rsqrt_128x12_lut = 12'd3875;
                7'd  8: rsqrt_128x12_lut = 12'd3848; 7'd  9: rsqrt_128x12_lut = 12'd3822;
                7'd 10: rsqrt_128x12_lut = 12'd3796; 7'd 11: rsqrt_128x12_lut = 12'd3771;
                7'd 12: rsqrt_128x12_lut = 12'd3746; 7'd 13: rsqrt_128x12_lut = 12'd3722;
                7'd 14: rsqrt_128x12_lut = 12'd3698; 7'd 15: rsqrt_128x12_lut = 12'd3675;
                7'd 16: rsqrt_128x12_lut = 12'd3652; 7'd 17: rsqrt_128x12_lut = 12'd3630;
                7'd 18: rsqrt_128x12_lut = 12'd3608; 7'd 19: rsqrt_128x12_lut = 12'd3586;
                7'd 20: rsqrt_128x12_lut = 12'd3565; 7'd 21: rsqrt_128x12_lut = 12'd3544;
                7'd 22: rsqrt_128x12_lut = 12'd3523; 7'd 23: rsqrt_128x12_lut = 12'd3503;
                7'd 24: rsqrt_128x12_lut = 12'd3483; 7'd 25: rsqrt_128x12_lut = 12'd3464;
                7'd 26: rsqrt_128x12_lut = 12'd3444; 7'd 27: rsqrt_128x12_lut = 12'd3426;
                7'd 28: rsqrt_128x12_lut = 12'd3407; 7'd 29: rsqrt_128x12_lut = 12'd3389;
                7'd 30: rsqrt_128x12_lut = 12'd3371; 7'd 31: rsqrt_128x12_lut = 12'd3353;
                7'd 32: rsqrt_128x12_lut = 12'd3336; 7'd 33: rsqrt_128x12_lut = 12'd3319;
                7'd 34: rsqrt_128x12_lut = 12'd3302; 7'd 35: rsqrt_128x12_lut = 12'd3285;
                7'd 36: rsqrt_128x12_lut = 12'd3269; 7'd 37: rsqrt_128x12_lut = 12'd3252;
                7'd 38: rsqrt_128x12_lut = 12'd3237; 7'd 39: rsqrt_128x12_lut = 12'd3221;
                7'd 40: rsqrt_128x12_lut = 12'd3205; 7'd 41: rsqrt_128x12_lut = 12'd3190;
                7'd 42: rsqrt_128x12_lut = 12'd3175; 7'd 43: rsqrt_128x12_lut = 12'd3160;
                7'd 44: rsqrt_128x12_lut = 12'd3146; 7'd 45: rsqrt_128x12_lut = 12'd3131;
                7'd 46: rsqrt_128x12_lut = 12'd3117; 7'd 47: rsqrt_128x12_lut = 12'd3103;
                7'd 48: rsqrt_128x12_lut = 12'd3089; 7'd 49: rsqrt_128x12_lut = 12'd3076;
                7'd 50: rsqrt_128x12_lut = 12'd3062; 7'd 51: rsqrt_128x12_lut = 12'd3049;
                7'd 52: rsqrt_128x12_lut = 12'd3036; 7'd 53: rsqrt_128x12_lut = 12'd3023;
                7'd 54: rsqrt_128x12_lut = 12'd3010; 7'd 55: rsqrt_128x12_lut = 12'd2998;
                7'd 56: rsqrt_128x12_lut = 12'd2985; 7'd 57: rsqrt_128x12_lut = 12'd2973;
                7'd 58: rsqrt_128x12_lut = 12'd2961; 7'd 59: rsqrt_128x12_lut = 12'd2949;
                7'd 60: rsqrt_128x12_lut = 12'd2937; 7'd 61: rsqrt_128x12_lut = 12'd2925;
                7'd 62: rsqrt_128x12_lut = 12'd2913; 7'd 63: rsqrt_128x12_lut = 12'd2902;

                // Odd rsqrt [64..127]
                7'd 64: rsqrt_128x12_lut = 12'd2885; 7'd 65: rsqrt_128x12_lut = 12'd2863;
                7'd 66: rsqrt_128x12_lut = 12'd2841; 7'd 67: rsqrt_128x12_lut = 12'd2820;
                7'd 68: rsqrt_128x12_lut = 12'd2800; 7'd 69: rsqrt_128x12_lut = 12'd2779;
                7'd 70: rsqrt_128x12_lut = 12'd2760; 7'd 71: rsqrt_128x12_lut = 12'd2740;
                7'd 72: rsqrt_128x12_lut = 12'd2721; 7'd 73: rsqrt_128x12_lut = 12'd2703;
                7'd 74: rsqrt_128x12_lut = 12'd2684; 7'd 75: rsqrt_128x12_lut = 12'd2667;
                7'd 76: rsqrt_128x12_lut = 12'd2649; 7'd 77: rsqrt_128x12_lut = 12'd2632;
                7'd 78: rsqrt_128x12_lut = 12'd2615; 7'd 79: rsqrt_128x12_lut = 12'd2599;
                7'd 80: rsqrt_128x12_lut = 12'd2582; 7'd 81: rsqrt_128x12_lut = 12'd2567;
                7'd 82: rsqrt_128x12_lut = 12'd2551; 7'd 83: rsqrt_128x12_lut = 12'd2536;
                7'd 84: rsqrt_128x12_lut = 12'd2521; 7'd 85: rsqrt_128x12_lut = 12'd2506;
                7'd 86: rsqrt_128x12_lut = 12'd2491; 7'd 87: rsqrt_128x12_lut = 12'd2477;
                7'd 88: rsqrt_128x12_lut = 12'd2463; 7'd 89: rsqrt_128x12_lut = 12'd2449;
                7'd 90: rsqrt_128x12_lut = 12'd2436; 7'd 91: rsqrt_128x12_lut = 12'd2422;
                7'd 92: rsqrt_128x12_lut = 12'd2409; 7'd 93: rsqrt_128x12_lut = 12'd2396;
                7'd 94: rsqrt_128x12_lut = 12'd2384; 7'd 95: rsqrt_128x12_lut = 12'd2371;
                7'd 96: rsqrt_128x12_lut = 12'd2359; 7'd 97: rsqrt_128x12_lut = 12'd2347;
                7'd 98: rsqrt_128x12_lut = 12'd2335; 7'd 99: rsqrt_128x12_lut = 12'd2323;
                7'd100: rsqrt_128x12_lut = 12'd2311; 7'd101: rsqrt_128x12_lut = 12'd2300;
                7'd102: rsqrt_128x12_lut = 12'd2289; 7'd103: rsqrt_128x12_lut = 12'd2278;
                7'd104: rsqrt_128x12_lut = 12'd2267; 7'd105: rsqrt_128x12_lut = 12'd2256;
                7'd106: rsqrt_128x12_lut = 12'd2245; 7'd107: rsqrt_128x12_lut = 12'd2235;
                7'd108: rsqrt_128x12_lut = 12'd2224; 7'd109: rsqrt_128x12_lut = 12'd2214;
                7'd110: rsqrt_128x12_lut = 12'd2204; 7'd111: rsqrt_128x12_lut = 12'd2194;
                7'd112: rsqrt_128x12_lut = 12'd2185; 7'd113: rsqrt_128x12_lut = 12'd2175;
                7'd114: rsqrt_128x12_lut = 12'd2165; 7'd115: rsqrt_128x12_lut = 12'd2156;
                7'd116: rsqrt_128x12_lut = 12'd2147; 7'd117: rsqrt_128x12_lut = 12'd2138;
                7'd118: rsqrt_128x12_lut = 12'd2129; 7'd119: rsqrt_128x12_lut = 12'd2120;
                7'd120: rsqrt_128x12_lut = 12'd2111; 7'd121: rsqrt_128x12_lut = 12'd2102;
                7'd122: rsqrt_128x12_lut = 12'd2093; 7'd123: rsqrt_128x12_lut = 12'd2085;
                7'd124: rsqrt_128x12_lut = 12'd2077; 7'd125: rsqrt_128x12_lut = 12'd2068;
                7'd126: rsqrt_128x12_lut = 12'd2060; 7'd127: rsqrt_128x12_lut = 12'd2052;
                default: rsqrt_128x12_lut = 12'd2052;
            endcase
        end
    endfunction

    function automatic logic [11:0] recip_64x12_lut(input logic [5:0] addr);
        begin
            case (addr)
                6'd 0: recip_64x12_lut = 12'd4064; 6'd 1: recip_64x12_lut = 12'd4002;
                6'd 2: recip_64x12_lut = 12'd3942; 6'd 3: recip_64x12_lut = 12'd3884;
                6'd 4: recip_64x12_lut = 12'd3827; 6'd 5: recip_64x12_lut = 12'd3772;
                6'd 6: recip_64x12_lut = 12'd3718; 6'd 7: recip_64x12_lut = 12'd3666;
                6'd 8: recip_64x12_lut = 12'd3616; 6'd 9: recip_64x12_lut = 12'd3567;
                6'd10: recip_64x12_lut = 12'd3519; 6'd11: recip_64x12_lut = 12'd3472;
                6'd12: recip_64x12_lut = 12'd3427; 6'd13: recip_64x12_lut = 12'd3383;
                6'd14: recip_64x12_lut = 12'd3339; 6'd15: recip_64x12_lut = 12'd3297;
                6'd16: recip_64x12_lut = 12'd3256; 6'd17: recip_64x12_lut = 12'd3216;
                6'd18: recip_64x12_lut = 12'd3178; 6'd19: recip_64x12_lut = 12'd3139;
                6'd20: recip_64x12_lut = 12'd3102; 6'd21: recip_64x12_lut = 12'd3066;
                6'd22: recip_64x12_lut = 12'd3031; 6'd23: recip_64x12_lut = 12'd2996;
                6'd24: recip_64x12_lut = 12'd2962; 6'd25: recip_64x12_lut = 12'd2929;
                6'd26: recip_64x12_lut = 12'd2897; 6'd27: recip_64x12_lut = 12'd2865;
                6'd28: recip_64x12_lut = 12'd2834; 6'd29: recip_64x12_lut = 12'd2804;
                6'd30: recip_64x12_lut = 12'd2774; 6'd31: recip_64x12_lut = 12'd2745;
                6'd32: recip_64x12_lut = 12'd2717; 6'd33: recip_64x12_lut = 12'd2689;
                6'd34: recip_64x12_lut = 12'd2661; 6'd35: recip_64x12_lut = 12'd2635;
                6'd36: recip_64x12_lut = 12'd2608; 6'd37: recip_64x12_lut = 12'd2583;
                6'd38: recip_64x12_lut = 12'd2558; 6'd39: recip_64x12_lut = 12'd2533;
                6'd40: recip_64x12_lut = 12'd2509; 6'd41: recip_64x12_lut = 12'd2485;
                6'd42: recip_64x12_lut = 12'd2461; 6'd43: recip_64x12_lut = 12'd2439;
                6'd44: recip_64x12_lut = 12'd2416; 6'd45: recip_64x12_lut = 12'd2394;
                6'd46: recip_64x12_lut = 12'd2372; 6'd47: recip_64x12_lut = 12'd2351;
                6'd48: recip_64x12_lut = 12'd2330; 6'd49: recip_64x12_lut = 12'd2310;
                6'd50: recip_64x12_lut = 12'd2289; 6'd51: recip_64x12_lut = 12'd2270;
                6'd52: recip_64x12_lut = 12'd2250; 6'd53: recip_64x12_lut = 12'd2231;
                6'd54: recip_64x12_lut = 12'd2212; 6'd55: recip_64x12_lut = 12'd2194;
                6'd56: recip_64x12_lut = 12'd2175; 6'd57: recip_64x12_lut = 12'd2158;
                6'd58: recip_64x12_lut = 12'd2140; 6'd59: recip_64x12_lut = 12'd2123;
                6'd60: recip_64x12_lut = 12'd2106; 6'd61: recip_64x12_lut = 12'd2089;
                6'd62: recip_64x12_lut = 12'd2072; 6'd63: recip_64x12_lut = 12'd2056;
                default: recip_64x12_lut = 12'd2056;
            endcase
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 1: 32-bit Tree LOD
    // -------------------------------------------------------------------------
    logic [4:0]  e_c;
    logic        v_s1;
    logic        mode_s1;
    logic [4:0]  e_s1;
    logic [31:0] val_s1;

    assign e_c = tree_lod32(val_i);

    // -------------------------------------------------------------------------
    // Stage 2: 32-bit Left Barrel Shift + 6-bit Mantissa Index Extraction
    // -------------------------------------------------------------------------
    logic [31:0] val_norm_c;
    logic        v_s2;
    logic        mode_s2;
    logic [4:0]  e_s2;
    logic [5:0]  r_idx_s2;

    assign val_norm_c = val_s1 << (5'd31 - e_s1);

    // -------------------------------------------------------------------------
    // Stage 3: Unified 192x12b Distributed LUT + Shift Exponent Calculation
    // -------------------------------------------------------------------------
    logic [11:0] rsqrt_mant_c;
    logic [11:0] recip_mant_c;
    logic [11:0] mant_c;
    logic [5:0]  rshift_c;

    assign rsqrt_mant_c = rsqrt_128x12_lut({e_s2[0], r_idx_s2});
    assign recip_mant_c = recip_64x12_lut(r_idx_s2);
    assign mant_c       = mode_s2 ? recip_mant_c : rsqrt_mant_c;
    assign rshift_c     = mode_s2 ? ({1'b0, e_s2} + 6'd12) : (6'd2 + {2'd0, e_s2[4:1]});

    // -------------------------------------------------------------------------
    // Sequential Pipeline (1-Cycle Synchronous Active-Low Reset)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            v_s1       <= 1'b0;
            mode_s1    <= 1'b0;
            v_s2       <= 1'b0;
            mode_s2    <= 1'b0;
            valid_o    <= 1'b0;
            is_recip_o <= 1'b0;
            mant_o     <= 12'd0;
            rshift_o   <= 6'd0;
        end else begin
            v_s1       <= valid_i;
            mode_s1    <= mode_recip_i;

            v_s2       <= v_s1;
            mode_s2    <= mode_s1;

            valid_o    <= v_s2;
            is_recip_o <= mode_s2;
            mant_o     <= mant_c;
            rshift_o   <= rshift_c;
        end
    end

    // Datapath registers (ungated by reset for compact ECP5 FF packing)
    always_ff @(posedge clk) begin
        e_s1     <= e_c;
        val_s1   <= val_i;

        e_s2     <= e_s1;
        r_idx_s2 <= val_norm_c[30:25];
    end

`ifdef FORMAL
    assign f_pipe_empty_o = (~v_s1) & (~v_s2) & (~valid_o);
    assign f_v_s1_o       = v_s1;
    assign f_mode_s1_o    = mode_s1;
    assign f_v_s2_o       = v_s2;
    assign f_mode_s2_o    = mode_s2;
`endif

endmodule

`default_nettype wire
