// =============================================================================
// sf_rmsnorm_2pass_baseline.sv
// Conventional 2-Pass BRAM-Buffered + DSP RMSNorm Baseline (D = 576)
//
// Target: Lattice ECP5-25K apples-to-apples comparison against sf_deferred_rmsnorm
//
// Resources intentionally used by conventional 2-pass design:
//   - 1 x DP16KD EBR (1024x16b token replay buffer)
//   - 3 x MULT18X18D DSPs:
//       * DSP 1: Pass 1 exact 16x16 squarer (x_sh * x_sh)
//       * DSP 2: Pass 2 normalization multiply (x_buf * inv_rms_mant)
//       * DSP 3: Pass 2 gamma scale multiply (x_norm * gamma_q610)
//   - Stall penalty: Full 589-cycle activation-to-first-output stall before
//     downstream GEMM can receive element 0 (vs 1 cycle in sf_deferred_rmsnorm).
// =============================================================================

`timescale 1ns/1ps

module sf_rmsnorm_2pass_baseline #(
    parameter int VEC_LEN = 576
) (
    input  logic               clk,
    input  logic               rst_n,

    // Pass 1 streaming input interface (II=1 over 576 elements)
    input  logic signed [15:0] x_i,
    input  logic        [2:0]  s_tok_i,
    input  logic               sof_i,
    input  logic               eof_i,
    input  logic               valid_i,
    output logic               ready_o,

    // Pass 2 gamma port (Q6.10 signed 16-bit, indexed by gamma_addr_o)
    input  logic signed [15:0] gamma_i,
    output logic        [9:0]  gamma_addr_o,

    // Pass 2 normalized streaming output (II=1 over 576 elements after full stall)
    output logic signed [15:0] y_o,
    output logic               y_valid_o,
    output logic               y_sof_o,
    output logic               y_eof_o
);

    // -------------------------------------------------------------------------
    // Shared Tree LOD & 128x12b Distributed rsqrt LUT (Identical to Deferred Core)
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
    // 2-Pass Control FSM
    // -------------------------------------------------------------------------
    localparam logic [1:0] ST_PASS1      = 2'd0;
    localparam logic [1:0] ST_WAIT_RSQRT = 2'd1;
    localparam logic [1:0] ST_PASS2      = 2'd2;

    logic [1:0] state;
    logic [9:0] wr_ptr;
    logic [9:0] rd_ptr;
    logic [9:0] tok_last_addr;

    assign ready_o      = (state == ST_PASS1);
    assign gamma_addr_o = rd_ptr;

    wire accept_p1 = (state == ST_PASS1) && valid_i;
    wire [9:0] wr_addr_c = sof_i ? 10'd0 : wr_ptr;

    // -------------------------------------------------------------------------
    // 1024x16b Token Replay Buffer -> Maps to 1 x DP16KD EBR on ECP5!
    // -------------------------------------------------------------------------
    logic signed [15:0] x_sh_c;
    assign x_sh_c = x_i >>> s_tok_i;

    logic signed [15:0] x_buf [0:1023];
    logic signed [15:0] x_rd_r1;

    always_ff @(posedge clk) begin
        if (accept_p1) begin
            x_buf[wr_addr_c] <= x_sh_c;
        end
        x_rd_r1 <= x_buf[rd_ptr];
    end

    // -------------------------------------------------------------------------
    // Pass 1: DSP #1 Exact 16x16 Squarer (MULT18X18D) + 40-bit Accumulator
    // -------------------------------------------------------------------------
    logic signed [15:0] x_sh_p1;
    logic        [2:0]  s_tok_p1;
    logic               sof_p1, eof_p1, valid_p1;

    logic signed [31:0] sq_prod_c;
    logic        [30:0] x_sq_p2;
    logic        [2:0]  s_tok_p2;
    logic               sof_p2, eof_p2, valid_p2;

    assign sq_prod_c = x_sh_p1 * x_sh_p1;

    logic [39:0] sum_acc;
    logic [39:0] sum_next_c;
    logic [39:0] sum_eof_p3;
    logic [2:0]  s_tok_p3;
    logic        eof_v_p3;

    assign sum_next_c = sof_p2 ? {9'd0, x_sq_p2} : (sum_acc + {9'd0, x_sq_p2});

    // -------------------------------------------------------------------------
    // Post-EOF rsqrt Scalar Pipeline (Exact Same CSD /576 + LOD32 + 128x12 LUT)
    // -------------------------------------------------------------------------
    logic [3:0]  eps_q20_c;
    logic [3:0]  eps_q20_p4;
    logic [42:0] t7_p4;
    logic        eof_v_p4;
    logic [31:0] v_stat_p5;
    logic        eof_v_p5;
    logic [4:0]  e_p6;
    logic [31:0] v_stat_p6;
    logic        eof_v_p6;
    logic [5:0]  r_idx_p7;
    logic [4:0]  e_p7;
    logic        eof_v_p7;

    logic [11:0] inv_rms_mant_reg;
    logic [5:0]  inv_rms_rshift_reg;
    logic        rsqrt_done;

    always_comb begin
        case (s_tok_p3)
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
            assign t7_next_c     = {3'd0, (sum_eof_p3 + 40'd32) >> 6};
            assign prod_hi_c     = 43'd0;
            assign v_stat_next_c = t7_p4[31:0] + {28'd0, eps_q20_p4};
        end else begin : gen_div576
            assign t7_next_c     = {sum_eof_p3, 3'b000} - {3'b000, sum_eof_p3};
            assign prod_hi_c     = t7_p4 + {6'd0, t7_p4[42:6]} + {27'd0, eps_q20_p4, 12'h800};
            assign v_stat_next_c = {1'b0, prod_hi_c[42:12]};
        end
    endgenerate

    logic [4:0]  e_c;
    logic [31:0] v_norm_c;
    logic [11:0] rsqrt_mant_c;
    logic [5:0]  rsqrt_rshift_c;

    assign e_c            = lod32_fn(v_stat_p5);
    assign v_norm_c       = v_stat_p6 << (5'd31 - e_p6);
    assign rsqrt_mant_c   = rsqrt_lut({e_p7[0], r_idx_p7});
    assign rsqrt_rshift_c = 6'd2 + {2'd0, e_p7[4:1]};

    // -------------------------------------------------------------------------
    // Pass 2 Replay & DSP Scaling Pipeline (DSP #2 + DSP #3)
    // -------------------------------------------------------------------------
    logic signed [15:0] gamma_r1;
    logic               p2_v_r1, p2_sof_r1, p2_eof_r1;

    // DSP #2 (MULT18X18D): x_buf * inv_rms_mant (signed 16b x unsigned 12b)
    logic signed [28:0] prod_norm_c;
    logic signed [28:0] prod_norm_r2;
    logic signed [15:0] gamma_r2;
    logic               p2_v_r2, p2_sof_r2, p2_eof_r2;

    assign prod_norm_c = $signed(x_rd_r1) * $signed({1'b0, inv_rms_mant_reg});

    // Shift + saturate to Q6.10
    logic signed [28:0] norm_sh_c;
    logic signed [15:0] x_norm_c;
    logic signed [15:0] x_norm_r3;
    logic signed [15:0] gamma_r3;
    logic               p2_v_r3, p2_sof_r3, p2_eof_r3;

    always_comb begin
        norm_sh_c = prod_norm_r2 >>> inv_rms_rshift_reg;
        if (norm_sh_c > 29'sd32767)
            x_norm_c = 16'sd32767;
        else if (norm_sh_c < -29'sd32768)
            x_norm_c = -16'sd32768;
        else
            x_norm_c = norm_sh_c[15:0];
    end

    // DSP #3 (MULT18X18D): x_norm * gamma (signed 16b x signed 16b)
    logic signed [31:0] prod_gamma_c;
    logic signed [31:0] prod_gamma_r4;
    logic               p2_v_r4, p2_sof_r4, p2_eof_r4;

    assign prod_gamma_c = x_norm_r3 * gamma_r3;

    // Q6.10 rescale + round + saturate
    logic signed [31:0] y_round_c;
    logic signed [21:0] y_scaled_c;
    logic signed [15:0] y_sat_c;

    always_comb begin
        y_round_c  = prod_gamma_r4 + 32'sd512;
        y_scaled_c = y_round_c[31:10];
        if (y_scaled_c > 22'sd32767)
            y_sat_c = 16'sd32767;
        else if (y_scaled_c < -22'sd32768)
            y_sat_c = -16'sd32768;
        else
            y_sat_c = y_scaled_c[15:0];
    end

    // -------------------------------------------------------------------------
    // Sequential Control & Valid Pipeline (1-Cycle Synchronous Reset)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state         <= ST_PASS1;
            wr_ptr        <= 10'd0;
            rd_ptr        <= 10'd0;
            tok_last_addr <= 10'd0;

            valid_p1      <= 1'b0;
            sof_p1        <= 1'b0;
            eof_p1        <= 1'b0;

            valid_p2      <= 1'b0;
            sof_p2        <= 1'b0;
            eof_p2        <= 1'b0;

            sum_acc       <= 40'd0;
            eof_v_p3      <= 1'b0;
            eof_v_p4      <= 1'b0;
            eof_v_p5      <= 1'b0;
            eof_v_p6      <= 1'b0;
            eof_v_p7      <= 1'b0;
            rsqrt_done    <= 1'b0;

            p2_v_r1       <= 1'b0;
            p2_sof_r1     <= 1'b0;
            p2_eof_r1     <= 1'b0;

            p2_v_r2       <= 1'b0;
            p2_sof_r2     <= 1'b0;
            p2_eof_r2     <= 1'b0;

            p2_v_r3       <= 1'b0;
            p2_sof_r3     <= 1'b0;
            p2_eof_r3     <= 1'b0;

            p2_v_r4       <= 1'b0;
            p2_sof_r4     <= 1'b0;
            p2_eof_r4     <= 1'b0;

            y_valid_o     <= 1'b0;
            y_sof_o       <= 1'b0;
            y_eof_o       <= 1'b0;
        end else begin
            // FSM transitions
            case (state)
                ST_PASS1: begin
                    if (valid_i) begin
                        if (eof_i) begin
                            tok_last_addr <= wr_addr_c;
                            wr_ptr        <= 10'd0;
                            state         <= ST_WAIT_RSQRT;
                        end else begin
                            wr_ptr        <= wr_addr_c + 10'd1;
                        end
                    end
                end

                ST_WAIT_RSQRT: begin
                    if (rsqrt_done) begin
                        rd_ptr <= 10'd0;
                        state  <= ST_PASS2;
                    end
                end

                ST_PASS2: begin
                    if (rd_ptr == tok_last_addr) begin
                        rd_ptr <= 10'd0;
                        state  <= ST_PASS1;
                    end else begin
                        rd_ptr <= rd_ptr + 10'd1;
                    end
                end

                default: state <= ST_PASS1;
            endcase

            // Pass 1 pipeline valids
            valid_p1 <= accept_p1;
            sof_p1   <= sof_i;
            eof_p1   <= eof_i;

            valid_p2 <= valid_p1;
            sof_p2   <= sof_p1;
            eof_p2   <= eof_p1;

            if (valid_p2) begin
                sum_acc <= sum_next_c;
            end
            eof_v_p3   <= valid_p2 & eof_p2;
            eof_v_p4   <= eof_v_p3;
            eof_v_p5   <= eof_v_p4;
            eof_v_p6   <= eof_v_p5;
            eof_v_p7   <= eof_v_p6;
            rsqrt_done <= eof_v_p7;

            // Pass 2 replay pipeline valids
            p2_v_r1   <= (state == ST_PASS2);
            p2_sof_r1 <= (state == ST_PASS2) && (rd_ptr == 10'd0);
            p2_eof_r1 <= (state == ST_PASS2) && (rd_ptr == tok_last_addr);

            p2_v_r2   <= p2_v_r1;
            p2_sof_r2 <= p2_sof_r1;
            p2_eof_r2 <= p2_eof_r1;

            p2_v_r3   <= p2_v_r2;
            p2_sof_r3 <= p2_sof_r2;
            p2_eof_r3 <= p2_eof_r2;

            p2_v_r4   <= p2_v_r3;
            p2_sof_r4 <= p2_sof_r3;
            p2_eof_r4 <= p2_eof_r3;

            y_valid_o <= p2_v_r4;
            y_sof_o   <= p2_sof_r4;
            y_eof_o   <= p2_eof_r4;
        end
    end

    // Datapath registers
    always_ff @(posedge clk) begin
        // Pass 1 DSP #1 & rsqrt pipeline
        x_sh_p1  <= x_sh_c;
        s_tok_p1 <= s_tok_i;

        x_sq_p2  <= sq_prod_c[30:0];
        s_tok_p2 <= s_tok_p1;

        if (valid_p2 && eof_p2) begin
            sum_eof_p3 <= sum_next_c;
            s_tok_p3   <= s_tok_p2;
        end

        t7_p4      <= t7_next_c;
        eps_q20_p4 <= eps_q20_c;
        v_stat_p5  <= v_stat_next_c;
        e_p6       <= e_c;
        v_stat_p6  <= v_stat_p5;
        r_idx_p7   <= v_norm_c[30:25];
        e_p7       <= e_p6;

        if (eof_v_p7) begin
            inv_rms_mant_reg   <= rsqrt_mant_c;
            inv_rms_rshift_reg <= rsqrt_rshift_c;
        end

        // Pass 2 DSP #2 & DSP #3 pipeline
        gamma_r1      <= gamma_i;
        prod_norm_r2  <= prod_norm_c;
        gamma_r2      <= gamma_r1;
        x_norm_r3     <= x_norm_c;
        gamma_r3      <= gamma_r2;
        prod_gamma_r4 <= prod_gamma_c;
        y_o           <= y_sat_c;
    end

    // -------------------------------------------------------------------------
    // Formal Verification Properties (SymbiYosys k-induction prove)
    // -------------------------------------------------------------------------
`ifdef FORMAL
    logic [3:0] f_past_cnt;
    logic [5:0] f_rst_hist;

    initial begin
        f_past_cnt = 4'd0;
        f_rst_hist = 6'd0;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 4'd10)
            f_past_cnt <= f_past_cnt + 4'd1;
        f_rst_hist <= {f_rst_hist[4:0], rst_n};
    end

    always_comb begin
        // Property 1: Saturation bounds on Pass 2 DSP outputs
        if (norm_sh_c > 29'sd32767)
            assert (x_norm_c == 16'sd32767);
        else if (norm_sh_c < -29'sd32768)
            assert (x_norm_c == -16'sd32768);
        else
            assert (x_norm_c == norm_sh_c[15:0]);

        if (y_scaled_c > 22'sd32767)
            assert (y_sat_c == 16'sd32767);
        else if (y_scaled_c < -22'sd32768)
            assert (y_sat_c == -16'sd32768);
        else
            assert (y_sat_c == y_scaled_c[15:0]);

        // Property 2: ready_o strictly matches ST_PASS1
        assert (ready_o == (state == ST_PASS1));
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt >= 4'd1) begin
            // Property 3: 1-cycle synchronous reset clears ALL outputs, FSM, and pipeline valids
            if (!f_rst_hist[0]) begin
                assert (state      == ST_PASS1);
                assert (ready_o    == 1'b1);
                assert (wr_ptr     == 10'd0);
                assert (rd_ptr     == 10'd0);
                assert (sum_acc    == 40'd0);
                assert (valid_p1   == 1'b0);
                assert (valid_p2   == 1'b0);
                assert (eof_v_p3   == 1'b0);
                assert (eof_v_p4   == 1'b0);
                assert (eof_v_p5   == 1'b0);
                assert (eof_v_p6   == 1'b0);
                assert (eof_v_p7   == 1'b0);
                assert (rsqrt_done == 1'b0);
                assert (p2_v_r1    == 1'b0);
                assert (p2_v_r2    == 1'b0);
                assert (p2_v_r3    == 1'b0);
                assert (p2_v_r4    == 1'b0);
                assert (y_valid_o  == 1'b0);
                assert (y_sof_o    == 1'b0);
                assert (y_eof_o    == 1'b0);
            end else begin
                // Property 4: Exact Pass 2 stage-to-stage valid propagation
                assert (p2_v_r2   == $past(p2_v_r1));
                assert (p2_v_r3   == $past(p2_v_r2));
                assert (p2_v_r4   == $past(p2_v_r3));
                assert (y_valid_o == $past(p2_v_r4));
                assert (y_sof_o   == $past(p2_sof_r4));
                assert (y_eof_o   == $past(p2_eof_r4));
            end
        end

        // Property 5: Zero phantom y_valid_o & inductive reset-flush across Pass 2 pipeline
        if (f_past_cnt >= 4'd2 && !f_rst_hist[1]) begin
            assert (p2_v_r2 == 1'b0 && p2_v_r3 == 1'b0 && p2_v_r4 == 1'b0 && y_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd3 && !f_rst_hist[2]) begin
            assert (p2_v_r3 == 1'b0 && p2_v_r4 == 1'b0 && y_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd4 && !f_rst_hist[3]) begin
            assert (p2_v_r4 == 1'b0 && y_valid_o == 1'b0);
        end
        if (f_past_cnt >= 4'd5 && !f_rst_hist[4]) begin
            assert (y_valid_o == 1'b0);
        end
    end
`endif

endmodule
