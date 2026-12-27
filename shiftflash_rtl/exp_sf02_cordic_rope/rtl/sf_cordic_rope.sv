// Zero-DSP, Zero-BRAM BAM-32 Phase-Accumulator 10-Stage Circular CORDIC-RoPE
// Target: Lattice ECP5 (0 MULT18X18D, 0 DP16KD, II = 1, 12-cycle latency)
//
// Input/Output format:
//   - x_i, y_i : signed Q6.10 ([-32.0, +31.9990234375], scale 2^10 = 1024)
//   - x_o, y_o : signed Q6.10 unscaled CORDIC output (K_10 * x', K_10 * y'),
//                where K_10 = prod_{i=0..9} sqrt(1 + 2^(-2i)) = 1.646759211140.
//                The 1/K_10^2 gain is folded offline into 1/sqrt(d_head).
//   - BAM-32   : 32-entry x 32-bit frequency ROM PHI_BAM32[0..31] for d_head=64,
//                theta_base=10000.0, paired with a 32x32 distributed phase
//                accumulator + 1-cycle lazy-clear valid mask (0 BRAM).
//   - Reset    : 1-cycle active-low synchronous rst_n clears valid_out, all
//                11 internal pipeline stage valid bits, and phase_valid_mask.

module sf_cordic_rope (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic signed [15:0] x_i,
    input  logic signed [15:0] y_i,
    input  logic        [4:0]  pair_idx_i,
    input  logic               phase_adv_i,
    input  logic               phase_clr_i,
    input  logic               use_override_i,
    input  logic        [15:0] bam16_override_i,
    output logic               valid_out,
    output logic signed [15:0] x_o,
    output logic signed [15:0] y_o
);

    // -------------------------------------------------------------------------
    // Hardcoded 32-entry x 32-bit BAM-32 RoPE frequency table (d_head = 64)
    // theta_k = 10000^(-2*k/64), phi_k = round((theta_k / (2*pi)) * 2^32)
    // -------------------------------------------------------------------------
    logic [31:0] phi_bam32_c;

    always_comb begin
        unique case (pair_idx_i)
            5'd0:  phi_bam32_c = 32'h28BE60DC;
            5'd1:  phi_bam32_c = 32'h1E8DAE2A;
            5'd2:  phi_bam32_c = 32'h16E96ECB;
            5'd3:  phi_bam32_c = 32'h112E743F;
            5'd4:  phi_bam32_c = 32'h0CE26010;
            5'd5:  phi_bam32_c = 32'h09A96EB8;
            5'd6:  phi_bam32_c = 32'h073ED00D;
            5'd7:  phi_bam32_c = 32'h056EE9CF;
            5'd8:  phi_bam32_c = 32'h041309B0;
            5'd9:  phi_bam32_c = 32'h030E2B04;
            5'd10: phi_bam32_c = 32'h024A8B14;
            5'd11: phi_bam32_c = 32'h01B7D86D;
            5'd12: phi_bam32_c = 32'h0149D668;
            5'd13: phi_bam32_c = 32'h00F757DF;
            5'd14: phi_bam32_c = 32'h00B97B35;
            5'd15: phi_bam32_c = 32'h008B1761;
            5'd16: phi_bam32_c = 32'h00684DC5;
            5'd17: phi_bam32_c = 32'h004E3780;
            5'd18: phi_bam32_c = 32'h003AA782;
            5'd19: phi_bam32_c = 32'h002BFC0B;
            5'd20: phi_bam32_c = 32'h0020FBD7;
            5'd21: phi_bam32_c = 32'h0018BBFD;
            5'd22: phi_bam32_c = 32'h00128C52;
            5'd23: phi_bam32_c = 32'h000DE8BD;
            5'd24: phi_bam32_c = 32'h000A6E2D;
            5'd25: phi_bam32_c = 32'h0007D25A;
            5'd26: phi_bam32_c = 32'h0005DD8D;
            5'd27: phi_bam32_c = 32'h00046601;
            5'd28: phi_bam32_c = 32'h00034C62;
            5'd29: phi_bam32_c = 32'h00027933;
            5'd30: phi_bam32_c = 32'h0001DAD5;
            5'd31: phi_bam32_c = 32'h00016413;
            default: phi_bam32_c = 32'h00000000;
        endcase
    end

    // -------------------------------------------------------------------------
    // Distributed BAM-32 Phase Accumulator (0 BRAM, 1-cycle clear via mask)
    // -------------------------------------------------------------------------
    (* ram_style = "distributed", syn_ramstyle = "distributed" *)
    logic [31:0] phase_mem [0:31];
    logic [31:0] phase_valid_mask;

    logic [31:0] phase_cur_c;
    logic [31:0] phase_next_c;
    logic        phase_wr_en_c;
    logic [15:0] bam16_sel_c;

    assign phase_cur_c   = phase_valid_mask[pair_idx_i] ? phase_mem[pair_idx_i] : 32'd0;
    assign phase_next_c  = phase_cur_c + phi_bam32_c;
    assign phase_wr_en_c = rst_n && !phase_clr_i && valid_in && !use_override_i && phase_adv_i;
    assign bam16_sel_c   = use_override_i ? bam16_override_i : phase_cur_c[31:16];

    always_ff @(posedge clk) begin
        if (phase_wr_en_c) begin
            phase_mem[pair_idx_i] <= phase_next_c;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 0: Exact Top-2-Bit Quadrant Pre-Rotation -> [0, pi/2)
    // Internal format: 22-bit signed (16-bit Q6.10 + 4 guard LSBs + 2 headroom MSBs)
    // -------------------------------------------------------------------------
    logic               swap_c;
    logic               neg_x_c;
    logic               neg_y_c;
    logic signed [17:0] x_sw_c;
    logic signed [17:0] y_sw_c;
    logic signed [17:0] x0_18_c;
    logic signed [17:0] y0_18_c;
    logic signed [21:0] x0_c;
    logic signed [21:0] y0_c;
    logic signed [15:0] z0_c;

    assign swap_c  = bam16_sel_c[14];
    assign neg_x_c = bam16_sel_c[15] ^ bam16_sel_c[14];
    assign neg_y_c = bam16_sel_c[15];

    assign x_sw_c  = swap_c ? {{2{y_i[15]}}, y_i} : {{2{x_i[15]}}, x_i};
    assign y_sw_c  = swap_c ? {{2{x_i[15]}}, x_i} : {{2{y_i[15]}}, y_i};

    assign x0_18_c = $signed(neg_x_c ? ~x_sw_c : x_sw_c) + $signed({17'd0, neg_x_c});
    assign y0_18_c = $signed(neg_y_c ? ~y_sw_c : y_sw_c) + $signed({17'd0, neg_y_c});

    assign x0_c    = {x0_18_c, 4'b0000};
    assign y0_c    = {y0_18_c, 4'b0000};
    assign z0_c    = {2'b00, bam16_sel_c[13:0]};

    // -------------------------------------------------------------------------
    // Pipeline Registers: Stage 0 (pre-rot) + Stages 1..10 (10 CORDIC iterations)
    // -------------------------------------------------------------------------
    logic signed [21:0] x_pipe [0:10];
    logic signed [21:0] y_pipe [0:10];
    logic signed [15:0] z_pipe [0:9];
    logic        [10:0] valid_pipe;

    // Hardcoded 16-bit ATAN_BAM16[0..9] = round((atan(2^-i) / (2*pi)) * 65536)
    function automatic logic signed [15:0] atan_bam16_fn(input int idx);
        case (idx)
            0: atan_bam16_fn = 16'sd8192;
            1: atan_bam16_fn = 16'sd4836;
            2: atan_bam16_fn = 16'sd2555;
            3: atan_bam16_fn = 16'sd1297;
            4: atan_bam16_fn = 16'sd651;
            5: atan_bam16_fn = 16'sd326;
            6: atan_bam16_fn = 16'sd163;
            7: atan_bam16_fn = 16'sd81;
            8: atan_bam16_fn = 16'sd41;
            9: atan_bam16_fn = 16'sd20;
            default: atan_bam16_fn = 16'sd0;
        endcase
    endfunction

    always_ff @(posedge clk) begin
        x_pipe[0] <= x0_c;
        y_pipe[0] <= y0_c;
        z_pipe[0] <= z0_c;
    end

    genvar st;
    generate
        for (st = 0; st < 10; st = st + 1) begin : g_cordic_stage
            localparam logic signed [15:0] ATAN_VAL = atan_bam16_fn(st);
            logic signed [21:0] x_sh_c;
            logic signed [21:0] y_sh_c;
            logic signed [21:0] x_nxt_c;
            logic signed [21:0] y_nxt_c;
            logic signed [15:0] z_nxt_c;
            logic               sub_x_c;
            logic               sub_y_c;

            // Single shared CCU2C add/sub per coordinate via XOR + carry-in
            assign sub_x_c = ~z_pipe[st][15];
            assign sub_y_c =  z_pipe[st][15];
            assign x_sh_c  = x_pipe[st] >>> st;
            assign y_sh_c  = y_pipe[st] >>> st;

            assign x_nxt_c = x_pipe[st] + $signed(sub_x_c ? ~y_sh_c : y_sh_c) + $signed({21'd0, sub_x_c});
            assign y_nxt_c = y_pipe[st] + $signed(sub_y_c ? ~x_sh_c : x_sh_c) + $signed({21'd0, sub_y_c});
            assign z_nxt_c = z_pipe[st] + $signed(sub_x_c ? ~ATAN_VAL : ATAN_VAL) + $signed({15'd0, sub_x_c});

            always_ff @(posedge clk) begin
                x_pipe[st + 1] <= x_nxt_c;
                y_pipe[st + 1] <= y_nxt_c;
            end

            if (st < 9) begin : g_z_reg
                always_ff @(posedge clk) begin
                    z_pipe[st + 1] <= z_nxt_c;
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 11: Round-to-Nearest (+8 >>> 4) and Saturate to Signed Q6.10
    // -------------------------------------------------------------------------
    logic signed [21:0] x_rnd_c;
    logic signed [21:0] y_rnd_c;
    logic signed [15:0] x_sat_c;
    logic signed [15:0] y_sat_c;

    assign x_rnd_c = (x_pipe[10] + 22'sd8) >>> 4;
    assign y_rnd_c = (y_pipe[10] + 22'sd8) >>> 4;

    always_comb begin
        if (x_rnd_c > 22'sd32767)
            x_sat_c = 16'sd32767;
        else if (x_rnd_c < -22'sd32768)
            x_sat_c = -16'sd32768;
        else
            x_sat_c = x_rnd_c[15:0];

        if (y_rnd_c > 22'sd32767)
            y_sat_c = 16'sd32767;
        else if (y_rnd_c < -22'sd32768)
            y_sat_c = -16'sd32768;
        else
            y_sat_c = y_rnd_c[15:0];
    end

    always_ff @(posedge clk) begin
        x_o <= x_sat_c;
        y_o <= y_sat_c;
    end

    // -------------------------------------------------------------------------
    // Valid Pipeline & Phase Valid Mask (Strict 1-Cycle Synchronous Reset)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_pipe       <= 11'd0;
            valid_out        <= 1'b0;
            phase_valid_mask <= 32'd0;
        end else begin
            valid_pipe[0] <= valid_in;
            for (int s = 1; s < 11; s = s + 1) begin
                valid_pipe[s] <= valid_pipe[s - 1];
            end
            valid_out <= valid_pipe[10];

            if (phase_clr_i) begin
                phase_valid_mask <= 32'd0;
            end else if (valid_in && !use_override_i && phase_adv_i) begin
                phase_valid_mask[pair_idx_i] <= 1'b1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Formal Verification Properties (SymbiYosys k-induction prove)
    // -------------------------------------------------------------------------
`ifdef FORMAL
    logic [4:0]  f_past_cnt;
    logic [11:0] f_rst_hist;
    logic [11:0] f_vin_hist;

    initial begin
        f_past_cnt = 5'd0;
        f_rst_hist = 12'd0;
        f_vin_hist = 12'd0;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 5'd20)
            f_past_cnt <= f_past_cnt + 5'd1;
        f_rst_hist <= {f_rst_hist[10:0], rst_n};
        f_vin_hist <= {f_vin_hist[10:0], valid_in};
    end

    always_comb begin
        // Property 1: Exact Q6.10 output saturation bounds
        if (x_rnd_c > 22'sd32767)
            assert (x_sat_c == 16'sd32767);
        else if (x_rnd_c < -22'sd32768)
            assert (x_sat_c == -16'sd32768);
        else
            assert ($signed(x_sat_c) == x_rnd_c[15:0]);

        if (y_rnd_c > 22'sd32767)
            assert (y_sat_c == 16'sd32767);
        else if (y_rnd_c < -22'sd32768)
            assert (y_sat_c == -16'sd32768);
        else
            assert ($signed(y_sat_c) == y_rnd_c[15:0]);
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt >= 5'd1) begin
            // Property 2: 1-cycle synchronous reset clears valid_out, ALL 11 stage valids, and phase_valid_mask
            if (!f_rst_hist[0]) begin
                assert (valid_pipe       == 11'd0);
                assert (valid_out        == 1'b0);
                assert (phase_valid_mask == 32'd0);
            end else begin
                // Property 3: Exact 1-cycle stage-to-stage valid shift when rst_n == 1
                assert (valid_pipe[0]  == $past(valid_in));
                assert (valid_pipe[1]  == $past(valid_pipe[0]));
                assert (valid_pipe[2]  == $past(valid_pipe[1]));
                assert (valid_pipe[3]  == $past(valid_pipe[2]));
                assert (valid_pipe[4]  == $past(valid_pipe[3]));
                assert (valid_pipe[5]  == $past(valid_pipe[4]));
                assert (valid_pipe[6]  == $past(valid_pipe[5]));
                assert (valid_pipe[7]  == $past(valid_pipe[6]));
                assert (valid_pipe[8]  == $past(valid_pipe[7]));
                assert (valid_pipe[9]  == $past(valid_pipe[8]));
                assert (valid_pipe[10] == $past(valid_pipe[9]));
                assert (valid_out      == $past(valid_pipe[10]));

                // Property 4: phase_clr_i clears phase_valid_mask in 1 cycle
                if ($past(phase_clr_i)) begin
                    assert (phase_valid_mask == 32'd0);
                end
            end
        end

        // Property 5: Exact end-to-end 12-cycle latency valid_in -> valid_out
        if (f_past_cnt >= 5'd12 && (&f_rst_hist)) begin
            assert (valid_out == f_vin_hist[11]);
        end

        // Property 6: Zero phantom valid outputs after any 1-cycle reset
        if (f_past_cnt >= 5'd2  && !f_rst_hist[1])  assert (valid_out == 1'b0);
        if (f_past_cnt >= 5'd6  && !f_rst_hist[5])  assert (valid_out == 1'b0);
        if (f_past_cnt >= 5'd12 && !f_rst_hist[11]) assert (valid_out == 1'b0);
    end
`endif

endmodule
