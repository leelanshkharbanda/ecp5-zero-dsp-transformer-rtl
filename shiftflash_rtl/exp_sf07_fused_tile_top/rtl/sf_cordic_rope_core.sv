// =============================================================================
// sf_cordic_rope_core.sv
// Zero-DSP, Zero-EBR BAM-32 Phase-Accumulator 10-Stage Circular CORDIC-RoPE
// (Unified Top Submodule)
//
// Physically shares with sibling engines in sf_unified_nongemm_top:
//   - Stage 11 Q6.10 22b->16b saturator & output registers (via sf_shared_sat16)
//
// Preserves exact 12-cycle latency, II=1 throughput, 0 DSPs, 0 EBRs.
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

module sf_cordic_rope_core (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                valid_in,
    input  wire  signed [15:0] x_i,
    input  wire  signed [15:0] y_i,
    input  wire         [4:0]  pair_idx_i,
    input  wire                phase_adv_i,
    input  wire                phase_clr_i,
    input  wire                use_override_i,
    input  wire         [15:0] bam16_override_i,

    // Combinational Stage 10->11 rounded outputs -> sf_shared_sat16 & top regs
    output logic               valid_c_o,
    output logic signed [21:0] x_rnd_c_o,
    output logic signed [21:0] y_rnd_c_o
`ifdef FORMAL
    , output logic             f_pipe_empty_o
`endif
);

    // -------------------------------------------------------------------------
    // Hardcoded 32-entry x 32-bit BAM-32 RoPE frequency table (d_head = 64)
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
    // Stage 11: Exact Round-to-Nearest (+8 >>> 4) -> sf_shared_sat16
    // -------------------------------------------------------------------------
    logic signed [18:0] x_rnd_19_c;
    logic signed [18:0] y_rnd_19_c;

    assign x_rnd_19_c = $signed({x_pipe[10][21], x_pipe[10][21:4]}) + $signed({18'd0, x_pipe[10][3]});
    assign y_rnd_19_c = $signed({y_pipe[10][21], y_pipe[10][21:4]}) + $signed({18'd0, y_pipe[10][3]});

    assign x_rnd_c_o  = {{3{x_rnd_19_c[18]}}, x_rnd_19_c};
    assign y_rnd_c_o  = {{3{y_rnd_19_c[18]}}, y_rnd_19_c};
    assign valid_c_o  = valid_pipe[10];

    // -------------------------------------------------------------------------
    // Valid Pipeline & Phase Valid Mask (Strict 1-Cycle Synchronous Reset)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_pipe       <= 11'd0;
            phase_valid_mask <= 32'd0;
        end else begin
            valid_pipe[0] <= valid_in;
            for (int s = 1; s < 11; s = s + 1) begin
                valid_pipe[s] <= valid_pipe[s - 1];
            end

            if (phase_clr_i) begin
                phase_valid_mask <= 32'd0;
            end else if (valid_in && !use_override_i && phase_adv_i) begin
                phase_valid_mask[pair_idx_i] <= 1'b1;
            end
        end
    end

`ifdef FORMAL
    assign f_pipe_empty_o = (valid_pipe == 11'd0);
`endif

endmodule

`default_nettype wire
