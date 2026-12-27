// Standard SwiftKV-style DSP + BRAM RoPE Baseline
// Target: Lattice ECP5 (4x MULT18X18D + 1024x32 DP16KD Sin/Cos EBR, II = 1, 6-cycle latency)
//
// Drop-in interface match with sf_cordic_rope.sv for apples-to-apples hardware comparison:
//   - Same BAM-32 phase-accumulator front-end + direct bam16_override_i
//   - 1024-entry x 32-bit Q2.14 {cos, sin} quarter-wave LUT in DP16KD EBR
//     (4096-entry effective full circle, +/-0.00077 rad resolution)
//   - 4x 16x16 signed MULT18X18D multipliers: x*cos - y*sin, x*sin + y*cos
//   - Round-to-nearest (+8192 >>> 14) and saturate to signed Q6.10 (unit gain)
//   - Strict 1-cycle active-low synchronous rst_n clearing valid_out, all
//     5 internal pipeline stage valid bits, and phase_valid_mask.

module sf_rope_dsp_baseline (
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
    // -------------------------------------------------------------------------
    logic [31:0] phi_bam32_c;

    always_comb begin
        unique case (pair_idx_i)
            5'd0: phi_bam32_c = 32'h28BE60DC;
            5'd1: phi_bam32_c = 32'h1E8DAE2A;
            5'd2: phi_bam32_c = 32'h16E96ECB;
            5'd3: phi_bam32_c = 32'h112E743F;
            5'd4: phi_bam32_c = 32'h0CE26010;
            5'd5: phi_bam32_c = 32'h09A96EB8;
            5'd6: phi_bam32_c = 32'h073ED00D;
            5'd7: phi_bam32_c = 32'h056EE9CF;
            5'd8: phi_bam32_c = 32'h041309B0;
            5'd9: phi_bam32_c = 32'h030E2B04;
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
    // Distributed BAM-32 Phase Accumulator (same front-end as sf_cordic_rope)
    // -------------------------------------------------------------------------
    (* ram_style = "distributed", syn_ramstyle = "distributed" *)
    logic [31:0] phase_mem [0:31];
    logic [31:0] phase_valid_mask;

    logic [31:0] phase_cur_c;
    logic [31:0] phase_next_c;
    logic        phase_wr_en_c;
    logic [15:0] bam16_sel_c;
    logic [15:0] bam16_rnd_c;

    assign phase_cur_c   = phase_valid_mask[pair_idx_i] ? phase_mem[pair_idx_i] : 32'd0;
    assign phase_next_c  = phase_cur_c + phi_bam32_c;
    assign phase_wr_en_c = rst_n && !phase_clr_i && valid_in && !use_override_i && phase_adv_i;
    assign bam16_sel_c   = use_override_i ? bam16_override_i : phase_cur_c[31:16];
    assign bam16_rnd_c   = bam16_sel_c + 16'd8;

    always_ff @(posedge clk) begin
        if (phase_wr_en_c) begin
            phase_mem[pair_idx_i] <= phase_next_c;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 0: Register input pair, quadrant, and 10-bit Sin/Cos ROM address
    // -------------------------------------------------------------------------
    logic signed [15:0] x_s0, y_s0;
    logic        [1:0]  quad_s0;
    logic        [9:0]  rom_addr_s0;

    always_ff @(posedge clk) begin
        x_s0        <= x_i;
        y_s0        <= y_i;
        quad_s0     <= bam16_rnd_c[15:14];
        rom_addr_s0 <= bam16_rnd_c[13:4];
    end

    // -------------------------------------------------------------------------
    // Stage 1: 1024-entry x 32-bit Q2.14 {cos, sin} Quarter-Wave BRAM (DP16KD)
    // -------------------------------------------------------------------------
    (* ram_style = "block", syn_ramstyle = "block_ram" *)
    logic [31:0] sincos_rom [0:1023];

    initial begin
        sincos_rom[0] = 32'h40000000;
        sincos_rom[1] = 32'h40000019;
        sincos_rom[2] = 32'h40000032;
        sincos_rom[3] = 32'h4000004B;
        sincos_rom[4] = 32'h40000065;
        sincos_rom[5] = 32'h4000007E;
        sincos_rom[6] = 32'h3FFF0097;
        sincos_rom[7] = 32'h3FFF00B0;
        sincos_rom[8] = 32'h3FFF00C9;
        sincos_rom[9] = 32'h3FFE00E2;
        sincos_rom[10] = 32'h3FFE00FB;
        sincos_rom[11] = 32'h3FFE0114;
        sincos_rom[12] = 32'h3FFD012E;
        sincos_rom[13] = 32'h3FFD0147;
        sincos_rom[14] = 32'h3FFC0160;
        sincos_rom[15] = 32'h3FFC0179;
        sincos_rom[16] = 32'h3FFB0192;
        sincos_rom[17] = 32'h3FFA01AB;
        sincos_rom[18] = 32'h3FFA01C4;
        sincos_rom[19] = 32'h3FF901DD;
        sincos_rom[20] = 32'h3FF801F7;
        sincos_rom[21] = 32'h3FF70210;
        sincos_rom[22] = 32'h3FF70229;
        sincos_rom[23] = 32'h3FF60242;
        sincos_rom[24] = 32'h3FF5025B;
        sincos_rom[25] = 32'h3FF40274;
        sincos_rom[26] = 32'h3FF3028D;
        sincos_rom[27] = 32'h3FF202A6;
        sincos_rom[28] = 32'h3FF102C0;
        sincos_rom[29] = 32'h3FF002D9;
        sincos_rom[30] = 32'h3FEF02F2;
        sincos_rom[31] = 32'h3FED030B;
        sincos_rom[32] = 32'h3FEC0324;
        sincos_rom[33] = 32'h3FEB033D;
        sincos_rom[34] = 32'h3FEA0356;
        sincos_rom[35] = 32'h3FE8036F;
        sincos_rom[36] = 32'h3FE70388;
        sincos_rom[37] = 32'h3FE603A1;
        sincos_rom[38] = 32'h3FE403BB;
        sincos_rom[39] = 32'h3FE303D4;
        sincos_rom[40] = 32'h3FE103ED;
        sincos_rom[41] = 32'h3FE00406;
        sincos_rom[42] = 32'h3FDE041F;
        sincos_rom[43] = 32'h3FDC0438;
        sincos_rom[44] = 32'h3FDB0451;
        sincos_rom[45] = 32'h3FD9046A;
        sincos_rom[46] = 32'h3FD70483;
        sincos_rom[47] = 32'h3FD5049C;
        sincos_rom[48] = 32'h3FD404B5;
        sincos_rom[49] = 32'h3FD204CE;
        sincos_rom[50] = 32'h3FD004E7;
        sincos_rom[51] = 32'h3FCE0500;
        sincos_rom[52] = 32'h3FCC051A;
        sincos_rom[53] = 32'h3FCA0533;
        sincos_rom[54] = 32'h3FC8054C;
        sincos_rom[55] = 32'h3FC60565;
        sincos_rom[56] = 32'h3FC4057E;
        sincos_rom[57] = 32'h3FC10597;
        sincos_rom[58] = 32'h3FBF05B0;
        sincos_rom[59] = 32'h3FBD05C9;
        sincos_rom[60] = 32'h3FBB05E2;
        sincos_rom[61] = 32'h3FB805FB;
        sincos_rom[62] = 32'h3FB60614;
        sincos_rom[63] = 32'h3FB4062D;
        sincos_rom[64] = 32'h3FB10646;
        sincos_rom[65] = 32'h3FAF065F;
        sincos_rom[66] = 32'h3FAC0678;
        sincos_rom[67] = 32'h3FAA0691;
        sincos_rom[68] = 32'h3FA706AA;
        sincos_rom[69] = 32'h3FA406C3;
        sincos_rom[70] = 32'h3FA206DC;
        sincos_rom[71] = 32'h3F9F06F5;
        sincos_rom[72] = 32'h3F9C070E;
        sincos_rom[73] = 32'h3F990727;
        sincos_rom[74] = 32'h3F970740;
        sincos_rom[75] = 32'h3F940759;
        sincos_rom[76] = 32'h3F910772;
        sincos_rom[77] = 32'h3F8E078B;
        sincos_rom[78] = 32'h3F8B07A4;
        sincos_rom[79] = 32'h3F8807BD;
        sincos_rom[80] = 32'h3F8507D6;
        sincos_rom[81] = 32'h3F8207EF;
        sincos_rom[82] = 32'h3F7F0807;
        sincos_rom[83] = 32'h3F7B0820;
        sincos_rom[84] = 32'h3F780839;
        sincos_rom[85] = 32'h3F750852;
        sincos_rom[86] = 32'h3F72086B;
        sincos_rom[87] = 32'h3F6E0884;
        sincos_rom[88] = 32'h3F6B089D;
        sincos_rom[89] = 32'h3F6808B6;
        sincos_rom[90] = 32'h3F6408CF;
        sincos_rom[91] = 32'h3F6108E8;
        sincos_rom[92] = 32'h3F5D0901;
        sincos_rom[93] = 32'h3F5A0919;
        sincos_rom[94] = 32'h3F560932;
        sincos_rom[95] = 32'h3F52094B;
        sincos_rom[96] = 32'h3F4F0964;
        sincos_rom[97] = 32'h3F4B097D;
        sincos_rom[98] = 32'h3F470996;
        sincos_rom[99] = 32'h3F4309AF;
        sincos_rom[100] = 32'h3F4009C7;
        sincos_rom[101] = 32'h3F3C09E0;
        sincos_rom[102] = 32'h3F3809F9;
        sincos_rom[103] = 32'h3F340A12;
        sincos_rom[104] = 32'h3F300A2B;
        sincos_rom[105] = 32'h3F2C0A44;
        sincos_rom[106] = 32'h3F280A5C;
        sincos_rom[107] = 32'h3F240A75;
        sincos_rom[108] = 32'h3F200A8E;
        sincos_rom[109] = 32'h3F1C0AA7;
        sincos_rom[110] = 32'h3F170AC0;
        sincos_rom[111] = 32'h3F130AD8;
        sincos_rom[112] = 32'h3F0F0AF1;
        sincos_rom[113] = 32'h3F0A0B0A;
        sincos_rom[114] = 32'h3F060B23;
        sincos_rom[115] = 32'h3F020B3B;
        sincos_rom[116] = 32'h3EFD0B54;
        sincos_rom[117] = 32'h3EF90B6D;
        sincos_rom[118] = 32'h3EF40B85;
        sincos_rom[119] = 32'h3EF00B9E;
        sincos_rom[120] = 32'h3EEB0BB7;
        sincos_rom[121] = 32'h3EE70BD0;
        sincos_rom[122] = 32'h3EE20BE8;
        sincos_rom[123] = 32'h3EDD0C01;
        sincos_rom[124] = 32'h3ED80C1A;
        sincos_rom[125] = 32'h3ED40C32;
        sincos_rom[126] = 32'h3ECF0C4B;
        sincos_rom[127] = 32'h3ECA0C64;
        sincos_rom[128] = 32'h3EC50C7C;
        sincos_rom[129] = 32'h3EC00C95;
        sincos_rom[130] = 32'h3EBB0CAE;
        sincos_rom[131] = 32'h3EB60CC6;
        sincos_rom[132] = 32'h3EB10CDF;
        sincos_rom[133] = 32'h3EAC0CF8;
        sincos_rom[134] = 32'h3EA70D10;
        sincos_rom[135] = 32'h3EA20D29;
        sincos_rom[136] = 32'h3E9D0D41;
        sincos_rom[137] = 32'h3E980D5A;
        sincos_rom[138] = 32'h3E920D72;
        sincos_rom[139] = 32'h3E8D0D8B;
        sincos_rom[140] = 32'h3E880DA4;
        sincos_rom[141] = 32'h3E820DBC;
        sincos_rom[142] = 32'h3E7D0DD5;
        sincos_rom[143] = 32'h3E770DED;
        sincos_rom[144] = 32'h3E720E06;
        sincos_rom[145] = 32'h3E6C0E1E;
        sincos_rom[146] = 32'h3E670E37;
        sincos_rom[147] = 32'h3E610E4F;
        sincos_rom[148] = 32'h3E5C0E68;
        sincos_rom[149] = 32'h3E560E80;
        sincos_rom[150] = 32'h3E500E99;
        sincos_rom[151] = 32'h3E4A0EB1;
        sincos_rom[152] = 32'h3E450ECA;
        sincos_rom[153] = 32'h3E3F0EE2;
        sincos_rom[154] = 32'h3E390EFB;
        sincos_rom[155] = 32'h3E330F13;
        sincos_rom[156] = 32'h3E2D0F2B;
        sincos_rom[157] = 32'h3E270F44;
        sincos_rom[158] = 32'h3E210F5C;
        sincos_rom[159] = 32'h3E1B0F75;
        sincos_rom[160] = 32'h3E150F8D;
        sincos_rom[161] = 32'h3E0F0FA5;
        sincos_rom[162] = 32'h3E090FBE;
        sincos_rom[163] = 32'h3E030FD6;
        sincos_rom[164] = 32'h3DFC0FEE;
        sincos_rom[165] = 32'h3DF61007;
        sincos_rom[166] = 32'h3DF0101F;
        sincos_rom[167] = 32'h3DE91037;
        sincos_rom[168] = 32'h3DE31050;
        sincos_rom[169] = 32'h3DDD1068;
        sincos_rom[170] = 32'h3DD61080;
        sincos_rom[171] = 32'h3DD01099;
        sincos_rom[172] = 32'h3DC910B1;
        sincos_rom[173] = 32'h3DC210C9;
        sincos_rom[174] = 32'h3DBC10E1;
        sincos_rom[175] = 32'h3DB510FA;
        sincos_rom[176] = 32'h3DAF1112;
        sincos_rom[177] = 32'h3DA8112A;
        sincos_rom[178] = 32'h3DA11142;
        sincos_rom[179] = 32'h3D9A115A;
        sincos_rom[180] = 32'h3D931173;
        sincos_rom[181] = 32'h3D8D118B;
        sincos_rom[182] = 32'h3D8611A3;
        sincos_rom[183] = 32'h3D7F11BB;
        sincos_rom[184] = 32'h3D7811D3;
        sincos_rom[185] = 32'h3D7111EB;
        sincos_rom[186] = 32'h3D6A1204;
        sincos_rom[187] = 32'h3D63121C;
        sincos_rom[188] = 32'h3D5B1234;
        sincos_rom[189] = 32'h3D54124C;
        sincos_rom[190] = 32'h3D4D1264;
        sincos_rom[191] = 32'h3D46127C;
        sincos_rom[192] = 32'h3D3F1294;
        sincos_rom[193] = 32'h3D3712AC;
        sincos_rom[194] = 32'h3D3012C4;
        sincos_rom[195] = 32'h3D2812DC;
        sincos_rom[196] = 32'h3D2112F4;
        sincos_rom[197] = 32'h3D1A130C;
        sincos_rom[198] = 32'h3D121324;
        sincos_rom[199] = 32'h3D0B133C;
        sincos_rom[200] = 32'h3D031354;
        sincos_rom[201] = 32'h3CFB136C;
        sincos_rom[202] = 32'h3CF41384;
        sincos_rom[203] = 32'h3CEC139C;
        sincos_rom[204] = 32'h3CE413B4;
        sincos_rom[205] = 32'h3CDD13CC;
        sincos_rom[206] = 32'h3CD513E4;
        sincos_rom[207] = 32'h3CCD13FB;
        sincos_rom[208] = 32'h3CC51413;
        sincos_rom[209] = 32'h3CBD142B;
        sincos_rom[210] = 32'h3CB51443;
        sincos_rom[211] = 32'h3CAD145B;
        sincos_rom[212] = 32'h3CA51473;
        sincos_rom[213] = 32'h3C9D148B;
        sincos_rom[214] = 32'h3C9514A2;
        sincos_rom[215] = 32'h3C8D14BA;
        sincos_rom[216] = 32'h3C8514D2;
        sincos_rom[217] = 32'h3C7D14EA;
        sincos_rom[218] = 32'h3C741501;
        sincos_rom[219] = 32'h3C6C1519;
        sincos_rom[220] = 32'h3C641531;
        sincos_rom[221] = 32'h3C5B1549;
        sincos_rom[222] = 32'h3C531560;
        sincos_rom[223] = 32'h3C4B1578;
        sincos_rom[224] = 32'h3C421590;
        sincos_rom[225] = 32'h3C3A15A7;
        sincos_rom[226] = 32'h3C3115BF;
        sincos_rom[227] = 32'h3C2915D7;
        sincos_rom[228] = 32'h3C2015EE;
        sincos_rom[229] = 32'h3C171606;
        sincos_rom[230] = 32'h3C0F161D;
        sincos_rom[231] = 32'h3C061635;
        sincos_rom[232] = 32'h3BFD164C;
        sincos_rom[233] = 32'h3BF51664;
        sincos_rom[234] = 32'h3BEC167C;
        sincos_rom[235] = 32'h3BE31693;
        sincos_rom[236] = 32'h3BDA16AB;
        sincos_rom[237] = 32'h3BD116C2;
        sincos_rom[238] = 32'h3BC816DA;
        sincos_rom[239] = 32'h3BBF16F1;
        sincos_rom[240] = 32'h3BB61709;
        sincos_rom[241] = 32'h3BAD1720;
        sincos_rom[242] = 32'h3BA41737;
        sincos_rom[243] = 32'h3B9B174F;
        sincos_rom[244] = 32'h3B921766;
        sincos_rom[245] = 32'h3B88177E;
        sincos_rom[246] = 32'h3B7F1795;
        sincos_rom[247] = 32'h3B7617AC;
        sincos_rom[248] = 32'h3B6D17C4;
        sincos_rom[249] = 32'h3B6317DB;
        sincos_rom[250] = 32'h3B5A17F2;
        sincos_rom[251] = 32'h3B50180A;
        sincos_rom[252] = 32'h3B471821;
        sincos_rom[253] = 32'h3B3E1838;
        sincos_rom[254] = 32'h3B34184F;
        sincos_rom[255] = 32'h3B2A1867;
        sincos_rom[256] = 32'h3B21187E;
        sincos_rom[257] = 32'h3B171895;
        sincos_rom[258] = 32'h3B0E18AC;
        sincos_rom[259] = 32'h3B0418C3;
        sincos_rom[260] = 32'h3AFA18DB;
        sincos_rom[261] = 32'h3AF018F2;
        sincos_rom[262] = 32'h3AE61909;
        sincos_rom[263] = 32'h3ADD1920;
        sincos_rom[264] = 32'h3AD31937;
        sincos_rom[265] = 32'h3AC9194E;
        sincos_rom[266] = 32'h3ABF1965;
        sincos_rom[267] = 32'h3AB5197C;
        sincos_rom[268] = 32'h3AAB1993;
        sincos_rom[269] = 32'h3AA119AA;
        sincos_rom[270] = 32'h3A9719C1;
        sincos_rom[271] = 32'h3A8D19D8;
        sincos_rom[272] = 32'h3A8219EF;
        sincos_rom[273] = 32'h3A781A06;
        sincos_rom[274] = 32'h3A6E1A1D;
        sincos_rom[275] = 32'h3A641A34;
        sincos_rom[276] = 32'h3A591A4B;
        sincos_rom[277] = 32'h3A4F1A62;
        sincos_rom[278] = 32'h3A451A79;
        sincos_rom[279] = 32'h3A3A1A90;
        sincos_rom[280] = 32'h3A301AA7;
        sincos_rom[281] = 32'h3A251ABE;
        sincos_rom[282] = 32'h3A1B1AD4;
        sincos_rom[283] = 32'h3A101AEB;
        sincos_rom[284] = 32'h3A061B02;
        sincos_rom[285] = 32'h39FB1B19;
        sincos_rom[286] = 32'h39F01B30;
        sincos_rom[287] = 32'h39E61B46;
        sincos_rom[288] = 32'h39DB1B5D;
        sincos_rom[289] = 32'h39D01B74;
        sincos_rom[290] = 32'h39C51B8A;
        sincos_rom[291] = 32'h39BB1BA1;
        sincos_rom[292] = 32'h39B01BB8;
        sincos_rom[293] = 32'h39A51BCE;
        sincos_rom[294] = 32'h399A1BE5;
        sincos_rom[295] = 32'h398F1BFC;
        sincos_rom[296] = 32'h39841C12;
        sincos_rom[297] = 32'h39791C29;
        sincos_rom[298] = 32'h396E1C3F;
        sincos_rom[299] = 32'h39631C56;
        sincos_rom[300] = 32'h39581C6C;
        sincos_rom[301] = 32'h394C1C83;
        sincos_rom[302] = 32'h39411C99;
        sincos_rom[303] = 32'h39361CB0;
        sincos_rom[304] = 32'h392B1CC6;
        sincos_rom[305] = 32'h391F1CDD;
        sincos_rom[306] = 32'h39141CF3;
        sincos_rom[307] = 32'h39091D0A;
        sincos_rom[308] = 32'h38FD1D20;
        sincos_rom[309] = 32'h38F21D36;
        sincos_rom[310] = 32'h38E61D4D;
        sincos_rom[311] = 32'h38DB1D63;
        sincos_rom[312] = 32'h38CF1D79;
        sincos_rom[313] = 32'h38C31D90;
        sincos_rom[314] = 32'h38B81DA6;
        sincos_rom[315] = 32'h38AC1DBC;
        sincos_rom[316] = 32'h38A11DD3;
        sincos_rom[317] = 32'h38951DE9;
        sincos_rom[318] = 32'h38891DFF;
        sincos_rom[319] = 32'h387D1E15;
        sincos_rom[320] = 32'h38711E2B;
        sincos_rom[321] = 32'h38661E42;
        sincos_rom[322] = 32'h385A1E58;
        sincos_rom[323] = 32'h384E1E6E;
        sincos_rom[324] = 32'h38421E84;
        sincos_rom[325] = 32'h38361E9A;
        sincos_rom[326] = 32'h382A1EB0;
        sincos_rom[327] = 32'h381E1EC6;
        sincos_rom[328] = 32'h38121EDC;
        sincos_rom[329] = 32'h38051EF2;
        sincos_rom[330] = 32'h37F91F08;
        sincos_rom[331] = 32'h37ED1F1E;
        sincos_rom[332] = 32'h37E11F34;
        sincos_rom[333] = 32'h37D51F4A;
        sincos_rom[334] = 32'h37C81F60;
        sincos_rom[335] = 32'h37BC1F76;
        sincos_rom[336] = 32'h37B01F8C;
        sincos_rom[337] = 32'h37A31FA2;
        sincos_rom[338] = 32'h37971FB7;
        sincos_rom[339] = 32'h378A1FCD;
        sincos_rom[340] = 32'h377E1FE3;
        sincos_rom[341] = 32'h37711FF9;
        sincos_rom[342] = 32'h3765200F;
        sincos_rom[343] = 32'h37582024;
        sincos_rom[344] = 32'h374B203A;
        sincos_rom[345] = 32'h373F2050;
        sincos_rom[346] = 32'h37322065;
        sincos_rom[347] = 32'h3725207B;
        sincos_rom[348] = 32'h37182091;
        sincos_rom[349] = 32'h370C20A6;
        sincos_rom[350] = 32'h36FF20BC;
        sincos_rom[351] = 32'h36F220D1;
        sincos_rom[352] = 32'h36E520E7;
        sincos_rom[353] = 32'h36D820FD;
        sincos_rom[354] = 32'h36CB2112;
        sincos_rom[355] = 32'h36BE2128;
        sincos_rom[356] = 32'h36B1213D;
        sincos_rom[357] = 32'h36A42153;
        sincos_rom[358] = 32'h36972168;
        sincos_rom[359] = 32'h368A217D;
        sincos_rom[360] = 32'h367D2193;
        sincos_rom[361] = 32'h366F21A8;
        sincos_rom[362] = 32'h366221BE;
        sincos_rom[363] = 32'h365521D3;
        sincos_rom[364] = 32'h364821E8;
        sincos_rom[365] = 32'h363A21FE;
        sincos_rom[366] = 32'h362D2213;
        sincos_rom[367] = 32'h36202228;
        sincos_rom[368] = 32'h3612223D;
        sincos_rom[369] = 32'h36052253;
        sincos_rom[370] = 32'h35F72268;
        sincos_rom[371] = 32'h35EA227D;
        sincos_rom[372] = 32'h35DC2292;
        sincos_rom[373] = 32'h35CE22A7;
        sincos_rom[374] = 32'h35C122BC;
        sincos_rom[375] = 32'h35B322D2;
        sincos_rom[376] = 32'h35A522E7;
        sincos_rom[377] = 32'h359822FC;
        sincos_rom[378] = 32'h358A2311;
        sincos_rom[379] = 32'h357C2326;
        sincos_rom[380] = 32'h356E233B;
        sincos_rom[381] = 32'h35612350;
        sincos_rom[382] = 32'h35532365;
        sincos_rom[383] = 32'h3545237A;
        sincos_rom[384] = 32'h3537238E;
        sincos_rom[385] = 32'h352923A3;
        sincos_rom[386] = 32'h351B23B8;
        sincos_rom[387] = 32'h350D23CD;
        sincos_rom[388] = 32'h34FF23E2;
        sincos_rom[389] = 32'h34F123F7;
        sincos_rom[390] = 32'h34E2240B;
        sincos_rom[391] = 32'h34D42420;
        sincos_rom[392] = 32'h34C62435;
        sincos_rom[393] = 32'h34B8244A;
        sincos_rom[394] = 32'h34AA245E;
        sincos_rom[395] = 32'h349B2473;
        sincos_rom[396] = 32'h348D2488;
        sincos_rom[397] = 32'h347F249C;
        sincos_rom[398] = 32'h347024B1;
        sincos_rom[399] = 32'h346224C5;
        sincos_rom[400] = 32'h345324DA;
        sincos_rom[401] = 32'h344524EF;
        sincos_rom[402] = 32'h34362503;
        sincos_rom[403] = 32'h34282518;
        sincos_rom[404] = 32'h3419252C;
        sincos_rom[405] = 32'h340B2541;
        sincos_rom[406] = 32'h33FC2555;
        sincos_rom[407] = 32'h33ED2569;
        sincos_rom[408] = 32'h33DF257E;
        sincos_rom[409] = 32'h33D02592;
        sincos_rom[410] = 32'h33C125A6;
        sincos_rom[411] = 32'h33B225BB;
        sincos_rom[412] = 32'h33A325CF;
        sincos_rom[413] = 32'h339525E3;
        sincos_rom[414] = 32'h338625F8;
        sincos_rom[415] = 32'h3377260C;
        sincos_rom[416] = 32'h33682620;
        sincos_rom[417] = 32'h33592634;
        sincos_rom[418] = 32'h334A2648;
        sincos_rom[419] = 32'h333B265C;
        sincos_rom[420] = 32'h332C2671;
        sincos_rom[421] = 32'h331D2685;
        sincos_rom[422] = 32'h330D2699;
        sincos_rom[423] = 32'h32FE26AD;
        sincos_rom[424] = 32'h32EF26C1;
        sincos_rom[425] = 32'h32E026D5;
        sincos_rom[426] = 32'h32D026E9;
        sincos_rom[427] = 32'h32C126FD;
        sincos_rom[428] = 32'h32B22711;
        sincos_rom[429] = 32'h32A32724;
        sincos_rom[430] = 32'h32932738;
        sincos_rom[431] = 32'h3284274C;
        sincos_rom[432] = 32'h32742760;
        sincos_rom[433] = 32'h32652774;
        sincos_rom[434] = 32'h32552788;
        sincos_rom[435] = 32'h3246279B;
        sincos_rom[436] = 32'h323627AF;
        sincos_rom[437] = 32'h322727C3;
        sincos_rom[438] = 32'h321727D6;
        sincos_rom[439] = 32'h320727EA;
        sincos_rom[440] = 32'h31F827FE;
        sincos_rom[441] = 32'h31E82811;
        sincos_rom[442] = 32'h31D82825;
        sincos_rom[443] = 32'h31C82838;
        sincos_rom[444] = 32'h31B9284C;
        sincos_rom[445] = 32'h31A92860;
        sincos_rom[446] = 32'h31992873;
        sincos_rom[447] = 32'h31892886;
        sincos_rom[448] = 32'h3179289A;
        sincos_rom[449] = 32'h316928AD;
        sincos_rom[450] = 32'h315928C1;
        sincos_rom[451] = 32'h314928D4;
        sincos_rom[452] = 32'h313928E7;
        sincos_rom[453] = 32'h312928FB;
        sincos_rom[454] = 32'h3119290E;
        sincos_rom[455] = 32'h31092921;
        sincos_rom[456] = 32'h30F92935;
        sincos_rom[457] = 32'h30E82948;
        sincos_rom[458] = 32'h30D8295B;
        sincos_rom[459] = 32'h30C8296E;
        sincos_rom[460] = 32'h30B82981;
        sincos_rom[461] = 32'h30A72994;
        sincos_rom[462] = 32'h309729A7;
        sincos_rom[463] = 32'h308729BB;
        sincos_rom[464] = 32'h307629CE;
        sincos_rom[465] = 32'h306629E1;
        sincos_rom[466] = 32'h305529F4;
        sincos_rom[467] = 32'h30452A07;
        sincos_rom[468] = 32'h30342A1A;
        sincos_rom[469] = 32'h30242A2C;
        sincos_rom[470] = 32'h30132A3F;
        sincos_rom[471] = 32'h30022A52;
        sincos_rom[472] = 32'h2FF22A65;
        sincos_rom[473] = 32'h2FE12A78;
        sincos_rom[474] = 32'h2FD02A8B;
        sincos_rom[475] = 32'h2FC02A9D;
        sincos_rom[476] = 32'h2FAF2AB0;
        sincos_rom[477] = 32'h2F9E2AC3;
        sincos_rom[478] = 32'h2F8D2AD6;
        sincos_rom[479] = 32'h2F7D2AE8;
        sincos_rom[480] = 32'h2F6C2AFB;
        sincos_rom[481] = 32'h2F5B2B0D;
        sincos_rom[482] = 32'h2F4A2B20;
        sincos_rom[483] = 32'h2F392B33;
        sincos_rom[484] = 32'h2F282B45;
        sincos_rom[485] = 32'h2F172B58;
        sincos_rom[486] = 32'h2F062B6A;
        sincos_rom[487] = 32'h2EF52B7D;
        sincos_rom[488] = 32'h2EE42B8F;
        sincos_rom[489] = 32'h2ED32BA1;
        sincos_rom[490] = 32'h2EC22BB4;
        sincos_rom[491] = 32'h2EB02BC6;
        sincos_rom[492] = 32'h2E9F2BD8;
        sincos_rom[493] = 32'h2E8E2BEB;
        sincos_rom[494] = 32'h2E7D2BFD;
        sincos_rom[495] = 32'h2E6B2C0F;
        sincos_rom[496] = 32'h2E5A2C21;
        sincos_rom[497] = 32'h2E492C34;
        sincos_rom[498] = 32'h2E372C46;
        sincos_rom[499] = 32'h2E262C58;
        sincos_rom[500] = 32'h2E152C6A;
        sincos_rom[501] = 32'h2E032C7C;
        sincos_rom[502] = 32'h2DF22C8E;
        sincos_rom[503] = 32'h2DE02CA0;
        sincos_rom[504] = 32'h2DCF2CB2;
        sincos_rom[505] = 32'h2DBD2CC4;
        sincos_rom[506] = 32'h2DAB2CD6;
        sincos_rom[507] = 32'h2D9A2CE8;
        sincos_rom[508] = 32'h2D882CFA;
        sincos_rom[509] = 32'h2D762D0C;
        sincos_rom[510] = 32'h2D652D1E;
        sincos_rom[511] = 32'h2D532D2F;
        sincos_rom[512] = 32'h2D412D41;
        sincos_rom[513] = 32'h2D2F2D53;
        sincos_rom[514] = 32'h2D1E2D65;
        sincos_rom[515] = 32'h2D0C2D76;
        sincos_rom[516] = 32'h2CFA2D88;
        sincos_rom[517] = 32'h2CE82D9A;
        sincos_rom[518] = 32'h2CD62DAB;
        sincos_rom[519] = 32'h2CC42DBD;
        sincos_rom[520] = 32'h2CB22DCF;
        sincos_rom[521] = 32'h2CA02DE0;
        sincos_rom[522] = 32'h2C8E2DF2;
        sincos_rom[523] = 32'h2C7C2E03;
        sincos_rom[524] = 32'h2C6A2E15;
        sincos_rom[525] = 32'h2C582E26;
        sincos_rom[526] = 32'h2C462E37;
        sincos_rom[527] = 32'h2C342E49;
        sincos_rom[528] = 32'h2C212E5A;
        sincos_rom[529] = 32'h2C0F2E6B;
        sincos_rom[530] = 32'h2BFD2E7D;
        sincos_rom[531] = 32'h2BEB2E8E;
        sincos_rom[532] = 32'h2BD82E9F;
        sincos_rom[533] = 32'h2BC62EB0;
        sincos_rom[534] = 32'h2BB42EC2;
        sincos_rom[535] = 32'h2BA12ED3;
        sincos_rom[536] = 32'h2B8F2EE4;
        sincos_rom[537] = 32'h2B7D2EF5;
        sincos_rom[538] = 32'h2B6A2F06;
        sincos_rom[539] = 32'h2B582F17;
        sincos_rom[540] = 32'h2B452F28;
        sincos_rom[541] = 32'h2B332F39;
        sincos_rom[542] = 32'h2B202F4A;
        sincos_rom[543] = 32'h2B0D2F5B;
        sincos_rom[544] = 32'h2AFB2F6C;
        sincos_rom[545] = 32'h2AE82F7D;
        sincos_rom[546] = 32'h2AD62F8D;
        sincos_rom[547] = 32'h2AC32F9E;
        sincos_rom[548] = 32'h2AB02FAF;
        sincos_rom[549] = 32'h2A9D2FC0;
        sincos_rom[550] = 32'h2A8B2FD0;
        sincos_rom[551] = 32'h2A782FE1;
        sincos_rom[552] = 32'h2A652FF2;
        sincos_rom[553] = 32'h2A523002;
        sincos_rom[554] = 32'h2A3F3013;
        sincos_rom[555] = 32'h2A2C3024;
        sincos_rom[556] = 32'h2A1A3034;
        sincos_rom[557] = 32'h2A073045;
        sincos_rom[558] = 32'h29F43055;
        sincos_rom[559] = 32'h29E13066;
        sincos_rom[560] = 32'h29CE3076;
        sincos_rom[561] = 32'h29BB3087;
        sincos_rom[562] = 32'h29A73097;
        sincos_rom[563] = 32'h299430A7;
        sincos_rom[564] = 32'h298130B8;
        sincos_rom[565] = 32'h296E30C8;
        sincos_rom[566] = 32'h295B30D8;
        sincos_rom[567] = 32'h294830E8;
        sincos_rom[568] = 32'h293530F9;
        sincos_rom[569] = 32'h29213109;
        sincos_rom[570] = 32'h290E3119;
        sincos_rom[571] = 32'h28FB3129;
        sincos_rom[572] = 32'h28E73139;
        sincos_rom[573] = 32'h28D43149;
        sincos_rom[574] = 32'h28C13159;
        sincos_rom[575] = 32'h28AD3169;
        sincos_rom[576] = 32'h289A3179;
        sincos_rom[577] = 32'h28863189;
        sincos_rom[578] = 32'h28733199;
        sincos_rom[579] = 32'h286031A9;
        sincos_rom[580] = 32'h284C31B9;
        sincos_rom[581] = 32'h283831C8;
        sincos_rom[582] = 32'h282531D8;
        sincos_rom[583] = 32'h281131E8;
        sincos_rom[584] = 32'h27FE31F8;
        sincos_rom[585] = 32'h27EA3207;
        sincos_rom[586] = 32'h27D63217;
        sincos_rom[587] = 32'h27C33227;
        sincos_rom[588] = 32'h27AF3236;
        sincos_rom[589] = 32'h279B3246;
        sincos_rom[590] = 32'h27883255;
        sincos_rom[591] = 32'h27743265;
        sincos_rom[592] = 32'h27603274;
        sincos_rom[593] = 32'h274C3284;
        sincos_rom[594] = 32'h27383293;
        sincos_rom[595] = 32'h272432A3;
        sincos_rom[596] = 32'h271132B2;
        sincos_rom[597] = 32'h26FD32C1;
        sincos_rom[598] = 32'h26E932D0;
        sincos_rom[599] = 32'h26D532E0;
        sincos_rom[600] = 32'h26C132EF;
        sincos_rom[601] = 32'h26AD32FE;
        sincos_rom[602] = 32'h2699330D;
        sincos_rom[603] = 32'h2685331D;
        sincos_rom[604] = 32'h2671332C;
        sincos_rom[605] = 32'h265C333B;
        sincos_rom[606] = 32'h2648334A;
        sincos_rom[607] = 32'h26343359;
        sincos_rom[608] = 32'h26203368;
        sincos_rom[609] = 32'h260C3377;
        sincos_rom[610] = 32'h25F83386;
        sincos_rom[611] = 32'h25E33395;
        sincos_rom[612] = 32'h25CF33A3;
        sincos_rom[613] = 32'h25BB33B2;
        sincos_rom[614] = 32'h25A633C1;
        sincos_rom[615] = 32'h259233D0;
        sincos_rom[616] = 32'h257E33DF;
        sincos_rom[617] = 32'h256933ED;
        sincos_rom[618] = 32'h255533FC;
        sincos_rom[619] = 32'h2541340B;
        sincos_rom[620] = 32'h252C3419;
        sincos_rom[621] = 32'h25183428;
        sincos_rom[622] = 32'h25033436;
        sincos_rom[623] = 32'h24EF3445;
        sincos_rom[624] = 32'h24DA3453;
        sincos_rom[625] = 32'h24C53462;
        sincos_rom[626] = 32'h24B13470;
        sincos_rom[627] = 32'h249C347F;
        sincos_rom[628] = 32'h2488348D;
        sincos_rom[629] = 32'h2473349B;
        sincos_rom[630] = 32'h245E34AA;
        sincos_rom[631] = 32'h244A34B8;
        sincos_rom[632] = 32'h243534C6;
        sincos_rom[633] = 32'h242034D4;
        sincos_rom[634] = 32'h240B34E2;
        sincos_rom[635] = 32'h23F734F1;
        sincos_rom[636] = 32'h23E234FF;
        sincos_rom[637] = 32'h23CD350D;
        sincos_rom[638] = 32'h23B8351B;
        sincos_rom[639] = 32'h23A33529;
        sincos_rom[640] = 32'h238E3537;
        sincos_rom[641] = 32'h237A3545;
        sincos_rom[642] = 32'h23653553;
        sincos_rom[643] = 32'h23503561;
        sincos_rom[644] = 32'h233B356E;
        sincos_rom[645] = 32'h2326357C;
        sincos_rom[646] = 32'h2311358A;
        sincos_rom[647] = 32'h22FC3598;
        sincos_rom[648] = 32'h22E735A5;
        sincos_rom[649] = 32'h22D235B3;
        sincos_rom[650] = 32'h22BC35C1;
        sincos_rom[651] = 32'h22A735CE;
        sincos_rom[652] = 32'h229235DC;
        sincos_rom[653] = 32'h227D35EA;
        sincos_rom[654] = 32'h226835F7;
        sincos_rom[655] = 32'h22533605;
        sincos_rom[656] = 32'h223D3612;
        sincos_rom[657] = 32'h22283620;
        sincos_rom[658] = 32'h2213362D;
        sincos_rom[659] = 32'h21FE363A;
        sincos_rom[660] = 32'h21E83648;
        sincos_rom[661] = 32'h21D33655;
        sincos_rom[662] = 32'h21BE3662;
        sincos_rom[663] = 32'h21A8366F;
        sincos_rom[664] = 32'h2193367D;
        sincos_rom[665] = 32'h217D368A;
        sincos_rom[666] = 32'h21683697;
        sincos_rom[667] = 32'h215336A4;
        sincos_rom[668] = 32'h213D36B1;
        sincos_rom[669] = 32'h212836BE;
        sincos_rom[670] = 32'h211236CB;
        sincos_rom[671] = 32'h20FD36D8;
        sincos_rom[672] = 32'h20E736E5;
        sincos_rom[673] = 32'h20D136F2;
        sincos_rom[674] = 32'h20BC36FF;
        sincos_rom[675] = 32'h20A6370C;
        sincos_rom[676] = 32'h20913718;
        sincos_rom[677] = 32'h207B3725;
        sincos_rom[678] = 32'h20653732;
        sincos_rom[679] = 32'h2050373F;
        sincos_rom[680] = 32'h203A374B;
        sincos_rom[681] = 32'h20243758;
        sincos_rom[682] = 32'h200F3765;
        sincos_rom[683] = 32'h1FF93771;
        sincos_rom[684] = 32'h1FE3377E;
        sincos_rom[685] = 32'h1FCD378A;
        sincos_rom[686] = 32'h1FB73797;
        sincos_rom[687] = 32'h1FA237A3;
        sincos_rom[688] = 32'h1F8C37B0;
        sincos_rom[689] = 32'h1F7637BC;
        sincos_rom[690] = 32'h1F6037C8;
        sincos_rom[691] = 32'h1F4A37D5;
        sincos_rom[692] = 32'h1F3437E1;
        sincos_rom[693] = 32'h1F1E37ED;
        sincos_rom[694] = 32'h1F0837F9;
        sincos_rom[695] = 32'h1EF23805;
        sincos_rom[696] = 32'h1EDC3812;
        sincos_rom[697] = 32'h1EC6381E;
        sincos_rom[698] = 32'h1EB0382A;
        sincos_rom[699] = 32'h1E9A3836;
        sincos_rom[700] = 32'h1E843842;
        sincos_rom[701] = 32'h1E6E384E;
        sincos_rom[702] = 32'h1E58385A;
        sincos_rom[703] = 32'h1E423866;
        sincos_rom[704] = 32'h1E2B3871;
        sincos_rom[705] = 32'h1E15387D;
        sincos_rom[706] = 32'h1DFF3889;
        sincos_rom[707] = 32'h1DE93895;
        sincos_rom[708] = 32'h1DD338A1;
        sincos_rom[709] = 32'h1DBC38AC;
        sincos_rom[710] = 32'h1DA638B8;
        sincos_rom[711] = 32'h1D9038C3;
        sincos_rom[712] = 32'h1D7938CF;
        sincos_rom[713] = 32'h1D6338DB;
        sincos_rom[714] = 32'h1D4D38E6;
        sincos_rom[715] = 32'h1D3638F2;
        sincos_rom[716] = 32'h1D2038FD;
        sincos_rom[717] = 32'h1D0A3909;
        sincos_rom[718] = 32'h1CF33914;
        sincos_rom[719] = 32'h1CDD391F;
        sincos_rom[720] = 32'h1CC6392B;
        sincos_rom[721] = 32'h1CB03936;
        sincos_rom[722] = 32'h1C993941;
        sincos_rom[723] = 32'h1C83394C;
        sincos_rom[724] = 32'h1C6C3958;
        sincos_rom[725] = 32'h1C563963;
        sincos_rom[726] = 32'h1C3F396E;
        sincos_rom[727] = 32'h1C293979;
        sincos_rom[728] = 32'h1C123984;
        sincos_rom[729] = 32'h1BFC398F;
        sincos_rom[730] = 32'h1BE5399A;
        sincos_rom[731] = 32'h1BCE39A5;
        sincos_rom[732] = 32'h1BB839B0;
        sincos_rom[733] = 32'h1BA139BB;
        sincos_rom[734] = 32'h1B8A39C5;
        sincos_rom[735] = 32'h1B7439D0;
        sincos_rom[736] = 32'h1B5D39DB;
        sincos_rom[737] = 32'h1B4639E6;
        sincos_rom[738] = 32'h1B3039F0;
        sincos_rom[739] = 32'h1B1939FB;
        sincos_rom[740] = 32'h1B023A06;
        sincos_rom[741] = 32'h1AEB3A10;
        sincos_rom[742] = 32'h1AD43A1B;
        sincos_rom[743] = 32'h1ABE3A25;
        sincos_rom[744] = 32'h1AA73A30;
        sincos_rom[745] = 32'h1A903A3A;
        sincos_rom[746] = 32'h1A793A45;
        sincos_rom[747] = 32'h1A623A4F;
        sincos_rom[748] = 32'h1A4B3A59;
        sincos_rom[749] = 32'h1A343A64;
        sincos_rom[750] = 32'h1A1D3A6E;
        sincos_rom[751] = 32'h1A063A78;
        sincos_rom[752] = 32'h19EF3A82;
        sincos_rom[753] = 32'h19D83A8D;
        sincos_rom[754] = 32'h19C13A97;
        sincos_rom[755] = 32'h19AA3AA1;
        sincos_rom[756] = 32'h19933AAB;
        sincos_rom[757] = 32'h197C3AB5;
        sincos_rom[758] = 32'h19653ABF;
        sincos_rom[759] = 32'h194E3AC9;
        sincos_rom[760] = 32'h19373AD3;
        sincos_rom[761] = 32'h19203ADD;
        sincos_rom[762] = 32'h19093AE6;
        sincos_rom[763] = 32'h18F23AF0;
        sincos_rom[764] = 32'h18DB3AFA;
        sincos_rom[765] = 32'h18C33B04;
        sincos_rom[766] = 32'h18AC3B0E;
        sincos_rom[767] = 32'h18953B17;
        sincos_rom[768] = 32'h187E3B21;
        sincos_rom[769] = 32'h18673B2A;
        sincos_rom[770] = 32'h184F3B34;
        sincos_rom[771] = 32'h18383B3E;
        sincos_rom[772] = 32'h18213B47;
        sincos_rom[773] = 32'h180A3B50;
        sincos_rom[774] = 32'h17F23B5A;
        sincos_rom[775] = 32'h17DB3B63;
        sincos_rom[776] = 32'h17C43B6D;
        sincos_rom[777] = 32'h17AC3B76;
        sincos_rom[778] = 32'h17953B7F;
        sincos_rom[779] = 32'h177E3B88;
        sincos_rom[780] = 32'h17663B92;
        sincos_rom[781] = 32'h174F3B9B;
        sincos_rom[782] = 32'h17373BA4;
        sincos_rom[783] = 32'h17203BAD;
        sincos_rom[784] = 32'h17093BB6;
        sincos_rom[785] = 32'h16F13BBF;
        sincos_rom[786] = 32'h16DA3BC8;
        sincos_rom[787] = 32'h16C23BD1;
        sincos_rom[788] = 32'h16AB3BDA;
        sincos_rom[789] = 32'h16933BE3;
        sincos_rom[790] = 32'h167C3BEC;
        sincos_rom[791] = 32'h16643BF5;
        sincos_rom[792] = 32'h164C3BFD;
        sincos_rom[793] = 32'h16353C06;
        sincos_rom[794] = 32'h161D3C0F;
        sincos_rom[795] = 32'h16063C17;
        sincos_rom[796] = 32'h15EE3C20;
        sincos_rom[797] = 32'h15D73C29;
        sincos_rom[798] = 32'h15BF3C31;
        sincos_rom[799] = 32'h15A73C3A;
        sincos_rom[800] = 32'h15903C42;
        sincos_rom[801] = 32'h15783C4B;
        sincos_rom[802] = 32'h15603C53;
        sincos_rom[803] = 32'h15493C5B;
        sincos_rom[804] = 32'h15313C64;
        sincos_rom[805] = 32'h15193C6C;
        sincos_rom[806] = 32'h15013C74;
        sincos_rom[807] = 32'h14EA3C7D;
        sincos_rom[808] = 32'h14D23C85;
        sincos_rom[809] = 32'h14BA3C8D;
        sincos_rom[810] = 32'h14A23C95;
        sincos_rom[811] = 32'h148B3C9D;
        sincos_rom[812] = 32'h14733CA5;
        sincos_rom[813] = 32'h145B3CAD;
        sincos_rom[814] = 32'h14433CB5;
        sincos_rom[815] = 32'h142B3CBD;
        sincos_rom[816] = 32'h14133CC5;
        sincos_rom[817] = 32'h13FB3CCD;
        sincos_rom[818] = 32'h13E43CD5;
        sincos_rom[819] = 32'h13CC3CDD;
        sincos_rom[820] = 32'h13B43CE4;
        sincos_rom[821] = 32'h139C3CEC;
        sincos_rom[822] = 32'h13843CF4;
        sincos_rom[823] = 32'h136C3CFB;
        sincos_rom[824] = 32'h13543D03;
        sincos_rom[825] = 32'h133C3D0B;
        sincos_rom[826] = 32'h13243D12;
        sincos_rom[827] = 32'h130C3D1A;
        sincos_rom[828] = 32'h12F43D21;
        sincos_rom[829] = 32'h12DC3D28;
        sincos_rom[830] = 32'h12C43D30;
        sincos_rom[831] = 32'h12AC3D37;
        sincos_rom[832] = 32'h12943D3F;
        sincos_rom[833] = 32'h127C3D46;
        sincos_rom[834] = 32'h12643D4D;
        sincos_rom[835] = 32'h124C3D54;
        sincos_rom[836] = 32'h12343D5B;
        sincos_rom[837] = 32'h121C3D63;
        sincos_rom[838] = 32'h12043D6A;
        sincos_rom[839] = 32'h11EB3D71;
        sincos_rom[840] = 32'h11D33D78;
        sincos_rom[841] = 32'h11BB3D7F;
        sincos_rom[842] = 32'h11A33D86;
        sincos_rom[843] = 32'h118B3D8D;
        sincos_rom[844] = 32'h11733D93;
        sincos_rom[845] = 32'h115A3D9A;
        sincos_rom[846] = 32'h11423DA1;
        sincos_rom[847] = 32'h112A3DA8;
        sincos_rom[848] = 32'h11123DAF;
        sincos_rom[849] = 32'h10FA3DB5;
        sincos_rom[850] = 32'h10E13DBC;
        sincos_rom[851] = 32'h10C93DC2;
        sincos_rom[852] = 32'h10B13DC9;
        sincos_rom[853] = 32'h10993DD0;
        sincos_rom[854] = 32'h10803DD6;
        sincos_rom[855] = 32'h10683DDD;
        sincos_rom[856] = 32'h10503DE3;
        sincos_rom[857] = 32'h10373DE9;
        sincos_rom[858] = 32'h101F3DF0;
        sincos_rom[859] = 32'h10073DF6;
        sincos_rom[860] = 32'h0FEE3DFC;
        sincos_rom[861] = 32'h0FD63E03;
        sincos_rom[862] = 32'h0FBE3E09;
        sincos_rom[863] = 32'h0FA53E0F;
        sincos_rom[864] = 32'h0F8D3E15;
        sincos_rom[865] = 32'h0F753E1B;
        sincos_rom[866] = 32'h0F5C3E21;
        sincos_rom[867] = 32'h0F443E27;
        sincos_rom[868] = 32'h0F2B3E2D;
        sincos_rom[869] = 32'h0F133E33;
        sincos_rom[870] = 32'h0EFB3E39;
        sincos_rom[871] = 32'h0EE23E3F;
        sincos_rom[872] = 32'h0ECA3E45;
        sincos_rom[873] = 32'h0EB13E4A;
        sincos_rom[874] = 32'h0E993E50;
        sincos_rom[875] = 32'h0E803E56;
        sincos_rom[876] = 32'h0E683E5C;
        sincos_rom[877] = 32'h0E4F3E61;
        sincos_rom[878] = 32'h0E373E67;
        sincos_rom[879] = 32'h0E1E3E6C;
        sincos_rom[880] = 32'h0E063E72;
        sincos_rom[881] = 32'h0DED3E77;
        sincos_rom[882] = 32'h0DD53E7D;
        sincos_rom[883] = 32'h0DBC3E82;
        sincos_rom[884] = 32'h0DA43E88;
        sincos_rom[885] = 32'h0D8B3E8D;
        sincos_rom[886] = 32'h0D723E92;
        sincos_rom[887] = 32'h0D5A3E98;
        sincos_rom[888] = 32'h0D413E9D;
        sincos_rom[889] = 32'h0D293EA2;
        sincos_rom[890] = 32'h0D103EA7;
        sincos_rom[891] = 32'h0CF83EAC;
        sincos_rom[892] = 32'h0CDF3EB1;
        sincos_rom[893] = 32'h0CC63EB6;
        sincos_rom[894] = 32'h0CAE3EBB;
        sincos_rom[895] = 32'h0C953EC0;
        sincos_rom[896] = 32'h0C7C3EC5;
        sincos_rom[897] = 32'h0C643ECA;
        sincos_rom[898] = 32'h0C4B3ECF;
        sincos_rom[899] = 32'h0C323ED4;
        sincos_rom[900] = 32'h0C1A3ED8;
        sincos_rom[901] = 32'h0C013EDD;
        sincos_rom[902] = 32'h0BE83EE2;
        sincos_rom[903] = 32'h0BD03EE7;
        sincos_rom[904] = 32'h0BB73EEB;
        sincos_rom[905] = 32'h0B9E3EF0;
        sincos_rom[906] = 32'h0B853EF4;
        sincos_rom[907] = 32'h0B6D3EF9;
        sincos_rom[908] = 32'h0B543EFD;
        sincos_rom[909] = 32'h0B3B3F02;
        sincos_rom[910] = 32'h0B233F06;
        sincos_rom[911] = 32'h0B0A3F0A;
        sincos_rom[912] = 32'h0AF13F0F;
        sincos_rom[913] = 32'h0AD83F13;
        sincos_rom[914] = 32'h0AC03F17;
        sincos_rom[915] = 32'h0AA73F1C;
        sincos_rom[916] = 32'h0A8E3F20;
        sincos_rom[917] = 32'h0A753F24;
        sincos_rom[918] = 32'h0A5C3F28;
        sincos_rom[919] = 32'h0A443F2C;
        sincos_rom[920] = 32'h0A2B3F30;
        sincos_rom[921] = 32'h0A123F34;
        sincos_rom[922] = 32'h09F93F38;
        sincos_rom[923] = 32'h09E03F3C;
        sincos_rom[924] = 32'h09C73F40;
        sincos_rom[925] = 32'h09AF3F43;
        sincos_rom[926] = 32'h09963F47;
        sincos_rom[927] = 32'h097D3F4B;
        sincos_rom[928] = 32'h09643F4F;
        sincos_rom[929] = 32'h094B3F52;
        sincos_rom[930] = 32'h09323F56;
        sincos_rom[931] = 32'h09193F5A;
        sincos_rom[932] = 32'h09013F5D;
        sincos_rom[933] = 32'h08E83F61;
        sincos_rom[934] = 32'h08CF3F64;
        sincos_rom[935] = 32'h08B63F68;
        sincos_rom[936] = 32'h089D3F6B;
        sincos_rom[937] = 32'h08843F6E;
        sincos_rom[938] = 32'h086B3F72;
        sincos_rom[939] = 32'h08523F75;
        sincos_rom[940] = 32'h08393F78;
        sincos_rom[941] = 32'h08203F7B;
        sincos_rom[942] = 32'h08073F7F;
        sincos_rom[943] = 32'h07EF3F82;
        sincos_rom[944] = 32'h07D63F85;
        sincos_rom[945] = 32'h07BD3F88;
        sincos_rom[946] = 32'h07A43F8B;
        sincos_rom[947] = 32'h078B3F8E;
        sincos_rom[948] = 32'h07723F91;
        sincos_rom[949] = 32'h07593F94;
        sincos_rom[950] = 32'h07403F97;
        sincos_rom[951] = 32'h07273F99;
        sincos_rom[952] = 32'h070E3F9C;
        sincos_rom[953] = 32'h06F53F9F;
        sincos_rom[954] = 32'h06DC3FA2;
        sincos_rom[955] = 32'h06C33FA4;
        sincos_rom[956] = 32'h06AA3FA7;
        sincos_rom[957] = 32'h06913FAA;
        sincos_rom[958] = 32'h06783FAC;
        sincos_rom[959] = 32'h065F3FAF;
        sincos_rom[960] = 32'h06463FB1;
        sincos_rom[961] = 32'h062D3FB4;
        sincos_rom[962] = 32'h06143FB6;
        sincos_rom[963] = 32'h05FB3FB8;
        sincos_rom[964] = 32'h05E23FBB;
        sincos_rom[965] = 32'h05C93FBD;
        sincos_rom[966] = 32'h05B03FBF;
        sincos_rom[967] = 32'h05973FC1;
        sincos_rom[968] = 32'h057E3FC4;
        sincos_rom[969] = 32'h05653FC6;
        sincos_rom[970] = 32'h054C3FC8;
        sincos_rom[971] = 32'h05333FCA;
        sincos_rom[972] = 32'h051A3FCC;
        sincos_rom[973] = 32'h05003FCE;
        sincos_rom[974] = 32'h04E73FD0;
        sincos_rom[975] = 32'h04CE3FD2;
        sincos_rom[976] = 32'h04B53FD4;
        sincos_rom[977] = 32'h049C3FD5;
        sincos_rom[978] = 32'h04833FD7;
        sincos_rom[979] = 32'h046A3FD9;
        sincos_rom[980] = 32'h04513FDB;
        sincos_rom[981] = 32'h04383FDC;
        sincos_rom[982] = 32'h041F3FDE;
        sincos_rom[983] = 32'h04063FE0;
        sincos_rom[984] = 32'h03ED3FE1;
        sincos_rom[985] = 32'h03D43FE3;
        sincos_rom[986] = 32'h03BB3FE4;
        sincos_rom[987] = 32'h03A13FE6;
        sincos_rom[988] = 32'h03883FE7;
        sincos_rom[989] = 32'h036F3FE8;
        sincos_rom[990] = 32'h03563FEA;
        sincos_rom[991] = 32'h033D3FEB;
        sincos_rom[992] = 32'h03243FEC;
        sincos_rom[993] = 32'h030B3FED;
        sincos_rom[994] = 32'h02F23FEF;
        sincos_rom[995] = 32'h02D93FF0;
        sincos_rom[996] = 32'h02C03FF1;
        sincos_rom[997] = 32'h02A63FF2;
        sincos_rom[998] = 32'h028D3FF3;
        sincos_rom[999] = 32'h02743FF4;
        sincos_rom[1000] = 32'h025B3FF5;
        sincos_rom[1001] = 32'h02423FF6;
        sincos_rom[1002] = 32'h02293FF7;
        sincos_rom[1003] = 32'h02103FF7;
        sincos_rom[1004] = 32'h01F73FF8;
        sincos_rom[1005] = 32'h01DD3FF9;
        sincos_rom[1006] = 32'h01C43FFA;
        sincos_rom[1007] = 32'h01AB3FFA;
        sincos_rom[1008] = 32'h01923FFB;
        sincos_rom[1009] = 32'h01793FFC;
        sincos_rom[1010] = 32'h01603FFC;
        sincos_rom[1011] = 32'h01473FFD;
        sincos_rom[1012] = 32'h012E3FFD;
        sincos_rom[1013] = 32'h01143FFE;
        sincos_rom[1014] = 32'h00FB3FFE;
        sincos_rom[1015] = 32'h00E23FFE;
        sincos_rom[1016] = 32'h00C93FFF;
        sincos_rom[1017] = 32'h00B03FFF;
        sincos_rom[1018] = 32'h00973FFF;
        sincos_rom[1019] = 32'h007E4000;
        sincos_rom[1020] = 32'h00654000;
        sincos_rom[1021] = 32'h004B4000;
        sincos_rom[1022] = 32'h00324000;
        sincos_rom[1023] = 32'h00194000;
    end

    logic        [31:0] sincos_s1;
    logic signed [15:0] x_s1, y_s1;
    logic        [1:0]  quad_s1;

    always_ff @(posedge clk) begin
        sincos_s1 <= sincos_rom[rom_addr_s0];
        x_s1      <= x_s0;
        y_s1      <= y_s0;
        quad_s1   <= quad_s0;
    end

    // -------------------------------------------------------------------------
    // Stage 2: Quadrant Reconstruction -> Signed Q2.14 cos/sin & DSP Input Regs
    // -------------------------------------------------------------------------
    logic signed [15:0] cos_q_c, sin_q_c;
    logic signed [15:0] cos_t_c, sin_t_c;
    logic signed [15:0] cos_s2, sin_s2, x_s2, y_s2;

    assign cos_q_c = $signed(sincos_s1[31:16]);
    assign sin_q_c = $signed(sincos_s1[15:0]);

    always_comb begin
        unique case (quad_s1)
            2'b00: begin
                cos_t_c =  cos_q_c;
                sin_t_c =  sin_q_c;
            end
            2'b01: begin
                cos_t_c = -sin_q_c;
                sin_t_c =  cos_q_c;
            end
            2'b10: begin
                cos_t_c = -cos_q_c;
                sin_t_c = -sin_q_c;
            end
            2'b11: begin
                cos_t_c =  sin_q_c;
                sin_t_c = -cos_q_c;
            end
            default: begin
                cos_t_c =  cos_q_c;
                sin_t_c =  sin_q_c;
            end
        endcase
    end

    always_ff @(posedge clk) begin
        cos_s2 <= cos_t_c;
        sin_s2 <= sin_t_c;
        x_s2   <= x_s1;
        y_s2   <= y_s1;
    end

    // -------------------------------------------------------------------------
    // Stage 3: 4x 16x16 Signed Multipliers (Maps to 4x MULT18X18D)
    // -------------------------------------------------------------------------
    logic signed [31:0] p_xc_s3, p_ys_s3, p_xs_s3, p_yc_s3;

    always_ff @(posedge clk) begin
        p_xc_s3 <= x_s2 * cos_s2;
        p_ys_s3 <= y_s2 * sin_s2;
        p_xs_s3 <= x_s2 * sin_s2;
        p_yc_s3 <= y_s2 * cos_s2;
    end

    // -------------------------------------------------------------------------
    // Stage 4: Rotation Subtract/Add (x*cos - y*sin, x*sin + y*cos)
    // -------------------------------------------------------------------------
    logic signed [32:0] x_acc_s4, y_acc_s4;

    always_ff @(posedge clk) begin
        x_acc_s4 <= {p_xc_s3[31], p_xc_s3} - {p_ys_s3[31], p_ys_s3};
        y_acc_s4 <= {p_xs_s3[31], p_xs_s3} + {p_yc_s3[31], p_yc_s3};
    end

    // -------------------------------------------------------------------------
    // Stage 5: Round-to-Nearest (+8192 >>> 14) and Saturate to Signed Q6.10
    // -------------------------------------------------------------------------
    logic signed [32:0] x_rnd_c, y_rnd_c;
    logic signed [15:0] x_sat_c, y_sat_c;

    assign x_rnd_c = (x_acc_s4 + 33'sd8192) >>> 14;
    assign y_rnd_c = (y_acc_s4 + 33'sd8192) >>> 14;

    always_comb begin
        if (x_rnd_c > 33'sd32767)
            x_sat_c = 16'sd32767;
        else if (x_rnd_c < -33'sd32768)
            x_sat_c = -16'sd32768;
        else
            x_sat_c = x_rnd_c[15:0];

        if (y_rnd_c > 33'sd32767)
            y_sat_c = 16'sd32767;
        else if (y_rnd_c < -33'sd32768)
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
    logic [4:0] valid_pipe;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_pipe       <= 5'd0;
            valid_out        <= 1'b0;
            phase_valid_mask <= 32'd0;
        end else begin
            valid_pipe[0] <= valid_in;
            valid_pipe[1] <= valid_pipe[0];
            valid_pipe[2] <= valid_pipe[1];
            valid_pipe[3] <= valid_pipe[2];
            valid_pipe[4] <= valid_pipe[3];
            valid_out     <= valid_pipe[4];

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
    logic [3:0] f_past_cnt;
    logic [5:0] f_rst_hist;
    logic [5:0] f_vin_hist;

    initial begin
        f_past_cnt = 4'd0;
        f_rst_hist = 6'd0;
        f_vin_hist = 6'd0;
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt < 4'd12)
            f_past_cnt <= f_past_cnt + 4'd1;
        f_rst_hist <= {f_rst_hist[4:0], rst_n};
        f_vin_hist <= {f_vin_hist[4:0], valid_in};
    end

    always_comb begin
        // Property 1: Exact Q6.10 output saturation bounds
        if (x_rnd_c > 33'sd32767)
            assert (x_sat_c == 16'sd32767);
        else if (x_rnd_c < -33'sd32768)
            assert (x_sat_c == -16'sd32768);
        else
            assert ($signed(x_sat_c) == x_rnd_c[15:0]);

        if (y_rnd_c > 33'sd32767)
            assert (y_sat_c == 16'sd32767);
        else if (y_rnd_c < -33'sd32768)
            assert (y_sat_c == -16'sd32768);
        else
            assert ($signed(y_sat_c) == y_rnd_c[15:0]);
    end

    always_ff @(posedge clk) begin
        if (f_past_cnt >= 4'd1) begin
            // Property 2: 1-cycle synchronous reset clears valid_out, ALL 5 stage valids, and phase_valid_mask
            if (!f_rst_hist[0]) begin
                assert (valid_pipe       == 5'd0);
                assert (valid_out        == 1'b0);
                assert (phase_valid_mask == 32'd0);
            end else begin
                // Property 3: Exact 1-cycle stage-to-stage valid shift when rst_n == 1
                assert (valid_pipe[0] == $past(valid_in));
                assert (valid_pipe[1] == $past(valid_pipe[0]));
                assert (valid_pipe[2] == $past(valid_pipe[1]));
                assert (valid_pipe[3] == $past(valid_pipe[2]));
                assert (valid_pipe[4] == $past(valid_pipe[3]));
                assert (valid_out     == $past(valid_pipe[4]));

                if ($past(phase_clr_i)) begin
                    assert (phase_valid_mask == 32'd0);
                end
            end
        end

        // Property 4: Exact end-to-end 6-cycle latency valid_in -> valid_out
        if (f_past_cnt >= 4'd6 && (&f_rst_hist)) begin
            assert (valid_out == f_vin_hist[5]);
        end

        // Property 5: Zero phantom valid outputs after any 1-cycle reset
        if (f_past_cnt >= 4'd2 && !f_rst_hist[1]) assert (valid_out == 1'b0);
        if (f_past_cnt >= 4'd6 && !f_rst_hist[5]) assert (valid_out == 1'b0);
    end
`endif

endmodule
