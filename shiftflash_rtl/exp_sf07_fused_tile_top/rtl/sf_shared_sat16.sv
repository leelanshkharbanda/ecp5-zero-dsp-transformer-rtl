// =============================================================================
// sf_shared_sat16.sv
// Physically Shared Dual-Lane 22-bit Signed -> 16-bit Signed Q6.10 Saturator
// Zero CCU2C carry chains: uses exact sign-extension bit checks (~2 LUT4 levels)
//
// Lane A: shared across RMSNorm (x_mig), CORDIC-RoPE (x_o), and SwiGLU (y_o)
// Lane B: used by CORDIC-RoPE (y_o)
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

module sf_shared_sat16 (
    input  wire  signed [21:0] in_a_i,
    input  wire  signed [21:0] in_b_i,
    output logic signed [15:0] out_a_o,
    output logic signed [15:0] out_b_o
);

    function automatic logic signed [15:0] sat22_to_s16(input logic signed [21:0] v);
        logic pos_ovf;
        logic neg_ovf;
        begin
            pos_ovf = (~v[21]) & (|v[20:15]);
            neg_ovf =   v[21]  & (~(&v[20:15]));
            if (pos_ovf)
                sat22_to_s16 = 16'sd32767;
            else if (neg_ovf)
                sat22_to_s16 = -16'sd32768;
            else
                sat22_to_s16 = v[15:0];
        end
    endfunction

    assign out_a_o = sat22_to_s16(in_a_i);
    assign out_b_o = sat22_to_s16(in_b_i);

endmodule

`default_nettype wire
