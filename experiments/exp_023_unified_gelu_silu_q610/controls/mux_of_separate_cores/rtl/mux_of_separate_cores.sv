`timescale 1ns/1ps

module mux_of_separate_cores (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic        mode,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [15:0] gelu_y;
    logic [15:0] silu_y;
    logic        gelu_valid;
    logic        silu_valid;
    logic        mode_stage1;
    logic        mode_stage2;

    (* keep_hierarchy *) gelu_q610_rom_interp gelu_core (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(valid_in),
        .in_code(x),
        .out_code(gelu_y),
        .valid_out(gelu_valid)
    );

    (* keep_hierarchy *) silu_q610_rom_interp silu_core (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(valid_in),
        .in_code(x),
        .out_code(silu_y),
        .valid_out(silu_valid)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mode_stage1 <= 1'b0;
            mode_stage2 <= 1'b0;
        end else begin
            mode_stage1 <= mode;
            mode_stage2 <= mode_stage1;
        end
    end

    assign y = mode_stage2 ? silu_y : gelu_y;
    assign valid_out = gelu_valid & silu_valid;

endmodule
