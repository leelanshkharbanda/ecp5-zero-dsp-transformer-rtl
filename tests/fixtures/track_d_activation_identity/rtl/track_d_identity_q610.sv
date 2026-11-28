`timescale 1ns/1ps

module track_d_identity_q610 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic        mode,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);
    logic        valid_pending;
    logic [15:0] x_pending;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_pending <= 1'b0;
            x_pending     <= 16'd0;
            y             <= 16'd0;
            valid_out     <= 1'b0;
        end else begin
            valid_pending <= valid_in;
            x_pending     <= x;
            y             <= x_pending;
            valid_out     <= valid_pending;
        end
    end
endmodule
