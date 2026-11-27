`timescale 1ns/1ps

module baseline_relu (
    input  logic         clk,
    input  logic [15:0]  x,
    output logic [15:0]  y
);

    logic [15:0] x_reg;

    always_ff @(posedge clk) begin
        x_reg <= x;
        y <= x_reg[15] ? 16'd0 : x_reg;
    end

endmodule
