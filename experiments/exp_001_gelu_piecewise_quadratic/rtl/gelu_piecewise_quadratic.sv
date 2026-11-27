`timescale 1ns/1ps

module gelu_piecewise_quadratic (
    input  logic        clk,
    input  logic        valid_in,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);

    logic [16:0] magnitude_comb;
    logic        sign_comb;
    logic [16:0] magnitude_reg;
    logic        sign_reg;
    logic        valid_reg;

    logic [1:0]  segment;
    logic [5:0]  local_t;
    logic [12:0] local_t_wide;
    logic [5:0]  local_t_squared_q6;
    logic [12:0] local_t_squared_wide;
    logic [15:0] intercept;
    logic [12:0] slope_raw;
    logic [12:0] curve_raw;
    logic [8:0]  slope_term;
    logic [8:0]  curve_term;
    logic [15:0] polynomial_comb;

    logic [15:0] polynomial_reg;
    logic [16:0] magnitude_result_reg;
    logic        sign_result_reg;
    logic        valid_result_reg;

    assign sign_comb = x[15];
    assign magnitude_comb = sign_comb
        ? ({1'b0, ~x} + 17'd1)
        : {1'b0, x};

    function automatic logic [5:0] square_q6(input logic [5:0] value);
        logic [11:0] square;
        begin
            square = 12'd0;
            for (int i = 0; i < 6; ++i) begin
                if (value[i]) begin
                    square = square + ({{6{1'b0}}, value} << i);
                end
            end
            square_q6 = square[11:6] + {5'd0, square[5]};
        end
    endfunction

    function automatic logic [12:0] slope_product(
        input logic [1:0]  segment_value,
        input logic [12:0] value
    );
        begin
            case (segment_value)
                2'd0: slope_product = (value << 5) + (value << 1) + value;
                2'd1: slope_product = (value << 6) + (value << 3);
                2'd2: slope_product = (value << 6) + (value << 1) + value;
                2'd3: slope_product = (value << 6);
                default: slope_product = 13'd0;
            endcase
        end
    endfunction

    always_comb begin
        segment = magnitude_reg[9:8];
        local_t = magnitude_reg[7:2];
        local_t_wide = {7'd0, local_t};
        local_t_squared_q6 = square_q6(local_t);
        local_t_squared_wide = {7'd0, local_t_squared_q6};

        case (segment)
            2'd0: intercept = 16'hffff;
            2'd1: intercept = 16'd215;
            2'd2: intercept = 16'd502;
            2'd3: intercept = 16'd767;
            default: intercept = 16'd0;
        endcase

        slope_raw = slope_product(segment, local_t_wide) + 13'd8;
        curve_raw = (local_t_squared_wide << 4)
                  + (local_t_squared_wide << 1)
                  + local_t_squared_wide + 13'd8;
        slope_term = slope_raw[12:4];
        curve_term = curve_raw[12:4];
        polynomial_comb = intercept + {7'd0, slope_term};
        if (segment == 2'd0) begin
            polynomial_comb = polynomial_comb + {7'd0, curve_term};
        end
    end

    always_ff @(posedge clk) begin
        magnitude_reg <= magnitude_comb;
        sign_reg <= sign_comb;
        valid_reg <= valid_in;

        polynomial_reg <= polynomial_comb;
        magnitude_result_reg <= magnitude_reg;
        sign_result_reg <= sign_reg;
        valid_result_reg <= valid_reg;

        if (magnitude_result_reg >= 17'd1024) begin
            y <= sign_result_reg ? 16'd0 : magnitude_result_reg[15:0];
        end else if (sign_result_reg) begin
            y <= polynomial_reg - magnitude_result_reg[15:0];
        end else begin
            y <= polynomial_reg;
        end
        valid_out <= valid_result_reg;
    end

endmodule
