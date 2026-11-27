`timescale 1ns/1ps

module silu_piecewise_quadratic (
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

    logic [2:0]  segment;
    logic [5:0]  local_t;
    logic [5:0]  local_t_squared_q6;
    logic signed [15:0] intercept;
    logic signed [12:0] slope_raw;
    logic signed [11:0] curve_raw;
    logic [8:0]  slope_term;
    logic signed [7:0] curve_term;
    logic signed [15:0] polynomial_comb;

    logic signed [15:0] polynomial_reg;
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

    function automatic logic signed [12:0] slope_product(
        input logic [2:0] segment_value,
        input logic [5:0] value
    );
        logic signed [12:0] v;
        begin
            v = {7'd0, value};
            case (segment_value)
                3'd0: slope_product = (v <<< 5) + v;
                3'd1: slope_product = (v <<< 6) - (v <<< 2) + v;
                3'd2: slope_product = (v <<< 6) + (v <<< 2) + (v <<< 1);
                3'd3: slope_product = (v <<< 6) + (v <<< 2) + (v <<< 1);
                3'd4: slope_product = (v <<< 6) + (v <<< 1) + v;
                3'd5: slope_product = (v <<< 6) + (v <<< 1);
                3'd6: slope_product = (v <<< 6) + v;
                3'd7: slope_product = (v <<< 6);
                default: slope_product = 13'sd0;
            endcase
        end
    endfunction

    function automatic logic signed [11:0] curve_product(
        input logic [2:0] segment_value,
        input logic [5:0] value
    );
        logic signed [11:0] v;
        begin
            v = {6'd0, value};
            case (segment_value)
                3'd0: curve_product = (v <<< 3) + (v <<< 2) + (v <<< 1);
                3'd1: curve_product = (v <<< 2) + v;
                3'd2: curve_product = 12'sd0;
                3'd3: curve_product = -v;
                3'd4: curve_product = -v;
                3'd5: curve_product = 12'sd0;
                3'd6: curve_product = 12'sd0;
                3'd7: curve_product = 12'sd0;
                default: curve_product = 12'sd0;
            endcase
        end
    endfunction

    always_comb begin
        segment = magnitude_reg[10:8];
        local_t = magnitude_reg[7:2];
        local_t_squared_q6 = square_q6(local_t);

        case (segment)
            3'd0: intercept = 16'sd0;
            3'd1: intercept = 16'sd187;
            3'd2: intercept = 16'sd451;
            3'd3: intercept = 16'sd732;
            3'd4: intercept = 16'sd1006;
            3'd5: intercept = 16'sd1271;
            3'd6: intercept = 16'sd1532;
            3'd7: intercept = 16'sd1790;
            default: intercept = 16'sd0;
        endcase

        slope_raw = slope_product(segment, local_t) + 13'sd8;
        curve_raw = curve_product(segment, local_t_squared_q6) + 12'sd8;
        slope_term = slope_raw[12:4];
        curve_term = curve_raw[11:4];
        polynomial_comb = intercept + $signed({7'd0, slope_term})
                        + $signed({{8{curve_term[7]}}, curve_term});
    end

    always_ff @(posedge clk) begin
        magnitude_reg <= magnitude_comb;
        sign_reg <= sign_comb;
        valid_reg <= valid_in;

        polynomial_reg <= polynomial_comb;
        magnitude_result_reg <= magnitude_reg;
        sign_result_reg <= sign_reg;
        valid_result_reg <= valid_reg;

        if (magnitude_result_reg >= 17'd2048) begin
            y <= sign_result_reg ? 16'd0 : magnitude_result_reg[15:0];
        end else if (sign_result_reg) begin
            y <= polynomial_reg - $signed(magnitude_result_reg[15:0]);
        end else begin
            y <= polynomial_reg[15:0];
        end
        valid_out <= valid_result_reg;
    end

endmodule
