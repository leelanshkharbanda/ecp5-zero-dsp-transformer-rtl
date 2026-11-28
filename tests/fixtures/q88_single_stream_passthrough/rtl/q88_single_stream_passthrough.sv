module q88_single_stream_passthrough (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [15:0] in_code,
    output logic        valid_out,
    output logic [15:0] out_code
);

    logic       valid_pending;
    logic [15:0] code_pending;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_pending <= 1'b0;
            code_pending  <= 16'sd0;
            valid_out     <= 1'b0;
            out_code      <= 16'sd0;
        end else begin
            valid_pending <= in_valid;
            code_pending  <= in_code;
            valid_out     <= valid_pending;
            out_code      <= code_pending;
        end
    end

endmodule
