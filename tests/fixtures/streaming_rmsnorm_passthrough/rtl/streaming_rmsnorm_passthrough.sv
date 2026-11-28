module streaming_rmsnorm_passthrough (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    input  logic signed [15:0] x,
    input  logic [8:0]         vector_len,
    output logic               valid_out,
    output logic signed [15:0] y
);

    logic               input_valid_q;
    logic signed [15:0] input_q;

    // Two registered stages make the identity fixture's element latency one
    // cycle while keeping the datapath independent of vector_len.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            input_valid_q <= 1'b0;
            input_q       <= 16'sd0;
            valid_out     <= 1'b0;
            y             <= 16'sd0;
        end else begin
            input_valid_q <= in_valid;
            input_q       <= x;
            valid_out     <= input_valid_q;
            if (input_valid_q)
                y <= input_q;
        end
    end

endmodule
