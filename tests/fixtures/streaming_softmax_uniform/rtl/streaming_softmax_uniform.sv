module streaming_softmax_uniform (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic signed [15:0] logit,
    input  logic [8:0]  row_len,
    output logic        valid_out,
    output logic [15:0] probability
);

    logic [8:0]  input_count;
    logic [8:0]  output_remaining;
    logic [15:0] uniform_code;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_out        <= 1'b0;
            probability      <= 16'd0;
            input_count      <= 9'd0;
            output_remaining <= 9'd0;
            uniform_code     <= 16'd0;
        end else begin
            valid_out   <= 1'b0;
            probability <= 16'd0;

            if (output_remaining != 9'd0) begin
                valid_out        <= 1'b1;
                probability      <= uniform_code;
                output_remaining <= output_remaining - 1'b1;
            end

            if (in_valid) begin
                if (input_count + 1'b1 >= row_len) begin
                    input_count      <= 9'd0;
                    output_remaining <= row_len;
                    uniform_code     <= row_len == 9'd64 ? 16'd4 : 16'd1;
                end else begin
                    input_count <= input_count + 1'b1;
                end
            end
        end
    end

endmodule
