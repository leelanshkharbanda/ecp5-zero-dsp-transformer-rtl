module multi_mode_q610_stream_passthrough (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic        mode,
    input  logic [15:0] in_code,
    output logic        valid_out,
    output logic [15:0] out_code
);
    logic valid_pending;
    logic [15:0] code_pending;
    (* keep *) logic mode_pending;
    (* keep *) logic mode_history;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_pending <= 1'b0;
            code_pending  <= 16'sd0;
            valid_out     <= 1'b0;
            out_code      <= 16'sd0;
            mode_pending  <= 1'b0;
            mode_history  <= 1'b0;
        end else begin
            valid_pending <= in_valid;
            code_pending  <= in_code;
            valid_out     <= valid_pending;
            out_code      <= code_pending ^ {15'b0, mode_pending};
            mode_pending  <= mode;
            mode_history  <= mode_pending;
        end
    end
endmodule

module multi_mode_q610_stream_mode_broken (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic        mode,
    input  logic [15:0] in_code,
    output logic        valid_out,
    output logic [15:0] out_code
);
    logic valid_pending;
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

module multi_mode_q610_stream_reset_broken (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic        mode,
    input  logic [15:0] in_code,
    output logic        valid_out,
    output logic [15:0] out_code
);
    logic valid_pending;
    logic [15:0] code_pending;
    logic mode_pending;

    always_ff @(posedge clk) begin
        valid_pending <= in_valid;
        code_pending  <= in_code;
        mode_pending  <= mode;
        valid_out     <= valid_pending;
        out_code      <= code_pending ^ {15'b0, mode_pending};
    end
endmodule
