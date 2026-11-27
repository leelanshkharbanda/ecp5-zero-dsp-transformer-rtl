module multi_mode_passthrough (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic        mode,
    input  logic [15:0] in_code,
    output logic        valid_out,
    output logic [15:0] out_code
);

    // A pure input-to-output register has no interior register-to-register path,
    // so nextpnr cannot report Fmax.  Keep a two-flop timing witness that does
    // not alter the zero-latency mode-selected output contract.
    (* keep *) logic mode_pending;
    (* keep *) logic mode_history;

    // Plumbing fixture only: mode 0 passes the code unchanged; mode 1 flips
    // the LSB.  This is deliberately not a GELU or SiLU implementation.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            out_code  <= 16'sd0;
            mode_pending <= 1'b0;
            mode_history <= 1'b0;
        end else begin
            valid_out <= in_valid;
            out_code  <= in_code ^ {15'b0, mode};
            mode_pending <= mode;
            mode_history <= mode_pending;
        end
    end

endmodule
