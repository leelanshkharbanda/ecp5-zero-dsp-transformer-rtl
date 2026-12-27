#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Vdut.h"
#include "verilated.h"

namespace {

#pragma pack(push, 1)
struct FileHeader {
    uint32_t magic;
    uint32_t num_workloads;
    uint32_t d_head;
    uint32_t tile_bc;
};

struct WorkloadHeader {
    uint32_t name_len;
    uint32_t n;
    uint32_t tau;
    uint32_t num_tiles;
    uint32_t num_rows;
};

struct TileMetaRec {
    uint8_t tile_v_skip;
    uint8_t rescale_en;
    uint8_t dm;
};

struct WeightRec {
    uint16_t w_o;
    uint8_t elem_skip;
    uint8_t tstart;
    uint8_t tend;
};

struct NormRec {
    uint16_t inv_l_mant;
    uint16_t inv_l_rshift;
    uint32_t l_acc;
    uint32_t rescales;
};
#pragma pack(pop)

struct RowData {
    std::vector<int16_t> streamed_scores;
    std::vector<int16_t> v_flat;  // [n * d_head]
    std::vector<double> fp64_out;
    std::vector<TileMetaRec> tile_metas;
    std::vector<WeightRec> weights;
    NormRec norm;
    std::vector<int64_t> o_q10;
};

struct Workload {
    std::string name;
    uint32_t n;
    uint32_t tau;
    std::vector<uint32_t> tile_order;
    std::vector<RowData> rows;
};

struct ErrStats {
    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    uint64_t count = 0;

    void add(double actual, double expected) {
        double err = std::fabs(actual - expected);
        if (err > max_abs_err) max_abs_err = err;
        sum_sq_err += err * err;
        dot += actual * expected;
        norm_a += actual * actual;
        norm_b += expected * expected;
        count++;
    }

    double mse() const { return count ? (sum_sq_err / static_cast<double>(count)) : 0.0; }
    double rmse() const { return std::sqrt(mse()); }
    double cosine() const {
        double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        return (denom > 0.0) ? (dot / denom) : 1.0;
    }
};

struct ArchSummary {
    std::string name;
    uint32_t n = 0;
    uint32_t tau = 0;
    ErrStats err;
    uint64_t tiles_skipped = 0;
    uint64_t tiles_total = 0;
    uint64_t elems_skipped = 0;
    uint64_t elems_total = 0;
    uint64_t rescales = 0;
    uint64_t rows = 0;
    uint64_t mismatches = 0;
};

void read_exact(FILE* fp, void* buf, size_t nbytes) {
    if (nbytes == 0) return;
    size_t got = std::fread(buf, 1, nbytes, fp);
    if (got != nbytes) {
        throw std::runtime_error("short read from python reference.py --emit-binary");
    }
}

void tick(Vdut& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

void clear_inputs(Vdut& dut) {
    dut.valid_i = 0;
    dut.s_q10_i = 0;
    dut.tile_start_i = 0;
    dut.tile_end_i = 0;
    dut.row_start_i = 0;
    dut.row_end_i = 0;
    dut.tau_i = 0;
}

void sync_reset(Vdut& dut, int cycles = 2) {
    dut.rst_n = 0;
    clear_inputs(dut);
    for (int i = 0; i < cycles; ++i) tick(dut);
    dut.rst_n = 1;
}

int64_t round_rshift_s64(int64_t val, int sh) {
    if (sh <= 0) return val;
    if (sh >= 62) return 0;
    return (val + (int64_t(1) << (sh - 1))) >> sh;
}

struct ActiveTileInfo {
    uint32_t tile_id;
    bool is_first_row;
    bool rescale_en;
    uint8_t dm;
};

// Verify a continuous II=1 stream of multiple rows back-to-back with ZERO idle bubbles!
uint64_t run_continuous_rows(
    Vdut& dut,
    const std::vector<const Workload*>& w_list,
    const std::vector<size_t>& row_indices,
    uint32_t d_head,
    uint32_t tile_bc,
    std::vector<ArchSummary*>& summary_targets,
    int* out_latency
) {
    // Flatten all input tokens across all queued rows with ZERO idle cycles between tiles or rows!
    struct InToken {
        int16_t score;
        uint8_t tstart;
        uint8_t tend;
        uint8_t rstart;
        uint8_t rend;
        uint8_t tau;
    };

    struct ExpMeta {
        size_t job_idx;
        uint32_t tile_id;
        bool is_first_row;
        TileMetaRec rec;
    };

    struct ExpWeight {
        size_t job_idx;
        WeightRec rec;
    };

    struct ExpNorm {
        size_t job_idx;
        NormRec rec;
    };

    std::vector<InToken> in_stream;
    std::vector<ExpMeta> exp_metas;
    std::vector<ExpWeight> exp_weights;
    std::vector<ExpNorm> exp_norms;

    for (size_t ji = 0; ji < w_list.size(); ++ji) {
        const Workload& w = *w_list[ji];
        const RowData& r = w.rows[row_indices[ji]];
        size_t num_tiles = w.tile_order.size();
        for (size_t step = 0; step < num_tiles; ++step) {
            for (uint32_t j = 0; j < tile_bc; ++j) {
                InToken tok;
                tok.score = r.streamed_scores[step * tile_bc + j];
                tok.tstart = (j == 0) ? 1 : 0;
                tok.tend = (j == tile_bc - 1) ? 1 : 0;
                tok.rstart = (step == 0 && j == 0) ? 1 : 0;
                tok.rend = (step == num_tiles - 1 && j == tile_bc - 1) ? 1 : 0;
                tok.tau = static_cast<uint8_t>(w.tau);
                in_stream.push_back(tok);
            }
            exp_metas.push_back({ji, w.tile_order[step], step == 0, r.tile_metas[step]});
        }
        for (const auto& wr : r.weights) {
            exp_weights.push_back({ji, wr});
        }
        exp_norms.push_back({ji, r.norm});
    }

    sync_reset(dut, 2);

    size_t meta_idx = 0;
    size_t w_idx = 0;
    size_t norm_idx = 0;
    uint64_t mismatches = 0;

    // Hardware-driven downstream O_acc state driven purely by DUT outputs!
    std::deque<ActiveTileInfo> active_tile_q;
    std::vector<int64_t> o_acc(d_head, 0);
    std::deque<std::vector<int64_t>> completed_o_acc_q;
    uint32_t cur_tile_id = 0;
    uint32_t cur_elem_in_tile = 0;
    bool in_row_o_acc = false;

    int first_w_cycle = -1;
    int first_tile_end_cycle = -1;

    size_t total_cycles = in_stream.size() + 128;
    for (size_t cyc = 0; cyc < total_cycles; ++cyc) {
        if (cyc < in_stream.size()) {
            const auto& tok = in_stream[cyc];
            dut.valid_i = 1;
            dut.s_q10_i = static_cast<uint16_t>(tok.score);
            dut.tile_start_i = tok.tstart;
            dut.tile_end_i = tok.tend;
            dut.row_start_i = tok.rstart;
            dut.row_end_i = tok.rend;
            dut.tau_i = tok.tau;
            if (tok.tend && first_tile_end_cycle < 0) {
                first_tile_end_cycle = static_cast<int>(cyc);
            }
        } else {
            clear_inputs(dut);
        }

        tick(dut);

        // 1. Check tile_meta_valid_o
        if (dut.tile_meta_valid_o) {
            if (meta_idx >= exp_metas.size()) {
                mismatches++;
            } else {
                const auto& em = exp_metas[meta_idx];
                ArchSummary* sm = summary_targets[em.job_idx];
                bool ok = (dut.tile_v_skip_o == em.rec.tile_v_skip) &&
                          (dut.rescale_en_o == em.rec.rescale_en) &&
                          (dut.dM_o == em.rec.dm);
                if (!ok) {
                    mismatches++;
                    if (sm) sm->mismatches++;
                }
                if (dut.tile_v_skip_o && dut.rescale_en_o) {
                    mismatches++;
                    if (sm) sm->mismatches++;
                }
                if (sm) {
                    sm->tiles_total++;
                    if (dut.tile_v_skip_o) {
                        sm->tiles_skipped++;
                        sm->elems_skipped += tile_bc;
                        sm->elems_total += tile_bc;
                    }
                    if (dut.rescale_en_o) sm->rescales++;
                }
                if (!dut.tile_v_skip_o) {
                    active_tile_q.push_back({
                        em.tile_id,
                        em.is_first_row,
                        dut.rescale_en_o != 0,
                        static_cast<uint8_t>(dut.dM_o),
                    });
                } else {
                    // Track if the skipped tile was the last tile of a row
                    const Workload& w = *w_list[em.job_idx];
                    bool is_last_tile_of_row = (em.tile_id == w.tile_order.back());
                    if (is_last_tile_of_row) {
                        // Mark completed_o_acc once active_tile_q drains (handled via row boundary)
                        // Push a sentinel with tile_id = UINT32_MAX to flush O_acc in order!
                        active_tile_q.push_back({UINT32_MAX, false, false, 0});
                    }
                }
            }
            meta_idx++;
        }

        // Flush any queued skipped-row-end sentinels if Pass 2 is not currently mid-tile
        auto flush_sentinels = [&]() {
            while (!active_tile_q.empty() && active_tile_q.front().tile_id == UINT32_MAX) {
                completed_o_acc_q.push_back(o_acc);
                in_row_o_acc = false;
                active_tile_q.pop_front();
            }
        };

        // 2. Check w_valid_o & drive downstream O_acc bank!
        if (dut.w_valid_o) {
            if (first_w_cycle < 0) first_w_cycle = static_cast<int>(cyc);
            if (w_idx >= exp_weights.size()) {
                mismatches++;
            } else {
                const auto& ew = exp_weights[w_idx];
                const Workload& w = *w_list[ew.job_idx];
                const RowData& r = w.rows[row_indices[ew.job_idx]];
                ArchSummary* sm = summary_targets[ew.job_idx];

                bool ok = (dut.w_o == ew.rec.w_o) &&
                          (dut.elem_v_skip_o == ew.rec.elem_skip) &&
                          (dut.w_tile_start_o == ew.rec.tstart) &&
                          (dut.w_tile_end_o == ew.rec.tend);
                if (!ok) {
                    mismatches++;
                    if (sm) sm->mismatches++;
                }
                if (dut.elem_v_skip_o && dut.w_o != 0) {
                    mismatches++;
                    if (sm) sm->mismatches++;
                }
                if (sm) {
                    sm->elems_total++;
                    if (dut.elem_v_skip_o) sm->elems_skipped++;
                }

                if (dut.w_tile_start_o) {
                    flush_sentinels();
                    if (active_tile_q.empty()) {
                        mismatches++;
                    } else {
                        ActiveTileInfo ti = active_tile_q.front();
                        active_tile_q.pop_front();
                        cur_tile_id = ti.tile_id;
                        cur_elem_in_tile = 0;
                        if (ti.is_first_row) {
                            std::fill(o_acc.begin(), o_acc.end(), 0);
                            in_row_o_acc = true;
                        } else if (ti.rescale_en) {
                            for (uint32_t c = 0; c < d_head; ++c) {
                                o_acc[c] = round_rshift_s64(o_acc[c], ti.dm);
                            }
                        }
                    }
                }

                if (!dut.elem_v_skip_o) {
                    uint32_t tok_idx = cur_tile_id * tile_bc + cur_elem_in_tile;
                    const int16_t* v_row = &r.v_flat[tok_idx * d_head];
                    int64_t w_val = static_cast<int64_t>(dut.w_o);
                    for (uint32_t c = 0; c < d_head; ++c) {
                        o_acc[c] += w_val * static_cast<int64_t>(v_row[c]);
                    }
                }
                cur_elem_in_tile++;

                if (dut.w_row_end_o) {
                    completed_o_acc_q.push_back(o_acc);
                    in_row_o_acc = false;
                }
            }
            w_idx++;
        }

        // 3. Check inv_l_valid_o & compute final normalized attention output O_q10!
        if (dut.inv_l_valid_o) {
            flush_sentinels();
            if (norm_idx >= exp_norms.size()) {
                mismatches++;
            } else {
                const auto& en = exp_norms[norm_idx];
                const Workload& w = *w_list[en.job_idx];
                const RowData& r = w.rows[row_indices[en.job_idx]];
                ArchSummary* sm = summary_targets[en.job_idx];

                bool ok = (dut.inv_l_mant_o == en.rec.inv_l_mant) &&
                          (dut.inv_l_rshift_o == en.rec.inv_l_rshift);
                if (!ok) {
                    mismatches++;
                    if (sm) sm->mismatches++;
                }

                if (completed_o_acc_q.empty()) {
                    mismatches++;
                    if (sm) sm->mismatches++;
                } else {
                    auto final_o_acc = completed_o_acc_q.front();
                    completed_o_acc_q.pop_front();
                    int64_t mant = static_cast<int64_t>(dut.inv_l_mant_o);
                    int rsh = static_cast<int>(dut.inv_l_rshift_o);
                    for (uint32_t c = 0; c < d_head; ++c) {
                        int64_t o_q10 = round_rshift_s64(final_o_acc[c] * mant, rsh);
                        if (o_q10 != r.o_q10[c]) {
                            mismatches++;
                            if (sm) sm->mismatches++;
                        }
                        if (sm) {
                            sm->err.add(static_cast<double>(o_q10) / 1024.0, r.fp64_out[c]);
                        }
                    }
                    if (sm) sm->rows++;
                }
            }
            norm_idx++;
        }
    }

    if (meta_idx != exp_metas.size() || w_idx != exp_weights.size() || norm_idx != exp_norms.size()) {
        mismatches += 1000;
    }

    if (out_latency != nullptr && first_w_cycle >= 0 && first_tile_end_cycle >= 0) {
        // Latency from tile_end_i to first weight output w_valid_o
        *out_latency = first_w_cycle - first_tile_end_cycle;
    }
    return mismatches;
}

bool test_midstream_1cycle_reset(Vdut& dut, const Workload& w, uint32_t tile_bc) {
    // Stream 2.5 tiles continuously so Pass 1, Meta, Pass 2, and l_acc are ALL simultaneously active!
    sync_reset(dut, 2);
    const RowData& r = w.rows[0];
    size_t num_tiles = w.tile_order.size();
    size_t inject_cycles = std::min<size_t>(tile_bc * 2 + 12, num_tiles * tile_bc);

    for (size_t cyc = 0; cyc < inject_cycles; ++cyc) {
        size_t step = cyc / tile_bc;
        uint32_t j = cyc % tile_bc;
        dut.valid_i = 1;
        dut.s_q10_i = static_cast<uint16_t>(r.streamed_scores[cyc]);
        dut.tile_start_i = (j == 0) ? 1 : 0;
        dut.tile_end_i = (j == tile_bc - 1) ? 1 : 0;
        dut.row_start_i = (step == 0 && j == 0) ? 1 : 0;
        dut.row_end_i = (step == num_tiles - 1 && j == tile_bc - 1) ? 1 : 0;
        dut.tau_i = static_cast<uint8_t>(w.tau);
        tick(dut);
    }

    // Assert 1-cycle synchronous active-low reset while pipeline is full!
    dut.rst_n = 0;
    dut.valid_i = 1;  // Even with valid_i=1 during reset!
    dut.s_q10_i = 10240;
    dut.tile_start_i = 1;
    dut.tile_end_i = 1;
    dut.row_start_i = 1;
    dut.row_end_i = 1;
    tick(dut);

    // Must clear ALL output valids on the VERY FIRST cycle rst_n == 0!
    if (dut.tile_meta_valid_o || dut.tile_v_skip_o || dut.rescale_en_o ||
        dut.w_valid_o || dut.elem_v_skip_o || dut.inv_l_valid_o) {
        return false;
    }

    // Release reset with valid_i = 0 and verify ZERO phantom outputs for 80 cycles!
    dut.rst_n = 1;
    clear_inputs(dut);
    for (int i = 0; i < 80; ++i) {
        tick(dut);
        if (dut.tile_meta_valid_o || dut.w_valid_o || dut.inv_l_valid_o) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    FILE* fp = popen("python3 reference.py --emit-binary", "r");
    if (!fp) {
        std::cerr << "Failed to invoke python3 reference.py --emit-binary\n";
        return 1;
    }

    FileHeader fhdr{};
    read_exact(fp, &fhdr, sizeof(fhdr));
    if (fhdr.magic != 0x53463034) {
        std::cerr << "Invalid magic header from reference.py\n";
        pclose(fp);
        return 1;
    }

    std::vector<Workload> workloads(fhdr.num_workloads);
    for (uint32_t wi = 0; wi < fhdr.num_workloads; ++wi) {
        WorkloadHeader whdr{};
        read_exact(fp, &whdr, sizeof(whdr));
        Workload& w = workloads[wi];
        w.name.resize(whdr.name_len);
        read_exact(fp, &w.name[0], whdr.name_len);
        w.n = whdr.n;
        w.tau = whdr.tau;
        w.tile_order.resize(whdr.num_tiles);
        read_exact(fp, w.tile_order.data(), whdr.num_tiles * sizeof(uint32_t));
        w.rows.resize(whdr.num_rows);

        for (uint32_t ri = 0; ri < whdr.num_rows; ++ri) {
            RowData& r = w.rows[ri];
            r.streamed_scores.resize(whdr.n);
            read_exact(fp, r.streamed_scores.data(), whdr.n * sizeof(int16_t));
            r.v_flat.resize(whdr.n * fhdr.d_head);
            read_exact(fp, r.v_flat.data(), r.v_flat.size() * sizeof(int16_t));
            r.fp64_out.resize(fhdr.d_head);
            read_exact(fp, r.fp64_out.data(), fhdr.d_head * sizeof(double));

            uint32_t n_meta = 0;
            read_exact(fp, &n_meta, sizeof(n_meta));
            r.tile_metas.resize(n_meta);
            read_exact(fp, r.tile_metas.data(), n_meta * sizeof(TileMetaRec));

            uint32_t n_w = 0;
            read_exact(fp, &n_w, sizeof(n_w));
            r.weights.resize(n_w);
            read_exact(fp, r.weights.data(), n_w * sizeof(WeightRec));

            read_exact(fp, &r.norm, sizeof(NormRec));
            r.o_q10.resize(fhdr.d_head);
            read_exact(fp, r.o_q10.data(), fhdr.d_head * sizeof(int64_t));
        }
    }
    int rc = pclose(fp);
    if (rc != 0) {
        std::cerr << "reference.py exited with status " << rc << "\n";
        return 1;
    }

    Vdut dut;
    std::vector<ArchSummary> summaries(workloads.size());
    uint64_t total_mismatches = 0;
    uint64_t total_vectors = 0;
    int measured_latency = 0;

    // 1. Run ALL 9 workloads (4 archetypes x {256, 1024} + Adversarial 26-Rescale Ramp),
    //    streaming ALL rows of each workload continuously at II = 1 with ZERO idle bubbles!
    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const Workload& w = workloads[wi];
        ArchSummary& sm = summaries[wi];
        sm.name = w.name;
        sm.n = w.n;
        sm.tau = w.tau;

        std::vector<const Workload*> w_ptrs;
        std::vector<size_t> r_idxs;
        std::vector<ArchSummary*> s_ptrs;
        for (size_t ri = 0; ri < w.rows.size(); ++ri) {
            w_ptrs.push_back(&w);
            r_idxs.push_back(ri);
            s_ptrs.push_back(&sm);
            total_vectors += w.n;
        }
        int lat = 0;
        uint64_t mm = run_continuous_rows(dut, w_ptrs, r_idxs, fhdr.d_head, fhdr.tile_bc, s_ptrs, &lat);
        if (wi == 0) measured_latency = lat;
        total_mismatches += mm;
    }

    // 2. Cross-archetype back-to-back continuous II=1 streaming stress test (ZERO bubbles across rows & mixed tau!)
    std::vector<const Workload*> mix_w;
    std::vector<size_t> mix_r;
    std::vector<ArchSummary*> mix_s;
    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        mix_w.push_back(&workloads[wi]);
        mix_r.push_back(0);
        mix_s.push_back(nullptr);
    }
    uint64_t ii1_mismatches = run_continuous_rows(dut, mix_w, mix_r, fhdr.d_head, fhdr.tile_bc, mix_s, nullptr);
    bool ii1_pass = (ii1_mismatches == 0);
    total_mismatches += ii1_mismatches;

    // 3. Mid-stream 1-cycle synchronous reset test + post-reset recovery check
    bool reset_ok = test_midstream_1cycle_reset(dut, workloads[3], fhdr.tile_bc);  // uniform_256 (all tiles active)
    if (reset_ok) {
        std::vector<const Workload*> rec_w = {&workloads[0]};
        std::vector<size_t> rec_r = {0};
        std::vector<ArchSummary*> rec_s = {nullptr};
        if (run_continuous_rows(dut, rec_w, rec_r, fhdr.d_head, fhdr.tile_bc, rec_s, nullptr) != 0) {
            reset_ok = false;
        }
    }

    // Aggregate global error stats across all 9 workloads
    ErrStats global_err;
    for (const auto& sm : summaries) {
        if (sm.err.max_abs_err > global_err.max_abs_err) global_err.max_abs_err = sm.err.max_abs_err;
        global_err.sum_sq_err += sm.err.sum_sq_err;
        global_err.dot += sm.err.dot;
        global_err.norm_a += sm.err.norm_a;
        global_err.norm_b += sm.err.norm_b;
        global_err.count += sm.err.count;
    }

    std::cout << std::setprecision(12);
    std::cout << "{\n";
    std::cout << "  \"bit_exact\": " << (total_mismatches == 0 ? "true" : "false") << ",\n";
    std::cout << "  \"mismatches\": " << total_mismatches << ",\n";
    std::cout << "  \"ii1_pass\": " << (ii1_pass ? "true" : "false") << ",\n";
    std::cout << "  \"reset_1cycle_pass\": " << (reset_ok ? "true" : "false") << ",\n";
    std::cout << "  \"latency\": " << measured_latency << ",\n";
    std::cout << "  \"vectors_tested\": " << total_vectors << ",\n";
    std::cout << "  \"max_abs_err\": " << global_err.max_abs_err << ",\n";
    std::cout << "  \"mse\": " << global_err.mse() << ",\n";
    std::cout << "  \"rmse\": " << global_err.rmse() << ",\n";
    std::cout << "  \"cosine\": " << global_err.cosine() << ",\n";
    std::cout << "  \"archetypes\": {\n";
    for (size_t i = 0; i < summaries.size(); ++i) {
        const auto& sm = summaries[i];
        double t_skip_pct = sm.tiles_total ? (100.0 * sm.tiles_skipped / sm.tiles_total) : 0.0;
        double e_skip_pct = sm.elems_total ? (100.0 * sm.elems_skipped / sm.elems_total) : 0.0;
        double resc_per_row = sm.rows ? (static_cast<double>(sm.rescales) / sm.rows) : 0.0;
        std::cout << "    \"" << sm.name << "\": {\n";
        std::cout << "      \"N\": " << sm.n << ",\n";
        std::cout << "      \"tau\": " << sm.tau << ",\n";
        std::cout << "      \"cosine\": " << sm.err.cosine() << ",\n";
        std::cout << "      \"rmse\": " << sm.err.rmse() << ",\n";
        std::cout << "      \"mse\": " << sm.err.mse() << ",\n";
        std::cout << "      \"max_abs_err\": " << sm.err.max_abs_err << ",\n";
        std::cout << "      \"tile_v_skip_pct\": " << t_skip_pct << ",\n";
        std::cout << "      \"elem_v_skip_pct\": " << e_skip_pct << ",\n";
        std::cout << "      \"rescales_per_row\": " << resc_per_row << ",\n";
        std::cout << "      \"mismatches\": " << sm.mismatches << "\n";
        std::cout << "    }" << (i + 1 < summaries.size() ? "," : "") << "\n";
    }
    std::cout << "  }\n";
    std::cout << "}\n";

    return (total_mismatches == 0 && ii1_pass && reset_ok) ? 0 : 1;
}
