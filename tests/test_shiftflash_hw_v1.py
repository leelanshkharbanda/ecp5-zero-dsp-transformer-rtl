"""Unit tests for tools/profiles/shiftflash_hw_v1.py."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "profiles"))

import shiftflash_hw_v1 as oracle  # noqa: E402


def test_parse_yosys_stat_json_counts_2x_ccu2c() -> None:
    payload = {
        "creator": "Yosys 0.72",
        "modules": {
            "\\top": {
                "num_cells_by_type": {
                    "LUT4": 203,
                    "TRELLIS_COMB": 7,
                    "CCU2C": 32,
                    "TRELLIS_FF": 66,
                    "MULT18X18D": 1,
                    "DP16KD": 2,
                    "PFUMX": 57,
                    "L6MUX21": 10,
                }
            }
        },
        "design": {
            "num_cells_by_type": {
                "LUT4": 203,
                "TRELLIS_COMB": 7,
                "CCU2C": 32,
                "TRELLIS_FF": 66,
                "MULT18X18D": 1,
                "DP16KD": 2,
                "PFUMX": 57,
                "L6MUX21": 10,
            }
        },
    }
    res = oracle.parse_yosys_stat_json(payload)
    assert res["LUT_legacy"] == 210
    assert res["CCU2C"] == 32
    assert res["LUT4_eq"] == 210 + 2 * 32
    assert res["LUT4_eq"] == 274
    assert res["FF"] == 66
    assert res["DSP"] == 1
    assert res["EBR"] == 2
    assert res["cell_counts"]["PFUMX"] == 57
    assert res["cell_counts"]["L6MUX21"] == 10


def test_parse_yosys_stat_json_fallback_single_module_and_dff_variants() -> None:
    payload = {
        "modules": {
            "\\tiny": {
                "num_cells_by_type": {
                    "LUT4": 10,
                    "CCU2C": 5,
                    "TRELLIS_FF": 4,
                    "$_DFF_P_": 2,
                    "$sdff": 1,
                }
            }
        }
    }
    res = oracle.parse_yosys_stat_json(payload)
    assert res["LUT_legacy"] == 10
    assert res["LUT4_eq"] == 20
    assert res["CCU2C"] == 5
    assert res["FF"] == 7
    assert res["DSP"] == 0
    assert res["EBR"] == 0


def test_parse_simulation_json_valid_and_invalid() -> None:
    good = (
        '{"bit_exact": true, "ii1_pass": true, "reset_1cycle_pass": true, '
        '"latency": 6, "vectors_tested": 147456, "max_abs_err": 0.0044, '
        '"mse": 1.2e-6, "cosine": 0.999998}'
    )
    parsed = oracle.parse_simulation_json(good)
    assert parsed["bit_exact"] is True
    assert parsed["latency"] == 6
    assert parsed["vectors_tested"] == 147456

    with pytest.raises(ValueError, match="missing required keys"):
        oracle.parse_simulation_json('{"bit_exact": true}')


def test_aggregate_fmax_and_seeds() -> None:
    assert oracle.parse_seed_list("1, 2, 3") == (1, 2, 3)
    with pytest.raises(ValueError):
        oracle.parse_seed_list("1,1")

    agg = oracle.aggregate_fmax([(1, 120.5), (2, 110.0), (3, 130.0)])
    assert agg["Fmax_median"] == 120.5
    assert agg["Fmax_min"] == 110.0
    assert agg["Fmax_max"] == 130.0
    assert agg["Fmax_spread"] == pytest.approx(20.0)


def test_parse_sby_metadata(tmp_path: Path) -> None:
    sby = tmp_path / "demo.sby"
    sby.write_text(
        "[options]\nmode prove\ndepth 20\n\n[engines]\nsmtbmc z3\n\n[script]\nread -formal a.sv\n",
        encoding="utf-8",
    )
    meta = oracle.parse_sby_metadata(sby)
    assert meta["mode"] == "prove"
    assert meta["depth"] == 20
    assert meta["engine"] == "smtbmc z3"
