import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


SCALE = 1024.0
GRID_INTERVALS = 32
GRID_STEP_RAW = 128
GRID_STEP_REAL = GRID_STEP_RAW / SCALE
FRACTION_BITS = 4
FRACTION_QUANTUM_RAW = GRID_STEP_RAW // (1 << FRACTION_BITS)
ROM_SCALE = 256.0
VALUE_CODES = np.array(
    [0, 15, 26, 34, 40, 43, 44, 43, 40, 38, 34, 29, 26, 21, 18, 14,
     12, 9, 7, 5, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    dtype=np.int64,
)
ACTIVE_LIMIT_RAW = 4096
ACTIVE_MSE_LIMIT = 2.0e-6
FULL_MSE_LIMIT = 5.0e-7
MAX_AE_LIMIT = 0.005
DWMSE_LIMIT = 5.0e-6
DWMSE_SIGMA = 1.5

_ERFC = np.vectorize(math.erfc, otypes=[np.float64])


def reference(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    return 0.5 * x * _ERFC(-x / math.sqrt(2.0))


def correction(nodes: np.ndarray) -> np.ndarray:
    z = np.asarray(nodes, dtype=np.float64)
    return 0.5 * z * _ERFC(z / math.sqrt(2.0))


def rom_tables() -> tuple[np.ndarray, np.ndarray]:
    values = VALUE_CODES.copy()
    all_values = np.concatenate((values, np.array([0], dtype=np.int64)))
    return values, np.diff(all_values)


def rtl_model(codes: np.ndarray) -> np.ndarray:
    raw = np.asarray(codes, dtype=np.int64)
    if raw.shape != (65536,) or not np.array_equal(
        raw, np.arange(-32768, 32768, dtype=np.int64)
    ):
        raise ValueError("rtl_model requires the exhaustive signed 16-bit domain")
    values, deltas = rom_tables()
    magnitude = np.abs(raw)
    index = np.minimum(magnitude // GRID_STEP_RAW, GRID_INTERVALS - 1)
    fraction = (magnitude % GRID_STEP_RAW) // FRACTION_QUANTUM_RAW
    numerator = (values[index] << FRACTION_BITS) + deltas[index] * fraction
    correction_raw = np.right_shift(numerator + 2, 2)
    output = np.where(raw >= 0, magnitude - correction_raw, -correction_raw)
    tail = magnitude >= ACTIVE_LIMIT_RAW
    output[tail] = np.where(raw[tail] >= 0, raw[tail], 0)
    return output.astype(np.int64)


def model_metrics(codes: np.ndarray, outputs: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(codes, dtype=np.float64) / SCALE
    y = np.asarray(outputs, dtype=np.float64) / SCALE
    error = y - reference(x)
    active = np.abs(x) <= 8.0
    weights = np.exp(-0.5 * np.square(x[active] / DWMSE_SIGMA))
    return {
        "vectors": int(codes.size),
        "active_vectors": int(np.count_nonzero(active)),
        "active_MSE": float(np.mean(np.square(error[active]), dtype=np.float64)),
        "full_MSE": float(np.mean(np.square(error), dtype=np.float64)),
        "active_max_abs_error": float(np.max(np.abs(error[active]))),
        "full_max_abs_error": float(np.max(np.abs(error))),
        "active_DWMSE": float(
            np.sum(np.square(error[active]) * weights, dtype=np.float64)
            / np.sum(weights, dtype=np.float64)
        ),
        "dwmse_sigma": DWMSE_SIGMA,
    }


def rom_sha256() -> str:
    values, deltas = rom_tables()
    payload = json.dumps(
        {"values": values.tolist(), "deltas": deltas.tolist()},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def verify_rtl_literals(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    values, deltas = rom_tables()
    for index, value in enumerate(values):
        literal = f"value_rom[{index}] = 6'd{int(value)};"
        if text.count(literal) != 1:
            raise AssertionError(f"RTL missing or duplicates {literal}")
    for index, delta in enumerate(deltas):
        literal = (
            f"delta_rom[{index}] = -5'sd{abs(int(delta))};"
            if delta < 0
            else f"delta_rom[{index}] = 5'sd{int(delta)};"
        )
        if text.count(literal) != 1:
            raise AssertionError(f"RTL missing or duplicates {literal}")


def self_check(check_rtl: bool = False) -> dict[str, float | int | str]:
    values, deltas = rom_tables()
    assert values.shape == deltas.shape == (32,)
    nodes = np.arange(GRID_INTERVALS + 1, dtype=np.float64) * GRID_STEP_REAL
    nearest_nodes = np.floor(correction(nodes) * ROM_SCALE + 0.5).astype(np.int64)
    nearest_nodes[-1] = 0
    assert values[0] == 0
    assert np.all(np.abs(values - nearest_nodes[:-1]) <= 1)
    assert np.all((values >= 0) & (values <= 63))
    assert np.all((deltas >= -16) & (deltas <= 15))
    codes = np.arange(-32768, 32768, dtype=np.int64)
    outputs = rtl_model(codes)
    assert outputs.size == 65536
    assert np.all((outputs >= -32768) & (outputs <= 32767))
    magnitude = np.abs(codes)
    positive = codes >= 0
    positive_magnitude = magnitude[positive]
    assert np.array_equal(
        outputs[32768 - positive_magnitude],
        outputs[32768 + positive_magnitude] - positive_magnitude,
    )
    tail = magnitude >= ACTIVE_LIMIT_RAW
    assert np.array_equal(outputs[tail], np.where(codes[tail] >= 0, codes[tail], 0))
    metrics = model_metrics(codes, outputs)
    assert metrics["active_vectors"] == 16385
    assert metrics["active_MSE"] <= ACTIVE_MSE_LIMIT
    assert metrics["full_MSE"] <= FULL_MSE_LIMIT
    assert metrics["active_max_abs_error"] <= MAX_AE_LIMIT
    assert metrics["full_max_abs_error"] <= MAX_AE_LIMIT
    assert metrics["active_DWMSE"] <= DWMSE_LIMIT
    if check_rtl:
        verify_rtl_literals(Path(__file__).resolve().parent / "rtl" / "gelu_q610_rom_interp.sv")
    return {
        "model": "exhaustive fixed-point ROM interpolation prediction",
        "rom_sha256": rom_sha256(),
        "value_width": 6,
        "delta_width": 5,
        "fraction_width": FRACTION_BITS,
        "value_max": int(values.max()),
        "delta_min": int(deltas.min()),
        "delta_max": int(deltas.max()),
        **metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-rtl", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_check(args.check_rtl), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
