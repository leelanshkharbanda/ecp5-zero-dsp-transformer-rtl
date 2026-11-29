import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np


SCALE = 1024.0
GRID_INTERVALS = 64
GRID_STEP_RAW = 128
GRID_STEP_REAL = GRID_STEP_RAW / SCALE
FRACTION_BITS = 4
FRACTION_QUANTUM_RAW = GRID_STEP_RAW // (1 << FRACTION_BITS)
ROM_SCALE = 256.0
DWMSE_SIGMA = 1.5
GELU_VALUES = np.array(
    [0, 15, 26, 34, 40, 43, 44, 43, 41, 37, 34, 29, 26, 21, 18, 14,
     12, 9, 7, 5, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    dtype=np.int64,
)


@dataclass(frozen=True)
class AccuracyLimits:
    active_mse: float
    full_mse: float
    active_max_abs_error: float
    full_max_abs_error: float
    active_dwmse: float


@dataclass(frozen=True)
class ActivationSpec:
    name: str
    intervals: int
    tail_raw: int
    values: tuple[int, ...]
    limits: AccuracyLimits


def silu_values() -> tuple[int, ...]:
    nodes = np.arange(GRID_INTERVALS + 1, dtype=np.float64) * GRID_STEP_REAL
    correction = nodes / (1.0 + np.exp(nodes))
    rounded = np.floor(correction * ROM_SCALE + 0.5).astype(np.int64)
    rounded[-1] = 0
    return tuple(int(value) for value in rounded[:-1])


def specifications() -> dict[int, ActivationSpec]:
    return {
        0: ActivationSpec(
            name="gelu",
            intervals=32,
            tail_raw=4096,
            values=tuple(int(value) for value in GELU_VALUES),
            limits=AccuracyLimits(
                active_mse=5.643250445141283e-07,
                full_mse=1.41089872045349e-07,
                active_max_abs_error=0.004028964062792,
                full_max_abs_error=0.004028964062792,
                active_dwmse=1.4614000705802626e-06,
            ),
        ),
        1: ActivationSpec(
            name="silu",
            intervals=64,
            tail_raw=8192,
            values=silu_values(),
            limits=AccuracyLimits(
                active_mse=1.173643018944515e-06,
                full_mse=4.207454387702731e-07,
                active_max_abs_error=0.0044251087806624345,
                full_max_abs_error=0.0044251087806624345,
                active_dwmse=2.031681253174662e-06,
            ),
        ),
    }


def reference(values: np.ndarray, modes: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    mode = np.asarray(modes)
    if x.shape != mode.shape:
        raise ValueError("values and modes must have identical shapes")
    if not np.all(np.isin(mode, (0, 1))):
        raise ValueError("mode must be 0 or 1")
    result = np.empty(x.shape, dtype=np.float64)
    gelu = mode == 0
    erf_values = np.fromiter(
        (math.erf(float(value) / math.sqrt(2.0)) for value in x[gelu].flat),
        dtype=np.float64,
        count=int(np.count_nonzero(gelu)),
    )
    result[gelu] = 0.5 * x[gelu] * (1.0 + erf_values)
    silu = ~gelu
    positive = silu & (x >= 0.0)
    result[positive] = x[positive] / (1.0 + np.exp(-x[positive]))
    negative = silu & (x < 0.0)
    exponential = np.exp(x[negative])
    result[negative] = x[negative] * exponential / (1.0 + exponential)
    return result


def rom_tables(mode: int) -> tuple[np.ndarray, np.ndarray]:
    spec = specifications()[mode]
    values = np.asarray(spec.values, dtype=np.int64)
    all_values = np.concatenate((values, np.array([0], dtype=np.int64)))
    return values, np.diff(all_values)


def rtl_model(codes: np.ndarray, modes: np.ndarray) -> np.ndarray:
    raw = np.asarray(codes, dtype=np.int64)
    mode = np.asarray(modes, dtype=np.int64)
    if raw.shape != mode.shape or raw.ndim != 1:
        raise ValueError("codes and modes must be identical one-dimensional shapes")
    if not np.all(np.isin(mode, (0, 1))):
        raise ValueError("mode must be 0 or 1")
    if np.any((raw < -32768) | (raw > 32767)):
        raise ValueError("codes are outside signed int16")
    magnitude = np.abs(raw)
    fraction = (magnitude % GRID_STEP_RAW) // FRACTION_QUANTUM_RAW
    output = np.empty(raw.shape, dtype=np.int64)
    for mode_value, spec in specifications().items():
        selected = mode == mode_value
        values, deltas = rom_tables(mode_value)
        index = np.minimum(magnitude[selected] // GRID_STEP_RAW, spec.intervals - 1)
        numerator = (values[index] << FRACTION_BITS) + deltas[index] * fraction[selected]
        correction_raw = np.right_shift(numerator + 2, 2)
        selected_raw = raw[selected]
        selected_magnitude = magnitude[selected]
        selected_output = np.where(
            selected_raw >= 0,
            selected_magnitude - correction_raw,
            -correction_raw,
        )
        tail = selected_magnitude >= spec.tail_raw
        selected_output[tail] = np.where(selected_raw[tail] >= 0, selected_raw[tail], 0)
        output[selected] = selected_output
    return output


def model_metrics(codes: np.ndarray, modes: np.ndarray, outputs: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(codes, dtype=np.float64) / SCALE
    mode = np.asarray(modes)
    y = np.asarray(outputs, dtype=np.float64) / SCALE
    expected = reference(x, mode)
    error = y - expected
    active = (x >= -8.0) & (x <= 8.0)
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
    payload = {
        str(mode): {
            "values": list(spec.values),
            "deltas": np.diff(np.append(np.asarray(spec.values), 0)).tolist(),
        }
        for mode, spec in specifications().items()
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def verify_rtl_literals(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for mode, spec in specifications().items():
        values, deltas = rom_tables(mode)
        value_name = f"{spec.name}_value_rom"
        delta_name = f"{spec.name}_delta_rom"
        for index, value in enumerate(values):
            literal = f"{value_name}[{index}] = 7'd{int(value)};"
            if text.count(literal) != 1:
                raise AssertionError(f"RTL missing or duplicates {literal}")
        for index, delta in enumerate(deltas):
            literal = (
                f"{delta_name}[{index}] = -5'sd{abs(int(delta))};"
                if delta < 0
                else f"{delta_name}[{index}] = 5'sd{int(delta)};"
            )
            if text.count(literal) != 1:
                raise AssertionError(f"RTL missing or duplicates {literal}")


def self_check(check_rtl: bool = False) -> dict:
    specs = specifications()
    for mode, spec in specs.items():
        values, deltas = rom_tables(mode)
        assert values.shape == deltas.shape == (spec.intervals,)
        assert np.all((values >= 0) & (values <= 127))
        assert np.all((deltas >= -16) & (deltas <= 15))
    codes = np.arange(-32768, 32768, dtype=np.int64)
    modes = np.concatenate((np.zeros(codes.size, dtype=np.int64), np.ones(codes.size, dtype=np.int64)))
    inputs = np.concatenate((codes, codes))
    outputs = rtl_model(inputs, modes)
    assert np.all((outputs >= -32768) & (outputs <= 32767))
    per_mode = {}
    for mode, spec in specs.items():
        selected = modes == mode
        mode_outputs = outputs[selected]
        metrics = model_metrics(inputs[selected], modes[selected], mode_outputs)
        assert metrics["vectors"] == 65536
        assert metrics["active_vectors"] == 16385
        limits = spec.limits
        assert metrics["active_MSE"] <= limits.active_mse
        assert metrics["full_MSE"] <= limits.full_mse
        assert metrics["active_max_abs_error"] <= limits.active_max_abs_error
        assert metrics["full_max_abs_error"] <= limits.full_max_abs_error
        assert metrics["active_DWMSE"] <= limits.active_dwmse
        positive_magnitude = np.arange(32768, dtype=np.int64)
        assert np.array_equal(
            mode_outputs[32768 - positive_magnitude],
            mode_outputs[32768 + positive_magnitude] - positive_magnitude,
        )
        tail = np.abs(codes) >= spec.tail_raw
        assert np.array_equal(
            mode_outputs[tail],
            np.where(codes[tail] >= 0, codes[tail], 0),
        )
        per_mode[spec.name] = metrics
    assert np.count_nonzero(outputs[:65536] != outputs[65536:]) > 1
    if check_rtl:
        verify_rtl_literals(Path(__file__).resolve().parent / "rtl" / "unified_gelu_silu_q610.sv")
    return {
        "model": "exhaustive fixed-point ROM interpolation prediction",
        "rom_sha256": rom_sha256(),
        "scale": SCALE,
        "grid_step_raw": GRID_STEP_RAW,
        "fraction_bits": FRACTION_BITS,
        "per_mode": per_mode,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-rtl", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_check(args.check_rtl), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
