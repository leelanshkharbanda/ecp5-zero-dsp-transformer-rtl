"""Exact integer full-logit E2Softmax model and fixed-corpus schedule check."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


COEFFICIENTS = (256, 205, 171, 146)
LOG2_CODE_MAX = 15
SUM_FRACTION_BITS = 15
SUM_WIDTH_BITS = 24
PROBABILITY_MAX_CODE = 256
MEMORY_ENTRIES = 512
MEMORY_WIDTH_BITS = 16
BANK_COUNT = 2
BANK_ENTRIES = 256
OUTPUT_LATENCY_CYCLES = 2
ROW_LENGTH_SEQUENCE = (64, 64, 64, 256, 256, 256)
REGIME_SEQUENCE = ("normal", "near_zero", "outlier", "normal", "near_zero", "outlier")
SEED_SEQUENCE = (6401, 6402, 6403, 25601, 25602, 25603)


def log2_exp_code(delta):
    if not isinstance(delta, int) or isinstance(delta, bool) or delta < 0:
        raise ValueError("delta must be a nonnegative signed Q8.8 integer")
    approximate = delta + (delta >> 1) - (delta >> 4)
    return min(LOG2_CODE_MAX, (approximate + 128) >> 8)


def round_even_power_two_division(numerator, exponent):
    if (
        not isinstance(numerator, int)
        or isinstance(numerator, bool)
        or numerator < 0
        or not isinstance(exponent, int)
        or isinstance(exponent, bool)
        or exponent < 0
    ):
        raise ValueError("numerator and exponent must be nonnegative integers")
    if exponent == 0:
        return numerator
    quotient, remainder = divmod(numerator, 1 << exponent)
    halfway = 1 << (exponent - 1)
    if remainder > halfway or (remainder == halfway and quotient & 1):
        quotient += 1
    return quotient


def _validate_row(logits, row_len):
    if row_len not in (64, 256) or len(logits) != row_len:
        raise ValueError("row length must match one of the v2 profile rows")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in logits):
        raise ValueError("logits must be integers")
    if any(not -32768 <= value <= 32767 for value in logits):
        raise ValueError("logits must be signed Q8.8")


def _memory_address(index):
    pointer = index % MEMORY_ENTRIES
    return pointer, pointer // BANK_ENTRIES, pointer % BANK_ENTRIES


def softmax_row(logits, row_len):
    _validate_row(logits, row_len)
    memory = [[0] * BANK_ENTRIES for _ in range(BANK_COUNT)]
    row_max = logits[0]
    online_sum = 1 << SUM_FRACTION_BITS
    pointer, bank_id, bank_pointer = _memory_address(0)
    memory[bank_id][bank_pointer] = row_max

    for index in range(1, row_len):
        value = logits[index]
        pointer, bank_id, bank_pointer = _memory_address(index)
        memory[bank_id][bank_pointer] = value
        new_max = max(row_max, value)
        if new_max > row_max:
            rebase_code = log2_exp_code(new_max - row_max)
            online_sum >>= rebase_code
            row_max = new_max
        probability_code = log2_exp_code(row_max - value)
        online_sum += 1 << (SUM_FRACTION_BITS - probability_code)
        if online_sum >= 1 << SUM_WIDTH_BITS:
            raise AssertionError("online sum exceeds unsigned 24-bit storage")

    leading_one = online_sum.bit_length() - 1
    if online_sum < 1 << SUM_FRACTION_BITS:
        raise AssertionError("online sum lost its Q15 unit term")
    sum_exponent = leading_one - SUM_FRACTION_BITS
    q_index = (online_sum >> (leading_one - 2)) & 3
    coefficient = COEFFICIENTS[q_index]

    outputs = []
    for index in range(row_len):
        pointer, bank_id, bank_pointer = _memory_address(index)
        value = memory[bank_id][bank_pointer]
        if value != logits[index]:
            raise AssertionError("stored logit changed before the output pass")
        logit_code = log2_exp_code(row_max - value)
        exponent = logit_code + sum_exponent
        probability = round_even_power_two_division(coefficient, exponent)
        outputs.append(min(PROBABILITY_MAX_CODE, probability))
    return outputs


def _row_field(row, name):
    if isinstance(row, dict):
        return row[name]
    attribute = {"row_index": "index", "row_length": "length"}.get(name, name)
    return getattr(row, attribute)


def build_schedule(rows):
    if len(rows) != len(ROW_LENGTH_SEQUENCE):
        raise ValueError("schedule check requires exactly six rows")
    normalized_rows = []
    for index, row in enumerate(rows):
        normalized = {
            "row_index": int(_row_field(row, "row_index")),
            "row_length": int(_row_field(row, "row_length")),
            "regime": _row_field(row, "regime"),
            "seed": int(_row_field(row, "seed")),
            "logits": [int(value) for value in _row_field(row, "logits")],
        }
        if normalized["row_index"] != index:
            raise ValueError("row indices must be contiguous and ordered")
        if normalized["row_length"] != ROW_LENGTH_SEQUENCE[index]:
            raise ValueError("row length sequence differs from the fixed corpus")
        if normalized["regime"] != REGIME_SEQUENCE[index]:
            raise ValueError("regime sequence differs from the fixed corpus")
        if normalized["seed"] != SEED_SEQUENCE[index]:
            raise ValueError("seed sequence differs from the fixed corpus")
        if len(normalized["logits"]) != normalized["row_length"]:
            raise ValueError("row logit count does not match its declared length")
        if any(not -32768 <= value <= 32767 for value in normalized["logits"]):
            raise ValueError("schedule logits must be signed Q8.8")
        normalized_rows.append(normalized)

    write_requests = {}
    read_requests = {}
    row_metadata = []
    input_offset = 0
    for row in normalized_rows:
        first_accept = input_offset
        last_accept = first_accept + row["row_length"] - 1
        first_output = last_accept + OUTPUT_LATENCY_CYCLES
        last_output = first_output + row["row_length"] - 1
        row_metadata.append(
            {
                "row_index": row["row_index"],
                "row_length": row["row_length"],
                "regime": row["regime"],
                "seed": row["seed"],
                "first_accept_cycle": first_accept,
                "last_accept_cycle": last_accept,
                "first_output_cycle": first_output,
                "last_output_cycle": last_output,
                "latency_cycles": OUTPUT_LATENCY_CYCLES,
                "output_interval_cycles": 1,
            }
        )
        for element, value in enumerate(row["logits"]):
            accept_cycle = first_accept + element
            output_cycle = first_output + element
            if accept_cycle in write_requests or output_cycle in read_requests:
                raise ValueError("fixed schedule has a duplicate port request")
            write_requests[accept_cycle] = (row["row_index"], element, value)
            read_requests[output_cycle] = (row["row_index"], element, value)
        input_offset += row["row_length"]

    if input_offset != 960:
        raise ValueError("fixed schedule must contain 960 logits")
    free_addresses = set(range(MEMORY_ENTRIES))
    memory = [None] * MEMORY_ENTRIES
    last_write_cycle = [None] * MEMORY_ENTRIES
    last_read_cycle = [None] * MEMORY_ENTRIES
    row_write_addresses = [[] for _ in normalized_rows]
    write_records = []
    read_records = []
    reuse_checks = []
    same_address_collisions = []
    unread_overwrite_collisions = []
    live_entries = 0
    peak_live_entries = 0
    same_bank_dual_port_cycles = 0
    final_cycle = max(read_requests)

    for cycle in range(final_cycle + 1):
        write = write_requests.get(cycle)
        read = read_requests.get(cycle)
        write_pointer = None
        read_pointer = None
        if write is not None:
            if not free_addresses:
                raise AssertionError("full-logit memory exhausted")
            write_pointer = min(free_addresses)
            free_addresses.remove(write_pointer)
            if memory[write_pointer] is not None:
                unread_overwrite_collisions.append(
                    {"cycle": cycle, "pointer": write_pointer}
                )
            if last_write_cycle[write_pointer] is not None:
                reuse_checks.append(
                    {
                        "pointer": write_pointer,
                        "bank_id": write_pointer // BANK_ENTRIES,
                        "previous_write_cycle": last_write_cycle[write_pointer],
                        "previous_read_cycle": last_read_cycle[write_pointer],
                        "reuse_write_cycle": cycle,
                        "read_before_overwrite": (
                            last_read_cycle[write_pointer] is not None
                            and last_read_cycle[write_pointer] < cycle
                        ),
                    }
                )
            row_index, element, value = write
            memory[write_pointer] = value
            last_write_cycle[write_pointer] = cycle
            row_write_addresses[row_index].append(write_pointer)
            live_entries += 1
            peak_live_entries = max(peak_live_entries, live_entries)
            write_records.append(
                {
                    "cycle": cycle,
                    "row_index": row_index,
                    "element": element,
                    "pointer": write_pointer,
                    "bank_id": write_pointer // BANK_ENTRIES,
                    "bank_pointer": write_pointer % BANK_ENTRIES,
                    "value": value,
                }
            )

        if read is not None:
            row_index, element, value = read
            read_pointer = row_write_addresses[row_index][element]
            if memory[read_pointer] != value:
                raise AssertionError("output pass did not read the exact stored logit")
            if last_write_cycle[read_pointer] is None or last_write_cycle[read_pointer] >= cycle:
                raise AssertionError("output pass read before the logit write completed")
            read_records.append(
                {
                    "cycle": cycle,
                    "row_index": row_index,
                    "element": element,
                    "pointer": read_pointer,
                    "bank_id": read_pointer // BANK_ENTRIES,
                    "bank_pointer": read_pointer % BANK_ENTRIES,
                    "write_cycle": last_write_cycle[read_pointer],
                    "value": value,
                }
            )
            last_read_cycle[read_pointer] = cycle
            memory[read_pointer] = None
            free_addresses.add(read_pointer)
            live_entries -= 1

        if write_pointer is not None and read_pointer is not None:
            if write_pointer // BANK_ENTRIES == read_pointer // BANK_ENTRIES:
                same_bank_dual_port_cycles += 1
            if write_pointer == read_pointer:
                same_address_collisions.append(
                    {
                        "cycle": cycle,
                        "write_pointer": write_pointer,
                        "read_pointer": read_pointer,
                    }
                )

    if live_entries != 0 or free_addresses != set(range(MEMORY_ENTRIES)):
        raise AssertionError("fixed schedule did not drain the full-logit memory")
    if len(write_records) != 960 or len(read_records) != 960:
        raise AssertionError("fixed schedule must write and read 960 logits")

    for row in row_metadata:
        addresses = row_write_addresses[row["row_index"]]
        row["write_pointers"] = addresses
        row["read_pointers"] = list(addresses)
        row["write_bank_ids"] = [pointer // BANK_ENTRIES for pointer in addresses]
        row["read_bank_ids"] = [pointer // BANK_ENTRIES for pointer in addresses]
        row["write_bank_pointers"] = [pointer % BANK_ENTRIES for pointer in addresses]
        row["read_bank_pointers"] = [pointer % BANK_ENTRIES for pointer in addresses]

    overlapping_output_pairs = []
    for left_index, left in enumerate(row_metadata):
        for right in row_metadata[left_index + 1:]:
            if max(left["first_output_cycle"], right["first_output_cycle"]) <= min(
                left["last_output_cycle"], right["last_output_cycle"]
            ):
                overlapping_output_pairs.append([left["row_index"], right["row_index"]])

    checks = {
        "exact_memory_shape_512x16": MEMORY_ENTRIES == 512 and MEMORY_WIDTH_BITS == 16,
        "exact_two_256_entry_banks": BANK_COUNT == 2 and BANK_ENTRIES == 256,
        "contiguous_inputs_across_row_boundaries": [
            record["cycle"] for record in write_records
        ] == list(range(960)),
        "first_output_is_last_accept_plus_two": all(
            row["first_output_cycle"] == row["last_accept_cycle"] + 2
            for row in row_metadata
        ),
        "per_row_output_ii_one": all(
            row["last_output_cycle"] - row["first_output_cycle"] + 1
            == row["row_length"]
            for row in row_metadata
        ),
        "no_output_overlap": not overlapping_output_pairs,
        "no_same_address_collision": not same_address_collisions,
        "no_unread_overwrite": not unread_overwrite_collisions,
        "all_reused_addresses_read_before_overwrite": all(
            check["read_before_overwrite"] for check in reuse_checks
        ),
        "all_outputs_read_exact_stored_logits": len(read_records) == 960,
        "memory_within_512_entries": peak_live_entries <= MEMORY_ENTRIES,
        "memory_fully_drained": live_entries == 0,
    }
    status = "pass" if all(checks.values()) else "fail"
    return {
        "schema_version": 1,
        "status": status,
        "stage": "model_schedule",
        "scope": "fixed six-row v2 corpus only; arbitrary-length safety is not claimed",
        "memory": {
            "shape": [MEMORY_ENTRIES, MEMORY_WIDTH_BITS],
            "entries": MEMORY_ENTRIES,
            "width_bits": MEMORY_WIDTH_BITS,
            "bank_count": BANK_COUNT,
            "bank_entries": BANK_ENTRIES,
            "bank_ids": [0, 1],
        },
        "ports": {"write_ports": 1, "read_ports": 1},
        "input": {
            "logits": 960,
            "row_lengths": list(ROW_LENGTH_SEQUENCE),
            "regimes": list(REGIME_SEQUENCE),
            "seeds": list(SEED_SEQUENCE),
            "first_accept_cycle": 0,
            "last_accept_cycle": 959,
            "input_interval_cycles": 1,
        },
        "rows": row_metadata,
        "writes": write_records,
        "reads": read_records,
        "checks": checks,
        "collision_verdicts": {
            "overlapping_output_pairs": overlapping_output_pairs,
            "same_address_collisions": same_address_collisions,
            "unread_overwrite_collisions": unread_overwrite_collisions,
            "same_bank_different_address_dual_port_cycles": same_bank_dual_port_cycles,
        },
        "bank_reuse": {
            "reused_address_count": len(reuse_checks),
            "bank_0_reuse_count": sum(
                check["bank_id"] == 0 for check in reuse_checks
            ),
            "bank_1_reuse_count": sum(
                check["bank_id"] == 1 for check in reuse_checks
            ),
            "checks": reuse_checks,
        },
        "capacity": {
            "peak_live_entries_during_cycle": peak_live_entries,
            "final_live_entries": live_entries,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule-output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.profiles import streaming_softmax as behavioral

    result = build_schedule(behavioral.generate_vectors())
    result["evidence"] = {
        "model_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "behavioral_contract_sha256": hashlib.sha256(
            behavioral.PROFILE_PATH.read_bytes()
        ).hexdigest(),
    }
    args.schedule_output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"schedule {result['status']} rows={len(result['rows'])} "
        f"logits={result['input']['logits']} "
        f"peak_live={result['capacity']['peak_live_entries_during_cycle']} "
        f"reused={result['bank_reuse']['reused_address_count']} "
        f"same_address_collisions={len(result['collision_verdicts']['same_address_collisions'])}"
    )
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
