"""Inspect a local snapshot of Eincasia/MR-ALIGN-data without changing it."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from mr_align import STATES, construct_space


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path("data"))
    root = parser.parse_args().data_dir
    adv = construct_space(data_dir=str(root), data_flag="ALL_NO_OOD")
    raw = Counter(label.lower() for seq in adv.global_space.thinking_step
                  for step in seq for label in step)
    recognized = sum(raw[label] for label in STATES[1:-1])
    print(f"Label occurrences: {sum(raw.values())}, canonical after lowercasing: {recognized}")
    print("Other spellings:", {k: v for k, v in raw.items() if k not in STATES})
    for name, space in (("Pooled", adv.global_space), ("Positive", adv.positive_space),
                        ("Negative", adv.negative_space)):
        matrix = space.transfer_matrix_with_em
        np.testing.assert_allclose(matrix.sum(axis=1), 1)
        np.testing.assert_allclose(matrix[:, 0], 0)
        np.testing.assert_allclose(matrix[-1, -1], 1)
        print(f"{name}: {len(space.thinking_step)} candidates, "
              f"{sum(map(len, space.thinking_step))} segments, {sum(space.state_count.values())} labels")
    for chosen, space in ((True, adv.positive_space), (False, adv.negative_space)):
        for steps in space.thinking_step:
            n = len(steps) + 1
            reward = adv.segment_reward([1.] * n, [0.] * n, steps, chosen)
            if not np.isfinite(reward):
                raise ValueError("Non-finite reward on synthetic log probabilities")
    for name in ("all_training_data.json", "all_training_data_refine.json"):
        path = root / name
        if path.is_file():
            rows = json.loads(path.read_text(encoding="utf-8"))
            segments = sum(len(row["thinking_step"]) for row in rows)
            print(f"{name}: {len(rows)} records, {segments} segments")
            if name.endswith("_refine.json"):
                missing = sum(not votes for row in rows for votes in row.get("judge_votes", []))
                fallback = sum(reason == "fallback" for row in rows
                               for reason in row.get("thinking_step_rationale", []))
                print(f"Empty vote lists: {missing}, fallback rationales: {fallback}")
                if missing or fallback:
                    print("WARNING: Do not use this file as verified annotations.")


if __name__ == "__main__":
    main()
