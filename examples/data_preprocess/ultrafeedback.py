"""
Preprocess UltraFeedback to verl GRPO-compatible parquet format.

The generated dataset is intended for GRPO/PPO runs that use a reward model
(`reward.reward_model.enable=True`), similar to the full_hh_rlhf recipe.
"""

import argparse
import math
import os
import shutil
from typing import Any

from datasets import Dataset, load_dataset

try:
    from verl.utils.fs import copy, makedirs
except ModuleNotFoundError:
    # Allow running this script directly from repo root without installing verl.
    def makedirs(path: str) -> None:
        os.makedirs(path, exist_ok=True)

    def copy(src: str, dst: str) -> None:
        shutil.copytree(src, dst, dirs_exist_ok=True)


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


def _pick_best_completion(completions: list[dict[str, Any]]) -> tuple[str, float, str]:
    best_response = ""
    best_score = float("-inf")
    best_model = ""

    for completion in completions or []:
        score = _safe_float(completion.get("overall_score"))
        response = completion.get("response", "") or ""
        model_name = completion.get("model", "") or ""
        if score > best_score:
            best_score = score
            best_response = response
            best_model = model_name

    # Fallback to the first completion if no valid numeric score is found.
    if best_score == float("-inf") and completions:
        first = completions[0]
        best_response = first.get("response", "") or ""
        best_model = first.get("model", "") or ""

    return best_response, best_score, best_model


def build_rl_rows(
    hf_dataset_name: str,
    split: str = "train",
    streaming: bool = True,
    val_ratio: float = 0.02,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dataset = load_dataset(hf_dataset_name, split=split, streaming=streaming)
    val_every = max(2, int(round(1.0 / val_ratio)))

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for idx, example in enumerate(dataset):
        instruction = (example.get("instruction") or "").strip()
        if not instruction:
            continue

        completions = example.get("completions") or []
        best_response, best_score, best_model = _pick_best_completion(completions)

        row = {
            "data_source": hf_dataset_name,
            "prompt": [{"role": "user", "content": instruction}],
            "ability": "alignment",
            # GRPO + reward model path only uses style=model and does not depend on ground_truth.
            "reward_model": {"style": "model", "ground_truth": best_response},
            "extra_info": {
                "split": split,
                "index": idx,
                "source": example.get("source", ""),
                "num_models": len(example.get("models") or []),
                "num_completions": len(completions),
                "best_model": best_model,
                "best_overall_score": None if math.isinf(best_score) else best_score,
            },
        }

        if idx % val_every == 0:
            val_rows.append(row)
        else:
            train_rows.append(row)

    return train_rows, val_rows


def save_parquets(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    local_save_dir: str,
    hdfs_dir: str | None = None,
) -> None:
    local_save_dir = os.path.expanduser(local_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)

    train_path = os.path.join(local_save_dir, "train.parquet")
    val_path = os.path.join(local_save_dir, "val.parquet")

    Dataset.from_list(train_rows).to_parquet(train_path)
    Dataset.from_list(val_rows).to_parquet(val_path)

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_save_dir, dst=hdfs_dir)

    print(f"Saved train: {train_path} ({len(train_rows)} rows)")
    print(f"Saved val:   {val_path} ({len(val_rows)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_dataset_name", type=str, default="openbmb/UltraFeedback")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--streaming", action="store_true", default=True)
    parser.add_argument("--no_streaming", action="store_false", dest="streaming")
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--hdfs_dir", type=str, default=None)
    parser.add_argument(
        "--local_save_dir",
        type=str,
        default="data/ultrafeedback/rl",
        help="Directory that stores train.parquet and val.parquet.",
    )

    args = parser.parse_args()
    train_rows, val_rows = build_rl_rows(
        hf_dataset_name=args.hf_dataset_name,
        split=args.split,
        streaming=args.streaming,
        val_ratio=args.val_ratio,
    )
    save_parquets(
        train_rows=train_rows,
        val_rows=val_rows,
        local_save_dir=args.local_save_dir,
        hdfs_dir=args.hdfs_dir,
    )
