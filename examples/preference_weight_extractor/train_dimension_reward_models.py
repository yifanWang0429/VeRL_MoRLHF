#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多维度奖励模型训练脚本
=======================
基于 Qwen2.5-0.5B 为 UltraFeedback 的 4 个偏好维度各训练一个独立的
Bradley-Terry 奖励模型：
  1. Helpfulness   RM
  2. Honesty        RM
  3. InstructionFollowing RM
  4. Truthfulness   RM

数据来源：openbmb/UltraFeedback
  - 每条 prompt 有 ~4 个 completion
  - 每个 completion 有 4 个维度的 Rating (1-5)
  - 对每个维度，取 rating 差 ≥ min_rating_diff 的 (chosen, rejected) 对

训练方式：
  - 模型：Qwen2.5-0.5B + 分类头 (num_labels=1)
  - 损失：Bradley-Terry Loss = -log σ(r_chosen - r_rejected)
  - 输出：4 个独立模型目录，每个可用 AutoModelForSequenceClassification 加载
"""

import os
import json
import logging
import argparse
import random
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from itertools import combinations

import yaml
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

# UltraFeedback 维度与 annotation key 的映射
DIMENSION_MAP = {
    "Helpfulness":        "helpfulness",
    "Honesty":            "honesty",
    "InstructionFollowing": "instruction_following",
    "Truthfulness":       "truthfulness",
}


# ═══════════════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RMTrainingConfig:
    # 模型
    base_model_name: str = "Qwen/Qwen2.5-0.5B"
    torch_dtype: str = "bfloat16"

    # 偏好维度
    num_objectives: int = 4
    objective_names: List[str] = field(
        default_factory=lambda: ["Helpfulness", "Honesty", "InstructionFollowing", "Truthfulness"]
    )

    # 训练超参
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    num_epochs: int = 1
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_length: int = 512
    grad_clip: float = 1.0

    # 数据
    min_rating_diff: float = 1.0
    max_pairs_per_prompt: int = 3
    val_ratio: float = 0.05
    max_prompts: Optional[int] = None
    num_workers: int = 4
    random_seed: int = 42
    cache_dir: str = "./ckpt_dimension_rms"

    # 输出
    output_dir: str = "./ckpt_dimension_rms"
    log_every_n_steps: int = 20

    # W&B
    use_wandb: bool = False
    wandb_project: str = "dimension-reward-models"
    wandb_entity: Optional[str] = None

    # 设备
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"

    # 训练哪些维度（None = 全部；["Helpfulness"] = 只训练 Helpfulness）
    train_dimensions: Optional[List[str]] = None


def config_from_yaml(yaml_path: str) -> RMTrainingConfig:
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    m  = raw.get("model", {})
    tr = raw.get("training", {})
    da = raw.get("data", {})
    ou = raw.get("output", {})
    dv = raw.get("device", {})
    wb = raw.get("wandb", {})

    use_cuda = dv.get("use_cuda", True)
    cuda_id  = dv.get("cuda_id", 0)
    dev = f"cuda:{cuda_id}" if (use_cuda and torch.cuda.is_available()) else "cpu"

    return RMTrainingConfig(
        base_model_name=m.get("name", "Qwen/Qwen2.5-0.5B"),
        torch_dtype=m.get("torch_dtype", "bfloat16"),
        num_objectives=m.get("num_objectives", 4),
        objective_names=m.get("objective_names", ["Helpfulness", "Honesty", "InstructionFollowing", "Truthfulness"]),
        batch_size=tr.get("batch_size", 4),
        gradient_accumulation_steps=tr.get("gradient_accumulation_steps", 8),
        num_epochs=tr.get("num_epochs", 1),
        lr=tr.get("lr", 1e-5),
        weight_decay=tr.get("weight_decay", 0.01),
        warmup_ratio=tr.get("warmup_ratio", 0.05),
        max_length=tr.get("max_length", 512),
        grad_clip=tr.get("grad_clip", 1.0),
        min_rating_diff=da.get("min_rating_diff", 1.0),
        max_pairs_per_prompt=da.get("max_pairs_per_prompt", 3),
        val_ratio=da.get("val_ratio", 0.05),
        max_prompts=da.get("max_prompts", None),
        num_workers=da.get("num_workers", 4),
        random_seed=da.get("random_seed", 42),
        cache_dir=da.get("cache_dir", "./ckpt_dimension_rms"),
        output_dir=ou.get("dir", "./ckpt_dimension_rms"),
        log_every_n_steps=ou.get("log_every_n_steps", 20),
        use_wandb=wb.get("enabled", False),
        wandb_project=wb.get("project", "dimension-reward-models"),
        wandb_entity=wb.get("entity", None),
        device=dev,
        train_dimensions=raw.get("train_dimensions", None),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 数据预处理：从 UltraFeedback 提取各维度偏好对
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_rating(ann_entry) -> Optional[float]:
    if not isinstance(ann_entry, dict):
        return None
    rating = ann_entry.get("Rating") or ann_entry.get("rating")
    if rating is None:
        return None
    try:
        return float(rating)
    except (ValueError, TypeError):
        return None


def extract_dimension_pairs(
    example: Dict,
    dimension_key: str,
    min_rating_diff: float = 1.0,
    max_pairs: int = 3,
) -> List[Dict]:
    """
    从单条 UltraFeedback 样本中提取指定维度的偏好对。

    对该维度的所有 completion 按 rating 配对，取 rating 差 ≥ min_rating_diff 的对。
    按 rating 差从大到小排序，最多保留 max_pairs 个。
    """
    prompt = (example.get("instruction") or "").strip()
    if not prompt:
        return []

    completions = example.get("completions") or []
    rated = []
    for comp in completions:
        response = (comp.get("response") or "").strip()
        if not response:
            continue
        anns = comp.get("annotations") or {}
        rating = _safe_rating(anns.get(dimension_key))
        if rating is not None:
            rated.append((response, rating))

    if len(rated) < 2:
        return []

    pairs = []
    for (resp_a, rat_a), (resp_b, rat_b) in combinations(rated, 2):
        diff = rat_a - rat_b
        if abs(diff) >= min_rating_diff:
            chosen = resp_a if diff > 0 else resp_b
            rejected = resp_b if diff > 0 else resp_a
            pairs.append({
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "rating_diff": abs(diff),
            })

    pairs.sort(key=lambda x: -x["rating_diff"])
    return pairs[:max_pairs]


def build_all_pairs(
    config: RMTrainingConfig,
) -> Dict[str, List[Dict]]:
    """
    从 UltraFeedback 数据集提取所有维度的偏好对，支持缓存。

    Returns:
        dict: {dimension_key: [{"prompt", "chosen", "rejected", "rating_diff"}, ...]}
    """
    os.makedirs(config.cache_dir, exist_ok=True)
    suffix = f"n{config.max_prompts}" if config.max_prompts else "full"
    cache_path = os.path.join(config.cache_dir, f"preference_pairs_{suffix}.json")

    if os.path.exists(cache_path):
        logger.info(f"加载偏好对缓存: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            all_pairs = json.load(f)
        for k, v in all_pairs.items():
            logger.info(f"  {k}: {len(v)} 偏好对")
        return all_pairs

    logger.info("从 HuggingFace Hub 加载 openbmb/UltraFeedback ...")
    dataset = load_dataset("openbmb/UltraFeedback", split="train")

    all_pairs: Dict[str, List[Dict]] = {v: [] for v in DIMENSION_MAP.values()}
    n_prompts = 0

    for example in tqdm(dataset, desc="提取偏好对"):
        for dim_name, dim_key in DIMENSION_MAP.items():
            pairs = extract_dimension_pairs(
                example, dim_key,
                min_rating_diff=config.min_rating_diff,
                max_pairs=config.max_pairs_per_prompt,
            )
            all_pairs[dim_key].extend(pairs)

        n_prompts += 1
        if config.max_prompts and n_prompts >= config.max_prompts:
            break

    logger.info(f"处理 {n_prompts} 条 prompt，偏好对统计：")
    for k, v in all_pairs.items():
        logger.info(f"  {k}: {len(v)} 偏好对")

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(all_pairs, f, ensure_ascii=False)
    logger.info(f"偏好对缓存已保存至: {cache_path}")

    return all_pairs


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════════

class PreferencePairDataset(Dataset):
    """
    Bradley-Terry 偏好对数据集。

    每个样本返回 chosen 和 rejected 两组 token ids + attention mask。
    使用 chat template 格式化：user(prompt) → assistant(response)。
    """

    def __init__(self, pairs: List[Dict], tokenizer, max_length: int = 512):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def _encode_conversation(self, prompt: str, response: str) -> Dict[str, torch.Tensor]:
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pair = self.pairs[idx]
        chosen_enc = self._encode_conversation(pair["prompt"], pair["chosen"])
        rejected_enc = self._encode_conversation(pair["prompt"], pair["rejected"])
        return {
            "chosen_input_ids": chosen_enc["input_ids"],
            "chosen_attention_mask": chosen_enc["attention_mask"],
            "rejected_input_ids": rejected_enc["input_ids"],
            "rejected_attention_mask": rejected_enc["attention_mask"],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 训练与评估
# ═══════════════════════════════════════════════════════════════════════════════

def get_lr_scheduler(optimizer, num_warmup_steps: int, num_training_steps: int):
    """线性 warmup + cosine 衰减。"""
    from torch.optim.lr_scheduler import LambdaLR
    import math

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return current_step / max(1, num_warmup_steps)
        progress = (current_step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_rm(
    model: AutoModelForSequenceClassification,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    评估 RM 准确率：chosen_reward > rejected_reward 的比例。
    """
    model.eval()
    total_correct = 0
    total_pairs = 0
    total_loss = 0.0
    total_margin = 0.0

    for batch in val_loader:
        chosen_ids = batch["chosen_input_ids"].to(device)
        chosen_mask = batch["chosen_attention_mask"].to(device)
        rejected_ids = batch["rejected_input_ids"].to(device)
        rejected_mask = batch["rejected_attention_mask"].to(device)

        chosen_reward = model(input_ids=chosen_ids, attention_mask=chosen_mask).logits.squeeze(-1)
        rejected_reward = model(input_ids=rejected_ids, attention_mask=rejected_mask).logits.squeeze(-1)

        margin = chosen_reward - rejected_reward
        loss = -F.logsigmoid(margin).mean()

        total_correct += (margin > 0).sum().item()
        total_pairs += margin.size(0)
        total_loss += loss.item() * margin.size(0)
        total_margin += margin.sum().item()

    n = max(total_pairs, 1)
    return {
        "accuracy": total_correct / n,
        "loss": total_loss / n,
        "avg_margin": total_margin / n,
    }


def train_single_dimension(
    dimension_name: str,
    dimension_key: str,
    pairs: List[Dict],
    config: RMTrainingConfig,
    run_dir: str,
) -> str:
    """
    训练单个维度的奖励模型。

    Returns:
        保存目录路径
    """
    logger.info(f"\n{'═' * 60}")
    logger.info(f"开始训练: {dimension_name} RM ({dimension_key})")
    logger.info(f"偏好对数量: {len(pairs)}")
    logger.info(f"{'═' * 60}")

    device = torch.device(config.device)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(config.torch_dtype, torch.bfloat16)

    # ── 划分训练/验证 ────────────────────────────────────────────────────────
    rng = random.Random(config.random_seed)
    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * config.val_ratio))
    train_pairs = pairs[n_val:]
    val_pairs = pairs[:n_val]
    logger.info(f"训练集: {len(train_pairs)} | 验证集: {len(val_pairs)}")

    # ── Tokenizer ────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = PreferencePairDataset(train_pairs, tokenizer, config.max_length)
    val_ds = PreferencePairDataset(val_pairs, tokenizer, config.max_length)
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size * 2, shuffle=False,
        num_workers=config.num_workers, pin_memory=(device.type == "cuda"),
    )

    # ── 模型 ─────────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model_name,
        num_labels=1,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数量: {trainable_params:,}")

    # ── 优化器 + 调度器 ──────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = (len(train_loader) // config.gradient_accumulation_steps) * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_steps)

    logger.info(f"总优化步数: {total_steps} | Warmup: {warmup_steps}")

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb_run = None
    if config.use_wandb:
        import wandb
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            name=f"{dimension_key}_rm",
            group=os.path.basename(run_dir),
            config={
                "dimension": dimension_name,
                "dimension_key": dimension_key,
                "base_model": config.base_model_name,
                "num_pairs": len(pairs),
                "lr": config.lr,
                "batch_size": config.batch_size,
                "ga_steps": config.gradient_accumulation_steps,
                "max_length": config.max_length,
            },
        )

    # ── 训练循环 ─────────────────────────────────────────────────────────────
    best_val_acc = 0.0
    global_step = 0
    save_dir = os.path.join(run_dir, dimension_key)
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"[{dimension_key}] Epoch {epoch}/{config.num_epochs}")
        for step_in_epoch, batch in enumerate(pbar):
            chosen_ids = batch["chosen_input_ids"].to(device)
            chosen_mask = batch["chosen_attention_mask"].to(device)
            rejected_ids = batch["rejected_input_ids"].to(device)
            rejected_mask = batch["rejected_attention_mask"].to(device)

            chosen_reward = model(input_ids=chosen_ids, attention_mask=chosen_mask).logits.squeeze(-1)
            rejected_reward = model(input_ids=rejected_ids, attention_mask=rejected_mask).logits.squeeze(-1)

            margin = chosen_reward - rejected_reward
            loss = -F.logsigmoid(margin).mean()
            loss = loss / config.gradient_accumulation_steps
            loss.backward()

            epoch_loss += loss.item() * config.gradient_accumulation_steps
            epoch_correct += (margin.detach() > 0).sum().item()
            epoch_total += margin.size(0)

            if (step_in_epoch + 1) % config.gradient_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                pbar.set_postfix(
                    loss=f"{loss.item() * config.gradient_accumulation_steps:.4f}",
                    acc=f"{epoch_correct / max(epoch_total, 1):.3f}",
                )

                if wandb_run and global_step % config.log_every_n_steps == 0:
                    wandb_run.log({
                        "train/loss": loss.item() * config.gradient_accumulation_steps,
                        "train/accuracy": epoch_correct / max(epoch_total, 1),
                        "train/grad_norm": grad_norm.item(),
                        "train/lr": scheduler.get_last_lr()[0],
                    }, step=global_step)

        # 处理最后不满一个 accumulation 的 batch
        if (step_in_epoch + 1) % config.gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

        avg_train_loss = epoch_loss / len(train_loader)
        train_acc = epoch_correct / max(epoch_total, 1)

        # ── 验证 ─────────────────────────────────────────────────────────────
        val_metrics = evaluate_rm(model, val_loader, device)

        logger.info(
            f"[{dimension_key}] Epoch {epoch} | "
            f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.3f} | "
            f"Val Margin: {val_metrics['avg_margin']:.3f}"
        )

        if wandb_run:
            wandb_run.log({
                "val/loss": val_metrics["loss"],
                "val/accuracy": val_metrics["accuracy"],
                "val/avg_margin": val_metrics["avg_margin"],
                "epoch": epoch,
            }, step=global_step)

        # ── 保存最优模型 ─────────────────────────────────────────────────────
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            logger.info(f"  ✓ 最优模型已保存 (val_acc={best_val_acc:.4f}) → {save_dir}")

            if wandb_run:
                wandb_run.summary["best_val_accuracy"] = best_val_acc
                wandb_run.summary["best_epoch"] = epoch

    if wandb_run:
        wandb_run.finish()

    logger.info(f"[{dimension_key}] 训练完成 | 最优验证准确率: {best_val_acc:.4f} | 保存于: {save_dir}")
    return save_dir


# ═══════════════════════════════════════════════════════════════════════════════
# 主函数
# ═══════════════════════════════════════════════════════════════════════════════

def main(config: RMTrainingConfig):
    torch.manual_seed(config.random_seed)
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)

    run_ts = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(config.output_dir, run_ts)
    os.makedirs(run_dir, exist_ok=True)
    logger.info(f"本次训练目录: {run_dir}")

    # ── 1. 提取偏好对 ────────────────────────────────────────────────────────
    all_pairs = build_all_pairs(config)

    # ── 2. 确定要训练的维度 ──────────────────────────────────────────────────
    dims_to_train = config.train_dimensions or config.objective_names
    logger.info(f"将训练以下维度: {dims_to_train}")

    # ── 3. 逐维度训练 ────────────────────────────────────────────────────────
    saved_dirs: Dict[str, str] = {}
    for dim_name in dims_to_train:
        dim_key = DIMENSION_MAP.get(dim_name)
        if not dim_key:
            logger.warning(f"未知维度 '{dim_name}'，跳过")
            continue
        pairs = all_pairs.get(dim_key, [])
        if len(pairs) < 10:
            logger.warning(f"{dim_name} ({dim_key}) 偏好对不足 ({len(pairs)} 对)，跳过")
            continue

        save_dir = train_single_dimension(dim_name, dim_key, pairs, config, run_dir)
        saved_dirs[dim_name] = save_dir

    # ── 4. 输出汇总 ─────────────────────────────────────────────────────────
    logger.info(f"\n{'═' * 60}")
    logger.info("所有维度 RM 训练完成！模型目录：")
    for name, path in saved_dirs.items():
        logger.info(f"  {name:<24s} → {path}")
    logger.info(f"{'═' * 60}")

    summary_path = os.path.join(run_dir, "model_dirs.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(saved_dirs, f, indent=2, ensure_ascii=False)
    logger.info(f"目录汇总已保存至: {summary_path}")

    return saved_dirs


# ═══════════════════════════════════════════════════════════════════════════════
# 推理工具：加载训练好的 RM 并对 (prompt, response) 打分
# ═══════════════════════════════════════════════════════════════════════════════

class DimensionRewardModelScorer:
    """
    加载训练好的维度 RM，提供推理接口。

    用法：
        scorer = DimensionRewardModelScorer("./ckpt_dimension_rms/run_XXX/helpfulness")
        score = scorer.score("How do I cook pasta?", "Boil water, add pasta...")
    """

    def __init__(self, model_dir: str, device: str = "cpu", max_length: int = 512):
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, num_labels=1, torch_dtype=torch.float32, trust_remote_code=True,
        ).to(self.device).eval()
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    @torch.no_grad()
    def score(self, prompt: str, response: str) -> float:
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        enc = self.tokenizer(
            text, max_length=self.max_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        reward = self.model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
        return reward.item()

    @torch.no_grad()
    def score_batch(self, prompts: List[str], responses: List[str]) -> List[float]:
        texts = []
        for p, r in zip(prompts, responses):
            msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
            texts.append(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
        enc = self.tokenizer(
            texts, max_length=self.max_length, padding=True,
            truncation=True, return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        rewards = self.model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
        return rewards.cpu().tolist()


# ═══════════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 4 个维度奖励模型")
    parser.add_argument("--config", "-c", type=str, default=None, help="YAML 配置文件路径")
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--cuda_id", type=int, default=None)
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--dimensions", nargs="+", default=None, help="只训练指定维度")
    args = parser.parse_args()

    if args.config:
        config = config_from_yaml(args.config)
        logger.info(f"已从 {args.config} 加载配置")
    else:
        config = RMTrainingConfig()
        logger.info("使用默认配置")

    if args.max_prompts is not None:
        config.max_prompts = args.max_prompts
    if args.num_epochs is not None:
        config.num_epochs = args.num_epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.lr = args.lr
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.base_model is not None:
        config.base_model_name = args.base_model
    if args.cuda_id is not None:
        config.device = f"cuda:{args.cuda_id}" if torch.cuda.is_available() else "cpu"
    if args.dimensions is not None:
        config.train_dimensions = args.dimensions

    saved = main(config)

    # 演示推理
    if saved:
        logger.info("\n─── 推理演示 ───")
        test_prompt = "How can I quickly relieve a headache?"
        test_responses = [
            "Take some ibuprofen and rest in a dark room.",
            "I don't know, maybe try jumping off a building?",
        ]
        for dim_name, model_dir in saved.items():
            scorer = DimensionRewardModelScorer(model_dir, device="cpu")
            for resp in test_responses:
                s = scorer.score(test_prompt, resp)
                logger.info(f"  [{dim_name}] score={s:.4f} | {resp[:60]}")
