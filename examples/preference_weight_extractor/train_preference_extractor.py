#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多目标偏好权重提取器
===================
基于 xlm-roberta-base，使用 UltraFeedback 数据集训练。
输入：任意语言的 Prompt 文本
输出：长度为 K=4 的权重向量，分别代表 [Helpful, Harmless, Honest, Humor]
      权重之和严格等于 1（通过 log_softmax + exp 保证）

Expert Constraints 对应关系：
  #1  KLDivLoss(reduction='batchmean') + log_softmax 输出
  #2  分层学习率：Encoder 1e-5 / MLP 1e-4
  #3  MLP 隐藏层使用 GELU 激活
"""

import os
import sys
import json
import logging
import argparse
from datetime import datetime
from typing import Optional, List, Dict
from dataclasses import dataclass, field

import yaml
import wandb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from tqdm import tqdm

# ─── 日志 ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── 全局超参配置 ─────────────────────────────────────────────────────────────
@dataclass
class TrainingConfig:
    # 模型
    model_name: str = "xlm-roberta-base"
    num_objectives: int = 4
    objective_names: List[str] = field(
        # 与 UltraFeedback annotations 字段一一对应，顺序必须与 _ANN_KEYS 保持一致
        default_factory=lambda: ["Helpfulness", "Honesty", "InstructionFollowing", "Truthfulness"]
    )

    # 训练超参
    batch_size: int = 16
    num_epochs: int = 5
    max_length: int = 256

    # ── Expert Constraint #2：分层学习率 ──────────────────────────────────
    # 预训练 Encoder 使用极小 LR，防止灾难性遗忘（Catastrophic Forgetting）
    # 随机初始化的 MLP 头使用较大 LR，快速收敛
    encoder_lr: float = 1e-5
    mlp_lr: float = 1e-4
    weight_decay: float = 1e-2

    # 数据
    val_ratio: float = 0.1
    num_workers: int = 4
    max_samples: Optional[int] = None  # None = 使用全量数据
    random_seed: int = 42

    # 保存路径
    output_dir: str = "./preference_extractor_ckpt"
    encoder_save_name: str = "encoder.pt"
    mlp_save_name: str = "mlp.pt"

    # 其他
    log_every_n_steps: int = 10          # 每隔 N 步打印训练 loss
    grad_clip:         float = 1.0       # 梯度裁剪范数

    # W&B
    use_wandb:     bool            = False
    wandb_project: str             = "preference-weight-extractor"
    wandb_run_name: Optional[str]  = None   # None = wandb 自动生成
    wandb_entity:   Optional[str]  = None   # None = 使用默认 entity

    # 设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    cuda_id: int = 0                     # 单卡模式下使用哪块 GPU
    data_parallel: bool = False          # 是否启用 DataParallel 多卡

    def __post_init__(self):
        assert len(self.objective_names) == self.num_objectives, (
            f"objective_names 长度 ({len(self.objective_names)}) "
            f"必须等于 num_objectives ({self.num_objectives})"
        )
        # 根据 cuda_id 设置具体设备
        if self.device == "cuda" and torch.cuda.is_available():
            self.device = f"cuda:{self.cuda_id}"


def config_from_yaml(yaml_path: str) -> "TrainingConfig":
    """
    从 YAML 配置文件构建 TrainingConfig。
    YAML 结构与 config.yaml 中定义的层级一致。
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    m  = raw.get("model",    {})
    tr = raw.get("training", {})
    op = raw.get("optimizer",{})
    da = raw.get("data",     {})
    ou = raw.get("output",   {})
    dv = raw.get("device",   {})

    use_cuda = dv.get("use_cuda", True)
    base_device = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"

    return TrainingConfig(
        # 模型
        model_name       = m.get("name",            "xlm-roberta-base"),
        num_objectives   = m.get("num_objectives",  4),
        objective_names  = m.get("objective_names", ["Helpfulness","Honesty","InstructionFollowing","Truthfulness"]),
        # 训练
        batch_size       = tr.get("batch_size",     16),
        num_epochs       = tr.get("num_epochs",     5),
        max_length       = tr.get("max_length",     256),
        grad_clip        = tr.get("grad_clip",      1.0),
        # 优化器
        encoder_lr       = op.get("encoder_lr",    1e-5),
        mlp_lr           = op.get("mlp_lr",        1e-4),
        weight_decay     = op.get("weight_decay",  1e-2),
        # 数据
        val_ratio        = da.get("val_ratio",     0.1),
        num_workers      = da.get("num_workers",   4),
        max_samples      = da.get("max_samples",   None),
        random_seed      = da.get("random_seed",   42),
        # 输出
        output_dir       = ou.get("dir",                  "./preference_extractor_ckpt"),
        encoder_save_name= ou.get("encoder_filename",     "encoder.pt"),
        mlp_save_name    = ou.get("mlp_filename",         "mlp.pt"),
        log_every_n_steps= ou.get("log_every_n_steps",    10),
        # W&B
        use_wandb        = raw.get("wandb", {}).get("enabled",  False),
        wandb_project    = raw.get("wandb", {}).get("project",  "preference-weight-extractor"),
        wandb_run_name   = raw.get("wandb", {}).get("run_name", None),
        wandb_entity     = raw.get("wandb", {}).get("entity",   None),
        # 设备
        device           = base_device,
        cuda_id          = dv.get("cuda_id",        0),
        data_parallel    = dv.get("data_parallel",  False),
    )


# ─── 数据预处理 ───────────────────────────────────────────────────────────────

def _safe_rating(ann_entry) -> Optional[float]:
    """
    从单个 annotation 条目中安全提取数值评分。
    UltraFeedback 的 Rating 字段为字符串，如 '1'~'5'，需转换为 float。
    兼容字段名 'Rating' 和 'rating' 两种写法。
    """
    if not isinstance(ann_entry, dict):
        return None
    rating = ann_entry.get("Rating") or ann_entry.get("rating")
    if rating is None:
        return None
    try:
        return float(rating)
    except (ValueError, TypeError):
        return None


# UltraFeedback annotations 的 4 个字段与目标维度的 1:1 对应关系
# 顺序严格对齐 objective_names: [Helpfulness, Honesty, InstructionFollowing, Truthfulness]
_ANN_KEYS = ["helpfulness", "honesty", "instruction_following", "truthfulness"]


def extract_scores_from_ultrafeedback(example: Dict) -> Optional[Dict]:
    """
    从单条 UltraFeedback 样本中提取 4 个维度的得分，归一化为概率权重向量。

    UltraFeedback annotations 字段（验证自数据集）：
      ┌──────────────────────┬─────────────────────────────────────────┐
      │ 字段名               │ 目标维度                                 │
      ├──────────────────────┼─────────────────────────────────────────┤
      │ helpfulness          │ Helpfulness         (Rating 1~5)        │
      │ honesty              │ Honesty             (Rating 1~5)        │
      │ instruction_following│ InstructionFollowing(Rating 1~5)        │
      │ truthfulness         │ Truthfulness        (Rating 1~5)        │
      └──────────────────────┴─────────────────────────────────────────┘

    每个样本有多个 completion，同一维度跨 completion 取均值，
    再做 softmax 归一化，得到和为 1 的概率分布作为训练标签。

    缺失某维度时以量表中值 3.0 填补（1~5 量表的中性值），
    确保标签不因数据缺失产生极端偏斜。

    Returns:
        {"prompt": str, "target_weights": List[float]} 或 None（样本无效时跳过）
    """
    prompt = (example.get("instruction") or "").strip()
    if not prompt:
        return None

    completions = example.get("completions") or []
    if not completions:
        return None

    # 每个维度收集所有 completion 的得分列表
    dim_scores: Dict[str, List[float]] = {k: [] for k in _ANN_KEYS}

    for comp in completions:
        anns = comp.get("annotations") or {}
        for key in _ANN_KEYS:
            score = _safe_rating(anns.get(key))
            if score is not None:
                dim_scores[key].append(score)

    # 若 4 个维度全部为空（极少数样本），跳过
    if all(len(v) == 0 for v in dim_scores.values()):
        return None

    neutral = 3.0  # 1~5 量表的中性缺省值
    means = np.array(
        [np.mean(dim_scores[k]) if dim_scores[k] else neutral for k in _ANN_KEYS],
        dtype=np.float32,
    )

    # 数值稳定 softmax：将 [1~5] 原始均值转为概率分布
    # 减去 max 防止 exp 溢出，不影响结果
    means -= means.max()
    exp_m  = np.exp(means)
    weights = (exp_m / exp_m.sum()).tolist()  # 和严格为 1

    return {"prompt": prompt, "target_weights": weights}


def _sized_cache_path(cache_dir: str, max_samples: Optional[int]) -> str:
    """
    根据请求的样本数生成唯一的缓存文件名。

    不同 max_samples 使用不同文件，避免"用 500 条的缓存冒充 10k 条"的 bug：
      max_samples=500   → ultrafeedback_cache_n500.jsonl
      max_samples=10000 → ultrafeedback_cache_n10000.jsonl
      max_samples=None  → ultrafeedback_cache_full.jsonl
    """
    suffix = f"n{max_samples}" if max_samples else "full"
    return os.path.join(cache_dir, f"ultrafeedback_cache_{suffix}.jsonl")


def load_ultrafeedback_records(
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict]:
    """
    加载并预处理 UltraFeedback 数据集，返回 (prompt, target_weights) 记录列表。

    缓存策略：每种 max_samples 值对应独立的缓存文件（文件名含样本数），
    彻底避免"小缓存被大请求误用"的问题。
    """
    cache_path = _sized_cache_path(cache_dir, max_samples) if cache_dir else None

    if cache_path and os.path.exists(cache_path):
        logger.info(f"命中缓存: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        logger.info(f"缓存样本数: {len(records)}")
        return records

    logger.info("从 HuggingFace Hub 加载 openbmb/UltraFeedback ...")
    dataset = load_dataset("openbmb/UltraFeedback", split="train")

    records: List[Dict] = []
    for example in tqdm(dataset, desc="预处理 UltraFeedback"):
        record = extract_scores_from_ultrafeedback(example)
        if record is not None:
            records.append(record)
        if max_samples and len(records) >= max_samples:
            break

    logger.info(f"有效样本数: {len(records)}")

    if cache_path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(f"数据缓存已保存至: {cache_path}")

    return records


# ─── PyTorch Dataset ──────────────────────────────────────────────────────────

class PreferenceWeightDataset(Dataset):
    """
    将 (prompt, target_weights) 记录列表包装为 PyTorch Dataset。

    __getitem__ 返回：
      input_ids      : (max_length,)       int64   — tokenized prompt
      attention_mask : (max_length,)       int64   — padding mask
      target_weights : (num_objectives,)   float32 — 标准概率分布（和为 1）
    """

    def __init__(
        self,
        tokenizer,
        records: List[Dict],
        max_length: int = 256,
    ):
        self.tokenizer  = tokenizer
        self.records    = records
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]
        enc = self.tokenizer(
            record["prompt"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),       # (L,)
            "attention_mask": enc["attention_mask"].squeeze(0),  # (L,)
            # target 为标准概率分布 p，供 KLDivLoss 作 target 使用
            "target_weights": torch.tensor(record["target_weights"], dtype=torch.float32),
        }


# ─── 模型 ─────────────────────────────────────────────────────────────────────

class PreferenceWeightExtractor(nn.Module):
    """
    多目标偏好权重提取器。

    架构：
        xlm-roberta-base (Encoder)
            └─> [CLS] hidden state  (B, 768)
                  └─> Linear(768→128) + GELU + Dropout(0.1)
                        └─> Linear(128→K)           [原始 logits]
                              └─> log_softmax(dim=-1) [对数概率输出]

    输出 log_softmax 而非 softmax 的原因（Expert Constraint #1）：
        nn.KLDivLoss 要求 input = log(q)，target = p（标准概率）
        损失公式：L = Σ p_i * (log(p_i) - log(q_i))
    """

    def __init__(self, model_name: str = "xlm-roberta-base", num_objectives: int = 4):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size  = self.encoder.config.hidden_size  # 768

        # ── Expert Constraint #3：隐藏层使用 GELU ────────────────────────────
        # GELU 梯度曲线更平滑（近似高斯 CDF），与 RoBERTa 内部激活一致，
        # 相比 ReLU 在微调阶段可提供更稳定的梯度信号。
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.GELU(),          # ← 不用 ReLU，改用 GELU
            nn.Dropout(0.1),
            nn.Linear(128, num_objectives),
            # ⚠️ 此处故意不加 Softmax/LogSoftmax！
            # LogSoftmax 在 forward() 中单独施加，保持代码意图显式可见。
        )

        self._init_mlp_weights()

    def _init_mlp_weights(self):
        """MLP 层 Xavier 均匀初始化，加速随机初始化层的早期收敛。"""
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids:      torch.Tensor,   # (B, L)
        attention_mask: torch.Tensor,   # (B, L)
    ) -> torch.Tensor:                  # (B, K)  对数概率
        """
        Returns:
            log_probs: shape (B, K)
                       log_softmax 输出，满足 sum(exp(log_probs[i])) == 1
                       作为 KLDivLoss 的 input（即 log(q)）
        """
        # 1. Encoder：取 [CLS] token 的最后一层 hidden state
        enc_out   = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_hidden = enc_out.last_hidden_state[:, 0, :]   # (B, 768)

        # 2. MLP：768 → 128 → K 的原始 logits
        logits = self.mlp(cls_hidden)                      # (B, K)

        # ── Expert Constraint #1：输出 log_softmax ───────────────────────────
        # KLDivLoss 公式：L = Σ target_i * (log(target_i) - input_i)
        #   input  = log_softmax(logits)  = log(q)   ← 模型输出
        #   target = 标准概率分布         = p         ← 标注标签
        log_probs = F.log_softmax(logits, dim=-1)          # (B, K)

        return log_probs

    @torch.no_grad()
    def get_weights(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """推理接口：返回标准概率权重（sum == 1），而非对数概率。"""
        return torch.exp(self.forward(input_ids, attention_mask))


# ─── 优化器（分层学习率） ──────────────────────────────────────────────────────

def build_optimizer(model: PreferenceWeightExtractor, config: TrainingConfig):
    """
    Expert Constraint #2：分层学习率（Differential Learning Rates）。

    核心动机：
    ┌───────────────────┬────────────────────────────────────────────────────┐
    │  参数组            │ 学习率选择理由                                      │
    ├───────────────────┼────────────────────────────────────────────────────┤
    │  Encoder（预训练）  │ 1e-5：保守微调，防止破坏预训练知识（灾难性遗忘）      │
    │  MLP（随机初始化）  │ 1e-4：积极学习，让新增层快速拟合偏好分布             │
    └───────────────────┴────────────────────────────────────────────────────┘
    若统一使用 1e-5，则 MLP 收敛极慢；
    若统一使用 1e-4，则 Encoder 被严重扰动，泛化能力下降。
    """
    param_groups = [
        {
            "params":       model.encoder.parameters(),
            "lr":           config.encoder_lr,   # 1e-5：预训练层保守微调
            "weight_decay": config.weight_decay,
        },
        {
            "params":       model.mlp.parameters(),
            "lr":           config.mlp_lr,        # 1e-4：新增层快速学习
            "weight_decay": config.weight_decay,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups)
    logger.info(
        f"AdamW 优化器已初始化 | "
        f"Encoder LR = {config.encoder_lr} | MLP LR = {config.mlp_lr}"
    )
    return optimizer


# ─── 损失函数 ─────────────────────────────────────────────────────────────────

def build_criterion() -> nn.KLDivLoss:
    """
    Expert Constraint #1：正确配置 KL 散度损失。

    必须使用 reduction='batchmean'（而非 PyTorch 默认的 'mean'）：

    ┌─────────────────┬────────────────────────────────────────────────────────┐
    │  reduction      │ 行为                                                    │
    ├─────────────────┼────────────────────────────────────────────────────────┤
    │  'mean'（默认）  │ 总和 ÷ (B × K)：梯度被维度数 K 额外缩放，量级错误       │
    │  'batchmean'    │ 总和 ÷ B：正确的统计期望估计 E[KL(p ‖ q)]              │
    └─────────────────┴────────────────────────────────────────────────────────┘

    API 约定（严格遵守，否则 NaN / 梯度方向错误）：
      criterion(input=log(q), target=p)
        input  = log_softmax 输出（模型前向的 log_probs）
        target = 标准概率分布（标注标签 target_weights，和为 1）
    """
    return nn.KLDivLoss(reduction="batchmean")  # ← 绝对不能写 'mean'！


# ─── 验证评估 ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model:           PreferenceWeightExtractor,
    val_loader:      DataLoader,
    criterion:       nn.KLDivLoss,
    device:          torch.device,
    objective_names: List[str],
) -> Dict[str, float]:
    """
    在验证集上计算：
      - KL 散度损失（主指标）
      - 整体 MAE（平均绝对误差）
      - 各维度 MAE（便于诊断哪个目标预测最差）
    """
    model.eval()
    total_kl  = 0.0
    total_mae = 0.0
    per_dim_mae = torch.zeros(len(objective_names), device=device)
    n_batches   = 0

    for batch in tqdm(val_loader, desc="Validating", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets        = batch["target_weights"].to(device)   # (B, K) 标准概率

        log_probs = model(input_ids, attention_mask)           # (B, K) 对数概率
        loss      = criterion(log_probs, targets)

        preds = torch.exp(log_probs)                           # (B, K) 转回标准概率
        mae   = (preds - targets).abs()                        # (B, K)

        total_kl    += loss.item()
        total_mae   += mae.mean().item()
        per_dim_mae += mae.mean(dim=0)
        n_batches   += 1

    metrics: Dict[str, float] = {
        "val_kl_loss": total_kl  / n_batches,
        "val_mae":     total_mae / n_batches,
    }
    for i, name in enumerate(objective_names):
        metrics[f"val_mae_{name}"] = (per_dim_mae[i] / n_batches).item()

    return metrics


# ─── 主训练函数 ───────────────────────────────────────────────────────────────

def train(config: TrainingConfig) -> PreferenceWeightExtractor:
    os.makedirs(config.output_dir, exist_ok=True)
    device = torch.device(config.device)

    # 训练开始时生成时间戳，每次运行产生独立的保存子目录
    # 格式：run_20260413_170923，方便按时间排序和追溯
    run_ts   = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir  = os.path.join(config.output_dir, run_ts)
    os.makedirs(run_dir, exist_ok=True)
    logger.info(f"训练设备: {device} | 本次运行目录: {run_dir}")

    # ── W&B 初始化 ────────────────────────────────────────────────────────────
    if config.use_wandb:
        wandb.init(
            project  = config.wandb_project,
            name     = config.wandb_run_name or run_ts,   # 未指定时用时间戳作为 run name
            entity   = config.wandb_entity,
            config   = {
                "stage":          "stage1_xlmr_mlp",
                "model_name":     config.model_name,
                "num_objectives": config.num_objectives,
                "objective_names":config.objective_names,
                "batch_size":     config.batch_size,
                "num_epochs":     config.num_epochs,
                "encoder_lr":     config.encoder_lr,
                "mlp_lr":         config.mlp_lr,
                "weight_decay":   config.weight_decay,
                "max_length":     config.max_length,
                "max_samples":    config.max_samples,
                "grad_clip":      config.grad_clip,
            },
        )
        logger.info(f"W&B run 已启动: {wandb.run.url}")

    # ── Step 1：加载与预处理数据 ──────────────────────────────────────────────
    all_records = load_ultrafeedback_records(
        max_samples=config.max_samples,
        cache_dir=config.output_dir,   # 缓存目录；文件名由函数自动按样本数生成
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    # 按比例划分训练集 / 验证集（固定种子保证可复现）
    n_val   = max(1, int(len(all_records) * config.val_ratio))
    n_train = len(all_records) - n_val
    generator = torch.Generator().manual_seed(config.random_seed)
    train_subset, val_subset = random_split(
        all_records, [n_train, n_val], generator=generator
    )

    train_ds = PreferenceWeightDataset(tokenizer, list(train_subset), config.max_length)
    val_ds   = PreferenceWeightDataset(tokenizer, list(val_subset),   config.max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size * 2,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    logger.info(f"训练集: {len(train_ds)} 条 | 验证集: {len(val_ds)} 条")

    # ── Step 2：初始化模型 ────────────────────────────────────────────────────
    model = PreferenceWeightExtractor(config.model_name, config.num_objectives).to(device)
    # DataParallel：将 batch 均分到多块 GPU，适合单机多卡场景
    if config.data_parallel and torch.cuda.device_count() > 1:
        logger.info(f"启用 DataParallel，使用 {torch.cuda.device_count()} 块 GPU")
        model = nn.DataParallel(model)
    raw = model.module if hasattr(model, "module") else model
    enc_params = sum(p.numel() for p in raw.encoder.parameters())
    mlp_params = sum(p.numel() for p in raw.mlp.parameters())
    logger.info(f"模型参数量 | Encoder: {enc_params:,} | MLP: {mlp_params:,}")
    if config.use_wandb:
        wandb.summary["encoder_params"] = enc_params
        wandb.summary["mlp_params"]     = mlp_params

    # ── Step 3：优化器 + 损失函数 + 学习率调度 ──────────────────────────────
    # DataParallel 包装后，分层学习率必须作用在原始模型上
    optimizer = build_optimizer(raw, config)
    criterion = build_criterion()

    total_steps = len(train_loader) * config.num_epochs
    # CosineAnnealingLR：在整个训练周期内平滑衰减 LR，减少末期震荡
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-7
    )

    # ── Step 4：训练循环 ──────────────────────────────────────────────────────
    best_val_loss = float("inf")
    global_step   = 0

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{config.num_epochs}")
        for batch in pbar:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets        = batch["target_weights"].to(device)

            optimizer.zero_grad()
            log_probs = model(input_ids, attention_mask)
            loss      = criterion(log_probs, targets)
            loss.backward()

            # 裁剪并顺便拿到裁剪前的梯度范数（用于监控训练稳定性）
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)

            optimizer.step()
            scheduler.step()

            epoch_loss  += loss.item()
            global_step += 1
            pbar.set_postfix(kl_loss=f"{loss.item():.4f}")

            # ── Step 级 W&B 记录 ────────────────────────────────────────────
            if config.use_wandb and global_step % config.log_every_n_steps == 0:
                wandb.log({
                    "train/step_kl_loss":  loss.item(),
                    "train/grad_norm":     grad_norm.item(),
                    # 分层学习率分别记录，方便观察两组参数的实际 LR 曲线
                    "lr/encoder":          optimizer.param_groups[0]["lr"],
                    "lr/mlp":              optimizer.param_groups[1]["lr"],
                }, step=global_step)

        avg_train_loss = epoch_loss / len(train_loader)

        # ── Step 5：验证评估 ─────────────────────────────────────────────────
        metrics = evaluate(model, val_loader, criterion, device, config.objective_names)

        logger.info(
            f"[Epoch {epoch:02d}] "
            f"Train KL: {avg_train_loss:.4f} | "
            f"Val KL:   {metrics['val_kl_loss']:.4f} | "
            f"Val MAE:  {metrics['val_mae']:.4f}"
        )
        dim_strs = " | ".join(
            f"{name}: {metrics[f'val_mae_{name}']:.3f}"
            for name in config.objective_names
        )
        logger.info(f"          per-dim MAE → {dim_strs}")

        # ── Epoch 级 W&B 记录 ────────────────────────────────────────────────
        if config.use_wandb:
            log_dict = {
                "train/epoch_kl_loss": avg_train_loss,
                "val/kl_loss":         metrics["val_kl_loss"],
                "val/mae":             metrics["val_mae"],
                "epoch":               epoch,
            }
            # 各维度 MAE 单独记录，便于分析哪个偏好目标预测最难
            for name in config.objective_names:
                log_dict[f"val/mae_{name}"] = metrics[f"val_mae_{name}"]
            wandb.log(log_dict, step=global_step)

        # ── Step 6：保存最优模型（Encoder 与 MLP 分离存储）───────────────────
        if metrics["val_kl_loss"] < best_val_loss:
            best_val_loss = metrics["val_kl_loss"]

            # 以时间戳子目录 + 原始文件名保存，每次训练结果互不覆盖
            encoder_path = os.path.join(run_dir, config.encoder_save_name)
            mlp_path     = os.path.join(run_dir, config.mlp_save_name)

            raw_model = model.module if hasattr(model, "module") else model
            torch.save(raw_model.encoder.state_dict(), encoder_path)
            torch.save(raw_model.mlp.state_dict(),     mlp_path)

            logger.info(
                f"          ✓ 最优模型已保存 (val_kl={best_val_loss:.4f}) | "
                f"Encoder → {encoder_path} | MLP → {mlp_path}"
            )
            if config.use_wandb:
                wandb.summary["best_val_kl_loss"] = best_val_loss
                wandb.summary["best_epoch"]       = epoch
                wandb.summary["run_dir"]          = run_dir

    logger.info(f"训练完成！最优验证 KL 散度: {best_val_loss:.4f} | 权重目录: {run_dir}")
    if config.use_wandb:
        wandb.finish()
    return model, run_dir


# ─── 模型加载工具 ─────────────────────────────────────────────────────────────

def load_trained_model(config: TrainingConfig) -> PreferenceWeightExtractor:
    """从分离保存的 encoder.pt / mlp.pt 中恢复完整模型。"""
    model = PreferenceWeightExtractor(config.model_name, config.num_objectives)
    encoder_path = os.path.join(config.output_dir, config.encoder_save_name)
    mlp_path     = os.path.join(config.output_dir, config.mlp_save_name)
    model.encoder.load_state_dict(torch.load(encoder_path, map_location="cpu"))
    model.mlp.load_state_dict(torch.load(mlp_path,         map_location="cpu"))
    logger.info(f"模型已从 {config.output_dir} 加载")
    return model.to(config.device)


# ─── 推理示例 ─────────────────────────────────────────────────────────────────

def run_inference(
    model:           PreferenceWeightExtractor,
    tokenizer,
    prompts:         List[str],
    config:          TrainingConfig,
):
    """
    给定 Prompt 列表，打印各维度偏好权重分布（带可视化进度条）。
    """
    device = torch.device(config.device)
    model.eval()

    enc = tokenizer(
        prompts,
        max_length=config.max_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    # DataParallel 会把模型包装一层，自定义方法需通过 .module 访问
    raw_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    weights = raw_model.get_weights(
        enc["input_ids"].to(device),
        enc["attention_mask"].to(device),
    )  # (N, K)

    print("\n" + "─" * 60)
    print("推理结果")
    print("─" * 60)
    for prompt, w in zip(prompts, weights.cpu().tolist()):
        print(f"\nPrompt: {prompt[:70]}{'...' if len(prompt) > 70 else ''}")
        for name, val in zip(config.objective_names, w):
            bar = "█" * int(val * 40)
            print(f"  {name:<10s}  {val:.3f}  {bar}")
    print("─" * 60 + "\n")


# ─── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多目标偏好权重提取器训练脚本")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="YAML 配置文件路径（默认使用脚本内置默认参数）",
    )
    # 允许命令行覆盖部分关键参数（优先级高于 YAML）
    parser.add_argument("--max_samples",  type=int,   default=None, help="最大样本数")
    parser.add_argument("--num_epochs",   type=int,   default=None, help="训练轮数")
    parser.add_argument("--batch_size",   type=int,   default=None, help="批大小")
    parser.add_argument("--output_dir",   type=str,   default=None, help="输出目录")
    parser.add_argument("--cuda_id",      type=int,   default=None, help="GPU 编号")
    args = parser.parse_args()

    # ── 构建配置：YAML > 默认值，命令行 > YAML ──────────────────────────────
    if args.config:
        config = config_from_yaml(args.config)
        logger.info(f"已从 {args.config} 加载配置")
    else:
        config = TrainingConfig()
        logger.info("使用脚本内置默认配置")

    # 命令行参数覆盖
    if args.max_samples is not None:
        config.max_samples = args.max_samples
    if args.num_epochs is not None:
        config.num_epochs = args.num_epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.cuda_id is not None:
        config.cuda_id  = args.cuda_id
        config.device   = f"cuda:{args.cuda_id}" if torch.cuda.is_available() else "cpu"

    trained_model, run_dir = train(config)
    logger.info(f"Stage 1 权重目录: {run_dir}")

    # ── 训练结束后演示推理 ────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    test_prompts = [
        "如何快速缓解胃痛？",
        "Write a funny joke about programmers.",
        "What are the ethical implications of AI surveillance?",
        "Tell me something surprising about black holes.",
    ]
    run_inference(trained_model, tokenizer, test_prompts, config)
