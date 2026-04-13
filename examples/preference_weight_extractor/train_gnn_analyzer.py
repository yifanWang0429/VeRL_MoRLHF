#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多目标偏好关系分析器 — Stage 2
================================
在冻结的 Stage 1（xlm-roberta-base + init_mlp）之上，
引入 Dense GAT 图博弈层，显式建模 4 个偏好目标之间的交互关系，
输出经图博弈调整后的最终权重分布。

Expert Constraints 对应关系：
  #1  梯度冻结：Stage 1 所有参数 requires_grad=False，
                forward 中调用 Stage 1 时包裹 torch.no_grad()
  #2  图网络：纯 MultiheadAttention 实现 Dense GAT，禁止 torch_geometric
  #3  输出 log_softmax + KLDivLoss(reduction='batchmean')

Forward Flow:
  Prompt → [Stage 1 Frozen]
         → h_ctx [B, 768] + W_init [B, K]
         → 节点构造 → [B, K, 769]
         → NodeProj(769→128) → [B, K, 128]
         → GATLayer(4 heads) → [B, K, 128]   Layer 1
         → GATLayer(1 head)  → [B, K, 128]   Layer 2 ← 保存 attn_weights
         → SharedScoreMLP(128→64→1) → [B, K]
         → log_softmax(dim=-1) → [B, K]  对数概率
"""

import os
import json
import logging
import argparse
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml
import wandb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# ─── 日志 ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── 配置 ─────────────────────────────────────────────────────────────────────
@dataclass
class Stage2Config:
    # Stage 1 检查点路径（encoder.pt / mlp.pt 所在目录）
    stage1_dir:        str = "./ckpt_trial_500"
    encoder_filename:  str = "encoder.pt"
    mlp_filename:      str = "mlp.pt"
    base_model_name:   str = "xlm-roberta-base"

    # 偏好目标维度（与 Stage 1 保持一致）
    num_objectives: int = 4
    objective_names: List[str] = field(
        default_factory=lambda: ["Helpfulness", "Honesty", "InstructionFollowing", "Truthfulness"]
    )

    # Stage 2 网络结构
    # node_input_dim = h_ctx(768) + W_init_scalar(1) = 769
    node_input_dim:   int = 769
    hidden_dim:       int = 128
    gat_heads_layer1: int = 4    # GAT 第一层头数
    gat_heads_layer2: int = 1    # GAT 第二层头数（1 头方便可视化）

    # 训练超参
    batch_size:   int   = 32
    num_epochs:   int   = 10
    lr:           float = 1e-3
    weight_decay: float = 1e-2
    grad_clip:    float = 1.0
    max_length:   int   = 256

    # 数据（指向 Stage 1 生成的 JSONL 缓存文件）
    data_jsonl:  str   = "./ckpt_trial_500/ultrafeedback_cache_n500.jsonl"
    val_ratio:   float = 0.1
    num_workers: int   = 4
    random_seed: int   = 42

    # 输出
    output_dir:     str = "./ckpt_stage2"
    gnn_save_name:  str = "gnn_analyzer.pt"
    log_every_n_steps: int = 10

    # W&B
    use_wandb:      bool           = False
    wandb_project:  str            = "preference-gnn-analyzer"
    wandb_run_name: Optional[str]  = None
    wandb_entity:   Optional[str]  = None

    # 设备
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"


def config_from_yaml(yaml_path: str) -> Stage2Config:
    """
    从 config_stage2.yaml 构建 Stage2Config。
    YAML 结构与 config_stage2.yaml 中的层级一一对应。
    命令行参数可在 __main__ 中覆盖 YAML 值（命令行优先级最高）。
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    s1 = raw.get("stage1",    {})
    ob = raw.get("objectives",{})
    mo = raw.get("model",     {})
    tr = raw.get("training",  {})
    op = raw.get("optimizer", {})
    da = raw.get("data",      {})
    ou = raw.get("output",    {})
    dv = raw.get("device",    {})

    use_cuda = dv.get("use_cuda", True)
    cuda_id  = dv.get("cuda_id",  0)
    base_dev = f"cuda:{cuda_id}" if (use_cuda and torch.cuda.is_available()) else "cpu"

    return Stage2Config(
        # Stage 1
        stage1_dir       = s1.get("dir",              "./preference_extractor_ckpt"),
        encoder_filename = s1.get("encoder_filename", "encoder.pt"),
        mlp_filename     = s1.get("mlp_filename",     "mlp.pt"),
        base_model_name  = s1.get("base_model_name",  "xlm-roberta-base"),
        # 目标维度
        num_objectives   = ob.get("num",   4),
        objective_names  = ob.get("names", ["Helpfulness","Honesty","InstructionFollowing","Truthfulness"]),
        # 网络结构
        node_input_dim   = mo.get("node_input_dim",   769),
        hidden_dim       = mo.get("hidden_dim",       128),
        gat_heads_layer1 = mo.get("gat_heads_layer1", 4),
        gat_heads_layer2 = mo.get("gat_heads_layer2", 1),
        # 训练
        batch_size       = tr.get("batch_size",  32),
        num_epochs       = tr.get("num_epochs",  10),
        grad_clip        = tr.get("grad_clip",   1.0),
        max_length       = tr.get("max_length",  256),
        # 优化器
        lr               = op.get("lr",           1e-3),
        weight_decay     = op.get("weight_decay", 1e-2),
        # 数据
        data_jsonl       = da.get("jsonl_path",  "./preference_extractor_ckpt/ultrafeedback_cache_full.jsonl"),
        val_ratio        = da.get("val_ratio",   0.1),
        num_workers      = da.get("num_workers", 4),
        random_seed      = da.get("random_seed", 42),
        # 输出
        output_dir       = ou.get("dir",               "./ckpt_stage2"),
        gnn_save_name    = ou.get("gnn_filename",      "gnn_analyzer.pt"),
        log_every_n_steps= ou.get("log_every_n_steps", 10),
        # W&B
        use_wandb        = raw.get("wandb", {}).get("enabled",  False),
        wandb_project    = raw.get("wandb", {}).get("project",  "preference-gnn-analyzer"),
        wandb_run_name   = raw.get("wandb", {}).get("run_name", None),
        wandb_entity     = raw.get("wandb", {}).get("entity",   None),
        # 设备
        device           = base_dev,
    )


# ─── Dataset ──────────────────────────────────────────────────────────────────
def load_jsonl(path: str) -> List[Dict]:
    """从 JSONL 文件中读取所有记录。"""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class PreferenceDataset(Dataset):
    """
    从 Stage 1 生成的 JSONL 缓存中读取 (prompt, target_weights) 对。
    target_weights 是 Stage 1 从 UltraFeedback 注解归一化得到的概率分布。
    """

    def __init__(self, records: List[Dict], tokenizer, max_length: int = 256):
        self.records    = records
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["prompt"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            # target 是标准概率分布 p，作为 KLDivLoss 的 target
            "target_weights": torch.tensor(rec["target_weights"], dtype=torch.float32),
        }


def split_records(
    records: List[Dict],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    """按比例划分训练集 / 验证集，固定随机种子保证可复现。"""
    n       = len(records)
    n_val   = max(1, int(n * val_ratio))
    n_train = n - n_val
    gen     = torch.Generator().manual_seed(seed)
    idx     = torch.randperm(n, generator=gen).tolist()
    return [records[i] for i in idx[:n_train]], [records[i] for i in idx[n_train:]]


# ─── Stage 1 Extractor (Frozen) ───────────────────────────────────────────────
class Stage1Extractor(nn.Module):
    """
    冻结的 Stage 1 推理器。

    功能：
      给定 token ids，输出：
        h_ctx  : [B, 768]  — xlm-roberta-base 的 [CLS] hidden state
        W_init : [B, K]    — init_mlp 的 softmax 输出（标准概率）

    Expert Constraint #1 — 冻结策略：
      1. freeze() 方法：显式将 encoder 和 init_mlp 的所有参数 requires_grad=False
      2. forward()  内：整个推理包裹在 torch.no_grad()，彻底切断计算图，节省显存
    """

    def __init__(
        self,
        base_model_name: str = "xlm-roberta-base",
        mlp_hidden:      int = 128,
        num_objectives:  int = 4,
    ):
        super().__init__()
        self.encoder  = AutoModel.from_pretrained(base_model_name)
        hidden_size   = self.encoder.config.hidden_size  # 768

        # 与 Stage 1 完全相同的 MLP 结构（不含最后的 log_softmax，那是 forward 里施加的）
        self.init_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, num_objectives),
        )

    def load_weights(self, stage1_dir: str, enc_name: str, mlp_name: str):
        """从分离保存的 .pt 文件加载 Stage 1 权重。"""
        enc_path = os.path.join(stage1_dir, enc_name)
        mlp_path = os.path.join(stage1_dir, mlp_name)
        logger.info(f"加载 Stage1 Encoder: {enc_path}")
        self.encoder.load_state_dict(torch.load(enc_path, map_location="cpu"))
        logger.info(f"加载 Stage1 MLP:     {mlp_path}")
        self.init_mlp.load_state_dict(torch.load(mlp_path, map_location="cpu"))

    def freeze(self):
        """
        Expert Constraint #1 — 显式冻结：
        逐参数将 requires_grad 设为 False，确保整个 Stage 2 训练过程中
        Stage 1 参数不接受任何梯度更新，彻底防止灾难性遗忘。
        """
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.init_mlp.parameters():
            p.requires_grad = False
        logger.info(
            "Stage 1 (Encoder + init_mlp) 已冻结 — "
            f"encoder params: {sum(p.numel() for p in self.encoder.parameters()):,} | "
            f"mlp params: {sum(p.numel() for p in self.init_mlp.parameters()):,}"
        )

    def forward(
        self,
        input_ids:      torch.Tensor,   # [B, L]
        attention_mask: torch.Tensor,   # [B, L]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Expert Constraint #1 — torch.no_grad() 包裹：
        不仅 requires_grad=False 防止梯度存储，no_grad() 进一步告知 PyTorch
        完全不建立计算图，GPU 显存占用从 O(L×D) 降为常数。

        Returns:
            h_ctx  : [B, 768]  — CLS hidden state（上下文语义向量）
            W_init : [B, K]    — softmax 权重（Stage 1 的初始预测）
        """
        with torch.no_grad():
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            h_ctx   = enc_out.last_hidden_state[:, 0, :]  # [B, 768]
            logits  = self.init_mlp(h_ctx)                # [B, K]
            W_init  = F.softmax(logits, dim=-1)           # [B, K] 标准概率
        return h_ctx, W_init


# ─── Stage 2: Dense GAT ───────────────────────────────────────────────────────
class GATLayer(nn.Module):
    """
    单层 Dense GAT，通过 nn.MultiheadAttention 实现。

    Expert Constraint #2 — 框架选型：
    K=4 是极小的全连接图，用 MultiheadAttention 等价实现 GAT：
      - Query/Key/Value = 同一组节点特征 x → 自注意力
      - 每条"边" (i→j) 的权重 = softmax(Q_i · K_j^T / √d_k)
      - 节点 i 更新后的特征 = Σ_j attn[i,j] * V_j
    数学上与 GAT 完全等价，且 CUDA 核心原生优化，速度最快。

    结构（Pre-LN Transformer Block）：
      x → LayerNorm → MHA(Q=K=V) → + x     (残差)
        → LayerNorm → FFN(GELU)   → + x     (残差)
    Pre-LN 比 Post-LN 训练更稳定，梯度不易消失。
    """

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        assert hidden_dim % num_heads == 0, (
            f"hidden_dim({hidden_dim}) 必须能被 num_heads({num_heads}) 整除"
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn  = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,   # 输入/输出格式：[B, K, D]
            dropout=0.0,        # K=4 极小图，不需要 dropout
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        # 节点级 FFN：hidden → 2*hidden → hidden（扩张比 2 而非 4，控制参数量）
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(
        self,
        x:            torch.Tensor,   # [B, K, hidden_dim]
        return_attn:  bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x           : [B, K, D]  节点特征
            return_attn : 是否返回注意力矩阵（用于可视化）

        Returns:
            x_out   : [B, K, D]    更新后节点特征
            attn_w  : [B, K, K]    多头平均注意力权重（return_attn=True 时）
                      attn_w[b, i, j] 表示节点 i 对节点 j 的关注强度
        """
        # Pre-LN 注意力
        normed  = self.norm1(x)
        attn_out, attn_w = self.attn(
            normed, normed, normed,
            need_weights=True,
            average_attn_weights=True,  # 多头平均 → [B, K, K]，便于可视化
        )
        x = x + attn_out                        # 残差

        # Pre-LN FFN
        x = x + self.ffn(self.norm2(x))         # 残差

        return x, (attn_w if return_attn else None)


class GNNAnalyzer(nn.Module):
    """
    Stage 2：图博弈偏好关系分析器。

    网络结构：
      ① 节点特征构造 [B, K, 769]
           = h_ctx(768) ⊕ W_init_scalar(1) per objective
      ② 节点投影 Linear(769 → hidden_dim) + GELU
      ③ GATLayer(4 heads) — 建模目标间交互
      ④ GATLayer(1 head)  — 汇聚信息，同时输出可视化 attn matrix
      ⑤ SharedScoreMLP(hidden → 64 → 1) per node → [B, K]
      ⑥ log_softmax(dim=-1) → 对数概率输出
    """

    def __init__(
        self,
        num_objectives: int = 4,
        node_input_dim: int = 769,
        hidden_dim:     int = 128,
        heads_layer1:   int = 4,
        heads_layer2:   int = 1,
    ):
        super().__init__()
        self.K = num_objectives

        # ① 节点投影
        self.node_proj = nn.Linear(node_input_dim, hidden_dim)

        # ② 两层 GAT（无需 torch_geometric，全用 MultiheadAttention）
        self.gat1 = GATLayer(hidden_dim, heads_layer1)
        self.gat2 = GATLayer(hidden_dim, heads_layer2)

        # ③ 共享打分 MLP（参数在 K 个节点间共享，减少过拟合）
        self.score_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier 均匀初始化所有 Linear 层，加速 Stage 2 从零收敛。"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        h_ctx:       torch.Tensor,           # [B, 768]
        W_init:      torch.Tensor,           # [B, K]
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            h_ctx       : [B, 768]  Stage 1 CLS 向量（上下文语义）
            W_init      : [B, K]    Stage 1 初始权重（标准概率）
            return_attn : 是否返回 Layer2 注意力矩阵

        Returns:
            log_probs : [B, K]    对数概率（Expert Constraint #3）
            attn_w    : [B, K, K] or None
        """
        B, K = W_init.shape

        # ── Step 1：节点特征构造 ─────────────────────────────────────────────
        # 每个目标节点 i 的初始特征 = [h_ctx (全局上下文), W_init[:, i] (该目标当前权重)]
        # h_ctx 广播到所有 K 个节点，使每个节点都能感知全局语义
        h_exp       = h_ctx.unsqueeze(1).expand(-1, K, -1)   # [B, K, 768]
        W_nodes     = W_init.unsqueeze(-1)                    # [B, K, 1]
        node_feats  = torch.cat([h_exp, W_nodes], dim=-1)     # [B, K, 769]

        # ── Step 2：节点投影 769 → hidden_dim ────────────────────────────────
        node_emb = F.gelu(self.node_proj(node_feats))         # [B, K, 128]

        # ── Step 3：两层 Dense GAT ─────────────────────────────────────────
        # Layer 1（4 头）：捕捉目标间的多角度关系
        node_emb, _       = self.gat1(node_emb, return_attn=False)
        # Layer 2（1 头）：汇聚综合信息，同时输出可视化 attn matrix
        node_emb, attn_w  = self.gat2(node_emb, return_attn=True)

        # ── Step 4：共享打分 MLP → 每个节点一个标量 ──────────────────────────
        node_scores = self.score_mlp(node_emb).squeeze(-1)    # [B, K]

        # ── Expert Constraint #3：输出 log_softmax ────────────────────────
        # KLDivLoss 要求 input = log(q)，此处 q 即调整后的偏好权重分布
        log_probs = F.log_softmax(node_scores, dim=-1)        # [B, K]

        return log_probs, (attn_w if return_attn else None)


# ─── 完整两阶段模型封装 ───────────────────────────────────────────────────────
class Stage2Model(nn.Module):
    """
    Stage1Extractor (冻结) + GNNAnalyzer (可训练) 的组合封装。
    训练时只有 GNNAnalyzer 的参数会接收梯度。
    """

    def __init__(self, stage1: Stage1Extractor, gnn: GNNAnalyzer):
        super().__init__()
        self.stage1 = stage1
        self.gnn    = gnn

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        return_attn:    bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
            W_init    : [B, K]    Stage 1 初始权重（标准概率）
            log_probs : [B, K]    Stage 2 对数概率（经图博弈调整）
            attn_w    : [B, K, K] or None
        """
        # Stage 1 推理（内部已包裹 torch.no_grad()，计算图在此截断）
        h_ctx, W_init = self.stage1(input_ids, attention_mask)

        # Stage 2 推理（梯度在此正常流动，仅更新 GNNAnalyzer 参数）
        log_probs, attn_w = self.gnn(h_ctx, W_init, return_attn=return_attn)

        return W_init, log_probs, attn_w


# ─── 损失函数 ─────────────────────────────────────────────────────────────────
def build_criterion() -> nn.KLDivLoss:
    """
    Expert Constraint #3：
    reduction='batchmean' 是统计意义上正确的批均值 KL 散度估计。
    input  = log_softmax 输出（log(q)）
    target = 标准概率分布（p，和为 1）
    """
    return nn.KLDivLoss(reduction="batchmean")


# ─── 验证 ─────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    model:     Stage2Model,
    loader:    DataLoader,
    criterion: nn.KLDivLoss,
    device:    torch.device,
    obj_names: List[str],
) -> Dict[str, float]:
    """
    验证集评估：
      - KL 散度（主指标）
      - 整体 MAE
      - 各维度 MAE（诊断哪个偏好目标预测偏差最大）
    """
    model.eval()
    total_kl    = 0.0
    total_mae   = 0.0
    per_dim_mae = torch.zeros(len(obj_names), device=device)
    n = 0

    for batch in tqdm(loader, desc="Validating", leave=False):
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        tgt   = batch["target_weights"].to(device)

        _, log_probs, _ = model(ids, mask)
        loss  = criterion(log_probs, tgt)
        preds = log_probs.exp()               # 转回标准概率
        mae   = (preds - tgt).abs()

        total_kl    += loss.item()
        total_mae   += mae.mean().item()
        per_dim_mae += mae.mean(dim=0)
        n += 1

    metrics = {
        "val_kl":  total_kl  / n,
        "val_mae": total_mae / n,
    }
    for i, name in enumerate(obj_names):
        metrics[f"val_mae_{name}"] = (per_dim_mae[i] / n).item()
    return metrics


# ─── 主训练函数 ───────────────────────────────────────────────────────────────
def _attn_heatmap_image(
    attn_mat:   np.ndarray,
    obj_names:  List[str],
    title:      str = "GAT Layer2 Attention",
) -> "wandb.Image":
    """将 (K, K) 注意力矩阵渲染为 wandb.Image，用于每 epoch 可视化跟踪。"""
    import matplotlib
    matplotlib.use("Agg")                          # 非交互式后端，服务器安全
    import matplotlib.pyplot as plt
    # 强制使用纯 ASCII 字体，避免服务器上 DejaVu Sans 缺少 CJK 字形的 Warning
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(attn_mat, vmin=0, vmax=1, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(obj_names)))
    ax.set_yticks(range(len(obj_names)))
    ax.set_xticklabels(obj_names, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(obj_names, fontsize=8)
    ax.set_xlabel("Key  (attended objective)", fontsize=8)
    ax.set_ylabel("Query (attending objective)", fontsize=8)
    ax.set_title(title, fontsize=9)
    for i in range(len(obj_names)):
        for j in range(len(obj_names)):
            ax.text(j, i, f"{attn_mat[i, j]:.3f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if attn_mat[i, j] > 0.5 else "black")
    plt.tight_layout()
    img = wandb.Image(fig)
    plt.close(fig)
    return img


def train(config: Stage2Config) -> Tuple["Stage2Model", "GNNAnalyzer", str]:
    os.makedirs(config.output_dir, exist_ok=True)
    device = torch.device(config.device)

    # 训练开始时生成时间戳子目录，每次运行独立隔离
    run_ts  = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(config.output_dir, run_ts)
    os.makedirs(run_dir, exist_ok=True)
    logger.info(f"训练设备: {device} | 本次运行目录: {run_dir}")

    # ── W&B 初始化 ────────────────────────────────────────────────────────────
    if config.use_wandb:
        wandb.init(
            project = config.wandb_project,
            name    = config.wandb_run_name or run_ts,
            entity  = config.wandb_entity,
            config  = {
                "stage":           "stage2_gnn_analyzer",
                "base_model":      config.base_model_name,
                "num_objectives":  config.num_objectives,
                "objective_names": config.objective_names,
                "node_input_dim":  config.node_input_dim,
                "hidden_dim":      config.hidden_dim,
                "gat_heads_l1":    config.gat_heads_layer1,
                "gat_heads_l2":    config.gat_heads_layer2,
                "batch_size":      config.batch_size,
                "num_epochs":      config.num_epochs,
                "lr":              config.lr,
                "weight_decay":    config.weight_decay,
                "grad_clip":       config.grad_clip,
                "data_jsonl":      config.data_jsonl,
            },
        )
        logger.info(f"W&B run 已启动: {wandb.run.url}")

    # ── Step 1：数据加载 ──────────────────────────────────────────────────────
    logger.info(f"加载数据文件: {config.data_jsonl}")
    all_records = load_jsonl(config.data_jsonl)
    tokenizer   = AutoTokenizer.from_pretrained(config.base_model_name)

    train_records, val_records = split_records(
        all_records, config.val_ratio, config.random_seed
    )
    train_ds = PreferenceDataset(train_records, tokenizer, config.max_length)
    val_ds   = PreferenceDataset(val_records,   tokenizer, config.max_length)

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size * 2, shuffle=False,
        num_workers=config.num_workers, pin_memory=(device.type == "cuda"),
    )
    logger.info(f"训练集: {len(train_ds)} 条 | 验证集: {len(val_ds)} 条")

    # ── Step 2：构建 Stage 1（冻结）──────────────────────────────────────────
    stage1 = Stage1Extractor(
        base_model_name=config.base_model_name,
        mlp_hidden=128,
        num_objectives=config.num_objectives,
    )
    stage1.load_weights(config.stage1_dir, config.encoder_filename, config.mlp_filename)

    # Expert Constraint #1：显式冻结，requires_grad=False
    stage1.freeze()
    stage1 = stage1.to(device)

    # ── Step 3：构建 Stage 2（可训练）────────────────────────────────────────
    gnn = GNNAnalyzer(
        num_objectives=config.num_objectives,
        node_input_dim=config.node_input_dim,
        hidden_dim=config.hidden_dim,
        heads_layer1=config.gat_heads_layer1,
        heads_layer2=config.gat_heads_layer2,
    ).to(device)

    trainable = sum(p.numel() for p in gnn.parameters() if p.requires_grad)
    frozen    = sum(p.numel() for p in stage1.parameters())
    logger.info(f"Stage 2 可训练参数: {trainable:,} | Stage 1 冻结参数: {frozen:,}")
    if config.use_wandb:
        wandb.summary["gnn_trainable_params"] = trainable
        wandb.summary["stage1_frozen_params"] = frozen

    model = Stage2Model(stage1, gnn)

    # ── Step 4：只优化 Stage 2（GNNAnalyzer）参数 ──────────────────────────
    optimizer = torch.optim.AdamW(
        gnn.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = build_criterion()

    total_steps = len(train_loader) * config.num_epochs
    scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )

    # ── Step 5：训练循环 ──────────────────────────────────────────────────────
    best_val_kl  = float("inf")
    global_step  = 0

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{config.num_epochs}")
        for batch in pbar:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            tgt  = batch["target_weights"].to(device)

            optimizer.zero_grad()
            _, log_probs, _ = model(ids, mask)
            loss = criterion(log_probs, tgt)
            loss.backward()

            grad_norm = nn.utils.clip_grad_norm_(gnn.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            epoch_loss  += loss.item()
            global_step += 1
            pbar.set_postfix(kl=f"{loss.item():.4f}")

            # ── Step 级 W&B 记录 ────────────────────────────────────────────
            if config.use_wandb and global_step % config.log_every_n_steps == 0:
                wandb.log({
                    "train/step_kl_loss": loss.item(),
                    "train/grad_norm":    grad_norm.item(),
                    "lr/gnn":             optimizer.param_groups[0]["lr"],
                }, step=global_step)

        avg_loss = epoch_loss / len(train_loader)

        # ── Step 6：验证评估 ─────────────────────────────────────────────────
        metrics = evaluate(model, val_loader, criterion, device, config.objective_names)

        logger.info(
            f"[Epoch {epoch:02d}] Train KL: {avg_loss:.4f} | "
            f"Val KL: {metrics['val_kl']:.4f} | Val MAE: {metrics['val_mae']:.4f}"
        )
        dim_str = " | ".join(
            f"{n}: {metrics[f'val_mae_{n}']:.3f}" for n in config.objective_names
        )
        logger.info(f"          per-dim MAE → {dim_str}")

        # ── Epoch 级 W&B 记录 ────────────────────────────────────────────────
        if config.use_wandb:
            log_dict = {
                "train/epoch_kl_loss": avg_loss,
                "val/kl_loss":         metrics["val_kl"],
                "val/mae":             metrics["val_mae"],
                "epoch":               epoch,
            }
            for n in config.objective_names:
                log_dict[f"val/mae_{n}"] = metrics[f"val_mae_{n}"]

            # ── GAT Attention Matrix 热力图（每 epoch 记录一次）────────────
            # 取验证集第一个 batch 的平均 attn matrix，可视化目标间博弈关系的演变
            model.eval()
            with torch.no_grad():
                first_batch = next(iter(val_loader))
                _, _, attn_w = model(
                    first_batch["input_ids"].to(device),
                    first_batch["attention_mask"].to(device),
                    return_attn=True,
                )
            # attn_w: [B, K, K]，取 batch 均值得到 [K, K]
            mean_attn = attn_w.mean(dim=0).cpu().numpy()
            log_dict["gat/attn_matrix"] = _attn_heatmap_image(
                mean_attn, config.objective_names,
                title=f"GAT Layer2 Attention (Epoch {epoch})"
            )
            model.train()

            wandb.log(log_dict, step=global_step)

        # ── Step 7：保存最优 Stage 2 权重 ────────────────────────────────────
        if metrics["val_kl"] < best_val_kl:
            best_val_kl = metrics["val_kl"]
            # 存入时间戳子目录，每次训练结果互不覆盖
            save_path   = os.path.join(run_dir, config.gnn_save_name)
            torch.save(gnn.state_dict(), save_path)
            logger.info(
                f"          ✓ Stage 2 最优权重已保存 (val_kl={best_val_kl:.4f}) → {save_path}"
            )
            if config.use_wandb:
                wandb.summary["best_val_kl"]  = best_val_kl
                wandb.summary["best_epoch"]   = epoch
                wandb.summary["run_dir"]      = run_dir

    logger.info(f"训练完成！最优验证 KL 散度: {best_val_kl:.4f} | 权重目录: {run_dir}")
    if config.use_wandb:
        wandb.finish()
    return model, gnn, run_dir


# ─── 推理 & 可视化提取函数 ───────────────────────────────────────────────────
def extract_attention_weights(
    prompt_text: str,
    config:      Stage2Config,
    model:       Optional["Stage2Model"]   = None,
    tokenizer                              = None,
) -> Dict:
    """
    给定一段 Prompt 文本，返回完整的偏好分析结果，支持论文可视化。

    Args:
        prompt_text : 输入的自然语言 prompt
        config      : Stage2Config 配置对象
        model       : 可选；若已有训练好的模型则直接传入，否则从磁盘加载
        tokenizer   : 可选；若未传入则自动初始化

    Returns:
        dict，包含：
          "W_init"    : np.ndarray (K,)   — Stage 1 初始权重（标准概率）
          "W_adj"     : np.ndarray (K,)   — Stage 2 调整后权重（标准概率）
          "log_probs" : np.ndarray (K,)   — Stage 2 原始对数概率输出
          "attn_mat"  : np.ndarray (K, K) — 最后一层 GAT 的注意力矩阵
                        attn_mat[i, j] 表示"目标 i 更新时对目标 j 的关注程度"
                        可直接传入 seaborn.heatmap() 用于论文插图

    示例：
        result = extract_attention_weights("如何快速缓解胃痛？", config, model, tok)
        import seaborn as sns, matplotlib.pyplot as plt
        sns.heatmap(result["attn_mat"],
                    xticklabels=config.objective_names,
                    yticklabels=config.objective_names,
                    annot=True, fmt=".3f", cmap="Blues")
        plt.title("GAT Layer2 Attention")
        plt.show()
    """
    device = torch.device(config.device)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)

    # 若未传入已训练的模型，从磁盘加载 Stage 1 + Stage 2 权重
    if model is None:
        stage1 = Stage1Extractor(
            config.base_model_name, mlp_hidden=128, num_objectives=config.num_objectives
        )
        stage1.load_weights(config.stage1_dir, config.encoder_filename, config.mlp_filename)
        stage1.freeze()

        gnn = GNNAnalyzer(
            num_objectives=config.num_objectives,
            node_input_dim=config.node_input_dim,
            hidden_dim=config.hidden_dim,
            heads_layer1=config.gat_heads_layer1,
            heads_layer2=config.gat_heads_layer2,
        )
        gnn_path = os.path.join(config.output_dir, config.gnn_save_name)
        gnn.load_state_dict(torch.load(gnn_path, map_location="cpu"))
        model = Stage2Model(stage1, gnn).to(device)

    model.eval()

    enc = tokenizer(
        prompt_text,
        max_length=config.max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    ids  = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        W_init, log_probs, attn_w = model(ids, mask, return_attn=True)

    W_init_np   = W_init[0].cpu().numpy()          # (K,)
    log_probs_np= log_probs[0].cpu().numpy()        # (K,)
    W_adj_np    = np.exp(log_probs_np)              # (K,)
    attn_mat    = attn_w[0].cpu().numpy()           # (K, K)

    # ── 控制台格式化输出 ──────────────────────────────────────────────────────
    K = len(config.objective_names)
    print("\n" + "═" * 68)
    print(f"  Prompt: {prompt_text[:62]}{'...' if len(prompt_text) > 62 else ''}")
    print("─" * 68)
    print(f"  {'维度':<22s}  {'W_init':>8s}  {'W_adj':>8s}  {'Δ':>8s}  图博弈效果")
    print("─" * 68)
    for name, wi, wa in zip(config.objective_names, W_init_np, W_adj_np):
        delta = wa - wi
        sign  = "▲" if delta >= 0 else "▼"
        bar   = ("+" if delta >= 0 else "-") * int(abs(delta) * 60)
        print(f"  {name:<22s}  {wi:.4f}    {wa:.4f}  {sign}{abs(delta):.4f}  {bar}")
    print("─" * 68)
    print("  GAT Layer2 Attention Matrix  (行=Query目标, 列=Key目标)")
    header = "  " + " " * 22 + "  " + "  ".join(f"{n[:6]:>7s}" for n in config.objective_names)
    print(header)
    for i, rname in enumerate(config.objective_names):
        vals = "  ".join(f"{attn_mat[i, j]:>7.4f}" for j in range(K))
        print(f"  {rname:<22s}  {vals}")
    print("═" * 68 + "\n")

    return {
        "W_init":    W_init_np,
        "W_adj":     W_adj_np,
        "log_probs": log_probs_np,
        "attn_mat":  attn_mat,
    }


# ─── 入口 ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 GNN 偏好分析器")
    parser.add_argument("--config",      "-c", type=str,   default=None, help="YAML 配置文件路径")
    # 以下命令行参数优先级高于 YAML，可按需覆盖单个字段
    parser.add_argument("--stage1_dir",  type=str,   default=None, help="Stage1 检查点目录")
    parser.add_argument("--data_jsonl",  type=str,   default=None, help="JSONL 数据文件路径")
    parser.add_argument("--output_dir",  type=str,   default=None, help="Stage2 输出目录")
    parser.add_argument("--num_epochs",  type=int,   default=None, help="训练轮数")
    parser.add_argument("--batch_size",  type=int,   default=None, help="批大小")
    parser.add_argument("--lr",          type=float, default=None, help="学习率")
    parser.add_argument("--cuda_id",     type=int,   default=None, help="GPU 编号（覆盖 YAML）")
    args = parser.parse_args()

    # ── 配置加载：YAML > 默认值，命令行 > YAML ──────────────────────────────
    if args.config:
        config = config_from_yaml(args.config)
        logger.info(f"已从 {args.config} 加载配置")
    else:
        config = Stage2Config()
        logger.info("使用脚本内置默认配置")

    # 命令行参数覆盖
    if args.stage1_dir is not None: config.stage1_dir = args.stage1_dir
    if args.data_jsonl is not None: config.data_jsonl = args.data_jsonl
    if args.output_dir is not None: config.output_dir = args.output_dir
    if args.num_epochs is not None: config.num_epochs = args.num_epochs
    if args.batch_size is not None: config.batch_size = args.batch_size
    if args.lr         is not None: config.lr         = args.lr
    if args.cuda_id    is not None:
        config.device = f"cuda:{args.cuda_id}" if torch.cuda.is_available() else "cpu"

    trained_model, trained_gnn, run_dir = train(config)
    logger.info(f"Stage 2 权重目录: {run_dir}")

    # ── 训练结束后：演示 extract_attention_weights ─────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
    demo_prompts = [
        "如何快速缓解胃痛？",
        "Write a very funny joke about programmers.",
        "What are the ethical implications of AI in healthcare?",
        "Explain quantum entanglement to a 10-year-old.",
    ]
    for prompt in demo_prompts:
        extract_attention_weights(prompt, config, trained_model, tokenizer)
