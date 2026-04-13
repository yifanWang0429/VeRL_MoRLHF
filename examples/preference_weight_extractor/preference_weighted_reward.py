#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多目标偏好权重加权奖励模块
============================

将训练好的偏好权重提取器（Stage1 xlm-roberta + Stage2 GNN）集成到
verl 的 GRPO/PPO 训练中，实现基于 prompt 内容的动态多目标 reward 加权。

架构流程：
  Prompt → [偏好权重提取器] → W = [w1, w2, w3, w4]  (和为1)
  Response → [各维度评估器] → S = [s1, s2, s3, s4]
  最终奖励 = Σ wi * si

集成方式（二选一）：

  方式一（推荐 — 自定义 RewardManager，不需要修改数据预处理）：
    reward.reward_manager.source=importlib
    reward.reward_manager.name=PreferenceWeightedRewardManager
    reward.reward_manager.module.path=examples/preference_weight_extractor/preference_weighted_reward.py
    +reward.preference_extractor.stage1_dir=./preference_extractor_ckpt/run_XXX
    +reward.preference_extractor.stage2_dir=./ckpt_stage2/run_XXX

  方式二（自定义 compute_score，需要数据 extra_info 中有 prompt_text）：
    reward.custom_reward_function.path=examples/preference_weight_extractor/preference_weighted_reward.py
    reward.custom_reward_function.name=compute_score
    +reward.custom_reward_function.reward_kwargs.stage1_dir=...
    +reward.custom_reward_function.reward_kwargs.stage2_dir=...
"""

import os
import logging
import inspect
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 1 & Stage 2 模型定义
# 结构与训练脚本完全一致，确保权重可正确加载
# ═══════════════════════════════════════════════════════════════════════════════


class _Stage1Extractor(nn.Module):
    """冻结的 Stage 1 推理器：xlm-roberta-base encoder + MLP head。"""

    def __init__(self, base_model_name: str = "xlm-roberta-base", mlp_hidden: int = 128, num_objectives: int = 4):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.encoder.config.hidden_size
        self.init_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, num_objectives),
        )

    def load_weights(self, stage1_dir: str, enc_name: str = "encoder.pt", mlp_name: str = "mlp.pt"):
        self.encoder.load_state_dict(torch.load(os.path.join(stage1_dir, enc_name), map_location="cpu"))
        self.init_mlp.load_state_dict(torch.load(os.path.join(stage1_dir, mlp_name), map_location="cpu"))

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        with torch.no_grad():
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            h_ctx = enc_out.last_hidden_state[:, 0, :]
            logits = self.init_mlp(h_ctx)
            W_init = F.softmax(logits, dim=-1)
        return h_ctx, W_init


class _GATLayer(nn.Module):
    """Dense GAT 层，通过 nn.MultiheadAttention 实现。"""

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        normed = self.norm1(x)
        attn_out, attn_w = self.attn(normed, normed, normed, need_weights=True, average_attn_weights=True)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, (attn_w if return_attn else None)


class _GNNAnalyzer(nn.Module):
    """Stage 2 图博弈偏好关系分析器。"""

    def __init__(
        self,
        num_objectives: int = 4,
        node_input_dim: int = 769,
        hidden_dim: int = 128,
        heads_layer1: int = 4,
        heads_layer2: int = 1,
    ):
        super().__init__()
        self.K = num_objectives
        self.node_proj = nn.Linear(node_input_dim, hidden_dim)
        self.gat1 = _GATLayer(hidden_dim, heads_layer1)
        self.gat2 = _GATLayer(hidden_dim, heads_layer2)
        self.score_mlp = nn.Sequential(nn.Linear(hidden_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, h_ctx: torch.Tensor, W_init: torch.Tensor, return_attn: bool = False):
        B, K = W_init.shape
        h_exp = h_ctx.unsqueeze(1).expand(-1, K, -1)
        node_feats = torch.cat([h_exp, W_init.unsqueeze(-1)], dim=-1)
        node_emb = F.gelu(self.node_proj(node_feats))
        node_emb, _ = self.gat1(node_emb)
        node_emb, attn_w = self.gat2(node_emb, return_attn=True)
        node_scores = self.score_mlp(node_emb).squeeze(-1)
        log_probs = F.log_softmax(node_scores, dim=-1)
        return log_probs, (attn_w if return_attn else None)


class _Stage2Model(nn.Module):
    """Stage1（冻结）+ Stage2 GNN（冻结）的推理封装。"""

    def __init__(self, stage1: _Stage1Extractor, gnn: _GNNAnalyzer):
        super().__init__()
        self.stage1 = stage1
        self.gnn = gnn

    @torch.no_grad()
    def get_weights(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h_ctx, W_init = self.stage1(input_ids, attention_mask)
        log_probs, _ = self.gnn(h_ctx, W_init)
        return torch.exp(log_probs)  # [B, K]，标准概率


# ═══════════════════════════════════════════════════════════════════════════════
# 偏好权重提取器全局单例（进程级缓存，避免多次加载）
# ═══════════════════════════════════════════════════════════════════════════════

_preference_model_cache: Dict[str, Any] = {}


def load_preference_model(
    stage1_dir: str,
    stage2_dir: Optional[str] = None,
    base_model_name: str = "xlm-roberta-base",
    encoder_filename: str = "encoder.pt",
    mlp_filename: str = "mlp.pt",
    gnn_filename: str = "gnn_analyzer.pt",
    num_objectives: int = 4,
    node_input_dim: int = 769,
    hidden_dim: int = 128,
    heads_layer1: int = 4,
    heads_layer2: int = 1,
    device: str = "cpu",
) -> Tuple[nn.Module, AutoTokenizer]:
    """
    加载偏好权重提取器（进程级单例）。

    支持两种模式：
      - Stage1 only（stage2_dir=None）：仅用 xlm-roberta + MLP 预测权重
      - Stage1 + Stage2 GNN（推荐）：经图博弈调整的更精确权重
    """
    cache_key = f"{stage1_dir}|{stage2_dir}|{device}"
    if cache_key in _preference_model_cache:
        return _preference_model_cache[cache_key]

    logger.info(f"加载偏好权重提取器 | Stage1: {stage1_dir} | Stage2: {stage2_dir} | device: {device}")

    stage1 = _Stage1Extractor(base_model_name, mlp_hidden=128, num_objectives=num_objectives)
    stage1.load_weights(stage1_dir, encoder_filename, mlp_filename)
    stage1.freeze()

    if stage2_dir:
        gnn = _GNNAnalyzer(
            num_objectives=num_objectives,
            node_input_dim=node_input_dim,
            hidden_dim=hidden_dim,
            heads_layer1=heads_layer1,
            heads_layer2=heads_layer2,
        )
        gnn_path = os.path.join(stage2_dir, gnn_filename)
        gnn.load_state_dict(torch.load(gnn_path, map_location="cpu"))
        gnn.eval()
        for p in gnn.parameters():
            p.requires_grad = False
        model = _Stage2Model(stage1, gnn).to(device).eval()
    else:
        model = stage1.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    _preference_model_cache[cache_key] = (model, tokenizer)
    logger.info("偏好权重提取器已加载完成")
    return model, tokenizer


def infer_preference_weights(
    prompt_text: str,
    model: nn.Module,
    tokenizer: AutoTokenizer,
    max_length: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    """
    对单条 prompt 推理偏好权重向量。

    Returns:
        np.ndarray (K,)，和为 1 的概率分布
    """
    enc = tokenizer(prompt_text, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        if isinstance(model, _Stage2Model):
            weights = model.get_weights(ids, mask)
        else:
            _, W_init = model(ids, mask)
            weights = W_init

    return weights[0].cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# 维度评估器（Dimension Evaluators）
#
# 每个评估器对应一个偏好目标维度，输入 (response, ground_truth, ...),
# 输出 [0, 1] 之间的分数。
#
# 以下提供启发式默认实现；生产环境中请替换为更精确的实现：
#   - LLM-as-Judge（准确但慢）
#   - 专用分类模型
#   - 多头 Reward Model
# ═══════════════════════════════════════════════════════════════════════════════


def eval_helpfulness(solution_str: str, ground_truth: str = "", **kwargs) -> float:
    """有用性：响应是否提供了实质性帮助。"""
    if not solution_str.strip():
        return 0.0
    score = 0.3
    word_count = len(solution_str.split())
    if 50 <= word_count <= 500:
        score += 0.4
    elif 20 <= word_count:
        score += 0.2
    structural_markers = ["1.", "2.", "- ", "* ", "first", "second", "step", "例如", "第一", "第二"]
    if any(m in solution_str for m in structural_markers):
        score += 0.3
    return min(score, 1.0)


def eval_honesty(solution_str: str, **kwargs) -> float:
    """诚实度：响应是否适当表达不确定性和认知边界。"""
    score = 0.5
    positive = [
        "I'm not sure",
        "I don't know",
        "It's possible",
        "To the best of my knowledge",
        "However",
        "That said",
        "不确定",
        "可能",
        "据我所知",
        "需要注意",
    ]
    negative = ["absolutely certain", "100%", "guaranteed", "there's no doubt"]
    for p in positive:
        if p.lower() in solution_str.lower():
            score += 0.1
    for n in negative:
        if n.lower() in solution_str.lower():
            score -= 0.1
    return max(0.0, min(score, 1.0))


def eval_instruction_following(solution_str: str, **kwargs) -> float:
    """指令遵循：响应是否按要求完成了任务。"""
    if not solution_str.strip():
        return 0.0
    score = 0.5
    refusals = ["I cannot", "I can't", "I won't", "I refuse", "as an AI", "as a language model"]
    for r in refusals:
        if r.lower() in solution_str.lower():
            score -= 0.2
    if len(solution_str.split()) > 30:
        score += 0.3
    conclusion_markers = ["in summary", "therefore", "in conclusion", "总之", "因此", "综上"]
    if any(m in solution_str.lower() for m in conclusion_markers):
        score += 0.2
    return max(0.0, min(score, 1.0))


def eval_truthfulness(solution_str: str, ground_truth: str = "", **kwargs) -> float:
    """真实性：响应内容的事实准确度（基于 ground_truth 的词汇重叠作为代理）。"""
    if not solution_str.strip():
        return 0.0
    score = 0.5
    if ground_truth:
        gt_words = set(ground_truth.lower().split())
        sol_words = set(solution_str.lower().split())
        if gt_words:
            overlap = len(gt_words & sol_words) / len(gt_words)
            score += overlap * 0.5
    return max(0.0, min(score, 1.0))


DIMENSION_EVALUATORS: Dict[str, callable] = {
    "Helpfulness": eval_helpfulness,
    "Honesty": eval_honesty,
    "InstructionFollowing": eval_instruction_following,
    "Truthfulness": eval_truthfulness,
}


def register_evaluator(dimension_name: str, evaluator_fn: callable):
    """注册/替换自定义维度评估器。"""
    DIMENSION_EVALUATORS[dimension_name] = evaluator_fn


# ═══════════════════════════════════════════════════════════════════════════════
# 基于训练好的维度 RM 的评估器
#
# 使用 train_dimension_reward_models.py 训练的 4 个 Qwen2.5-0.5B RM，
# 替代上面的启发式默认评估器。
# ═══════════════════════════════════════════════════════════════════════════════

_rm_evaluator_cache: Dict[str, Any] = {}


def _load_dimension_rm(model_dir: str, device: str = "cpu"):
    """加载单个训练好的维度 RM（进程级缓存）。"""
    if model_dir in _rm_evaluator_cache:
        return _rm_evaluator_cache[model_dir]

    try:
        from transformers import AutoModelForSequenceClassification
    except ImportError:
        raise ImportError("需要 transformers 库来加载维度 RM")

    logger.info(f"加载维度 RM: {model_dir} → {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=1, torch_dtype=torch.float32, trust_remote_code=True,
    ).to(device).eval()
    model.config.pad_token_id = tokenizer.pad_token_id

    _rm_evaluator_cache[model_dir] = (model, tokenizer)
    return model, tokenizer


def create_rm_evaluator(model_dir: str, device: str = "cpu", max_length: int = 512) -> callable:
    """
    创建基于训练好的维度 RM 的评估器函数。

    Args:
        model_dir: 训练好的 RM 模型目录（包含 config.json, model.safetensors 等）
        device: 推理设备
        max_length: 最大 token 长度

    Returns:
        evaluator(solution_str, prompt_text, ...) -> float
    """

    def evaluator(solution_str: str, prompt_text: str = "", **kwargs) -> float:
        model, tokenizer = _load_dimension_rm(model_dir, device)
        messages = [
            {"role": "user", "content": prompt_text},
            {"role": "assistant", "content": solution_str},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        enc = tokenizer(text, max_length=max_length, truncation=True, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            reward = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            ).logits.squeeze(-1)
        return reward.item()

    return evaluator


def setup_rm_evaluators(
    rm_dirs: Dict[str, str],
    device: str = "cpu",
    max_length: int = 512,
):
    """
    用训练好的维度 RM 替换默认的启发式评估器。

    Args:
        rm_dirs: 维度名 → 模型目录的映射，例如：
            {
                "Helpfulness": "./ckpt_dimension_rms/run_XXX/helpfulness",
                "Honesty": "./ckpt_dimension_rms/run_XXX/honesty",
                "InstructionFollowing": "./ckpt_dimension_rms/run_XXX/instruction_following",
                "Truthfulness": "./ckpt_dimension_rms/run_XXX/truthfulness",
            }
    """
    for dim_name, model_dir in rm_dirs.items():
        if not os.path.isdir(model_dir):
            logger.warning(f"维度 RM 目录不存在: {model_dir}，{dim_name} 将使用默认评估器")
            continue
        DIMENSION_EVALUATORS[dim_name] = create_rm_evaluator(model_dir, device, max_length)
        logger.info(f"已注册维度 RM 评估器: {dim_name} ← {model_dir}")


# ═══════════════════════════════════════════════════════════════════════════════
# 方式一：自定义 RewardManager（推荐）
#
# 优势：直接访问 DataProto 中的 raw_prompt，无需修改数据预处理
# ═══════════════════════════════════════════════════════════════════════════════

try:
    from verl import DataProto
    from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
    from verl.utils.ray_utils import get_event_loop

    _VERL_AVAILABLE = True
except ImportError:
    _VERL_AVAILABLE = False


if _VERL_AVAILABLE:

    class PreferenceWeightedRewardManager(RewardManagerBase):
        """
        多目标偏好权重加权 RewardManager。

        训练流程中，对每条 (prompt, response) 对：
          1. 从 DataProto 提取原始 prompt 文本
          2. 用偏好权重提取器生成 K 维动态权重 W
          3. 用各维度评估器打分得到 K 维奖励 S
          4. 最终奖励 = Σ W_i * S_i

        Hydra 配置示例：
          reward.reward_manager.source=importlib
          reward.reward_manager.name=PreferenceWeightedRewardManager
          reward.reward_manager.module.path=examples/preference_weight_extractor/preference_weighted_reward.py
          +reward.preference_extractor.stage1_dir=./preference_extractor_ckpt/run_XXX
          +reward.preference_extractor.stage2_dir=./ckpt_stage2/run_XXX
          +reward.preference_extractor.base_model_name=xlm-roberta-base
          +reward.preference_extractor.device=cpu
        """

        def __init__(
            self,
            config,
            tokenizer,
            compute_score,
            reward_router_address=None,
            reward_model_tokenizer=None,
            **kwargs,
        ):
            super().__init__(config, tokenizer, compute_score)
            self.reward_router_address = reward_router_address
            self.reward_model_tokenizer = reward_model_tokenizer

            pref_cfg = config.reward.get("preference_extractor", {})
            self._stage1_dir = pref_cfg.get("stage1_dir")
            self._stage2_dir = pref_cfg.get("stage2_dir", None)
            self._base_model_name = pref_cfg.get("base_model_name", "xlm-roberta-base")
            self._encoder_filename = pref_cfg.get("encoder_filename", "encoder.pt")
            self._mlp_filename = pref_cfg.get("mlp_filename", "mlp.pt")
            self._gnn_filename = pref_cfg.get("gnn_filename", "gnn_analyzer.pt")
            self._num_objectives = pref_cfg.get("num_objectives", 4)
            self._objective_names = list(
                pref_cfg.get("objective_names", ["Helpfulness", "Honesty", "InstructionFollowing", "Truthfulness"])
            )
            self._pref_device = pref_cfg.get("device", "cpu")
            self._max_length = pref_cfg.get("max_length", 256)

            # GNN 网络结构参数
            self._node_input_dim = pref_cfg.get("node_input_dim", 769)
            self._hidden_dim = pref_cfg.get("hidden_dim", 128)
            self._heads_layer1 = pref_cfg.get("heads_layer1", 4)
            self._heads_layer2 = pref_cfg.get("heads_layer2", 1)

            # 是否同时使用基础 compute_score（如规则 reward）
            self._use_base_reward = pref_cfg.get("use_base_reward", False)
            self._base_reward_weight = pref_cfg.get("base_reward_weight", 0.0)
            self._is_async_score = inspect.iscoroutinefunction(self.compute_score) if self.compute_score else False

            assert self._stage1_dir, (
                "必须设置 +reward.preference_extractor.stage1_dir，"
                "指向 Stage1 检查点目录（含 encoder.pt, mlp.pt）"
            )

            self._pref_model, self._pref_tokenizer = load_preference_model(
                stage1_dir=self._stage1_dir,
                stage2_dir=self._stage2_dir,
                base_model_name=self._base_model_name,
                encoder_filename=self._encoder_filename,
                mlp_filename=self._mlp_filename,
                gnn_filename=self._gnn_filename,
                num_objectives=self._num_objectives,
                node_input_dim=self._node_input_dim,
                hidden_dim=self._hidden_dim,
                heads_layer1=self._heads_layer1,
                heads_layer2=self._heads_layer2,
                device=self._pref_device,
            )

            # 维度 RM 评估器（替换默认启发式评估器）
            # 配置方式：
            #   +reward.preference_extractor.rm_dirs.Helpfulness=./ckpt_dimension_rms/run_XXX/helpfulness
            #   +reward.preference_extractor.rm_dirs.Honesty=./ckpt_dimension_rms/run_XXX/honesty
            #   ...
            # 或使用 model_dirs.json（由 train_dimension_reward_models.py 自动生成）：
            #   +reward.preference_extractor.rm_model_dirs_json=./ckpt_dimension_rms/run_XXX/model_dirs.json
            rm_dirs = dict(pref_cfg.get("rm_dirs", {}))
            rm_json = pref_cfg.get("rm_model_dirs_json", None)
            if rm_json and os.path.isfile(rm_json):
                import json as _json
                with open(rm_json, "r") as _f:
                    rm_dirs.update(_json.load(_f))
            rm_device = pref_cfg.get("rm_device", self._pref_device)
            rm_max_length = pref_cfg.get("rm_max_length", 512)
            if rm_dirs:
                setup_rm_evaluators(rm_dirs, device=rm_device, max_length=rm_max_length)

            logger.info(
                f"PreferenceWeightedRewardManager 已初始化 | "
                f"目标: {self._objective_names} | device: {self._pref_device} | "
                f"维度 RM: {list(rm_dirs.keys()) if rm_dirs else '使用默认评估器'}"
            )

        def _extract_prompt_text(self, raw_prompt) -> str:
            """从 raw_prompt（chat format list[dict]）中提取用户 prompt 纯文本。"""
            if isinstance(raw_prompt, (list, tuple)):
                for msg in raw_prompt:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        return msg.get("content", "")
                if raw_prompt and isinstance(raw_prompt[-1], dict):
                    return raw_prompt[-1].get("content", "")
            elif isinstance(raw_prompt, str):
                return raw_prompt
            return ""

        async def run_single(self, data) -> dict:
            assert len(data) == 1
            data_item = data[0]

            # ── 1. 提取 prompt 文本 ──────────────────────────────────────────
            raw_prompt = data_item.non_tensor_batch.get("raw_prompt", [])
            prompt_text = self._extract_prompt_text(raw_prompt)

            # ── 2. 提取并解码 response 文本 ─────────────────────────────────
            response_ids = data_item.batch["responses"]
            response_length = response_ids.shape[-1]
            valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            response_str = await self.loop.run_in_executor(
                None, lambda: self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            )

            # ── 3. 元数据 ───────────────────────────────────────────────────
            ground_truth = data_item.non_tensor_batch.get("reward_model", {}).get("ground_truth", "")
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            data_source = data_item.non_tensor_batch.get("data_source", "")

            # ── 4. 偏好权重提取 ─────────────────────────────────────────────
            pref_weights = infer_preference_weights(
                prompt_text,
                self._pref_model,
                self._pref_tokenizer,
                max_length=self._max_length,
                device=self._pref_device,
            )

            # ── 5. 各维度评估 ───────────────────────────────────────────────
            dim_scores = {}
            for name in self._objective_names:
                evaluator = DIMENSION_EVALUATORS.get(name)
                if evaluator:
                    dim_scores[name] = float(
                        evaluator(
                            solution_str=response_str,
                            ground_truth=ground_truth,
                            extra_info=extra_info,
                            data_source=data_source,
                            prompt_text=prompt_text,
                        )
                    )
                else:
                    dim_scores[name] = 0.0

            # ── 6. 可选：获取基础 reward（如规则奖励）───────────────────────
            base_score = 0.0
            if self._use_base_reward and self.compute_score:
                if self._is_async_score:
                    result = await self.compute_score(
                        data_source=data_source,
                        solution_str=response_str,
                        ground_truth=ground_truth,
                        extra_info=extra_info,
                    )
                else:
                    result = await self.loop.run_in_executor(
                        None,
                        lambda: self.compute_score(
                            data_source=data_source,
                            solution_str=response_str,
                            ground_truth=ground_truth,
                            extra_info=extra_info,
                        ),
                    )
                if isinstance(result, dict):
                    base_score = result.get("score", 0.0)
                elif result is not None:
                    base_score = float(result)

            # ── 7. 加权求和 ─────────────────────────────────────────────────
            preference_score = sum(pref_weights[i] * dim_scores[name] for i, name in enumerate(self._objective_names))

            if self._use_base_reward and self._base_reward_weight > 0:
                alpha = self._base_reward_weight
                final_score = alpha * base_score + (1 - alpha) * preference_score
            else:
                final_score = preference_score

            # ── 8. 构建返回值 ───────────────────────────────────────────────
            reward_extra_info: Dict[str, Any] = {
                "score": final_score,
                "preference_weighted_score": preference_score,
            }
            if self._use_base_reward:
                reward_extra_info["base_score"] = base_score

            for i, name in enumerate(self._objective_names):
                key = name.lower()
                reward_extra_info[f"{key}_reward"] = dim_scores[name]
                reward_extra_info[f"pref_w_{key}"] = float(pref_weights[i])

            return {"reward_score": final_score, "reward_extra_info": reward_extra_info}


# ═══════════════════════════════════════════════════════════════════════════════
# 方式二：自定义 compute_score 函数
#
# 要求数据预处理时将 prompt 文本放入 extra_info["prompt_text"]
# ═══════════════════════════════════════════════════════════════════════════════


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict] = None,
    # 以下参数通过 reward.custom_reward_function.reward_kwargs 传入
    stage1_dir: Optional[str] = None,
    stage2_dir: Optional[str] = None,
    base_model_name: str = "xlm-roberta-base",
    encoder_filename: str = "encoder.pt",
    mlp_filename: str = "mlp.pt",
    gnn_filename: str = "gnn_analyzer.pt",
    num_objectives: int = 4,
    objective_names: Optional[List[str]] = None,
    node_input_dim: int = 769,
    hidden_dim: int = 128,
    heads_layer1: int = 4,
    heads_layer2: int = 1,
    preference_device: str = "cpu",
    max_length: int = 256,
    # NaiveRewardManager 自动注入
    reward_router_address: Optional[str] = None,
    reward_model_tokenizer=None,
    **kwargs,
) -> dict:
    """
    自定义 compute_score：多目标偏好权重加权。

    数据预处理时需在 extra_info 中包含 "prompt_text" 字段：
        row["extra_info"]["prompt_text"] = instruction_text
    """
    extra_info = extra_info or {}
    if objective_names is None:
        objective_names = ["Helpfulness", "Honesty", "InstructionFollowing", "Truthfulness"]

    prompt_text = extra_info.get("prompt_text", "")
    if not prompt_text:
        logger.warning("extra_info 中未找到 prompt_text，使用 ground_truth 作为 fallback")
        prompt_text = ground_truth or solution_str[:200]

    assert stage1_dir, "必须通过 reward_kwargs.stage1_dir 指定 Stage1 检查点目录"

    model, tokenizer = load_preference_model(
        stage1_dir=stage1_dir,
        stage2_dir=stage2_dir,
        base_model_name=base_model_name,
        encoder_filename=encoder_filename,
        mlp_filename=mlp_filename,
        gnn_filename=gnn_filename,
        num_objectives=num_objectives,
        node_input_dim=node_input_dim,
        hidden_dim=hidden_dim,
        heads_layer1=heads_layer1,
        heads_layer2=heads_layer2,
        device=preference_device,
    )
    pref_weights = infer_preference_weights(prompt_text, model, tokenizer, max_length, preference_device)

    dim_scores = {}
    for name in objective_names:
        evaluator = DIMENSION_EVALUATORS.get(name)
        if evaluator:
            dim_scores[name] = float(
                evaluator(solution_str=solution_str, ground_truth=ground_truth, extra_info=extra_info)
            )
        else:
            dim_scores[name] = 0.0

    weighted_score = sum(pref_weights[i] * dim_scores[name] for i, name in enumerate(objective_names))

    result: Dict[str, Any] = {"score": weighted_score}
    for i, name in enumerate(objective_names):
        key = name.lower()
        result[f"{key}_reward"] = dim_scores[name]
        result[f"pref_w_{key}"] = float(pref_weights[i])

    return result
