#!/bin/bash
# ============================================================================
# GRPO + 多目标偏好权重加权奖励训练脚本 (4 维度 RM 版)
#
# 使用方式：
#   bash examples/preference_weight_extractor/run_grpo_preference_weighted.sh
#
# 前置条件：
#   1. 已运行 python examples/data_preprocess/ultrafeedback.py 生成数据
#   2. 已训练 Stage1 权重提取器 (encoder.pt, mlp.pt)
#   3. (可选) 已训练 Stage2 GNN 分析器 (gnn_analyzer.pt)
#   4. 已训练 4 个维度 RM (train_dimension_reward_models.py)
#
# 核心机制：
#   - 偏好权重提取器：根据 prompt 动态生成 K=4 维偏好权重
#   - 4 个维度 RM：分别对 Helpfulness/Honesty/InstructionFollowing/Truthfulness 打分
#   - 最终奖励 = Σ W_i * S_i（动态权重 × 维度 RM 分数）
# ============================================================================

set -x

# ─── 数据路径 ───────────────────────────────────────────────────────────────
train_files=data/ultrafeedback/rl/train.parquet
val_files=data/ultrafeedback/rl/val.parquet

# ─── 偏好权重提取器检查点路径 ──────────────────────────────────────────────
STAGE1_DIR="${STAGE1_DIR:-./preference_extractor_ckpt}"
STAGE2_DIR="${STAGE2_DIR:-./ckpt_stage2/run_20260413_224048}"

# ─── 维度 RM 检查点路径 ──────────────────────────────────────────────────
# 方式 A：使用 model_dirs.json（由 train_dimension_reward_models.py 自动生成）
RM_DIRS_JSON="${RM_DIRS_JSON:-./ckpt_dimension_rms/run_XXXXXXXX_XXXXXX/model_dirs.json}"

# 方式 B：逐个指定（优先级高于 model_dirs.json 中的同名项）
# RM_HELPFULNESS="./ckpt_dimension_rms/run_XXX/helpfulness"
# RM_HONESTY="./ckpt_dimension_rms/run_XXX/honesty"
# RM_INST_FOLLOW="./ckpt_dimension_rms/run_XXX/instruction_following"
# RM_TRUTHFULNESS="./ckpt_dimension_rms/run_XXX/truthfulness"

# ─── 脚本自身的绝对路径（用于 module.path） ─────────────────────────────────
PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
REWARD_MODULE_PATH="$PROJECT_DIR/examples/preference_weight_extractor/preference_weighted_reward.py"

# ─── 构造维度 RM 相关的 Hydra 覆盖参数 ────────────────────────────────────
RM_OVERRIDES=""
if [ -n "$RM_DIRS_JSON" ] && [ -f "$RM_DIRS_JSON" ]; then
    RM_OVERRIDES="$RM_OVERRIDES +reward.preference_extractor.rm_model_dirs_json=$RM_DIRS_JSON"
fi
# 逐维度覆盖（如果设置了环境变量）
if [ -n "$RM_HELPFULNESS" ]; then
    RM_OVERRIDES="$RM_OVERRIDES +reward.preference_extractor.rm_dirs.Helpfulness=$RM_HELPFULNESS"
fi
if [ -n "$RM_HONESTY" ]; then
    RM_OVERRIDES="$RM_OVERRIDES +reward.preference_extractor.rm_dirs.Honesty=$RM_HONESTY"
fi
if [ -n "$RM_INST_FOLLOW" ]; then
    RM_OVERRIDES="$RM_OVERRIDES +reward.preference_extractor.rm_dirs.InstructionFollowing=$RM_INST_FOLLOW"
fi
if [ -n "$RM_TRUTHFULNESS" ]; then
    RM_OVERRIDES="$RM_OVERRIDES +reward.preference_extractor.rm_dirs.Truthfulness=$RM_TRUTHFULNESS"
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=256 \
    data.prompt_key=prompt \
    data.return_raw_chat=True \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    reward.num_workers=4 \
    reward.reward_model.enable=False \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=PreferenceWeightedRewardManager \
    reward.reward_manager.module.path="$REWARD_MODULE_PATH" \
    +reward.preference_extractor.stage1_dir="$STAGE1_DIR" \
    +reward.preference_extractor.stage2_dir="$STAGE2_DIR" \
    +reward.preference_extractor.base_model_name=xlm-roberta-base \
    +reward.preference_extractor.num_objectives=4 \
    '+reward.preference_extractor.objective_names=["Helpfulness","Honesty","InstructionFollowing","Truthfulness"]' \
    +reward.preference_extractor.device=cpu \
    +reward.preference_extractor.max_length=256 \
    +reward.preference_extractor.rm_device=cpu \
    +reward.preference_extractor.rm_max_length=512 \
    +reward.preference_extractor.use_base_reward=False \
    $RM_OVERRIDES \
    algorithm.use_kl_in_reward=False \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_preference_weighted' \
    trainer.experiment_name='qwen2_5_3b_ultrafeedback_grpo_pref_weighted_rm' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=2 $@
