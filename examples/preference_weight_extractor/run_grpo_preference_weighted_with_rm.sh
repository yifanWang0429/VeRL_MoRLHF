#!/bin/bash
# ============================================================================
# GRPO + RM + 多目标偏好权重训练脚本
#
# 与 run_grpo_preference_weighted.sh 的区别：
#   - 同时部署 Reward Model (Skywork-Reward) 提供基础质量评估
#   - 偏好权重加权分与 RM 分按比例混合：
#     final_score = α * RM_score + (1-α) * Σ w_i * dim_score_i
#
# 关键：必须设置 custom_reward_function.path 以强制流程走
# reward_manager.run_single（否则 RM 会绕过自定义 RewardManager）
#
# 使用方式：
#   bash examples/preference_weight_extractor/run_grpo_preference_weighted_with_rm.sh
# ============================================================================

set -x

train_files=data/ultrafeedback/rl/train.parquet
val_files=data/ultrafeedback/rl/val.parquet

STAGE1_DIR="${STAGE1_DIR:-./preference_extractor_ckpt/run_20260413_170923}"
STAGE2_DIR="${STAGE2_DIR:-./ckpt_stage2/run_20260413_180000}"

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
REWARD_MODULE_PATH="$PROJECT_DIR/examples/preference_weight_extractor/preference_weighted_reward.py"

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
    reward.reward_model.enable=True \
    reward.reward_model.model_path=Skywork/Skywork-Reward-Llama-3.1-8B \
    reward.reward_model.rollout.name=vllm \
    reward.reward_model.rollout.tensor_model_parallel_size=1 \
    reward.reward_model.rollout.gpu_memory_utilization=0.6 \
    reward.reward_model.rollout.prompt_length=4096 \
    reward.reward_model.rollout.response_length=2048 \
    reward.custom_reward_function.path="$REWARD_MODULE_PATH" \
    reward.custom_reward_function.name=compute_score \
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
    +reward.preference_extractor.use_base_reward=False \
    algorithm.use_kl_in_reward=False \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_preference_weighted' \
    trainer.experiment_name='qwen2_5_3b_ultrafeedback_grpo_pref_rm_mix' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=2 $@
