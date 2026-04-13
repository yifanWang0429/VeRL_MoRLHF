#!/usr/bin/env bash
# GSM8K + GRPO 轻量示例：4 卡 + W&B 指标与（可选）验证样本表格
#
# 准备数据：
#   python examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k
#
# W&B（任选其一）：
#   export WANDB_API_KEY=...          # https://wandb.ai/authorize
#   export WANDB_ENTITY=your_team     # 可选，团队/用户名；不设则用默认 entity
#   wandb login
#
# 仅 W&B 走代理（不影响其它 HTTP）时可在下方命令中追加：
#   +trainer.wandb_proxy=http://127.0.0.1:7890
#
# 离线调试：
#   export WANDB_MODE=offline

set -euo pipefail
set -x

: "${CUDA_VISIBLE_DEVICES:=4,5,6,7}"
: "${DATA_HOME:=$HOME/data/gsm8k}"
: "${MODEL_PATH:=Qwen/Qwen2.5-0.5B-Instruct}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  trainer.val_before_train=False \
  data.train_files="${DATA_HOME}/train.parquet" \
  data.val_files="${DATA_HOME}/test.parquet" \
  data.train_batch_size=128 \
  data.val_batch_size=128 \
  data.max_prompt_length=512 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.use_remove_padding=False \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  algorithm.use_kl_in_reward=False \
  trainer.critic_warmup=0 \
  trainer.logger='["console","wandb"]' \
  trainer.project_name="${WANDB_PROJECT:-verl_grpo_gsm8k}" \
  trainer.experiment_name="${WANDB_RUN_NAME:-qwen2.5-0.5b-grpo-4gpu}" \
  trainer.log_val_generations="${LOG_VAL_GENERATIONS:-5}" \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.save_freq="${SAVE_FREQ:--1}" \
  trainer.test_freq=1 \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS:-3}" \
  trainer.total_epochs=30 \
  "$@"
