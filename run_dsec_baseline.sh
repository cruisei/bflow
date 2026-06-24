#!/bin/bash
export CC=/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-gcc
export CXX=/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-g++
export WANDB_MODE=offline

cd /home/zzy/projects/bflow

/home/zzy/miniforge3/envs/bflow/bin/python train.py \
  model=raft-spline dataset=dsec \
  dataset.path=/mnt/d/DSEC \
  hardware.gpus=0 hardware.num_workers=2 \
  training.batch_size=2 \
  +training.cycle_consistency_weight=0.0 \
  logging.only_numbers=true \
  logging.log_every_n_steps=500 \
  wandb.project_name=bflow_dsec wandb.group_name=baseline_l1 \
  +experiment/dsec/raft_spline=E_LU4_BD2_lowpyramid \
  > /tmp/dsec_baseline.log 2>&1
