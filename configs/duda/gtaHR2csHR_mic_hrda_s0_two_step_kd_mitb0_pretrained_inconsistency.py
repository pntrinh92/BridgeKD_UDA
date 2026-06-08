# ---------------------------------------------------------------
# Copyright (c) 2022 ETH Zurich, Lukas Hoyer. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ---------------------------------------------------------------

_base_ = [
    '../_base_/default_runtime.py',
    # DAFormer Network Architecture
    '../_base_/models/daformer_sepaspp_mitb0.py',
    # GTA->Cityscapes High-Resolution Data Loading
    '../_base_/datasets/uda_gtaHR_to_cityscapesHR_1024x1024.py',
    # DAFormer Self-Training
    '../_base_/uda/dacs_a999_fdthings.py',
    # AdamW Optimizer
    '../_base_/schedules/adamw.py',
    # Linear Learning Rate Warmup with Subsequent Linear Decay
    '../_base_/schedules/poly10warm.py'
]
# Random Seed
seed = 0
train_crop_size = (512, 512)
hr_crop_size = (256, 256)
max_iters = 40000
# HRDA Configuration
model = dict(
    type='HRDAEncoderDecoder',
    decode_head=dict(
        type='HRDAHead',
        single_scale_head='DAFormerHead',
        attention_classwise=True,
        hr_loss_weight=0.1),
    scales=[1, 0.5],
    hr_crop_size=hr_crop_size,
    feature_scale=0.5,
    crop_coord_divisible=8,
    hr_slide_inference=True,
    test_cfg=dict(
        mode='slide',
        batched_slide=False,
        stride=list(hr_crop_size),
        crop_size=list(train_crop_size)))
data = dict(
    train=dict(
        sync_crop_size=train_crop_size,
        rare_class_sampling=dict(
            min_pixels=3000, class_temp=0.01, min_crop_ratio=0.5),
        target=dict(crop_pseudo_margins=[15, 120, 15, 15]),
    ),
    workers_per_gpu=1,
    samples_per_gpu=1,
)
# MIC Parameters
uda = dict(
    kd_model="mit_b0",
    two_step=True,
    weighted_loss=True,
    dataset="gta2cs",
    ema_model="mit_b5",
    # Large teacher (MiT-B5): loaded from 'model.' keys of the pre-adaptation
    # checkpoint. Replace with the official MIC MiT-B5 HRDA checkpoint for best
    # quality if available.
    pretrained_ema="work_dirs/local-basic/260528_1707_gtaHR2csHR_mic_hrda_s2_kd_mitb0_10e4c/iter_20000.pth",
    # Small student (MiT-B0): loaded from 'kd_model.' keys of the same
    # pre-adaptation checkpoint.
    pretrained_kd="work_dirs/local-basic/260528_1707_gtaHR2csHR_mic_hrda_s2_kd_mitb0_10e4c/iter_20000.pth",

    # Apply masking to color-augmented target images
    mask_mode='separatetrgaug',
    # Use the same teacher alpha for MIC as for DAFormer
    # self-training (0.999)
    mask_alpha='same',
    # Use the same pseudo label confidence threshold for
    # MIC as for DAFormer self-training (0.968)
    mask_pseudo_threshold='same',
    # Equal weighting of MIC loss
    mask_lambda=1,
    # Use random patch masking with a patch size of 64x64
    # and a mask ratio of 0.7
    mask_generator=dict(
        type='block', mask_ratio=0.7, mask_block_size=64, _delete_=True))
# Optimizer Hyperparameters
optimizer_config = None
optimizer = dict(
    lr=3e-05,
    paramwise_cfg=dict(
        custom_keys=dict(
            head=dict(lr_mult=10.0),
            pos_block=dict(decay_mult=0.0),
            norm=dict(decay_mult=0.0))))
n_gpus = 1
gpu_model = 'NVIDIATITANRTX'
runner = dict(type='IterBasedRunner', max_iters=max_iters)
# Logging Configuration
checkpoint_config = dict(by_epoch=False, interval=max_iters, max_keep_ckpts=1)
evaluation = dict(interval=2000, metric='mIoU', efficient_test=True)
# Meta Information for Result Analysis
name = 'gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency'
exp = 'basic'
name_dataset = 'gtaHR2cityscapesHR_1024x1024'
name_architecture = 'hrda1-512-0.1_daformer_sepaspp_sl_mitb0'
name_encoder = 'mitb0'
name_decoder = 'hrda1-512-0.1_daformer_sepaspp_sl'
name_uda = 'dacs_a999_fdthings_rcs0.01-2.0_cpl2_m64-0.7-spta'
name_opt = 'adamw_3e-05_pmTrue_poly10warm_1x1_40k'

# For the other configurations used in the paper, please refer to experiment.py
