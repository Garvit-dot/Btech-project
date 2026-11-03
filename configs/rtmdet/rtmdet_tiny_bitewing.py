
# RTMDet-tiny for Bitewing Dental Images
# MMDetection 3.0.0 / MMRotate 1.0.0rc1
# Horizontal Bounding Boxes (HBB), 8 classes

default_scope = 'mmdet'

custom_imports = dict(
    imports=['mmdet.models'],
    allow_failed_imports=False
)

# --------------------------------------------------
# Dataset configuration
# --------------------------------------------------

classes = (
    'E0', 'E1', 'E2', 'E3',
    'E4', 'N1', 'N2', 'N3'
)
num_classes = len(classes)

data_root = 'data/bitewing_dataset/'
metainfo = dict(classes=classes)
backend_args = None

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]


test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(
        type='Resize',
        scale=(640, 640),
        keep_ratio=True
    ),
    dict(
        type='LoadAnnotations',
        with_bbox=True
    ),
    dict(
        type='PackDetInputs',
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor'
        )
    )
]


# --------------------------------------------------
# RTMDet-tiny model
# --------------------------------------------------

model = dict(
    type='RTMDet',

    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[103.53, 116.28, 123.675],
        std=[57.375, 57.12, 58.395],
        bgr_to_rgb=False,
        pad_size_divisor=32
    ),

    backbone=dict(
        type='CSPNeXt',
        arch='P5',
        expand_ratio=0.5,
        deepen_factor=0.167,
        widen_factor=0.375,
        channel_attention=True,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU'),
        init_cfg=dict(
            type='Pretrained',
            prefix='backbone.',
            checkpoint=(
                'https://download.openmmlab.com/mmdetection/v3.0/'
                'rtmdet/cspnext-tiny_imagenet_600e.pth'
            )
        )
    ),

    neck=dict(
        type='CSPNeXtPAFPN',
        in_channels=[96, 192, 384],
        out_channels=96,
        num_csp_blocks=1,
        expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU')
    ),

    bbox_head=dict(
        type='RTMDetSepBNHead',
        num_classes=num_classes,
        in_channels=96,
        stacked_convs=2,
        feat_channels=96,

        anchor_generator=dict(
            type='MlvlPointGenerator',
            offset=0,
            strides=[8, 16, 32]
        ),

        bbox_coder=dict(type='DistancePointBBoxCoder'),

        loss_cls=dict(
            type='QualityFocalLoss',
            use_sigmoid=True,
            beta=2.0,
            loss_weight=1.0
        ),

        loss_bbox=dict(
            type='GIoULoss',
            loss_weight=2.0
        )
    ),

    train_cfg=dict(
        assigner=dict(
            type='DynamicSoftLabelAssigner',
            topk=13
        ),
        allowed_border=-1,
        pos_weight=-1,
        debug=False
    ),

    test_cfg=dict(
        nms_pre=30000,
        min_bbox_size=0,
        score_thr=0.001,
        nms=dict(
            type='nms',
            iou_threshold=0.65
        ),
        max_per_img=300
    )
)

# --------------------------------------------------
# Training dataloader
# --------------------------------------------------

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,

    sampler=dict(
        type='DefaultSampler',
        shuffle=True
    ),

    batch_sampler=None,

    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='images/train/'),
        metainfo=metainfo,
        filter_cfg=dict(
            filter_empty_gt=False,
            min_size=1
        ),
        pipeline=train_pipeline,
        backend_args=backend_args
    )
)

# --------------------------------------------------
# Validation dataloader
# --------------------------------------------------

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    drop_last=False,

    sampler=dict(
        type='DefaultSampler',
        shuffle=False
    ),

    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='images/val/'),
        metainfo=metainfo,
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args
    )
)

test_dataloader = val_dataloader

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val.json',
    metric='bbox',
    backend_args=backend_args
)

test_evaluator = val_evaluator

# --------------------------------------------------
# Optimizer and learning-rate schedule
# --------------------------------------------------

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,
        weight_decay=0.05
    ),
    clip_grad=dict(
        max_norm=35,
        norm_type=2
    )
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=100
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=0.000002,
        begin=0,
        end=50,
        by_epoch=True,
        convert_to_iter_based=True
    )
]

# --------------------------------------------------
# Training, validation and testing loops
# --------------------------------------------------

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=50,
    val_interval=1
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# --------------------------------------------------
# Runtime hooks
# --------------------------------------------------

default_hooks = dict(
    timer=dict(type='IterTimerHook'),

    logger=dict(
        type='LoggerHook',
        interval=10
    ),

    param_scheduler=dict(
        type='ParamSchedulerHook'
    ),

    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='coco/bbox_mAP',
        rule='greater',
        max_keep_ckpts=2
    ),

    sampler_seed=dict(
        type='DistSamplerSeedHook'
    )
)

env_cfg = dict(
    cudnn_benchmark=False,

    mp_cfg=dict(
        mp_start_method='spawn',
        opencv_num_threads=0
    ),

    dist_cfg=dict(backend='nccl')
)

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=[],
    name='visualizer'
)

log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True
)

log_level = 'INFO'

load_from = None
resume = False

# Separate from the IOPA experiments
work_dir = 'runs/mmrotate/rtmdet_tiny_bitewing'
