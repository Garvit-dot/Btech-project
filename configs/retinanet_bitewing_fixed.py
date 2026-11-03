
_base_ = r'C:\Users\LOQ\Documents\BtechProj\Btech-project\.venv_mmrotate\Lib\site-packages\mmdet\.mim\configs\retinanet\retinanet_r50_fpn_1x_coco.py'

data_root = 'data/bitewing_dataset/'
classes = ('E0', 'E1', 'E2', 'E3', 'E4', 'N1', 'N2', 'N3')

model = dict(
    bbox_head=dict(num_classes=8)
)

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='images/train/'),
        metainfo=dict(classes=classes)
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='images/val/'),
        metainfo=dict(classes=classes)
    )
)

test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=data_root + 'annotations/instances_val.json'
)
test_evaluator = val_evaluator

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=50,
    val_interval=1
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=500
    ),
    dict(
        type='MultiStepLR',
        begin=0,
        end=50,
        by_epoch=True,
        milestones=[35, 45],
        gamma=0.1
    )
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
        rule='greater'
    ),
    logger=dict(type='LoggerHook', interval=10)
)

work_dir = 'runs/mmrotate/retinanet_bitewing'

# Stability fixes
optim_wrapper = dict(
    optimizer=dict(lr=0.001),
    clip_grad=dict(max_norm=35, norm_type=2)
)

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=30,
    val_interval=1
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=200
    ),
    dict(
        type='MultiStepLR',
        begin=0,
        end=30,
        by_epoch=True,
        milestones=[21, 27],
        gamma=0.1
    )
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
        rule='greater'
    ),
    logger=dict(type='LoggerHook', interval=10)
)

work_dir = 'runs/mmrotate/retinanet_bitewing_fixed'
