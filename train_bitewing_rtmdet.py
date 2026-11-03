
from pathlib import Path
from mmengine.config import Config
from mmengine.runner import Runner

config_path = Path("configs/rtmdet/rtmdet_tiny_bitewing.py")
checkpoint_path = Path(
    "runs/mmrotate/rtmdet_tiny_bitewing/epoch_1.pth"
)

if not config_path.exists():
    raise FileNotFoundError(f"Config not found: {config_path}")

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path}"
    )

cfg = Config.fromfile(str(config_path))

# Resume from the saved epoch-1 checkpoint.
cfg.load_from = str(checkpoint_path.resolve())
cfg.resume = True

print("Resuming bitewing RTMDet training")
print("Checkpoint:", cfg.load_from)
print("Total epochs:", cfg.train_cfg.max_epochs)
print("Classes:", cfg.model.bbox_head.num_classes)

runner = Runner.from_cfg(cfg)
runner.train()
