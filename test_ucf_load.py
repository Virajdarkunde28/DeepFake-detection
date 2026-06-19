import sys
import yaml
import torch

sys.path.append("DeepfakeBench")

from training.detectors.ucf_detector import UCFDetector

with open(
    "DeepfakeBench/training/config/detector/ucf.yaml",
    "r",
    encoding="utf-8"
) as f:
    config = yaml.safe_load(f)

config["pretrained"] = (
    "DeepfakeBench/training/pretrained/"
    "xception-b5690688.pth"
)

print("Building model...")
model = UCFDetector(config)

print("Loading UCF checkpoint...")

checkpoint = torch.load(
    "DeepfakeBench/training/weights/ucf_best.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint)

print("MODEL LOADED SUCCESSFULLY")