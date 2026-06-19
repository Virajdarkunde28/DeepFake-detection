import sys
import yaml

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

print("SUCCESS")