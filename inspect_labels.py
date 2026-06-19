import yaml

with open(
    "DeepfakeBench/training/config/detector/ucf.yaml",
    "r",
    encoding="utf-8"
) as f:
    config = yaml.safe_load(f)

print(config["label_dict"])