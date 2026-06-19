import yaml

with open(
    "DeepfakeBench/training/config/detector/ucf.yaml",
    "r",
    encoding="utf-8"
) as f:
    config = yaml.safe_load(f)

print("Resolution:", config["resolution"])
print("Mean:", config["mean"])
print("Std:", config["std"])