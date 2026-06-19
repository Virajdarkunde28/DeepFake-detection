import torch

ckpt = torch.load(
    "DeepfakeBench/training/weights/ucf_best.pth",
    map_location="cpu"
)

print(type(ckpt))

if isinstance(ckpt, dict):
    print("\nKeys:")
    print(ckpt.keys())