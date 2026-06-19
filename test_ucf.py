import torch

print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())

checkpoint = torch.load(
    "DeepfakeBench/training/weights/ucf_best.pth",
    map_location="cpu"
)

print(type(checkpoint))

if isinstance(checkpoint, dict):
    print("\nKeys:")
    print(checkpoint.keys()) 