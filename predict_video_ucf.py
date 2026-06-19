import sys
import yaml
import cv2
import torch
import numpy as np

from PIL import Image
from torchvision import transforms

sys.path.append("DeepfakeBench")

from training.detectors.ucf_detector import UCFDetector


# =====================================
# CONFIG
# =====================================

VIDEO_PATH = "sample.mp4"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =====================================
# LOAD CONFIG
# =====================================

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

# =====================================
# LOAD MODEL
# =====================================

print("Loading UCF model...")

model = UCFDetector(config)

checkpoint = torch.load(
    "DeepfakeBench/training/weights/ucf_best.pth",
    map_location=DEVICE
)

model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

print("Model loaded.")

# =====================================
# TRANSFORM
# =====================================

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# =====================================
# EXTRACT FRAMES
# =====================================

cap = cv2.VideoCapture(VIDEO_PATH)

frames = []

count = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    count += 1

    if count % 4 != 0:
        continue

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(frame)

    tensor = transform(image)

    frames.append(tensor)

cap.release()

print("Frames used:", len(frames))

if len(frames) == 0:
    raise Exception("No frames extracted.")

# =====================================
# PREDICT
# =====================================

scores = []

with torch.no_grad():

    for frame in frames:

        frame = frame.unsqueeze(0).to(DEVICE)

        data_dict = {
            "image": frame,
            "label": torch.tensor([0]).to(DEVICE)
        }

        output = model(
            data_dict,
            inference=True
        )

        logits = output["cls"]

        probs = torch.softmax(
            logits,
            dim=1
        )

        fake_prob = probs[0][0].item()

        scores.append(fake_prob)

avg_fake = np.mean(scores)

print("\n====================")
print("Average Fake Score:", avg_fake)
print("====================\n")

if avg_fake > 0.5:
    print("Prediction: FAKE")
    print(f"Confidence: {avg_fake*100:.2f}%")
else:
    print("Prediction: REAL")
    print(f"Confidence: {(1-avg_fake)*100:.2f}%")




print("Raw logits:", logits)
print("Probabilities:", probs)

print("Class0:", probs[0][0].item())
print("Class1:", probs[0][1].item())