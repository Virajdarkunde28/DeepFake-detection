import cv2
import torch
import numpy as np

from PIL import Image
from transformers import pipeline


class DeepfakeDetector:

    def __init__(self):

        print("Loading AI model...")

        self.classifier = pipeline(
            "image-classification",
            model="dima806/deepfake_vs_real_image_detection",
            device=0 if torch.cuda.is_available() else -1
        )

        print("Model loaded successfully.")

    def extract_frames(
        self,
        video_path,
        num_frames=20
    ):

        cap = cv2.VideoCapture(video_path)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames == 0:
            cap.release()
            return []

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            num_frames,
            dtype=int
        )

        frames = []

        for idx in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                idx
            )

            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frames.append(frame)

        cap.release()

        return frames

    def predict_video(
        self,
        video_path
    ):

        frames = self.extract_frames(
            video_path
        )

        if len(frames) == 0:

            return {
                "result": "ERROR",
                "confidence": 0
            }

        fake_scores = []

        for frame in frames:

            image = Image.fromarray(frame)

            prediction = self.classifier(
                image
            )

            score = 0

            for item in prediction:

                label = item["label"].lower()

                if "fake" in label:
                    score = item["score"]

            fake_scores.append(score)

        average_fake = (
            sum(fake_scores)
            / len(fake_scores)
        )

        average_real = (
            1 - average_fake
        )

        if average_fake > average_real:

            result = "FAKE"
            confidence = average_fake * 100

        else:

            result = "REAL"
            confidence = average_real * 100

        return {
            "result": result,
            "confidence": round(
                confidence,
                2
            ),
            "fake_score": round(
                average_fake * 100,
                2
            ),
            "real_score": round(
                average_real * 100,
                2
            )
        }


if __name__ == "__main__":

    detector = DeepfakeDetector()

    result = detector.predict_video(
        "sample.mp4"
    )

    print(result)