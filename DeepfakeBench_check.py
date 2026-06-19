import sys
sys.path.append("DeepfakeBench")

try:
    from training.detectors.ucf_detector import UCFDetector
    print("UCF import successful")
except Exception as e:
    print("IMPORT ERROR:")
    print(e)