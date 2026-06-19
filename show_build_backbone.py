import sys
import inspect

sys.path.append("DeepfakeBench")

from training.detectors.ucf_detector import UCFDetector

print(inspect.getsource(UCFDetector.build_backbone))