import sys
import inspect

sys.path.append("DeepfakeBench")

from training.detectors.ucf_detector import UCFDetector

print("INIT SIGNATURE:\n")
print(inspect.signature(UCFDetector.__init__))