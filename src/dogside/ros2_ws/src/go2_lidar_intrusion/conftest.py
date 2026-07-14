import os
import sys

# 让本包可被 import，无论从哪个 cwd 运行 pytest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
