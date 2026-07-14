import sys
import os

# Ensure the package is importable without installing (for pytest).
_pkg = os.path.join(os.path.dirname(__file__), "..")
if _pkg not in sys.path:
    sys.path.insert(0, os.path.abspath(_pkg))
