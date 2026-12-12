"""Build one klein transformer FP8 engine from a given ONNX dir -> given engine name."""
import sys
from pathlib import Path

from build_klein_engines import STREAMING, build, transformer_profile

if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), transformer_profile, workspace_gb=14,
          streaming=STREAMING)
