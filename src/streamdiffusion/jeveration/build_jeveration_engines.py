"""Build the Jeveration TensorRT engines from export_jeveration.py's ONNX (static shapes, strongly typed:
precisions come from the graph).

Env: JEV_ONNX_DIR, JEV_ENGINE_DIR, JEV_OPT_LEVEL (builder optimization level, default 5),
KLEIN_HW_COMPAT (none|ampere_plus|same_cc). Timing cache: <JEV_ENGINE_DIR>/jeveration.timing.cache.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ONNX = Path(os.environ.get("JEV_ONNX_DIR", "./onnx-jeveration"))
ENG = Path(os.environ.get("JEV_ENGINE_DIR", "./engine-jeveration"))
OPT_LEVEL = int(os.environ.get("JEV_OPT_LEVEL", "5"))
CACHE = ENG / "jeveration.timing.cache"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "klein"))
os.environ["KLEIN_ENGINE_DIR"] = str(ENG)
import tensorrt as trt  # noqa: E402
from build_klein_engines import _apply_hw_compat  # noqa: E402

LOG = trt.Logger(trt.Logger.WARNING)
TARGETS = {"decide": 10, "clip_text": 4, "decoder": 6}     # workspace GB
I2I_TARGETS = {"vision": 4, "source_decoder": 6, "decide_i2i": 10}
FP8_TARGETS = {"decide_fp8": 10, "decide_i2i_fp8": 10}


def build(name, workspace_gb):
    onnx_path, engine_path = ONNX / name / "model.onnx", ENG / f"{name}.engine"
    builder = trt.Builder(LOG)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, LOG)
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print("PARSE ERR:", parser.get_error(i))
        raise RuntimeError(f"{onnx_path}: onnx parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.builder_optimization_level = OPT_LEVEL
    _apply_hw_compat(config)
    cache = config.create_timing_cache(CACHE.read_bytes() if CACHE.exists() else b"")
    config.set_timing_cache(cache, ignore_mismatch=False)
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"{name}: engine build failed")
    engine_path.write_bytes(blob)
    CACHE.write_bytes(memoryview(config.get_timing_cache().serialize()))
    print(f"WROTE {engine_path} ({engine_path.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all", choices=["all", "t2i", "i2i", "fp8", *TARGETS, *I2I_TARGETS, *FP8_TARGETS])
    a = ap.parse_args()
    ENG.mkdir(parents=True, exist_ok=True)
    for name, ws in {**TARGETS, **I2I_TARGETS, **FP8_TARGETS}.items():
        group = "t2i" if name in TARGETS else "i2i" if name in I2I_TARGETS else "fp8"
        if a.which in (group, name) or (a.which == "all" and group != "fp8"):
            print(f"building {name} (opt level {OPT_LEVEL})")
            build(name, ws)
