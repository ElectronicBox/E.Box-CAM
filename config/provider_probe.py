"""Select the best execution provider in the bundled runtime."""

from __future__ import annotations

import importlib.util

import onnxruntime


available = set(onnxruntime.get_available_providers())
if (
    "TensorrtExecutionProvider" in available
    and importlib.util.find_spec("tensorrt") is not None
):
    print("tensorrt")
elif "CUDAExecutionProvider" in available:
    print("cuda")
else:
    print("cpu")
