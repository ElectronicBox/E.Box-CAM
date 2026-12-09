#!/usr/bin/env python3

import os
import sys

# Remove script directory (modules/) from sys.path to avoid shadowing standard library modules (e.g. typing.py)
script_dir = os.path.dirname(os.path.abspath(__file__))
while script_dir in sys.path:
    sys.path.remove(script_dir)

# Ensure project root (parent of modules/) is at the front of sys.path
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Add project root and ffmpeg-bin to PATH so bundled binaries are found
os.environ["PATH"] = (
    project_root
    + os.pathsep
    + os.path.join(project_root, "ffmpeg-bin")
    + os.pathsep
    + os.environ.get("PATH", "")
)

# On Windows, register NVIDIA CUDA DLL directories so onnxruntime-gpu can
# find cuDNN/cublas. Python 3.8+ ignores PATH for extension-module native deps —
# os.add_dll_directory() is required. Also keep PATH for child processes/ffmpeg.
if sys.platform == "win32":
    _site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
    _candidate_dirs = []
    _torch_lib = os.path.join(_site_packages, "torch", "lib")
    if os.path.isdir(_torch_lib):
        _candidate_dirs.append(_torch_lib)
    _nvidia_dir = os.path.join(_site_packages, "nvidia")
    if os.path.isdir(_nvidia_dir):
        for _pkg in os.listdir(_nvidia_dir):
            _bin_dir = os.path.join(_nvidia_dir, _pkg, "bin")
            if os.path.isdir(_bin_dir):
                _candidate_dirs.append(_bin_dir)
    for _d in _candidate_dirs:
        os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
        try:
            os.add_dll_directory(_d)
        except (OSError, AttributeError):
            pass

    # On Windows, register OpenVINO DLL directories so onnxruntime's
    # OpenVINOExecutionProvider can find openvino.dll if present.
    try:
        from onnxruntime.tools.add_openvino_win_libs import (  # type: ignore[import-untyped]  # noqa: E501
            add_openvino_libs_to_path,
        )
        add_openvino_libs_to_path()
    except (ImportError, FileNotFoundError):
        pass
    except SystemExit as exc:
        print(
            f"[startup] OpenVINO DLL registration skipped: {exc}",
            flush=True,
        )

# On Linux, pre-load NVIDIA shared libraries if shipped inside venv
if sys.platform.startswith("linux"):
    import ctypes
    import glob
    _py_lib = f"python{sys.version_info.major}.{sys.version_info.minor}"
    _site_packages_candidates = [
        os.path.join(sys.prefix, "lib", _py_lib, "site-packages"),
    ]
    for _sp in _site_packages_candidates:
        _nvidia_dir = os.path.join(_sp, "nvidia")
        if not os.path.isdir(_nvidia_dir):
            continue
        for _pkg in os.listdir(_nvidia_dir):
            _lib_dir = os.path.join(_nvidia_dir, _pkg, "lib")
            if not os.path.isdir(_lib_dir):
                continue
            _ldp = os.environ.get("LD_LIBRARY_PATH", "")
            if _lib_dir not in _ldp.split(os.pathsep):
                os.environ["LD_LIBRARY_PATH"] = (
                    _lib_dir + (os.pathsep + _ldp if _ldp else "")
                )
            for _so in sorted(glob.glob(os.path.join(_lib_dir, "lib*.so*"))):
                try:
                    ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
        break

from modules import platform_info
platform_info.print_banner()

from modules import core

if __name__ == '__main__':
    core.run()