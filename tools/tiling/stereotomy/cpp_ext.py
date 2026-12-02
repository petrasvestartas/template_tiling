"""Loader and automatic CMake+nanobind builder for the C++23 `_stereotomy_cpp` engine (Laika kernel)."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def load_stereotomy_cpp(auto_build: bool = True):
    """Import `_stereotomy_cpp`, optionally compiling it via CMake+nanobind if not built yet."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        return importlib.import_module("_stereotomy_cpp")
    except ImportError:
        if not auto_build:
            raise

    cpp_dir = os.path.join(HERE, "cpp")
    build_dir = os.path.join(REPO_ROOT, "build", "stereotomy_cpp")
    os.makedirs(build_dir, exist_ok=True)

    cmd_cfg = [
        "cmake",
        "-S",
        cpp_dir,
        "-B",
        build_dir,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    # Use Ninja if available for fast parallel builds
    if os.system("command -v ninja >/dev/null 2>&1") == 0:
        cmd_cfg.extend(["-G", "Ninja"])

    # Reuse local laika_cpp / protobuf / absl checkouts if present
    local_laika = os.path.join(REPO_ROOT, "build", "_laika_ref", "laika_cpp")
    if os.path.isdir(local_laika):
        cmd_cfg.append(f"-DLAIKA_CPP_LOCAL={local_laika}")

    subprocess.check_call(cmd_cfg)
    subprocess.check_call(
        [
            "cmake",
            "--build",
            build_dir,
            "--target",
            "_stereotomy_cpp",
            "--parallel",
            str(os.cpu_count() or 4),
        ]
    )
    return importlib.import_module("_stereotomy_cpp")


def is_cpp_available() -> bool:
    """Return True if the compiled `_stereotomy_cpp` extension is importable."""
    try:
        load_stereotomy_cpp(auto_build=False)
        return True
    except ImportError:
        return False
