"""Loader and automatic CMake+nanobind builder for the C++20 `_mada_cpp` engine."""
import importlib
import os
import subprocess
import sys

try:
    import fcntl
except ImportError:      # Windows: no lock, builds are not started from several processes there
    fcntl = None

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def load_mada_cpp():
    """Import `_mada_cpp`, compiling the C++20 nanobind extension via CMake on first run, and again when a source in
    `cpp/` is newer than the built module (after a pull)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    cpp_dir = os.path.join(HERE, "cpp")

    def fresh():
        built = [os.path.join(HERE, f) for f in os.listdir(HERE) if f.startswith("_mada_cpp.") and not f.endswith(".pyi")]
        sources = [os.path.join(cpp_dir, f) for f in os.listdir(cpp_dir) if os.path.isfile(os.path.join(cpp_dir, f))]
        return bool(built) and max(map(os.path.getmtime, sources)) <= min(map(os.path.getmtime, built))

    stale = not fresh()
    if not stale:
        try:
            return importlib.import_module("_mada_cpp")
        except ImportError:
            pass

    build_dir = os.path.join(REPO_ROOT, "build", "mada_cpp")
    os.makedirs(build_dir, exist_ok=True)
    # one build at a time when several processes start together; the others import what it built
    lock = open(os.path.join(build_dir, "build.lock"), "w")
    if fcntl is not None:
        fcntl.flock(lock, fcntl.LOCK_EX)
    if stale and fresh():
        lock.close()
        return importlib.import_module("_mada_cpp")

    cmd_cfg = [
        "cmake",
        "-S", cpp_dir,
        "-B", build_dir,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    # Use local Eigen/CGAL/Boost headers if available in environment
    site_eigen = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", "include", "eigen3")
    if os.path.isdir(site_eigen):
        cmd_cfg.append(f"-DEIGEN3_INCLUDE_DIR={site_eigen}")
    sibling_cgal = os.path.abspath(os.path.join(REPO_ROOT, "..", "compas_cgal", "external", "cgal", "include"))
    if os.path.isdir(sibling_cgal):
        cmd_cfg.append(f"-DCGAL_INCLUDE_DIR={sibling_cgal}")
    sibling_boost = os.path.abspath(os.path.join(REPO_ROOT, "..", "compas_cgal", "external", "boost"))
    if os.path.isdir(sibling_boost):
        cmd_cfg.append(f"-DBOOST_INCLUDE_DIR={sibling_boost}")

    subprocess.check_call(cmd_cfg)
    subprocess.check_call(["cmake", "--build", build_dir, "--parallel", str(os.cpu_count() or 4)])
    lock.close()
    return importlib.import_module("_mada_cpp")


_mada_cpp = load_mada_cpp()
