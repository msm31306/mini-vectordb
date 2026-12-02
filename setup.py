import platform

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

flags = ["-O3", "-std=c++17", "-Wall", "-Wextra"]
if platform.machine() in ("x86_64", "AMD64"):
    flags += ["-mavx2", "-mfma"]  # SIMD path on Intel/AMD (Docker, CI); needs a 2013+ CPU

setup(
    ext_modules=[
        Pybind11Extension(
            "minivectordb._core",
            ["src/cpp/bindings.cpp"],
            include_dirs=["src/cpp"],
            extra_compile_args=flags,
            cxx_std=17,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
