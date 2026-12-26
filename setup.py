import sys

import numpy as np
from setuptools import Extension, setup

if sys.platform == "win32":
    extra_compile_args = ["/O2"]
else:
    extra_compile_args = ["-O3", "-Wall", "-Wextra"]

ext_modules = [
    Extension(
        "aspired._extraction",
        sources=["src/aspired/_extraction.c"],
        include_dirs=[np.get_include()],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        extra_compile_args=extra_compile_args,
        optional=False,
    )
]

setup(ext_modules=ext_modules)
