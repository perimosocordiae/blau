from setuptools import setup
from setuptools_rust import Binding, RustExtension

setup(
    name="blau",
    version="0.1.8",
    author="CJ Carey",
    packages=["blau"],
    zip_safe=False,
    rust_extensions=[
        RustExtension(
            "blau.blau", debug=False, binding=Binding.PyO3, features=["pyo3"]
        ),
    ],
    package_data={"blau": ["blau.pyi"]},
)
