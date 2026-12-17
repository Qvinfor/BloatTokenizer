"""Bundle the same three releases in wheels and source distributions."""
import os
from pathlib import Path
from shutil import copyfile

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


def bundle(destination):
    root = Path(__file__).resolve().parent
    source = root / "artifacts"  # Unpacked source distribution
    if not source.exists():
        source = root.parent / "artifacts"
    for size in ("32k", "42k", "100k"):
        target = Path(destination) / size
        target.mkdir(parents=True, exist_ok=True)
        for name in ("vocab.json", "merges.txt", "tokenizer_config.json", "release_manifest.json"):
            copyfile(source / size / name, target / name)


class BuildPython(build_py):
    def run(self):
        super().run()
        bundle(Path(self.build_lib) / "curriculum_tokenizer" / "artifacts")


class SourceDist(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        bundle(Path(base_dir) / "artifacts")


windows = os.name == "nt"
setup(
    ext_modules=[Pybind11Extension(
        "curriculum_tokenizer._cpp_tokenizer",
        ["src/bindings.cpp", "src/tokenizer.cpp"],
        include_dirs=["include"],
        cxx_std=17,
        extra_compile_args=["/O2", "/DNDEBUG"] if windows else ["-O3", "-pthread"],
        extra_link_args=[] if windows else ["-pthread"],
    )],
    cmdclass={"build_ext": build_ext, "build_py": BuildPython, "sdist": SourceDist},
)
