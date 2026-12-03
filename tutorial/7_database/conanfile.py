import os
import sys

from conan import ConanFile
from conan.tools.cmake import CMakeDeps, CMakeToolchain

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from conan_defaults import milvus_sdk_requires


class Tutorial(ConanFile):
    settings = "os", "arch", "compiler", "build_type"

    def requirements(self):
        self.requires(milvus_sdk_requires())

    def generate(self):
        CMakeDeps(self).generate()
        CMakeToolchain(self).generate()
