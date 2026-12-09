"""Experiments that make ML evaluation mistakes inspectable."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ml-failure-lab")
except PackageNotFoundError:
    __version__ = "0+unknown"
