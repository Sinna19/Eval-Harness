"""Unswayed: pressure-test policy-bound LLM agents across whole conversations."""

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("unswayed")
except PackageNotFoundError:  # running from a source checkout without install
    __version__ = "0.0.0+local"
