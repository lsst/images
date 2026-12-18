# This file is part of lsst-images.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# Use of this source code is governed by a 3-clause BSD-style
# license that can be found in the LICENSE file.

"""Tests that the names that moved to tadpl can still be imported from
their old homes in this package.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from types import ModuleType

import pytest

# Each module of this package that stands in for a tadpl module, by the part
# of the name the two share.  The empty string is the package itself.
SHARED_MODULES = (
    "",
    "cells",
    "cli",
    "convolution_kernels",
    "describe",
    "diagram",
    "fields",
    "fits",
    "json",
    "ndf",
    "psfs",
    "schema_docs",
    "serialization",
    "tests",
    "utils",
)


# Names that tadpl exports but this package does not, keyed by the shared
# module that exports them. These were added to tadpl after the split, so they
# were never part of the interface of this package and need no shim. This list
# is fragile - tests break whenever a new symbol is added to tadpl - but much
# shorter than a full list of exported types, and hopefully we'll deprecate
# and remove these shims before the fragility has a chance to cause too much
# pain.
NOT_FORWARDED: dict[str, frozenset[str]] = {
    "": frozenset(
        {
            "Ellipse",
            "EllipseArray",
            "InvalidEllipseError",
            "InvalidRegionError",
        }
    ),
}


def _import(package: str, shared: str) -> ModuleType:
    return importlib.import_module(f"{package}.{shared}".rstrip("."))


def _exported(module: ModuleType) -> list[str]:
    """Return the names ``from module import *`` binds, leaving out any
    submodules: this package has modules of its own under the same names.
    """
    names = getattr(module, "__all__", None)
    if names is None:
        names = [name for name in vars(module) if not name.startswith("_")]
    return sorted(name for name in names if not isinstance(getattr(module, name), ModuleType))


@pytest.mark.parametrize("shared", SHARED_MODULES)
def test_moved_names_are_the_tadpl_objects(shared: str) -> None:
    """Everything a tadpl module exports is the same object when it is
    taken from the module of this package with the same name.
    """
    new = _import("tadpl", shared)
    old = _import("lsst.images", shared)
    names = [name for name in _exported(new) if name not in NOT_FORWARDED.get(shared, ())]
    assert names
    different = [name for name in names if getattr(old, name, None) is not getattr(new, name)]
    assert different == []


def test_package_import_makes_submodules_attributes() -> None:
    """``import lsst.images`` alone is enough to use these submodules as
    attributes of the package.
    """
    code = (
        "import lsst.images\n"
        "for name in (\n"
        "    'aperture_corrections', 'cameras', 'convolution_kernels', 'describe', 'fields',\n"
        "    'fits', 'psfs', 'serialization', 'utils',\n"
        "):\n"
        "    assert hasattr(lsst.images, name), name\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
