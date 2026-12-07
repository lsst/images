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
from pathlib import Path
from types import ModuleType

import astropy.io.fits
import numpy as np
import pytest
from tadpl import Image

from lsst.daf.butler import Butler, Config, DatasetType, FormatterV2
from lsst.utils import doImportType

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
    "formatters",
    "json",
    "ndf",
    "psfs",
    "schema_docs",
    "serialization",
    "tests",
    "utils",
)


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
    names = _exported(new)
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


def test_old_formatter_name_resolves() -> None:
    """The butler can import the formatter by the name that datastore
    records written before the move hold.
    """
    formatter = doImportType("lsst.images.formatters.GenericFormatter")
    assert formatter is doImportType("tadpl.formatters.GenericFormatter")
    assert issubclass(formatter, FormatterV2)


def _compression_cards(root: Path, formatter: str | None) -> dict[str, str | None]:
    """Write an image through a butler and return the cards that say how
    its pixels were compressed.

    Parameters
    ----------
    root
        Directory to make the butler repository in.
    formatter
        Name of the formatter class the datastore is told to use for the
        dataset, with the ``lossy16`` recipe.  If `None`, the datastore is
        left with its defaults.
    """
    config = Config()
    if formatter is not None:
        config["datastore", "formatters", "an_image"] = {
            "formatter": formatter,
            "parameters": {"recipe": "lossy16"},
        }
    rng = np.random.default_rng(5)
    image = Image(rng.normal(100.0, 5.0, size=(64, 64)).astype(np.float32))
    with Butler.from_config(Butler.makeRepo(root, config=config), run="test") as butler:
        butler.registry.registerDatasetType(DatasetType("an_image", butler.dimensions.empty, "ImageV2"))
        ref = butler.put(image, "an_image")
        path = butler.getURI(ref).ospath
    with astropy.io.fits.open(path, disable_image_compression=True) as hdu_list:
        (header,) = [hdu.header for hdu in hdu_list if "ZCMPTYPE" in hdu.header]
    return {key: header.get(key) for key in ("ZCMPTYPE", "ZQUANTIZ")}


def test_old_formatter_name_keeps_its_write_recipes(tmp_path: Path) -> None:
    """A datastore that is configured with the old name of the formatter
    gets the write recipes that the butler defines for that formatter.
    """
    default = _compression_cards(tmp_path / "default", None)
    new = _compression_cards(tmp_path / "new", "tadpl.formatters.GenericFormatter")
    old = _compression_cards(tmp_path / "old", "lsst.images.formatters.GenericFormatter")
    assert new == {"ZCMPTYPE": "RICE_1", "ZQUANTIZ": "SUBTRACTIVE_DITHER_2"}
    assert old == new
    assert default != new
