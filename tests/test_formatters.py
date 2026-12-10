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

"""Tests for the butler formatter that this package defines."""

from __future__ import annotations

from pathlib import Path

import astropy.io.fits
import numpy as np
import pytest
import tadpl.formatters
from tadpl import Box, Image

from lsst.daf.butler import Butler, Config, DatasetType
from lsst.images.formatters import GenericFormatter
from lsst.images.tests import TemporaryButler
from lsst.utils import doImportType

try:
    import lsst.geom  # noqa: F401

    HAVE_LEGACY = True
except ImportError:
    HAVE_LEGACY = False

skip_no_legacy = pytest.mark.skipif(not HAVE_LEGACY, reason="lsst.geom could not be imported.")


@pytest.fixture
def image() -> Image:
    """Return an image whose origin is not at zero."""
    rng = np.random.default_rng(5)
    return Image(rng.normal(size=(12, 10)).astype(np.float32), bbox=Box.factory[5:17, -3:7])


def test_formatter_extends_the_tadpl_formatter() -> None:
    """The formatter is a class of its own, built on the tadpl formatter,
    that the butler can import by the name its configuration holds.
    """
    assert doImportType("lsst.images.formatters.GenericFormatter") is GenericFormatter
    assert GenericFormatter.name() == "lsst.images.formatters.GenericFormatter"
    assert issubclass(GenericFormatter, tadpl.formatters.GenericFormatter)
    assert GenericFormatter is not tadpl.formatters.GenericFormatter


def test_read_with_a_box(image: Image) -> None:
    """A butler read takes a `tadpl.Box` as its ``bbox`` parameter."""
    box = Box.factory[8:12, 0:4]
    with TemporaryButler(image="ImageV2") as helper:
        helper.butler.put(image, helper.image)
        subimage = helper.butler.get(helper.image, parameters={"bbox": box})
    assert subimage.bbox == box
    np.testing.assert_array_equal(subimage.array, image[box].array)


@skip_no_legacy
def test_read_with_a_legacy_box(image: Image) -> None:
    """A butler read takes an `lsst.geom.Box2I` as its ``bbox`` parameter."""
    box = Box.factory[8:12, 0:4]
    with TemporaryButler(image="ImageV2") as helper:
        helper.butler.put(image, helper.image)
        subimage = helper.butler.get(helper.image, parameters={"bbox": box.to_legacy()})
    assert subimage.bbox == box
    np.testing.assert_array_equal(subimage.array, image[box].array)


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


def test_write_recipes_are_defined_for_both_formatters(tmp_path: Path) -> None:
    """The butler defines the same write recipes for this formatter and
    for the tadpl formatter it is built on.
    """
    default = _compression_cards(tmp_path / "default", None)
    ours = _compression_cards(tmp_path / "ours", "lsst.images.formatters.GenericFormatter")
    theirs = _compression_cards(tmp_path / "theirs", "tadpl.formatters.GenericFormatter")
    assert ours == {"ZCMPTYPE": "RICE_1", "ZQUANTIZ": "SUBTRACTIVE_DITHER_2"}
    assert theirs == ours
    assert default != ours
