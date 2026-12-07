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
from __future__ import annotations

from lsst.images import VisitImage
from lsst.images._visit_image import VisitImageSerializationModel
from lsst.images.serialization import class_for_schema, public_type_for_schema
from lsst.images.serialization._io import _REGISTRY


def test_visit_image_registered() -> None:
    """Verify visit_image is registered and maps to
    VisitImageSerializationModel.
    """
    cls = class_for_schema("visit_image")
    assert cls is VisitImageSerializationModel


def test_builtin_provider_loaded_on_miss() -> None:
    """Verify builtin schema providers are loaded lazily on a registry
    cache miss.
    """
    schema_names = ("cell_aperture_correction_map", "cell_coadd", "cell_psf", "coadd_provenance")
    saved = {schema_name: _REGISTRY.pop(schema_name, None) for schema_name in schema_names}
    try:
        for schema_name in schema_names:
            cls = class_for_schema(schema_name)
            assert cls is not None, f"schema_name={schema_name!r}: expected a registered class"
            assert cls.SCHEMA_NAME == schema_name, f"schema_name={schema_name!r}: SCHEMA_NAME mismatch"
    finally:
        # Preserve any registrations that existed before this test, even
        # if an assertion above fails.
        _REGISTRY.update({schema_name: cls for schema_name, cls in saved.items() if cls is not None})


def test_concrete_type() -> None:
    """Verify public_type_for_schema returns VisitImage for the
    visit_image schema.
    """
    assert public_type_for_schema("visit_image") is VisitImage
