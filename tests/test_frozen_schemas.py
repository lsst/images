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

from pathlib import Path

from tadpl.serialization import (
    available_schema_classes,
    check_frozen_schemas,
    dump_schema,
    frozen_schema_path,
    is_development_version,
)

REPO_SCHEMA_DIR = Path(__file__).parent.parent / "schemas"

PACKAGE = "lsst.images"
"""The package whose schemas are frozen from this repository."""


def test_available_schema_classes() -> None:
    """Verify enumeration finds every schema of this package, and none of
    those that tadpl owns.
    """
    classes = available_schema_classes(PACKAGE)
    names = [cls.SCHEMA_NAME for cls in classes]
    assert names == [
        "aperture_correction_map",
        "camera_frame_set",
        "cell_aperture_correction_map",
        "cell_coadd",
        "cell_psf",
        "coadd_provenance",
        "detector",
        "difference_image",
        "observation_summary_stats",
        "psfex_psf",
        "visit_image",
    ]


def test_dumped_schema_ids_match_declaring_class() -> None:
    """Verify every dumped schema's $id and title come from the declaring
    class, not an inherited concrete schema (e.g. visit_image, which
    subclasses masked_image).
    """
    for cls in available_schema_classes(PACKAGE):
        schema = dump_schema(cls)
        expected = f"https://images.lsst.io/schemas/{cls.SCHEMA_NAME}-{cls.SCHEMA_VERSION}"
        assert schema["$id"] == expected, cls.SCHEMA_NAME
        assert schema["title"] == cls.SCHEMA_NAME


_DEVELOPMENT_SCHEMAS: set[str] = set()


def test_development_schemas_are_unfrozen() -> None:
    """Verify exactly the intended schemas are development (unfrozen) and the
    rest are finalized (frozen).
    """
    for cls in available_schema_classes(PACKAGE):
        frozen = frozen_schema_path(REPO_SCHEMA_DIR, cls)
        if cls.SCHEMA_NAME in _DEVELOPMENT_SCHEMAS:
            assert is_development_version(cls.SCHEMA_VERSION), cls.SCHEMA_NAME
            assert not frozen.exists(), f"{cls.SCHEMA_NAME} should be unfrozen"
        else:
            assert not is_development_version(cls.SCHEMA_VERSION), cls.SCHEMA_NAME
            assert frozen.exists(), f"{cls.SCHEMA_NAME} should be frozen"


def test_committed_frozen_schemas_are_current() -> None:
    """Verify the git-committed frozen schema files match the models.

    A failure here means a serialization model changed; run
    ``tadpl-admin schemas write --package lsst.images`` and commit the
    result.
    """
    problems = check_frozen_schemas(REPO_SCHEMA_DIR, package=PACKAGE)
    assert not problems, (
        "Frozen schema files are stale; run 'tadpl-admin schemas write --package lsst.images' "
        "and commit the result: " + ", ".join(problems)
    )
