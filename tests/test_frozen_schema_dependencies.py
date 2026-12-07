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
"""Tests for the freeze-time check that a finalized schema depends only on
other finalized schemas.

The doubles live in their own module so the ``package`` filter used by
``write_frozen_schemas`` selects exactly them, leaving the doubles in
``test_frozen_schemas`` unaffected.
"""

from __future__ import annotations

from lsst.images.serialization import (
    available_schema_classes,
    is_development_version,
    schema_dependencies,
)


def test_shipped_schemas_have_no_development_dependencies() -> None:
    """Verify no finalized schema in the package depends on a development one.

    This is the invariant the freeze-time check exists to protect, asserted
    over the real schema set rather than the doubles above.
    """
    offenders = {
        cls.SCHEMA_NAME: sorted(
            f"{name}-{dependency.SCHEMA_VERSION}"
            for name, dependency in schema_dependencies(cls).items()
            if is_development_version(dependency.SCHEMA_VERSION)
        )
        for cls in available_schema_classes()
        if not is_development_version(cls.SCHEMA_VERSION)
    }
    assert not {name: dev for name, dev in offenders.items() if dev}
