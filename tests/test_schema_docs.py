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

import pytest

from lsst.images.schema_docs import generate_schema_docs
from lsst.images.serialization import write_frozen_schemas


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Generate pages from freshly-written frozen schemas."""
    root = tmp_path_factory.mktemp("schema_docs")
    schema_dir = root / "schemas"
    page_dir = root / "pages"
    extra_dir = root / "extra"
    write_frozen_schemas(schema_dir)
    generate_schema_docs(schema_dir, page_dir, extra_dir)
    return page_dir, extra_dir


def test_sub_schema_links(generated: tuple[Path, Path]) -> None:
    """Verify composite schema pages hyperlink their sub-schema pages.

    The cell_coadd field table must link the mask and sky_projection types
    to those schemas' own generated pages.
    """
    page_dir, _ = generated
    (cc_dir,) = [p for p in page_dir.glob("cell_coadd-*") if p.is_dir()]
    text = (cc_dir / "index.rst").read_text()
    assert ":doc:`mask <../mask-" in text
    assert ":doc:`sky_projection <../sky_projection-" in text
