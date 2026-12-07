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
from tadpl.schema_docs import generate_schema_docs

REPO_SCHEMA_DIR = Path(__file__).parent.parent / "schemas"


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Generate pages from the schemas committed to this repository, as the
    documentation build does.
    """
    root = tmp_path_factory.mktemp("schema_docs")
    page_dir = root / "pages"
    extra_dir = root / "extra"
    generate_schema_docs(REPO_SCHEMA_DIR, page_dir, extra_dir)
    return page_dir, extra_dir


def test_sub_schema_links(generated: tuple[Path, Path]) -> None:
    """Verify composite schema pages hyperlink their sub-schema pages.

    The cell_coadd field table must link the mask and sky_projection types
    to those schemas' own generated pages.  Those two schemas belong to
    tadpl, and the versions published from this repository keep their pages
    here.
    """
    page_dir, _ = generated
    (cc_dir,) = [p for p in page_dir.glob("cell_coadd-*") if p.is_dir()]
    text = (cc_dir / "index.rst").read_text()
    assert ":doc:`mask <../mask-" in text
    assert ":doc:`sky_projection <../sky_projection-" in text
