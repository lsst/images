.. py:currentmodule:: lsst.images

.. _lsst.images:

###########
lsst.images
###########

Image data products of the Vera C. Rubin Observatory.

The images library is the home of the Python data structures used to represent Rubin image data products (`cells.CellCoadd`, `VisitImage`, `DifferenceImage`), which carry extensive characterization and provenance information (e.g. point-spread function models, background models and :doc:`camera geometry <reference/cameras>`) as well as the actual image, mask and variance arrays.

The data products are built from the general-purpose types of `tadpl <https://tadpl.lsst.io>`__, such as `tadpl.Image`, `tadpl.Mask`, `tadpl.MaskedImage` and `tadpl.SkyProjection`, and are stored with its `serialization framework <tadpl.serialization>` via a combination of FITS and JSON (with experimental support for HDF5/NDF).
Those types and that framework were part of ``lsst.images`` until they became a package of their own, and they are documented there.

``lsst.images`` is also the home of everything that converts to and from the types of `lsst.afw`, which has been used in previous Rubin Data Previews (and is still used almost exclusively in the Rubin pipelines).
Importing it adds methods such as ``to_legacy`` and ``from_legacy`` to the classes that ``tadpl`` defines; see :ref:`afw-conversions` and :ref:`guide-for-afw-users`.
While the conversions depend on `lsst.afw` and other LSST Science Pipelines packages being importable, `lsst.images` does not, and it can be installed on its own:

.. code:: sh

   pip install lsst-images

See `DMTN-339 <https://dmtn-339.lsst.io>`__ for a more complete description of the rationale for this overhaul of LSST's image types and file formats.

Stability
---------

`lsst.images` is still under heavy development, and we are not yet ready to declare the full Python API to be stable.
But we will not change any Python objects that correspond to LSST DP2 data products that have been released (e.g. `~cells.CellCoadd` for Early DP2) in a backwards-incompatible way without a major-release deprecation period.
The types for unreleased data products are still subject to change without notice.

The framework and building-block types that used to be defined here are now defined in ``tadpl``.
They can still be imported from ``lsst.images`` and will remain importable from it for at least a full major release, but new code should import them from ``tadpl``.

User Guides
-----------

Conceptual and how-to guides for working with the `lsst.images` Python library.

.. toctree::
   :maxdepth: 2

   user-guide/index.rst

API Reference
-------------

Detailed information about Python interfaces, organized by subpackage.

.. toctree::
   :maxdepth: 2

   reference/index.rst

Schemas
-------

Documentation for how the `lsst.images` data products are stored.
All of the file formats that ``tadpl`` supports use the same schemas, but map them to different on-disk representations.

.. toctree::
   :maxdepth: 1

   schema-versioning.rst
   schemas/index.rst

Changes
-------

.. toctree::
   :maxdepth: 1

   CHANGES.rst

For Developers
--------------

.. toctree::
   :maxdepth: 1

   admin-cli.rst
   model-diagrams.rst
