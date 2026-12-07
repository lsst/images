Python API
==========

These pages document the Python interfaces that ``lsst.images`` defines.
The building blocks that it imports from ``tadpl``, such as `tadpl.Image`, `tadpl.Box` and the `tadpl.serialization` framework, are documented in the :external+tadpl:doc:`tadpl reference <reference/index>`.
Those names can still be imported from ``lsst.images``, but new code should import them from ``tadpl``.

.. toctree::
   :maxdepth: 1

   core-api.rst
   cells.rst
   psfs.rst
   fields.rst
   cameras.rst
   aperture_corrections.rst
   fits.rst
   afw-conversions.rst
   tests.rst
