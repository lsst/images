.. _afw-conversions:

Conversions to and from afw types
=================================

Importing ``lsst.images`` adds the methods on this page to classes that ``tadpl`` defines.
They convert between those classes and the types of `lsst.afw` and the rest of the LSST Science Pipelines, and most of them need those packages to be importable.
The methods do not exist until ``lsst.images`` has been imported:

.. code-block:: python

   import tadpl
   import lsst.images  # adds tadpl.Image.to_legacy and the other methods below

See :ref:`guide-for-afw-users` for how the types correspond.

.. include:: afw-conversions-methods.inc
