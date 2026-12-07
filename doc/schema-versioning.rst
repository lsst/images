.. _lsst.images-schema-versioning:

#################
Schema versioning
#################

Every file that ``lsst.images`` writes records the version of each data model in it, using the scheme that ``tadpl`` defines.
:external+tadpl:ref:`tadpl-schema-versioning` describes that scheme, what it writes, and how to evolve a schema over time, and all of it applies to the schemas of this package.
This page covers only what is specific to ``lsst.images``.

Schemas defined here
====================

``lsst.images`` defines the serialization models of the Rubin data products and of the components that only they use.
Their schema names are ``aperture_correction_map``, ``camera_frame_set``, ``cell_aperture_correction_map``, ``cell_coadd``, ``cell_psf``, ``coadd_provenance``, ``detector``, ``difference_image``, ``observation_summary_stats``, ``psfex_psf`` and ``visit_image``.

Each of these models sets ``SCHEMA_URL_BASE`` to ``https://images.lsst.io/schemas``, so the ``schema_url`` written for one of them is ``https://images.lsst.io/schemas/<schema-name>-<version>``.

The models are registered in the ``tadpl.schemas`` entry point group.
That is how `tadpl.serialization.read_archive` finds the class for a file written by this package in a process that has not imported ``lsst.images``; see :external+tadpl:ref:`tadpl-schema-discovery`.

Schemas published here
======================

The documentation build of this package publishes a page and the JSON Schema document for every file in the ``schemas/`` directory at the top of the repository; see :doc:`schemas/index`.

That directory also holds the schemas of the ``tadpl`` types that were first published as part of ``lsst.images``, such as ``image``, ``mask`` and ``sky_projection``.
The URLs written into existing files for those schemas are under ``https://images.lsst.io/schemas`` and have to keep resolving.
``tadpl`` owns those schemas, and the files here are copies of the ones in its repository.
A later version of one of them is published at ``https://tadpl.lsst.io/schemas`` instead, so the copies here never change.

Changing a schema
=================

The commands that manage frozen schema files and test fixtures act on the schemas of ``tadpl`` unless they are told otherwise, so pass ``--package lsst.images`` to each of them, from the top of this repository.

If a development model is changing (``X.Y.Z.devN → X.Y.Z.dev(N+1)``), or a stable model is advancing to a development version (e.g. ``X.Y.Z → X.Y.(Z+1).dev0``):

.. code-block:: bash

   tadpl-admin fixtures refresh --package lsst.images

If a development model is being stabilized (``X.Y.Z.devN → X.Y.Z``), or a stable model is being advanced with no development version (e.g. ``X.Y.Z → X.Y.(Z+1)``):

.. code-block:: bash

   tadpl-admin schemas write --package lsst.images
   tadpl-admin fixtures freeze --package lsst.images

Commit the frozen files and fixtures together.

A version bump in a ``tadpl`` schema that one of these schemas embeds or inherits from, such as ``masked_image`` for ``visit_image``, changes the frozen document of the schema here.
The ``test_committed_frozen_schemas_are_current`` test of this package reports it, and the schema here then needs a version bump of its own.
