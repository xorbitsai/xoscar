.. _installation:

============
Installation
============

Xoscar can be installed via pip from `PyPI <https://pypi.org/project/xoscar>`__.

::

    pip install xoscar

Python version support
----------------------

Xoscar supports CPython 3.11 through 3.15. If you still use Python 3.10,
pip will select an older compatible release.

Free-threaded Python 3.14 and 3.15 support is experimental. Run
``python -m pip install xoscar`` with the free-threaded interpreter to select
the corresponding ``cp314t`` or ``cp315t`` wheel. On Python 3.15t, pip may need
a C compiler and Python development headers to build psutil from source.
Building Xoscar from source requires CMake 3.30 or newer on both versions,
plus Cython 3.2 or newer on 3.14 and Cython 3.3 or newer on 3.15.

Actor and asyncio objects remain confined to their owning event loop. This
does not make sharing mutable actors, serialization inputs, or collective
contexts across threads safe without application-level synchronization.
Optional third-party extensions may re-enable the GIL; check
``sys._is_gil_enabled()`` after importing your application's dependencies.

.. versionadded:: v0.8.0
    Python 3.13 is supported since v0.8.0.

.. versionadded:: 0.10.0
    Support for standard GIL-enabled Python 3.14.

.. versionadded:: 0.10.0
    Experimental support for free-threaded Python 3.14 (``3.14t``).

.. versionchanged:: 0.10.0
    This release raised the minimum Python version from 3.9 to 3.10.

.. versionadded:: Unreleased
    Support for standard GIL-enabled Python 3.15.

.. versionadded:: Unreleased
    Experimental support for free-threaded Python 3.15 (``3.15t``).

.. versionchanged:: Unreleased
    The minimum Python version increased from 3.10 to 3.11.


Dependencies
------------

================================================================ ==========================
Package                                                          Minimum supported version
================================================================ ==========================
`NumPy <https://numpy.org>`__                                    1.20.3
`pandas <https://pandas.pydata.org>`__                           1.0.0
`scipy <https://scipy.org>`__                                    1.0.0
`scikit-learn <https://scikit-learn.org/stable>`__               0.20
cloudpickle                                                      1.5.0
psutil                                                           5.9.0
uvloop (for systems other than win32)                            0.21.0
================================================================ ==========================

On Python 3.15, Xoscar requires NumPy 2.5.2 or newer, pandas 3.0.6 or newer,
and SciPy 1.18.1 or newer. The optional ``ray`` and ``nixl`` extras currently
require an older Python version because their upstream packages do not
provide Python 3.15 wheels.

Event loop selection
--------------------

On non-Windows platforms, Python 3.14 requires uvloop 0.22.1 or newer and
Python 3.15 requires uvloop 0.23.0 or newer.

Actor pool subprocesses use uvloop when it is installed by default. Set
``XOSCAR_USE_UVLOOP=0`` (or ``false``) to use asyncio's default event loop,
or ``XOSCAR_USE_UVLOOP=1`` (or ``true``) to require uvloop. The default value,
``auto``, detects whether uvloop is available. An empty or whitespace-only value
is treated as ``auto``. Values are case-insensitive; invalid values raise
``ValueError``.

An explicit ``create_actor_pool(..., use_uvloop=True)`` or ``use_uvloop=False``
takes precedence over the environment variable. The default
``use_uvloop="auto"`` reads the environment variable when creating the pool.
New subprocesses added with ``append_sub_pool`` inherit the pool's resolved
setting unless explicitly overridden. These settings do not change the main
process's existing event loop, which is controlled by the calling application.

.. warning::

   Upgrading to the uvloop selection fix changes effective default behavior on
   Linux and macOS. Previously, subprocess startup replaced the selected uvloop
   with asyncio's default loop; now ``auto`` actually uses the installed uvloop.
   To preserve the previous runtime behavior while validating your application,
   set ``XOSCAR_USE_UVLOOP=0`` or pass ``use_uvloop=False`` explicitly.
