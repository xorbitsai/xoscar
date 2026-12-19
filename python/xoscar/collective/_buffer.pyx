# distutils: language = c++
# Copyright 2022-2023 XProbe Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Read NumPy buffer metadata without constructing ctypes objects.

Only the CPython buffer protocol is used (no NumPy C API / no ``cimport
numpy``), so this optional fast path is independent of the NumPy version used
to build or run the extension.  Build isolation for Python < 3.12 can install
``oldest-supported-numpy`` while the runtime environment has NumPy 2.x; a
NumPy C-API extension would fail the dtype ABI check at import.  Cases outside
the fast path return None so the general Python validator supplies accurate
diagnostics.
"""

from cpython.buffer cimport (
    Py_buffer,
    PyBUF_C_CONTIGUOUS,
    PyBUF_FORMAT,
    PyBuffer_Release,
    PyObject_GetBuffer,
)
from libc.stdint cimport INT64_MAX, int64_t, uint64_t, uintptr_t


def describe(object data not None, bint writable, dict supported, info):
    """Return None for cases requiring the general validator and its diagnostics."""
    cdef Py_buffer view
    cdef uint64_t ptr
    cdef int64_t count, width, nbytes
    cdef Py_ssize_t view_len
    cdef int rc
    try:
        rc = PyObject_GetBuffer(data, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)
    except Exception:
        # Non C-contiguous arrays reject the C-contiguous request; fall back
        # to the general validator for the detailed diagnostics.
        return None
    if rc != 0:
        return None
    try:
        if writable and view.readonly:
            return None
        dtype_obj = data.dtype
        if not dtype_obj.isnative:
            return None
        dtype = supported.get(dtype_obj.type)
        if dtype is None:
            return None
        ptr = <uintptr_t>view.buf
        view_len = view.len
        width = <int64_t>view.itemsize
        if width <= 0 or view_len < 0 or view_len % width:
            return None
        count = <int64_t>(view_len // width)
        if count <= 0 or count > INT64_MAX // width:
            return None
        nbytes = count * width
        if (
            ptr == 0
            or ptr % <uint64_t>width
            or ptr > <uint64_t>(INT64_MAX - (nbytes - 1))
        ):
            return None
        return info(
            data,
            ptr,
            count,
            dtype,
            nbytes,
            data.shape,
            False,
            bool(not view.readonly),
        )
    finally:
        PyBuffer_Release(&view)
