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
"""Read validated NumPy buffer metadata without constructing ctypes objects."""

cimport numpy as np
from libc.stdint cimport INT64_MAX, int64_t, uint64_t, uintptr_t

np.import_array()


def describe(np.ndarray data not None, bint writable, dict supported, info):
    """Return None for cases requiring the general validator and its diagnostics."""
    cdef uint64_t ptr
    cdef int64_t count, width, nbytes
    if not np.PyArray_ISCARRAY_RO(data) or not np.PyArray_ISNOTSWAPPED(data):
        return None
    if writable and not np.PyArray_ISWRITEABLE(data):
        return None
    dtype = supported.get(data.dtype.type)
    if dtype is None:
        return None
    ptr = <uintptr_t>np.PyArray_DATA(data)
    count = np.PyArray_SIZE(data)
    width = np.PyArray_ITEMSIZE(data)
    if count <= 0 or width <= 0 or count > INT64_MAX // width:
        return None
    nbytes = count * width
    if ptr == 0 or ptr % width or ptr > <uint64_t>(INT64_MAX - (nbytes - 1)):
        return None
    return info(data, ptr, count, dtype, nbytes, (<object>data).shape, False,
                bool(np.PyArray_ISWRITEABLE(data)))
