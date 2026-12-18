/* Copyright 2022-2023 XProbe Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

      http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */
#pragma once

#include <gloo/allreduce.h>
#include <gloo/context.h>
#include <gloo/math.h>
#include <gloo/types.h>
#include <pybind11/chrono.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <workspace.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace xoscar {

enum class ReduceOp : std::uint8_t {
    SUM = 0,
    PRODUCT,
    MIN,
    MAX,
    BAND,  // Bitwise AND
    BOR,   // Bitwise OR
    BXOR,  // Bitwise XOR
    UNUSED,
};

enum class glooDataType_t : std::uint8_t {
    glooInt8 = 0,
    glooUint8,
    glooInt32,
    glooUint32,
    glooInt64,
    glooUint64,
    glooFloat16,
    glooFloat32,
    glooFloat64,
};

typedef void (*ReduceFunc)(void *, const void *, const void *, size_t);

namespace detail {

inline const char *glooDataTypeName(glooDataType_t datatype) {
    switch (datatype) {
        case glooDataType_t::glooInt8:
            return "int8";
        case glooDataType_t::glooUint8:
            return "uint8";
        case glooDataType_t::glooInt32:
            return "int32";
        case glooDataType_t::glooUint32:
            return "uint32";
        case glooDataType_t::glooInt64:
            return "int64";
        case glooDataType_t::glooUint64:
            return "uint64";
        case glooDataType_t::glooFloat16:
            return "float16";
        case glooDataType_t::glooFloat32:
            return "float32";
        case glooDataType_t::glooFloat64:
            return "float64";
        default:
            return "unknown";
    }
}

inline void requireContext(const std::shared_ptr<gloo::Context> &context,
                           const char *op) {
    if (context == nullptr) {
        throw std::invalid_argument(std::string(op)
                                    + ": context must not be None");
    }
    if (context->size <= 0) {
        throw std::invalid_argument(std::string(op)
                                    + ": context has non-positive group size "
                                    + std::to_string(context->size));
    }
}

inline void checkRoot(int root, int world_size, const char *op) {
    if (root < 0 || root >= world_size) {
        throw std::invalid_argument(
            std::string(op) + ": root must be a group-local rank in [0, "
            + std::to_string(world_size) + "), got " + std::to_string(root));
    }
}

// Check that `count * element_size` fits in size_t without overflowing.
inline size_t checkedElementBytes(size_t count,
                                  size_t element_size,
                                  const char *op) {
    if (element_size != 0
        && count > std::numeric_limits<size_t>::max() / element_size) {
        throw std::overflow_error(
            std::string(op) + ": element count " + std::to_string(count)
            + " * element size " + std::to_string(element_size)
            + " overflows size_t");
    }
    return count * element_size;
}

inline size_t checkedMul(size_t a, size_t b, const char *op) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string(op)
                                  + ": element count overflows size_t");
    }
    return a * b;
}

// Largest element size (in bytes) among the Gloo dtypes supported by the
// bindings: int64 / uint64 / float64 are 8 bytes. Used to bound the pure
// arithmetic helpers exposed to Python for reduce_scatter limit tests.
inline constexpr size_t kMaxGlooElementSize = 8;

// Largest element count that Gloo's `ReduceScatterHalvingDoubling` can process
// for an element size of `element_size` bytes.
//
// The pinned Gloo constructor
// (third_party/gloo/gloo/reduce_scatter.h) computes `bytes_(count_ * sizeof(T))`
// and stores it in a plain `int` member, so `count * sizeof(T)` must not
// exceed INT_MAX. `count_` is an `int` as well, and the remaining sizes are
// either derived from `count_` or kept in `size_t`:
//   * `chunkSize_ = (count_ + chunks_ - 1) / chunks_` and
//     `chunkBytes_ = chunkSize_ * sizeof(T)` are `size_t`; because
//     `chunkSize_ <= count_`, `chunkBytes_` never exceeds `bytes_`;
//   * `recvBuf_` is a `std::vector<T>` of `chunkSize_ << steps_` elements:
//     that length rounds `count_` up by at most `chunks_ - 1` elements and is
//     a `size_t` vector length, never narrowed to `int`.
// The effective limit is therefore `size <= INT_MAX / element_size`.
inline size_t maxReduceScatterElements(size_t element_size) {
    if (element_size == 0) {
        throw std::invalid_argument(
            "reduce_scatter: element size must be positive");
    }
    return static_cast<size_t>(std::numeric_limits<int>::max())
           / element_size;
}

// Reject a reduce_scatter element count that the pinned Gloo implementation
// cannot represent: both its `int count_` and its `int bytes_` invariants are
// checked. `dtype_name` may be null when the caller only knows the element
// size (the arithmetic helper exposed to Python does that); the caller must
// call this before leasing workspace memory or reading any buffer.
inline void validateReduceScatterLimits(size_t size,
                                        size_t element_size,
                                        const char *dtype_name,
                                        const char *op = "reduce_scatter") {
    if (element_size == 0) {
        throw std::invalid_argument(std::string(op)
                                    + ": element size must be positive");
    }
    // Only built on the throwing paths: the happy path must not allocate.
    const auto dtype_desc = [dtype_name]() {
        return dtype_name != nullptr
                   ? std::string(" (dtype ") + dtype_name + ")"
                   : std::string();
    };
    if (size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            std::string(op) + ": size " + std::to_string(size)
            + " exceeds INT_MAX; Gloo reduce_scatter counts are 32-bit"
            + dtype_desc() + " (maximum is "
            + std::to_string(std::numeric_limits<int>::max())
            + " elements)");
    }
    const size_t limit = maxReduceScatterElements(element_size);
    if (size > limit) {
        const size_t bytes = checkedElementBytes(size, element_size, op);
        throw std::invalid_argument(
            std::string(op) + ": size " + std::to_string(size) + " elements"
            + dtype_desc() + " need " + std::to_string(bytes)
            + " bytes, which exceeds INT_MAX; Gloo reduce_scatter stores "
              "count * sizeof(T) in a 32-bit int, so the maximum is "
            + std::to_string(limit) + " elements ("
            + std::to_string(limit * element_size) + " bytes)");
    }
}

// Validate the optional `counts` argument of allgatherv for the unequal-count
// path and return the per-rank element counts as size_t.
//
// `size` is the local send element count and must equal counts[rank]; the
// total number of received elements is sum(counts) (which the caller binds to
// its recv buffer; the low-level pointer interface cannot verify capacity).
inline std::vector<size_t> validateAllgathervCounts(
    const std::vector<int64_t> &counts, size_t size, int world_size, int rank) {
    const auto expected = static_cast<size_t>(world_size);
    if (counts.size() != expected) {
        throw std::invalid_argument(
            "allgatherv: counts must have one entry per group rank (expected "
            + std::to_string(expected) + ", got "
            + std::to_string(counts.size()) + ")");
    }
    std::vector<size_t> elements;
    elements.reserve(counts.size());
    size_t total = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] < 0) {
            throw std::invalid_argument(
                "allgatherv: counts[" + std::to_string(i)
                + "] must be non-negative, got "
                + std::to_string(counts[i]));
        }
        const auto count = static_cast<size_t>(counts[i]);
        if (count > std::numeric_limits<size_t>::max() - total) {
            throw std::overflow_error(
                "allgatherv: sum of counts overflows size_t");
        }
        total += count;
        elements.push_back(count);
    }
    if (size != elements[static_cast<size_t>(rank)]) {
        throw std::invalid_argument(
            "allgatherv: size is the local send element count and must equal "
            "counts[rank]; got size=" + std::to_string(size)
            + ", counts[" + std::to_string(rank) + "]="
            + std::to_string(elements[static_cast<size_t>(rank)]));
    }
    if (total > std::numeric_limits<size_t>::max() / sizeof(uint64_t)) {
        throw std::overflow_error(
            "allgatherv: total element count " + std::to_string(total)
            + " is too large");
    }
    return elements;
}

}  // namespace detail

// Shared datatype dispatch for every Gloo wrapper. Calls `fn` with a value of
// the C++ type matching `datatype` (e.g. int8_t, uint32_t, gloo::float16).
// Unknown enum values raise std::invalid_argument instead of crashing or
// silently doing nothing.
template <typename F>
void dispatchDataType(glooDataType_t datatype, F &&fn) {
    switch (datatype) {
        case glooDataType_t::glooInt8:
            fn(int8_t{});
            return;
        case glooDataType_t::glooUint8:
            fn(uint8_t{});
            return;
        case glooDataType_t::glooInt32:
            fn(int32_t{});
            return;
        case glooDataType_t::glooUint32:
            fn(uint32_t{});
            return;
        case glooDataType_t::glooInt64:
            fn(int64_t{});
            return;
        case glooDataType_t::glooUint64:
            fn(uint64_t{});
            return;
        case glooDataType_t::glooFloat16:
            fn(gloo::float16{});
            return;
        case glooDataType_t::glooFloat32:
            fn(float{});
            return;
        case glooDataType_t::glooFloat64:
            fn(double{});
            return;
        default:
            throw std::invalid_argument(
                "Unsupported Gloo datatype "
                + std::to_string(static_cast<int>(datatype)));
    }
}

// Bitwise reduction kernels used by both the ReduceOptions::Func callback
// (void*, const void*, const void*, size_t) and the reduce_scatter
// ReductionFunction<T>::Function callback (T*, const T*, size_t).
template <typename T>
void bitwiseAnd(void *c_, const void *a_, const void *b_, size_t n) {
    T *c = static_cast<T *>(c_);
    const T *a = static_cast<const T *>(a_);
    const T *b = static_cast<const T *>(b_);
    for (size_t i = 0; i < n; ++i) {
        c[i] = static_cast<T>(a[i] & b[i]);
    }
}

template <typename T>
void bitwiseOr(void *c_, const void *a_, const void *b_, size_t n) {
    T *c = static_cast<T *>(c_);
    const T *a = static_cast<const T *>(a_);
    const T *b = static_cast<const T *>(b_);
    for (size_t i = 0; i < n; ++i) {
        c[i] = static_cast<T>(a[i] | b[i]);
    }
}

template <typename T>
void bitwiseXor(void *c_, const void *a_, const void *b_, size_t n) {
    T *c = static_cast<T *>(c_);
    const T *a = static_cast<const T *>(a_);
    const T *b = static_cast<const T *>(b_);
    for (size_t i = 0; i < n; ++i) {
        c[i] = static_cast<T>(a[i] ^ b[i]);
    }
}

template <typename T>
void bitwiseAndInPlace(T *a, const T *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<T>(a[i] & b[i]);
    }
}

template <typename T>
void bitwiseOrInPlace(T *a, const T *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<T>(a[i] | b[i]);
    }
}

template <typename T>
void bitwiseXorInPlace(T *a, const T *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<T>(a[i] ^ b[i]);
    }
}

// Map a ReduceOp to the allreduce/reduce callback. Bitwise operations are
// only meaningful (and only compile) for integral Gloo dtypes; the
// `if constexpr` keeps the floating-point instantiations free of the bitwise
// kernels and produces a clear runtime error instead.
template <typename T>
ReduceFunc toFunction(const ReduceOp &r, const char *dtype_name = "unknown") {
    switch (r) {
        case ReduceOp::SUM:
            return ReduceFunc(&gloo::sum<T>);
        case ReduceOp::PRODUCT:
            return ReduceFunc(&gloo::product<T>);
        case ReduceOp::MIN:
            return ReduceFunc(&gloo::min<T>);
        case ReduceOp::MAX:
            return ReduceFunc(&gloo::max<T>);
        case ReduceOp::BAND:
            if constexpr (std::is_integral_v<T>) {
                return ReduceFunc(&bitwiseAnd<T>);
            } else {
                throw std::runtime_error(
                    std::string("Cannot use ReduceOp.BAND with dtype ")
                    + dtype_name
                    + ": bitwise reductions are only supported for integral "
                      "Gloo dtypes (int8, uint8, int32, uint32, int64, "
                      "uint64)");
            }
        case ReduceOp::BOR:
            if constexpr (std::is_integral_v<T>) {
                return ReduceFunc(&bitwiseOr<T>);
            } else {
                throw std::runtime_error(
                    std::string("Cannot use ReduceOp.BOR with dtype ")
                    + dtype_name
                    + ": bitwise reductions are only supported for integral "
                      "Gloo dtypes (int8, uint8, int32, uint32, int64, "
                      "uint64)");
            }
        case ReduceOp::BXOR:
            if constexpr (std::is_integral_v<T>) {
                return ReduceFunc(&bitwiseXor<T>);
            } else {
                throw std::runtime_error(
                    std::string("Cannot use ReduceOp.BXOR with dtype ")
                    + dtype_name
                    + ": bitwise reductions are only supported for integral "
                      "Gloo dtypes (int8, uint8, int32, uint32, int64, "
                      "uint64)");
            }
        case ReduceOp::UNUSED:
            throw std::runtime_error(
                "Cannot use ReduceOp.UNUSED as a reduction operation");
    }
    throw std::runtime_error("Unhandled ReduceOp");
}

void allreduce_wrapper(const std::shared_ptr<gloo::Context> &context,
                       intptr_t sendbuf,
                       intptr_t recvbuf,
                       size_t size,
                       glooDataType_t datatype,
                       ReduceOp reduceop = ReduceOp::SUM,
                       gloo::AllreduceOptions::Algorithm algorithm
                       = gloo::AllreduceOptions::Algorithm::RING,
                       uint32_t tag = 0);

void allgather_wrapper(const std::shared_ptr<gloo::Context> &context,
                       intptr_t sendbuf,
                       intptr_t recvbuf,
                       size_t size,
                       glooDataType_t datatype,
                       uint32_t tag = 0);

// `size` is the local send element count in both modes:
// - counts == nullopt: equal-count allgather, size elements per rank, the
//   receive buffer holds size * group_size elements (legacy behaviour).
// - counts present: counts has exactly group_size non-negative entries,
//   size must equal counts[rank], and the receive buffer holds
//   sum(counts) elements in group-rank order (gloo::allgatherv).
void allgatherv_wrapper(const std::shared_ptr<gloo::Context> &context,
                        intptr_t sendbuf,
                        intptr_t recvbuf,
                        size_t size,
                        glooDataType_t datatype,
                        uint32_t tag = 0,
                        const std::optional<std::vector<int64_t>> &counts
                        = std::nullopt);

void reduce_wrapper(const std::shared_ptr<gloo::Context> &context,
                    intptr_t sendbuf,
                    intptr_t recvbuf,
                    size_t size,
                    glooDataType_t datatype,
                    ReduceOp reduceop = xoscar::ReduceOp::SUM,
                    int root = 0,
                    uint32_t tag = 0,
                    const std::shared_ptr<Workspace> &workspace = nullptr);

// `sendbuf` holds exactly group_size slice pointers on the root rank and is
// empty (and completely ignored) on non-root ranks. `size` is the number of
// elements per slice on every rank (recv buffer length).
void scatter_wrapper(const std::shared_ptr<gloo::Context> &context,
                     std::vector<intptr_t> sendbuf,
                     intptr_t recvbuf,
                     size_t size,
                     glooDataType_t datatype,
                     int root = 0,
                     uint32_t tag = 0);

void gather_wrapper(const std::shared_ptr<gloo::Context> &context,
                    intptr_t sendbuf,
                    intptr_t recvbuf,
                    size_t size,
                    glooDataType_t datatype,
                    int root = 0,
                    uint32_t tag = 0);

void send_wrapper(const std::shared_ptr<gloo::Context> &context,
                  intptr_t sendbuf,
                  size_t size,
                  glooDataType_t datatype,
                  int peer,
                  uint32_t tag = 0);

void recv_wrapper(const std::shared_ptr<gloo::Context> &context,
                  intptr_t recvbuf,
                  size_t size,
                  glooDataType_t datatype,
                  int peer,
                  uint32_t tag = 0);

void broadcast_wrapper(const std::shared_ptr<gloo::Context> &context,
                       intptr_t sendbuf,
                       intptr_t recvbuf,
                       size_t size,
                       glooDataType_t datatype,
                       int root = 0,
                       uint32_t tag = 0);

// `sendbuf` holds `size` elements; `recvElems` has one entry per group rank,
// sum(recvElems) == size, and `recvbuf` receives recvElems[rank] elements.
// Default (inplace=false): sendbuf is never modified; internal scratch space
// is leased from `workspace` when given (otherwise a RAII array is used).
// inplace=true: recvbuf must equal sendbuf + sum(recvElems[:rank]) * sizeof(T);
// the algorithm runs directly on sendbuf (no full input copy) and the rank's
// reduced chunk is moved into recvbuf; the whole sendbuf may be overwritten.
void reduce_scatter_wrapper(const std::shared_ptr<gloo::Context> &context,
                            intptr_t sendbuf,
                            intptr_t recvbuf,
                            size_t size,
                            std::vector<int> recvElems,
                            glooDataType_t datatype,
                            ReduceOp reduceop = xoscar::ReduceOp::SUM,
                            const std::shared_ptr<Workspace> &workspace
                            = nullptr,
                            bool inplace = false);

void barrier(const std::shared_ptr<gloo::Context> &context, uint32_t tag = 0);

void all_to_all_wrapper(const std::shared_ptr<gloo::Context> &context,
                        intptr_t sendbuf,
                        intptr_t recvbuf,
                        size_t size,
                        glooDataType_t datatype,
                        uint32_t tag);
}  // namespace xoscar
