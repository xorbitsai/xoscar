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

#include <collective.h>
#include <cstring>
#include <gloo/algorithm.h>
#include <gloo/reduce.h>
#include <gloo/reduce_scatter.h>
#include <limits>
#include <memory>
#include <string>

namespace xoscar {

namespace {

// Map a ReduceOp to the gloo::ReductionFunction used by
// ReduceScatterHalvingDoubling. SUM/PRODUCT/MIN/MAX reuse Gloo's built-in
// function objects. The bitwise operations need a custom function object
// because Gloo has no built-in bitwise ReductionFunction; the
// `if constexpr` keeps those kernels out of the floating-point instantiations
// and produces a clear error for floating dtypes and UNUSED.
template <typename T>
const gloo::ReductionFunction<T> *getReductionFunction(ReduceOp reduceop,
                                                       const char *dtype_name) {
    switch (reduceop) {
        case ReduceOp::SUM:
            return gloo::ReductionFunction<T>::sum;
        case ReduceOp::PRODUCT:
            return gloo::ReductionFunction<T>::product;
        case ReduceOp::MIN:
            return gloo::ReductionFunction<T>::min;
        case ReduceOp::MAX:
            return gloo::ReductionFunction<T>::max;
        case ReduceOp::BAND:
            if constexpr (std::is_integral_v<T>) {
                static const gloo::ReductionFunction<T> fn(
                    gloo::CUSTOM, &bitwiseAndInPlace<T>);
                return &fn;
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
                static const gloo::ReductionFunction<T> fn(
                    gloo::CUSTOM, &bitwiseOrInPlace<T>);
                return &fn;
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
                static const gloo::ReductionFunction<T> fn(
                    gloo::CUSTOM, &bitwiseXorInPlace<T>);
                return &fn;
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

template <typename T>
void reduce_scatter(const std::shared_ptr<gloo::Context> &context,
                    intptr_t sendbuf,
                    intptr_t recvbuf,
                    size_t size,
                    const std::vector<int> &recvElems,
                    const gloo::ReductionFunction<T> *fn,
                    Workspace *workspace,
                    bool inplace) {
    const size_t rank = static_cast<size_t>(context->rank);
    const size_t recv_count = static_cast<size_t>(recvElems[rank]);

    if (size > 0 && sendbuf == 0) {
        throw std::invalid_argument(
            "reduce_scatter: sendbuf must not be null when size > 0");
    }
    if (recv_count > 0 && recvbuf == 0) {
        throw std::invalid_argument(
            "reduce_scatter: recvbuf must not be null when recvElems[rank] "
            "> 0");
    }

    if (inplace) {
        // In-place contract: recvbuf must be this rank's contiguous slice of
        // sendbuf, i.e. sendbuf + sum(recvElems[:rank]) * sizeof(T).
        size_t offset_elements = 0;
        for (size_t i = 0; i < rank; ++i) {
            offset_elements += static_cast<size_t>(recvElems[i]);
        }
        if (offset_elements
            > static_cast<size_t>(std::numeric_limits<intptr_t>::max())
                  / sizeof(T)) {
            throw std::overflow_error(
                "reduce_scatter: inplace recv offset overflows intptr_t");
        }
        const intptr_t expected
            = sendbuf + static_cast<intptr_t>(offset_elements * sizeof(T));
        if (recvbuf != expected) {
            throw std::invalid_argument(
                "reduce_scatter: inplace=True requires recvbuf == sendbuf + "
                "sum(recvElems[:rank]) * sizeof(T); expected offset "
                + std::to_string(offset_elements) + " elements ("
                + std::to_string(offset_elements * sizeof(T))
                + " bytes) from sendbuf");
        }
        if (size == 0) {
            return;
        }

        // Run the algorithm directly on the caller's input buffer: no
        // full-size copy and no workspace lease. The algorithm packs this
        // rank's reduced chunk at the *start* of the working buffer, so move
        // only that chunk (recvElems[rank] elements, overlap-safe) into the
        // caller's recv slice when the slice is not already at the start.
        // The whole sendbuf is documented as overwritten.
        T *input_ptr = reinterpret_cast<T *>(sendbuf);
        std::vector<T *> dataPtrs{input_ptr};
        gloo::ReduceScatterHalvingDoubling<T> algorithm(
            context, dataPtrs, static_cast<int>(size), recvElems, fn);
        algorithm.run();
        if (recv_count > 0 && recvbuf != sendbuf) {
            std::memmove(reinterpret_cast<T *>(recvbuf),
                         input_ptr,
                         recv_count * sizeof(T));
        }
        return;
    }

    // Default path: work on a private copy so sendbuf is never modified.
    // The working memory is leased from `workspace` when provided (capacity
    // reused across calls, no zero-initialization) and falls back to a
    // std::unique_ptr<T[]> otherwise. Both are exception-safe and released
    // after the result has been copied out.
    Workspace::Lease lease;
    std::unique_ptr<T[]> owned;
    T *work = nullptr;
    if (workspace != nullptr) {
        lease = workspace->acquire(size * sizeof(T));
        work = reinterpret_cast<T *>(lease.data());
    } else {
        owned.reset(new T[size]);
        work = owned.get();
    }
    T *input_ptr = reinterpret_cast<T *>(sendbuf);
    std::memcpy(work, input_ptr, size * sizeof(T));

    std::vector<T *> dataPtrs{work};
    // NOTE: ReduceScatterHalvingDoubling must be reconstructed for every call.
    // Its constructor binds the working pointer, per-round slot offsets,
    // peer send/recv buffers and round counters into member state; reusing
    // one instance across calls would reuse stale buffers/slots and is not
    // supported by Gloo.
    gloo::ReduceScatterHalvingDoubling<T> algorithm(
        context, dataPtrs, static_cast<int>(size), recvElems, fn);
    algorithm.run();

    std::memcpy(reinterpret_cast<T *>(recvbuf), work, recv_count * sizeof(T));
    // `lease` (or `owned`) is released here.
}

}  // namespace

void reduce_scatter_wrapper(const std::shared_ptr<gloo::Context> &context,
                            intptr_t sendbuf,
                            intptr_t recvbuf,
                            size_t size,
                            std::vector<int> recvElems,
                            glooDataType_t datatype,
                            ReduceOp reduceop,
                            const std::shared_ptr<Workspace> &workspace,
                            bool inplace) {
    detail::requireContext(context, "reduce_scatter");

    const auto world = static_cast<size_t>(context->size);
    if (recvElems.size() != world) {
        throw std::invalid_argument(
            "reduce_scatter: recvElems must have one entry per group rank "
            "(expected "
            + std::to_string(world) + ", got "
            + std::to_string(recvElems.size()) + ")");
    }
    uint64_t total = 0;
    for (size_t i = 0; i < recvElems.size(); ++i) {
        if (recvElems[i] < 0) {
            throw std::invalid_argument("reduce_scatter: recvElems["
                                        + std::to_string(i)
                                        + "] must be non-negative, got "
                                        + std::to_string(recvElems[i]));
        }
        total += static_cast<uint64_t>(recvElems[i]);
    }
    if (total != static_cast<uint64_t>(size)) {
        throw std::invalid_argument(
            "reduce_scatter: sum(recvElems) must equal size; got sum="
            + std::to_string(total) + ", size=" + std::to_string(size));
    }
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        const char *dtype_name = detail::glooDataTypeName(datatype);
        // Gloo's ReduceScatterHalvingDoubling is constructed with an `int`
        // count and stores `count * sizeof(T)` in an `int` byte count, so both
        // the element-count and the byte-count limits must be enforced once
        // the dtype (and therefore sizeof(T)) is known. This runs before the
        // reduce op is validated, before any workspace memory is leased or
        // input is copied, and before the algorithm is constructed. The
        // rounding Gloo performs internally (`chunkSize_ * sizeof(T)` and the
        // `recvBuf_` length) is described in collective.h and never exceeds
        // the `bytes_` limit found here.
        detail::validateReduceScatterLimits(
            size, sizeof(T), dtype_name, "reduce_scatter");
        // Validate the reduce op and build the function before borrowing any
        // workspace memory or entering Gloo.
        const gloo::ReductionFunction<T> *fn
            = getReductionFunction<T>(reduceop, dtype_name);
        reduce_scatter<T>(context,
                          sendbuf,
                          recvbuf,
                          size,
                          recvElems,
                          fn,
                          workspace.get(),
                          inplace);
    });
}

}  // namespace xoscar
