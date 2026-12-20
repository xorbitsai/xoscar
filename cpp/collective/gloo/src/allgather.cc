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
#include <gloo/allgather.h>
#include <gloo/allgatherv.h>
#include <gloo/context.h>

namespace xoscar {

namespace {

template <typename T>
void allgather(const std::shared_ptr<gloo::Context> &context,
               intptr_t sendbuf,
               intptr_t recvbuf,
               size_t size,
               uint32_t tag) {
    const size_t total = detail::checkedMul(size,
                                            static_cast<size_t>(context->size),
                                            "allgather: size * group size");
    detail::checkedElementBytes(total, sizeof(T), "allgather");
    if (size == 0) {
        return;
    }

    gloo::AllgatherOptions opts_(context);
    opts_.setInput(reinterpret_cast<T *>(sendbuf), size);
    opts_.setOutput(reinterpret_cast<T *>(recvbuf), total);
    opts_.setTag(tag);
    gloo::allgather(opts_);
}

template <typename T>
void allgatherv(const std::shared_ptr<gloo::Context> &context,
                intptr_t sendbuf,
                intptr_t recvbuf,
                const std::vector<size_t> &elements,
                uint32_t tag) {
    size_t total = 0;
    for (const auto count : elements) {
        total += count;
    }
    detail::checkedElementBytes(total, sizeof(T), "allgatherv");
    if (total == 0) {
        // Every rank has zero elements: nothing to exchange.
        return;
    }

    gloo::AllgathervOptions opts_(context);
    opts_.setInput(reinterpret_cast<T *>(sendbuf),
                   elements[static_cast<size_t>(context->rank)]);
    opts_.setOutput(reinterpret_cast<T *>(recvbuf), elements);
    opts_.setTag(tag);
    gloo::allgatherv(opts_);
}

}  // namespace

void allgather_wrapper(const std::shared_ptr<gloo::Context> &context,
                       intptr_t sendbuf,
                       intptr_t recvbuf,
                       size_t size,
                       glooDataType_t datatype,
                       uint32_t tag) {
    detail::requireContext(context, "allgather");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        allgather<T>(context, sendbuf, recvbuf, size, tag);
    });
}

void allgatherv_wrapper(const std::shared_ptr<gloo::Context> &context,
                        intptr_t sendbuf,
                        intptr_t recvbuf,
                        size_t size,
                        glooDataType_t datatype,
                        uint32_t tag,
                        const std::optional<std::vector<int64_t>> &counts) {
    detail::requireContext(context, "allgatherv");
    if (!counts.has_value()) {
        // Legacy equal-count behaviour: `size` elements per rank.
        dispatchDataType(datatype, [&](auto type_tag) {
            using T = decltype(type_tag);
            allgather<T>(context, sendbuf, recvbuf, size, tag);
        });
        return;
    }

    // Unequal-count path. Validate the metadata (independent of dtype) before
    // dispatching: counts length, non-negativity, local count == size and
    // overflow. The total recv element count is sum(counts).
    const auto elements = detail::validateAllgathervCounts(
        *counts, size, context->size, context->rank);
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        allgatherv<T>(context, sendbuf, recvbuf, elements, tag);
    });
}

}  // namespace xoscar
