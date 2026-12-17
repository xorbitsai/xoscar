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
#include <gloo/scatter.h>

namespace xoscar {

namespace {

template <typename T>
void scatter(const std::shared_ptr<gloo::Context> &context,
             const std::vector<intptr_t> &sendbuf,
             intptr_t recvbuf,
             size_t size,
             int root,
             uint32_t tag) {
    const bool is_root = context->rank == root;

    // `size` is the number of elements in EACH slice (the recv buffer length)
    // on every rank. Gloo's ScatterOptions applies this same per-slice count
    // to every input pointer and to the output buffer.
    detail::checkedElementBytes(size, sizeof(T), "scatter");
    if (is_root
        && sendbuf.size() != static_cast<size_t>(context->size)) {
        throw std::invalid_argument(
            "scatter: root rank " + std::to_string(root)
            + " requires exactly one send buffer per group rank (expected "
            + std::to_string(context->size) + " slices, got "
            + std::to_string(sendbuf.size()) + ")");
    }
    if (size == 0) {
        return;
    }
    if (recvbuf == 0) {
        throw std::invalid_argument(
            "scatter: recvbuf must not be null when size > 0");
    }

    std::vector<T *> input_ptr;
    if (is_root) {
        input_ptr.reserve(sendbuf.size());
        for (size_t i = 0; i < sendbuf.size(); ++i) {
            if (sendbuf[i] == 0) {
                throw std::invalid_argument(
                    "scatter: root send slice " + std::to_string(i)
                    + " must not be null when size > 0");
            }
            input_ptr.emplace_back(reinterpret_cast<T *>(sendbuf[i]));
        }
    }
    // Non-root ranks deliberately ignore sendbuf completely: Gloo only
    // consumes the input buffers on the root rank.

    T *output_ptr = reinterpret_cast<T *>(recvbuf);

    gloo::ScatterOptions opts_(context);
    opts_.setInputs(input_ptr, size);
    opts_.setOutput(output_ptr, size);
    opts_.setTag(tag);
    opts_.setRoot(root);
    gloo::scatter(opts_);
}

}  // namespace

void scatter_wrapper(const std::shared_ptr<gloo::Context> &context,
                     std::vector<intptr_t> sendbuf,
                     intptr_t recvbuf,
                     size_t size,
                     glooDataType_t datatype,
                     int root,
                     uint32_t tag) {
    detail::requireContext(context, "scatter");
    detail::checkRoot(root, context->size, "scatter");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        scatter<T>(context, sendbuf, recvbuf, size, root, tag);
    });
}

}  // namespace xoscar
