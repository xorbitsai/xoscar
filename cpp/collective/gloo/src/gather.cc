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
#include <gloo/gather.h>

namespace xoscar {

namespace {

template <typename T>
void gather(const std::shared_ptr<gloo::Context> &context,
            intptr_t sendbuf,
            intptr_t recvbuf,
            size_t size,
            int root,
            uint32_t tag) {
    const size_t total = detail::checkedMul(
        size, static_cast<size_t>(context->size),
        "gather: size * group size");
    detail::checkedElementBytes(total, sizeof(T), "gather");
    if (size == 0) {
        return;
    }

    // Configure GatherOptions struct
    gloo::GatherOptions opts_(context);

    T *input_ptr = reinterpret_cast<T *>(sendbuf);
    opts_.setInput(input_ptr, size);

    if (root == context->rank) {
        T *output_ptr = reinterpret_cast<T *>(recvbuf);
        opts_.setOutput(output_ptr, total);
    }
    opts_.setRoot(root);
    opts_.setTag(tag);

    gloo::gather(opts_);
}

}  // namespace

void gather_wrapper(const std::shared_ptr<gloo::Context> &context,
                    intptr_t sendbuf,
                    intptr_t recvbuf,
                    size_t size,
                    glooDataType_t datatype,
                    int root,
                    uint32_t tag) {
    detail::requireContext(context, "gather");
    detail::checkRoot(root, context->size, "gather");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        gather<T>(context, sendbuf, recvbuf, size, root, tag);
    });
}

}  // namespace xoscar
