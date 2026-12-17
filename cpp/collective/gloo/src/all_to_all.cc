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
#include <gloo/alltoall.h>
#include <gloo/alltoallv.h>
#include <gloo/context.h>

namespace xoscar {

namespace {

template <typename T>
void all_to_all(const std::shared_ptr<gloo::Context> &context,
                intptr_t sendbuf,
                intptr_t recvbuf,
                size_t size,
                uint32_t tag) {
    detail::checkedElementBytes(size, sizeof(T), "all_to_all");
    if (size % static_cast<size_t>(context->size) != 0) {
        throw std::invalid_argument(
            "all_to_all: size must be divisible by the group size; got size="
            + std::to_string(size) + ", group size="
            + std::to_string(context->size));
    }
    if (size == 0) {
        return;
    }

    T *input_ptr = reinterpret_cast<T *>(sendbuf);
    T *output_ptr = reinterpret_cast<T *>(recvbuf);

    // Configure AlltoallOptions struct and call alltoall function
    gloo::AlltoallOptions opts_(context);
    opts_.setInput(input_ptr, size);
    opts_.setOutput(output_ptr, size);
    opts_.setTag(tag);

    gloo::alltoall(opts_);
}

}  // namespace

void all_to_all_wrapper(const std::shared_ptr<gloo::Context> &context,
                        intptr_t sendbuf,
                        intptr_t recvbuf,
                        size_t size,
                        glooDataType_t datatype,
                        uint32_t tag) {
    detail::requireContext(context, "all_to_all");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        all_to_all<T>(context, sendbuf, recvbuf, size, tag);
    });
}

}  // namespace xoscar
