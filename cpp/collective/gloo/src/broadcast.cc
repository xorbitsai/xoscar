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
#include <gloo/broadcast.h>
#include <gloo/reduce.h>

namespace xoscar {

namespace {

template <typename T>
void broadcast(const std::shared_ptr<gloo::Context> &context,
               intptr_t sendbuf,
               intptr_t recvbuf,
               size_t size,
               int root,
               uint32_t tag) {
    detail::checkedElementBytes(size, sizeof(T), "broadcast");
    if (size == 0) {
        return;
    }

    gloo::BroadcastOptions opts_(context);

    if (context->rank == root && sendbuf != 0) {
        // A null sendbuf on the root (in-place broadcast) leaves the input
        // unset so Gloo uses the output buffer as the broadcast source.
        T *input_ptr = reinterpret_cast<T *>(sendbuf);
        opts_.setInput(input_ptr, size);
    }
    T *output_ptr = reinterpret_cast<T *>(recvbuf);
    opts_.setOutput(output_ptr, size);

    opts_.setRoot(root);
    opts_.setTag(tag);

    gloo::broadcast(opts_);
}

}  // namespace

void broadcast_wrapper(const std::shared_ptr<gloo::Context> &context,
                       intptr_t sendbuf,
                       intptr_t recvbuf,
                       size_t size,
                       glooDataType_t datatype,
                       int root,
                       uint32_t tag) {
    detail::requireContext(context, "broadcast");
    detail::checkRoot(root, context->size, "broadcast");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        broadcast<T>(context, sendbuf, recvbuf, size, root, tag);
    });
}

}  // namespace xoscar
