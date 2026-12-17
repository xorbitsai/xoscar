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
#include <gloo/types.h>

namespace xoscar {

namespace {

template <typename T>
void recv(const std::shared_ptr<gloo::Context> &context,
          intptr_t recvbuf,
          size_t size,
          int peer,
          uint32_t tag) {
    if (peer < 0 || peer >= context->size) {
        throw std::invalid_argument(
            "recv: peer must be a group-local rank in [0, "
            + std::to_string(context->size) + "), got "
            + std::to_string(peer));
    }
    if (context->rank == peer)
        throw std::runtime_error(
            "peer equals to current rank. Please specify other peer values.");

    detail::checkedElementBytes(size, sizeof(T), "recv");
    auto outputBuffer = context->createUnboundBuffer(
        reinterpret_cast<T *>(recvbuf), size * sizeof(T));

    constexpr uint8_t kSendRecvSlotPrefix = 0x09;
    gloo::Slot slot = gloo::Slot::build(kSendRecvSlotPrefix, tag);

    outputBuffer->recv(peer, slot);
    outputBuffer->waitRecv(context->getTimeout());
}

}  // namespace

void recv_wrapper(const std::shared_ptr<gloo::Context> &context,
                  intptr_t recvbuf,
                  size_t size,
                  glooDataType_t datatype,
                  int peer,
                  uint32_t tag) {
    detail::requireContext(context, "recv");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        recv<T>(context, recvbuf, size, peer, tag);
    });
}
}  // namespace xoscar
