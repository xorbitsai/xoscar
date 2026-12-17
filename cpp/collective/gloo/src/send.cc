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
#include <iostream>
namespace xoscar {

namespace {

template <typename T>
void send(const std::shared_ptr<gloo::Context> &context,
          intptr_t sendbuf,
          size_t size,
          int peer,
          uint32_t tag) {
    if (peer < 0 || peer >= context->size) {
        throw std::invalid_argument(
            "send: peer must be a group-local rank in [0, "
            + std::to_string(context->size) + "), got "
            + std::to_string(peer));
    }
    if (context->rank == peer)
        throw std::runtime_error(
            "peer equals to current rank. Please specify other peer values.");

    detail::checkedElementBytes(size, sizeof(T), "send");
    auto inputBuffer = context->createUnboundBuffer(
        reinterpret_cast<T *>(sendbuf), size * sizeof(T));

    constexpr uint8_t kSendRecvSlotPrefix = 0x09;
    gloo::Slot slot = gloo::Slot::build(kSendRecvSlotPrefix, tag);

    inputBuffer->send(peer, slot);
    inputBuffer->waitSend(context->getTimeout());
}

}  // namespace

void send_wrapper(const std::shared_ptr<gloo::Context> &context,
                  intptr_t sendbuf,
                  size_t size,
                  glooDataType_t datatype,
                  int peer,
                  uint32_t tag) {
    detail::requireContext(context, "send");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        send<T>(context, sendbuf, size, peer, tag);
    });
}
}  // namespace xoscar
