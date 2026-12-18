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
#include <gloo/allreduce.h>

namespace xoscar {

namespace {

template <typename T>
void allreduce(const std::shared_ptr<gloo::Context> &context,
               intptr_t sendbuf,
               intptr_t recvbuf,
               size_t size,
               gloo::AllreduceOptions::Func fn,
               gloo::AllreduceOptions::Algorithm algorithm,
               uint32_t tag) {
    // AllreduceOptions already accepts single input/output pointers, so no
    // per-call std::vector allocations are needed here.
    gloo::AllreduceOptions opts_(context);
    opts_.setInput(reinterpret_cast<T *>(sendbuf), size);
    opts_.setOutput(reinterpret_cast<T *>(recvbuf), size);
    opts_.setAlgorithm(algorithm);
    opts_.setReduceFunction(fn);
    opts_.setTag(tag);
    gloo::allreduce(opts_);
}

}  // namespace

void allreduce_wrapper(const std::shared_ptr<gloo::Context> &context,
                       intptr_t sendbuf,
                       intptr_t recvbuf,
                       size_t size,
                       glooDataType_t datatype,
                       ReduceOp reduceop,
                       gloo::AllreduceOptions::Algorithm algorithm,
                       uint32_t tag) {
    detail::requireContext(context, "allreduce");
    if (algorithm != gloo::AllreduceOptions::Algorithm::UNSPECIFIED
        && algorithm != gloo::AllreduceOptions::Algorithm::RING
        && algorithm != gloo::AllreduceOptions::Algorithm::BCUBE) {
        throw std::invalid_argument(
            "allreduce: unsupported algorithm value "
            + std::to_string(static_cast<int>(algorithm))
            + " (expected UNSPECIFIED, RING or BCUBE)");
    }
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        detail::checkedElementBytes(size, sizeof(T), "allreduce");
        auto fn = toFunction<T>(reduceop, detail::glooDataTypeName(datatype));
        if (size == 0) {
            return;
        }
        allreduce<T>(context, sendbuf, recvbuf, size, fn, algorithm, tag);
    });
}

}  // namespace xoscar
