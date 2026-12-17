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
#include <gloo/reduce.h>

#include <memory>

namespace xoscar {

namespace {

template <typename T>
void reduce(const std::shared_ptr<gloo::Context> &context,
            intptr_t sendbuf,
            intptr_t recvbuf,
            size_t size,
            gloo::ReduceOptions::Func fn,
            int root,
            uint32_t tag,
            Workspace *workspace) {
    T *input_ptr = reinterpret_cast<T *>(sendbuf);
    const bool is_root = context->rank == root;

    // Root reduces straight into the caller's output buffer; the non-root
    // output buffer is never touched because Gloo requires scratch space on
    // every rank. The scratch array has automatic storage duration (either a
    // borrowed workspace lease or a std::unique_ptr<T[]>) so it is released
    // on every exit path, including exceptions from options setup or the
    // collective itself.
    std::unique_ptr<T[]> owned;
    Workspace::Lease lease;
    T *output_ptr = nullptr;
    if (is_root) {
        output_ptr = reinterpret_cast<T *>(recvbuf);
    } else if (workspace != nullptr) {
        lease = workspace->acquire(size * sizeof(T));
        output_ptr = reinterpret_cast<T *>(lease.data());
    } else {
        owned.reset(new T[size]);
        output_ptr = owned.get();
    }

    gloo::ReduceOptions opts_(context);
    opts_.setInput(input_ptr, size);
    opts_.setOutput(output_ptr, size);
    opts_.setReduceFunction(fn);
    opts_.setRoot(root);
    opts_.setTag(tag);
    gloo::reduce(opts_);
    // `lease`/`owned` are released here, after the collective has completed.
}

}  // namespace

void reduce_wrapper(const std::shared_ptr<gloo::Context> &context,
                    intptr_t sendbuf,
                    intptr_t recvbuf,
                    size_t size,
                    glooDataType_t datatype,
                    ReduceOp reduceop,
                    int root,
                    uint32_t tag,
                    const std::shared_ptr<Workspace> &workspace) {
    detail::requireContext(context, "reduce");
    detail::checkRoot(root, context->size, "reduce");
    dispatchDataType(datatype, [&](auto type_tag) {
        using T = decltype(type_tag);
        detail::checkedElementBytes(size, sizeof(T), "reduce");
        // Validate the reduction function before leasing/allocating scratch
        // space or entering Gloo.
        auto fn = toFunction<T>(reduceop, detail::glooDataTypeName(datatype));
        if (size == 0) {
            return;
        }
        reduce<T>(context, sendbuf, recvbuf, size, fn, root, tag,
                  workspace.get());
    });
}

}  // namespace xoscar
