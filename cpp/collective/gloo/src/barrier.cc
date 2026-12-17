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
#include <gloo/barrier.h>

namespace xoscar {

void barrier(const std::shared_ptr<gloo::Context> &context, uint32_t tag) {
    detail::requireContext(context, "barrier");
    gloo::BarrierOptions opts_(context);
    opts_.setTag(tag);
    gloo::barrier(opts_);
}
}  // namespace xoscar
