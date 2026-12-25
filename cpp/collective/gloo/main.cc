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
#include <config.h>
#include <gloo/context.h>
#include <pybind11/chrono.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <rendezvous.h>
#include <sstream>

namespace xoscar {
#if GLOO_HAVE_TRANSPORT_TCP && defined(__linux__)
void bindSmallTcp(pybind11::module &m);
#endif
bool transport_tcp_available() { return GLOO_HAVE_TRANSPORT_TCP; }

bool transport_uv_available() { return GLOO_HAVE_TRANSPORT_UV; }
}  // namespace xoscar
PYBIND11_MAKE_OPAQUE(std::vector<std::string>);
PYBIND11_MODULE(xoscar_pygloo, m, pybind11::mod_gil_not_used()) {
    m.doc()
        = "Low-level Gloo bindings for xoscar collectives.\n\n"
          "All buffer arguments are raw integer addresses (for example "
          "``numpy.ndarray.ctypes.data``); the caller must keep the arrays and "
          "the context alive for the duration of the call and is responsible "
          "for "
          "their capacity (the bindings cannot infer allocation sizes). "
          "``size`` "
          "is always an element count, ``tag`` is a Gloo-only collective tag "
          "and "
          "``root``/``peer`` are group-local ranks. Blocking collective calls "
          "(allreduce, allgather, allgatherv, reduce, scatter, gather, "
          "broadcast, "
          "all_to_all, barrier, reduce_scatter on Linux) and send/recv release "
          "the GIL while they wait; do not share mutable Python state between "
          "the calling thread and the native code. invalid metadata raises "
          "ValueError/TypeError; Gloo runtime failures raise RuntimeError.";

    m.def("transport_tcp_available",
          &xoscar::transport_tcp_available,
          "transport_tcp_available");

    m.def("transport_uv_available",
          &xoscar::transport_uv_available,
          "transport_uv_available");
    pybind11::bind_vector<std::vector<std::string>>(m, "StringVector");

    pybind11::enum_<xoscar::ReduceOp>(m, "ReduceOp", pybind11::arithmetic())
        .value("SUM", xoscar::ReduceOp::SUM)
        .value("PRODUCT", xoscar::ReduceOp::PRODUCT)
        .value("MIN", xoscar::ReduceOp::MIN)
        .value("MAX", xoscar::ReduceOp::MAX)
        .value("BAND", xoscar::ReduceOp::BAND)
        .value("BOR", xoscar::ReduceOp::BOR)
        .value("BXOR", xoscar::ReduceOp::BXOR)
        .value("UNUSED", xoscar::ReduceOp::UNUSED)
        .export_values();

    // NOTE: deliberately no export_values() here. Exporting would overwrite
    // the module-level SUM exported by ReduceOp above. Use
    // AllreduceAlgorithm.UNSPECIFIED / .RING / .BCUBE; the legacy .SUM alias
    // (value 0, same as UNSPECIFIED) is kept for backwards compatibility.
    pybind11::enum_<gloo::detail::AllreduceOptionsImpl::Algorithm>(
        m, "AllreduceAlgorithm", pybind11::arithmetic())
        .value("UNSPECIFIED",
               gloo::detail::AllreduceOptionsImpl::Algorithm::UNSPECIFIED)
        .value("RING", gloo::detail::AllreduceOptionsImpl::Algorithm::RING)
        .value("BCUBE", gloo::detail::AllreduceOptionsImpl::Algorithm::BCUBE)
        .value("SUM",
               gloo::detail::AllreduceOptionsImpl::Algorithm::UNSPECIFIED);
    m.attr("RING") = m.attr("AllreduceAlgorithm").attr("RING");
    m.attr("BCUBE") = m.attr("AllreduceAlgorithm").attr("BCUBE");

    pybind11::enum_<xoscar::glooDataType_t>(
        m, "GlooDataType_t", pybind11::arithmetic())
        .value("glooInt8", xoscar::glooDataType_t::glooInt8)
        .value("glooUint8", xoscar::glooDataType_t::glooUint8)
        .value("glooInt32", xoscar::glooDataType_t::glooInt32)
        .value("glooUint32", xoscar::glooDataType_t::glooUint32)
        .value("glooInt64", xoscar::glooDataType_t::glooInt64)
        .value("glooUint64", xoscar::glooDataType_t::glooUint64)
        .value("glooFloat16", xoscar::glooDataType_t::glooFloat16)
        .value("glooFloat32", xoscar::glooDataType_t::glooFloat32)
        .value("glooFloat64", xoscar::glooDataType_t::glooFloat64)
        .export_values();

    // Reusable scratch-space pool for non-root reduce and non-inplace
    // reduce_scatter. Buffers are leased per call (thread-safe), reused by
    // capacity and never zero-initialized.
    pybind11::class_<xoscar::Workspace, std::shared_ptr<xoscar::Workspace>>(
        m, "Workspace")
        .def(pybind11::init<size_t, size_t>(),
             pybind11::arg("max_retain_bytes")
             = xoscar::Workspace::kDefaultMaxRetainBytes,
             pybind11::arg("max_buffers")
             = xoscar::Workspace::kDefaultMaxBuffers,
             "Create a scratch-space workspace.\n\n"
             "max_retain_bytes (default 64 MiB) and max_buffers (default 4) "
             "bound the memory retained for reuse after leases are released.")
        .def("clear",
             &xoscar::Workspace::clear,
             "Release all currently free (unleased) buffers.")
        .def("stats",
             &xoscar::Workspace::stats,
             "Return counters: allocs, reuses, releases, retained_bytes, "
             "peak_retained_bytes, peak_allocated_bytes, buffers.")
        .def_property_readonly("max_retain_bytes",
                               &xoscar::Workspace::max_retain_bytes)
        .def_property_readonly("max_buffers", &xoscar::Workspace::max_buffers);

    m.def("allreduce",
          &xoscar::allreduce_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("reduceop") = xoscar::ReduceOp::SUM,
          pybind11::arg("algorithm") = gloo::AllreduceOptions::Algorithm::RING,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());

    m.def("allgather",
          &xoscar::allgather_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("allgatherv",
          &xoscar::allgatherv_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("tag") = 0,
          pybind11::arg("counts") = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());

    m.def("reduce",
          &xoscar::reduce_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("reduceop") = xoscar::ReduceOp::SUM,
          pybind11::arg("root") = 0,
          pybind11::arg("tag") = 0,
          pybind11::arg("workspace") = nullptr,
          pybind11::call_guard<pybind11::gil_scoped_release>());

    m.def(
        "scatter",
        [](const std::shared_ptr<gloo::Context> &context,
           const std::optional<std::vector<intptr_t>> &sendbuf,
           intptr_t recvbuf,
           size_t size,
           xoscar::glooDataType_t datatype,
           int root,
           uint32_t tag) {
            xoscar::scatter_wrapper(context,
                                    sendbuf.value_or(std::vector<intptr_t>{}),
                                    recvbuf,
                                    size,
                                    datatype,
                                    root,
                                    tag);
        },
        pybind11::arg("context") = nullptr,
        pybind11::arg("sendbuf") = pybind11::none(),
        pybind11::arg("recvbuf") = nullptr,
        pybind11::arg("size") = nullptr,
        pybind11::arg("datatype") = nullptr,
        pybind11::arg("root") = 0,
        pybind11::arg("tag") = 0,
        pybind11::call_guard<pybind11::gil_scoped_release>());

    m.def("gather",
          &xoscar::gather_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("root") = 0,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());

    m.def("send",
          &xoscar::send_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("peer") = nullptr,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("recv",
          &xoscar::recv_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("peer") = nullptr,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());

    m.def("broadcast",
          &xoscar::broadcast_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("root") = 0,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());

    // Pure arithmetic helpers describing Gloo reduce_scatter's 32-bit limits.
    // They are available on every platform (the reduce_scatter collective
    // itself is Linux-only) so the Python layer and tests can check the
    // boundary without allocating huge buffers. `element_size` is restricted
    // to the sizes of the supported Gloo dtypes (1..8 bytes).
    auto validateReduceScatterElementSize = [](int64_t element_size) -> size_t {
        if (element_size <= 0
            || static_cast<uint64_t>(element_size)
                   > xoscar::detail::kMaxGlooElementSize) {
            throw std::invalid_argument(
                "element_size must be between 1 and "
                + std::to_string(xoscar::detail::kMaxGlooElementSize)
                + " bytes (the largest supported Gloo dtype), got "
                + std::to_string(element_size));
        }
        return static_cast<size_t>(element_size);
    };
    m.def(
        "gloo_reduce_scatter_max_elements",
        [validateReduceScatterElementSize](int64_t element_size) -> size_t {
            return xoscar::detail::maxReduceScatterElements(
                validateReduceScatterElementSize(element_size));
        },
        pybind11::arg("element_size"),
        "Largest element count accepted by Gloo reduce_scatter for a dtype of "
        "``element_size`` bytes: ``INT_MAX // element_size``.\n\n"
        "Gloo's ReduceScatterHalvingDoubling stores ``count * sizeof(T)`` in "
        "a 32-bit int, so both the element count (``int count_``) and the "
        "byte count must fit in INT_MAX. ``element_size`` must be in [1, 8] "
        "(the supported Gloo dtypes are at most 8 bytes wide).");
    m.def(
        "gloo_reduce_scatter_validate_size",
        [validateReduceScatterElementSize](int64_t size, int64_t element_size) {
            if (size < 0) {
                throw std::invalid_argument(
                    "gloo_reduce_scatter_validate_size: size must be "
                    "non-negative, got "
                    + std::to_string(size));
            }
            xoscar::detail::validateReduceScatterLimits(
                static_cast<size_t>(size),
                validateReduceScatterElementSize(element_size),
                nullptr,
                "reduce_scatter");
        },
        pybind11::arg("size"),
        pybind11::arg("element_size"),
        "Validate ``size`` elements of ``element_size`` bytes against Gloo "
        "reduce_scatter's limits.\n\n"
        "Raises ``ValueError`` when the element count exceeds INT_MAX or when "
        "``size * element_size`` exceeds INT_MAX (the byte count Gloo stores "
        "in an ``int``). Does not allocate or touch any buffer.");
#ifdef __linux__
    m.def("reduce_scatter",
          &xoscar::reduce_scatter_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("recvElems") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("reduceop") = xoscar::ReduceOp::SUM,
          pybind11::arg("workspace") = nullptr,
          pybind11::arg("inplace") = false,
          pybind11::call_guard<pybind11::gil_scoped_release>());
#endif
    m.def("all_to_all",
          &xoscar::all_to_all_wrapper,
          pybind11::arg("context") = nullptr,
          pybind11::arg("sendbuf") = nullptr,
          pybind11::arg("recvbuf") = nullptr,
          pybind11::arg("size") = nullptr,
          pybind11::arg("datatype") = nullptr,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());

    m.def("barrier",
          &xoscar::barrier,
          pybind11::arg("context") = nullptr,
          pybind11::arg("tag") = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());

    pybind11::class_<gloo::Context, std::shared_ptr<gloo::Context>>(m,
                                                                    "Context")
        .def(pybind11::init<int, int, int>(),
             pybind11::arg("rank") = nullptr,
             pybind11::arg("size") = nullptr,
             pybind11::arg("base") = 2)
        .def("getDevice", &gloo::Context::getDevice)
        .def_readonly("rank", &gloo::Context::rank)
        .def_readonly("size", &gloo::Context::size)
        .def_readwrite("base", &gloo::Context::base)
        // .def("getPair", &gloo::Context::getPair)
        .def("createUnboundBuffer", &gloo::Context::createUnboundBuffer)
        .def("nextSlot", &gloo::Context::nextSlot)
        .def("closeConnections", &gloo::Context::closeConnections)
        .def("setTimeout", &gloo::Context::setTimeout)
        .def("getTimeout", &gloo::Context::getTimeout);

    xoscar::transport::def_transport_module(m);
    xoscar::rendezvous::def_rendezvous_module(m);
#if GLOO_HAVE_TRANSPORT_TCP && defined(__linux__)
    xoscar::bindSmallTcp(m);
#endif
}
