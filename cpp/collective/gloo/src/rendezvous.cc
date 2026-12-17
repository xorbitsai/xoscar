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

#include "tcp_store.hpp"

#include <config.h>
#include <gloo/rendezvous/context.h>
#include <gloo/rendezvous/file_store.h>
#include <gloo/rendezvous/hash_store.h>
#include <gloo/rendezvous/prefix_store.h>
#include <gloo/rendezvous/store.h>
#include <iostream>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <rendezvous.h>

namespace xoscar {
namespace rendezvous {
constexpr std::chrono::milliseconds kDefaultTimeout = std::chrono::seconds(30);
void def_rendezvous_module(pybind11::module &m) {
    pybind11::module rendezvous
        = m.def_submodule("rendezvous", "This is a rendezvous module");

    // Context is non-polymorphic, while rendezvous::Context has a vtable.
    // Its Context base can have a nonzero offset, so disable pybind's simple
    // inheritance cast optimization even though there is only one base.
    pybind11::class_<gloo::rendezvous::Context,
                     gloo::Context,
                     std::shared_ptr<gloo::rendezvous::Context>>(
        rendezvous, "Context", pybind11::multiple_inheritance())
        .def(pybind11::init<int, int, int>(),
             pybind11::arg("rank") = nullptr,
             pybind11::arg("size") = nullptr,
             pybind11::arg("base") = 2)
        .def(
            "connectFullMesh",
            [](gloo::rendezvous::Context &self,
               std::shared_ptr<gloo::rendezvous::Store> store,
               std::shared_ptr<gloo::transport::Device> dev,
               bool release_gil) {
                if (release_gil) {
                    // Only safe when the store is purely native (for example
                    // TCPStore / PrefixStore over TCPStore). CustomStore calls
                    // back into Python from set/get/wait, so its callers must
                    // leave release_gil at its default (False).
                    pybind11::gil_scoped_release release;
                    self.connectFullMesh(store, dev);
                } else {
                    self.connectFullMesh(store, dev);
                }
            },
            pybind11::arg("store").none(false),
            pybind11::arg("dev").none(false),
            pybind11::kw_only(),
            pybind11::arg("release_gil") = false);

    pybind11::class_<gloo::rendezvous::Store,
                     std::shared_ptr<gloo::rendezvous::Store>>(rendezvous,
                                                               "Store")
        .def("set", &gloo::rendezvous::Store::set)
        .def("get", &gloo::rendezvous::Store::get);

    pybind11::class_<TCPStoreOptions>(rendezvous, "TCPStoreOptions")
        .def(pybind11::init())
        .def_readwrite("port", &TCPStoreOptions::port)
        .def_readwrite("isServer", &TCPStoreOptions::isServer)
        .def_readwrite("numWorkers", &TCPStoreOptions::numWorkers)
        .def_readwrite("waitWorkers", &TCPStoreOptions::waitWorkers)
        .def_readwrite("timeout", &TCPStoreOptions::timeout)
        .def_readwrite("multiTenant", &TCPStoreOptions::multiTenant);

    pybind11::class_<TCPStore,
                     gloo::rendezvous::Store,
                     std::shared_ptr<TCPStore>>(rendezvous, "TCPStore")
        .def(pybind11::init<std::string, const TCPStoreOptions &>(),
             pybind11::arg("host"),
             pybind11::arg("opts"),
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("wait",
             pybind11::overload_cast<const std::vector<std::string> &>(
                 &TCPStore::wait),
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("wait",
             pybind11::overload_cast<const std::vector<std::string> &,
                                     const std::chrono::milliseconds &>(
                 &TCPStore::wait),
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("set", &TCPStore::set)
        .def("get", &TCPStore::get)
        // Raw bytes round-trip helpers backed by setTCP/getTCP/deleteKey.
        // The old set/get helpers (list-of-char payloads) are kept for
        // backwards compatibility.
        .def(
            "set_bytes",
            [](TCPStore &self,
               const std::string &key,
               const pybind11::bytes &value) {
                std::string raw = value;
                std::vector<uint8_t> bytes(raw.begin(), raw.end());
                pybind11::gil_scoped_release release;
                self.setTCP(key, bytes);
            },
            pybind11::arg("key"),
            pybind11::arg("value"))
        .def(
            "get_bytes",
            [](TCPStore &self, const std::string &key) {
                std::vector<uint8_t> value;
                {
                    pybind11::gil_scoped_release release;
                    value = self.getTCP(key);
                }
                return pybind11::bytes(
                    reinterpret_cast<const char *>(value.data()),
                    value.size());
            },
            pybind11::arg("key"))
        .def(
            "delete_key",
            [](TCPStore &self, const std::string &key) {
                pybind11::gil_scoped_release release;
                return self.deleteKey(key);
            },
            pybind11::arg("key"));

    pybind11::class_<gloo::rendezvous::FileStore,
                     gloo::rendezvous::Store,
                     std::shared_ptr<gloo::rendezvous::FileStore>>(rendezvous,
                                                                   "FileStore")
        .def(pybind11::init<const std::string &>())
        .def("set", &gloo::rendezvous::FileStore::set)
        .def("get", &gloo::rendezvous::FileStore::get);

    pybind11::class_<gloo::rendezvous::HashStore,
                     gloo::rendezvous::Store,
                     std::shared_ptr<gloo::rendezvous::HashStore>>(rendezvous,
                                                                   "HashStore")
        .def(pybind11::init([]() { return new gloo::rendezvous::HashStore(); }))
        .def("set", &gloo::rendezvous::HashStore::set)
        .def("get", &gloo::rendezvous::HashStore::get);

    pybind11::class_<gloo::rendezvous::PrefixStore,
                     gloo::rendezvous::Store,
                     std::shared_ptr<gloo::rendezvous::PrefixStore>>(
        rendezvous, "PrefixStore")
        .def(pybind11::init<const std::string &,
                            std::shared_ptr<gloo::rendezvous::Store>>(),
             pybind11::arg("prefix"),
             pybind11::arg("store").none(false))
        .def("set", &gloo::rendezvous::PrefixStore::set)
        .def("get", &gloo::rendezvous::PrefixStore::get);

    class CustomStore : public gloo::rendezvous::Store {
    public:
        explicit CustomStore(const pybind11::object &real_store_py_object)
            : real_store_py_object_(real_store_py_object) {}

        virtual ~CustomStore() {}

        void set(const std::string &key,
                 const std::vector<char> &data) override {
            pybind11::str py_key(key.data(), key.size());
            pybind11::bytes py_data(data.data(), data.size());
            auto set_func = real_store_py_object_.attr("set_tcp");
            set_func(py_key, py_data);
        }

        std::vector<char> get(const std::string &key) override {
            /// Wait until key being ready.
            wait({key});

            pybind11::str py_key(key.data(), key.size());
            auto get_func = real_store_py_object_.attr("get_tcp");
            pybind11::bytes data = get_func(py_key);
            std::string ret_str = data;
            std::vector<char> ret(ret_str.data(),
                                  ret_str.data() + ret_str.size());
            return ret;
        }

        void wait(const std::vector<std::string> &keys) override {
            wait(keys, xoscar::rendezvous::kDefaultTimeout);
        }

        void wait(const std::vector<std::string> &keys,
                  const std::chrono::milliseconds &timeout) override {
            // We now ignore the timeout_ms.

            pybind11::list py_keys = pybind11::cast(keys);
            auto wait_func = real_store_py_object_.attr("wait");
            wait_func(py_keys);
        }

        void delKeys(const std::vector<std::string> &keys) {
            pybind11::list py_keys = pybind11::cast(keys);
            auto del_keys_func = real_store_py_object_.attr("del_keys");
            del_keys_func(py_keys);
        }

    protected:
        const pybind11::object real_store_py_object_;
    };

    pybind11::class_<CustomStore,
                     gloo::rendezvous::Store,
                     std::shared_ptr<CustomStore>>(rendezvous, "CustomStore")
        .def(pybind11::init<const pybind11::object &>())
        .def("set", &CustomStore::set)
        .def("get", &CustomStore::get)
        .def("delKeys", &CustomStore::delKeys);
}
}  // namespace rendezvous
}  // namespace xoscar
