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

#include <cmath>
#include <config.h>
#include <gloo/rendezvous/context.h>
#include <gloo/rendezvous/file_store.h>
#include <gloo/rendezvous/hash_store.h>
#include <gloo/rendezvous/prefix_store.h>
#include <gloo/rendezvous/store.h>
#include <iostream>
#include <memory>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <rendezvous.h>
#include <utility>

namespace xoscar {
namespace rendezvous {
constexpr std::chrono::milliseconds kDefaultTimeout = std::chrono::seconds(30);

namespace {

// Parses an optional timeout_ms argument accepted by TCPStore read methods:
// None -> std::nullopt (use the native default bound); int/float ->
// milliseconds; datetime.timedelta -> milliseconds. Non-positive/very small
// values clamp to 1 ms so an explicit budget never means "wait forever".
std::optional<std::chrono::milliseconds>
parse_timeout_ms(const pybind11::object &timeout, const char *api) {
    if (timeout.is_none()) {
        return std::nullopt;
    }
    PyObject *raw = timeout.ptr();
    double timeoutMs = 0.0;
    if (PyLong_Check(raw) || PyFloat_Check(raw)) {
        timeoutMs = PyFloat_AsDouble(raw);
        if (timeoutMs == -1.0 && PyErr_Occurred()) {
            throw pybind11::error_already_set();
        }
    } else if (PyObject_HasAttrString(raw, "total_seconds")) {
        pybind11::object total = timeout.attr("total_seconds")();
        timeoutMs = pybind11::cast<double>(total) * 1000.0;
    } else {
        throw pybind11::type_error(
            std::string(api)
            + ": timeout_ms must be milliseconds (int/float), a "
              "datetime.timedelta, or None");
    }
    if (timeoutMs != timeoutMs) {  // NaN
        throw pybind11::value_error(std::string(api)
                                    + ": timeout_ms must not be NaN");
    }
    double rounded = timeoutMs <= 1.0 ? 1.0 : std::round(timeoutMs);
    if (rounded > 2147483647.0) {
        rounded = 2147483647.0;
    }
    return std::chrono::milliseconds(static_cast<std::int64_t>(rounded));
}

// Accepts bytes, bytearray, memoryview, any buffer-protocol object, or an
// iterable of ints (what Python's bytes(obj) accepts) and copies it into a
// native byte vector. Runs with the GIL held.
std::vector<std::uint8_t> to_byte_vector(const pybind11::object &value) {
    // Equivalent to Python's bytes(value): accepts bytes/bytearray/memoryview,
    // any buffer-protocol object and any iterable of ints.
    PyObject *raw = PyObject_CallOneArg(
        reinterpret_cast<PyObject *>(&PyBytes_Type), value.ptr());
    if (raw == nullptr) {
        throw pybind11::error_already_set();
    }
    pybind11::object as_bytes
        = pybind11::reinterpret_steal<pybind11::object>(raw);
    char *data = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(as_bytes.ptr(), &data, &size) != 0) {
        throw pybind11::error_already_set();
    }
    return std::vector<std::uint8_t>(
        reinterpret_cast<const std::uint8_t *>(data),
        reinterpret_cast<const std::uint8_t *>(data) + size);
}

}  // namespace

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
                    // Safe for every store: Python-callback stores
                    // (CustomStore, directly or wrapped in PrefixStore)
                    // reacquire the GIL in every entry point before touching
                    // Python and release it again before returning to native
                    // Gloo code (their destructor also decrefs under the GIL).
                    // Purely native stores (TCPStore / PrefixStore over
                    // TCPStore) never touch Python at all.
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
             pybind11::call_guard<pybind11::gil_scoped_release>(),
             "Block until all keys exist, bounded by the store timeout "
             "(default 300 s). Releases the GIL. A deadline expiry raises "
             "RuntimeError containing 'timed out' (mapped to "
             "StoreTimeoutError by session); a stalled CHECK is bounded and "
             "never returns success after the deadline.")
        .def(
            "wait",
            pybind11::overload_cast<const std::vector<std::string> &,
                                    const std::chrono::milliseconds &>(
                &TCPStore::wait),
            pybind11::call_guard<pybind11::gil_scoped_release>(),
            "Block until all keys exist. timeout is ONE total deadline for the "
            "whole call, including waiting for the activeOpLock_ and every "
            "CHECK poll. Releases the GIL. Raises RuntimeError containing "
            "'timed out' on expiry.")
        // Existence query: returns True iff every key is currently present.
        // CHECK is synchronous and never registers a server-side waiter, so it
        // is safe to poll after a timed-out wait. The optional timeout bounds
        // the wait for the CHECK response: timeout_ms accepts int/float
        // milliseconds or a datetime.timedelta; None uses a small default
        // bound (min(store timeout, 1 s)). On a response timeout the native
        // connection is reset and a non-timeout RuntimeError is raised.
        .def(
            "check",
            [](TCPStore &self,
               const std::vector<std::string> &keys,
               const pybind11::object &timeout) {
                const auto bound = parse_timeout_ms(timeout, "TCPStore.check");
                pybind11::gil_scoped_release release;
                if (!bound) {
                    return self.check(keys);
                }
                return self.check(keys, *bound);
            },
            pybind11::arg("keys"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Return True iff all keys exist (synchronous CHECK request, "
            "never registers a waiter). Releases the GIL. timeout_ms accepts "
            "milliseconds (int/float) or datetime.timedelta and is ONE total "
            "deadline covering the activeOpLock_ wait, CHECK send and "
            "response receive (final verification included); None uses the "
            "default total bound min(store timeout, 1000 ms). A stalled CHECK "
            "or expired deadline raises a non-timeout RuntimeError (no "
            "lowercase 'timed out') and resets the connection; a lock-wait "
            "expiry does not touch the other thread's connection.")
        // Legacy list-of-char write. Like before it holds the GIL for the whole
        // call; it now accepts an optional total deadline (timeout_ms:
        // int/float milliseconds or datetime.timedelta; None => the bounded
        // default min(store timeout, 1000 ms)). A lock-wait expiry never
        // touches another thread's connection; a write deadline expiry drops
        // the (possibly partial) connection and raises a non-timeout
        // RuntimeError.
        .def(
            "set",
            [](TCPStore &self,
               const std::string &key,
               const std::vector<char> &data,
               const pybind11::object &timeout) {
                const auto bound = parse_timeout_ms(timeout, "TCPStore.set");
                if (bound) {
                    self.set(key, data, *bound);
                } else {
                    self.set(key, data);
                }
            },
            pybind11::arg("key"),
            pybind11::arg("data"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Legacy list-of-char payload write (holds the GIL). Optional "
            "timeout_ms (int/float milliseconds or datetime.timedelta) is ONE "
            "total deadline covering the activeOpLock_ wait, the full SET "
            "frame send and the final now < deadline check; None uses the "
            "bounded default min(store timeout, 1000 ms). A lock-wait expiry "
            "does not touch another thread's connection; a send deadline "
            "expiry or transport error drops the connection and raises a "
            "non-timeout RuntimeError (no lowercase 'timed out').")
        // Legacy list-of-char read: returns a Python list of 1-char strings
        // (one per byte), e.g. "value" -> ['v','a','l','u','e']; byte payloads
        // should use get_bytes instead. Timeout contract (S06):
        //   * no timeout_ms: the key-appearance wait uses the full store
        //     timeout, and the GET response receive is capped at
        //     min(store timeout, 1000 ms);
        //   * timeout_ms (int/float ms or timedelta): ONE total deadline for
        //     the whole call (lock wait + key wait + GET send/length/payload).
        // On deadline expiry/transport error the connection is reset and a
        // non-timeout RuntimeError is raised; later calls see "connection is
        // unavailable".
        .def(
            "get",
            [](TCPStore &self,
               const std::string &key,
               const pybind11::object &timeout) {
                const auto bound = parse_timeout_ms(timeout, "TCPStore.get");
                std::vector<char> value;
                {
                    pybind11::gil_scoped_release release;
                    value = bound ? self.get(key, *bound) : self.get(key);
                }
                return value;
            },
            pybind11::arg("key"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Legacy list-of-char payload read; returns list[str] (one 1-char "
            "string per byte, e.g. get('k') == ['a', 'b']). Releases the GIL. "
            "Bounds: (a) without timeout_ms the key-appearance wait uses the "
            "full store timeout and the response receive is capped at "
            "min(store timeout, 1000 ms); (b) timeout_ms (int/float ms or "
            "datetime.timedelta) is ONE total deadline for the whole call: "
            "lock wait + key wait + GET send/length/payload receive, verified "
            "again before returning success; (c) no success is returned after "
            "the deadline. Deadline expiry or a stalled/incomplete response "
            "resets the connection and raises a non-timeout RuntimeError "
            "(no lowercase 'timed out').")
        // Raw bytes round-trip helpers backed by setTCP/getTCP/deleteKey.
        // The old set/get helpers (list-of-char payloads) are kept for
        // backwards compatibility.
        .def(
            "set_bytes",
            [](TCPStore &self,
               const std::string &key,
               const pybind11::bytes &value,
               const pybind11::object &timeout) {
                const auto bound
                    = parse_timeout_ms(timeout, "TCPStore.set_bytes");
                std::string raw = value;
                std::vector<uint8_t> bytes(raw.begin(), raw.end());
                pybind11::gil_scoped_release release;
                if (bound) {
                    self.setTCP(key, bytes, *bound);
                } else {
                    self.setTCP(key, bytes);
                }
            },
            pybind11::arg("key"),
            pybind11::arg("value"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Store raw bytes; releases the GIL while writing. timeout_ms "
            "(int/float milliseconds or datetime.timedelta) is ONE total "
            "deadline covering the activeOpLock_ wait, the full SET frame send "
            "and the final now < deadline check; None uses the bounded default "
            "min(store timeout, 1000 ms). A lock-wait expiry never touches "
            "another thread's connection; a send deadline expiry or transport "
            "error drops the connection and raises a non-timeout RuntimeError.")
        .def(
            "get_bytes",
            [](TCPStore &self,
               const std::string &key,
               const pybind11::object &timeout) {
                const auto bound
                    = parse_timeout_ms(timeout, "TCPStore.get_bytes");
                std::vector<uint8_t> value;
                {
                    pybind11::gil_scoped_release release;
                    value = bound ? self.getTCP(key, *bound) : self.getTCP(key);
                }
                return pybind11::bytes(
                    reinterpret_cast<const char *>(value.data()), value.size());
            },
            pybind11::arg("key"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Read raw bytes. Releases the GIL. Bounds: (a) without timeout_ms "
            "the key-appearance wait uses the full store timeout and the GET "
            "response receive is capped at min(store timeout, 1000 ms); "
            "(b) timeout_ms (int/float ms or datetime.timedelta) is ONE total "
            "deadline for the whole call: lock wait + key wait + GET "
            "send/length/payload receive, verified again before returning "
            "success, so a segmented header/body response cannot exceed it; "
            "(c) no success is returned after the deadline. Deadline expiry or "
            "a stalled/incomplete response resets the connection and raises a "
            "non-timeout RuntimeError (no lowercase 'timed out').")
        // R4 Q01: read-only decision recovery after an RPC lost its response.
        // Uses a FRESH control connection to the same host/port and same store
        // session; never reads the old (dirty) main connection, never replays
        // a write, never increments init/ or re-registers workers. On success
        // the fresh clean connection replaces the main one.
        .def(
            "get_recovered",
            [](TCPStore &self,
               const std::string &key,
               const pybind11::object &timeout) {
                const auto bound
                    = parse_timeout_ms(timeout, "TCPStore.get_recovered");
                std::vector<uint8_t> value;
                {
                    pybind11::gil_scoped_release release;
                    value = bound ? self.getRecovered(key, *bound)
                                  : self.getRecovered(key);
                }
                return pybind11::bytes(
                    reinterpret_cast<const char *>(value.data()), value.size());
            },
            pybind11::arg("key"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Read-only recovery query for a decision record after an earlier "
            "RPC lost its response. Releases the GIL. Sends one plain GET on "
            "a FRESH control connection to the same host/port/session: it "
            "never reads the previous (possibly dirty) connection, never "
            "replays a write, never calls waitForWorkers, never increments "
            "init/ and never re-registers a worker. timeout_ms (int/float "
            "milliseconds or datetime.timedelta) is ONE total deadline "
            "covering the activeOpLock_ wait, fresh connect, GET send, "
            "length/payload receive and a final now < deadline check; None "
            "uses the bounded default min(store timeout, 1000 ms). A missing "
            "key is retried on fresh connections until the deadline and then "
            "fails boundedly. On success the fresh clean connection replaces "
            "the main one (later reads/aborts work) and the raw bytes are "
            "returned; on any post-lock failure the fresh connection is "
            "closed and the store is left unusable. A lock-wait expiry does "
            "not touch another thread's connection. The value is not parsed "
            "here: the key must include the session nonce and attempt token, "
            "and callers must validate token/joins exactly as for a normal "
            "read. Errors are non-timeout RuntimeError (no lowercase "
            "'timed out').")
        .def(
            "delete_key",
            [](TCPStore &self,
               const std::string &key,
               const pybind11::object &timeout) {
                const auto bound
                    = parse_timeout_ms(timeout, "TCPStore.delete_key");
                pybind11::gil_scoped_release release;
                if (bound) {
                    return self.deleteKey(key, *bound);
                }
                return self.deleteKey(key);
            },
            pybind11::arg("key"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Delete a key; returns whether it existed. Releases the GIL. The "
            "activeOpLock_ wait, frame send and response receive share ONE "
            "total deadline: timeout_ms (int/float milliseconds or "
            "datetime.timedelta) when given, otherwise the bounded default "
            "min(store timeout, 1000 ms). A stall/deadline expiry resets the "
            "connection and raises a non-timeout RuntimeError.")
        // R4 Q06: bounded prefix deletion for pruning old attempt records
        // (including Gloo rendezvous keys stored under the attempt prefix).
        // Uses the new server QueryType::DELETE_PREFIX command; servers that
        // do not implement it close the connection (non-timeout RuntimeError).
        .def(
            "delete_prefix",
            [](TCPStore &self,
               const std::string &prefix,
               const pybind11::object &timeout) {
                const auto bound
                    = parse_timeout_ms(timeout, "TCPStore.delete_prefix");
                pybind11::gil_scoped_release release;
                if (bound) {
                    return self.deletePrefix(prefix, *bound);
                }
                return self.deletePrefix(prefix);
            },
            pybind11::arg("prefix"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Delete every server-side data key whose store-prefixed name "
            "starts with prefix; returns the number of keys removed (int). "
            "Releases the GIL. Uses the new DELETE_PREFIX server command "
            "(servers that do not implement it close the connection and this "
            "raises a non-timeout RuntimeError). ONE total deadline covers "
            "the activeOpLock_ wait, request send, count response and final "
            "now < deadline check: timeout_ms (int/float milliseconds or "
            "datetime.timedelta) when given, otherwise the bounded default "
            "min(store timeout, 1000 ms).")
        // Atomic compare-and-set on the server daemon. The expected/desired
        // values accept bytes-like objects (bytes/bytearray/memoryview, any
        // buffer-protocol object, or an iterable of ints). Returns the
        // resulting value as bytes: equal to desired iff the swap happened
        // (current value == expected), otherwise the unchanged current value.
        // The receive is bounded by the default min(store timeout, 1000 ms)
        // and the lock wait by the same deadline; timeout/transport errors
        // reset the connection and raise a non-timeout RuntimeError.
        .def(
            "compare_set",
            [](TCPStore &self,
               const std::string &key,
               const pybind11::object &expected,
               const pybind11::object &desired,
               const pybind11::object &timeout) {
                const auto bound
                    = parse_timeout_ms(timeout, "TCPStore.compare_set");
                std::vector<std::uint8_t> expectedBytes
                    = to_byte_vector(expected);
                std::vector<std::uint8_t> desiredBytes
                    = to_byte_vector(desired);
                std::vector<std::uint8_t> result;
                {
                    pybind11::gil_scoped_release release;
                    if (bound) {
                        result = self.compareSet(
                            key, expectedBytes, desiredBytes, *bound);
                    } else {
                        result
                            = self.compareSet(key, expectedBytes, desiredBytes);
                    }
                }
                return pybind11::bytes(
                    reinterpret_cast<const char *>(result.data()),
                    result.size());
            },
            pybind11::arg("key"),
            pybind11::arg("expected"),
            pybind11::arg("desired"),
            pybind11::arg("timeout_ms") = pybind11::none(),
            "Atomic compare-and-set on the server daemon (serialized across "
            "threads/processes/connections). Inputs accept bytes-like objects "
            "(bytes/bytearray/memoryview or iterable of ints); returns bytes. "
            "If the current value == expected, stores desired and returns "
            "desired (won); otherwise leaves the value unchanged and returns "
            "the current value. Releases the GIL. ONE total deadline covers "
            "the activeOpLock_ wait, COMPARE_SET send, response receive and "
            "final now < deadline check: timeout_ms (int/float milliseconds or "
            "datetime.timedelta) when given, otherwise the bounded default "
            "min(store timeout, 1000 ms). A lock-wait expiry does not touch "
            "another thread's connection; a response deadline/transport error "
            "resets the connection and raises a non-timeout RuntimeError.");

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
            : real_store_py_object_(
                std::make_unique<pybind11::object>(real_store_py_object)) {}

        CustomStore(const CustomStore &) = delete;
        CustomStore &operator=(const CustomStore &) = delete;

        // A CustomStore holds a pybind11::object, whose destructor DECREFs
        // the Python object and therefore needs the GIL. connectFullMesh may
        // drop the last reference while the GIL is released, so reacquire it
        // here. A plain pybind11::object member would be destroyed only after
        // this destructor body, i.e. outside the acquire scope, hence the
        // unique_ptr indirection.
        ~CustomStore() override {
            if (!real_store_py_object_) {
                return;
            }
            if (!Py_IsInitialized()) {
                // The interpreter is already gone; a DECREF would be invalid.
                // Leaking one reference is the only safe option here.
                (void) real_store_py_object_.release();
                return;
            }
            pybind11::gil_scoped_acquire acquire;
            real_store_py_object_.reset();
        }

        void set(const std::string &key,
                 const std::vector<char> &data) override {
            // Called by native Gloo code that may run with the GIL released
            // (connectFullMesh(release_gil=True), possibly through a
            // PrefixStore). Reacquire the GIL for the whole Python call;
            // gil_scoped_acquire is reentrant when the caller already holds
            // it (release_gil=False or the direct pybind methods).
            pybind11::gil_scoped_acquire acquire;
            pybind11::str py_key(key.data(), key.size());
            pybind11::bytes py_data(data.data(), data.size());
            auto set_func = real_store_py_object_->attr("set_tcp");
            set_func(py_key, py_data);
        }

        std::vector<char> get(const std::string &key) override {
            pybind11::gil_scoped_acquire acquire;
            /// Wait until key being ready.
            wait({key});

            pybind11::str py_key(key.data(), key.size());
            auto get_func = real_store_py_object_->attr("get_tcp");
            pybind11::bytes data = get_func(py_key);
            std::string ret_str = data;
            std::vector<char> ret(ret_str.data(),
                                  ret_str.data() + ret_str.size());
            return ret;
        }

        void wait(const std::vector<std::string> &keys) override {
            pybind11::gil_scoped_acquire acquire;
            wait(keys, xoscar::rendezvous::kDefaultTimeout);
        }

        void wait(const std::vector<std::string> &keys,
                  const std::chrono::milliseconds &timeout) override {
            // We now ignore the timeout_ms.
            pybind11::gil_scoped_acquire acquire;
            pybind11::list py_keys = pybind11::cast(keys);
            auto wait_func = real_store_py_object_->attr("wait");
            wait_func(py_keys);
        }

        void delKeys(const std::vector<std::string> &keys) {
            pybind11::gil_scoped_acquire acquire;
            pybind11::list py_keys = pybind11::cast(keys);
            auto del_keys_func = real_store_py_object_->attr("del_keys");
            del_keys_func(py_keys);
        }

    protected:
        // Owned indirectly so ~CustomStore can release it under the GIL.
        std::unique_ptr<pybind11::object> real_store_py_object_;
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
