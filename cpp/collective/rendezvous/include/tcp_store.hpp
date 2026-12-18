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
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <gloo/rendezvous/store.h>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace xoscar {
namespace detail {

class TCPServer;

class TCPClient;

class TCPCallbackClient;

struct SocketAddress {
    std::string host{};
    std::uint16_t port{};
};

}  // namespace detail

using WatchKeyCallback = std::function<void(std::optional<std::string>,
                                            std::optional<std::string>)>;

struct TCPStoreOptions {
    static constexpr std::uint16_t kDefaultPort = 29500;

    std::uint16_t port = kDefaultPort;
    bool isServer = false;
    std::optional<std::size_t> numWorkers = std::nullopt;
    bool waitWorkers = true;
    std::chrono::milliseconds timeout = std::chrono::seconds(300);

    // A boolean value indicating whether multiple store instances can be
    // initialized with the same host:port pair.
    bool multiTenant = false;
};

class TCPStore : public gloo::rendezvous::Store {
public:
    static constexpr std::chrono::milliseconds kDefaultTimeout
        = std::chrono::seconds(300);
    static constexpr std::chrono::milliseconds kNoTimeout
        = std::chrono::milliseconds::zero();
    explicit TCPStore(std::string host, const TCPStoreOptions &opts = {});

    [[deprecated("Use TCPStore(host, opts) instead.")]] explicit TCPStore(
        const std::string &masterAddr,
        std::uint16_t masterPort,
        std::optional<int> numWorkers = std::nullopt,
        bool isServer = false,
        const std::chrono::milliseconds &timeout = kDefaultTimeout,
        bool waitWorkers = true);

    ~TCPStore();

    void setTCP(const std::string &key, const std::vector<uint8_t> &value);

    // Bounded SET: ONE total deadline covers the activeOpLock_ wait, the
    // complete SET frame send and the final now < deadline check. A lock-wait
    // expiry never touches the connection owned by another thread; a send
    // deadline expiry or transport error drops the (possibly mid-frame)
    // connection and throws a non-timeout std::runtime_error.
    void setTCP(const std::string &key,
                const std::vector<uint8_t> &value,
                const std::chrono::milliseconds &timeout);

    std::vector<uint8_t> compareSet(const std::string &key,
                                    const std::vector<uint8_t> &expectedValue,
                                    const std::vector<uint8_t> &desiredValue);

    // Bounded compare-and-set: ONE total deadline covers the activeOpLock_
    // wait, the full COMPARE_SET frame send, the length/payload response read
    // and the final now < deadline check.
    std::vector<uint8_t> compareSet(const std::string &key,
                                    const std::vector<uint8_t> &expectedValue,
                                    const std::vector<uint8_t> &desiredValue,
                                    const std::chrono::milliseconds &timeout);

    std::vector<uint8_t> getTCP(const std::string &key);

    // Like getTCP(key), but the whole call (key wait + GET response receive) is
    // bounded by `timeout` milliseconds. On a stalled/partial response the
    // connection is reset (a late response must never be read later) and a
    // non-timeout std::runtime_error is thrown.
    std::vector<uint8_t> getTCP(const std::string &key,
                                const std::chrono::milliseconds &timeout);

    // R4 Q01 read-only recovery query. Sends a plain GET on a FRESH control
    // connection to the same host/port and same store session; the current
    // main connection is never used and no write is ever replayed (no
    // waitForWorkers / initKey increment / registration). ONE total deadline
    // covers the activeOpLock_ wait, connect, GET send, length/payload read
    // and the final now < deadline check. A missing key is retried on fresh
    // connections until the deadline, then fails non-timeout. On success the
    // fresh clean connection replaces client_ (so later reads/aborts work);
    // on any post-lock failure the fresh connection is closed and the store
    // is left unusable. A lock-wait expiry does not touch another thread's
    // connection. C++ does not parse the value: callers validate the record
    // (nonce/attempt token/join map) exactly as for a normal read.
    std::vector<uint8_t> getRecovered(const std::string &key);
    std::vector<uint8_t> getRecovered(const std::string &key,
                                      const std::chrono::milliseconds &timeout);

    int64_t add(const std::string &key, int64_t value) override;

    bool deleteKey(const std::string &key);

    // Bounded DELETE_KEY: ONE total deadline covers the activeOpLock_ wait,
    // frame send, response read and final now < deadline check.
    bool deleteKey(const std::string &key,
                   const std::chrono::milliseconds &timeout);

    // R4 Q06: delete every server-side data key whose (store-prefixed) name
    // starts with `prefix` and return how many were removed. Uses the new
    // QueryType::DELETE_PREFIX command (servers that do not implement it close
    // the connection); ONE total deadline as for deleteKey.
    int64_t deletePrefix(const std::string &prefix);
    int64_t deletePrefix(const std::string &prefix,
                         const std::chrono::milliseconds &timeout);

    // NOTE: calling other TCPStore APIs inside the callback is NOT threadsafe
    // watchKey() is a blocking operation. It will register the socket on
    // TCPStoreMasterDaemon and the callback on TCPStoreWorkerDaemon. It will
    // return once it has verified the callback is registered on both background
    // threads. Only one thread can call watchKey() at a time.
    void watchKey(const std::string &key, WatchKeyCallback callback);

    bool check(const std::vector<std::string> &keys);

    // Like check(keys), but bounds the wait for the CHECK response by
    // `timeout` milliseconds. If no response arrives in time the connection
    // is reset (a late response must never be read by a later request) and a
    // non-timeout error is thrown, so callers can bound a stalled peer.
    bool check(const std::vector<std::string> &keys,
               const std::chrono::milliseconds &timeout);

    int64_t getNumKeys();

    void wait(const std::vector<std::string> &keys) override;

    void wait(const std::vector<std::string> &keys,
              const std::chrono::milliseconds &timeout) override;

    void append(const std::string &key, const std::vector<uint8_t> &value);

    std::vector<std::vector<uint8_t>>
    multiGet(const std::vector<std::string> &keys);

    void multiSet(const std::vector<std::string> &keys,
                  const std::vector<std::vector<uint8_t>> &values);

    bool hasExtendedApi() const;

    // Waits for all workers to join.
    void waitForWorkers();

    // Returns the hostname used by the TCPStore.
    const std::string &getHost() const noexcept { return addr_.host; }

    // Returns the port used by the TCPStore.
    std::uint16_t getPort() const noexcept { return addr_.port; }

    void set(const std::string &key, const std::vector<char> &data) override;

    // Legacy list-of-char write with an optional per-call total deadline.
    void set(const std::string &key,
             const std::vector<char> &data,
             const std::chrono::milliseconds &timeout);

    std::vector<char> get(const std::string &key) override;

    // Legacy list-of-char variant with an optional per-call timeout bound.
    std::vector<char> get(const std::string &key,
                          const std::chrono::milliseconds &timeout);

protected:
    std::chrono::milliseconds timeout_;

private:
    using Clock = std::chrono::steady_clock;

    enum class CheckStatus { Ready, NotReady, ResponseTimeout };

    // Acquires activeOpLock_ before `deadline` when hasDeadline is true (or
    // blocks when false). Returns an unlocked unique_lock if the deadline
    // expired before the lock was acquired.
    std::unique_lock<std::timed_mutex> lockBefore(Clock::time_point deadline,
                                                  bool hasDeadline);

    int64_t incrementValueBy(const std::string &key,
                             int64_t delta,
                             Clock::time_point deadline,
                             std::chrono::milliseconds budgetMs);

    // Finite default receive bound for every request/response RPC:
    // min(timeout_, 1000 ms), or 1000 ms when timeout_ is kNoTimeout.
    std::chrono::milliseconds defaultReceiveTimeout() const;

    // Runs one request/response RPC against a single absolute `deadline`
    // (hasDeadline=false => blocking). `readResponse` must send the request and
    // read the complete response using the same deadline (throwing
    // detail::DeadlineExceeded when the deadline expires mid-frame). Verifies
    // Clock::now() < deadline before returning success. On deadline expiry or
    // transport/protocol error it drops the connection and throws a
    // non-timeout RuntimeError naming `rpc` and `budgetMs` (e.g.
    // "TCPStore GET deadline exceeded after <N> ms; the connection was reset
    // and must not be reused"). The caller MUST hold activeOpLock_.
    template <typename Fn>
    auto runBoundedRpc(const char *rpc,
                       Clock::time_point deadline,
                       bool hasDeadline,
                       std::chrono::milliseconds budgetMs,
                       Fn &&readResponse) -> decltype(readResponse());

    // Sends GET and reads the complete vector response before `deadline`
    // (runBoundedRpc semantics). Caller holds activeOpLock_.
    std::vector<uint8_t> getTCPWithin(const std::string &prefixedKey,
                                      Clock::time_point deadline,
                                      bool hasDeadline,
                                      std::chrono::milliseconds budgetMs);

    // Sends one synchronous CHECK request for already-prefixed keys before
    // `sliceDeadline` and restores blocking mode afterwards. Registers no
    // server-side waiter.
    //   * Ready / NotReady: a complete response was received.
    //   * ResponseTimeout: the slice deadline expired before the complete
    //     response arrived; a late or partial response may still be on the
    //     wire, so the connection is dirty and the caller MUST close it.
    //   * Any other transport/protocol error throws a non-timeout
    //     std::runtime_error after closing the connection.
    // The caller MUST hold activeOpLock_.
    CheckStatus doCheckPrefixed(const std::vector<std::string> &prefixedKeys,
                                Clock::time_point sliceDeadline);

    // Closes the client connection so a late CHECK response can never be read
    // by a later request; leaves client_ null until reconnectClient().
    void dropClientConnection();

    // Replaces client_ with a fresh connection to the same server, using
    // connectTimeout as the connect timeout. Caller holds activeOpLock_.
    void reconnectClient(std::chrono::milliseconds connectTimeout);

    // Returns the live client connection, or throws a non-timeout error if the
    // connection was closed after an earlier protocol/transport failure.
    detail::TCPClient &requireClient();

    // Polls CHECK until all prefixed keys exist, before `deadline` (or
    // indefinitely when !hasDeadline). `budgetMs` is the caller's original
    // timeout value for messages. waitStyle=true selects the public-wait
    // "timed out" message and keeps the healthy connection on a plain
    // between-checks expiry; waitStyle=false is used by explicit get/get_bytes
    // deadlines and throws a non-timeout "<rpc> deadline exceeded" error
    // (dropping the connection) on expiry.
    //
    // `lock` must hold activeOpLock_ on entry. R4 Q05: after every COMPLETE
    // CHECK request/response the lock is released before the between-polls
    // sleep and reacquired (bounded by `deadline`) before the next CHECK, so
    // same-store writers can interleave. It is never released while a CHECK
    // frame is in flight. On return the lock is held; if re-acquisition
    // expires, another thread owns the connection and it is not touched.
    void doWait(std::vector<std::string> keys,
                Clock::time_point deadline,
                bool hasDeadline,
                std::chrono::milliseconds budgetMs,
                bool waitStyle,
                const char *rpc,
                std::unique_lock<std::timed_mutex> &lock);

    detail::SocketAddress addr_;
    std::shared_ptr<detail::TCPServer> server_;
    std::unique_ptr<detail::TCPClient> client_;
    std::unique_ptr<detail::TCPCallbackClient> callbackClient_;
    std::optional<std::size_t> numWorkers_;

    const std::string initKey_ = "init/";
    const std::string keyPrefix_ = "/";
    std::timed_mutex activeOpLock_;
};

}  // namespace xoscar
