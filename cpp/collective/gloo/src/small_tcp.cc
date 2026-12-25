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

#include <config.h>

#if GLOO_HAVE_TRANSPORT_TCP && defined(__linux__)
#    include <algorithm>
#    include <array>
#    include <chrono>
#    include <climits>
#    include <collective.h>
#    include <cstring>
#    include <functional>
#    include <gloo/rendezvous/store.h>
#    include <gloo/transport/tcp/context.h>
#    include <gloo/transport/tcp/pair.h>
#    include <memory>
#    include <mutex>
#    include <netinet/in.h>
#    include <optional>
#    include <poll.h>
#    include <sys/socket.h>
#    include <system_error>

namespace xoscar {
namespace {

// Pair completes Gloo's normal address handshake and detaches from the
// device loop in setSync. We use its socket only on this private mesh.
namespace tcp = gloo::transport::tcp;
class Peer final : public tcp::Pair {
public:
    using tcp::Pair::Pair;
    int socketFd() const { return fd_; }
};

// A symmetric exchange: a broadcast receiver sends only its ready header.
// Each direction may complete independently, including partial headers.
// No user address is sent over the wire.
struct Stream {
    int fd;
    uint64_t header;
    uint64_t received = 0;
    char *src;
    char *dst;
    size_t sendLen, recvLen;
    size_t sent = 0, read = 0;

    static constexpr size_t prefix = sizeof(uint64_t);

    void advance(bool writing, size_t budget) {
        auto &offset = writing ? sent : read;
        size_t total = prefix + (writing ? sendLen : recvLen);
        if (offset == total)
            return;
        iovec vec[2];
        msghdr msg{};
        msg.msg_iov = vec;
        if (offset < prefix) {
            auto *p = reinterpret_cast<char *>(writing ? &header : &received);
            vec[msg.msg_iovlen++] = {p + offset, prefix - offset};
        }
        if (total > prefix) {
            size_t pos = std::max(prefix, offset);
            vec[msg.msg_iovlen++] = {(writing ? src : dst) + (pos - prefix),
                                     std::min(budget, total - pos)};
        }
        auto n = writing ? ::sendmsg(fd, &msg, MSG_DONTWAIT | MSG_NOSIGNAL)
                         : ::recvmsg(fd, &msg, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
                return;
            throw std::system_error(
                errno, std::generic_category(), "small TCP transfer");
        }
        if (!n)
            throw std::runtime_error("small TCP peer closed");
        offset += static_cast<size_t>(n);
        if (!writing && read >= prefix && received != header)
            throw std::runtime_error("small TCP collective metadata mismatch");
    }

    short events() const {
        return (sent < prefix + sendLen ? POLLOUT : 0)
               | (read < prefix + recvLen ? POLLIN : 0);
    }
};

class Exchange {
    std::array<Stream, 3> streams_{};
    size_t n_ = 0;
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline_;
    std::function<void()> complete_;
    char *copyDst_ = nullptr;
    size_t copied_ = 0;
    std::array<Stream, 2> relays_{};
    size_t relayCount_ = 0;

public:
    void reset(std::chrono::milliseconds timeout) {
        n_ = 0;
        deadline_ = Clock::now() + timeout;
        complete_ = nullptr;
        copyDst_ = nullptr;
        copied_ = 0;
        relayCount_ = 0;
    }

    void add(int fd,
             uint64_t metadata,
             void *src,
             size_t sendLen,
             void *dst,
             size_t recvLen,
             bool sendHeader = true,
             bool recvHeader = true) {
        streams_.at(n_++) = Stream{fd,
                                   metadata,
                                   0,
                                   static_cast<char *>(src),
                                   static_cast<char *>(dst),
                                   sendLen,
                                   recvLen,
                                   sendHeader ? 0 : Stream::prefix,
                                   recvHeader ? 0 : Stream::prefix};
    }

    // A remote leader can have two local children. Do not expose its
    // receive buffer to sendmsg until the entire incoming frame is valid.
    void relay(int fd, uint64_t header, char *src, size_t bytes) {
        relays_.at(relayCount_++)
            = Stream{fd, header, 0, src, nullptr, bytes, 0};
    }

    void copyTo(char *dst) { copyDst_ = dst; }

    void onComplete(std::function<void()> fn) { complete_ = std::move(fn); }

    // One pass. Return a readable fd, -1 for completion, -2 to hand
    // backpressure to the worker, or -3 to yield after useful progress.
    int step(bool eager = false) {
        constexpr size_t quantum = 128 * 1024;
        const size_t budget = eager ? quantum : SIZE_MAX;
        auto &first = streams_[0];
        const auto before = first.sent + first.read;
        if (Clock::now() >= deadline_)
            throw std::runtime_error("small TCP timeout");
        int next = -1;
        for (size_t i = 0; i < n_; ++i)
            streams_[i].advance(true, budget);
        // Copy the root's output incrementally as TCP accepts each slice.
        if (copyDst_ && first.sent > Stream::prefix + copied_) {
            const size_t delta = first.sent - Stream::prefix - copied_;
            std::memcpy(copyDst_ + copied_, first.src + copied_, delta);
            copied_ += delta;
        }
        for (size_t i = 0; i < n_; ++i) {
            auto &s = streams_[i];
            s.advance(false, budget);
            if (s.events() & POLLOUT)
                next = -2;
            else if (s.events() && next == -1)
                next = s.fd;
        }
        if (next == -1 && relayCount_) {
            n_ = relayCount_;
            std::copy_n(relays_.begin(), n_, streams_.begin());
            relayCount_ = 0;
            copyDst_ = nullptr;
            return -3;
        }
        if (eager && next != -1 && first.sent + first.read - before >= budget)
            return -3;
        if (next == -1 && complete_) {
            complete_();
            complete_ = nullptr;
        }
        return next;
    }

    void finish() {
        for (;;) {
            int next = step();
            if (next == -1)
                return;
            if (next == -3)
                continue;
            pollfd fds[3];
            size_t n = 0;
            for (size_t i = 0; i < n_; ++i) {
                const auto &s = streams_[i];
                if (s.events())
                    fds[n++] = {s.fd, s.events(), 0};
            }
            auto left = std::chrono::ceil<std::chrono::milliseconds>(
                            deadline_ - Clock::now())
                            .count();
            if (left <= 0)
                throw std::runtime_error("small TCP timeout");
            if (::poll(fds, n, std::min<int64_t>(left, INT_MAX)) < 0
                && errno != EINTR)
                throw std::system_error(
                    errno, std::generic_category(), "small TCP poll");
        }
    }
};

// Compare advertised IPs, not ephemeral ports, sequence numbers or the
// local view of a socket after routing. Every rank reads the same records.
bool sameHost(const sockaddr_storage &a, const sockaddr_storage &b) {
    if (a.ss_family != b.ss_family)
        return false;
    if (a.ss_family == AF_INET) {
        return reinterpret_cast<const sockaddr_in &>(a).sin_addr.s_addr
               == reinterpret_cast<const sockaddr_in &>(b).sin_addr.s_addr;
    }
    if (a.ss_family == AF_INET6) {
        const auto &x = reinterpret_cast<const sockaddr_in6 &>(a);
        const auto &y = reinterpret_cast<const sockaddr_in6 &>(b);
        return x.sin6_scope_id == y.sin6_scope_id
               && IN6_ARE_ADDR_EQUAL(&x.sin6_addr, &y.sin6_addr);
    }
    return false;
}

// The address exchange uses the same Gloo device/listener as the main
// group. Keep the context alive until the last derived pair is destroyed.
struct Mesh {
    std::shared_ptr<tcp::Context> context;
    std::array<std::unique_ptr<Peer>, 4> pairs;
    using Parents = std::array<int, 4>;
    std::array<std::optional<Parents>, 4> routes;

    void planBroadcasts(const std::array<sockaddr_storage, 4> &hosts) {
        // Send directly to local peers and to the lowest rank on each
        // remote IP. That rank forwards to the other peers on its IP.
        for (int root = 0; root < 4; ++root) {
            Parents parents;
            parents.fill(root);
            bool grouped = false;
            for (int peer = 0; peer < 4; ++peer) {
                if (peer == root || sameHost(hosts[root], hosts[peer]))
                    continue;
                for (int prev = 0; prev < peer; ++prev) {
                    if (sameHost(hosts[prev], hosts[peer])) {
                        parents[peer] = prev;
                        grouped = true;
                        break;
                    }
                }
            }
            if (grouped)
                routes[root] = parents;
        }
    }

    Mesh(int rank,
         int size,
         const std::shared_ptr<gloo::rendezvous::Store> &store,
         const std::shared_ptr<gloo::transport::Device> &dev,
         std::chrono::milliseconds timeout) {
        auto device = std::dynamic_pointer_cast<tcp::Device>(dev);
        if (!device || device->isLazyInit())
            throw std::invalid_argument("expected eager TCP device");
        context = std::make_shared<tcp::Context>(device, rank, size);
        std::vector<char> addresses;
        for (int i = 0; i < size; ++i) {
            pairs[i] = std::make_unique<Peer>(
                context.get(), device.get(), i, timeout);
            auto bytes = pairs[i]->address().bytes();
            addresses.insert(addresses.end(), bytes.begin(), bytes.end());
        }
        store->set(std::to_string(rank), addresses);
        size_t stride = addresses.size() / size;
        std::array<sockaddr_storage, 4> hosts{};
        for (int i = 0; i < size; ++i) {
            auto remote = i == rank
                              ? std::move(addresses)
                              : store->wait_get(std::to_string(i), timeout);
            if (remote.size() != stride * size)
                throw std::runtime_error("invalid small TCP addresses");
            if (size == 4) {
                tcp::Address first(
                    std::vector<char>(remote.begin(), remote.begin() + stride));
                hosts[i] = first.getSockaddr();
            }
            if (i == rank)
                continue;
            auto start = remote.begin() + rank * stride;
            pairs[i]->connect(std::vector<char>(start, start + stride));
            pairs[i]->setSync(true, false);
        }
        if (size == 4)
            planBroadcasts(hosts);
    }
};

class SmallTcp {
    const int rank_;
    const int size_;
    const std::chrono::milliseconds timeout_;
    std::unique_ptr<Mesh> ctx_;
    Exchange exchange_;
    bool pending_ = false;
    uint64_t slotBase_ = 0;
    std::mutex mutex_;

    // For concurrent raw callers never execute a blocking mutex acquisition
    // on the actor. A PG serializes these operations at the Python layer.
    template <class Prepare>
    int start(bool eager, size_t bytes, Prepare prepare) {
        if (!bytes || bytes > limit)
            throw std::invalid_argument("invalid TCP payload");
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock || pending_)
            throw std::runtime_error("small TCP mesh busy");
        if (!ctx_)
            throw std::runtime_error("small TCP mesh closed or failed");
        exchange_.reset(timeout_);
        prepare();
        pending_ = true;
        return progress(eager);
    }

    int progress(bool eager) {
        try {
            if (eager) {
                int fd = exchange_.step(true);
                if (fd != -1)
                    return fd;
            } else {
                exchange_.finish();
            }
            pending_ = false;
            return -1;
        } catch (...) {
            pending_ = false;
            exchange_.onComplete(nullptr);
            ctx_.reset();
            throw;
        }
    }

    // A full-duplex exchange avoids blocking send/send cycles even when
    // TCP windows are smaller than a chunk. The ring has different neighbors
    // for the outgoing and incoming segments.
    void exchange(int dst,
                  void *out,
                  size_t outBytes,
                  int src,
                  void *in,
                  size_t inBytes) {
        exchange_.reset(timeout_);
        if (dst == src) {
            exchange_.add(ctx_->pairs[dst]->socketFd(),
                          slotBase_ | outBytes,
                          out,
                          outBytes,
                          in,
                          inBytes);
        } else {
            if (outBytes)
                exchange_.add(ctx_->pairs[dst]->socketFd(),
                              slotBase_ | outBytes,
                              out,
                              outBytes,
                              nullptr,
                              0,
                              true,
                              false);
            if (inBytes)
                exchange_.add(ctx_->pairs[src]->socketFd(),
                              slotBase_ | inBytes,
                              nullptr,
                              0,
                              in,
                              inBytes,
                              false,
                              true);
        }
        exchange_.finish();
    }

    template <class F>
    void
    run(int operation, size_t bytes, glooDataType_t dtype, ReduceOp op, F fn) {
        if (!bytes || bytes > limit)
            throw std::invalid_argument("invalid small TCP payload size");
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_)
            throw std::runtime_error("small TCP mesh busy");
        if (!ctx_)
            throw std::runtime_error("small TCP mesh closed or failed");
        // Distinct frame headers prevent different collectives with equal byte
        // counts from accidentally matching on a pair.
        slotBase_ = (static_cast<uint64_t>(operation) << 56)
                    | (static_cast<uint64_t>(dtype) << 48)
                    | (static_cast<uint64_t>(op) << 40);
        try {
            fn();
        } catch (...) {
            // An incomplete frame must never be consumed by a later call.
            ctx_.reset();
            throw;
        }
    }

public:
    static constexpr size_t limit = 1024 * 1024;
    SmallTcp(int rank,
             int size,
             std::shared_ptr<gloo::rendezvous::Store> store,
             std::shared_ptr<gloo::transport::Device> dev,
             std::chrono::milliseconds timeout)
        : rank_(rank), size_(size), timeout_(timeout) {
        if (!store || !dev || (size != 2 && size != 4) || rank < 0
            || rank >= size || timeout.count() <= 0)
            throw std::invalid_argument("invalid small TCP group");
        ctx_ = std::make_unique<Mesh>(rank, size, store, dev, timeout);
    }

    // No other participant can use this connection after a failed frame.
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        exchange_.onComplete(nullptr);
        ctx_.reset();
    }

    int resume(bool eager) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock || !ctx_ || !pending_)
            throw std::runtime_error("no active small TCP exchange");
        return progress(eager);
    }

    int broadcast(
        intptr_t input, intptr_t output, size_t bytes, int root, bool eager) {
        detail::checkRoot(root, size_, "broadcast");
        return start(eager, bytes, [&] {
            const uint64_t header = (uint64_t{1} << 56)
                                    | (static_cast<uint64_t>(root) << 48)
                                    | bytes;
            auto *src = reinterpret_cast<char *>(input);
            auto *dst = reinterpret_cast<char *>(output);
            if (rank_ == root && src != dst)
                exchange_.copyTo(dst);
            // Avoid a second hop for latency-sensitive messages. With no
            // repeated remote IP, retain the original direct/tree paths.
            if (size_ == 4 && bytes >= 16 * 1024 && bytes <= 64 * 1024
                && ctx_->routes[root]) {
                const auto &parents = *ctx_->routes[root];
                if (rank_ != root)
                    exchange_.add(ctx_->pairs[parents[rank_]]->socketFd(),
                                  header,
                                  nullptr,
                                  0,
                                  dst,
                                  bytes);
                for (int peer = 0; peer < size_; ++peer) {
                    if (peer == root || parents[peer] != rank_)
                        continue;
                    int fd = ctx_->pairs[peer]->socketFd();
                    if (rank_ == root)
                        exchange_.add(fd, header, src, bytes, nullptr, 0);
                    else
                        exchange_.relay(fd, header, dst, bytes);
                }
            } else if (size_ == 4 && bytes > 64 * 1024) {
                // Virtual ranks relative to root: 0 -> 1, then 0 -> 2
                // and 1 -> 3 in parallel. Don't forward until input is
                // complete.
                const int vr = (rank_ + 4 - root) % 4;
                int firstPeer = (root + (vr < 2 ? 1 - vr : vr - 2)) % 4;
                int fd = ctx_->pairs[firstPeer]->socketFd();
                if (vr == 0)
                    exchange_.add(fd, header, src, bytes, nullptr, 0);
                else
                    exchange_.add(fd, header, nullptr, 0, dst, bytes);
                if (vr < 2)
                    exchange_.relay(ctx_->pairs[(rank_ + 2) % 4]->socketFd(),
                                    header,
                                    vr ? dst : src,
                                    bytes);
            } else if (rank_ == root) {
                for (int peer = 0; peer < size_; ++peer)
                    if (peer != root)
                        exchange_.add(ctx_->pairs[peer]->socketFd(),
                                      header,
                                      src,
                                      bytes,
                                      nullptr,
                                      0);
            } else {
                exchange_.add(ctx_->pairs[root]->socketFd(),
                              header,
                              nullptr,
                              0,
                              dst,
                              bytes);
            }
        });
    }

    int alltoall(intptr_t input, intptr_t output, size_t bytes, bool eager) {
        if (eager && bytes > 65536)
            throw std::invalid_argument("oversized eager alltoall");
        if (bytes % size_)
            throw std::invalid_argument("uneven alltoall");
        return start(eager, bytes, [&] {
            auto chunk = bytes / size_;
            auto *src = reinterpret_cast<char *>(input),
                 *dst = reinterpret_cast<char *>(output);
            std::memcpy(dst + rank_ * chunk, src + rank_ * chunk, chunk);
            for (int i = 0; i < size_; ++i)
                if (i != rank_)
                    exchange_.add(ctx_->pairs[i]->socketFd(),
                                  (uint64_t{2} << 56) | bytes,
                                  src + i * chunk,
                                  chunk,
                                  dst + i * chunk,
                                  chunk);
        });
    }

    // Two ranks exchange their inputs concurrently. Preserve Gloo's
    // operand order for each RING chunk, including in-place calls.
    template <class T>
    int reducePair(intptr_t input,
                   intptr_t output,
                   size_t count,
                   glooDataType_t dtype,
                   ReduceOp op,
                   ReduceFunc fn,
                   bool scatter,
                   bool eager) {
        const size_t bytes
            = detail::checkedElementBytes(count, sizeof(T), "pair reduction");
        if (eager && bytes > 65536)
            throw std::invalid_argument("oversized eager reduction");
        return start(eager, bytes, [&] {
            const int r = rank_;
            auto *in = reinterpret_cast<T *>(input),
                 *out = reinterpret_cast<T *>(output);
            const size_t len = scatter ? count / 2 : count;
            // Out-of-place reductions can receive directly into the output.
            // Hold a temporary only when receiving would overwrite local input.
            std::shared_ptr<T[]> tmp;
            if (out == in || (scatter && out == in + len))
                tmp.reset(new T[len]);
            auto *other = tmp ? tmp.get() : out;
            uint64_t header = (static_cast<uint64_t>(scatter ? 4 : 3) << 56)
                              | (static_cast<uint64_t>(dtype) << 48)
                              | (static_cast<uint64_t>(op) << 40) | bytes;
            exchange_.add(ctx_->pairs[1 - r]->socketFd(),
                          header,
                          in + (scatter ? (1 - r) * len : 0),
                          len * sizeof(T),
                          other,
                          len * sizeof(T));
            exchange_.onComplete([=] {
                (void) tmp;  // keep in-place scratch alive across readiness
                             // callbacks
                if (scatter) {
                    fn(out, in + r * len, other, len);
                } else {
                    auto split = std::min(count, 2 * ((count + 3) / 4));
                    fn(out, r ? other : in, r ? in : other, split);
                    if (split < count)
                        fn(out + split,
                           (r ? in : other) + split,
                           (r ? other : in) + split,
                           count - split);
                }
            });
        });
    }
    int allreduce(intptr_t input,
                  intptr_t output,
                  size_t count,
                  glooDataType_t dtype,
                  ReduceOp op,
                  bool eager) {
        int fd = -1;
        dispatchDataType(dtype, [&](auto type) {
            using T = decltype(type);
            auto fn = toFunction<T>(op, detail::glooDataTypeName(dtype));
            auto bytes
                = detail::checkedElementBytes(count, sizeof(T), "allreduce");
            if (size_ == 2) {
                fd = reducePair<T>(
                    input, output, count, dtype, op, fn, false, eager);
                return;
            }
            if (eager)
                throw std::invalid_argument(
                    "four-rank allreduce requires a worker");
            run(3, bytes, dtype, op, [&] {
                // Preserve the two-segments-per-rank boundaries and the
                // reduction order of Gloo RING. Combine adjacent segments
                // in one transfer since there is no device-side pipeline.
                const int n = size_, r = rank_;
                const size_t chunk = 2 * ((count + 2 * n - 1) / (2 * n));
                auto *out = reinterpret_cast<T *>(output);
                if (input != output)
                    std::memcpy(out, reinterpret_cast<void *>(input), bytes);
                std::unique_ptr<T[]> tmp(new T[chunk]);
                for (int phase = 0; phase < 2; ++phase) {
                    for (int i = 0; i < n - 1; ++i) {
                        int part = (r + 1 - phase + i) % n;
                        size_t a = std::min(count, chunk * part);
                        size_t b = std::min(count, chunk * ((part + 1) % n));
                        size_t len = std::min(chunk, count - b);
                        exchange((r + n - 1) % n,
                                 out + a,
                                 std::min(chunk, count - a) * sizeof(T),
                                 (r + 1) % n,
                                 phase ? out + b : tmp.get(),
                                 len * sizeof(T));
                        if (!phase && len)
                            fn(out + b, out + b, tmp.get(), len);
                    }
                }
            });
        });
        return fd;
    }

    int reduceScatter(intptr_t input,
                      intptr_t output,
                      size_t count,
                      glooDataType_t dtype,
                      ReduceOp op,
                      const std::shared_ptr<Workspace> &workspace,
                      bool eager) {
        int fd = -1;
        if (count % size_)
            throw std::invalid_argument("expected equal counts");
        dispatchDataType(dtype, [&](auto type) {
            using T = decltype(type);
            auto fn = toFunction<T>(op, detail::glooDataTypeName(dtype));
            auto bytes = detail::checkedElementBytes(
                count, sizeof(T), "reduce_scatter");
            if (size_ == 2) {
                fd = reducePair<T>(
                    input, output, count, dtype, op, fn, true, eager);
                return;
            }
            if (eager)
                throw std::invalid_argument(
                    "four-rank reduce_scatter requires a worker");
            run(4, bytes, dtype, op, [&] {
                Workspace::Lease lease;
                auto *data = reinterpret_cast<T *>(input);
                if (workspace) {
                    lease = workspace->acquire(bytes);
                    std::memcpy(lease.data(), data, bytes);
                    data = reinterpret_cast<T *>(lease.data());
                } else if (reinterpret_cast<T *>(output)
                           != data + rank_ * (count / size_)) {
                    throw std::invalid_argument(
                        "expected this rank's in-place slice");
                }
                std::unique_ptr<T[]> tmp(new T[count / 2]);
                // Recursive halving, low rank bit first, as in Gloo.
                size_t len = count;
                for (int bit = 1; bit < size_; bit <<= 1) {
                    len /= 2;
                    int peer = rank_ ^ bit;
                    auto *other = (rank_ & bit) ? data : data + len;
                    if (rank_ & bit)
                        data += len;
                    exchange(peer,
                             other,
                             len * sizeof(T),
                             peer,
                             tmp.get(),
                             len * sizeof(T));
                    fn(data, data, tmp.get(), len);
                }
                // Undo bit reversal for four ranks.
                auto *out = reinterpret_cast<T *>(output);
                if (size_ == 4 && (rank_ == 1 || rank_ == 2)) {
                    int peer = 3 - rank_;
                    exchange(peer,
                             data,
                             len * sizeof(T),
                             peer,
                             out,
                             len * sizeof(T));
                } else if (out != data) {
                    std::memcpy(out, data, len * sizeof(T));
                }
            });
        });
        return fd;
    }
};
}  // namespace

void bindSmallTcp(pybind11::module &m) {
    using Release = pybind11::call_guard<pybind11::gil_scoped_release>;
    pybind11::class_<SmallTcp>(m, "_SmallTcpV3")
        .def(pybind11::init<int,
                            int,
                            std::shared_ptr<gloo::rendezvous::Store>,
                            std::shared_ptr<gloo::transport::Device>,
                            std::chrono::milliseconds>(),
             Release())
        .def("close", &SmallTcp::close, Release())
        .def("resume", &SmallTcp::resume, Release())
        .def("broadcast", &SmallTcp::broadcast, Release())
        .def("alltoall", &SmallTcp::alltoall, Release())
        .def("allreduce", &SmallTcp::allreduce, Release())
        .def("reduce_scatter", &SmallTcp::reduceScatter, Release());
}
}  // namespace xoscar
#endif
