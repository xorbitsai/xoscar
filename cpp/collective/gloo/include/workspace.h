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

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xoscar {

// A thread-safe pool of raw byte buffers used by Gloo collectives that need
// internal scratch space (currently non-root `reduce` and `reduce_scatter` in
// the default, non-inplace mode).
//
// Buffers are leased by `acquire()` and returned to the pool when the lease is
// released. A later acquire reuses the smallest free buffer that is large
// enough. Buffers are allocated with `new unsigned char[n]` (no value
// initialization) and are retained for reuse only while the total retained
// bytes stay within `max_retain_bytes` and the number of buffers stays within
// `max_buffers`. Leases keep the workspace alive and can be released from any
// thread. `clear()` returns all currently free buffers to the allocator.
// Each pool record owns its byte storage with a unique_ptr array, so a
// failure while recording a new buffer or growing the pool frees the fresh
// storage automatically (no leak and no double free on exception paths).
//
// The workspace never zero-initializes the memory it hands out: callers must
// write every byte they intend to read (the collectives copy or fill their
// working buffer before the algorithm reads it).
class Workspace : public std::enable_shared_from_this<Workspace> {
    struct Buffer;

 public:
    static constexpr size_t kDefaultMaxRetainBytes = 64ULL * 1024 * 1024;
    static constexpr size_t kDefaultMaxBuffers = 4;

    class Lease {
     public:
        Lease() noexcept = default;
        Lease(Lease &&other) noexcept;
        Lease &operator=(Lease &&other) noexcept;
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        ~Lease();

        unsigned char *data() const noexcept { return data_; }
        size_t capacity() const noexcept { return capacity_; }
        bool empty() const noexcept { return data_ == nullptr; }
        void reset() noexcept;

     private:
        friend class Workspace;
        Lease(std::shared_ptr<Workspace> owner, Buffer *buffer) noexcept;

        std::shared_ptr<Workspace> owner_;
        Buffer *buffer_ = nullptr;
        unsigned char *data_ = nullptr;
        size_t capacity_ = 0;
    };

    explicit Workspace(size_t max_retain_bytes = kDefaultMaxRetainBytes,
                       size_t max_buffers = kDefaultMaxBuffers);
    ~Workspace();
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;

    // Acquire a writable buffer of at least `bytes` bytes. Never
    // zero-initializes. The returned lease releases the buffer when destroyed.
    Lease acquire(size_t bytes);

    // Release every free (currently unleased) buffer. Leased buffers remain
    // valid until their lease is released and are then subject to the normal
    // retention limits.
    void clear();

    // Snapshot of the workspace counters. Keys: allocs, reuses, releases,
    // retained_bytes, peak_retained_bytes, peak_allocated_bytes, buffers.
    std::map<std::string, uint64_t> stats() const;

    size_t max_retain_bytes() const noexcept { return max_retain_bytes_; }
    size_t max_buffers() const noexcept { return max_buffers_; }

 private:
    // Buffer is defined in workspace.cc (declared above so Lease can refer to
    // it without exposing its layout in the header).
    // Return a leased buffer to the pool (or drop it), under `mutex_`.
    void release(Buffer *buffer) noexcept;
    // Evict free buffers (largest first) until the retention limits hold.
    void trim_locked() noexcept;

    const size_t max_retain_bytes_;
    const size_t max_buffers_;

    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<Buffer>> buffers_;
    size_t retained_bytes_ = 0;
    size_t leased_bytes_ = 0;
    uint64_t allocs_ = 0;
    uint64_t reuses_ = 0;
    uint64_t releases_ = 0;
    uint64_t peak_retained_bytes_ = 0;
    uint64_t peak_allocated_bytes_ = 0;
};

}  // namespace xoscar
