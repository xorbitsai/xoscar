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

#include <algorithm>
#include <utility>
#include <workspace.h>

namespace xoscar {

struct Workspace::Buffer {
    // The storage is owned by the record itself. `acquire()` builds the
    // unique_ptr before constructing the Buffer, so a failure while
    // allocating the Buffer record or growing `buffers_` frees the storage
    // automatically; there is no manual delete[] anywhere and no leak or
    // double-free on exception paths.
    std::unique_ptr<unsigned char[]> data;
    size_t capacity = 0;
    bool leased = false;
};

Workspace::Lease::Lease(std::shared_ptr<Workspace> owner,
                        Buffer *buffer) noexcept
    : owner_(std::move(owner)), buffer_(buffer),
      data_(buffer != nullptr ? buffer->data.get() : nullptr),
      capacity_(buffer != nullptr ? buffer->capacity : 0) {}

Workspace::Lease::Lease(Lease &&other) noexcept
    : owner_(std::move(other.owner_)),
      buffer_(std::exchange(other.buffer_, nullptr)),
      data_(std::exchange(other.data_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)) {}

Workspace::Lease &Workspace::Lease::operator=(Lease &&other) noexcept {
    if (this != &other) {
        reset();
        owner_ = std::move(other.owner_);
        buffer_ = std::exchange(other.buffer_, nullptr);
        data_ = std::exchange(other.data_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
}

Workspace::Lease::~Lease() { reset(); }

void Workspace::Lease::reset() noexcept {
    if (buffer_ != nullptr) {
        Buffer *buffer = buffer_;
        buffer_ = nullptr;
        data_ = nullptr;
        capacity_ = 0;
        auto owner = std::move(owner_);
        if (owner != nullptr) {
            owner->release(buffer);
        } else {
            // Should not happen: leases are always created by a live
            // workspace and hold a shared_ptr to it, so `owner_` is non-null
            // whenever `buffer_` is. The Buffer record (and the storage it
            // owns) stays owned by Workspace::buffers_; there is nothing we
            // can safely free here without the workspace lock.
        }
    }
}

Workspace::Workspace(size_t max_retain_bytes, size_t max_buffers)
    : max_retain_bytes_(max_retain_bytes), max_buffers_(max_buffers) {}

Workspace::~Workspace() {
    std::lock_guard<std::mutex> lock(mutex_);
    // Erasing each record destroys its Buffer, whose unique_ptr[] frees the
    // storage. Leases impossible here: they keep the workspace alive via
    // shared_ptr.
    buffers_.clear();
    retained_bytes_ = 0;
    leased_bytes_ = 0;
}

Workspace::Lease Workspace::acquire(size_t bytes) {
    if (bytes == 0) {
        return Lease();
    }
    auto self = shared_from_this();
    std::lock_guard<std::mutex> lock(mutex_);

    // Best fit: reuse the smallest free buffer that can hold the request so
    // that small requests do not pin large buffers.
    Buffer *best = nullptr;
    for (auto &buffer : buffers_) {
        if (!buffer->leased && buffer->capacity >= bytes) {
            if (best == nullptr || buffer->capacity < best->capacity) {
                best = buffer.get();
            }
        }
    }

    if (best != nullptr) {
        best->leased = true;
        ++reuses_;
        leased_bytes_ += best->capacity;
        if (leased_bytes_ > peak_allocated_bytes_) {
            peak_allocated_bytes_ = leased_bytes_;
        }
        return Lease(std::move(self), best);
    }

    // Deliberately value-initialization free: no `new unsigned char[bytes]()`
    // and no std::make_unique<unsigned char[]>(bytes), both of which would
    // zero the memory. Every collective using a lease fills the buffer before
    // the algorithm reads it.
    //
    // Strong exception safety: `storage` owns the new[] block until it is
    // moved into the Buffer; if allocating the Buffer record or growing
    // `buffers_` throws, the local unique_ptrs free everything and none of
    // the counters below have been touched yet.
    std::unique_ptr<unsigned char[]> storage
        = std::unique_ptr<unsigned char[]>(new unsigned char[bytes]);
    auto buffer = std::make_unique<Buffer>();
    buffer->data = std::move(storage);
    buffer->capacity = bytes;
    buffer->leased = true;
    Buffer *raw = buffer.get();
    buffers_.push_back(std::move(buffer));
    retained_bytes_ += bytes;
    leased_bytes_ += bytes;
    ++allocs_;
    if (retained_bytes_ > peak_retained_bytes_) {
        peak_retained_bytes_ = retained_bytes_;
    }
    if (leased_bytes_ > peak_allocated_bytes_) {
        peak_allocated_bytes_ = leased_bytes_;
    }
    return Lease(std::move(self), raw);
}

void Workspace::release(Buffer *buffer) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!buffer->leased) {
        return;
    }
    buffer->leased = false;
    leased_bytes_ -= buffer->capacity;
    ++releases_;
    trim_locked();
}

void Workspace::trim_locked() noexcept {
    // Evict the largest free buffers first: they are the least likely to be
    // reused by the common small-request pattern and dominate retained bytes.
    while (buffers_.size() > max_buffers_
           || retained_bytes_ > max_retain_bytes_) {
        Buffer *victim = nullptr;
        for (auto &buffer : buffers_) {
            if (!buffer->leased) {
                if (victim == nullptr || buffer->capacity > victim->capacity) {
                    victim = buffer.get();
                }
            }
        }
        if (victim == nullptr) {
            // Everything still retained is leased by concurrent callers; the
            // limits are re-checked when those leases are released.
            break;
        }
        retained_bytes_ -= victim->capacity;
        // Erasing the record destroys the Buffer; its unique_ptr[] releases
        // the storage.
        auto it
            = std::find_if(buffers_.begin(),
                           buffers_.end(),
                           [victim](const std::unique_ptr<Buffer> &candidate) {
                               return candidate.get() == victim;
                           });
        if (it != buffers_.end()) {
            buffers_.erase(it);
        }
    }
}

void Workspace::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = buffers_.begin();
    while (it != buffers_.end()) {
        if (!(*it)->leased) {
            // Erasing the record destroys the Buffer and frees its storage
            // through the unique_ptr[] member.
            it = buffers_.erase(it);
        } else {
            ++it;
        }
    }
    // Retained bytes are exactly the bytes of buffers that are still leased
    // (free buffers were just released).
    retained_bytes_ = leased_bytes_;
}

std::map<std::string, uint64_t> Workspace::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::map<std::string, uint64_t> result;
    result["allocs"] = allocs_;
    result["reuses"] = reuses_;
    result["releases"] = releases_;
    result["retained_bytes"] = static_cast<uint64_t>(retained_bytes_);
    result["peak_retained_bytes"] = peak_retained_bytes_;
    result["peak_allocated_bytes"] = peak_allocated_bytes_;
    result["buffers"] = static_cast<uint64_t>(buffers_.size());
    return result;
}

}  // namespace xoscar
