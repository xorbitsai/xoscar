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

#include <workspace.h>

#include <algorithm>
#include <utility>

namespace xoscar {

struct Workspace::Buffer {
    unsigned char *data = nullptr;
    size_t capacity = 0;
    bool leased = false;
};

Workspace::Lease::Lease(std::shared_ptr<Workspace> owner,
                        Buffer *buffer) noexcept
    : owner_(std::move(owner)),
      buffer_(buffer),
      data_(buffer != nullptr ? buffer->data : nullptr),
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
            // workspace. Release the raw storage instead of leaking it; the
            // Buffer record itself is owned by Workspace::buffers_.
            delete[] buffer->data;
            buffer->data = nullptr;
        }
    }
}

Workspace::Workspace(size_t max_retain_bytes, size_t max_buffers)
    : max_retain_bytes_(max_retain_bytes), max_buffers_(max_buffers) {}

Workspace::~Workspace() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &buffer : buffers_) {
        delete[] buffer->data;
    }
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
    unsigned char *data = new unsigned char[bytes];
    auto buffer = std::make_unique<Buffer>();
    buffer->data = data;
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
    while (buffers_.size() > max_buffers_ ||
           retained_bytes_ > max_retain_bytes_) {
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
        // Free the raw storage before erasing: erase() destroys the Buffer
        // record through its unique_ptr, so the record must not be touched
        // afterwards.
        unsigned char *data = victim->data;
        victim->data = nullptr;
        auto it = std::find_if(
            buffers_.begin(), buffers_.end(),
            [victim](const std::unique_ptr<Buffer> &candidate) {
                return candidate.get() == victim;
            });
        if (it != buffers_.end()) {
            buffers_.erase(it);
        }
        delete[] data;
    }
}

void Workspace::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = buffers_.begin();
    while (it != buffers_.end()) {
        if (!(*it)->leased) {
            // Release the storage first, then erase (which deletes the Buffer
            // record via unique_ptr). Doing it in the other order would
            // double-free the Buffer record.
            unsigned char *data = (*it)->data;
            (*it)->data = nullptr;
            it = buffers_.erase(it);
            delete[] data;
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
