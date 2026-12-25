#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <vector>

#include <sys/mman.h>

namespace hyowon::core::detail {

// Heap grids can stay resident after their last consumer. In particular,
// freeing an FFT planning grid can raise glibc's dynamic mmap threshold,
// causing same-size or smaller fields to remain in the arena across phases.
// Use independent VM regions for large transient allocations, without
// changing allocator policy for the process. A region starts at a page. Null for
// less than 1 MiB and on failure; the caller then takes heap memory.
inline void* try_map_transient(std::size_t bytes) noexcept {
    if (bytes < (1U << 20)) return nullptr;
    void* data = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON, -1, 0);
    return data == MAP_FAILED ? nullptr : data;
}

// For arrays that every step releases and allocates again with another size.
// macOS keeps freed heap blocks of this kind for a request of the same size, so
// that they would pile up. Arrays of 1 MiB or more get a VM region of their own.
template <typename T>
struct TransientAllocator {
    using value_type = T;

    TransientAllocator() = default;
    template <typename U>
    TransientAllocator(const TransientAllocator<U>&) noexcept {}

    T* allocate(std::size_t count) {
        if (!mapped(count)) return std::allocator<T>{}.allocate(count);
        void* data = ::mmap(nullptr, count * sizeof(T), PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON, -1, 0);
        if (data == MAP_FAILED) throw std::bad_alloc();
        return static_cast<T*>(data);
    }
    void deallocate(T* data, std::size_t count) noexcept {
        if (mapped(count)) (void)::munmap(data, count * sizeof(T));
        else std::allocator<T>{}.deallocate(data, count);
    }
    template <typename U>
    bool operator==(const TransientAllocator<U>&) const noexcept { return true; }

private:
    static bool mapped(std::size_t count) noexcept {
        return count >= (std::size_t{1} << 20) / sizeof(T);
    }
};

} // namespace hyowon::core::detail

namespace hyowon::core {

template <typename T>
using TransientVector = std::vector<T, detail::TransientAllocator<T>>;

} // namespace hyowon::core
