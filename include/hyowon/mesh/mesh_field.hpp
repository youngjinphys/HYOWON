#pragma once

#include "hyowon/core/transient_mapping.hpp"
#include "hyowon/core/types.hpp"

#include <complex>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>

namespace hyowon {
namespace mesh {

struct ExternalMeshStorageTag {
    explicit ExternalMeshStorageTag() = default;
};

inline constexpr ExternalMeshStorageTag external_mesh_storage{};

template <typename T>
class MeshField {
public:
    explicit MeshField(std::size_t num_elements)
        : size_(num_elements) {
        if (num_elements == 0) return;
        constexpr std::size_t alignment = 64;
        const std::size_t bytes =
            (num_elements * sizeof(T) + alignment - 1) / alignment * alignment;

        void* ptr = core::detail::try_map_transient(bytes);
        if (ptr) data_.get_deleter().mapped_bytes = bytes;
        if (!ptr) ptr = std::aligned_alloc(alignment, bytes);
        if (!ptr) throw std::bad_alloc();
        data_.reset(static_cast<T*>(ptr));

        std::uninitialized_value_construct_n(data_.get(), num_elements);
    }

    MeshField(
        T* external_data,
        std::size_t num_elements,
        ExternalMeshStorageTag)
        : size_(num_elements),
          data_(external_data, AlignedDeleter{false}) {}

    // Zero for a moved-from field, whose data() is null.
    std::size_t size() const noexcept { return data_ ? size_ : 0; }
    T* data() noexcept { return data_.get(); }
    const T* data() const noexcept { return data_.get(); }

    T* begin() noexcept { return data_.get(); }
    const T* begin() const noexcept { return data_.get(); }
    T* end() noexcept { return data_.get() + size(); }
    const T* end() const noexcept { return data_.get() + size(); }

    T& operator[](std::size_t idx) { return data_[idx]; }
    const T& operator[](std::size_t idx) const { return data_[idx]; }

private:
    struct AlignedDeleter {
        bool release{true};
        std::size_t mapped_bytes{0};

        void operator()(T* ptr) const noexcept {
            if (!release) return;
            if (mapped_bytes) {
                (void)::munmap(ptr, mapped_bytes);
                return;
            }
            std::free(ptr);
        }
    };

    std::size_t size_{0};
    std::unique_ptr<T[], AlignedDeleter> data_;
};

using RealField = MeshField<core::Real>;
using ComplexField = MeshField<std::complex<core::Real>>;

} // namespace mesh
} // namespace hyowon
