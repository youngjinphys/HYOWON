#pragma once

#include "hyowon/io/diagnostic_text.hpp"
#include "hyowon/io/hdf5_handle.hpp"

#include <hdf5.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Attributes, groups and datasets as every HYOWON file stores them. `owner`
// names the kind of file in the message of a refused read.
namespace hyowon::io {

template <typename T>
hid_t native_type() {
    if constexpr (std::is_same_v<T, double>) {
        return H5T_NATIVE_DOUBLE;
    } else if constexpr (std::is_same_v<T, std::uint64_t>) {
        return H5T_NATIVE_UINT64;
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        return H5T_NATIVE_UINT32;
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        return H5T_NATIVE_UINT8;
    } else {
        static_assert(std::is_same_v<T, std::int32_t>);
        return H5T_NATIVE_INT32;
    }
}

// Files store little-endian numbers; HDF5 converts from the memory type.
template <typename T>
H5TypeHandle little_endian_type() {
    auto type = H5TypeHandle::checked(H5Tcopy(native_type<T>()), "copy a number type");
    check_hdf5(H5Tset_order(type.get(), H5T_ORDER_LE), "set the byte order of a type");
    return type;
}

// A numeric attribute is a scalar (extent 0) or a one-dimensional std::array.
template <typename T>
struct AttributeShape {
    using Element = T;
    static constexpr hsize_t extent = 0;
};

template <typename T, std::size_t N>
struct AttributeShape<std::array<T, N>> {
    using Element = T;
    static constexpr hsize_t extent = N;
};

template <typename T>
    requires (!std::is_convertible_v<const T&, std::string>)
void write_attr(hid_t location, const std::string& name, const T& value) {
    using Shape = AttributeShape<T>;
    const std::string context = "write attribute " + name;
    const hsize_t extent = Shape::extent;
    const auto space = H5SpaceHandle::checked(
        extent == 0 ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &extent, nullptr), context);
    const auto attribute = H5AttributeHandle::checked(
        H5Acreate2(
            location, name.c_str(), little_endian_type<typename Shape::Element>().get(),
            space.get(), H5P_DEFAULT, H5P_DEFAULT),
        context);
    check_hdf5(
        H5Awrite(attribute.get(), native_type<typename Shape::Element>(), &value), context);
}

// Strings are null-terminated UTF-8 of fixed length.
inline void write_attr(hid_t location, const std::string& name, const std::string& value) {
    const std::string context = "write attribute " + name;
    const auto space = H5SpaceHandle::checked(H5Screate(H5S_SCALAR), context);
    const auto type = H5TypeHandle::checked(H5Tcopy(H5T_C_S1), context);
    check_hdf5(H5Tset_cset(type.get(), H5T_CSET_UTF8), context);
    check_hdf5(H5Tset_size(type.get(), value.size() + 1), context);
    const auto attribute = H5AttributeHandle::checked(
        H5Acreate2(location, name.c_str(), type.get(), space.get(), H5P_DEFAULT, H5P_DEFAULT),
        context);
    check_hdf5(H5Awrite(attribute.get(), type.get(), value.c_str()), context);
}

inline H5AttributeHandle open_attr(
    hid_t location, const std::string& name, const std::string& owner) {
    const std::string context = owner + " attribute " + name;
    const htri_t exists = H5Aexists(location, name.c_str());
    check_hdf5(exists, "query " + context);
    if (exists == 0) throw std::runtime_error(context + " is missing");
    return H5AttributeHandle::checked(
        H5Aopen(location, name.c_str(), H5P_DEFAULT), "open " + context);
}

template <typename T>
T read_attr(hid_t location, const std::string& name, const std::string& owner = "Snapshot") {
    using Shape = AttributeShape<T>;
    const std::string context = owner + " attribute " + name;
    const auto attribute = open_attr(location, name, owner);
    const auto space = H5SpaceHandle::checked(
        H5Aget_space(attribute.get()), context + " dataspace");
    if (H5Sget_simple_extent_ndims(space.get()) != (Shape::extent == 0 ? 0 : 1)
        || H5Sget_simple_extent_npoints(space.get())
            != static_cast<hssize_t>(Shape::extent == 0 ? 1 : Shape::extent)) {
        throw std::runtime_error(context + " has the wrong shape");
    }
    // HDF5 would convert any number type: admit the stored one first.
    const hid_t memory_type = native_type<typename Shape::Element>();
    const auto stored_type = H5TypeHandle::checked(
        H5Aget_type(attribute.get()), context + " stored datatype");
    detail::require_native_numeric_type(stored_type.get(), memory_type, context);
    T value{};
    check_hdf5(H5Aread(attribute.get(), memory_type, &value), "read " + context);
    return value;
}

// One string of fixed length. The stored size is compared with maximum_bytes
// before anything of that size is allocated.
inline std::string read_string_attr(
    hid_t location,
    const std::string& name,
    std::size_t maximum_bytes,
    const std::string& owner,
    bool require_nonempty = false) {
    const std::string context = owner + " attribute " + name;
    const auto require = [&](bool condition, const char* what) {
        if (!condition) throw std::runtime_error(context + what);
    };
    const auto attribute = open_attr(location, name, owner);
    const auto space = H5SpaceHandle::checked(
        H5Aget_space(attribute.get()), context + " dataspace");
    const auto type = H5TypeHandle::checked(
        H5Aget_type(attribute.get()), context + " type");
    require(
        H5Sget_simple_extent_type(space.get()) == H5S_SCALAR
            && H5Tget_class(type.get()) == H5T_STRING
            && H5Tis_variable_str(type.get()) == 0,
        " must be one string of fixed length");
    // A terminating null byte is not part of the text. HDF5 returns size 0 for
    // an error, which wraps around here.
    const std::size_t stored_bytes = H5Tget_size(type.get());
    require(stored_bytes - 1 <= maximum_bytes, " is longer than the format allows");
    std::string value(stored_bytes, '\0');
    check_hdf5(H5Aread(attribute.get(), type.get(), value.data()), "read " + context);
    value.erase(value.find_last_not_of('\0') + 1);
    require(value.size() <= maximum_bytes, " is longer than the format allows");
    require(!value.empty() || !require_nonempty, " is empty");
    return value;
}

template <typename T>
void require_attr(
    hid_t location,
    const std::string& name,
    const T& expected,
    const std::string& owner = "Snapshot") {
    if (read_attr<T>(location, name, owner) != expected) {
        throw std::runtime_error(owner + " attribute " + name + " has an unexpected value");
    }
}

inline void require_attr(
    hid_t location,
    const std::string& name,
    const std::string& expected,
    const std::string& owner = "Snapshot") {
    const std::string actual = read_string_attr(location, name, 256, owner);
    if (actual != expected) {
        throw std::runtime_error(
            owner + " attribute " + name + " is " + quote_diagnostic_value(actual)
            + " but expected " + quote_diagnostic_value(expected));
    }
}

inline void require_hard_link(
    hid_t location, const std::string& name, const std::string& owner) {
    H5L_info_t info{};
    check_hdf5(
        H5Lget_info(location, name.c_str(), &info, H5P_DEFAULT),
        "query the " + owner + " link " + name);
    if (info.type != H5L_TYPE_HARD) {
        throw std::runtime_error(
            owner + " link " + name + " must be a hard link inside the file");
    }
}

// A new file without object time stamps; the path must be free.
inline H5FileHandle create_hdf5_file(
    const std::filesystem::path& path, const std::string& context) {
    return H5FileHandle::checked(
        H5Fcreate(path.c_str(), H5F_ACC_EXCL,
                  untimed_creation_properties(H5P_FILE_CREATE).get(), H5P_DEFAULT),
        context);
}

inline H5GroupHandle open_group(
    hid_t file, const std::string& name, const std::string& owner = "Snapshot") {
    require_hard_link(file, name, owner);
    return H5GroupHandle::checked(
        H5Gopen2(file, name.c_str(), H5P_DEFAULT), "open the " + owner + " group " + name);
}

inline H5GroupHandle create_group(
    hid_t location,
    const std::string& name,
    const H5PropertyHandle& properties = untimed_creation_properties(H5P_GROUP_CREATE)) {
    return H5GroupHandle::checked(
        H5Gcreate2(location, name.c_str(), H5P_DEFAULT, properties.get(), H5P_DEFAULT),
        "create group " + name);
}

// A dataset of `columns` values per row, one-dimensional for a single column,
// with string attributes in the given order.
template <typename T>
H5DatasetHandle create_dataset(
    hid_t group,
    const std::string& name,
    hsize_t rows,
    hsize_t columns,
    std::initializer_list<std::pair<std::string, std::string>> attributes = {}) {
    const std::string context = "create dataset " + name;
    const hsize_t extent[2] = {rows, columns};
    const auto space = H5SpaceHandle::checked(
        H5Screate_simple(columns == 1 ? 1 : 2, extent, nullptr), context);
    auto dataset = H5DatasetHandle::checked(
        H5Dcreate2(
            group, name.c_str(), little_endian_type<T>().get(), space.get(), H5P_DEFAULT,
            untimed_creation_properties(H5P_DATASET_CREATE).get(), H5P_DEFAULT),
        context);
    for (const auto& [attribute, value] : attributes) {
        write_attr(dataset.get(), attribute, value);
    }
    return dataset;
}

// Opens a dataset that the file itself holds, with this shape and element type.
// read_rows relies on this check: HDF5 would convert any number type.
template <typename T>
H5DatasetHandle open_dataset(
    hid_t group,
    const std::string& name,
    hsize_t rows,
    hsize_t columns,
    const std::string& owner) {
    const std::string context = owner + " dataset " + name;
    require_hard_link(group, name, owner);
    auto dataset = H5DatasetHandle::checked(
        H5Dopen2(group, name.c_str(), H5P_DEFAULT), "open " + context);
    const auto creation = H5PropertyHandle::checked(
        H5Dget_create_plist(dataset.get()), context + " creation properties");
    const H5D_layout_t layout = H5Pget_layout(creation.get());
    if (layout == H5D_LAYOUT_ERROR || layout == H5D_VIRTUAL
        || H5Pget_external_count(creation.get()) != 0) {
        throw std::runtime_error(context + " does not store its values in this file");
    }
    const auto space = H5SpaceHandle::checked(
        H5Dget_space(dataset.get()), context + " dataspace");
    hsize_t extent[2] = {0, 1};
    if (H5Sget_simple_extent_ndims(space.get()) != (columns == 1 ? 1 : 2)
        || H5Sget_simple_extent_dims(space.get(), extent, nullptr) < 0
        || extent[0] != rows || extent[1] != columns) {
        throw std::runtime_error(
            context + " does not have the shape that the file declares elsewhere");
    }
    const auto stored_type = H5TypeHandle::checked(
        H5Dget_type(dataset.get()), context + " stored datatype");
    detail::require_native_numeric_type(stored_type.get(), native_type<T>(), context);
    return dataset;
}

// The file and the memory dataspace of `count` rows from row `offset` on.
inline std::pair<H5SpaceHandle, H5SpaceHandle> select_rows(
    hid_t dataset, const std::string& context, hsize_t offset, hsize_t count) {
    auto file = H5SpaceHandle::checked(H5Dget_space(dataset), context);
    const hsize_t start[2] = {offset, 0};
    hsize_t extent[2] = {0, 1};
    check_hdf5(H5Sget_simple_extent_dims(file.get(), extent, nullptr), context);
    extent[0] = count;
    check_hdf5(
        H5Sselect_hyperslab(file.get(), H5S_SELECT_SET, start, nullptr, extent, nullptr),
        context);
    auto memory = H5SpaceHandle::checked(
        H5Screate_simple(H5Sget_simple_extent_ndims(file.get()), extent, nullptr), context);
    return {std::move(file), std::move(memory)};
}

inline std::string describe_rows(
    const std::string& name, std::size_t offset, std::size_t count) {
    return "dataset " + name + " (first row " + std::to_string(offset)
        + ", number of rows " + std::to_string(count) + ")";
}

template <typename T>
void write_rows(
    const H5DatasetHandle& dataset,
    const std::string& name,
    std::size_t offset,
    std::size_t count,
    const T* data) {
    if (count == 0) return;
    const std::string context = "write " + describe_rows(name, offset, count);
    const auto [file, memory] = select_rows(dataset.get(), context, offset, count);
    check_hdf5(
        H5Dwrite(
            dataset.get(), native_type<T>(), memory.get(), file.get(), H5P_DEFAULT, data),
        context);
}

template <typename T>
void read_rows(
    const H5DatasetHandle& dataset,
    const std::string& name,
    std::size_t offset,
    std::size_t count,
    T* data) {
    if (count == 0) return;
    const std::string context = "read " + describe_rows(name, offset, count);
    const auto [file, memory] = select_rows(dataset.get(), context, offset, count);
    check_hdf5(
        H5Dread(
            dataset.get(), native_type<T>(), memory.get(), file.get(), H5P_DEFAULT, data),
        context);
}

// Creates a dataset and writes all of it.
template <typename T>
void write_dataset(
    hid_t group,
    const std::string& name,
    std::size_t rows,
    hsize_t columns,
    const T* data,
    std::initializer_list<std::pair<std::string, std::string>> attributes = {}) {
    const auto dataset = create_dataset<T>(group, name, rows, columns, attributes);
    write_rows(dataset, name, 0, rows, data);
}

} // namespace hyowon::io
