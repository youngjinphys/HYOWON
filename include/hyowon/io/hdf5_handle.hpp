#pragma once

#include "hyowon/io/diagnostic_text.hpp"

#include <hdf5.h>

#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace hyowon {
namespace io {

namespace detail {

inline std::atomic<std::uint64_t> hdf5_close_failure_epoch{0};

// Filled by a callback that HDF5 calls, so nothing here allocates.
struct Hdf5FailureCause {
    char function[96]{};
    char description[256]{};
    int reported_errno{};
};

inline herr_t collect_hdf5_failure_cause(
    unsigned depth, const H5E_error2_t* frame, void* data) noexcept {
    auto& cause = *static_cast<Hdf5FailureCause*>(data);
    const char* text = frame->desc != nullptr ? frame->desc : "";
    if (depth == 0) {
        std::snprintf(cause.function, sizeof(cause.function), "%s",
                      frame->func_name != nullptr ? frame->func_name : "HDF5");
        std::snprintf(cause.description, sizeof(cause.description), "%s", text);
    }
    // The sec2 driver includes this field in some, but not all, failures.
    // Never infer the cause from the process errno after HDF5 has returned.
    const std::string_view description(text);
    constexpr std::string_view marker = ", errno = ";
    const auto pos = description.rfind(marker);
    if (pos == std::string_view::npos) return 0;
    const auto* start = description.data() + pos + marker.size();
    const auto* end = description.data() + description.size();
    int number = 0;
    const auto parsed = std::from_chars(start, end, number);
    if (parsed.ec != std::errc{} || number <= 0
        || (parsed.ptr != end && *parsed.ptr != ',')) return 0;
    cause.reported_errno = number;
    return 1;
}

// The innermost failing HDF5 function with the error number its driver
// reported, or else with its description. Call it before any other HDF5 call
// (including a handle destructor) replaces this thread's error stack.
inline std::string hdf5_failure_cause() {
    Hdf5FailureCause cause;
    (void)H5Ewalk2(H5E_DEFAULT, H5E_WALK_UPWARD, collect_hdf5_failure_cause, &cause);
    if (cause.function[0] == '\0') return {};
    std::string text = std::string(" in ") + cause.function;
    if (cause.reported_errno != 0) {
        text += " (HDF5 reported errno=" + std::to_string(cause.reported_errno)
            + ", " + std::generic_category().message(cause.reported_errno) + ")";
    } else {
        text += ": " + quote_diagnostic_value(cause.description);
    }
    return text;
}

} // namespace detail

inline std::uint64_t current_hdf5_close_failure_epoch() noexcept {
    return detail::hdf5_close_failure_epoch.load(std::memory_order_acquire);
}

inline void require_no_hdf5_close_failures_since(
    std::uint64_t baseline,
    const std::string& context) {
    if (current_hdf5_close_failure_epoch() != baseline) {
        throw std::runtime_error(
            "HDF5 object close failed before publication: " + context);
    }
}

template <herr_t (*Closer)(hid_t)>
class Hdf5Handle {
public:
    Hdf5Handle() = default;
    explicit Hdf5Handle(hid_t id) noexcept : id_(id) {}

    static Hdf5Handle checked(hid_t id, const std::string& context) {
        if (id < 0) {
            throw std::runtime_error(
                "HDF5 handle creation/open failed: " + context
                + detail::hdf5_failure_cause());
        }
        return Hdf5Handle(id);
    }

    ~Hdf5Handle() { reset(); }

    Hdf5Handle(const Hdf5Handle&) = delete;
    Hdf5Handle& operator=(const Hdf5Handle&) = delete;

    Hdf5Handle(Hdf5Handle&& other) noexcept
        : id_(std::exchange(other.id_, -1)) {}

    Hdf5Handle& operator=(Hdf5Handle&& other) noexcept {
        if (this != &other) {
            reset();
            id_ = std::exchange(other.id_, -1);
        }
        return *this;
    }

    hid_t get() const noexcept { return id_; }

    void reset() noexcept {
        if (id_ >= 0 && Closer(id_) < 0) {
            detail::hdf5_close_failure_epoch.fetch_add(1, std::memory_order_release);
        }
        id_ = -1;
    }

private:
    hid_t id_{-1};
};

using H5FileHandle = Hdf5Handle<H5Fclose>;
using H5GroupHandle = Hdf5Handle<H5Gclose>;
using H5DatasetHandle = Hdf5Handle<H5Dclose>;
using H5SpaceHandle = Hdf5Handle<H5Sclose>;
using H5AttributeHandle = Hdf5Handle<H5Aclose>;
using H5TypeHandle = Hdf5Handle<H5Tclose>;
using H5PropertyHandle = Hdf5Handle<H5Pclose>;

// With the automatic error-stack print disabled (prepare_hdf5_library), the
// message names the cause, so that a full device or a damaged file can be told
// from a schema error. Call it directly on the status.
inline void check_hdf5(herr_t status, const std::string& context) {
    if (status < 0) {
        throw std::runtime_error(
            "HDF5 operation failed: " + context + detail::hdf5_failure_cause());
    }
}

// Every HYOWON executable calls this exactly once, before any other HDF5 call
// (after MPI start-up in MPI builds). H5dont_atexit() does not initialize the
// library; HDF5 1.10 rejects it after initialization or a repeated call, so a
// misplaced call fails instead of being ignored.
//
// HDF5 1.10 registers a library teardown with atexit() unless H5dont_atexit()
// precedes initialization. When H5Fclose fails while an exception unwinds (a
// full device, a file-size limit), HDF5 1.10.10 can leave that file identifier
// registered and crash on it during the teardown, after HYOWON has reported
// the failure. HYOWON closes every file through its handle and checks the
// close before publishing, so nothing depends on that teardown.
//
// The library's own error stack, printed ahead of each exception, is disabled.
inline void prepare_hdf5_library() {
    check_hdf5(
        H5dont_atexit(),
        "disable the HDF5 library teardown at process exit"
        " (must precede every other HDF5 call, once)");
    check_hdf5(
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr),
        "disable the automatic HDF5 error-stack printing");
}

// A creation property list of the given class (H5P_FILE_CREATE,
// H5P_GROUP_CREATE or H5P_DATASET_CREATE) that differs from the default only
// in recording no object time stamps. HDF5 otherwise writes them into the header
// of every group and dataset. They are one source of byte differences between
// executions that write the same content. HYOWON identifies file bytes by
// SHA-256 (for example the IC snapshot of a restart). A file creation property
// list carries the setting for the root group.
inline H5PropertyHandle untimed_creation_properties(hid_t property_class) {
    auto properties = H5PropertyHandle::checked(
        H5Pcreate(property_class),
        "create object creation properties without time stamps");
    check_hdf5(
        H5Pset_obj_track_times(properties.get(), 0),
        "turn off object time stamps");
    return properties;
}

// Default-format HDF5 groups keep attributes in compact object-header
// messages. A fixed-length provenance string near the public persisted-text
// bound can exceed that representation even though H5Tset_size accepted it.
// Tracking attribute creation order enables the modern object representation;
// a zero phase-change threshold forces dense storage from the first attribute
// without changing the group path, attribute name, or datatype.
inline H5PropertyHandle provenance_group_creation_properties() {
    auto properties = untimed_creation_properties(H5P_GROUP_CREATE);
    check_hdf5(
        H5Pset_attr_creation_order(
            properties.get(), H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED),
        "track the attribute creation order of a group");
    check_hdf5(
        H5Pset_attr_phase_change(properties.get(), 0U, 0U),
        "select dense attribute storage for a group");
    return properties;
}

namespace detail {

// Attributes and datasets must hold numbers of the class, width, signedness
// and bit layout of the native schema, so that HDF5 never converts a value
// silently. Byte order is not compared.
inline void require_native_numeric_type(
    hid_t stored_type,
    hid_t expected_type,
    const std::string& context) {
    if (H5Tget_class(stored_type) != H5Tget_class(expected_type)) {
        throw std::runtime_error(
            "Numeric HDF5 type class mismatch: " + context);
    }
    auto native_order = H5TypeHandle::checked(H5Tcopy(stored_type), context);
    check_hdf5(H5Tset_order(native_order.get(), H5Tget_order(expected_type)), context);
    if (H5Tequal(native_order.get(), expected_type) <= 0) {
        throw std::runtime_error(
            "Numeric HDF5 layout differs from the native schema: " + context);
    }
}

} // namespace detail

} // namespace io
} // namespace hyowon
