#include "../src/analysis/tidal_tensor_inertia.hpp"

#include <array>
#include <cstddef>
#include <cstdio>

namespace {

struct Case {
    const char* label;
    // xx, xy, xz, yy, yz, zz, threshold
    std::array<double, 7> values;
    int expected;
};

bool check(const Case& c) {
    const auto& a = c.values;
    const int actual = hyowon::analysis::detail::tidal_tensor_positive_count(
        a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
    if (actual == c.expected) return true;
    std::fprintf(stderr, "%s: expected %d eigenvalues above threshold, got %d\n",
                 c.label, c.expected, actual);
    return false;
}

} // namespace

int main() {
    constexpr double e = 0x1p-54;
    bool ok = true;

    // For every off-diagonal placement, the eigenvalues are 1-e, 1, 1+e.
    // All three would round to binary64 1, but exactly one is above 1.
    for (const std::size_t mixed : {1U, 2U, 4U}) {
        for (const double coupling : {e, -e}) {
            Case c{"tiny off-diagonal split", {1, 0, 0, 1, 0, 1, 1}, 1};
            c.values[mixed] = coupling;
            ok = check(c) && ok;
        }
    }

    // The 2x2 rank-one block has eigenvalues 2, 0, 0. If the shifted
    // diagonal were rounded first at t=-e, one positive root would be lost.
    for (const Case& c : std::array<Case, 3>{{
             {"rank-one block, below zero", {1, 1, 0, 1, 0, 0, -e}, 3},
             {"rank-one block, at zero",    {1, 1, 0, 1, 0, 0,  0}, 1},
             {"rank-one block, above zero", {1, 1, 0, 1, 0, 0,  e}, 1},
         }}) {
        ok = check(c) && ok;
    }

    // v v^T for v=(1,-2,3) has eigenvalues 14, 0, 0. Its distinct signed
    // mixed components exercise the full coefficient expansion; no
    // numerical eigensolver supplies the reference counts.
    for (const Case& c : std::array<Case, 3>{{
             {"signed rank one, below zero", {1, -2, 3, 4, -6, 9, -e}, 3},
             {"signed rank one, at zero",    {1, -2, 3, 4, -6, 9,  0}, 1},
             {"signed rank one, at trace",   {1, -2, 3, 4, -6, 9, 14}, 0},
         }}) {
        ok = check(c) && ok;
    }

    ok = check({"diagonal equality", {2, 0, 0, 1, 0, 0, 0}, 2}) && ok;
    return ok ? 0 : 1;
}
