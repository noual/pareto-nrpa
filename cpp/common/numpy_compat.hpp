// Floating-point helpers that reproduce numpy's evaluation order.
#pragma once

#include <cmath>
#include <cstddef>

namespace npc {

// numpy's DOUBLE_pairwise_sum (numpy/_core/src/umath/loops_utils.h.src)
inline double pairwise_sum(const double* a, std::ptrdiff_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::ptrdiff_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        std::ptrdiff_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    std::ptrdiff_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// The reduction loop sees the array in chunks of the ufunc buffer size (8192 elements):
// ndarray.sum() = ((0.0 + pairwise(chunk 1)) + pairwise(chunk 2)) + ...
constexpr std::ptrdiff_t kReduceChunk = 8192;

// ndarray.sum() / np.sum for a 1-D contiguous float64 array
inline double sum(const double* a, std::ptrdiff_t n) {
    double s = 0.0;
    for (std::ptrdiff_t lo = 0; lo < n; lo += kReduceChunk)
        s = s + pairwise_sum(a + lo, n - lo < kReduceChunk ? n - lo : kReduceChunk);
    return s;
}

// np.exp. NOTE: on CPUs with AVX512_SKX, pip builds of numpy compute float64 exp
// with Intel SVML (__svml_exp8_ha), which differs from glibc's exp by 1 ulp on a
// few percent of inputs. We use the C library's exp; see README for the impact.
inline double exp(double x) { return std::exp(x); }

}  // namespace npc
