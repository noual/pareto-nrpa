// Random number generators reproducing, draw for draw, the two RNG streams used
// by the Python implementation:
//   * PyRandom      -> CPython's `random` module (random.seed(int), random.random(),
//                      random.randint(), random.choices())
//   * NumpyLegacy   -> numpy's legacy global RNG (np.random.seed(int),
//                      np.random.choice(list) without p, i.e. masked randint)
// Both are MT19937; they differ in seeding and in how raw 32-bit words are
// turned into floats / bounded integers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

class MT19937 {
public:
    static constexpr int N = 624;
    static constexpr int M = 397;

    void init_genrand(uint32_t s) {
        mt_[0] = s;
        for (int i = 1; i < N; ++i)
            mt_[i] = 1812433253U * (mt_[i - 1] ^ (mt_[i - 1] >> 30)) + static_cast<uint32_t>(i);
        idx_ = N;
    }

    // CPython's init_by_array (Modules/_randommodule.c)
    void init_by_array(const uint32_t* key, size_t key_length) {
        init_genrand(19650218U);
        size_t i = 1, j = 0;
        size_t k = (static_cast<size_t>(N) > key_length ? N : key_length);
        for (; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525U)) + key[j] + static_cast<uint32_t>(j);
            ++i; ++j;
            if (i >= static_cast<size_t>(N)) { mt_[0] = mt_[N - 1]; i = 1; }
            if (j >= key_length) j = 0;
        }
        for (k = N - 1; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941U)) - static_cast<uint32_t>(i);
            ++i;
            if (i >= static_cast<size_t>(N)) { mt_[0] = mt_[N - 1]; i = 1; }
        }
        mt_[0] = 0x80000000U;
        idx_ = N;
    }

    uint32_t next32() {
        static constexpr uint32_t mag01[2] = {0x0U, 0x9908b0dfU};
        uint32_t y;
        if (idx_ >= N) {
            int kk;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt_[kk] & 0x80000000U) | (mt_[kk + 1] & 0x7fffffffU);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt_[kk] & 0x80000000U) | (mt_[kk + 1] & 0x7fffffffU);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            y = (mt_[N - 1] & 0x80000000U) | (mt_[0] & 0x7fffffffU);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
            idx_ = 0;
        }
        y = mt_[idx_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }

private:
    uint32_t mt_[N];
    int idx_ = N + 1;
};

// Mirror of CPython's random.Random (Python >= 3.2 seeding, 3.12 algorithms).
class PyRandom {
public:
    // random.seed(n) for a non-negative int n < 2**64
    void seed(uint64_t n) {
        uint32_t key[2];
        size_t used;
        if (n == 0) { key[0] = 0; used = 1; }
        else {
            key[0] = static_cast<uint32_t>(n & 0xffffffffULL);
            key[1] = static_cast<uint32_t>(n >> 32);
            used = key[1] ? 2 : 1;
        }
        mt_.init_by_array(key, used);
    }

    // random.random(): 53-bit float in [0, 1)
    double random() {
        uint32_t a = mt_.next32() >> 5, b = mt_.next32() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    // random.getrandbits(k) for 0 <= k <= 64
    uint64_t getrandbits(int k) {
        if (k == 0) return 0;
        if (k <= 32) return mt_.next32() >> (32 - k);
        uint64_t lo = mt_.next32();                // least significant word first
        uint64_t hi = mt_.next32() >> (64 - k);    // k - 32 bits remaining
        return lo | (hi << 32);
    }

    // random._randbelow(n) (getrandbits rejection sampling)
    uint64_t randbelow(uint64_t n) {
        int k = 64 - __builtin_clzll(n);  // n.bit_length()
        uint64_t r = getrandbits(k);
        while (r >= n) r = getrandbits(k);
        return r;
    }

    // random.randint(a, b) for 0 <= a <= b, b - a + 1 < 2**64
    uint64_t randint(uint64_t a, uint64_t b) { return a + randbelow(b - a + 1); }

    // random.choices(range(len(weights)), weights=weights)[0]
    // cum_weights = list(accumulate(weights)); bisect_right(cum, random()*total, 0, n-1)
    size_t choices_index(const double* weights, size_t n, std::vector<double>& cum) {
        cum.resize(n);
        double acc = weights[0];
        cum[0] = acc;
        for (size_t i = 1; i < n; ++i) { acc = acc + weights[i]; cum[i] = acc; }
        double total = cum[n - 1] + 0.0;
        double x = random() * total;
        size_t lo = 0, hi = n - 1;
        while (lo < hi) {
            size_t mid = (lo + hi) / 2;
            if (x < cum[mid]) hi = mid; else lo = mid + 1;
        }
        return lo;
    }

private:
    MT19937 mt_;
};

// Mirror of numpy's legacy RandomState (the np.random.* global functions).
class NumpyLegacyRandom {
public:
    void seed(uint32_t s) { mt_.init_genrand(s); }

    // np.random.randint(n) / np.random.choice(seq_of_size_n): masked rejection
    // method (random_bounded_uint64_fill, rng <= 0xFFFFFFFF); no draw when n == 1.
    uint64_t choice_index(uint64_t n) {
        uint64_t rng = n - 1;
        if (rng == 0) return 0;
        uint32_t mask = static_cast<uint32_t>(rng);
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16;
        uint32_t val;
        while ((val = (mt_.next32() & mask)) > rng) {}
        return val;
    }
    uint64_t randint(uint64_t n) { return choice_index(n); }

    // np.random.random() / random_sample(): 53-bit double
    double random() {
        uint32_t a = mt_.next32() >> 5, b = mt_.next32() >> 6;
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }

    // random_interval(max): used by shuffle / permutation
    uint64_t interval(uint64_t max) {
        if (max == 0) return 0;
        uint64_t mask = max;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16; mask |= mask >> 32;
        uint64_t value;
        while ((value = (mt_.next32() & mask)) > max) {}  // max <= 0xffffffff here
        return value;
    }

    // np.random.permutation(n): arange(n) shuffled with the legacy Fisher-Yates
    void permutation(size_t n, std::vector<int>& out) {
        out.resize(n);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int>(i);
        for (size_t i = n; i-- > 1;) {
            const size_t j = interval(i);
            std::swap(out[i], out[j]);
        }
    }
    std::vector<int> permutation(size_t n) {
        std::vector<int> v;
        permutation(n, v);
        return v;
    }

    // np.random.choice(n_items, p=probs): cdf = cumsum(p); cdf /= cdf[-1];
    // searchsorted(cdf, random_sample(), side='right')
    size_t choice_p(const double* p, size_t n, std::vector<double>& cdf) {
        cdf.resize(n);
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) { acc = (i == 0) ? p[0] : acc + p[i]; cdf[i] = acc; }
        // cdf /= cdf[-1]: the cumulative sums are non-decreasing and so are their quotients by
        // the same positive number, so the search below only divides the entries it probes
        const double last = cdf[n - 1];
        const double u = random();
        size_t lo = 0, hi = n;  // searchsorted(cdf, u, side='right'): first index with cdf > u
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (u < cdf[mid] / last) hi = mid; else lo = mid + 1;
        }
        return lo;
    }

private:
    MT19937 mt_;
};
