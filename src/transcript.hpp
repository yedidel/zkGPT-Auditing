// Fiat-Shamir transcript (SHA-256).
//
// Every prover message is absorbed in protocol order and every verifier
// challenge is derived from the transcript state after the messages it must
// follow. A challenge is a function of the absorbed bytes only, so a verifier
// that holds the messages re-derives every challenge.
//
// Encoding: each absorbed item is tag (1 byte) || length (8 bytes, LE) || data,
// which is prefix-free. Challenge i is the first 48 bytes of
//   SHA-256(T || 0x06 || i) || SHA-256(T || 0x07 || i)
// reduced mod r, where T is the encoded transcript so far; the challenge is
// then absorbed itself.

#ifndef ZKGPT_TRANSCRIPT_HPP
#define ZKGPT_TRANSCRIPT_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "global_var.hpp"
#include "polynomial.h"

namespace fs {

// Self-contained SHA-256 (FIPS 180-4).
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        static const uint32_t H0[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                       0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        for (int i = 0; i < 8; ++i) h_[i] = H0[i];
        len_ = 0;
        blen_ = 0;
    }
    void update(const void *data, size_t n) {
        const uint8_t *p = (const uint8_t *)data;
        len_ += n;
        if (blen_) {
            size_t take = 64 - blen_;
            if (take > n) take = n;
            std::memcpy(buf_ + blen_, p, take);
            blen_ += take; p += take; n -= take;
            if (blen_ == 64) { block(buf_); blen_ = 0; }
        }
        while (n >= 64) { block(p); p += 64; n -= 64; }
        if (n) { std::memcpy(buf_, p, n); blen_ = n; }
    }
    // Finalizes this object (use a copy to keep the running state).
    void final(uint8_t out[32]) {
        const uint64_t bits = len_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (blen_ != 56) update(&zero, 1);
        uint8_t lb[8];
        for (int i = 0; i < 8; ++i) lb[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(lb, 8);
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = (uint8_t)(h_[i] >> 24);
            out[4 * i + 1] = (uint8_t)(h_[i] >> 16);
            out[4 * i + 2] = (uint8_t)(h_[i] >> 8);
            out[4 * i + 3] = (uint8_t)(h_[i]);
        }
    }
    static void hash(const void *data, size_t n, uint8_t out[32]) {
        Sha256 s; s.update(data, n); s.final(out);
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t *p) {
        static const uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) |
                   ((uint32_t)p[4 * i + 2] << 8) | (uint32_t)p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8];
    uint64_t len_;
    uint8_t  buf_[64];
    size_t   blen_;
};

inline std::string hex32(const uint8_t d[32]) {
    static const char *x = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) { s[2 * i] = x[d[i] >> 4]; s[2 * i + 1] = x[d[i] & 15]; }
    return s;
}

// FIPS 180-4 test vectors.
inline bool sha256_selftest() {
    uint8_t d[32];
    Sha256::hash("abc", 3, d);
    if (hex32(d) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") return false;
    const char *m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    Sha256::hash(m, std::strlen(m), d);
    if (hex32(d) != "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") return false;
    return true;
}

class Transcript {
public:
    void reset(const char *domain) {
        h_.reset();
        n_chal_ = 0; n_bytes_ = 0; seconds_ = 0;
        label(domain);
    }
    void label(const char *s) { put(1, s, std::strlen(s)); }
    void bytes(const void *p, size_t n) { put(2, p, n); }
    void u64(uint64_t x) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(x >> (8 * i));
        put(3, b, 8);
    }
    void fr(const F &x) {
        uint8_t b[64] = {0};
        size_t n = x.serialize(b, sizeof(b));
        put(4, b, n);
    }
    void g1(const G1 &P) {
        uint8_t b[128] = {0};
        size_t n = P.serialize(b, sizeof(b));
        put(5, b, n);
    }
    void g1s(const G1 *P, size_t n) {
        u64((uint64_t)n);
        for (size_t i = 0; i < n; ++i) g1(P[i]);
    }
    void poly(const quadratic_poly &q) { fr(q.a); fr(q.b); fr(q.c); }

    F challenge() {
        auto t0 = std::chrono::steady_clock::now();
        uint8_t ctr[9], d[64];
        for (int i = 0; i < 8; ++i) ctr[1 + i] = (uint8_t)(n_chal_ >> (8 * i));
        Sha256 a = h_; ctr[0] = 6; a.update(ctr, 9); a.final(d);
        Sha256 b = h_; ctr[0] = 7; b.update(ctr, 9); b.final(d + 32);
        F x;
        bool ok = false;
        x.setLittleEndianMod(&ok, d, 48);
        if (!ok) { std::fprintf(stderr, "[transcript] hash-to-field failed\n"); x.clear(); }
        ++n_chal_;
        seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fr(x);
        return x;
    }
    std::vector<F> challenges(size_t n) {
        std::vector<F> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = challenge();
        return v;
    }

    uint64_t num_challenges() const { return n_chal_; }
    uint64_t num_bytes() const { return n_bytes_; }
    double seconds() const { return seconds_; }

private:
    void put(uint8_t tag, const void *p, size_t n) {
        auto t0 = std::chrono::steady_clock::now();
        uint8_t hdr[9];
        hdr[0] = tag;
        for (int i = 0; i < 8; ++i) hdr[1 + i] = (uint8_t)((uint64_t)n >> (8 * i));
        h_.update(hdr, 9);
        if (n) h_.update(p, n);
        n_bytes_ += 9 + n;
        seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    Sha256   h_;
    uint64_t n_chal_ = 0, n_bytes_ = 0;
    double   seconds_ = 0;
};

// The proof transcript shared by the in-process prover and verifier.
inline Transcript &tr() {
    static Transcript t;
    return t;
}

// ---------------------------------------------------------------------------
// Prover-to-verifier messages. Every message the verifier reads passes through
// one of the recv() functions below, before the verifier uses it. recv()
// counts the message by type, applies the test perturbation when it is the
// selected message, and absorbs it into the transcript.
//   FUZZ_MSG=<k>:<seed>  message k (1-based) gets a nonzero field element
//                        derived from seed added to one coordinate (a G1
//                        coordinate gets that multiple of a fixed generator).
//   FUZZ_MAP=1           print the message sequence as runs of (type, phase).
// ---------------------------------------------------------------------------
enum MsgType { MSG_SUMCHECK = 0, MSG_CLAIM, MSG_COMMITMENT, MSG_LOOKUP, MSG_IPA, MSG_NTYPES };

inline const char *msg_type_name(int t) {
    static const char *n[MSG_NTYPES] = {"sumcheck-poly", "claim", "commitment", "lookup", "ipa"};
    return (t >= 0 && t < MSG_NTYPES) ? n[t] : "?";
}

class Inbox {
public:
    Inbox() {
        if (const char *e = std::getenv("FUZZ_MSG")) {
            unsigned long long k = 0, s = 0;
            if (std::sscanf(e, "%llu:%llu", &k, &s) >= 1 && k > 0) { fuzz_ = true; k_ = k; rng_ = s; }
        }
        map_ = std::getenv("FUZZ_MAP") != nullptr;
    }
    bool fuzz() const { return fuzz_; }
    // Prefix of the phase names of the following messages (the subprotocol).
    void context(const std::string &c) { ctx_ = c; }
    // Counts one message of n coordinates; returns the coordinate to perturb
    // or -1.
    long long next(int type, const std::string &phase_in, size_t n) {
        const std::string phase = ctx_.empty() ? phase_in : ctx_ + ":" + phase_in;
        ++total_;
        ++count_[type];
        if (map_ && (type != seg_type_ || phase != seg_phase_)) {
            flush_segment(total_ - 1);
            seg_start_ = total_; seg_type_ = type; seg_phase_ = phase;
        }
        last_type_ = type;
        last_phase_ = phase;
        if (!fuzz_ || total_ != k_ || n == 0) return -1;
        fired_ = true;
        const long long c = (long long)(rnd() % n);
        std::fprintf(stderr, "[FUZZ] msg %llu type=%s phase=%s coord=%lld/%zu\n",
                     (unsigned long long)total_, msg_type_name(type), phase.c_str(), c, n);
        return c;
    }
    F delta() {
        uint8_t b[32];
        for (int i = 0; i < 4; ++i) { uint64_t x = rnd(); std::memcpy(b + 8 * i, &x, 8); }
        F d; bool ok = false;
        d.setLittleEndianMod(&ok, b, 32);
        if (d.isZero()) d = 1;
        return d;
    }
    G1 generator() const {
        G1 g;
        mcl::bn::hashAndMapToG1(g, "zkgpt-fuzz-generator", 20);
        return g;
    }
    // The point the verifier stopped at: the last message it read.
    std::string where() const {
        char b[64];
        std::snprintf(b, sizeof(b), "msg=%llu type=%s", (unsigned long long)total_, msg_type_name(last_type_));
        return std::string(b) + " phase=" + last_phase_;
    }
    void finish() {
        if (finished_) return;
        finished_ = true;
        if (map_) flush_segment(total_);
        std::fprintf(stderr, "[FUZZ-COUNT] total=%llu", (unsigned long long)total_);
        for (int t = 0; t < MSG_NTYPES; ++t)
            std::fprintf(stderr, " %s=%llu", msg_type_name(t), (unsigned long long)count_[t]);
        std::fprintf(stderr, "\n");
        if (fuzz_ && !fired_)
            std::fprintf(stderr, "[FUZZ] msg %llu not reached (total %llu)\n",
                         (unsigned long long)k_, (unsigned long long)total_);
    }

private:
    uint64_t rnd() {   // splitmix64
        uint64_t z = (rng_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    // Prints the current run of messages, which ends at message `end`.
    void flush_segment(uint64_t end) {
        if (seg_type_ < 0) return;
        std::fprintf(stderr, "[FUZZ-MAP] %llu %llu %s %s\n", (unsigned long long)seg_start_,
                     (unsigned long long)end, msg_type_name(seg_type_), seg_phase_.c_str());
    }
    bool fuzz_ = false, map_ = false, fired_ = false, finished_ = false;
    uint64_t k_ = 0, rng_ = 0, total_ = 0, count_[MSG_NTYPES] = {0, 0, 0, 0, 0};
    int last_type_ = -1, seg_type_ = -1;
    uint64_t seg_start_ = 0;
    std::string last_phase_, seg_phase_, ctx_;
};

inline Inbox &inbox() {
    static Inbox b;
    return b;
}

// One message of n field elements.
inline void recv(F *x, size_t n, int type, const std::string &phase) {
    const long long c = inbox().next(type, phase, n);
    if (c >= 0) x[c] += inbox().delta();
    for (size_t i = 0; i < n; ++i) tr().fr(x[i]);
}
inline void recv(F &x, int type, const std::string &phase) { recv(&x, 1, type, phase); }
inline void recv(F &x, F &y, int type, const std::string &phase) {
    F v[2] = {x, y};
    recv(v, 2, type, phase);
    x = v[0]; y = v[1];
}
inline void recv(quadratic_poly &q, int type, const std::string &phase) {
    F v[3] = {q.a, q.b, q.c};
    recv(v, 3, type, phase);
    q.a = v[0]; q.b = v[1]; q.c = v[2];
}
// One message of n group elements.
inline void recv(G1 *P, size_t n, int type, const std::string &phase) {
    const long long c = inbox().next(type, phase, n);
    if (c >= 0) P[c] = P[c] + inbox().generator() * inbox().delta();
    tr().g1s(P, n);
}

inline std::string phase_str(const char *fmt, long long a = 0, long long b = 0) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), fmt, a, b);
    return buf;
}

}  // namespace fs

#endif  // ZKGPT_TRANSCRIPT_HPP
