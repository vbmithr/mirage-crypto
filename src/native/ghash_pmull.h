/* GHASH using the ARMv8 PMULL instructions.
 *
 * The method is the one of ghash_pclmul.c, with its references: products of
 * byte-reversed operands, eight blocks for one reduction, and a reduction by
 * the reflected polynomial.
 */

#include "arm64_target.h"

#define __keys 8

static inline uint64x2_t __pmull_lo (uint64x2_t a, uint64x2_t b) {
  return vreinterpretq_u64_p128 (
    vmull_p64 ((poly64_t) vgetq_lane_u64 (a, 0), (poly64_t) vgetq_lane_u64 (b, 0)));
}

static inline uint64x2_t __pmull_hi (uint64x2_t a, uint64x2_t b) {
  return vreinterpretq_u64_p128 (
    vmull_high_p64 (vreinterpretq_p64_u64 (a), vreinterpretq_p64_u64 (b)));
}

static inline uint64x2_t __swap_u64 (uint64x2_t x) {
  return vextq_u64 (x, x, 1);
}

static inline uint64x2_t __load_xform (const uint8_t *p) {
  return __swap_u64 (vreinterpretq_u64_u8 (vrev64q_u8 (vld1q_u8 (p))));
}

static inline void __store_xform (uint8_t *p, uint64x2_t x) {
  vst1q_u8 (p, vrev64q_u8 (vreinterpretq_u8_u64 (__swap_u64 (x))));
}

/* A product of 256 bits, not reduced: lo + mid * 2^64 + hi * 2^128. */
struct __product { uint64x2_t lo, mid, hi; };

static inline void __mul_add (struct __product *p, uint64x2_t a, uint64x2_t b) {
  const uint64x2_t s = __swap_u64 (b);
  p->lo  = veorq_u64 (p->lo, __pmull_lo (a, b));
  p->hi  = veorq_u64 (p->hi, __pmull_hi (a, b));
  p->mid = veorq_u64 (p->mid, veorq_u64 (__pmull_lo (a, s), __pmull_hi (a, s)));
}

static inline uint64x2_t __reduce (struct __product p) {
  const uint64x2_t zero = vdupq_n_u64 (0),
                   poly = vsetq_lane_u64 (0xc200000000000000, zero, 0);
  uint64x2_t w0 = veorq_u64 (p.lo, vextq_u64 (zero, p.mid, 1)),
             w1 = veorq_u64 (p.hi, vextq_u64 (p.mid, zero, 1));

  /* w1:w0 << 1. Each half takes the top bit of the half below it. */
  const uint64x2_t c0 = vshrq_n_u64 (w0, 63),
                   c1 = vshrq_n_u64 (w1, 63);
  w1 = vorrq_u64 (vshlq_n_u64 (w1, 1), vextq_u64 (c0, c1, 1));
  w0 = vorrq_u64 (vshlq_n_u64 (w0, 1), vextq_u64 (zero, c0, 1));

  w0 = veorq_u64 (__swap_u64 (w0), __pmull_lo (w0, poly));
  w0 = veorq_u64 (__swap_u64 (w0), __pmull_lo (w0, poly));

  return veorq_u64 (w1, w0);
}

static inline struct __product __zero_product (void) {
  const uint64x2_t zero = vdupq_n_u64 (0);
  const struct __product p = { zero, zero, zero };
  return p;
}

static inline uint64x2_t __gfmul (uint64x2_t a, uint64x2_t b) {
  struct __product p = __zero_product ();
  __mul_add (&p, a, b);
  return __reduce (p);
}

/* m[i] = key^(i+1) */
static inline void __derive (const uint8_t key[16], uint8_t *m) {
  const uint64x2_t k = __load_xform (key);
  uint64x2_t acc = k;
  for (int i = 0; i < __keys; i ++) {
    vst1q_u8 (m + 16 * i, vreinterpretq_u8_u64 (acc));
    acc = __gfmul (acc, k);
  }
}

static inline void __ghash (const uint8_t *m, uint8_t hash[16], const uint8_t *src, size_t n) {
  uint64x2_t k[__keys], acc = __load_xform (hash);

  for (int i = 0; i < __keys; i ++)
    k[i] = vreinterpretq_u64_u8 (vld1q_u8 (m + 16 * i));

  for (; n >= 128; src += 128, n -= 128) {
    struct __product p = __zero_product ();
    __mul_add (&p, k[7], veorq_u64 (acc, __load_xform (src)));
    __mul_add (&p, k[6], __load_xform (src + 16));
    __mul_add (&p, k[5], __load_xform (src + 32));
    __mul_add (&p, k[4], __load_xform (src + 48));
    __mul_add (&p, k[3], __load_xform (src + 64));
    __mul_add (&p, k[2], __load_xform (src + 80));
    __mul_add (&p, k[1], __load_xform (src + 96));
    __mul_add (&p, k[0], __load_xform (src + 112));
    acc = __reduce (p);
  }

  for (; n >= 16; src += 16, n -= 16)
    acc = __gfmul (k[0], veorq_u64 (acc, __load_xform (src)));

  if (n > 0) {
    uint8_t buf[16] = { 0 };
    memcpy (buf, src, n);
    acc = __gfmul (k[0], veorq_u64 (acc, __load_xform (buf)));
  }

  __store_xform (hash, acc);
}

#include "arm64_target_end.h"
