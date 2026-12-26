/* AES using the ARMv8 Cryptographic Extension.
 *
 * References:
 * - FIPS 197, Advanced Encryption Standard.
 * - Arm Architecture Reference Manual for A-profile, AESE, AESD, AESMC, AESIMC.
 *
 * AESE does AddRoundKey, SubBytes and ShiftRows, in this order, where AES-NI's
 * AESENC adds the round key last. So the first key goes in the first AESE, and
 * the last one in an xor of its own. AESD is the same for the inverse cipher.
 *
 * The round keys are stored as FIPS 197 writes them, in byte order.
 */

#include "arm64_target.h"

static inline int _mc_armv8_rk_size (uint8_t rounds) {
  return (rounds + 1) * 16;
}

/* SubWord. With the same word in the four columns, ShiftRows does nothing. */
static inline uint32_t __sub_word (uint32_t w) {
  uint8x16_t r = vaeseq_u8 (vreinterpretq_u8_u32 (vdupq_n_u32 (w)), vdupq_n_u8 (0));
  return vgetq_lane_u32 (vreinterpretq_u32_u8 (r), 0);
}

/* FIPS 197, 5.2. The words are little-endian: RotWord is a rotation to the
   right, and Rcon is in the low byte. */
static inline void _mc_armv8_derive_e_key (const uint8_t *key, uint8_t *rk0, uint8_t rounds) {
  uint32_t w[4 * 15];
  const int nk = rounds - 6,
            n  = 4 * (rounds + 1);
  uint32_t rcon = 1;

  memcpy (w, key, 4 * nk);

  for (int i = nk; i < n; i++) {
    uint32_t t = w[i - 1];
    if (i % nk == 0) {
      t = __sub_word (t);
      t = ((t >> 8) | (t << 24)) ^ rcon;
      rcon = (rcon << 1) ^ ((rcon >> 7) * 0x11b);
    } else if (nk == 8 && i % nk == 4)
      t = __sub_word (t);
    w[i] = w[i - nk] ^ t;
  }

  memcpy (rk0, w, 4 * n);
}

/* The keys of the equivalent inverse cipher (FIPS 197, 5.3.5). */
static inline void _mc_armv8_derive_d_key (const uint8_t *key, uint8_t *kr, uint8_t rounds, const uint8_t *rk0) {
  uint8x16_t rk[15];

  if (!rk0) {
    _mc_armv8_derive_e_key (key, kr, rounds);
    rk0 = kr;
  }

  for (int i = 0; i <= rounds; i++)
    rk[i] = vld1q_u8 (rk0 + 16 * i);

  vst1q_u8 (kr, rk[rounds]);
  for (int i = 1; i < rounds; i++)
    vst1q_u8 (kr + 16 * i, vaesimcq_u8 (rk[rounds - i]));
  vst1q_u8 (kr + 16 * rounds, rk[0]);
}

#define __each8(f) f (0) f (1) f (2) f (3) f (4) f (5) f (6) f (7)

/* AESE and AESMC, or AESD and AESIMC, on the same register one after the other:
   many CPUs run the pair as one instruction. */
#define __define_blocks(name, aes, mix)                                        \
  static inline void name (const uint8_t *src, uint8_t *dst, const uint8_t *rk0, uint8_t rounds, size_t blocks) { \
    uint8x16_t rk[15];                                                         \
    for (int i = 0; i <= rounds; i++)                                          \
      rk[i] = vld1q_u8 (rk0 + 16 * i);                                         \
                                                                               \
    for (; blocks >= 8; blocks -= 8, src += 128, dst += 128) {                 \
      __each8 (__load)                                                         \
      for (int i = 0; i < rounds - 1; i++) {                                   \
        const uint8x16_t k = rk[i];                                            \
        __each8 (__round_ ## aes)                                              \
      }                                                                        \
      __each8 (__last_ ## aes)                                                 \
      __each8 (__store)                                                        \
    }                                                                          \
                                                                               \
    for (; blocks > 0; blocks --, src += 16, dst += 16) {                      \
      uint8x16_t r = vld1q_u8 (src);                                           \
      for (int i = 0; i < rounds - 1; i++)                                     \
        r = mix (aes (r, rk[i]));                                              \
      r = veorq_u8 (aes (r, rk[rounds - 1]), rk[rounds]);                      \
      vst1q_u8 (dst, r);                                                       \
    }                                                                          \
  }

#define __load(n)            uint8x16_t r ## n = vld1q_u8 (src + 16 * n);
#define __store(n)           vst1q_u8 (dst + 16 * n, r ## n);
#define __round_vaeseq_u8(n) r ## n = vaesmcq_u8 (vaeseq_u8 (r ## n, k));
#define __round_vaesdq_u8(n) r ## n = vaesimcq_u8 (vaesdq_u8 (r ## n, k));
#define __last_vaeseq_u8(n)  r ## n = veorq_u8 (vaeseq_u8 (r ## n, rk[rounds - 1]), rk[rounds]);
#define __last_vaesdq_u8(n)  r ## n = veorq_u8 (vaesdq_u8 (r ## n, rk[rounds - 1]), rk[rounds]);

__define_blocks (_mc_armv8_enc_blocks, vaeseq_u8, vaesmcq_u8)
__define_blocks (_mc_armv8_dec_blocks, vaesdq_u8, vaesimcq_u8)

/* Counter mode in one pass: the counters, their encryption and the xor stay in
   registers. As in GCM, only the last 32 bits of the counter change, big-endian
   and modulo 2^32: c has them in the CPU's order. */
#define __counter(n) uint8x16_t r ## n = vrev32q_u8 (vreinterpretq_u8_u32 (c)); c = vaddq_u32 (c, one);
#define __xor(n)     vst1q_u8 (dst + 16 * n, veorq_u8 (r ## n, vld1q_u8 (src + 16 * n)));

static inline void _mc_armv8_ctr32_blocks (const uint8_t ctr[16], const uint8_t *src, uint8_t *dst, const uint8_t *rk0, uint8_t rounds, size_t blocks) {
  const uint32x4_t one = vsetq_lane_u32 (1, vdupq_n_u32 (0), 3);
  uint32x4_t c = vreinterpretq_u32_u8 (vrev32q_u8 (vld1q_u8 (ctr)));
  uint8x16_t rk[15];

  for (int i = 0; i <= rounds; i++)
    rk[i] = vld1q_u8 (rk0 + 16 * i);

  for (; blocks >= 8; blocks -= 8, src += 128, dst += 128) {
    __each8 (__counter)
    for (int i = 0; i < rounds - 1; i++) {
      const uint8x16_t k = rk[i];
      __each8 (__round_vaeseq_u8)
    }
    __each8 (__last_vaeseq_u8)
    __each8 (__xor)
  }

  for (; blocks > 0; blocks --, src += 16, dst += 16) {
    __counter (0)
    for (int i = 0; i < rounds - 1; i++) {
      const uint8x16_t k = rk[i];
      __round_vaeseq_u8 (0)
    }
    __last_vaeseq_u8 (0)
    __xor (0)
  }
}

#include "arm64_target_end.h"
