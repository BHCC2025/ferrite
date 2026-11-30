// C reference for the t-format expert kernel. TEST ONLY: linked into tq-check with the feature `cref`, never into
// an engine build. The functions act_quant, unpack_k, hsum, ks_scales and gemv_s_t are copied unchanged from the
// format bench (xbench.c, the code the format and its quantiser were measured with); only the Q8_K branch of
// act_quant and the mat_t fields the t kernel does not read are left out. tq_ref_expert is run_expert of that bench.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HID 6144
#define INTER 2048
#define RMAX 8

typedef struct { int N, K; const uint8_t *q; const uint8_t *meta; size_t rowbytes; } mat_t;
typedef struct { int K; int8_t *xq[RMAX]; float *dx[RMAX]; int32_t *xs[RMAX]; } act_t;

static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
static const int8_t KS_TAB[16] = {-12, -11, -10, -9, -8, -7, -6, -5, 5, 6, 7, 8, 9, 10, 11, 12};  // t*: sc = KS_TAB[code]
static inline size_t ks_msb(int G, int sbits) { return sbits == 5 ? 12 : 2 + 128 / G; }

static void act_alloc(act_t *A, int K) {
  A->K = K;
  for (int r = 0; r < RMAX; r++) {
    A->xq[r] = aligned_alloc(64, K); A->dx[r] = aligned_alloc(64, ((K / 256) * 4 + 63) & ~63);
    A->xs[r] = aligned_alloc(64, ((K / 32) * 4 + 63) & ~63);
  }
}
static void act_free(act_t *A) { for (int r = 0; r < RMAX; r++) { free(A->xq[r]); free(A->dx[r]); free(A->xs[r]); } }

static void act_quant(act_t *A, const float *x, int R) {  // x: R x K
  int K = A->K;
  for (int r = 0; r < R; r++) {
    const float *v = x + (size_t)r * K;
    for (int s = 0; s < K / 256; s++) {
      float am = 0; for (int j = 0; j < 256; j++) am = fmaxf(am, fabsf(v[s * 256 + j]));
      float d = am / 127.0f, id = d ? 1.0f / d : 0; A->dx[r][s] = d;
      for (int c = 0; c < 8; c++) {
        int sum = 0;
        for (int j = 0; j < 32; j++) { int q = (int)lrintf(v[s * 256 + c * 32 + j] * id); A->xq[r][s * 256 + c * 32 + j] = q; sum += q; }
        A->xs[r][s * 8 + c] = sum;
      }
    }
  }
}

static inline __m256i unpack_k(const uint8_t *qb, int c, int B) {
  const __m256i m4 = _mm256_set1_epi8(15), m2 = _mm256_set1_epi8(3), b2 = _mm256_set1_epi8(4);
  if (B == 4) { __m256i v = _mm256_loadu_si256((const __m256i *)(qb + (c >> 1) * 32));
                return (c & 1) ? _mm256_and_si256(_mm256_srli_epi16(v, 4), m4) : _mm256_and_si256(v, m4); }
  __m256i v = _mm256_loadu_si256((const __m256i *)(qb + (c >> 2) * 32));
  __m256i lo = (c & 3) ? _mm256_and_si256(_mm256_srli_epi16(v, 2 * (c & 3)), m2) : _mm256_and_si256(v, m2);
  if (B == 2) return lo;
  __m256i h = _mm256_loadu_si256((const __m256i *)(qb + 64));
  h = c > 2 ? _mm256_srli_epi16(h, c - 2) : c == 2 ? h : _mm256_slli_epi16(h, 2 - c);
  return _mm256_or_si256(lo, _mm256_and_si256(h, b2));
}

static inline float hsum(__m256 v) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a)); a = _mm_add_ss(a, _mm_movehdup_ps(a)); return _mm_cvtss_f32(a);
}

static inline __attribute__((always_inline)) __m256i ks_scales(const uint8_t *ms, const int G, const int SBITS) {  // 16 x int16; element c of each lane serves chunk c
  const __m128i m4 = _mm_set1_epi8(15), tab = _mm_loadu_si128((const __m128i *)KS_TAB);
  __m128i v = _mm_loadl_epi64((const __m128i *)(ms + 2));
  __m128i lo = _mm_and_si128(v, m4), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
  if (G == 32) { __m128i t = _mm_shuffle_epi8(tab, _mm_unpacklo_epi8(lo, hi)); return _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(t, t)); }
  __m128i nib = _mm_unpacklo_epi64(lo, hi);  // low lane = even groups, high lane = odd groups
  if (SBITS == 4) return _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, nib));
  uint16_t hb; memcpy(&hb, ms + 10, 2);
  __m128i h = _mm_shuffle_epi8(_mm_cvtsi32_si128(hb), _mm_set_epi64x(0x0101010101010101ll, 0));
  const __m128i bit = _mm_set1_epi64x((long long)0x8040201008040201ull);
  h = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h, bit), bit), _mm_set1_epi8(16));
  return _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_or_si128(nib, h), _mm_set1_epi8(16)));
}
static inline __attribute__((always_inline)) void gemv_s_t(const mat_t *M, const act_t *A, float *out, const int B, const int G, const int SBITS, const int R) {
  const int K = M->K, N = M->N, nsb = K / 256, msb = (int)ks_msb(G, SBITS), qsb = B * 32, nsx = G == 8 ? 32 : 16;
  int16_t sxv[RMAX][24 * 32] __attribute__((aligned(32)));
  float dxr[RMAX][24];
  for (int r = 0; r < R; r++) for (int s = 0; s < nsb; s++) {
    dxr[r][s] = A->dx[r][s];
    for (int k = 0; k < nsx; k++) {
      int off, n, sx = 0;
      if (G == 8) { int v = k / 16, e = k % 16, c = (e % 8) / 2 + 4 * v, gi = (e / 8) * 2 + (e & 1); off = (4 * c + gi) * 8; n = 8; }
      else { off = (k < 8 ? 2 * k : 2 * (k - 8) + 1) * 16; n = 16; }   // half-chunk sums: low lane = first halves, high lane = second halves
      const int8_t *xp = A->xq[r] + s * 256 + off;
      for (int j = 0; j < n; j++) sx += xp[j];
      sxv[r][s * nsx + k] = (int16_t)sx;
    }
  }
  for (int i = 0; i < N; i++) {
    const uint8_t *qr = M->q + (size_t)i * M->rowbytes, *mr = M->meta + (size_t)i * nsb * msb;
    _mm_prefetch((const char *)(qr + M->rowbytes), _MM_HINT_T0);
    __m256 acc[RMAX];
    for (int r = 0; r < R; r++) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
      const uint8_t *qb = qr + s * qsb, *ms = mr + s * msb;
      uint16_t hD; memcpy(&hD, ms, 2); float D = h2f(hD);
      __m256i SA, SB8 = _mm256_setzero_si256();
      __m256i ai[RMAX];  // = offset term - sum(q x sc); the sign goes into fnmadd
      if (G == 8) {
        const __m128i m4 = _mm_set1_epi8(15), tab = _mm_loadu_si128((const __m128i *)KS_TAB);
        __m128i v = _mm_loadu_si128((const __m128i *)(ms + 2));
        SA = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(v, m4)));
        SB8 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(v, 4), m4)));
        for (int r = 0; r < R; r++) ai[r] = _mm256_slli_epi32(_mm256_add_epi32(_mm256_madd_epi16(SA, _mm256_load_si256((const __m256i *)(sxv[r] + s * 32))),
                                                                              _mm256_madd_epi16(SB8, _mm256_load_si256((const __m256i *)(sxv[r] + s * 32 + 16)))), B - 1);
      } else {
        SA = ks_scales(ms, G, SBITS);
        for (int r = 0; r < R; r++) ai[r] = _mm256_slli_epi32(_mm256_madd_epi16(SA, _mm256_load_si256((const __m256i *)(sxv[r] + s * 16))), B - 1);
      }
      for (int c = 0; c < 8; c++) {
        __m256i scg;
        if (G == 8) { int cc = c & 3; long long plo = 0x0001000100010001ll * (((4 * cc + 1) << 8) | (4 * cc)), phi = 0x0001000100010001ll * (((4 * cc + 3) << 8) | (4 * cc + 2));
                      scg = _mm256_shuffle_epi8(c < 4 ? SA : SB8, _mm256_set_epi64x(phi, plo, phi, plo)); }
        else scg = _mm256_shuffle_epi8(SA, _mm256_set1_epi16((short)(((2 * c + 1) << 8) | (2 * c))));
        __m256i w = unpack_k(qb, c, B);
        for (int r = 0; r < R; r++)
          ai[r] = _mm256_sub_epi32(ai[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_load_si256((const __m256i *)(A->xq[r] + s * 256 + c * 32))), scg));
      }
      for (int r = 0; r < R; r++) acc[r] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(ai[r]), _mm256_set1_ps(D * dxr[r][s]), acc[r]);
    }
    for (int r = 0; r < R; r++) out[(size_t)r * N + i] = hsum(acc[r]);
  }
}
typedef void (*glfn)(const mat_t *, const act_t *, float *);
#define GS(B, G, S, R) static void gs_##B##_##G##_##S##_##R(const mat_t *M, const act_t *A, float *o) { gemv_s_t(M, A, o, B, G, S, R); }
#define GSR(B, G, S) GS(B, G, S, 1) GS(B, G, S, 2) GS(B, G, S, 3) GS(B, G, S, 4) GS(B, G, S, 5) GS(B, G, S, 6) GS(B, G, S, 7) GS(B, G, S, 8)
#define GSB(G, S) GSR(4, G, S) GSR(3, G, S) GSR(2, G, S)
GSB(8, 4) GSB(16, 4) GSB(32, 4)
#define PICKS(B, G, S, R) (R == 1 ? gs_##B##_##G##_##S##_1 : R == 2 ? gs_##B##_##G##_##S##_2 : R == 3 ? gs_##B##_##G##_##S##_3 : R == 4 ? gs_##B##_##G##_##S##_4 : \
                           R == 5 ? gs_##B##_##G##_##S##_5 : R == 6 ? gs_##B##_##G##_##S##_6 : R == 7 ? gs_##B##_##G##_##S##_7 : gs_##B##_##G##_##S##_8)
#define PICKSB(B, G, S, R) (B == 4 ? PICKS(4, G, S, R) : B == 3 ? PICKS(3, G, S, R) : PICKS(2, G, S, R))
static glfn picks(int B, int G, int R) {
  if (G == 8) return PICKSB(B, 8, 4, R); if (G == 32) return PICKSB(B, 32, 4, R); return PICKSB(B, 16, 4, R);
}

// One expert for R rows. q/meta: gate, up, down parts (the caller keeps 64 readable bytes after each meta part).
// x: R x HID. h_out: R x INTER (silu(gate) * up, before the int8 re-quant). y_out: R x HID.
void tq_ref_expert(const uint8_t *const *q, const uint8_t *const *meta, int B, int G, int R, const float *x, float *h_out, float *y_out) {
  int NN[3] = {INTER, INTER, HID}, KK[3] = {HID, HID, INTER};
  mat_t m[3];
  for (int t = 0; t < 3; t++) { m[t].N = NN[t]; m[t].K = KK[t]; m[t].q = q[t]; m[t].meta = meta[t]; m[t].rowbytes = (size_t)(KK[t] / 256) * B * 32; }
  act_t ax, ah; act_alloc(&ax, HID); act_alloc(&ah, INTER);
  float *g = malloc((size_t)RMAX * INTER * 4), *u = malloc((size_t)RMAX * INTER * 4);
  glfn f = picks(B, G, R);
  act_quant(&ax, x, R);
  f(&m[0], &ax, g);
  f(&m[1], &ax, u);
  for (int j = 0; j < R * INTER; j++) { float a = g[j]; h_out[j] = a / (1 + expf(-a)) * u[j]; }
  act_quant(&ah, h_out, R);
  f(&m[2], &ah, y_out);
  free(g); free(u); act_free(&ax); act_free(&ah);
}
