// RSA / MPI accelerator study.
//   RSA_CHAR                      primitive characterisation: multiply latency grid (hw vs sw), pack/unpack costs, call jitter
//   RSA_LAYERS <model> <ab> <wb>  every conv/fc layer of <model>, executed three ways on the SAME synthetic data:
//                                 CPU naive, CPU optimised, and RSA-packed (Kronecker/polynomial packing, one big-integer multiply
//                                 per tile). ab = activation bits (unsigned), wb = weight bits (signed). Bit-exact check vs CPU.
//   RSA_OVERLAP                   dual-core: MPI multiplies on one core while the CPU kernel runs on the other.
//   RSA_OPT <mask>                switches for the end-to-end kernel (K_RSA): direct limb I/O, pre-built weight operands, no bias add (see R_* below)
//
// Packing scheme (see README "RSA packing"): channel plane flattened row-major (padded), kernel taps become a 1-D polynomial
// with zero gaps (span Kspan). x operand = sum_c x_c(X) X^(c*Lt); w operand = sum_o sum_c w_oc(X) X^(o*xlen + (Cg-1-c)*Lt) with taps
// reversed, so the product coefficient at o*xlen + (Cg-1)*Lt + Kspan-1 + n is the full Cg-channel, kh*kw-tap dot product for output
// position n of output channel o. Signed weights are packed as a signed big integer; a constant bias (2^(s-1) per slot) is added to the
// product so every slot is a non-negative digit and no borrow tracking is needed.
#include "rsa_bench.h"
#include "kws_engine.h"
#include "mbedtls/bignum.h"
#include "mpi_hw.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <math.h>
#include <type_traits>

static inline uint32_t cyc() { return ESP.getCycleCount(); }
static double MHZ = 240;
static uint32_t rs = 0x1234567;
static inline uint32_t rnd() { rs = rs * 1664525u + 1013904223u; return rs >> 8; }

// ------------------------------------------------------------------------------------------------------------------------------
// primitive characterisation
static void sw_mul(const uint32_t* a, int wa, const uint32_t* b, int wb, uint32_t* out) {
  memset(out, 0, (wa + wb) * 4);
  for (int i = 0; i < wa; i++) {
    uint64_t carry = 0;
    for (int j = 0; j < wb; j++) { uint64_t t = (uint64_t)a[i] * b[j] + out[i + j] + carry; out[i + j] = (uint32_t)t; carry = t >> 32; }
    out[i + wb] = (uint32_t)carry;
  }
}
static const int GRID[] = {64, 128, 256, 384, 512, 768, 1024, 1536, 2048};
static const int NGRID = sizeof(GRID) / sizeof(GRID[0]);
static double g_tmul[NGRID];                       // measured hw multiply latency (us) for GRID x GRID bits

static double time_mul(int bitsA, int bitsB, int reps, double* sw_us, bool* ok) {
  const int wa = bitsA / 32, wb = bitsB / 32;
  static uint32_t a[64], b[64], ref[128], hw[128];
  for (int i = 0; i < wa; i++) a[i] = rnd() ^ (rnd() << 8);
  for (int i = 0; i < wb; i++) b[i] = rnd() ^ (rnd() << 8);
  a[wa - 1] |= 0x80000000u; b[wb - 1] |= 0x80000000u;
  mbedtls_mpi A, B, Z; mbedtls_mpi_init(&A); mbedtls_mpi_init(&B); mbedtls_mpi_init(&Z);
  mbedtls_mpi_read_binary_le(&A, (uint8_t*)a, wa * 4); mbedtls_mpi_read_binary_le(&B, (uint8_t*)b, wb * 4);
  int rc = mbedtls_mpi_mul_mpi(&Z, &A, &B);
  uint32_t t0 = cyc(); for (int r = 0; r < reps; r++) rc |= mbedtls_mpi_mul_mpi(&Z, &A, &B);
  double us = (cyc() - t0) / MHZ / reps;
  if (sw_us) {
    int sr = bitsA * bitsB > 1024 * 1024 ? 3 : 10;
    t0 = cyc(); for (int r = 0; r < sr; r++) sw_mul(a, wa, b, wb, ref); *sw_us = (cyc() - t0) / MHZ / sr;
    memset(hw, 0, sizeof hw); rc |= mbedtls_mpi_write_binary_le(&Z, (uint8_t*)hw, (wa + wb) * 4);
    if (ok) *ok = rc == 0 && !memcmp(ref, hw, (wa + wb) * 4);
  }
  mbedtls_mpi_free(&A); mbedtls_mpi_free(&B); mbedtls_mpi_free(&Z);
  return us;
}
static void measure_grid() { for (int i = 0; i < NGRID; i++) g_tmul[i] = time_mul(GRID[i], GRID[i], 30, nullptr, nullptr); }
// same table for the direct driver (operand load + multiply + product read-out; the planner then costs packings with what a multiply really takes)
static void measure_grid_hw() {
  static uint32_t a[64], b[64], z[130];
  for (int i = 0; i < NGRID; i++) {
    const int w = GRID[i] / 32, hw = (int)mpihw::hw_words(w);
    for (int k = 0; k < w; k++) { a[k] = rnd() ^ (rnd() << 8); b[k] = rnd() ^ (rnd() << 8); }
    if (!mpihw::acquire()) { g_tmul[i] = 1e9; mpihw::release(); continue; }
    mpihw::load(a, w, b, w, hw); mpihw::start(hw); mpihw::wait(); mpihw::read_z_fast(z, 2 * w);
    uint32_t t0 = cyc();
    for (int r = 0; r < 30; r++) { mpihw::load(a, w, b, w, hw); mpihw::start(hw); mpihw::wait(); mpihw::read_z_fast(z, 2 * w); }
    g_tmul[i] = (cyc() - t0) / MHZ / 30; mpihw::release();
  }
}
static double tmul_at(double bits) {              // linear interpolation of the measured grid
  if (bits <= GRID[0]) return g_tmul[0];
  for (int i = 1; i < NGRID; i++) if (bits <= GRID[i]) { double f = (bits - GRID[i - 1]) / (GRID[i] - GRID[i - 1]); return g_tmul[i - 1] + f * (g_tmul[i] - g_tmul[i - 1]); }
  return g_tmul[NGRID - 1];
}

static void rsa_char() {
  measure_grid();
  Serial.println("# multiply latency grid: bitsA bitsB hw_us sw_us speedup match");
  const int pairs[][2] = {{64, 64}, {128, 128}, {256, 256}, {384, 384}, {512, 512}, {768, 768}, {1024, 1024}, {1536, 1536}, {2048, 2048},
                          {256, 2048}, {512, 2048}, {1024, 2048}, {2048, 256}, {128, 1024}, {1024, 128}};
  for (auto& p : pairs) {
    double sw; bool ok; double hw = time_mul(p[0], p[1], 30, &sw, &ok);
    Serial.printf("M %d %d %.2f %.2f %.2f %d\n", p[0], p[1], hw, sw, sw / hw, ok);
  }
  // jitter of one size
  {
    static uint32_t a[64], b[64]; for (int i = 0; i < 64; i++) { a[i] = rnd() ^ (rnd() << 8); b[i] = rnd() ^ (rnd() << 8); }
    mbedtls_mpi A, B, Z; mbedtls_mpi_init(&A); mbedtls_mpi_init(&B); mbedtls_mpi_init(&Z);
    mbedtls_mpi_read_binary_le(&A, (uint8_t*)a, 256); mbedtls_mpi_read_binary_le(&B, (uint8_t*)b, 256);
    uint32_t mn = 0xffffffff, mx = 0; double sum = 0; const int N = 1000;
    mbedtls_mpi_mul_mpi(&Z, &A, &B);
    for (int i = 0; i < N; i++) { uint32_t t0 = cyc(); mbedtls_mpi_mul_mpi(&Z, &A, &B); uint32_t d = cyc() - t0; sum += d; mn = min(mn, d); mx = max(mx, d); }
    Serial.printf("J 2048x2048 calls=%d min_us=%.2f avg_us=%.2f max_us=%.2f\n", N, mn / MHZ, sum / N / MHZ, mx / MHZ);
    mbedtls_mpi_free(&A); mbedtls_mpi_free(&B); mbedtls_mpi_free(&Z);
  }
  // pack / unpack primitive costs (bytes <-> big integer, slot widening, bias add)
  {
    static uint8_t src[512], buf[1024]; for (int i = 0; i < 512; i++) src[i] = rnd();
    mbedtls_mpi X; mbedtls_mpi_init(&X);
    for (int sb = 1; sb <= 4; sb++) {
      const int n = 256 / sb; const int reps = 200;
      uint32_t t0 = cyc();
      for (int r = 0; r < reps; r++) { memset(buf, 0, n * sb); for (int i = 0; i < n; i++) buf[i * sb] = src[i]; }
      double widen = (cyc() - t0) / MHZ / reps;
      t0 = cyc(); for (int r = 0; r < reps; r++) mbedtls_mpi_read_binary_le(&X, buf, n * sb); double rd = (cyc() - t0) / MHZ / reps;
      t0 = cyc(); for (int r = 0; r < reps; r++) mbedtls_mpi_write_binary_le(&X, buf, n * sb); double wr = (cyc() - t0) / MHZ / reps;
      volatile int32_t sink = 0; int32_t acc[256];
      t0 = cyc();
      for (int r = 0; r < reps; r++) for (int i = 0; i < n; i++) { uint32_t u = 0; for (int j = 0; j < sb; j++) u |= (uint32_t)buf[i * sb + j] << (8 * j); acc[i] += (int32_t)u - (1 << (8 * sb - 1)); }
      double unp = (cyc() - t0) / MHZ / reps; sink = acc[3];
      Serial.printf("P slot_bytes=%d slots=%d widen_us=%.2f read_binary_us=%.2f write_binary_us=%.2f extract_acc_us=%.2f  widen_ns/slot=%.1f extract_ns/slot=%.1f\n",
                    sb, n, widen, rd, wr, unp, 1000 * widen / n, 1000 * unp / n);
    }
    mbedtls_mpi B, Z; mbedtls_mpi_init(&B); mbedtls_mpi_init(&Z); mbedtls_mpi_read_binary_le(&X, src, 256); mbedtls_mpi_read_binary_le(&B, src + 100, 256);
    uint32_t t0 = cyc(); for (int r = 0; r < 200; r++) mbedtls_mpi_add_mpi(&Z, &X, &B); Serial.printf("P bias_add_2048bit_us=%.2f\n", (cyc() - t0) / MHZ / 200);
    mbedtls_mpi_free(&X); mbedtls_mpi_free(&B); mbedtls_mpi_free(&Z);
  }
}

// ------------------------------------------------------------------------------------------------------------------------------
// packed layer executor
struct Geo {
  bool dw, fc; int cin, cout, kh, kw, sh, sw, ph, pw, IH, IW, OH, OW, PHp, PWp, Kspan, Nflat, taps;
};
struct Cfg { int sb, Cg, Lt, No, Tn; double est; long nmul; bool ok; };

static Geo make_geo(const OpRec& o) {
  Geo g; g.dw = o.flags & 1; g.fc = o.type == OP_FC;
  if (g.fc) { g.cin = o.cin; g.cout = o.cout; g.kh = g.kw = g.sh = g.sw = 1; g.ph = g.pw = 0; g.IH = g.IW = g.OH = g.OW = 1; }
  else { g.cin = o.cin; g.cout = o.cout; g.kh = o.kh; g.kw = o.kw; g.sh = o.sh; g.sw = o.sw; g.ph = o.ph; g.pw = o.pw; g.IH = o.ih; g.IW = o.iw; g.OH = o.oh; g.OW = o.ow; }
  g.PHp = g.IH + 2 * g.ph; g.PWp = g.IW + 2 * g.pw; g.Kspan = (g.kh - 1) * g.PWp + g.kw; g.taps = g.kh * g.kw;
  g.Nflat = g.PHp * g.PWp - g.Kspan + 1; return g;
}

static double c_pack_us = 0.045, c_unp_us = 0.060;      // per slot, refined by the caller from measured numbers

// amax / wmax: largest |activation| / |weight| the layer can see
static Cfg plan_bounds(const Geo& g, double amax, double wmax) {
  Cfg best; best.ok = false; best.est = 1e30;
  const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout;
  static uint8_t nz[1024]; static int16_t cnt[1024];
  for (int sb = 1; sb <= 4; sb++) {
    const int NMAX = 256 / sb; const double half = (double)(1u << (8 * sb - 1));
    if (g.Kspan > NMAX) continue;
    for (int Cg = 1; Cg <= min(cin_g, NMAX); Cg++) {
      for (int Lt = g.Kspan; Cg * Lt <= NMAX; Lt++) {
        const int xlen = Cg * Lt, w1 = (Cg - 1) * Lt + g.Kspan; if (w1 > NMAX) break;
        int No = g.dw ? 1 : (NMAX - w1) / xlen + 1; No = min(No, cout_n);
        const int wlen = (No - 1) * xlen + w1, Tn = Lt - g.Kspan + 1;
        // exact worst-case slot magnitude: max number of non-zero w slots under any xlen-wide window of the product
        memset(nz, 0, wlen);
        for (int o = 0; o < No; o++) for (int c = 0; c < Cg; c++) for (int ky = 0; ky < g.kh; ky++) for (int kx = 0; kx < g.kw; kx++)
          nz[o * xlen + (Cg - 1 - c) * Lt + (g.Kspan - 1 - (ky * g.PWp + kx))] = 1;
        int run = 0, mxc = 0;
        for (int j = 0; j < wlen + xlen; j++) { if (j < wlen) run += nz[j]; if (j - xlen >= 0 && j - xlen < wlen) run -= nz[j - xlen]; mxc = max(mxc, run); }
        if ((double)mxc * amax * wmax >= half) continue;
        if ((long)cout_n * Tn * 4 > 48 * 1024) continue;
        const long ntile = (g.Nflat + Tn - 1) / Tn, ncg = (cin_g + Cg - 1) / Cg, nog = (cout_n + No - 1) / No;
        const long nmul = ntile * ncg * nog * (g.dw ? g.cin : 1);
        const double tm = tmul_at(max(xlen, wlen) * sb * 8.0);
        const double est = nmul * (tm + 3.0 + No * Tn * c_unp_us) + ntile * ncg * (g.dw ? g.cin : 1) * xlen * c_pack_us;
        if (est < best.est) { best.est = est; best.sb = sb; best.Cg = Cg; best.Lt = Lt; best.No = No; best.Tn = Tn; best.nmul = nmul; best.ok = true; }
      }
    }
  }
  return best;
}
static Cfg plan(const Geo& g, int ab, int wb) { return plan_bounds(g, (1 << ab) - 1, (1 << (wb - 1)) - 1); }

// Optimisation switches (RSA_OPT <mask> for the end-to-end kernel; RSA_LAYERS takes the same mask as its last argument).
// All off = public mbedtls API I/O, weight operands rebuilt for every multiply, a bias constant added to the whole product.
//   R_FASTIO   pack operands straight into the big-integer limbs and read the product straight out of them (no read/write_binary, no sub_mpi)
//   R_PREPACK  weight operands built once before inference (RAM-budgeted; layers that do not fit keep rebuilding them)
//   R_NOBIAS   unpack the signed product slots with a borrow chain instead of adding a 2048-bit bias constant first
//   R_DIRECT   drive the multiplier through its registers (mpi_hw.h): operands go straight into the accelerator's memory blocks, the product is read
//              straight out, no mbedtls call (and none of its per-call lock / clock / power-down work). Implies limb-built operands and the borrow-chain unpack.
//   R_PIPE     (with R_DIRECT) overlap: while the accelerator multiplies job j, the CPU unpacks job j-1 and builds the operands of job j+1
enum { R_FASTIO = 1, R_PREPACK = 2, R_NOBIAS = 4, R_DIRECT = 8, R_PIPE = 16 };
static int g_ropt = 0;

struct Timers { uint64_t xpack = 0, mul = 0, unpack = 0, epi = 0, wbuild = 0; long nmul = 0; };

// Big integer sum_i sv[i] * 2^(8*sb*i) written straight into X's limbs: carry-propagating two's complement bytes, negated in place when the
// total is negative. Replaces two read_binary calls and a sub_mpi.
template <int SB, class V>
static bool slots_to_bytes(uint8_t* p, const int32_t* sv, int len) {
  V c = 0;
  for (int i = 0; i < len; i++) {
    const V v = (V)sv[i] + c;
    for (int j = 0; j < SB; j++) p[i * SB + j] = (uint8_t)(v >> (8 * j));
    c = v >> (8 * SB);
  }
  return c < 0;
}
static int mpi_from_slots(mbedtls_mpi* X, const int32_t* sv, int len, int sb) {
  const int nb = len * sb, nl = (nb + 3) / 4 + 1;
  int rc = mbedtls_mpi_grow(X, nl); if (rc) return rc;
  uint8_t* p = (uint8_t*)X->p; bool neg;
  switch (sb) {
    case 1: neg = slots_to_bytes<1, int32_t>(p, sv, len); break;
    case 2: neg = slots_to_bytes<2, int32_t>(p, sv, len); break;
    case 3: neg = slots_to_bytes<3, int32_t>(p, sv, len); break;
    default: neg = slots_to_bytes<4, int64_t>(p, sv, len); break;
  }
  if (neg) { int cr = 1; for (int i = 0; i < nb; i++) { const int t = (uint8_t)~p[i] + cr; p[i] = (uint8_t)t; cr = t >> 8; } }
  memset(p + nb, 0, nl * 4 - nb); X->n = nl; X->s = neg ? -1 : 1;
  return 0;
}

// Slots [pos, pos+cnt) of the signed-digit expansion (digits in [-2^(8sb-1), 2^(8sb-1))) of the magnitude bytes z, added into a[] (negated when
// the product is negative). `from` is the first slot not yet seen and c the borrow into it; returns the borrow into slot pos+cnt.
template <int SB>
static int sd_run(const uint8_t* z, int from, int pos, int cnt, int32_t* a, int sgn, int c) {
  typedef typename std::conditional<SB == 4, int64_t, int32_t>::type V;
  const V half = (V)1 << (8 * SB - 1), B = (V)1 << (8 * SB);
  auto rd = [&](int i) -> V {
    const uint8_t* q = z + (size_t)i * SB; V u = q[0];
    if (SB > 1) u |= (V)q[1] << 8;
    if (SB > 2) u |= (V)q[2] << 16;
    if (SB > 3) u |= (V)q[3] << 24;
    return u;
  };
  for (int i = from; i < pos; i++) c = (rd(i) + c) >= half;
  for (int i = 0; i < cnt; i++) {
    const V u = rd(pos + i) + c; V v;
    if (u >= half) { v = u - B; c = 1; } else { v = u; c = 0; }
    a[i] += (int32_t)(sgn > 0 ? v : -v);
  }
  return c;
}

// Weight operand scratch + builder (the operand is static: with R_PREPACK it is built before inference and not charged).
struct WScratch {
  uint8_t* wp = nullptr; uint8_t* wn = nullptr; int32_t* ws = nullptr; mbedtls_mpi Wp, Wn;
  WScratch() { mbedtls_mpi_init(&Wp); mbedtls_mpi_init(&Wn); }
};
static bool wscratch_alloc(WScratch& s, int wlenmax, int sb) {
  s.wp = (uint8_t*)malloc(wlenmax * sb + 8); s.wn = (uint8_t*)malloc(wlenmax * sb + 8); s.ws = (int32_t*)malloc(sizeof(int32_t) * wlenmax + 8);
  return s.wp && s.wn && s.ws;
}
static void wscratch_free(WScratch& s) { mbedtls_mpi_free(&s.Wp); mbedtls_mpi_free(&s.Wn); free(s.wp); free(s.wn); free(s.ws); s.wp = s.wn = nullptr; s.ws = nullptr; }
static int build_w(const Geo& g, const Cfg& c, const Params& P, int ch_base, int cg0, int cgn, int o0, int non, bool fast, WScratch& S, mbedtls_mpi* W) {
  const int sb = c.sb, Cg = c.Cg, Lt = c.Lt, xlen = Cg * Lt, w1 = (Cg - 1) * Lt + g.Kspan, wlen = (non - 1) * xlen + w1;
  if (fast) memset(S.ws, 0, sizeof(int32_t) * wlen); else { memset(S.wp, 0, wlen * sb); memset(S.wn, 0, wlen * sb); }
  for (int ol = 0; ol < non; ol++) for (int cc = 0; cc < cgn; cc++) for (int ky = 0; ky < g.kh; ky++) for (int kx = 0; kx < g.kw; kx++) {
    int wv;
    if (g.dw) wv = P.W[(ky * g.kw + kx) * g.cin + ch_base];
    else if (g.fc) wv = P.W[(size_t)(o0 + ol) * g.cin + cg0 + cc];
    else wv = P.W[(((size_t)(o0 + ol) * g.kh + ky) * g.kw + kx) * g.cin + cg0 + cc];
    const int slot = ol * xlen + (Cg - 1 - cc) * Lt + (g.Kspan - 1 - (ky * g.PWp + kx));
    if (fast) S.ws[slot] = wv; else if (wv > 0) S.wp[slot * sb] = wv; else if (wv < 0) S.wn[slot * sb] = -wv;
  }
  if (fast) return mpi_from_slots(W, S.ws, wlen, sb);
  int rc = mbedtls_mpi_read_binary_le(&S.Wp, S.wp, wlen * sb); rc |= mbedtls_mpi_read_binary_le(&S.Wn, S.wn, wlen * sb); rc |= mbedtls_mpi_sub_mpi(W, &S.Wp, &S.Wn);
  return rc;
}

// Pre-built weight operands of one layer, indexed ((channel-loop * ncg + cin group) * nog + output group).
struct WCache {
  mbedtls_mpi* W = nullptr; int n = 0, ncg = 0, nog = 0; size_t bytes = 0;
  void release() { if (W) { for (int i = 0; i < n; i++) mbedtls_mpi_free(&W[i]); free(W); } W = nullptr; n = 0; bytes = 0; }
};

static inline int nz_words(const uint32_t* p, int n) { while (n > 1 && p[n - 1] == 0) n--; return n; }

// Direct-driver executor: same packing, planner configuration and results as run_packed, but every multiply goes through mpihw. Jobs are the
// (channel, tile, input-channel group, output group) steps in the same order as run_packed; with pipe the CPU work of neighbouring jobs runs while
// the accelerator is busy (Timers.mul is then only the time the CPU spends loading, waiting for and reading the unit).
static int run_packed_hw(const Geo& g, const Cfg& c, const OpRec& o, const Params& P, const uint8_t* in, uint8_t* out, Timers& T, const WCache* wc, bool pipe) {
  const int sb = c.sb, Cg = c.Cg, Lt = c.Lt, No = c.No, Tn = c.Tn, Lp = g.PHp * g.PWp;
  const int xlen = Cg * Lt, w1 = (Cg - 1) * Lt + g.Kspan, wlenmax = (No - 1) * xlen + w1, prodmax = xlen + wlenmax;
  const int xl = (xlen * sb + 3) / 4 + 1, zw = (prodmax * sb + 3) / 4 + 1;
  const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout;
  const bool sx = o.in_signed, pooled = o.pool_h * o.pool_w > 1;
  const int PH = pooled ? g.OH / o.pool_h : 0, PW = pooled ? g.OW / o.pool_w : 0, npool = o.pool_h * o.pool_w;
  const int ncg = (cin_g + Cg - 1) / Cg, nog = (cout_n + No - 1) / No;
  const long ntile = (g.Nflat + Tn - 1) / Tn; const int nchan_loop = g.dw ? g.cin : 1;
  const int lo = o.out_signed ? -127 : 0, hi = o.out_signed ? 127 : 255;
  int32_t* xs = sx ? (int32_t*)malloc(sizeof(int32_t) * xlen + 8) : nullptr;
  int32_t* acc = (int32_t*)malloc(sizeof(int32_t) * cout_n * Tn);
  uint16_t* psum = pooled ? (uint16_t*)calloc((size_t)PH * PW * g.cout, 2) : nullptr;
  uint32_t* zbuf[2] = {(uint32_t*)malloc(4 * (zw + 2)), (uint32_t*)malloc(4 * (zw + 2))};
  WScratch S; const bool need_w = !wc || !wc->W; const bool sok = need_w ? wscratch_alloc(S, wlenmax, sb) : true;
  if ((sx && !xs) || !acc || (pooled && !psum) || !zbuf[0] || !zbuf[1] || !sok) {
    free(xs); free(acc); free(psum); free(zbuf[0]); free(zbuf[1]); if (need_w) wscratch_free(S); return -2; }
  mbedtls_mpi X, W; mbedtls_mpi_init(&X); mbedtls_mpi_init(&W);
  int rc = 0;
  if (!mpihw::acquire()) { rc = -3; }

  struct Job { int cl; long t; int cg0, o0; };
  auto next_job = [&](Job& j) -> bool {                              // advance in run_packed's loop order; false when the layer is done
    j.o0 += No;
    if (j.o0 >= cout_n) { j.o0 = 0; j.cg0 += Cg; if (j.cg0 >= cin_g) { j.cg0 = 0; if (++j.t >= ntile) { j.t = 0; j.cl++; } } }
    return j.cl < nchan_loop;
  };
  auto first_of_tile = [&](const Job& j) { return j.cg0 == 0 && j.o0 == 0; };
  auto last_of_tile = [&](const Job& j) { return j.cg0 + Cg >= cin_g && j.o0 + No >= cout_n; };
  const mbedtls_mpi* Wop = nullptr;
  auto prepare = [&](const Job& j) {                                 // operands of job j into host buffers (X when a new input group starts, W unless pre-built)
    const int ch_base = g.dw ? j.cl : 0, n0 = j.t * Tn, cgn = min(Cg, cin_g - j.cg0);
    if (j.o0 == 0) {
      uint32_t t0 = cyc(); uint8_t* xd = nullptr;
      if (!sx) { rc |= mbedtls_mpi_grow(&X, xl); xd = (uint8_t*)X.p; memset(xd, 0, xl * 4); } else memset(xs, 0, sizeof(int32_t) * xlen);
      for (int cc = 0; cc < cgn; cc++) {
        const int ch = ch_base + j.cg0 + cc; uint8_t* dst = sx ? nullptr : xd + (size_t)cc * Lt * sb; int32_t* dsts = sx ? xs + (size_t)cc * Lt : nullptr;
        int py = n0 / g.PWp, px = n0 % g.PWp; const int imax = min(Lt, Lp - n0);
        for (int i = 0; i < imax; i++) {
          if (py >= g.ph && py < g.ph + g.IH && px >= g.pw && px < g.pw + g.IW) {
            const uint8_t v = in[((py - g.ph) * g.IW + (px - g.pw)) * g.cin + ch];
            if (sx) dsts[i] = (int8_t)v; else dst[i * sb] = v;
          }
          if (++px == g.PWp) { px = 0; py++; }
        }
      }
      if (sx) rc |= mpi_from_slots(&X, xs, xlen, sb); else { X.n = xl; X.s = 1; }
      T.xpack += cyc() - t0;
    }
    uint32_t t0 = cyc();
    if (!need_w) Wop = &wc->W[((size_t)j.cl * ncg + j.cg0 / Cg) * nog + j.o0 / No];
    else { rc |= build_w(g, c, P, ch_base, j.cg0, cgn, j.o0, min(No, cout_n - j.o0), true, S, &W); Wop = &W; }
    T.wbuild += cyc() - t0;
  };
  auto unpack = [&](const Job& j, const uint32_t* z, int sgn) {
    uint32_t t0 = cyc(); const int n0 = j.t * Tn, cnt = min(Tn, g.Nflat - n0), non = min(No, cout_n - j.o0);
    if (first_of_tile(j)) memset(acc, 0, sizeof(int32_t) * cout_n * Tn);
    const uint8_t* zsrc = (const uint8_t*)z; int from = 0, carry = 0;
    for (int ol = 0; ol < non; ol++) {
      const int pos = ol * xlen + (Cg - 1) * Lt + g.Kspan - 1; int32_t* a = acc + (size_t)(j.o0 + ol) * Tn;
      switch (sb) {
        case 1: carry = sd_run<1>(zsrc, from, pos, cnt, a, sgn, carry); break;
        case 2: carry = sd_run<2>(zsrc, from, pos, cnt, a, sgn, carry); break;
        case 3: carry = sd_run<3>(zsrc, from, pos, cnt, a, sgn, carry); break;
        default: carry = sd_run<4>(zsrc, from, pos, cnt, a, sgn, carry); break;
      }
      from = pos + cnt;
    }
    T.unpack += cyc() - t0;
  };
  auto epilogue = [&](const Job& j) {                                // requant / pool the finished tile
    uint32_t t0 = cyc(); const int ch_base = g.dw ? j.cl : 0, n0 = j.t * Tn, cnt = min(Tn, g.Nflat - n0);
    for (int i = 0; i < cnt; i++) {
      const int n = n0 + i, oy = n / g.PWp, ox = n % g.PWp;
      if (oy > g.PHp - g.kh || ox > g.PWp - g.kw || (oy % g.sh) || (ox % g.sw)) continue;
      const int yo = oy / g.sh, xo = ox / g.sw; if (yo >= g.OH || xo >= g.OW) continue;
      if (pooled) {
        const int py = yo / o.pool_h, px = xo / o.pool_w; if (py >= PH || px >= PW) continue;
        uint16_t* s = psum + (size_t)(py * PW + px) * g.cout;
        if (g.dw) s[ch_base] += kws_rq(acc[i] + P.B[ch_base], P.M[ch_base], P.SH[ch_base], o.relu, 0, 0, 255);
        else for (int oc = 0; oc < g.cout; oc++) s[oc] += kws_rq(acc[(size_t)oc * Tn + i] + P.B[oc], P.M[oc], P.SH[oc], o.relu, 0, 0, 255);
        continue;
      }
      uint8_t* q = out + (size_t)(yo * g.OW + xo) * g.cout;
      if (g.dw) q[ch_base] = (uint8_t)kws_rq(acc[i] + P.B[ch_base], P.M[ch_base], P.SH[ch_base], o.relu, P.BO ? P.BO[ch_base] : 0, lo, hi);
      else for (int oc = 0; oc < g.cout; oc++) q[oc] = (uint8_t)kws_rq(acc[(size_t)oc * Tn + i] + P.B[oc], P.M[oc], P.SH[oc], o.relu, P.BO ? P.BO[oc] : 0, lo, hi);
    }
    T.epi += cyc() - t0;
  };

  if (!rc) {
    Job cur = {0, 0, 0, 0}, prevJ = cur; bool have_prev = false; int sgn_prev = 1; uint32_t* zprev = zbuf[0]; uint32_t* zcur = zbuf[1];
    prepare(cur);
    for (;;) {
      uint32_t t0 = cyc();
      const int xw = nz_words(X.p, X.n), yw = nz_words(Wop->p, Wop->n), hw = (int)mpihw::hw_words(max(xw, yw));
      const int sgn = X.s * Wop->s;
      mpihw::load((const uint32_t*)X.p, xw, (const uint32_t*)Wop->p, yw, hw); mpihw::start(hw);
      T.mul += cyc() - t0; T.nmul++;
      Job nxt = cur; const bool has_nxt = next_job(nxt);
      if (pipe) {                                                    // CPU work while the accelerator multiplies
        if (have_prev) { unpack(prevJ, zprev, sgn_prev); if (last_of_tile(prevJ)) epilogue(prevJ); }
        if (has_nxt) prepare(nxt);
      }
      t0 = cyc();
      if (!mpihw::wait()) { rc = -4; break; }
      const int rw = min(zw, 2 * hw); mpihw::read_z_fast(zcur, rw); for (int i = rw; i < zw + 2; i++) zcur[i] = 0;
      T.mul += cyc() - t0;
      if (pipe) { uint32_t* tmp = zprev; zprev = zcur; zcur = tmp; prevJ = cur; sgn_prev = sgn; have_prev = true; }
      else { unpack(cur, zcur, sgn); if (last_of_tile(cur)) epilogue(cur); if (has_nxt) prepare(nxt); }
      if (!has_nxt) break;
      cur = nxt;
    }
    if (!rc && pipe && have_prev) { unpack(prevJ, zprev, sgn_prev); if (last_of_tile(prevJ)) epilogue(prevJ); }
  }
  mpihw::release();
  if (!rc && pooled) {
    uint32_t t0 = cyc();
    for (size_t i = 0; i < (size_t)PH * PW * g.cout; i++) out[i] = (uint8_t)((psum[i] + npool / 2) / npool);
    T.epi += cyc() - t0;
  }
  mbedtls_mpi_free(&X); mbedtls_mpi_free(&W);
  free(xs); free(acc); free(psum); free(zbuf[0]); free(zbuf[1]); if (need_w) wscratch_free(S);
  return rc;
}


// Execute the layer with the chosen packing. in: NHWC activations (int8 if o.in_signed, else uint8). W: signed weights in the engine's
// layout. out: same bytes as the CPU kernels (signed/unsigned output, per-channel offset, fused average pool). Returns 0 on success.
// Signed activations are packed like the weights: X = Xpos - Xneg as one signed big integer (the slot bias absorbs negative slots).
static int run_packed(const Geo& g, const Cfg& c, const OpRec& o, const Params& P, const uint8_t* in, uint8_t* out, Timers& T, const WCache* wc = nullptr) {
  if (g_ropt & R_DIRECT) return run_packed_hw(g, c, o, P, in, out, T, wc, g_ropt & R_PIPE);
  const bool fast = g_ropt & R_FASTIO, nobias = g_ropt & R_NOBIAS;
  const int sb = c.sb, Cg = c.Cg, Lt = c.Lt, No = c.No, Tn = c.Tn, Lp = g.PHp * g.PWp;
  const int xlen = Cg * Lt, w1 = (Cg - 1) * Lt + g.Kspan, wlenmax = (No - 1) * xlen + w1, prodmax = xlen + wlenmax;
  const int half = 1 << (8 * sb - 1), xl = (xlen * sb + 3) / 4 + 1, zl = (prodmax * sb + 3) / 4 + 1;
  const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout;
  const bool sx = o.in_signed, pooled = o.pool_h * o.pool_w > 1;
  const int PH = pooled ? g.OH / o.pool_h : 0, PW = pooled ? g.OW / o.pool_w : 0, npool = o.pool_h * o.pool_w;
  const int ncg = (cin_g + Cg - 1) / Cg, nog = (cout_n + No - 1) / No;
  uint8_t* xb = (uint8_t*)malloc(xlen * sb + 8); uint8_t* xn = (sx && !fast) ? (uint8_t*)malloc(xlen * sb + 8) : nullptr;
  int32_t* xs = (sx && fast) ? (int32_t*)malloc(sizeof(int32_t) * xlen + 8) : nullptr;
  uint8_t* zb = fast ? nullptr : (uint8_t*)malloc(prodmax * sb + 16); uint8_t* bb = nobias ? nullptr : (uint8_t*)malloc(prodmax * sb + 8);
  int32_t* acc = (int32_t*)malloc(sizeof(int32_t) * cout_n * Tn);
  uint16_t* psum = pooled ? (uint16_t*)calloc((size_t)PH * PW * g.cout, 2) : nullptr;     // pool window sums of requantised uint8 values
  WScratch S; const bool need_w = !wc || !wc->W;
  const bool sok = need_w ? wscratch_alloc(S, wlenmax, sb) : true;
  if (!xb || (sx && !fast && !xn) || (sx && fast && !xs) || (!fast && !zb) || (!nobias && !bb) || !acc || (pooled && !psum) || !sok) {
    free(xb); free(xn); free(xs); free(zb); free(bb); free(acc); free(psum); if (need_w) wscratch_free(S); return -2; }
  mbedtls_mpi X, Xn, W, Z, BIAS; mbedtls_mpi_init(&X); mbedtls_mpi_init(&Xn); mbedtls_mpi_init(&W); mbedtls_mpi_init(&Z); mbedtls_mpi_init(&BIAS);
  if (!nobias) {
    memset(bb, 0, prodmax * sb);
    for (int i = 0; i < prodmax; i++) for (int j = 0; j < sb; j++) bb[i * sb + j] = (j == sb - 1) ? 0x80 : 0;   // slot value 2^(8sb-1)
    mbedtls_mpi_read_binary_le(&BIAS, bb, prodmax * sb);
  }
  int rc = 0;
  const long ntile = (g.Nflat + Tn - 1) / Tn;
  const int nchan_loop = g.dw ? g.cin : 1;
  const int lo = o.out_signed ? -127 : 0, hi = o.out_signed ? 127 : 255;

  for (int cl = 0; cl < nchan_loop; cl++) {                // depthwise: one channel at a time; dense: single pass
    const int ch_base = g.dw ? cl : 0;                       // input channel offset
    for (long t = 0; t < ntile; t++) {
      const int n0 = t * Tn, cnt = min(Tn, g.Nflat - n0);
      memset(acc, 0, sizeof(int32_t) * cout_n * Tn);
      for (int cg0 = 0; cg0 < cin_g; cg0 += Cg) {
        const int cgn = min(Cg, cin_g - cg0);
        // ---- pack x (timed) ----
        uint32_t t0 = cyc();
        uint8_t* xd = xb;                                                // byte image of the slots (written into the limbs themselves when fast, unsigned)
        if (fast && !sx) { rc |= mbedtls_mpi_grow(&X, xl); xd = (uint8_t*)X.p; memset(xd, 0, xl * 4); }
        else if (sx && fast) memset(xs, 0, sizeof(int32_t) * xlen);
        else { memset(xb, 0, xlen * sb); if (sx) memset(xn, 0, xlen * sb); }
        for (int cc = 0; cc < cgn; cc++) {
          const int ch = ch_base + cg0 + cc; uint8_t* dst = xd + (size_t)cc * Lt * sb; uint8_t* dstn = (sx && !fast) ? xn + (size_t)cc * Lt * sb : nullptr;
          int32_t* dsts = (sx && fast) ? xs + (size_t)cc * Lt : nullptr;
          int f = n0, py = f / g.PWp, px = f % g.PWp;
          const int imax = min(Lt, Lp - n0);
          for (int i = 0; i < imax; i++) {
            if (py >= g.ph && py < g.ph + g.IH && px >= g.pw && px < g.pw + g.IW) {
              const uint8_t v = in[((py - g.ph) * g.IW + (px - g.pw)) * g.cin + ch];
              if (!sx) dst[i * sb] = v;
              else if (fast) dsts[i] = (int8_t)v;
              else if ((int8_t)v > 0) dst[i * sb] = v; else if ((int8_t)v < 0) dstn[i * sb] = (uint8_t)(-(int8_t)v);
            }
            if (++px == g.PWp) { px = 0; py++; }
          }
        }
        if (sx && fast) rc |= mpi_from_slots(&X, xs, xlen, sb);
        else if (sx) { rc |= mbedtls_mpi_read_binary_le(&X, xb, xlen * sb); rc |= mbedtls_mpi_read_binary_le(&Xn, xn, xlen * sb); rc |= mbedtls_mpi_sub_mpi(&X, &X, &Xn); }
        else if (fast) { X.n = xl; X.s = 1; }
        else rc |= mbedtls_mpi_read_binary_le(&X, xb, xlen * sb);
        T.xpack += cyc() - t0;
        for (int o0 = 0; o0 < cout_n; o0 += No) {
          const int non = min(No, cout_n - o0);
          // ---- weight operand: pre-built (R_PREPACK) or rebuilt here and charged ----
          t0 = cyc();
          const mbedtls_mpi* Wop;
          if (!need_w) Wop = &wc->W[((size_t)cl * ncg + cg0 / Cg) * nog + o0 / No];
          else { rc |= build_w(g, c, P, ch_base, cg0, cgn, o0, non, fast, S, &W); Wop = &W; }
          T.wbuild += cyc() - t0;
          // ---- multiply (timed) ----
          t0 = cyc();
          rc |= mbedtls_mpi_mul_mpi(&Z, &X, Wop);
          T.mul += cyc() - t0; T.nmul++;
          // ---- extract + accumulate (timed) ----
          t0 = cyc();
          if (nobias) {
            const uint8_t* zsrc;
            if (fast) { rc |= mbedtls_mpi_grow(&Z, zl); zsrc = (const uint8_t*)Z.p; }
            else { memset(zb, 0, prodmax * sb + 16); rc |= mbedtls_mpi_write_binary_le(&Z, zb, (size_t)prodmax * sb); zsrc = zb; }
            const int sgn = Z.s; int from = 0, carry = 0;
            for (int ol = 0; ol < non; ol++) {
              const int pos = ol * xlen + (Cg - 1) * Lt + g.Kspan - 1; int32_t* a = acc + (size_t)(o0 + ol) * Tn;
              switch (sb) {
                case 1: carry = sd_run<1>(zsrc, from, pos, cnt, a, sgn, carry); break;
                case 2: carry = sd_run<2>(zsrc, from, pos, cnt, a, sgn, carry); break;
                case 3: carry = sd_run<3>(zsrc, from, pos, cnt, a, sgn, carry); break;
                default: carry = sd_run<4>(zsrc, from, pos, cnt, a, sgn, carry); break;
              }
              from = pos + cnt;
            }
          } else {
            rc |= mbedtls_mpi_add_mpi(&Z, &Z, &BIAS);
            const uint8_t* zsrc;
            if (fast) zsrc = (const uint8_t*)Z.p;                  // Z.n limbs, little-endian == slot order
            else { memset(zb, 0, prodmax * sb + 16); rc |= mbedtls_mpi_write_binary_le(&Z, zb, (size_t)prodmax * sb); zsrc = zb; }   // Z+BIAS < B^prodmax
            for (int ol = 0; ol < non; ol++) {
              const uint8_t* src = zsrc + (size_t)(ol * xlen + (Cg - 1) * Lt + g.Kspan - 1) * sb; int32_t* a = acc + (size_t)(o0 + ol) * Tn;
              if (sb == 1) for (int i = 0; i < cnt; i++) a[i] += (int32_t)src[i] - half;
              else if (sb == 2) for (int i = 0; i < cnt; i++) a[i] += (int32_t)(src[2 * i] | (src[2 * i + 1] << 8)) - half;
              else if (sb == 3) for (int i = 0; i < cnt; i++) a[i] += (int32_t)(src[3 * i] | (src[3 * i + 1] << 8) | (src[3 * i + 2] << 16)) - half;
              else for (int i = 0; i < cnt; i++) a[i] += (int32_t)(src[4 * i] | (src[4 * i + 1] << 8) | (src[4 * i + 2] << 16) | ((uint32_t)src[4 * i + 3] << 24)) - half;
            }
          }
          T.unpack += cyc() - t0;
        }
      }
      // ---- epilogue: bias, requant, strided/valid positions only (timed) ----
      uint32_t t0 = cyc();
      for (int i = 0; i < cnt; i++) {
        const int n = n0 + i, oy = n / g.PWp, ox = n % g.PWp;
        if (oy > g.PHp - g.kh || ox > g.PWp - g.kw || (oy % g.sh) || (ox % g.sw)) continue;
        const int yo = oy / g.sh, xo = ox / g.sw; if (yo >= g.OH || xo >= g.OW) continue;
        if (pooled) {                                         // same as conv_naive/conv_opt: requant to uint8 (no offset), average later
          const int py = yo / o.pool_h, px = xo / o.pool_w; if (py >= PH || px >= PW) continue;
          uint16_t* s = psum + (size_t)(py * PW + px) * g.cout;
          if (g.dw) s[ch_base] += kws_rq(acc[i] + P.B[ch_base], P.M[ch_base], P.SH[ch_base], o.relu, 0, 0, 255);
          else for (int oc = 0; oc < g.cout; oc++) s[oc] += kws_rq(acc[(size_t)oc * Tn + i] + P.B[oc], P.M[oc], P.SH[oc], o.relu, 0, 0, 255);
          continue;
        }
        uint8_t* q = out + (size_t)(yo * g.OW + xo) * g.cout;
        if (g.dw) q[ch_base] = (uint8_t)kws_rq(acc[i] + P.B[ch_base], P.M[ch_base], P.SH[ch_base], o.relu, P.BO ? P.BO[ch_base] : 0, lo, hi);
        else for (int oc = 0; oc < g.cout; oc++) q[oc] = (uint8_t)kws_rq(acc[(size_t)oc * Tn + i] + P.B[oc], P.M[oc], P.SH[oc], o.relu, P.BO ? P.BO[oc] : 0, lo, hi);
      }
      T.epi += cyc() - t0;
    }
  }
  if (pooled) {
    uint32_t t0 = cyc();
    for (size_t i = 0; i < (size_t)PH * PW * g.cout; i++) out[i] = (uint8_t)((psum[i] + npool / 2) / npool);
    T.epi += cyc() - t0;
  }
  mbedtls_mpi_free(&X); mbedtls_mpi_free(&Xn); mbedtls_mpi_free(&W); mbedtls_mpi_free(&Z); mbedtls_mpi_free(&BIAS);
  free(xb); free(xn); free(xs); free(zb); free(bb); free(acc); free(psum); if (need_w) wscratch_free(S);
  return rc;
}

// ------------------------------------------------------------------------------------------------------------------------------
// end-to-end RSA inference (kws_infer kernel K_RSA): every conv/fc layer the planner can pack runs as packed multiplies on the MPI
// accelerator with the model's real int8 weights; layers it cannot pack, add, affine and gap+fc run on the CPU (optimised kernels).
// With no optimisation switch set (RSA_OPT 0) it is unoptimised on purpose: public mbedtls API I/O (read/write_binary), weight operands
// rebuilt (and charged) for every multiply, buffers allocated per layer call, no overlap with the CPU.
static const int E2E_MAXOPS = 96;
static const size_t PP_RESERVE = 100 * 1024, PP_MAX = 200 * 1024;   // R_PREPACK: cache gets the free heap minus this working reserve, capped
static int e2e_model = -1;
static Cfg e2e_cfg[E2E_MAXOPS];
static Timers e2e_T[E2E_MAXOPS];
static WCache e2e_wc[E2E_MAXOPS];

static void wc_release() { for (int i = 0; i < E2E_MAXOPS; i++) e2e_wc[i].release(); }
void rsa_release() { wc_release(); e2e_model = -1; }

// Pre-build the weight operands of as many layers as fit the cache budget (all-or-nothing per layer, most rebuilt-per-byte first).
static void wc_build(const Model& m) {
  wc_release();
  struct Cand { int li; long ntile; size_t bytes; int n, ncg, nog; } cand[E2E_MAXOPS]; int nc = 0;
  for (uint32_t li = 0; li < m.h->n_ops && li < (uint32_t)E2E_MAXOPS; li++) {
    if (!e2e_cfg[li].ok) continue;
    const Geo g = make_geo(m.ops[li]); const Cfg& c = e2e_cfg[li];
    const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout, xlen = c.Cg * c.Lt, w1 = (c.Cg - 1) * c.Lt + g.Kspan;
    const int ncg = (cin_g + c.Cg - 1) / c.Cg, nog = (cout_n + c.No - 1) / c.No, nchan = g.dw ? g.cin : 1;
    size_t bytes = 0;
    for (int o0 = 0; o0 < cout_n; o0 += c.No) { const int non = min(c.No, cout_n - o0); bytes += (size_t)(((non - 1) * xlen + w1) * c.sb + 3) / 4 * 4 + 40; }
    bytes *= (size_t)ncg * nchan;
    cand[nc++] = {(int)li, (g.Nflat + c.Tn - 1) / c.Tn, bytes, nchan * ncg * nog, ncg, nog};
  }
  const size_t freeb = heap_caps_get_free_size(MALLOC_CAP_8BIT), PP_BUDGET = freeb > PP_RESERVE ? min(freeb - PP_RESERVE, PP_MAX) : 0;
  size_t used = 0;
  for (;;) {
    int best = -1;
    for (int i = 0; i < nc; i++) if (cand[i].n && (best < 0 || cand[i].ntile > cand[best].ntile) && used + cand[i].bytes <= PP_BUDGET) best = i;
    if (best < 0) break;
    const Cand& cd = cand[best]; const OpRec& o = m.ops[cd.li]; const Geo g = make_geo(o); const Cfg& c = e2e_cfg[cd.li]; const Params P = kws_params(m, o);
    const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout, nchan = g.dw ? g.cin : 1;
    WCache& wc = e2e_wc[cd.li]; wc.W = (mbedtls_mpi*)calloc(cd.n, sizeof(mbedtls_mpi));
    WScratch S; bool ok = wc.W && wscratch_alloc(S, (c.No - 1) * c.Cg * c.Lt + (c.Cg - 1) * c.Lt + g.Kspan, c.sb);
    if (ok) {
      wc.n = cd.n; wc.ncg = cd.ncg; wc.nog = cd.nog; for (int i = 0; i < wc.n; i++) mbedtls_mpi_init(&wc.W[i]);
      for (int cl = 0; cl < nchan && ok; cl++) for (int cg0 = 0; cg0 < cin_g && ok; cg0 += c.Cg) for (int o0 = 0; o0 < cout_n && ok; o0 += c.No)
        ok = build_w(g, c, P, g.dw ? cl : 0, cg0, min(c.Cg, cin_g - cg0), o0, min(c.No, cout_n - o0), true, S, &wc.W[((size_t)cl * cd.ncg + cg0 / c.Cg) * cd.nog + o0 / c.No]) == 0;
    }
    if (ok) { wc.bytes = cd.bytes; used += cd.bytes; } else { wc.release(); }
    wscratch_free(S);
    cand[best].n = 0;                                                      // done (or failed): never retry
  }
}

double rsa_prepare(const Model& m) {                // plan every layer (offline/compile-time work, not part of inference latency)
  if (e2e_model == m.idx) return 0;
  MHZ = getCpuFrequencyMhz();
  uint32_t t0 = cyc();
  if (g_ropt & R_DIRECT) measure_grid_hw(); else measure_grid();
  for (uint32_t li = 0; li < m.h->n_ops && li < (uint32_t)E2E_MAXOPS; li++) {
    const OpRec& o = m.ops[li]; e2e_cfg[li].ok = false;
    if (o.type != OP_CONV && o.type != OP_FC) continue;
    e2e_cfg[li] = plan_bounds(make_geo(o), o.in_signed ? 127 : 255, 127);
  }
  e2e_model = m.h->n_ops <= (uint32_t)E2E_MAXOPS ? m.idx : -1;
  wc_release(); if (e2e_model >= 0 && (g_ropt & R_PREPACK)) wc_build(m);
  rsa_reset_stats();
  return (cyc() - t0) / MHZ / 1000.0;
}
void rsa_reset_stats() { for (int i = 0; i < E2E_MAXOPS; i++) e2e_T[i] = Timers(); }
bool rsa_layer(const Model& m, int li, const uint8_t* in, uint8_t* out) {
  if (e2e_model != m.idx || li < 0 || li >= E2E_MAXOPS || !e2e_cfg[li].ok) return false;
  const OpRec& o = m.ops[li];
  return run_packed(make_geo(o), e2e_cfg[li], o, kws_params(m, o), in, out, e2e_T[li], &e2e_wc[li]) == 0;
}
void rsa_op_fields(int li, int reps, char* buf, size_t n) {
  if (e2e_model < 0 || li >= E2E_MAXOPS || !e2e_cfg[li].ok) { snprintf(buf, n, " rsa=0"); return; }
  const Cfg& c = e2e_cfg[li]; const Timers& T = e2e_T[li]; const double d = MHZ * max(1, reps);
  snprintf(buf, n, " rsa=1 sb=%d Cg=%d Lt=%d Tn=%d No=%d prepacked=%d nmul=%ld xpack_us=%.1f wbuild_us=%.1f mul_us=%.1f unpack_us=%.1f epi_us=%.1f",
           c.sb, c.Cg, c.Lt, c.Tn, c.No, e2e_wc[li].W != nullptr, T.nmul / max(1, reps), T.xpack / d, T.wbuild / d, T.mul / d, T.unpack / d, T.epi / d);
}

// ------------------------------------------------------------------------------------------------------------------------------
// direct driver check + timing against mbedtls (RSA_HW): per operand size, bit-exact comparison and the cost split of one multiply
static void rsa_hw_test() {
  Serial.println("# bits_per_operand mbedtls_us direct_us load_us compute_us read_us read_fast_us exact exact_fast_200_random");
  static uint32_t a[64], b[64], ref[128], z[128];
  const int sizes[] = {16, 32, 48, 64};                        // 512 / 1024 / 1536 / 2048-bit operands
  for (int w : sizes) {
    for (int i = 0; i < w; i++) { a[i] = rnd() ^ (rnd() << 8); b[i] = rnd() ^ (rnd() << 8); }
    a[w - 1] |= 0x80000000u; b[w - 1] |= 0x80000000u;
    mbedtls_mpi A, B, Z; mbedtls_mpi_init(&A); mbedtls_mpi_init(&B); mbedtls_mpi_init(&Z);
    mbedtls_mpi_read_binary_le(&A, (uint8_t*)a, w * 4); mbedtls_mpi_read_binary_le(&B, (uint8_t*)b, w * 4);
    mbedtls_mpi_mul_mpi(&Z, &A, &B); memset(ref, 0, sizeof ref); mbedtls_mpi_write_binary_le(&Z, (uint8_t*)ref, w * 8);
    uint32_t t0 = cyc(); for (int r = 0; r < 100; r++) mbedtls_mpi_mul_mpi(&Z, &A, &B); const double tm = (cyc() - t0) / MHZ / 100;
    if (!mpihw::acquire()) { Serial.printf("HW %d ACQUIRE-TIMEOUT clean(dport)=%u clean(ahb)=%u\n", w * 32, (unsigned)DPORT_REG_READ(RSA_CLEAN_REG), (unsigned)DPORT_REG_READ(RSA_CLEAN_REG)); mpihw::release(); continue; }
    const uint32_t hw = mpihw::hw_words(w);
    mpihw::load(a, w, b, w, hw); mpihw::start(hw);
    const bool fin = mpihw::wait();
    if (!fin) { Serial.printf("HW %d TIMEOUT intr(ahb)=%u intr(dport)=%u clean=%u\n", w * 32, (unsigned)DPORT_REG_READ(RSA_INTERRUPT_REG), (unsigned)DPORT_REG_READ(RSA_INTERRUPT_REG), (unsigned)DPORT_REG_READ(RSA_CLEAN_REG)); mpihw::release(); continue; }
    mpihw::read_z(z, 2 * w);
    const bool ok = !memcmp(z, ref, w * 8);
    uint32_t tl = 0, tc = 0, tr = 0; const int R = 100;
    for (int r = 0; r < R; r++) {
      uint32_t u0 = cyc(); mpihw::load(a, w, b, w, hw); uint32_t u1 = cyc(); mpihw::start(hw); mpihw::wait(); uint32_t u2 = cyc(); mpihw::read_z(z, 2 * w); uint32_t u3 = cyc();
      tl += u1 - u0; tc += u2 - u1; tr += u3 - u2;
    }
    uint32_t tf = 0; for (int r = 0; r < R; r++) { mpihw::load(a, w, b, w, hw); mpihw::start(hw); mpihw::wait(); uint32_t u0 = cyc(); mpihw::read_z_fast(z, 2 * w); tf += cyc() - u0; }
    int fast_ok = 1;                                           // repeated random multiplies: plain-load read-out vs mbedtls
    for (int r = 0; r < 200 && fast_ok; r++) {
      for (int i = 0; i < w; i++) { a[i] = rnd() ^ (rnd() << 8); b[i] = rnd() ^ (rnd() << 8); }
      mbedtls_mpi_read_binary_le(&A, (uint8_t*)a, w * 4); mbedtls_mpi_read_binary_le(&B, (uint8_t*)b, w * 4);
      mpihw::release(); mbedtls_mpi_mul_mpi(&Z, &A, &B); memset(ref, 0, sizeof ref); mbedtls_mpi_write_binary_le(&Z, (uint8_t*)ref, w * 8); mpihw::acquire();
      mpihw::load(a, w, b, w, hw); mpihw::start(hw); mpihw::wait(); mpihw::read_z_fast(z, 2 * w);
      fast_ok = !memcmp(z, ref, w * 8);
    }
    mpihw::release();
    Serial.printf("HW %d %.2f %.2f %.2f %.2f %.2f %.2f %d %d\n", w * 32, tm, (tl + tc + tr) / MHZ / R, tl / MHZ / R, tc / MHZ / R, tr / MHZ / R, tf / MHZ / R, ok, fast_ok);
    mbedtls_mpi_free(&A); mbedtls_mpi_free(&B); mbedtls_mpi_free(&Z);
  }
  Serial.println("END");
}

static void rsa_layers(int mi, int ab, int wb, int only_op) {
  Model m; if (!kws_model_get(mi, &m)) { Serial.println("ERR model"); return; }
  measure_grid();
  Serial.printf("# layers of %s at %d-bit activations / %d-bit weights. us per layer.\n", m.key, ab, wb);
  for (uint32_t li = 0; li < m.h->n_ops; li++) {
    if (only_op >= 0 && (int)li != only_op) continue;
    OpRec o = m.ops[li];
    if (o.type != OP_CONV && o.type != OP_FC) continue;
    if (o.pool_h * o.pool_w > 1) { Serial.printf("L %s %u skip=pool_fused\n", m.key, li); continue; }
    // layers whose synthetic weights would not fit in RAM: test a prefix of the output channels and scale times back (work is linear in cout)
    double scale = 1.0; const int cout_full = o.cout;
    if (!(o.flags & 1)) { size_t K0 = (o.type == OP_FC) ? o.cin : (size_t)o.kh * o.kw * o.cin; if ((size_t)o.cout * K0 > 40 * 1024) { int ct = max(1, (int)(40 * 1024 / K0)); o.cout = ct; scale = (double)cout_full / ct; } }
    Geo g = make_geo(o);
    const int inN = g.fc ? o.cin : g.IH * g.IW * g.cin, outN = g.fc ? o.cout : g.OH * g.OW * g.cout;
    const int K = g.dw ? g.taps : g.taps * g.cin;
    // synthetic data
    uint8_t* in = (uint8_t*)malloc(inN + 8); uint8_t* ref = (uint8_t*)malloc(outN + 8); uint8_t* got = (uint8_t*)malloc(outN + 8);
    const size_t wn_ = g.dw ? (size_t)g.taps * g.cin : (size_t)g.cout * K;
    int8_t* W = (int8_t*)malloc(wn_ + 8); int32_t* B = (int32_t*)calloc(g.cout, 4); int32_t* M = (int32_t*)malloc(g.cout * 4); uint8_t* SH = (uint8_t*)malloc(g.cout);
    if (!in || !ref || !got || !W || !B || !M || !SH) { Serial.printf("L %s %u ERR oom\n", m.key, li); free(in); free(ref); free(got); free(W); free(B); free(M); free(SH); continue; }
    const int amax = (1 << ab) - 1, wmax = (1 << (wb - 1)) - 1;
    for (int i = 0; i < inN; i++) in[i] = rnd() % (amax + 1);
    for (size_t i = 0; i < wn_; i++) W[i] = (int)(rnd() % (2 * wmax + 1)) - wmax;
    int bits = 0; { double mx = (double)K * amax * wmax; while (mx >= 1) { mx /= 2; bits++; } }
    for (int c = 0; c < g.cout; c++) { M[c] = 1 << 30; SH[c] = 30 + max(1, bits - 7); }          // spreads random accumulators over the uint8 range
    Params P{W, B, M, SH, nullptr};
    o.in_signed = 0; o.out_signed = 0; o.relu = 1;
    // CPU reference + timing
    double t_cpu[2];
    for (int k = 0; k < 2; k++) {
      uint8_t* dst = k == 1 ? ref : got;
      kws_run_conv_fc(o, P, in, dst, k);                              // warm + produce output
      uint32_t t0 = cyc(); kws_run_conv_fc(o, P, in, dst, k); double one = (cyc() - t0) / MHZ;
      int reps = (int)max(1.0, min(40.0, 150000.0 / max(one, 1.0)));
      t0 = cyc(); for (int r = 0; r < reps; r++) kws_run_conv_fc(o, P, in, dst, k); t_cpu[k] = (cyc() - t0) / MHZ / reps * scale;
    }
    bool naive_opt_same = !memcmp(ref, got, outN);
    // packed
    Cfg c = plan(g, ab, wb);
    if (!c.ok) { Serial.printf("L %s %u type=%s dw=%d k=%d macs=%u cpu_naive_us=%.1f cpu_opt_us=%.1f packed=NOFIT reason=%s kspan=%d\n", m.key, li, o.type == OP_FC ? "fc" : "conv", g.dw, K, o.macs, t_cpu[0], t_cpu[1], g.Kspan > 256 / 1 || g.Kspan > 64 ? (g.Kspan > 85 ? "kernel_span_exceeds_operand" : "accumulator_overflow") : "accumulator_overflow", g.Kspan);
      free(in); free(ref); free(got); free(W); free(B); free(M); free(SH); continue; }
    Timers T; memset(got, 0, outN);
    int rc = run_packed(g, c, o, P, in, got, T);
    bool exact = rc == 0 && !memcmp(ref, got, outN);
    double xp = scale * T.xpack / MHZ, mu = scale * T.mul / MHZ, un = scale * T.unpack / MHZ, ep = scale * T.epi / MHZ, wbld = scale * T.wbuild / MHZ, tot = xp + mu + un + ep;
    const long nmul_full = lround(T.nmul * scale);
    // calibrate pack/unpack constants for later layers from what we just measured
    Serial.printf("L %s %u type=%s dw=%d k=%d macs=%u cpu_naive_us=%.1f cpu_opt_us=%.1f packed_us=%.1f pk_xpack=%.1f pk_mul=%.1f pk_unpack=%.1f pk_epi=%.1f w_build_untimed=%.1f "
                  "nmul=%ld cout_tested=%d/%d macs_per_mul=%.0f us_per_mul=%.1f sb=%d Cg=%d Lt=%d Tn=%d No=%d exact=%d rc=%d cpu_kernels_agree=%d bits=%d/%d ropt=%d\n",
                  m.key, li, o.type == OP_FC ? "fc" : "conv", g.dw, K, o.macs, t_cpu[0], t_cpu[1], tot, xp, mu, un, ep, wbld, nmul_full, g.cout, cout_full, (double)o.macs / max(1L, nmul_full),
                  (xp + mu + un) / max(1L, nmul_full), c.sb, c.Cg, c.Lt, c.Tn, c.No, exact, rc, naive_opt_same, ab, wb, g_ropt);
    free(in); free(ref); free(got); free(W); free(B); free(M); free(SH);
  }
  Serial.println("END");
}

// ------------------------------------------------------------------------------------------------------------------------------
// dual-core overlap: MPI multiplies on one core, an optimised CPU conv kernel on the other
struct OvCtx { volatile bool done; uint32_t cycles; int reps; const Model* m; int op; uint8_t* in; uint8_t* out; Params P; };
static void cpu_task(void* a) {
  OvCtx* c = (OvCtx*)a; const OpRec& o = c->m->ops[c->op];
  uint32_t t0 = cyc(); for (int r = 0; r < c->reps; r++) kws_run_conv_fc(o, c->P, c->in, c->out, K_OPT); c->cycles = cyc() - t0; c->done = true; vTaskDelete(NULL);
}
static void rsa_overlap() {
  Model m; kws_model_get(kws_find("m"), &m);                // DS-CNN-M pointwise layer as the CPU workload
  int op = -1; for (uint32_t i = 0; i < m.h->n_ops; i++) if (m.ops[i].type == OP_CONV && m.ops[i].kh == 1 && m.ops[i].kw == 1 && m.ops[i].cin > 100) { op = i; break; }
  const OpRec& o = m.ops[op]; Params P = kws_params(m, o);
  uint8_t* in = (uint8_t*)malloc(o.ih * o.iw * o.cin + 8); uint8_t* out = (uint8_t*)malloc(o.oh * o.ow * o.cout + 8);
  for (int i = 0; i < o.ih * o.iw * o.cin; i++) in[i] = rnd();
  OvCtx c{false, 0, 20, &m, op, in, out, P};
  static uint32_t a[64], b[64]; for (int i = 0; i < 64; i++) { a[i] = rnd() ^ (rnd() << 8); b[i] = rnd() ^ (rnd() << 8); }
  mbedtls_mpi A, B, Z; mbedtls_mpi_init(&A); mbedtls_mpi_init(&B); mbedtls_mpi_init(&Z);
  mbedtls_mpi_read_binary_le(&A, (uint8_t*)a, 256); mbedtls_mpi_read_binary_le(&B, (uint8_t*)b, 256); mbedtls_mpi_mul_mpi(&Z, &A, &B);
  kws_run_conv_fc(o, P, in, out, K_OPT);
  uint32_t t0 = cyc(); for (int r = 0; r < c.reps; r++) kws_run_conv_fc(o, P, in, out, K_OPT); double t_cpu = (cyc() - t0) / MHZ;
  const int nm = (int)(t_cpu / 90.0) + 1;                   // as many multiplies as it takes to span the same wall time
  t0 = cyc(); for (int r = 0; r < nm; r++) mbedtls_mpi_mul_mpi(&Z, &A, &B); double t_mpi = (cyc() - t0) / MHZ;
  c.done = false; int self = xPortGetCoreID();
  t0 = cyc();
  xTaskCreatePinnedToCore(cpu_task, "cpu", 6144, &c, 2, NULL, 1 - self);
  uint32_t m0 = cyc(); int done_mul = 0; while (!c.done) { mbedtls_mpi_mul_mpi(&Z, &A, &B); done_mul++; }
  double wall = (cyc() - t0) / MHZ, t_cpu_conc = c.cycles / MHZ, t_mpi_conc = (cyc() - m0) / MHZ;
  Serial.printf("OV cpu_op=%d cpu_alone_us=%.0f cpu_concurrent_us=%.0f (slowdown %.3fx)  mpi_alone_per_call_us=%.2f mpi_concurrent_per_call_us=%.2f (slowdown %.3fx)  wall_us=%.0f  mults_during_cpu=%d\n",
                op, t_cpu, t_cpu_conc, t_cpu_conc / t_cpu, t_mpi / nm, t_mpi_conc / max(1, done_mul), (t_mpi_conc / max(1, done_mul)) / (t_mpi / nm), wall, done_mul);
  Serial.println("END");
  mbedtls_mpi_free(&A); mbedtls_mpi_free(&B); mbedtls_mpi_free(&Z); free(in); free(out);
}

bool rsa_command(const String& line) {
  MHZ = getCpuFrequencyMhz();
  char cmd[24] = {0}; int a = -1, b = 8, c = 8, d = -1, e = 0; sscanf(line.c_str(), "%23s %d %d %d %d %d", cmd, &a, &b, &c, &d, &e);
  if (!strcmp(cmd, "RSA_CHAR")) { rsa_char(); Serial.println("END"); return true; }
  if (!strcmp(cmd, "RSA_LAYERS")) { g_ropt = e; rsa_layers(a, b, c, d); return true; }
  if (!strcmp(cmd, "RSA_OVERLAP")) { rsa_overlap(); return true; }
  if (!strcmp(cmd, "RSA_HW")) { rsa_hw_test(); return true; }
  if (!strcmp(cmd, "RSA_OPT")) { g_ropt = a < 0 ? 0 : a; rsa_release(); Serial.printf("OPT %d\nEND\n", g_ropt); return true; }
  return false;
}
