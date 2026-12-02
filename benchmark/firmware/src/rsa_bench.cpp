// Runs conv/fc layers on the ESP32 RSA/MPI multiplier by packing many small multiplies into one big-integer multiply.
//   RSA_OPT <mask>        which optimizations K_RSA uses (R_* below)
//   RSA_HW                checks the direct driver against mbedtls and times one multiply
//   SPLIT <op> <n>        two-core kernels: output channels [0, n) of this op stay on the calling core
//   SPLIT_RESET           clears the SPLIT table
//
// Packing: the channel plane is flattened row by row (with padding) and the kernel taps become a 1-D polynomial with zero gaps (span Kspan).
//   x operand = sum_c x_c(X) X^(c*Lt)
//   w operand = sum_o sum_c w_oc(X) X^(o*xlen + (Cg-1-c)*Lt), taps reversed
// The product coefficient at o*xlen + (Cg-1)*Lt + Kspan-1 + n is then the full dot product for output position n of output channel o.
// Weights are signed, so slots can go negative. The unoptimized path adds a constant 2^(s-1) per slot to the product so every slot is a
// non-negative digit. The direct driver has no mbedtls arithmetic, so it unpacks with a borrow chain instead (sd_run).
#include "rsa_bench.h"
#include "kws_engine.h"
#include "mbedtls/bignum.h"
#include "mpi_hw.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <type_traits>
#include <functional>

static inline uint32_t cyc() { return ESP.getCycleCount(); }
static double MHZ = 240;
static uint32_t rs = 0x1234567;
static inline uint32_t rnd() { rs = rs * 1664525u + 1013904223u; return rs >> 8; }

// ------------------------------------------------------------------------------------------------------------------------------
// multiply latency table, the planner uses it to cost each packing
static const int GRID[] = {64, 128, 256, 384, 512, 768, 1024, 1536, 2048};
static const int NGRID = sizeof(GRID) / sizeof(GRID[0]);
static double g_tmul[NGRID];                       // measured multiply latency (us) for GRID x GRID bits

static void measure_grid() {                       // through mbedtls
  static uint32_t a[64], b[64];
  for (int i = 0; i < NGRID; i++) {
    const int w = GRID[i] / 32;
    for (int k = 0; k < w; k++) { a[k] = rnd() ^ (rnd() << 8); b[k] = rnd() ^ (rnd() << 8); }
    a[w - 1] |= 0x80000000u; b[w - 1] |= 0x80000000u;
    mbedtls_mpi A, B, Z; mbedtls_mpi_init(&A); mbedtls_mpi_init(&B); mbedtls_mpi_init(&Z);
    mbedtls_mpi_read_binary_le(&A, (uint8_t*)a, w * 4); mbedtls_mpi_read_binary_le(&B, (uint8_t*)b, w * 4);
    mbedtls_mpi_mul_mpi(&Z, &A, &B);
    uint32_t t0 = cyc(); for (int r = 0; r < 30; r++) mbedtls_mpi_mul_mpi(&Z, &A, &B);
    g_tmul[i] = (cyc() - t0) / MHZ / 30;
    mbedtls_mpi_free(&A); mbedtls_mpi_free(&B); mbedtls_mpi_free(&Z);
  }
}
static void measure_grid_hw() {                    // through the direct driver: load + multiply + read, so the planner sees what a multiply really costs
  static uint32_t a[64], bb[64], z[130];
  for (int i = 0; i < NGRID; i++) {
    const int w = GRID[i] / 32, hw = (int)mpihw::hw_words(w);
    for (int k = 0; k < w; k++) { a[k] = rnd() ^ (rnd() << 8); bb[k] = rnd() ^ (rnd() << 8); }
    if (!mpihw::acquire()) { g_tmul[i] = 1e9; mpihw::release(); continue; }
    mpihw::load(a, w, bb, w, hw); mpihw::start(hw); mpihw::wait(); mpihw::read_z_fast(z, 2 * w);
    uint32_t t0 = cyc();
    for (int r = 0; r < 30; r++) { mpihw::load(a, w, bb, w, hw); mpihw::start(hw); mpihw::wait(); mpihw::read_z_fast(z, 2 * w); }
    g_tmul[i] = (cyc() - t0) / MHZ / 30;
    mpihw::release();
  }
}
static double tmul_at(double bits) {              // linear interpolation of the table
  if (bits <= GRID[0]) return g_tmul[0];
  for (int i = 1; i < NGRID; i++) if (bits <= GRID[i]) { double f = (bits - GRID[i - 1]) / (GRID[i] - GRID[i - 1]); return g_tmul[i - 1] + f * (g_tmul[i] - g_tmul[i - 1]); }
  return g_tmul[NGRID - 1];
}

// ------------------------------------------------------------------------------------------------------------------------------
// planner
struct Geo {
  bool dw, fc; int cin, cout, kh, kw, sh, sw, ph, pw, IH, IW, OH, OW, PHp, PWp, Kspan, Nflat, taps;
  int ostr;    // channels in the output tensor. Same as cout unless the layer is split across two cores
};
struct Cfg { int sb, Cg, Lt, No, Tn; double est; long nmul; bool ok; };   // sb = slot bytes

static Geo make_geo(const OpRec& o) {
  Geo g; g.dw = o.flags & 1; g.fc = o.type == OP_FC;
  if (g.fc) { g.cin = o.cin; g.cout = o.cout; g.kh = g.kw = g.sh = g.sw = 1; g.ph = g.pw = 0; g.IH = g.IW = g.OH = g.OW = 1; }
  else { g.cin = o.cin; g.cout = o.cout; g.kh = o.kh; g.kw = o.kw; g.sh = o.sh; g.sw = o.sw; g.ph = o.ph; g.pw = o.pw; g.IH = o.ih; g.IW = o.iw; g.OH = o.oh; g.OW = o.ow; }
  g.PHp = g.IH + 2 * g.ph; g.PWp = g.IW + 2 * g.pw; g.Kspan = (g.kh - 1) * g.PWp + g.kw; g.taps = g.kh * g.kw;
  g.Nflat = g.PHp * g.PWp - g.Kspan + 1; g.ostr = g.cout; return g;
}

static double c_pack_us = 0.045, c_unp_us = 0.060;      // CPU cost per slot

// Tries every packing that fits and picks the cheapest. amax / wmax = largest |activation| / |weight| the layer can see.
// Narrower weights mean smaller products, so narrower slots fit. That is the whole reason the 4-bit models are faster here.
static Cfg plan_bounds(const Geo& g, double amax, double wmax) {
  Cfg best; best.ok = false; best.est = 1e30;
  const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout;
  static uint8_t nz[1024];
  for (int sb = 1; sb <= 4; sb++) {
    const int NMAX = 256 / sb; const double half = (double)(1ull << (8 * sb - 1));
    if (g.Kspan > NMAX) continue;
    for (int Cg = 1; Cg <= min(cin_g, NMAX); Cg++) {
      for (int Lt = g.Kspan; Cg * Lt <= NMAX; Lt++) {
        const int xlen = Cg * Lt, w1 = (Cg - 1) * Lt + g.Kspan; if (w1 > NMAX) break;
        int No = g.dw ? 1 : (NMAX - w1) / xlen + 1; No = min(No, cout_n);
        const int wlen = (No - 1) * xlen + w1, Tn = Lt - g.Kspan + 1;
        // worst-case slot size: most non-zero w slots under any xlen-wide window of the product
        memset(nz, 0, wlen);
        for (int o = 0; o < No; o++) for (int c = 0; c < Cg; c++) for (int ky = 0; ky < g.kh; ky++) for (int kx = 0; kx < g.kw; kx++)
          nz[o * xlen + (Cg - 1 - c) * Lt + (g.Kspan - 1 - (ky * g.PWp + kx))] = 1;
        int run = 0, mxc = 0;
        for (int j = 0; j < wlen + xlen; j++) { if (j < wlen) run += nz[j]; if (j - xlen >= 0 && j - xlen < wlen) run -= nz[j - xlen]; mxc = max(mxc, run); }
        if ((double)mxc * amax * wmax >= half) continue;
        if ((long)cout_n * Tn * 4 > 48 * 1024) continue;
        const long ntile = (g.Nflat + Tn - 1) / Tn, ncg = (cin_g + Cg - 1) / Cg, nog = (cout_n + No - 1) / No;
        const long nmul = ntile * ncg * nog * (g.dw ? g.cin : 1);
        const double tm = tmul_at(max(xlen, wlen) * 8.0 * sb);
        const double est = nmul * (tm + 3.0 + No * Tn * c_unp_us) + ntile * ncg * (g.dw ? g.cin : 1) * xlen * c_pack_us;
        if (est < best.est) { best.est = est; best.sb = sb; best.Cg = Cg; best.Lt = Lt; best.No = No; best.Tn = Tn; best.nmul = nmul; best.ok = true; }
      }
    }
  }
  return best;
}

// RSA_OPT mask. With nothing set everything goes through the public mbedtls API: read/write_binary per multiply, weight operands
// rebuilt each time, a bias constant added to the whole product.
//   R_FASTIO  build operands straight into the big-integer limbs and read the product straight out of them (no read/write_binary, no sub_mpi)
//   R_DIRECT  drive the multiplier through its registers (mpi_hw.h), no mbedtls call at all. Implies limb-built operands and the borrow-chain unpack
//   R_PIPE    overlap (needs R_DIRECT): while the unit multiplies job j, the CPU unpacks job j-1 and builds the operands of job j+1
enum { R_FASTIO = 1, R_DIRECT = 8, R_PIPE = 16 };
static int g_ropt = 0;
static bool g_safe_read = false;   // read the product with the safe accessor, needed when the other core is running code

struct Timers { uint64_t xpack = 0, mul = 0, unpack = 0, epi = 0, wbuild = 0; long nmul = 0; };

// Writes sum_i sv[i] * 2^(8*SB*i) as bytes with the carry propagated. Returns true if the total is negative.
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
// Signed slots straight into X's limbs, negated in place if the total is negative. Replaces two read_binary calls and a sub_mpi.
static int mpi_from_slots(mbedtls_mpi* X, const int32_t* sv, int len, int sb) {
  const int nbytes = len * sb, nl = (nbytes + 3) / 4 + 1;
  int rc = mbedtls_mpi_grow(X, nl); if (rc) return rc;
  uint8_t* q = (uint8_t*)X->p; memset(q, 0, nl * 4);
  bool neg;
  switch (sb) {
    case 1: neg = slots_to_bytes<1, int32_t>(q, sv, len); break;
    case 2: neg = slots_to_bytes<2, int32_t>(q, sv, len); break;
    case 3: neg = slots_to_bytes<3, int32_t>(q, sv, len); break;
    default: neg = slots_to_bytes<4, int64_t>(q, sv, len); break;
  }
  if (neg) { int cr = 1; for (int i = 0; i < nbytes; i++) { const int t = (uint8_t)~q[i] + cr; q[i] = (uint8_t)t; cr = t >> 8; } }
  X->n = nl; X->s = neg ? -1 : 1; return 0;
}

// Borrow-chain unpack: reads slots [pos, pos+cnt) of the product as signed digits and adds them into a[] (negated if the product is negative).
// `from` is the first slot not seen yet, c is the borrow into it. Returns the borrow into slot pos+cnt.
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

// scratch space + builder for the weight operand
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

static inline int nz_words(const uint32_t* p, int n) { while (n > 1 && p[n - 1] == 0) n--; return n; }

// Direct driver path. Same packing and same results as run_packed, but every multiply goes through mpihw. One job = one multiply:
// (channel, tile, input-channel group, output group), in the same order as run_packed's loops. With pipe on, the CPU work for the
// neighboring jobs runs while the unit is busy, and Timers.mul only counts the CPU time spent loading, waiting and reading.
static int run_packed_hw(const Geo& g, const Cfg& c, const OpRec& o, const Params& P, const uint8_t* in, uint8_t* out, Timers& T, bool pipe) {
  const int sb = c.sb, Cg = c.Cg, Lt = c.Lt, No = c.No, Tn = c.Tn, Lp = g.PHp * g.PWp;
  const int xlen = Cg * Lt, w1 = (Cg - 1) * Lt + g.Kspan, wlenmax = (No - 1) * xlen + w1, prodmax = xlen + wlenmax;
  const int xl = (xlen * sb + 3) / 4 + 1, zw = (prodmax * sb + 3) / 4 + 1;
  const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout;
  const bool sx = o.in_signed, pooled = o.pool_h * o.pool_w > 1;
  const int PH = pooled ? g.OH / o.pool_h : 0, PW = pooled ? g.OW / o.pool_w : 0, npool = o.pool_h * o.pool_w;
  const long ntile = (g.Nflat + Tn - 1) / Tn; const int nchan_loop = g.dw ? g.cin : 1;
  const int lo = kws_out_lo(o), hi = kws_out_hi(o);
  int32_t* xs = sx ? (int32_t*)malloc(sizeof(int32_t) * xlen + 8) : nullptr;
  int32_t* acc = (int32_t*)malloc(sizeof(int32_t) * cout_n * Tn);
  uint16_t* psum = pooled ? (uint16_t*)calloc((size_t)PH * PW * g.cout, 2) : nullptr;
  uint32_t* zbuf[2] = {(uint32_t*)malloc(4 * (zw + 2)), (uint32_t*)malloc(4 * (zw + 2))};
  WScratch S; const bool sok = wscratch_alloc(S, wlenmax, sb);
  if ((sx && !xs) || !acc || (pooled && !psum) || !zbuf[0] || !zbuf[1] || !sok) {
    free(xs); free(acc); free(psum); free(zbuf[0]); free(zbuf[1]); wscratch_free(S); return -2; }
  mbedtls_mpi X, W; mbedtls_mpi_init(&X); mbedtls_mpi_init(&W);
  int rc = 0;
  if (!mpihw::acquire()) { rc = -3; }

  struct Job { int cl; long t; int cg0, o0; };
  auto next_job = [&](Job& j) -> bool {                              // false once the layer is done
    j.o0 += No;
    if (j.o0 >= cout_n) { j.o0 = 0; j.cg0 += Cg; if (j.cg0 >= cin_g) { j.cg0 = 0; if (++j.t >= ntile) { j.t = 0; j.cl++; } } }
    return j.cl < nchan_loop;
  };
  auto first_of_tile = [&](const Job& j) { return j.cg0 == 0 && j.o0 == 0; };
  auto last_of_tile = [&](const Job& j) { return j.cg0 + Cg >= cin_g && j.o0 + No >= cout_n; };
  auto prepare = [&](const Job& j) {                                 // builds job j's operands in RAM. X only changes when a new input group starts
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
    rc |= build_w(g, c, P, ch_base, j.cg0, cgn, j.o0, min(No, cout_n - j.o0), true, S, &W);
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
        if (g.dw) s[ch_base] += kws_rq(acc[i] + P.B[ch_base], P.M[ch_base], P.SH[ch_base], o.relu, 0, 0, hi);
        else for (int oc = 0; oc < g.cout; oc++) s[oc] += kws_rq(acc[(size_t)oc * Tn + i] + P.B[oc], P.M[oc], P.SH[oc], o.relu, 0, 0, hi);
        continue;
      }
      uint8_t* q = out + (size_t)(yo * g.OW + xo) * g.ostr;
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
      const int xw = nz_words(X.p, X.n), yw = nz_words(W.p, W.n), hw = (int)mpihw::hw_words(max(xw, yw));
      const int sgn = X.s * W.s;
      mpihw::load((const uint32_t*)X.p, xw, (const uint32_t*)W.p, yw, hw);
      mpihw::start(hw);
      T.mul += cyc() - t0; T.nmul++;
      Job nxt = cur; const bool has_nxt = next_job(nxt);
      if (pipe) {                                                    // this is the overlap: CPU work while the unit multiplies
        if (have_prev) { unpack(prevJ, zprev, sgn_prev); if (last_of_tile(prevJ)) epilogue(prevJ); }
        if (has_nxt) prepare(nxt);
      }
      t0 = cyc();
      if (!mpihw::wait()) { rc = -4; break; }
      const int rw = min(zw, 2 * hw); if (g_safe_read) mpihw::read_z(zcur, rw); else mpihw::read_z_fast(zcur, rw); for (int i = rw; i < zw + 2; i++) zcur[i] = 0;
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
    for (size_t pp = 0; pp < (size_t)PH * PW; pp++) for (int oc = 0; oc < g.cout; oc++) out[pp * g.ostr + oc] = (uint8_t)((psum[pp * g.cout + oc] + npool / 2) / npool);
    T.epi += cyc() - t0;
  }
  mbedtls_mpi_free(&X); mbedtls_mpi_free(&W);
  free(xs); free(acc); free(psum); free(zbuf[0]); free(zbuf[1]); wscratch_free(S);
  return rc;
}


// Runs one layer with the chosen packing, through mbedtls unless R_DIRECT is set. Output bytes match the CPU kernels exactly. Returns 0 on success.
// Signed activations get packed like the weights: X = Xpos - Xneg as one signed big integer, and the bias takes care of negative slots.
static int run_packed(const Geo& g, const Cfg& c, const OpRec& o, const Params& P, const uint8_t* in, uint8_t* out, Timers& T) {
  if (g_ropt & R_DIRECT) return run_packed_hw(g, c, o, P, in, out, T, g_ropt & R_PIPE);
  const bool fast = g_ropt & R_FASTIO;
  const int sb = c.sb, Cg = c.Cg, Lt = c.Lt, No = c.No, Tn = c.Tn, Lp = g.PHp * g.PWp;
  const int xlen = Cg * Lt, w1 = (Cg - 1) * Lt + g.Kspan, wlenmax = (No - 1) * xlen + w1, prodmax = xlen + wlenmax;
  const int half = 1 << (8 * sb - 1), xl = (xlen * sb + 3) / 4 + 1;
  const int cin_g = g.dw ? 1 : g.cin, cout_n = g.dw ? 1 : g.cout;
  const bool sx = o.in_signed, pooled = o.pool_h * o.pool_w > 1;
  const int PH = pooled ? g.OH / o.pool_h : 0, PW = pooled ? g.OW / o.pool_w : 0, npool = o.pool_h * o.pool_w;
  uint8_t* xb = (uint8_t*)malloc(xlen * sb + 8); uint8_t* xn = (sx && !fast) ? (uint8_t*)malloc(xlen * sb + 8) : nullptr;
  int32_t* xs = (sx && fast) ? (int32_t*)malloc(sizeof(int32_t) * xlen + 8) : nullptr;
  uint8_t* zb = fast ? nullptr : (uint8_t*)malloc(prodmax * sb + 16); uint8_t* bb = (uint8_t*)malloc(prodmax * sb + 8);
  int32_t* acc = (int32_t*)malloc(sizeof(int32_t) * cout_n * Tn);
  uint16_t* psum = pooled ? (uint16_t*)calloc((size_t)PH * PW * g.cout, 2) : nullptr;     // pool window sums
  WScratch S; const bool sok = wscratch_alloc(S, wlenmax, sb);
  if (!xb || (sx && !fast && !xn) || (sx && fast && !xs) || (!fast && !zb) || !bb || !acc || (pooled && !psum) || !sok) {
    free(xb); free(xn); free(xs); free(zb); free(bb); free(acc); free(psum); wscratch_free(S); return -2; }
  mbedtls_mpi X, Xn, W, Z, BIAS; mbedtls_mpi_init(&X); mbedtls_mpi_init(&Xn); mbedtls_mpi_init(&W); mbedtls_mpi_init(&Z); mbedtls_mpi_init(&BIAS);
  memset(bb, 0, prodmax * sb);
  for (int i = 0; i < prodmax; i++) for (int j = 0; j < sb; j++) bb[i * sb + j] = (j == sb - 1) ? 0x80 : 0;   // slot value 2^(8sb-1)
  mbedtls_mpi_read_binary_le(&BIAS, bb, prodmax * sb);
  int rc = 0;
  const long ntile = (g.Nflat + Tn - 1) / Tn;
  const int nchan_loop = g.dw ? g.cin : 1;
  const int lo = kws_out_lo(o), hi = kws_out_hi(o);

  for (int cl = 0; cl < nchan_loop; cl++) {                // depthwise: one channel at a time. dense: single pass
    const int ch_base = g.dw ? cl : 0;
    for (long t = 0; t < ntile; t++) {
      const int n0 = t * Tn, cnt = min(Tn, g.Nflat - n0);
      memset(acc, 0, sizeof(int32_t) * cout_n * Tn);
      for (int cg0 = 0; cg0 < cin_g; cg0 += Cg) {
        const int cgn = min(Cg, cin_g - cg0);
        // ---- pack x ----
        uint32_t t0 = cyc();
        uint8_t* xd = xb;                                                // with fast + unsigned the slots go right into the limbs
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
          // ---- weight operand, rebuilt for every multiply ----
          t0 = cyc();
          rc |= build_w(g, c, P, ch_base, cg0, cgn, o0, non, fast, S, &W);
          T.wbuild += cyc() - t0;
          // ---- multiply ----
          t0 = cyc();
          rc |= mbedtls_mpi_mul_mpi(&Z, &X, &W);
          T.mul += cyc() - t0; T.nmul++;
          // ---- unpack ----
          t0 = cyc();
          rc |= mbedtls_mpi_add_mpi(&Z, &Z, &BIAS);
          const uint8_t* zsrc;
          if (fast) zsrc = (const uint8_t*)Z.p;                  // limbs are little-endian, same as slot order
          else { memset(zb, 0, prodmax * sb + 16); rc |= mbedtls_mpi_write_binary_le(&Z, zb, (size_t)prodmax * sb); zsrc = zb; }
          for (int ol = 0; ol < non; ol++) {
            const uint8_t* src = zsrc + (size_t)(ol * xlen + (Cg - 1) * Lt + g.Kspan - 1) * sb; int32_t* a = acc + (size_t)(o0 + ol) * Tn;
            if (sb == 1) for (int i = 0; i < cnt; i++) a[i] += (int32_t)src[i] - half;
            else if (sb == 2) for (int i = 0; i < cnt; i++) a[i] += (int32_t)(src[2 * i] | (src[2 * i + 1] << 8)) - half;
            else if (sb == 3) for (int i = 0; i < cnt; i++) a[i] += (int32_t)(src[3 * i] | (src[3 * i + 1] << 8) | (src[3 * i + 2] << 16)) - half;
            else for (int i = 0; i < cnt; i++) a[i] += (int32_t)(src[4 * i] | (src[4 * i + 1] << 8) | (src[4 * i + 2] << 16) | ((uint32_t)src[4 * i + 3] << 24)) - half;
          }
          T.unpack += cyc() - t0;
        }
      }
      // ---- requant the finished tile ----
      uint32_t t0 = cyc();
      for (int i = 0; i < cnt; i++) {
        const int n = n0 + i, oy = n / g.PWp, ox = n % g.PWp;
        if (oy > g.PHp - g.kh || ox > g.PWp - g.kw || (oy % g.sh) || (ox % g.sw)) continue;
        const int yo = oy / g.sh, xo = ox / g.sw; if (yo >= g.OH || xo >= g.OW) continue;
        if (pooled) {                                         // same as the CPU kernels: requant to uint8 with no offset, average later
          const int py = yo / o.pool_h, px = xo / o.pool_w; if (py >= PH || px >= PW) continue;
          uint16_t* s = psum + (size_t)(py * PW + px) * g.cout;
          if (g.dw) s[ch_base] += kws_rq(acc[i] + P.B[ch_base], P.M[ch_base], P.SH[ch_base], o.relu, 0, 0, hi);
          else for (int oc = 0; oc < g.cout; oc++) s[oc] += kws_rq(acc[(size_t)oc * Tn + i] + P.B[oc], P.M[oc], P.SH[oc], o.relu, 0, 0, hi);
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
  free(xb); free(xn); free(xs); free(zb); free(bb); free(acc); free(psum); wscratch_free(S);
  return rc;
}

// ------------------------------------------------------------------------------------------------------------------------------
// K_RSA: every conv/fc layer the planner can pack runs on the accelerator with the model's real weights. Layers it can't pack, add, affine
// and gap+fc run on the CPU with K_OPT. RSA_OPT 0 is the slow starting point we measured everything against.
static const int E2E_MAXOPS = 96;
static int e2e_model = -1;
static Cfg e2e_cfg[E2E_MAXOPS];
static Timers e2e_T[E2E_MAXOPS];
static int h_nr[E2E_MAXOPS]; static Cfg h_cfg[E2E_MAXOPS]; static bool h_on[E2E_MAXOPS];
static int h_model = -1;                           // model the two-core plan was made for
struct HybT { int64_t rsa = 0, cpu = 0, wait = 0; };
static HybT h_T[E2E_MAXOPS];

void rsa_release() { e2e_model = -1; h_model = -1; }

double rsa_prepare(const Model& m) {                // planning happens before inference and isn't part of the latency
  if (e2e_model == m.idx) return 0;
  MHZ = getCpuFrequencyMhz();
  uint32_t t0 = cyc();
  if (g_ropt & R_DIRECT) measure_grid_hw(); else measure_grid();
  for (uint32_t li = 0; li < m.h->n_ops && li < (uint32_t)E2E_MAXOPS; li++) {
    const OpRec& o = m.ops[li]; e2e_cfg[li].ok = false;
    if (o.type != OP_CONV && o.type != OP_FC) continue;
    e2e_cfg[li] = plan_bounds(make_geo(o), kws_in_max(o), kws_w_max(o));
  }
  e2e_model = m.h->n_ops <= (uint32_t)E2E_MAXOPS ? m.idx : -1;
  rsa_reset_stats();
  return (cyc() - t0) / MHZ / 1000.0;
}
void rsa_reset_stats() { for (int i = 0; i < E2E_MAXOPS; i++) { e2e_T[i] = Timers(); h_T[i] = HybT(); } }
bool rsa_layer(const Model& m, int li, const uint8_t* in, uint8_t* out) {
  if (e2e_model != m.idx || li < 0 || li >= E2E_MAXOPS || !e2e_cfg[li].ok) return false;
  const OpRec& o = m.ops[li];
  return run_packed(make_geo(o), e2e_cfg[li], o, kws_params(m, o), in, out, e2e_T[li]) == 0;
}
void rsa_op_fields(int li, int reps, char* buf, size_t n) {
  if (e2e_model < 0 || li >= E2E_MAXOPS || !e2e_cfg[li].ok) { snprintf(buf, n, " rsa=0"); return; }
  const Cfg& c = e2e_cfg[li]; const Timers& T = e2e_T[li]; const double d = MHZ * max(1, reps);
  snprintf(buf, n, " rsa=1 sb=%d Cg=%d Lt=%d Tn=%d No=%d nmul=%ld xpack_us=%.1f wbuild_us=%.1f mul_us=%.1f unpack_us=%.1f epi_us=%.1f",
           c.sb, c.Cg, c.Lt, c.Tn, c.No, T.nmul / max(1, reps), T.xpack / d, T.wbuild / d, T.mul / d, T.unpack / d, T.epi / d);
}

// ------------------------------------------------------------------------------------------------------------------------------
// RSA_HW: for each operand size, checks the direct driver against mbedtls bit for bit and splits one multiply into load / compute / read.
// The plain-load read also gets checked on 200 random multiplies per size.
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
    if (!mpihw::acquire()) { Serial.printf("HW %d ACQUIRE-TIMEOUT\n", w * 32); mpihw::release(); continue; }
    const uint32_t hw = mpihw::hw_words(w);
    mpihw::load(a, w, b, w, hw); mpihw::start(hw);
    if (!mpihw::wait()) { Serial.printf("HW %d TIMEOUT\n", w * 32); mpihw::release(); continue; }
    mpihw::read_z(z, 2 * w);
    const bool ok = !memcmp(z, ref, w * 8);
    uint32_t tl = 0, tc = 0, tr = 0; const int R = 100;
    for (int r = 0; r < R; r++) {
      uint32_t u0 = cyc(); mpihw::load(a, w, b, w, hw); uint32_t u1 = cyc(); mpihw::start(hw); mpihw::wait(); uint32_t u2 = cyc(); mpihw::read_z(z, 2 * w); uint32_t u3 = cyc();
      tl += u1 - u0; tc += u2 - u1; tr += u3 - u2;
    }
    uint32_t tf = 0; for (int r = 0; r < R; r++) { mpihw::load(a, w, b, w, hw); mpihw::start(hw); mpihw::wait(); uint32_t u0 = cyc(); mpihw::read_z_fast(z, 2 * w); tf += cyc() - u0; }
    int fast_ok = 1;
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

// ------------------------------------------------------------------------------------------------------------------------------
// Two cores (K_HYB, K_CPU2). Output channels [0, nr) of a dense conv/fc layer run on the calling core: the accelerator for K_HYB, K_OPT for K_CPU2.
// Channels [nr, cout) run on a worker task on the other core with K_OPT. Both write different channels of the same output tensor.
// nr comes from the SPLIT command, the host picks it from measured speeds. Depthwise layers and the other ops stay on one core.
struct HybJob { const OpRec* o; Params P; const uint8_t* in; uint8_t* out; int c0, c1; volatile int done; int64_t us; };
static HybJob g_hj; static TaskHandle_t g_hw = nullptr;
static void hyb_worker(void*) {
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    const int64_t t0 = esp_timer_get_time();
    kws_run_conv_fc_range(*g_hj.o, g_hj.P, g_hj.in, g_hj.out, g_hj.c0, g_hj.c1);
    g_hj.us = esp_timer_get_time() - t0; g_hj.done = 1;
  }
}
void rsa_hyb_prepare(const Model& m, int kernel) {
  MHZ = getCpuFrequencyMhz();
  if (!g_hw) xTaskCreatePinnedToCore(hyb_worker, "hyb", 8192, nullptr, 2, &g_hw, 1 - xPortGetCoreID());
  if (kernel == K_HYB) measure_grid_hw();
  for (uint32_t li = 0; li < m.h->n_ops && li < (uint32_t)E2E_MAXOPS; li++) {
    const OpRec& o = m.ops[li]; h_on[li] = false; h_T[li] = HybT();
    if ((o.type != OP_CONV && o.type != OP_FC) || (o.flags & 1)) continue;
    int nr = h_nr[li] < 0 ? o.cout : min(h_nr[li], (int)o.cout); h_nr[li] = nr;
    if (kernel == K_HYB && nr > 0) { Geo g = make_geo(o); g.cout = nr; h_cfg[li] = plan_bounds(g, kws_in_max(o), kws_w_max(o)); if (!h_cfg[li].ok) { h_nr[li] = 0; } }
    h_on[li] = true;
  }
  h_model = m.idx;
}
bool rsa_hybrid_layer(const Model& m, int li, const uint8_t* in, uint8_t* out, int kernel) {
  if (h_model != m.idx || li < 0 || li >= E2E_MAXOPS || !h_on[li]) return false;
  const OpRec& o = m.ops[li]; const int cout = o.cout, nr = h_nr[li]; Params P = kws_params(m, o);
  HybT& H = h_T[li];
  if (nr < cout) { g_hj.o = &o; g_hj.P = P; g_hj.in = in; g_hj.out = out; g_hj.c0 = nr; g_hj.c1 = cout; g_hj.done = 0; xTaskNotifyGive(g_hw); }
  const int64_t t0 = esp_timer_get_time();
  if (nr > 0) {
    if (kernel == K_HYB) {
      Geo g = make_geo(o); g.cout = nr; g.ostr = cout; Timers T; g_safe_read = true;      // the other core is running, so no plain-load reads here
      const int rc = run_packed_hw(g, h_cfg[li], o, P, in, out, T, g_ropt & R_PIPE); g_safe_read = false;
      if (rc) kws_run_conv_fc_range(o, P, in, out, 0, nr);
    } else kws_run_conv_fc_range(o, P, in, out, 0, nr);
  }
  const int64_t t1 = esp_timer_get_time();
  if (nr < cout) { while (!g_hj.done) {} H.cpu += g_hj.us; }
  H.rsa += t1 - t0; H.wait += esp_timer_get_time() - t1;
  return true;
}
void rsa_hyb_fields(int li, int reps, char* buf, size_t n) {
  if (li >= E2E_MAXOPS || !h_on[li]) { snprintf(buf, n, " hyb=0"); return; }
  const double r = max(1, reps); snprintf(buf, n, " hyb=1 nr=%d side0_us=%.1f side1_us=%.1f wait_us=%.1f", h_nr[li], h_T[li].rsa / r, h_T[li].cpu / r, h_T[li].wait / r);
}

// ------------------------------------------------------------------------------------------------------------------------------
// Dense 1-D correlation y[n] = sum_k x[n+k] w[k] (x unsigned a-bit, w signed w-bit): the workload where nearly every slot product the multiplier computes is useful.
//   CPU plain : 4 outputs per pass, register-sliding window, all data in RAM, kernel in IRAM.
//   CPU packed: two outputs per 32-bit multiply (x[j] | x[j+1] << 16 times w[k]; needs K * (2^a - 1) * (2^(w-1) - 1) < 2^15).
//   Accelerator: overlap-add of full polynomial products. The taps (reversed) stay in the unit's X block; each block of B = K samples goes into the Y operand;
//   the product (B + K - 1 slots) is unpacked and added into the output at the block offset.
static void __attribute__((noinline, section(".iram1"))) fir_plain(const uint8_t* x, const int8_t* w, int K, int32_t* y, int n0, int n1) {
  int n = n0;
  for (; n + 3 < n1; n += 4) {
    const uint8_t* p = x + n; int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, x0 = p[0], x1 = p[1], x2 = p[2], x3;
    for (int k = 0; k < K; k += 4) {
      const int32_t w0 = w[k], w1 = w[k + 1], w2 = w[k + 2], w3 = w[k + 3];
      x3 = p[k + 3]; s0 += x0 * w0; s1 += x1 * w0; s2 += x2 * w0; s3 += x3 * w0;
      x0 = p[k + 4]; s0 += x1 * w1; s1 += x2 * w1; s2 += x3 * w1; s3 += x0 * w1;
      x1 = p[k + 5]; s0 += x2 * w2; s1 += x3 * w2; s2 += x0 * w2; s3 += x1 * w2;
      x2 = p[k + 6]; s0 += x3 * w3; s1 += x0 * w3; s2 += x1 * w3; s3 += x2 * w3;
    }
    y[n] = s0; y[n + 1] = s1; y[n + 2] = s2; y[n + 3] = s3;
  }
  for (; n < n1; n++) { int32_t s = 0; for (int k = 0; k < K; k++) s += x[n + k] * w[k]; y[n] = s; }
}
static void __attribute__((noinline, section(".iram1"))) fir_swar(const uint32_t* xp, const int8_t* w, int K, int32_t* y, int n0, int n1, const uint8_t* x) {
  int n = n0;
  for (; n + 3 < n1; n += 4) {
    const uint32_t* p = xp + n; int32_t s0 = 0, s1 = 0; uint32_t xa = p[0], xb = p[1], xc, xd;
    for (int k = 0; k < K; k += 2) {
      const int32_t w0 = w[k], w1 = w[k + 1]; xc = p[k + 2]; xd = p[k + 3];
      s0 += (int32_t)(xa * w0) + (int32_t)(xb * w1); s1 += (int32_t)(xc * w0) + (int32_t)(xd * w1); xa = xc; xb = xd;
    }
    const int32_t a0 = (int16_t)s0, a1 = (int16_t)s1;
    y[n] = a0; y[n + 1] = (s0 - a0) >> 16; y[n + 2] = a1; y[n + 3] = (s1 - a1) >> 16;
  }
  for (; n < n1; n++) { int32_t s = 0; for (int k = 0; k < K; k++) s += x[n + k] * w[k]; y[n] = s; }
}
struct FirCpu { int mode; const uint8_t* x; const uint32_t* xp; const int8_t* w; int K; int32_t* y; int n0, n1; volatile int done; int64_t us; };
static void fir_cpu_run(FirCpu* f) { if (f->mode == 0) fir_plain(f->x, f->w, f->K, f->y, f->n0, f->n1); else fir_swar(f->xp, f->w, f->K, f->y, f->n0, f->n1, f->x); }
static void fir_cpu_task(void* a) { FirCpu* f = (FirCpu*)a; int64_t t0 = esp_timer_get_time(); fir_cpu_run(f); f->us = esp_timer_get_time() - t0; f->done = 1; vTaskDelete(NULL); }
// run [n0, n1) on this core and [m, n1) split off to the other core when two == true
static int64_t fir_cpu(int mode, const uint8_t* x, const uint32_t* xp, const int8_t* w, int K, int32_t* y, int n0, int n1, bool two) {
  int64_t t0 = esp_timer_get_time();
  if (!two) { FirCpu f{mode, x, xp, w, K, y, n0, n1, 0, 0}; fir_cpu_run(&f); return esp_timer_get_time() - t0; }
  const int m = n0 + ((n1 - n0) / 2) / 4 * 4; FirCpu f{mode, x, xp, w, K, y, m, n1, 0, 0};
  xTaskCreatePinnedToCore(fir_cpu_task, "fir", 4096, &f, 3, NULL, 1 - xPortGetCoreID());
  FirCpu g{mode, x, xp, w, K, y, n0, m, 0, 0}; fir_cpu_run(&g); while (!f.done) {}
  return esp_timer_get_time() - t0;
}
// accelerator: y[0, nOut) from x[0, nOut + K - 1). s = slot bits (8 / 16 / 24 / 32). Returns false if it does not fit.
static bool fir_acc(const uint8_t* x, int nOut, const int8_t* w, int K, int s, int32_t* y, bool safe, int64_t* us_core) {
  const int sb = s / 8, B = K, xlen = nOut + K - 1, nblk = (xlen + B - 1) / B, nslots = B + K - 1;
  const int ww = (K * s + 31) / 32, yw = (B * s + 31) / 32, hw = (int)mpihw::hw_words(max(ww, yw));
  if (K * s > 2048 || hw > 64 || sb < 1 || sb > 4) return false;
  int32_t* ws = (int32_t*)malloc(4 * K); int32_t* acc = (int32_t*)calloc((size_t)nblk * B + K + 2, 4);
  uint32_t* yb[2] = {(uint32_t*)malloc(4 * (yw + 2)), (uint32_t*)malloc(4 * (yw + 2))}; uint32_t* zb[2] = {(uint32_t*)malloc(4 * (2 * hw + 2)), (uint32_t*)malloc(4 * (2 * hw + 2))};
  mbedtls_mpi Wm; mbedtls_mpi_init(&Wm); bool ok = ws && acc && yb[0] && yb[1] && zb[0] && zb[1];
  if (ok) { for (int j = 0; j < K; j++) ws[j] = w[K - 1 - j]; ok = mpi_from_slots(&Wm, ws, K, sb) == 0; }
  if (ok && !mpihw::acquire()) ok = false;
  if (ok) {
    const int sgn = Wm.s, xw = nz_words(Wm.p, Wm.n), rw = min(2 * hw, (nslots * sb + 3) / 4 + 1);
    auto build = [&](int j, uint32_t* buf) { memset(buf, 0, 4 * (yw + 2)); uint8_t* b = (uint8_t*)buf; for (int i = 0; i < B; i++) { const int idx = j * B + i; if (idx < xlen) b[i * sb] = x[idx]; } };
    auto unpack = [&](int j, const uint32_t* z) {
      int32_t* a = acc + (size_t)j * B; const uint8_t* q = (const uint8_t*)z;
      if (sb == 2) sd_run<2>(q, 0, 0, nslots, a, sgn, 0); else if (sb == 3) sd_run<3>(q, 0, 0, nslots, a, sgn, 0); else if (sb == 4) sd_run<4>(q, 0, 0, nslots, a, sgn, 0); else sd_run<1>(q, 0, 0, nslots, a, sgn, 0);
    };
    int64_t t0 = esp_timer_get_time();
    mpihw::load_x(Wm.p, xw, hw);
    build(0, yb[0]); int cur = 0;
    for (int j = 0; j < nblk && ok; j++) {
      mpihw::load_zy(yb[cur], yw, hw); mpihw::start(hw);
      if (j > 0) unpack(j - 1, zb[cur ^ 1]);
      if (j + 1 < nblk) build(j + 1, yb[cur ^ 1]);
      if (!mpihw::wait()) { ok = false; break; }
      if (safe) mpihw::read_z(zb[cur], rw); else mpihw::read_z_fast(zb[cur], rw);
      for (int i = rw; i < 2 * hw + 2; i++) zb[cur][i] = 0;
      cur ^= 1;
    }
    if (ok) unpack(nblk - 1, zb[cur ^ 1]);
    if (us_core) *us_core = esp_timer_get_time() - t0;
    mpihw::release();
    if (ok) for (int n = 0; n < nOut; n++) y[n] = acc[n + K - 1];
  }
  mbedtls_mpi_free(&Wm); free(ws); free(acc); free(yb[0]); free(yb[1]); free(zb[0]); free(zb[1]);
  return ok;
}
static void rsa_fir(int ab, int wb, int K, int L) {
  const int amax = (1 << ab) - 1, wmax = (1 << (wb - 1)) - 1, nOut = L - K + 1;
  if (K % 4 || K < 8 || nOut < 8) { Serial.println("ERR fir: K must be a multiple of 4, >= 8, L > K"); Serial.println("END"); return; }
  int s = 0; for (int c : {8, 16, 24, 32}) if ((double)K * amax * wmax < (double)(1u << (c - 1)) && K * c <= 2048) { s = c; break; }
  const bool swar_ok = (double)K * amax * wmax < 32768.0;
  uint8_t* x = (uint8_t*)malloc(L + 8); int8_t* w = (int8_t*)malloc(K + 8); uint32_t* xp = (uint32_t*)malloc(4 * (L + 8));
  int32_t* y0 = (int32_t*)malloc(4 * (nOut + 8)); int32_t* y1 = (int32_t*)malloc(4 * (nOut + 8));
  if (!x || !w || !xp || !y0 || !y1) { Serial.println("ERR fir: oom"); Serial.println("END"); free(x); free(w); free(xp); free(y0); free(y1); return; }
  for (int i = 0; i < L; i++) x[i] = rnd() % (amax + 1);
  for (int k = 0; k < K; k++) w[k] = (int)(rnd() % (2 * wmax + 1)) - wmax;
  memset(x + L, 0, 8);
  for (int j = 0; j < L; j++) xp[j] = x[j] | ((uint32_t)x[j + 1] << 16);
  const double macs = (double)nOut * K; const int R = 3;
  auto best = [&](const std::function<int64_t()>& f) { int64_t b = 1LL << 60; for (int r = 0; r < R; r++) { int64_t t = f(); if (t < b) b = t; } return b; };
  const int64_t p1 = best([&] { return fir_cpu(0, x, xp, w, K, y0, 0, nOut, false); });
  const int64_t p2 = best([&] { return fir_cpu(0, x, xp, w, K, y1, 0, nOut, true); }); const bool p2ok = !memcmp(y0, y1, 4 * nOut);
  int64_t w1 = 0, w2 = 0; bool wok = false;
  if (swar_ok) {
    w1 = best([&] { return fir_cpu(1, x, xp, w, K, y1, 0, nOut, false); }); wok = !memcmp(y0, y1, 4 * nOut);
    w2 = best([&] { return fir_cpu(1, x, xp, w, K, y1, 0, nOut, true); }); wok = wok && !memcmp(y0, y1, 4 * nOut);
  }
  int64_t ta = 0; bool aok = false, afit = s != 0;
  if (afit) { fir_acc(x, nOut, w, K, s, y1, false, nullptr); aok = true; ta = 1LL << 60;
    for (int r = 0; r < R; r++) { int64_t t; memset(y1, 0, 4 * nOut); if (!fir_acc(x, nOut, w, K, s, y1, false, &t)) { aok = false; break; } if (t < ta) ta = t; }
    aok = aok && !memcmp(y0, y1, 4 * nOut); }
  Serial.printf("FIR a=%d w=%d K=%d L=%d nout=%d macs=%.0f slot_bits=%d plain1_us=%lld plain2_us=%lld plain2_ok=%d swar_ok=%d swar1_us=%lld swar2_us=%lld swar_exact=%d acc_us=%lld acc_exact=%d\n",
                ab, wb, K, L, nOut, macs, s, (long long)p1, (long long)p2, (int)p2ok, (int)swar_ok, (long long)w1, (long long)w2, (int)wok, (long long)(afit ? ta : 0), (int)aok);
  Serial.println("END"); free(x); free(w); free(xp); free(y0); free(y1);
}


// FIR_CLIPS: the same 128-tap filter on real audio. The host sends the taps (int8) as one frame, then n clips of L = 16000 samples (4-bit, one per byte).
// Each clip is filtered in chunks of CH outputs with the plain CPU kernel, the packed CPU kernel (1 and 2 cores) and the accelerator, and every result is
// compared exactly. The times are wall clock per clip and include the accelerator's weight build and acquire for every chunk (they are not cached).
// The host checks the accelerator output independently: sum of y, and the sum of y * (n % 251 + 1).
void rsa_fir_clips(int K, int n, bool (*frame)(uint8_t*, size_t)) {
  const int L = 16000, nOut = L - K + 1, CH = 3969, s = 16;
  if (K % 4 || K < 8 || K > 128) { Serial.println("ERR fir_clips: K must be a multiple of 4 in 8..128"); return; }
  uint8_t* x = (uint8_t*)malloc(L + 16 + 2); int8_t* w = (int8_t*)malloc(K + 8 + 2); uint32_t* xp = (uint32_t*)malloc(4 * (CH + K + 16));
  int32_t* ya = (int32_t*)malloc(4 * (CH + 8)); int32_t* yb = (int32_t*)malloc(4 * (CH + 8));
  if (!x || !w || !xp || !ya || !yb) { Serial.println("ERR fir_clips: oom"); free(x); free(w); free(xp); free(ya); free(yb); return; }
  Serial.println("READY");
  if (!frame((uint8_t*)w, K)) { Serial.println("ERR fir_clips: filter frame"); free(x); free(w); free(xp); free(ya); free(yb); return; }
  for (int c = 0; c < n; c++) {
    if (!frame(x, L)) { Serial.printf("ERR fir_clips: clip %d frame\n", c); break; }
    memset(x + L, 0, 16);
    int64_t t_p1 = 0, t_s1 = 0, t_s2 = 0, t_a = 0, sum = 0, sumw = 0; bool ok = true;
    for (int off = 0; off < nOut; off += CH) {
      const int m = min(CH, nOut - off); const uint8_t* xs = x + off;
      t_p1 += fir_cpu(0, xs, nullptr, w, K, yb, 0, m, false);
      int64_t t0 = esp_timer_get_time();
      for (int j = 0; j < m + K + 3; j++) xp[j] = xs[j] | ((uint32_t)xs[j + 1] << 16);
      const int64_t tx = esp_timer_get_time() - t0;
      memcpy(ya, yb, 4 * m);                                    // yb = reference (plain kernel)
      t_s1 += tx + fir_cpu(1, xs, xp, w, K, yb, 0, m, false); ok = ok && !memcmp(ya, yb, 4 * m);
      t_s2 += tx + fir_cpu(1, xs, xp, w, K, yb, 0, m, true);  ok = ok && !memcmp(ya, yb, 4 * m);
      memset(yb, 0, 4 * m); t0 = esp_timer_get_time();
      const bool aok = fir_acc(xs, m, w, K, s, yb, false, nullptr);
      t_a += esp_timer_get_time() - t0; ok = ok && aok && !memcmp(ya, yb, 4 * m);
      for (int i = 0; i < m; i++) { sum += yb[i]; sumw += (int64_t)yb[i] * ((off + i) % 251 + 1); }
    }
    Serial.printf("FC %d plain1_us=%lld swar1_us=%lld swar2_us=%lld acc_us=%lld ok=%d sum=%lld sumw=%lld\n", c, (long long)t_p1, (long long)t_s1, (long long)t_s2, (long long)t_a, (int)ok, (long long)sum, (long long)sumw);
  }
  Serial.println("END"); free(x); free(w); free(xp); free(ya); free(yb);
}

// ------------------------------------------------------------------------------------------------------------------------------
// Long-filter layer inside a model: conv with 1 input channel, K >= 32 taps, stride 1, no padding, unsigned input, 4-bit weights, average pool after the ReLU.
// The same output as conv_opt, but the accumulators come from the FIR kernels: CPU (packed lanes, 1 or 2 cores) or the accelerator (FIR_ACC 1).
// Needs input samples <= 15 and |weights| <= 7, so the K-tap sums fit a 16-bit slot. The input range is checked on every call and the layer falls back
// to the generic conv if it does not hold.
static int g_fir_acc = 0;
bool kws_fir_op(const OpRec& o) {
  return o.type == OP_CONV && !(o.flags & 1) && o.groups == 1 && o.cin == 1 && o.kh == 1 && o.sh == 1 && o.sw == 1 && o.ph == 0 && o.pw == 0 && !o.in_signed &&
         o.pool_h == 1 && o.pool_w > 1 && o.kw >= 32 && o.kw <= 128 && o.kw % 4 == 0 && o.r1 > 0 && o.r1 <= 7 && o.ow >= o.pool_w;
}
bool rsa_fir_layer(const Model& m, const OpRec& o, const uint8_t* in, uint8_t* out, int kernel) {
  if (kernel == K_NAIVE || !kws_fir_op(o)) return false;
  const int K = o.kw, C = o.cout, P = o.pool_w, PW = o.ow / P, need = PW * P, hi = kws_out_hi(o), s = 16;
  if ((double)K * 15 * o.r1 >= 32768.0) return false;
  for (int i = 0; i < o.iw; i++) if (in[i] > 15) return false;
  const bool acc = g_fir_acc != 0, two = kernel == K_CPU2 || kernel == K_HYB;
  const int CH = max(P, (3840 / P) * P);
  const Params pr = kws_params(m, o);
  uint32_t* xp = (uint32_t*)malloc(4 * (CH + K + 16)); int32_t* y = (int32_t*)malloc(4 * (CH + 8)); int32_t* sum = (int32_t*)calloc((size_t)PW * C, 4);
  bool ok = xp && y && sum;
  for (int off = 0; ok && off < need; off += CH) {
    const int n = min(CH, need - off); const uint8_t* xs = in + off;
    if (!acc) for (int j = 0; j < n + K + 3; j++) xp[j] = xs[j] | ((uint32_t)xs[j + 1] << 16);
    for (int c = 0; c < C && ok; c++) {
      const int8_t* w = pr.W + (size_t)c * K;
      if (acc) ok = fir_acc(xs, n, w, K, s, y, false, nullptr); else fir_cpu(1, xs, xp, w, K, y, 0, n, two);
      if (!ok) break;
      for (int i = 0; i < n; i++) sum[(size_t)((off + i) / P) * C + c] += kws_rq(y[i] + pr.B[c], pr.M[c], pr.SH[c], o.relu, 0, 0, hi);
    }
  }
  if (ok) for (int i = 0; i < PW * C; i++) out[i] = (uint8_t)((sum[i] + P / 2) / P);
  free(xp); free(y); free(sum);
  return ok;
}

// ------------------------------------------------------------------------------------------------------------------------------
// Energy mode. The board has no current sensor, so for the energy runs the ESP32 is powered from the Raspberry Pi's 3.3 V header pin
// (USB unplugged) and the Pi reads its own 3V3 rail current (vcgencmd pmic_read_adc 3V3_SYS_A). With no serial link the board runs a fixed
// schedule on its own: idle, then each workload for EN_ACT_MS, with EN_IDLE_MS of idle between, round after round until power is cut.
// The timeline (start of each phase in ms since boot, its length, and how many clips or inferences it ran) is saved to NVS after every round,
// so ENERGY_REPORT can print it once USB is back. ENERGY_DRY runs one round over USB and prints the same lines.
//   ENERGY_ON | ENERGY_OFF   arm / disarm the mode at boot (NVS flag)      ENERGY_DRY   one round over USB      ENERGY_REPORT   saved timeline
#include <Preferences.h>
#include "energy_clip.h"
#if __has_include("energy_mfcc.h")
#include "energy_mfcc.h"          // schedule 2 (original networks): generated by benchmark/host/make_energy_header.py
#define HAVE_ENM 1
#endif
enum { EP_IDLE, EP_FIR_CPU2, EP_FIR_ACC, EP_FIR_CPU1, EP_TC8_CPU2, EP_TC8_ACC2, EP_TC8_CPU1, EP_TC8_ACC1, EP_TC8_ACCALL, EP_N };
static const char* EPN[EP_N] = {"idle", "fir_cpu2", "fir_acc", "fir_cpu1", "tc8_cpu2", "tc8_acc_cpu2", "tc8_cpu1", "tc8_acc_cpu1", "tc8_acc_all"};
static const uint32_t EN_ACT_MS = 8000, EN_IDLE_MS = 4000, EN_FIRST_IDLE_MS = 10000;
struct EnRec { uint32_t start_ms, dur_ms, iters; uint8_t phase, round, ok, pad; };
static const int EN_MAXREC = 128;
static int g_en_sched = 0;                           // 0: filter + tc8 phases; 1: every model, CPU on 2 cores vs filter on the accelerator + 2 cores
static const char* ENM_SET[2] = {"cpu2", "acc_cpu2"};
static const char* ENO_SET[4] = {"cpu1", "cpu2", "hyb", "rsa"};   // schedule 2 setups
static EnRec g_en[EN_MAXREC]; static int g_en_n = 0;

static bool en_off_requested() {                      // between phases: a USB host can stop the mode with ENERGY_OFF
  while (Serial.available()) {
    String l = Serial.readStringUntil('\n'); l.trim();
    if (l == "ENERGY_OFF") { Preferences p; p.begin("energy", false); p.putBool("on", false); p.end(); Serial.println("ENERGY 0"); Serial.println("END"); return true; }
  }
  return false;
}
static bool en_idle(uint32_t ms) {
  const uint32_t t0 = millis();
  while (millis() - t0 < ms) { vTaskDelay(pdMS_TO_TICKS(50)); if (en_off_requested()) return false; }
  return true;
}
// one clip through the 128-tap 4-bit filter, in the same chunks as FIR_CLIPS; mode 0 packed CPU on two cores, 1 accelerator, 2 packed CPU on one core
static bool en_fir_clip(int mode, const uint8_t* x, const int8_t* w, uint32_t* xp, int32_t* y) {
  const int K = 128, nOut = 16000 - K + 1, CH = 3969; bool ok = true;
  for (int off = 0; off < nOut && ok; off += CH) {
    const int m = min(CH, nOut - off); const uint8_t* xs = x + off;
    if (mode == 1) ok = fir_acc(xs, m, w, K, 16, y, false, nullptr);
    else { for (int j = 0; j < m + K + 3; j++) xp[j] = xs[j] | ((uint32_t)xs[j + 1] << 16); fir_cpu(1, xs, xp, w, K, y, 0, m, mode == 0); }
  }
  return ok;
}
// the same setups as run_rawtc.py: kernel, FIR_ACC, RSA_OPT mask and (two cores) the SPLIT rule it sends
// split: for K_HYB, the per-layer split run_hybrid.py ended with (else the two-core half split, as for K_CPU2)
static void en_setup(const Model& m, int kernel, int facc, int ropt, const int16_t (*split)[2] = nullptr, int n_split = 0) {
  g_ropt = ropt; rsa_release(); g_fir_acc = facc;
  for (int i = 0; i < E2E_MAXOPS; i++) h_nr[i] = -1;
  if (split) { for (int i = 0; i < n_split; i++) if (split[i][0] >= 0 && split[i][0] < E2E_MAXOPS) h_nr[split[i][0]] = split[i][1]; rsa_hyb_prepare(m, kernel); }
  else if (kernel == K_CPU2 || kernel == K_HYB) {
    for (uint32_t li = 0; li < m.h->n_ops && li < (uint32_t)E2E_MAXOPS; li++) {
      const OpRec& o = m.ops[li];
      if ((o.type == OP_CONV || o.type == OP_FC) && !(o.flags & 1) && !(o.type == OP_CONV && o.kw >= 32 && o.cin == 1)) h_nr[li] = min((int)o.cout, ((o.cout + 3) / 4) * 2);
    }
    rsa_hyb_prepare(m, kernel);
  }
  if (kernel == K_RSA) rsa_prepare(m);
}
static void en_save() { Preferences p; p.begin("energy", false); p.putInt("n", g_en_n); p.putBytes("log", g_en, sizeof(EnRec) * g_en_n); p.end(); }
static void en_print(const EnRec& r) {
  char name[40]; Model pm;
  if (r.phase >= 200) snprintf(name, sizeof name, "%s_%s", kws_model_get((r.phase - 200) / 4, &pm) ? pm.key : "?", ENO_SET[(r.phase - 200) % 4]);
  else if (r.phase >= 100) snprintf(name, sizeof name, "%s_%s", kws_model_get((r.phase - 100) / 2, &pm) ? pm.key : "?", ENM_SET[(r.phase - 100) % 2]);
  else snprintf(name, sizeof name, "%s", EPN[r.phase]);
  Serial.printf("E round=%d phase=%s start_ms=%u dur_ms=%u iters=%u per_us=%.1f ok=%d\n", r.round, name, r.start_ms, r.dur_ms, r.iters,
                r.iters ? 1000.0 * r.dur_ms / r.iters : 0.0, r.ok);
}
static void en_record(EnRec rec) {
  if (g_en_n < EN_MAXREC) g_en[g_en_n++] = rec; else { memmove(g_en, g_en + 1, sizeof(EnRec) * (EN_MAXREC - 1)); g_en[EN_MAXREC - 1] = rec; }
  en_print(rec);
}
// rounds < 0: until power is cut (or ENERGY_OFF)
static void rsa_energy(int rounds) {
  uint8_t* x = (uint8_t*)malloc(16000 + 16); int8_t* w = (int8_t*)malloc(128 + 8); uint32_t* xp = (uint32_t*)malloc(4 * (3969 + 128 + 16));
  int32_t* y = (int32_t*)malloc(4 * (3969 + 8)); int32_t* y2 = (int32_t*)malloc(4 * (3969 + 8));
  if (!x || !w || !xp || !y || !y2) { Serial.println("ERR energy: oom"); Serial.println("END"); return; }
  memcpy(x, ENERGY_CLIP, 16000); memset(x + 16000, 0, 16);
  rs = 12345; for (int k = 0; k < 128; k++) w[k] = (int)(rnd() % 15) - 7;
  int mi = -1; Model m;
  for (int i = 0; i < kws_model_count(); i++) if (kws_model_get(i, &m) && !strcmp(m.key, "tc8")) { mi = i; break; }
  uint8_t* arena = mi >= 0 ? (uint8_t*)heap_caps_malloc(m.h->arena + 16, MALLOC_CAP_8BIT) : nullptr;
  g_en_n = 0;
  if (!en_idle(EN_FIRST_IDLE_MS)) return;
  for (int r = 0; rounds < 0 || r < rounds; r++) {
    for (int ph = 0; ph < EP_N; ph++) {
      if (ph == EP_IDLE) continue;
      const bool model = ph >= EP_TC8_CPU2;
      if (model && !arena) continue;
      if (model) {
        const int kern = (ph == EP_TC8_CPU2 || ph == EP_TC8_ACC2) ? K_CPU2 : ph == EP_TC8_ACCALL ? K_RSA : K_OPT;
        const int facc = (ph == EP_TC8_ACC2 || ph == EP_TC8_ACC1 || ph == EP_TC8_ACCALL) ? 1 : 0;
        en_setup(m, kern, facc, ph == EP_TC8_ACCALL ? 24 : 0);
      }
      EnRec rec{(uint32_t)millis(), 0, 0, (uint8_t)ph, (uint8_t)r, 1, 0};
      const int64_t t0 = esp_timer_get_time();
      do {
        if (model) {
          const int kern = (ph == EP_TC8_CPU2 || ph == EP_TC8_ACC2) ? K_CPU2 : ph == EP_TC8_ACCALL ? K_RSA : K_OPT;
          kws_infer(m, kern, (const int8_t*)x, arena, nullptr);
        } else {
          const int mode = ph == EP_FIR_CPU2 ? 0 : ph == EP_FIR_ACC ? 1 : 2;
          if (!en_fir_clip(mode, x, w, xp, y)) rec.ok = 0;
        }
        rec.iters++;
      } while (esp_timer_get_time() - t0 < (int64_t)EN_ACT_MS * 1000);
      rec.dur_ms = (uint32_t)((esp_timer_get_time() - t0) / 1000);
      if (!model) {                                   // the last chunk: accelerator and CPU results must agree
        const int K = 128, off = 3 * 3969, mm = 16000 - K + 1 - off;      // 4 chunks of 3969: the last one starts at 11907
        fir_acc(x + off, mm, w, K, 16, y, false, nullptr);
        for (int j = 0; j < mm + K + 3; j++) xp[j] = x[off + j] | ((uint32_t)x[off + j + 1] << 16);
        fir_cpu(1, x + off, xp, w, K, y2, 0, mm, false);
        if (memcmp(y, y2, 4 * mm)) rec.ok = 0;
      }
      if (model) { g_fir_acc = 0; g_ropt = 0; rsa_release(); }
      en_record(rec);
      if (!en_idle(EN_IDLE_MS)) { free(x); free(w); free(xp); free(y); free(y2); if (arena) heap_caps_free(arena); return; }
    }
    en_save();
  }
  Serial.println("END"); free(x); free(w); free(xp); free(y); free(y2); if (arena) heap_caps_free(arena);
}
// schedule 1: every model on the first real clip, whole inference (filter front end included). Phase 100 + 2*model + setup,
// setup 0 = CPU kernel on two cores, 1 = filter on the accelerator + body on two cores (the same SPLIT rule as run_rawtc.py)
static void rsa_energy_models(int rounds) {
  uint8_t* x = (uint8_t*)malloc(16000 + 16); if (!x) { Serial.println("ERR energy: oom"); Serial.println("END"); return; }
  memcpy(x, ENERGY_CLIP, 16000); memset(x + 16000, 0, 16);
  g_en_n = 0;
  if (!en_idle(EN_FIRST_IDLE_MS)) { free(x); return; }
  for (int r = 0; rounds < 0 || r < rounds; r++) {
    for (int mi = 0; mi < kws_model_count(); mi++) {
      Model m; if (!kws_model_get(mi, &m) || m.h->in_n != 16000) continue;
      uint8_t* arena = (uint8_t*)heap_caps_malloc(m.h->arena + 16, MALLOC_CAP_8BIT);
      if (!arena) { Serial.printf("ERR energy: arena %s\n", m.key); continue; }
      int ref = -1;
      for (int st = 0; st < 2; st++) {
        en_setup(m, K_CPU2, st, 0);
        EnRec rec{(uint32_t)millis(), 0, 0, (uint8_t)(100 + 2 * mi + st), (uint8_t)r, 1, 0};
        const int64_t t0 = esp_timer_get_time();
        do {
          const int pred = kws_infer(m, K_CPU2, (const int8_t*)x, arena, nullptr);
          if (ref < 0) ref = pred; else if (pred != ref) rec.ok = 0;      // both setups must give the same class
          rec.iters++;
        } while (esp_timer_get_time() - t0 < (int64_t)EN_ACT_MS * 1000);
        rec.dur_ms = (uint32_t)((esp_timer_get_time() - t0) / 1000);
        g_fir_acc = 0; g_ropt = 0; rsa_release();
        en_record(rec);
        if (!en_idle(EN_IDLE_MS)) { heap_caps_free(arena); free(x); return; }
      }
      heap_caps_free(arena);
    }
    en_save();
  }
  Serial.println("END"); free(x);
}
// schedule 2: the ten original int8 networks on their first board clip: one core, two cores, accelerator + CPU (split from run_hybrid.py),
// and the accelerator path (driver + overlap). Phase 200 + 4*model + setup. Needs energy_mfcc.h and the int8 models in the firmware.
static void rsa_energy_mfcc(int rounds) {
#ifdef HAVE_ENM
  g_en_n = 0;
  if (!en_idle(EN_FIRST_IDLE_MS)) return;
  for (int r = 0; rounds < 0 || r < rounds; r++) {
    for (int mi = 0; mi < kws_model_count(); mi++) {
      Model m; if (!kws_model_get(mi, &m)) continue;
      const EnMfcc* e = nullptr; for (const EnMfcc& c : ENM) if (!strcmp(c.key, m.key)) e = &c;
      if (!e || e->in_n != m.h->in_n) { Serial.printf("ERR energy: no input for %s\n", m.key); continue; }
      uint8_t* arena = (uint8_t*)heap_caps_malloc(m.h->arena + 16, MALLOC_CAP_8BIT);
      if (!arena) { Serial.printf("ERR energy: arena %s\n", m.key); continue; }
      int ref = -1;
      for (int st = 0; st < 4; st++) {
        const int kern = st == 0 ? K_OPT : st == 1 ? K_CPU2 : st == 2 ? K_HYB : K_RSA;
        if (st == 2) en_setup(m, kern, 0, 24, e->split, e->n_split); else en_setup(m, kern, 0, st >= 2 ? 24 : 0);
        EnRec rec{(uint32_t)millis(), 0, 0, (uint8_t)(200 + 4 * mi + st), (uint8_t)r, 1, 0};
        const int64_t t0 = esp_timer_get_time();
        do {
          const int pred = kws_infer(m, kern, e->x, arena, nullptr);
          if (ref < 0) ref = pred; else if (pred != ref) rec.ok = 0;      // all four setups must give the same class
          rec.iters++;
        } while (esp_timer_get_time() - t0 < (int64_t)EN_ACT_MS * 1000);
        rec.dur_ms = (uint32_t)((esp_timer_get_time() - t0) / 1000);
        g_fir_acc = 0; g_ropt = 0; rsa_release();
        en_record(rec);
        if (!en_idle(EN_IDLE_MS)) { heap_caps_free(arena); return; }
      }
      heap_caps_free(arena);
    }
    en_save();
  }
  Serial.println("END");
#else
  Serial.println("ERR energy: built without energy_mfcc.h"); Serial.println("END");
#endif
}
void rsa_energy_boot() {
  Preferences p; p.begin("energy", true); const bool on = p.getBool("on", false); g_en_sched = p.getInt("sched", 0); p.end();
  if (!on) return;
  Serial.printf("ENERGY mode: running schedule %d (send ENERGY_OFF to stop) ms=%u\n", g_en_sched, (unsigned)millis());
  if (g_en_sched == 2) rsa_energy_mfcc(-1); else if (g_en_sched == 1) rsa_energy_models(-1); else rsa_energy(-1);
}

bool rsa_command(const String& line) {
  MHZ = getCpuFrequencyMhz();
  if (line == "ENERGY_ON" || line == "ENERGY_ON_MODELS" || line == "ENERGY_ON_MFCC" || line == "ENERGY_OFF") {
    const bool on = line != "ENERGY_OFF";
    Preferences p; p.begin("energy", false); p.putBool("on", on); if (on) p.putInt("sched", line == "ENERGY_ON_MFCC" ? 2 : line == "ENERGY_ON_MODELS"); p.end();
    Serial.printf("ENERGY %d\nEND\n", on); return true;
  }
  if (line == "ENERGY_DRY") { rsa_energy(1); return true; }
  if (line == "ENERGY_DRY_MODELS") { rsa_energy_models(1); return true; }
  if (line == "ENERGY_DRY_MFCC") { rsa_energy_mfcc(1); return true; }
  if (line == "ENERGY_REPORT") {
    Preferences p; p.begin("energy", true); const int n = min(p.getInt("n", 0), EN_MAXREC); if (n) p.getBytes("log", g_en, sizeof(EnRec) * n); p.end();
    for (int i = 0; i < n; i++) en_print(g_en[i]);
    Serial.println("END"); return true;
  }
  char cmd[24] = {0}; int a = -1, b = 8, c = 8, d = -1; sscanf(line.c_str(), "%23s %d %d %d %d", cmd, &a, &b, &c, &d);
  if (!strcmp(cmd, "RSA_HW")) { rsa_hw_test(); return true; }
  if (!strcmp(cmd, "RSA_FIR")) { rsa_fir(a, b, c, d); return true; }
  if (!strcmp(cmd, "FIR_ACC")) { g_fir_acc = a > 0; Serial.printf("FIR_ACC %d\nEND\n", g_fir_acc); return true; }
  if (!strcmp(cmd, "SPLIT")) { if (a >= 0 && a < E2E_MAXOPS) h_nr[a] = b; Serial.println("OK"); return true; }
  if (!strcmp(cmd, "SPLIT_RESET")) { for (int i = 0; i < E2E_MAXOPS; i++) h_nr[i] = -1; h_model = -1; Serial.println("OK"); return true; }
  if (!strcmp(cmd, "RSA_OPT")) { g_ropt = a < 0 ? 0 : a; rsa_release(); Serial.printf("OPT %d\nEND\n", g_ropt); return true; }
  return false;
}
