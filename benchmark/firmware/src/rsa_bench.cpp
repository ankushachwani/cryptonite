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
// and gap+fc run on the CPU with K_OPT. RSA_OPT 0 is the slow starting point I measured everything against.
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

bool rsa_command(const String& line) {
  MHZ = getCpuFrequencyMhz();
  char cmd[24] = {0}; int a = -1, b = 8; sscanf(line.c_str(), "%23s %d %d", cmd, &a, &b);
  if (!strcmp(cmd, "RSA_HW")) { rsa_hw_test(); return true; }
  if (!strcmp(cmd, "SPLIT")) { if (a >= 0 && a < E2E_MAXOPS) h_nr[a] = b; Serial.println("OK"); return true; }
  if (!strcmp(cmd, "SPLIT_RESET")) { for (int i = 0; i < E2E_MAXOPS; i++) h_nr[i] = -1; h_model = -1; Serial.println("OK"); return true; }
  if (!strcmp(cmd, "RSA_OPT")) { g_ropt = a < 0 ? 0 : a; rsa_release(); Serial.printf("OPT %d\nEND\n", g_ropt); return true; }
  return false;
}
