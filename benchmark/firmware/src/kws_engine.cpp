#include <Arduino.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "kws_engine.h"
#include "rsa_bench.h"

// ---- model blobs embedded by PlatformIO (board_build.embed_files) ------------------------------------------------
#define EMB(k) extern const uint8_t _binary_models_##k##_bin_start[] asm("_binary_models_" #k "_bin_start"); extern const uint8_t _binary_models_##k##_bin_end[] asm("_binary_models_" #k "_bin_end");
EMB(dnn_l) EMB(tc8) EMB(tc14_15) EMB(s) EMB(m) EMB(l) EMB(res8n) EMB(res8) EMB(res26n) EMB(res15p)
static const struct { const char* key; const uint8_t* p; const uint8_t* e; } MODELS[] = {
  {"dnn_l", _binary_models_dnn_l_bin_start, _binary_models_dnn_l_bin_end}, {"tc8", _binary_models_tc8_bin_start, _binary_models_tc8_bin_end}, {"tc14_15", _binary_models_tc14_15_bin_start, _binary_models_tc14_15_bin_end},
  {"s", _binary_models_s_bin_start, _binary_models_s_bin_end}, {"m", _binary_models_m_bin_start, _binary_models_m_bin_end}, {"l", _binary_models_l_bin_start, _binary_models_l_bin_end},
  {"res8n", _binary_models_res8n_bin_start, _binary_models_res8n_bin_end}, {"res8", _binary_models_res8_bin_start, _binary_models_res8_bin_end}, {"res26n", _binary_models_res26n_bin_start, _binary_models_res26n_bin_end},
  {"res15p", _binary_models_res15p_bin_start, _binary_models_res15p_bin_end}};

int32_t kws_acc[32];
float   kws_logits[32];

int kws_model_count() { return sizeof(MODELS) / sizeof(MODELS[0]); }
bool kws_model_get(int idx, Model* m) {
  if (idx < 0 || idx >= kws_model_count()) return false;
  const uint8_t* b = MODELS[idx].p; const Hdr* h = (const Hdr*)b;
  if (memcmp(h->magic, "KWSM", 4)) return false;
  m->base = b; m->h = h; m->ops = (const OpRec*)(b + h->ops_off); m->ten = (const TenRec*)(b + h->ten_off);
  m->data = b + h->data_off; m->key = MODELS[idx].key; m->idx = idx; m->in_ram = false; return true;
}
// Copies weights and biases into DRAM. By default they stream from flash through the 32 KB cache. Returns false if they don't fit.
static void* g_ram_copy = nullptr;
bool kws_model_to_ram(Model* m) {
  size_t n = MODELS[m->idx].e - (MODELS[m->idx].p + m->h->data_off);
  kws_model_free_ram(); g_ram_copy = heap_caps_malloc(n + 16, MALLOC_CAP_8BIT);
  if (!g_ram_copy) return false;
  memcpy(g_ram_copy, MODELS[m->idx].p + m->h->data_off, n); m->data = (const uint8_t*)g_ram_copy; m->in_ram = true; return true;
}
void kws_model_free_ram() { if (g_ram_copy) heap_caps_free(g_ram_copy); g_ram_copy = nullptr; }

// ---- shared helpers ----------------------------------------------------------------------------------------------
template <bool S> static inline int32_t ld(const uint8_t* p) { return S ? (int32_t)(int8_t)*p : (int32_t)*p; }
static inline int32_t clampi(int64_t v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : (int32_t)v; }
static inline int32_t rq(int32_t acc, int32_t mult, uint8_t sh, bool relu, int16_t boff, int lo, int hi) { return kws_rq(acc, mult, sh, relu, boff, lo, hi); }
Params kws_params(const Model& m, const OpRec& o) {
  Params p;
  p.W = (const int8_t*)(m.data + o.w_off);
  p.B = o.b_off ? (const int32_t*)(m.data + o.b_off) : nullptr;
  p.M = o.m_off ? (const int32_t*)(m.data + o.m_off) : nullptr;
  p.SH = o.sh_off ? (const uint8_t*)(m.data + o.sh_off) : nullptr;
  p.BO = o.bo_off ? (const int16_t*)(m.data + o.bo_off) : nullptr;
  return p;
}

// ---- NAIVE conv: one output element at a time, bounds check on every tap ------------------------------------------
template <bool IS>
static inline int32_t conv_elem_naive(const OpRec& o, const Params& p, const uint8_t* in, int oh, int ow, int oc, bool dw) {
  int32_t acc = p.B[oc]; const int cin_g = dw ? 1 : o.cin;
  for (int ky = 0; ky < o.kh; ky++) {
    int ih = oh * o.sh - o.ph + ky; if (ih < 0 || ih >= o.ih) continue;
    for (int kx = 0; kx < o.kw; kx++) {
      int iw = ow * o.sw - o.pw + kx; if (iw < 0 || iw >= o.iw) continue;
      if (dw) acc += ld<IS>(in + (ih * o.iw + iw) * o.cin + oc) * p.W[(ky * o.kw + kx) * o.cin + oc];
      else {
        const uint8_t* x = in + (ih * o.iw + iw) * o.cin; const int8_t* w = p.W + (((size_t)oc * o.kh + ky) * o.kw + kx) * cin_g;
        for (int ic = 0; ic < cin_g; ic++) acc += ld<IS>(x + ic) * w[ic];
      }
    }
  }
  return acc;
}
template <bool IS>
static void conv_naive(const OpRec& o, const Params& p, const uint8_t* in, uint8_t* out) {
  const bool dw = o.flags & 1; const int lo = kws_out_lo(o), hi = kws_out_hi(o);
  if (o.pool_h * o.pool_w > 1) {
    const int PH = o.oh / o.pool_h, PW = o.ow / o.pool_w, n = o.pool_h * o.pool_w;
    for (int py = 0; py < PH; py++) for (int px = 0; px < PW; px++) for (int oc = 0; oc < o.cout; oc++) {
      int32_t s = 0;
      for (int i = 0; i < o.pool_h; i++) for (int j = 0; j < o.pool_w; j++) {
        int32_t acc = conv_elem_naive<IS>(o, p, in, py * o.pool_h + i, px * o.pool_w + j, oc, dw);
        s += rq(acc, p.M[oc], p.SH[oc], o.relu, 0, 0, hi);
      }
      out[(py * PW + px) * o.cout + oc] = (uint8_t)((s + n / 2) / n);
    }
    return;
  }
  for (int oh = 0; oh < o.oh; oh++) for (int ow = 0; ow < o.ow; ow++) for (int oc = 0; oc < o.cout; oc++) {
    int32_t acc = conv_elem_naive<IS>(o, p, in, oh, ow, oc, dw);
    out[(oh * o.ow + ow) * o.cout + oc] = (uint8_t)rq(acc, p.M[oc], p.SH[oc], o.relu, p.BO ? p.BO[oc] : 0, lo, hi);
  }
}

// ---- OPT conv: contiguous-segment dot products, 4 output channels per pass --------------------------------------------
template <bool IS>
__attribute__((noinline)) static void dot4(const uint8_t* x, const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3, int n, int32_t* a) {
  int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0; int i = 0;
  for (; i + 1 < n; i += 2) {
    int32_t xa = ld<IS>(x + i), xb = ld<IS>(x + i + 1);
    s0 += xa * w0[i] + xb * w0[i + 1]; s1 += xa * w1[i] + xb * w1[i + 1];
    s2 += xa * w2[i] + xb * w2[i + 1]; s3 += xa * w3[i] + xb * w3[i + 1];
  }
  for (; i < n; i++) { int32_t xa = ld<IS>(x + i); s0 += xa * w0[i]; s1 += xa * w1[i]; s2 += xa * w2[i]; s3 += xa * w3[i]; }
  a[0] += s0; a[1] += s1; a[2] += s2; a[3] += s3;
}
// two output channels per pass, unrolled 4x. Small enough to stay in the 16 windowed registers, so no spills
template <bool IS>
__attribute__((noinline, section(".iram1"))) static void dot2(const uint8_t* x, const int8_t* w0, const int8_t* w1, int n, int32_t* a) {
  int32_t s0 = 0, s1 = 0; const uint8_t* xe = x + (n & ~3);
  while (x != xe) {
    int32_t x0 = ld<IS>(x), x1 = ld<IS>(x + 1), x2 = ld<IS>(x + 2), x3 = ld<IS>(x + 3);
    s0 += x0 * w0[0] + x1 * w0[1] + x2 * w0[2] + x3 * w0[3];
    s1 += x0 * w1[0] + x1 * w1[1] + x2 * w1[2] + x3 * w1[3];
    x += 4; w0 += 4; w1 += 4;
  }
  for (int i = 0; i < (n & 3); i++) { int32_t xv = ld<IS>(x + i); s0 += xv * w0[i]; s1 += xv * w1[i]; }
  a[0] += s0; a[1] += s1;
}
template <bool IS>
__attribute__((noinline, section(".iram1"))) static int32_t dot1(const uint8_t* x, const int8_t* w, int n) {
  int32_t s = 0; int i = 0;
  for (; i + 3 < n; i += 4) s += ld<IS>(x + i) * w[i] + ld<IS>(x + i + 1) * w[i + 1] + ld<IS>(x + i + 2) * w[i + 2] + ld<IS>(x + i + 3) * w[i + 3];
  for (; i < n; i++) s += ld<IS>(x + i) * w[i];
  return s;
}
// all output channels at one (oh,ow) of a dense (groups==1) conv -> raw accumulators + biases
template <bool IS>
static inline void conv_pos_acc(const OpRec& o, const Params& p, const uint8_t* in, int oh, int ow, int32_t* acc) {
  const int ih0 = oh * o.sh - o.ph, iw0 = ow * o.sw - o.pw, K = o.kh * o.kw * o.cin;
  const int ky0 = ih0 < 0 ? -ih0 : 0, ky1 = ih0 + o.kh > o.ih ? o.ih - ih0 : o.kh;
  const int kx0 = iw0 < 0 ? -iw0 : 0, kx1 = iw0 + o.kw > o.iw ? o.iw - iw0 : o.kw;
  const int seg = (kx1 - kx0) * o.cin; int oc = 0;
  for (; oc + 1 < o.cout; oc += 2) {
    int32_t a[2] = {p.B[oc], p.B[oc + 1]};
    for (int ky = ky0; ky < ky1; ky++) {
      const uint8_t* x = in + ((ih0 + ky) * o.iw + iw0 + kx0) * o.cin;
      const int8_t* w = p.W + (size_t)oc * K + (ky * o.kw + kx0) * o.cin;
      dot2<IS>(x, w, w + K, seg, a);
    }
    acc[oc] = a[0]; acc[oc + 1] = a[1];
  }
  for (; oc < o.cout; oc++) {
    int32_t a = p.B[oc];
    for (int ky = ky0; ky < ky1; ky++)
      a += dot1<IS>(in + ((ih0 + ky) * o.iw + iw0 + kx0) * o.cin, p.W + (size_t)oc * K + (ky * o.kw + kx0) * o.cin, seg);
    acc[oc] = a;
  }
}
template <bool IS>
static void conv_opt(const OpRec& o, const Params& p, const uint8_t* in, uint8_t* out, int ostr) {
  const int lo = kws_out_lo(o), hi = kws_out_hi(o);
  int32_t acc[320];
  if (o.flags & 1) {                                   // depthwise: weights [kh][kw][c], channel-contiguous inner loop
    for (int oh = 0; oh < o.oh; oh++) for (int ow = 0; ow < o.ow; ow++) {
      for (int c = 0; c < o.cout; c++) acc[c] = p.B[c];
      for (int ky = 0; ky < o.kh; ky++) {
        int ih = oh * o.sh - o.ph + ky; if (ih < 0 || ih >= o.ih) continue;
        for (int kx = 0; kx < o.kw; kx++) {
          int iw = ow * o.sw - o.pw + kx; if (iw < 0 || iw >= o.iw) continue;
          const uint8_t* x = in + (ih * o.iw + iw) * o.cin; const int8_t* w = p.W + (ky * o.kw + kx) * o.cin;
          for (int c = 0; c < o.cout; c++) acc[c] += ld<IS>(x + c) * w[c];
        }
      }
      uint8_t* q = out + (oh * o.ow + ow) * ostr;
      for (int c = 0; c < o.cout; c++) q[c] = (uint8_t)rq(acc[c], p.M[c], p.SH[c], o.relu, p.BO ? p.BO[c] : 0, lo, hi);
    }
    return;
  }
  if (o.pool_h * o.pool_w > 1) {
    const int PH = o.oh / o.pool_h, PW = o.ow / o.pool_w, n = o.pool_h * o.pool_w; int32_t sum[320];
    for (int py = 0; py < PH; py++) for (int px = 0; px < PW; px++) {
      for (int c = 0; c < o.cout; c++) sum[c] = 0;
      for (int i = 0; i < o.pool_h; i++) for (int j = 0; j < o.pool_w; j++) {
        conv_pos_acc<IS>(o, p, in, py * o.pool_h + i, px * o.pool_w + j, acc);
        for (int c = 0; c < o.cout; c++) sum[c] += rq(acc[c], p.M[c], p.SH[c], o.relu, 0, 0, hi);
      }
      uint8_t* q = out + (py * PW + px) * ostr;
      for (int c = 0; c < o.cout; c++) q[c] = (uint8_t)((sum[c] + n / 2) / n);
    }
    return;
  }
  for (int oh = 0; oh < o.oh; oh++) for (int ow = 0; ow < o.ow; ow++) {
    conv_pos_acc<IS>(o, p, in, oh, ow, acc);
    uint8_t* q = out + (oh * o.ow + ow) * ostr;
    for (int c = 0; c < o.cout; c++) q[c] = (uint8_t)rq(acc[c], p.M[c], p.SH[c], o.relu, p.BO ? p.BO[c] : 0, lo, hi);
  }
}

// ---- FC (hidden) ---------------------------------------------------------------------------------------------------
template <bool IS>
static void fc_run(const OpRec& o, const Params& p, const uint8_t* in, uint8_t* out, int kernel) {
  const int lo = kws_out_lo(o), hi = kws_out_hi(o), K = o.cin;
  if (kernel == K_NAIVE) {
    for (int j = 0; j < o.cout; j++) {
      int32_t acc = p.B[j]; for (int i = 0; i < K; i++) acc += ld<IS>(in + i) * p.W[(size_t)j * K + i];
      out[j] = (uint8_t)rq(acc, p.M[j], p.SH[j], o.relu, 0, lo, hi);
    }
    return;
  }
  int j = 0;
  for (; j + 1 < o.cout; j += 2) {
    int32_t a[2] = {p.B[j], p.B[j + 1]};
    const int8_t* w = p.W + (size_t)j * K; dot2<IS>(in, w, w + K, K, a);
    for (int t = 0; t < 2; t++) out[j + t] = (uint8_t)rq(a[t], p.M[j + t], p.SH[j + t], o.relu, 0, lo, hi);
  }
  for (; j < o.cout; j++) out[j] = (uint8_t)rq(p.B[j] + dot1<IS>(in, p.W + (size_t)j * K, K), p.M[j], p.SH[j], o.relu, 0, lo, hi);
}

// ---- ADD / AFFINE / GAP+FC ---------------------------------------------------------------------------------------------
static void add_run(const OpRec& o, const uint8_t* a, const uint8_t* b, uint8_t* out, int n) {
  const int lo = kws_out_lo(o), hi = kws_out_hi(o); const int64_t rnd = 1LL << (o.ash - 1);
  for (int i = 0; i < n; i++) {
    int32_t va = o.in_signed ? (int8_t)a[i] : a[i], vb = o.in_signed_b ? (int8_t)b[i] : b[i];
    int64_t v = ((int64_t)va * o.ma + (int64_t)vb * o.mb + rnd) >> o.ash;
    if (o.relu && v < 0) v = 0;
    out[i] = (uint8_t)clampi(v, lo, hi);
  }
}
static void affine_run(const Model& m, const OpRec& o, const uint8_t* in, uint8_t* out, int n) {
  const int32_t* M = (const int32_t*)(m.data + o.m_off); const uint8_t* SH = m.data + o.sh_off; const int16_t* BO = (const int16_t*)(m.data + o.bo_off);
  const int C = o.cout;
  for (int i = 0; i < n; i += C) for (int c = 0; c < C; c++) {
    int32_t v = o.in_signed ? (int8_t)in[i + c] : in[i + c];
    out[i + c] = (uint8_t)rq(v, M[c], SH[c], false, BO[c], kws_out_lo(o), kws_out_hi(o));
  }
}
static int gapfc_run(const Model& m, const OpRec& o, const uint8_t* in) {
  const int8_t* W = (const int8_t*)(m.data + o.w_off); const float* fs = (const float*)(m.data + o.fs_off); const float* fb = (const float*)(m.data + o.fb_off);
  const int C = o.cin, P = o.ih * o.iw, N = o.cout; int32_t S[448];
  for (int c = 0; c < C; c++) S[c] = 0;
  if (o.in_signed) for (int p = 0; p < P; p++) for (int c = 0; c < C; c++) S[c] += (int8_t)in[p * C + c];
  else             for (int p = 0; p < P; p++) for (int c = 0; c < C; c++) S[c] += in[p * C + c];
  int best = 0;
  for (int k = 0; k < N; k++) {
    int32_t acc = 0; for (int c = 0; c < C; c++) acc += S[c] * W[k * C + c];
    kws_acc[k] = acc; kws_logits[k] = (float)acc * fs[k] + fb[k];
    if (kws_logits[k] > kws_logits[best]) best = k;
  }
  return best;
}

void kws_run_conv_fc(const OpRec& o, const Params& p, const uint8_t* a, uint8_t* out, int kernel) {
  if (o.type == OP_CONV) {
    if (kernel == K_NAIVE) { if (o.in_signed) conv_naive<true>(o, p, a, out); else conv_naive<false>(o, p, a, out); }
    else                   { if (o.in_signed) conv_opt<true>(o, p, a, out, o.cout);   else conv_opt<false>(o, p, a, out, o.cout); }
  } else { if (o.in_signed) fc_run<true>(o, p, a, out, kernel); else fc_run<false>(o, p, a, out, kernel); }
}

void kws_run_conv_fc_range(const OpRec& o0, const Params& p, const uint8_t* in, uint8_t* out, int c0, int c1) {
  OpRec o = o0; o.cout = c1 - c0; Params q = p;
  const size_t K = o0.type == OP_FC ? (size_t)o0.cin : (size_t)o0.kh * o0.kw * o0.cin;
  q.W = p.W + c0 * K; q.B = p.B + c0; q.M = p.M + c0; q.SH = p.SH + c0; q.BO = p.BO ? p.BO + c0 : nullptr;
  if (o0.type == OP_CONV) { if (o.in_signed) conv_opt<true>(o, q, in, out + c0, o0.cout); else conv_opt<false>(o, q, in, out + c0, o0.cout); }
  else { if (o.in_signed) fc_run<true>(o, q, in, out + c0, K_OPT); else fc_run<false>(o, q, in, out + c0, K_OPT); }
}

// ---- driver ---------------------------------------------------------------------------------------------------------------
static int g_pred;
void kws_run_op(const Model& m, const OpRec& o, uint8_t* arena, int kernel) {
  const uint8_t* a = arena + m.ten[o.a].off; uint8_t* out = arena + m.ten[o.out].off; Params p = kws_params(m, o);
  switch (o.type) {
    case OP_CONV: case OP_FC:
      if (o.type == OP_CONV && kernel != K_NAIVE && kws_fir_op(o) && rsa_fir_layer(m, o, a, out, kernel)) break;
      if (kernel == K_RSA && rsa_layer(m, (int)(&o - m.ops), a, out)) break;
      if ((kernel == K_HYB || kernel == K_CPU2) && rsa_hybrid_layer(m, (int)(&o - m.ops), a, out, kernel)) break;
      kws_run_conv_fc(o, p, a, out, kernel >= K_RSA ? K_OPT : kernel); break;
    case OP_ADD: add_run(o, a, arena + m.ten[o.b].off, out, m.ten[o.out].n); break;
    case OP_AFFINE: affine_run(m, o, a, out, m.ten[o.out].n); break;
    case OP_GAPFC: g_pred = gapfc_run(m, o, a); break;
  }
}
int kws_infer(const Model& m, int kernel, const int8_t* in, uint8_t* arena, uint64_t* op_cycles) {
  memcpy(arena + m.ten[0].off, in, m.h->in_n);
  for (uint32_t i = 0; i < m.h->n_ops; i++) {
    uint32_t t0 = ESP.getCycleCount();
    kws_run_op(m, m.ops[i], arena, kernel);
    if (op_cycles) op_cycles[i] += ESP.getCycleCount() - t0;
  }
  return g_pred;
}
