// KWS inference engine. Runs the op list in a model blob (see write_blob in benchmark/export/qmodel.py).
// All kernels do the same integer math, so their outputs match bit for bit:
//   K_NAIVE  plain loops with a bounds check on every MAC
//   K_OPT    the optimized CPU kernel: dot products over contiguous segments, no per-MAC bounds checks
//   K_RSA    conv/fc layers on the RSA accelerator (rsa_bench.cpp), everything else on K_OPT
//   K_HYB    two cores: dense layers split between the accelerator on one core and K_OPT on the other
//   K_CPU2   same split but K_OPT on both cores. This is the fair baseline for K_HYB
#pragma once
#include <stdint.h>
#include <stddef.h>

enum { OP_CONV = 0, OP_FC = 1, OP_ADD = 2, OP_AFFINE = 3, OP_GAPFC = 4 };
enum { K_NAIVE = 0, K_OPT = 1, K_RSA = 2, K_HYB = 3, K_CPU2 = 4 };

#pragma pack(push, 1)
struct OpRec {
  uint8_t type, relu, in_signed, out_signed, in_signed_b, flags, r0, r1;
  int16_t a, b, out, out2;
  int16_t cin, cout, groups, pad;
  int16_t kh, kw, sh, sw;
  int16_t ph, pw, pool_h, pool_w;
  int16_t ih, iw, oh, ow;
  uint32_t w_off, b_off, m_off, sh_off, bo_off, fs_off, fb_off;
  int32_t ma, mb, ash, pad2;
  uint32_t k, macs;
  uint8_t reserved[28];
};
// 4-bit weight models (benchmark/export/lowbit.py) store the largest |weight| in r1. 0 means the int8 default.
static inline int kws_out_hi(const OpRec& o) { return o.out_signed ? 127 : 255; }
static inline int kws_out_lo(const OpRec& o) { return o.out_signed ? -127 : 0; }
static inline int kws_in_max(const OpRec& o) { return o.in_signed ? 127 : 255; }
static inline int kws_w_max(const OpRec& o) { return o.r1 ? o.r1 : 127; }
struct TenRec { uint32_t off, n; int16_t h, w, c; uint8_t sgn, pad; };
struct Hdr {
  char magic[4]; uint32_t ver; char name[16];
  uint32_t n_ops, n_ten, ops_off, ten_off, data_off, arena, in_n, head_op;
  float s_in; uint32_t in_h, in_w, in_c, n_cls, macs, params;
};
#pragma pack(pop)
static_assert(sizeof(OpRec) == 128, "OpRec layout");
static_assert(sizeof(TenRec) == 16, "TenRec layout");

struct Model {
  const uint8_t* base; const Hdr* h; const OpRec* ops; const TenRec* ten; const uint8_t* data;
  const char* key; int idx; bool in_ram;
};

struct Params { const int8_t* W; const int32_t* B; const int32_t* M; const uint8_t* SH; const int16_t* BO; };   // conv/fc weights + requant
Params kws_params(const Model& m, const OpRec& o);
// conv / fc only, with explicit parameters and raw in/out pointers
void kws_run_conv_fc(const OpRec& o, const Params& p, const uint8_t* in, uint8_t* out, int kernel);
// K_OPT on output channels [c0, c1) of a dense conv/fc layer. Writes only those channels of the full-width output
void kws_run_conv_fc_range(const OpRec& o, const Params& p, const uint8_t* in, uint8_t* out, int c0, int c1);
// requant step shared by every kernel: relu, fixed-point scale, offset, clamp
static inline int32_t kws_rq(int32_t acc, int32_t mult, uint8_t sh, bool relu, int16_t boff, int lo, int hi) {
  if (relu && acc < 0) acc = 0;
  int64_t v = (((int64_t)acc * mult + (1LL << (sh - 1))) >> sh) + boff;
  return v < lo ? lo : v > hi ? hi : (int32_t)v;
}
int  kws_model_count();
bool kws_model_get(int idx, Model* m);                 // parse embedded blob idx
bool kws_model_to_ram(Model* m);     // optional: copy weights to DRAM (only for models that fit)
void kws_model_free_ram();
// run one inference. in: n_in bytes (int8). arena: >= h->arena bytes. op_cycles (optional): n_ops accumulators (cycles added).
// Returns argmax class; accumulators land in kws_acc[], float logits in kws_logits[].
int  kws_infer(const Model& m, int kernel, const int8_t* in, uint8_t* arena, uint64_t* op_cycles);
void kws_run_op(const Model& m, const OpRec& o, uint8_t* arena, int kernel);   // run a single op
extern int32_t kws_acc[32];
extern float   kws_logits[32];
