// Benchmark firmware. benchmark/host/*.py drives it with one text command per line over serial:
//   PING | INFO
//   BENCH <model> <kernel> <reps> <ram>  (then 1 input frame)    timed inference, per-op times
//   RUN <model> <kernel> <n>             (then n input frames)   one result line per clip, used for the bit-exact check
//   FIR_CLIPS <taps> <n>                 (taps frame, n clip frames) long 1-D filter on real clips, one result line per clip
//   RSA_OPT | RSA_HW | RSA_FIR | SPLIT | SPLIT_RESET             see rsa_bench.cpp
//   ENERGY_ON | ENERGY_ON_MODELS | ENERGY_ON_MFCC | ENERGY_OFF | ENERGY_DRY | ENERGY_DRY_MODELS | ENERGY_DRY_MFCC | ENERGY_REPORT
//                                                                energy mode, see rsa_bench.cpp
// kernel: 0 naive CPU, 1 optimized CPU, 2 RSA, 3 accelerator + CPU on two cores, 4 CPU on two cores
// Input frame: 0xA5 0x5A, n_in int8 bytes, CRC16-CCITT (big endian).
#include <Arduino.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "kws_engine.h"
#include "rsa_bench.h"

#ifndef BAUD
#define BAUD 115200
#endif

static uint16_t crc16(const uint8_t* d, size_t n) {
  uint16_t c = 0xFFFF;
  for (size_t i = 0; i < n; i++) { c ^= (uint16_t)d[i] << 8; for (int k = 0; k < 8; k++) c = (c & 0x8000) ? (c << 1) ^ 0x1021 : c << 1; }
  return c;
}
static bool readFrame(uint8_t* buf, size_t n, uint32_t timeout_ms = 5000) {
  uint32_t t0 = millis(); size_t got = 0; int state = 0;
  while (millis() - t0 < timeout_ms) {                         // hunt for the 0xA5 0x5A preamble
    if (!Serial.available()) continue;
    int c = Serial.read();
    if (state == 0) state = (c == 0xA5); else state = (c == 0x5A) ? 2 : (c == 0xA5);
    if (state == 2) break;
  }
  if (state != 2) return false;
  while (got < n + 2 && millis() - t0 < timeout_ms) { if (Serial.available()) buf[got++] = Serial.read(); }
  if (got < n + 2) return false;
  return crc16(buf, n) == (uint16_t)((buf[n] << 8) | buf[n + 1]);
}
static String readLine() { String s = Serial.readStringUntil('\n'); s.trim(); return s; }

static uint8_t* g_arena = nullptr;
static bool alloc_arena(const Model& m) {
  g_arena = (uint8_t*)heap_caps_malloc(m.h->arena + 16, MALLOC_CAP_8BIT);
  if (!g_arena) Serial.printf("ERR arena alloc %u failed (free %u, largest %u)\n", m.h->arena, ESP.getFreeHeap(), heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  return g_arena != nullptr;
}
static void free_arena() { if (g_arena) heap_caps_free(g_arena); g_arena = nullptr; }

static void cmd_info() {
  Serial.printf("CHIP model=%s rev=%d cores=%d cpu_mhz=%d flash_kb=%u heap_free=%u heap_largest=%u sdk=%s\n", ESP.getChipModel(), ESP.getChipRevision(),
                ESP.getChipCores(), getCpuFrequencyMhz(), ESP.getFlashChipSize() / 1024, ESP.getFreeHeap(),
                (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT), ESP.getSdkVersion());
  for (int i = 0; i < kws_model_count(); i++) {
    Model m; if (!kws_model_get(i, &m)) { Serial.printf("MODEL %d BAD\n", i); continue; }
    Serial.printf("MODEL %d key=%s ops=%u arena=%u params=%u macs=%u in=%u s_in=%.9g\n", i, m.key, m.h->n_ops, m.h->arena, m.h->params, m.h->macs, m.h->in_n, m.h->s_in);
  }
  Serial.println("END");
}

static const char* OPN[] = {"conv", "fc", "add", "affine", "gapfc"};

static void cmd_bench(int mi, int kernel, int reps, int ram) {
  Model m; if (!kws_model_get(mi, &m)) { Serial.println("ERR model"); return; }
  if (ram && !kws_model_to_ram(&m)) { Serial.println("ERR weights do not fit in RAM"); return; }
  if (!alloc_arena(m)) return;
  if (kernel == K_RSA) Serial.printf("PLAN ms=%.1f\n", rsa_prepare(m));
  if (kernel == K_HYB || kernel == K_CPU2) { rsa_hyb_prepare(m, kernel); Serial.println("PLAN ms=0"); }
  Serial.printf("READY %u\n", m.h->in_n);
  static int8_t in[16400];
  if (!readFrame((uint8_t*)in, m.h->in_n)) { Serial.println("ERR frame"); free_arena(); return; }
  static uint64_t opc[80]; memset(opc, 0, sizeof opc);
  kws_infer(m, kernel, in, g_arena, nullptr);                  // warm-up (fills flash cache with the weights that fit)
  rsa_reset_stats();
  double sum = 0, sum2 = 0, mn = 1e30, mx = 0; int pred = 0;     // microseconds (64-bit timer: RSA inferences can exceed the 17.9 s cycle-counter wrap)
  for (int r = 0; r < reps; r++) {
    int64_t t0 = esp_timer_get_time();
    pred = kws_infer(m, kernel, in, g_arena, opc);
    double dt = (double)(esp_timer_get_time() - t0);
    sum += dt; sum2 += dt * dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
  }
  double mean = sum / reps, sd = sqrt(max(0.0, sum2 / reps - mean * mean)); const double mhz = getCpuFrequencyMhz();
  Serial.printf("B key=%s ram=%d kernel=%d reps=%d pred=%d mean_us=%.1f min_us=%.1f max_us=%.1f std_us=%.2f macs=%u\n", m.key, (int)m.in_ram, kernel, reps, pred,
                mean, mn, mx, sd, m.h->macs);
  for (uint32_t i = 0; i < m.h->n_ops; i++) {
    const OpRec& o = m.ops[i]; char rx[200] = "";
    if (kernel == K_RSA && (o.type == OP_CONV || o.type == OP_FC)) rsa_op_fields(i, reps, rx, sizeof rx);
    if ((kernel == K_HYB || kernel == K_CPU2) && (o.type == OP_CONV || o.type == OP_FC)) rsa_hyb_fields(i, reps, rx, sizeof rx);
    Serial.printf("OP %u type=%s dw=%d k=%u macs=%u in=%dx%dx%d out=%dx%dx%d kh=%d kw=%d stride=%d us=%.1f%s\n", i, OPN[o.type], o.flags & 1, o.k, o.macs, o.ih, o.iw, o.cin,
                  o.oh, o.ow, o.cout, o.kh, o.kw, o.sh, opc[i] / mhz / reps, rx);
  }
  Serial.println("END"); free_arena(); kws_model_free_ram(); rsa_release();
}

static void cmd_run(int mi, int kernel, int n) {
  Model m; if (!kws_model_get(mi, &m)) { Serial.println("ERR model"); return; }
  if (!alloc_arena(m)) return;
  if (kernel == K_RSA) Serial.printf("PLAN ms=%.1f\n", rsa_prepare(m));
  if (kernel == K_HYB || kernel == K_CPU2) { rsa_hyb_prepare(m, kernel); Serial.println("PLAN ms=0"); }
  Serial.printf("READY %u\n", m.h->in_n);
  static int8_t in[16400];
  for (int i = 0; i < n; i++) {
    bool ok = false;
    for (int tries = 0; tries < 3 && !ok; tries++) { ok = readFrame((uint8_t*)in, m.h->in_n); if (!ok) { Serial.printf("R %d BAD\n", i); } }
    if (!ok) break;
    int64_t t0 = esp_timer_get_time();
    int pred = kws_infer(m, kernel, in, g_arena, nullptr);
    double dt = (double)(esp_timer_get_time() - t0);
    Serial.printf("R %d %d %.1f", i, pred, dt);
    for (uint32_t k = 0; k < m.h->n_cls; k++) Serial.printf(" %d", kws_acc[k]);
    Serial.println();
  }
  Serial.println("END"); free_arena(); rsa_release();
}

void setup() {
  // receive buffer: readFrame() drains the UART as bytes arrive, so the buffer need not hold a whole 16000-byte raw clip. It was 16 KB, and
  // that left DS-CNN-L's 1x1 layers without a 47 KB block next to their 69 KB arena: the RSA path quietly ran them on the CPU
  // (rsa_layer() falls back when run_packed() can't allocate; the OP lines show rsa=1 nmul=0, and the host scripts now flag it).
  Serial.setRxBufferSize(4608);
  Serial.begin(BAUD); Serial.setTimeout(2000); delay(300);
  Serial.println("\nREADY kws-bench v1");
  rsa_energy_boot();                                           // returns at once unless ENERGY_ON was sent earlier
}

void loop() {
  if (!Serial.available()) return;
  String l = readLine(); if (!l.length()) return;
  char cmd[24] = {0}; int a = 0, b = 0, c = 0, d = 0; sscanf(l.c_str(), "%23s %d %d %d %d", cmd, &a, &b, &c, &d);
  if (!strcmp(cmd, "PING")) Serial.println("PONG");
  else if (!strcmp(cmd, "INFO")) cmd_info();
  else if (!strcmp(cmd, "BENCH")) cmd_bench(a, b, c, d);
  else if (!strcmp(cmd, "RUN")) cmd_run(a, b, c);
  else if (!strcmp(cmd, "FIR_CLIPS")) rsa_fir_clips(a, b, [](uint8_t* buf, size_t n) { return readFrame(buf, n); });
  else if (rsa_command(l)) {}
  else Serial.printf("ERR unknown '%s'\n", l.c_str());
}
