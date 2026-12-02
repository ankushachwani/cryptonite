// Direct driver for the ESP32 RSA/MPI multiplier, skipping mbedtls.
// Same register sequence as esp_mpi_mul_mpi_hw_op in ESP-IDF v4.4 (components/mbedtls/port/esp32/bignum.c), with three changes:
//   - the unit is enabled once per layer instead of once per multiply. That per-call lock/clock/power-down work is the ~19us we wanted gone
//   - operands are plain little-endian word arrays, no mbedtls_mpi bookkeeping
//   - start() returns right away so the CPU can do other work while the multiply runs (overlap). wait() polls for done
// Only one core can use the unit between acquire() and release().
#pragma once
#include <stdint.h>
#include "soc/hwcrypto_reg.h"
#include "soc/dport_reg.h"
#include "driver/periph_ctrl.h"
#include "esp32/dport_access.h"

namespace mpihw {

// operands get padded to 512-bit blocks
static inline uint32_t hw_words(uint32_t words) { return (words + 15u) & ~15u; }

static inline bool acquire() {
  periph_module_enable(PERIPH_RSA_MODULE);
  DPORT_REG_CLR_BIT(DPORT_RSA_PD_CTRL_REG, DPORT_RSA_PD);
  for (uint32_t n = 2000000; n; n--) if (DPORT_REG_READ(RSA_CLEAN_REG) == 1) return true;
  return false;
}
static inline void release() {
  DPORT_REG_SET_BIT(DPORT_RSA_PD_CTRL_REG, DPORT_RSA_PD);
  periph_module_disable(PERIPH_RSA_MODULE);
}

// X goes in the X block, Y in the upper half of the Z block, both zero-extended to hw words. The lower half of Z still holds the last
// product so it gets zeroed too. hw must be hw_words(max(xw, yw)).
static inline void load(const uint32_t* x, uint32_t xw, const uint32_t* y, uint32_t yw, uint32_t hw) {
  volatile uint32_t* xb = (volatile uint32_t*)RSA_MEM_X_BLOCK_BASE;
  volatile uint32_t* zb = (volatile uint32_t*)RSA_MEM_Z_BLOCK_BASE;
  uint32_t i = 0;
  for (; i < xw; i++) xb[i] = x[i];
  for (; i < hw; i++) xb[i] = 0;
  for (i = 0; i < hw; i++) zb[i] = 0;
  for (i = 0; i < yw; i++) zb[hw + i] = y[i];
  for (; i < hw; i++) zb[hw + i] = 0;
}
// Split loaders for the long-filter case: the taps stay in X across many multiplies (the unit leaves X alone), only Y changes.
static inline void load_x(const uint32_t* x, uint32_t xw, uint32_t hx) {
  volatile uint32_t* xb = (volatile uint32_t*)RSA_MEM_X_BLOCK_BASE; uint32_t i = 0;
  for (; i < xw; i++) xb[i] = x[i];
  for (; i < hx; i++) xb[i] = 0;
}
static inline void load_zy(const uint32_t* y, uint32_t yw, uint32_t hw) {
  volatile uint32_t* zb = (volatile uint32_t*)RSA_MEM_Z_BLOCK_BASE; uint32_t i;
  for (i = 0; i < hw; i++) zb[i] = 0;
  for (i = 0; i < yw; i++) zb[hw + i] = y[i];
  for (; i < hw; i++) zb[hw + i] = 0;
}
static inline void start(uint32_t hw) {
  DPORT_REG_WRITE(RSA_M_DASH_REG, 0);
  DPORT_REG_WRITE(RSA_MULT_MODE_REG, ((hw * 2) / 16) + 7);       // 512-bit blocks in the result, plus 7
  DPORT_REG_WRITE(RSA_INTERRUPT_REG, 1);                          // clears the done flag, also orders the operand stores before the start
  DPORT_REG_WRITE(RSA_MULT_START_REG, 1);
}
static inline bool wait(uint32_t max_polls = 2000000) {
  while (DPORT_REG_READ(RSA_INTERRUPT_REG) != 1) { if (!--max_polls) return false; }
  DPORT_REG_WRITE(RSA_INTERRUPT_REG, 1); return true;
}
// Safe read, needed when the other core is running code (two-core kernel). It stalls the other core while it reads.
static inline void read_z(uint32_t* z, uint32_t zw) { esp_dport_access_read_buffer(z, RSA_MEM_Z_BLOCK_BASE, zw); }
// Plain loads, about 7x faster. Only OK while nothing else touches DPORT space, so single-core runs only.
static inline void read_z_fast(uint32_t* z, uint32_t zw) {
  const volatile uint32_t* p = (const volatile uint32_t*)RSA_MEM_Z_BLOCK_BASE;
  uint32_t i = 0;
  for (; i + 4 <= zw; i += 4) { const uint32_t a = p[i], b = p[i + 1], c = p[i + 2], d = p[i + 3]; z[i] = a; z[i + 1] = b; z[i + 2] = c; z[i + 3] = d; }
  for (; i < zw; i++) z[i] = p[i];
}

}  // namespace mpihw
