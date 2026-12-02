#pragma once
#include <Arduino.h>
#include "kws_engine.h"
bool rsa_command(const String& line);   // handles RSA_OPT, RSA_HW, SPLIT, SPLIT_RESET. false if the line is none of those
// K_RSA
double rsa_prepare(const Model& m);     // plans every conv/fc layer of m (cached per model), returns planning time in ms
bool rsa_layer(const Model& m, int li, const uint8_t* in, uint8_t* out);   // runs op li on the accelerator. false = can't be packed
void rsa_reset_stats();
void rsa_op_fields(int li, int reps, char* buf, size_t n);                // per-op RSA breakdown for the BENCH output
// K_HYB / K_CPU2
void rsa_hyb_prepare(const Model& m, int kernel);   // plans the accelerator share of every split layer (uses the SPLIT table)
bool rsa_hybrid_layer(const Model& m, int li, const uint8_t* in, uint8_t* out, int kernel);   // splits the layer between two cores. false = run it on one core
void rsa_hyb_fields(int li, int reps, char* buf, size_t n);
void rsa_release();                    // forgets the cached plans
void rsa_fir_clips(int K, int n, bool (*frame)(uint8_t*, size_t));   // FIR_CLIPS: long 1-D filter on real clips, needs the serial frame reader from main.cpp
bool kws_fir_op(const OpRec& o);                                                             // conv that is a long 1-D filter (see rsa_bench.cpp)
bool rsa_fir_layer(const Model& m, const OpRec& o, const uint8_t* in, uint8_t* out, int kernel);   // runs it on the CPU or (FIR_ACC 1) the accelerator. false = use the generic conv
void rsa_energy_boot();                // energy mode (ENERGY_ON): runs the measurement schedule from setup() until power is cut
