#pragma once
#include <Arduino.h>
#include "kws_engine.h"
bool rsa_command(const String& line);   // handles RSA_* commands; returns false if the line is not one of them
// end-to-end RSA inference (kernel K_RSA)
double rsa_prepare(const Model& m);     // plan every conv/fc layer of m (cached per model); returns planning time in ms
bool rsa_layer(const Model& m, int li, const uint8_t* in, uint8_t* out);   // run op li packed on the MPI unit; false = not packable
void rsa_reset_stats();
void rsa_op_fields(int li, int reps, char* buf, size_t n);                // per-op RSA breakdown (averaged over reps) for BENCH output
void rsa_release();                    // free pre-built weight operands and forget the cached plan (call when the model's inference is done)
