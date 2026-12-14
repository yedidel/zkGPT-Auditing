// Public parameters of the zkGPT circuit, built by the verifier from the
// architecture alone (neuralNetwork::buildPublic). The verifier reads every
// structural value from here and never from the prover's state.

#ifndef ZKGPT_PUBLIC_PARAMS_HPP
#define ZKGPT_PUBLIC_PARAMS_HPP

#include <cstdint>
#include <vector>

#include "circuit.h"
#include "prover.hpp"

struct PublicParams {
    layeredCircuit C;                       // gates, sizes, zero regions
    int nfc = 0;                            // number of matrix products
    int fc_row[100] = {0}, fc_col[100] = {0}, fc_input_row[100] = {0};
    int fc_input_id[100] = {0}, fc_start_id[100] = {0};
    u64 in_size = 0;                        // size of the circuit input val0
    int in_log = 0;                         // log2 of its padded length

    std::vector<u32> range_idx;             // range-checked cells of val0
    std::vector<u64> range_off;             // their public offsets
    std::vector<u32> const_one;             // cells that must equal 1
    std::vector<prover::ExpLookupPair> exp_pairs;
    std::vector<F> exp_table;               // padded exp table
    int exp_log = 0;

    // Statement.
    std::vector<u32> input_idx;             // public input X: cells of val0
    std::vector<F>   input_val;             //   and their values
    std::vector<u32> output_idx;            // claimed output y: cells of val0
    int out_rows = 0, out_cols = 0;         //   y is out_rows x out_cols

    // Model commitment (preprocessing) and the Hyrax generators.
    std::vector<G1> comW;
    u64 model_row_begin = 0;
    std::vector<G1> gens;                   // column generators
    G1 gens_base;                           // base generator

    uint8_t digest[32] = {0};               // SHA-256 of the parameters above
    bool setup_ok = true;                   // false: a model value is outside its bound (A4)
    double build_seconds = 0, digest_seconds = 0, commit_seconds = 0;
};

#endif  // ZKGPT_PUBLIC_PARAMS_HPP
