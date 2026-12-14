#ifndef ZKCNN_PROVER_HPP
#define ZKCNN_PROVER_HPP

#include "global_var.hpp"
#include "circuit.h"
#include "polynomial.h"
#include "hyrax.hpp"
using std::unique_ptr;

class neuralNetwork;
struct Commit_return
{
    int l;
    Fr* w;
    ll* ww;
    G1 G,*g;
    G1* comm;
};

class prover {
public:
    int fc_row[100],fc_col[100],fc_start_id[100], fc_input_row[100],fc_input_col[100],fc_input_id[100];
    int fc_real_row[100],fc_real_col[100],fc_real_input_row[100],fc_real_input_col[100]; // padded
    u32 total[2], total_size[2];
    vector<linear_poly> mult_array[2];
    vector<linear_poly> V_mult[2];
    vector<linear_poly> tmp_mult_array[2];
    vector<linear_poly> tmp_V_mult[2];
    int** mat_val;
    void init();
    void release_gkr_buffers();

    void sumcheckInitAll(const vector<F>::const_iterator &r_0_from_v);
    void sumcheckInit(const F &alpha_0, const F &beta_0);
    void sumcheckDotProdInitPhase1();
    void sumcheckInitPhase1(const F &relu_rou_0);
    void sumcheckInitPhase2();

    cubic_poly sumcheckDotProdUpdate1(const F &previous_random);
    quadratic_poly sumcheckUpdate1(const F &previous_random);
    quadratic_poly sumcheckUpdate2(const F &previous_random);

    F Vres(const vector<F>::const_iterator &r, u32 output_size, u8 r_size,int layer_id,int start=0) ;
    vector<F> lasso_mult_v,lasso_v_mult;
    void sumcheckDotProdFinalize1(const F &previous_random, F &claim_1);
    void sumcheckFinalize1(const F &previous_random, F &claim_0, F &claim_1);
    void sumcheckFinalize2(const F &previous_random, F &claim_0, F &claim_1);
    void sumcheck_lasso_Finalize(const F &previous_random, F &claim_1);


    void sumcheckLassoInit(const vector<F> &s_u, const vector<F> &s_v,const vector<vector<F>>& r_uu, const vector<vector<F>>& r_vv);
    quadratic_poly sumcheckLassoUpdate(const F &previous_random);
    quadratic_poly sumcheckUpdateEach_Lasso(const F &previous_random, bool idx) ;
    void commitInput(const vector<G1> &gens,int thread_n=1);

    timer prove_timer;
    vector<double> throw_time[500];
    double proveTime() const{ return 0;}// { return prove_timer.elapse_sec(); }
    double proofSize() const { return 0;}// (double) proof_size / 1024.0; }
    double polyProverTime() const { return 0;}//poly_p -> getPT(); }
    double polyProofSize() const { return 0;}//{ return poly_p -> getPS(); }
    
    layeredCircuit C;
    vector<vector<F>> val;        // the output of each gate
    F getCirValue(u8 layer_id, const vector<u32> &ori, u32 u);
    u64 proof_size;
    u64 input_commit_bytes = 0;   // Hyrax commitment to the circuit input (G1 elements)
    vector<G> gens;
    Commit_return cc;

    long long lasso_range_counts = 0;
    static std::vector<u32> lasso_range_indices;
    // Public offset added to val0[lasso_range_indices[k]] before the range
    // check, so a signed value x is checked as x + off in [0, 2^64). Shorter
    // than lasso_range_indices when the trailing entries have offset 0.
    static std::vector<u64> lasso_range_offsets;
    // Input-layer cells that every honest witness sets to 1 (the constant
    // "one" of each gadget). verifier::verifyLasso binds each of them to 1.
    static std::vector<u32> const_one_indices;
    // Prover's copy of the statement cells: the public input (public_idx,
    // public_val) and the cells of the claimed output (output_idx). The
    // verifier uses its own copies (PublicParams), never these.
    static std::vector<u32> public_idx;
    static std::vector<F>   public_val;
    static std::vector<u32> output_idx;
    // Prover message: the claimed output y, val0 at output_idx.
    std::vector<F> claimed_output;
    // Adversarial-harness state (set only by a malicious prover).
    static long long forge_fcx_idx;   // FORGE_FCX: input cell of the first product
    static int       forge_fcx_layer; // FORGE_FCX: layer of the first product
    F execute_real_lasso_lookup_multi_thread(const F &r_point, u32 val_idx);
    F execute_real_lasso_lookup_single_thread(const F &r_point, u32 val_idx);

    // lasso-fork: hooks populated by neuralNetwork.cpp and consumed by
    //   lasso_unstructured::run_exp_lookup() inside verifier::verifyLasso.
    //
    //   exp_lookup_pairs[k]    : (t_idx, E_idx) into val[0] for one (t, E)
    //                            Softmax-table pair to be checked.
    //   exp_table_padded       : the static exp table cast into the field and
    //                            zero-padded to length 2^exp_table_log_size.
    //   exp_table_log_size     : log2 of the padded length (20 for 655360 → 2^20).
    //
    // These are static because the protocol modules read them without
    // changing the existing prover instance API.
    struct ExpLookupPair { u32 t_idx; u32 E_idx; };
    static std::vector<ExpLookupPair> exp_lookup_pairs;
    static std::vector<F>             exp_table_padded;
    static int                        exp_table_log_size;
    // double lasso_time = 0;
    // double commit_time = 0;

    // timer commitment_timer;
    // timer lasso_timer;
    // double total_commitment_time = 0;
    // double total_lasso_time = 0;
    // double total_gkr_time = 0;

    // double accumulated_lasso_time = 0;
    // double accumulated_commitment_time = 0;

    double accumulated_lasso_time = 0;
    double initial_commitment_time = 0;
    //========================================

    // Set the claim point the prover uses for the layer below `layer`
    // (sumcheckInit reads r_u[layer]). Used for the fresh zero-check of a
    // check-only layer.
    void setClaimPoint(int layer, const vector<F> &r) { r_u[layer] = r; }

private:
    quadratic_poly sumcheckUpdateEach(const F &previous_random, bool idx);
    quadratic_poly sumcheckUpdate(const F &previous_random, vector<F> &r_arr);
    

    vector<F>::iterator r_0, r_1;         // current positions
    vector<vector<F>> r_u, r_v;             // next positions

    vector<F> beta_g;
    
    F add_term;
    

    F V_u0, V_u1;

    F alpha, beta, relu_rou;

    

    
    u8 round;          // step within a sumcheck
    u8 sumcheck_id;    // the level

    friend neuralNetwork;
};
__int128 convert(Fr x)	;

#endif //ZKCNN_PROVER_HPP
