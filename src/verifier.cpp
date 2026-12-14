#include <thread>
#include <vector>
//
// Created by 69029 on 3/9/2021.
//
#include "verifier.hpp"
#include "global_var.hpp"
extern u64 g_extra_proof_bytes;   // defined below, next to sum_check_product

// Claims X~(r) / W~(r) left by each matrix-product sumcheck on a region of val0
// (the product's input X, or its weights W). verifyLasso adds each one to the
// input-layer combine, so the values the product used are the committed ones.
// off: the region in the verifier's parameters; poff: the region the
// in-process prover uses to build its share of the combine.
struct FcBindTerm { std::vector<F> r; u64 off; u64 poff; int bits; F claim; };
static std::vector<FcBindTerm> g_fc_binds;

// eq table over `bits` variables, bit b of the index paired with r[b].
static void fc_eq_table(const std::vector<F> &r, int bits, std::vector<F> &out) {
    out.assign(1ull << bits, F_ZERO);
    out[0] = F_ONE;
    for (int b = 0; b < bits; ++b) {
        const u64 h = 1ull << b;
        #pragma omp parallel for schedule(static)
        for (long long j = 0; j < (long long)h; ++j) {
            F t = out[j] * r[b];
            out[j + h] = t;
            out[j] -= t;
        }
    }
}
// lasso-fork: bring in the new Lasso modules. lasso_logup is kept as the
// fallback / older path; lasso_surge is the real Surge-on-decomposable
// implementation for the 16-bit range checks; lasso_unstructured is the c=1
// variant for the exp-table lookup (driven from neuralNetwork via the
// `prover::exp_lookup_pairs` hook we add below).
#include "lasso_logup.hpp"
#include "lasso_surge.hpp"
#include "lasso_unstructured.hpp"
#include <utils.hpp>
#include <circuit.h>
#include <iostream>
#include <omp.h> // OpenMP header for parallelism

#include <fstream>
#include <unistd.h>
#include <string>
#include "transcript.hpp"

// function to get current memory usage in MB
double get_memory_usage() {
    std::ifstream file("/proc/self/status");
    std::string line;
    while (std::getline(file, line)) {
        if (line.substr(0, 6) == "VmRSS:") {
            // Extract the memory usage value from the line
            size_t start = line.find_first_of("0123456789");
            size_t end = line.find_last_of("0123456789");
            if (start != std::string::npos && end != std::string::npos) {
                long value = std::stol(line.substr(start, end - start + 1));
                return value / 1024.0; // Convert from kB to MB
            }
        }
    }
    return 0;
}

//#pragma omp declare reduction(+: F: omp_out = omp_out + omp_in) initializer(omp_priv = F_ZERO)
#pragma omp declare reduction(+: F: omp_out += omp_in) initializer(omp_priv = F_ZERO)
//==========================================

using namespace std;
using namespace mcl::bn;
vector<F> beta_v;
static vector<F> beta_u, beta_gs;



verifier::verifier(prover *pr, const PublicParams &params):
    p(pr), pp(params), C(params.C)
{
    comm=p->cc;
    final_claim_u0.resize(C.size + 2);
    final_claim_v0.resize(C.size + 2);
    prover_time=verifier_time=0;
    matrix_time=0;
    r_u.resize(C.size + 2);
    r_v.resize(C.size + 2);
    // make the prover ready
    p->init();
}

F verifier::getFinalValue(const F &claim_u0, const F &claim_u1, const F &claim_v0, const F &claim_v1) {
    auto test_value = bin_value[0] * (claim_u0 * claim_v0)
                      + bin_value[1] * (claim_u1 * claim_v1)
                      + bin_value[2] * (claim_u1 * claim_v0)
                      + uni_value[0] * claim_u0
                      + uni_value[1] * claim_u1;

    return test_value;
}

void verifier::betaInitPhase1(u8 depth, const F &alpha, const F &beta, const vector<F>::const_iterator &r_0, const vector<F>::const_iterator &r_1, const F &relu_rou) {
    i8 bl = C.circuit[depth].bit_length;
    i8 fft_bl = C.circuit[depth].fft_bit_length;
    i8 fft_blh = C.circuit[depth].fft_bit_length - 1;
    i8 cnt_bl = bl - fft_bl, cnt_bl2 = C.circuit[depth].max_bl_u - fft_bl;


        
            beta_g.resize(1ULL << bl);
            initBetaTable(beta_g, C.circuit[depth].bit_length, r_0, r_1, alpha, beta );
            if (C.circuit[depth].zero_start_id < C.circuit[depth].size)
                for (u32 g = C.circuit[depth].zero_start_id; g < 1ULL << C.circuit[depth].bit_length; ++g)
                    beta_g[g] = beta_g[g] * relu_rou;
            for (size_t _iv = 0; _iv < C.circuit[depth].zero_intervals.size(); ++_iv) {
                unsigned int _lo = C.circuit[depth].zero_intervals[_iv].first;
                unsigned int _hi = C.circuit[depth].zero_intervals[_iv].second;
                if (_hi > (unsigned int)beta_g.size()) _hi = (unsigned int)beta_g.size();
                if (_lo > (unsigned int)beta_g.size()) _lo=(unsigned int)beta_g.size();
                for (u32 g = _lo; g < _hi; ++g) beta_g[g] = beta_g[g] * relu_rou;
            }
            beta_u.resize(1ULL << C.circuit[depth].max_bl_u);
            initBetaTable(beta_u, C.circuit[depth].max_bl_u, r_u[depth].begin(), F_ONE);
    
}

void verifier::betaInitPhase2(u8 depth) {
    beta_v.resize(1ULL << C.circuit[depth].max_bl_v);
    initBetaTable(beta_v, C.circuit[depth].max_bl_v, r_v[depth].begin(), F_ONE);
}

static ThreadSafeQueue<int> workerq,endq;
static std::vector<std::thread> g_phase_threads;   // workers of the current phase
static void join_phase_threads() {
    for (auto &th : g_phase_threads) if (th.joinable()) th.join();
    g_phase_threads.clear();
}

void pred1_worker(const vector<uniGate> &beg, vector<F>& uni_value,vector<F>& beta_g, vector<F>& beta_u,int*&L,int*&R) //F*& uni_value, layer &cur_layer,
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];
        for (auto gate=beg.begin()+l;gate!=beg.begin()+r;gate++) 
        {
            bool idx = gate->lu;
            uni_value[idx]+= beta_g[gate->g] * beta_u[gate->u] * gate->sc;
        }
        endq.Push(idx);
    }
}
void pred2_worker(const vector<binGate> &beg, vector<F>& bin_value,vector<F>& beta_g, vector<F>& beta_u,int*&L,int*&R) //F*& uni_value, layer &cur_layer,
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];
        for (auto gate=beg.begin()+l;gate!=beg.begin()+r;gate++) 
        {
            bin_value[gate->l] += beta_g[gate->g] * beta_u[gate->u] * beta_v[gate->v] * gate->sc;
        }
        endq.Push(idx);
    }
}

void verifier::predicatePhase1(u8 layer_id) 
{    
    auto &cur_layer = C.circuit[layer_id];
    uni_value[0].clear();
    uni_value[1].clear();
    vector<F>  univ[40];
    for(int i=0;i<32;i++)
    {
            univ[i].emplace_back(F(0));
            univ[i].emplace_back(F(0));
    }
    if(C.circuit[layer_id].uni_interval.size()>=2)
    {
        const int thd=32;
        int *L=new int [C.circuit[layer_id].uni_interval.size()],*R=new int [C.circuit[layer_id].uni_interval.size()];
        for (u64 j = 0; j <C.circuit[layer_id].uni_interval.size(); ++j) 
        {
                workerq.Push(j);
                L[j]=cur_layer.uni_interval[j].first;
                R[j]=cur_layer.uni_interval[j].second;
        }
            for(int i=0;i<thd;i++)
            { 
                g_phase_threads.emplace_back(pred1_worker, std::cref(cur_layer.uni_gates),std::ref(univ[i]),std::ref(beta_g),std::ref(beta_u),std::ref(L),std::ref(R));
            }
            while(!workerq.Empty())
                this_thread::sleep_for (std::chrono::microseconds(1));
            while(endq.Size()!=C.circuit[layer_id].uni_interval.size())
                this_thread::sleep_for (std::chrono::microseconds(1));
            endq.Clear(); join_phase_threads();
            for(int i=0;i<thd;i++)
            {
                uni_value[0]+=univ[i][0];
                uni_value[1]+=univ[i][1];
            }
    }
    else for (auto &gate: cur_layer.uni_gates) 
    {
        bool idx = gate.lu;
        uni_value[idx]+= beta_g[gate.g] * beta_u[gate.u] * gate.sc;
    }
    bin_value[0] = bin_value[1] = bin_value[2] = F_ZERO;
}

void verifier::predicatePhase2(u8 layer_id) 
{
    uni_value[0] = uni_value[0] * beta_v[0];
    uni_value[1] = uni_value[1] * beta_v[0];

    auto &cur_layer = C.circuit[layer_id];
    vector<F>  binv[40];
    for(int i=0;i<32;i++)
    {
            binv[i].emplace_back(F(0));
            binv[i].emplace_back(F(0));
            binv[i].emplace_back(F(0));
    }
    if(C.circuit[layer_id].bin_interval.size()>=2)
    {
        const int thd=32;
        int *L=new int [C.circuit[layer_id].bin_interval.size()],*R=new int [C.circuit[layer_id].bin_interval.size()];
        for (u64 j = 0; j <C.circuit[layer_id].bin_interval.size(); ++j) 
        {
                workerq.Push(j);
                L[j]=cur_layer.bin_interval[j].first;
                R[j]=cur_layer.bin_interval[j].second;
        }
            for(int i=0;i<thd;i++)
            { 
                g_phase_threads.emplace_back(pred2_worker, std::cref(cur_layer.bin_gates),std::ref(binv[i]),std::ref(beta_g),std::ref(beta_u),std::ref(L),std::ref(R));
            }
            while(!workerq.Empty())
                this_thread::sleep_for (std::chrono::microseconds(1));
            while(endq.Size()!=C.circuit[layer_id].bin_interval.size())
                this_thread::sleep_for (std::chrono::microseconds(1));
            endq.Clear(); join_phase_threads();
            for(int i=0;i<thd;i++)
            {
                bin_value[0]+=binv[i][0];
                bin_value[1]+=binv[i][1];
                bin_value[2]+=binv[i][2];
            }
    }
    else for (auto &gate: cur_layer.bin_gates)
        bin_value[gate.l] += beta_g[gate.g] * beta_u[gate.u] * beta_v[gate.v] * gate.sc;
}

int g_verifier_verdict = -1;   // 1 = accepted, 0 = rejected, -1 = not run

void verifier::prove(int commit_thread)
{
    // lasso-fork (verdict enforcement): every verifier check returns a
    // verdict, and the proof is accepted only if all of them pass. verifier.cpp
    // is compiled with -DNDEBUG in the Release build, so no check may live in
    // an assert(); the earlier code ignored the return values of verifyGKR()
    // and openCommit(), and openCommit() returned true unconditionally.

    // --- Step 0: transcript, statement and the prover's first messages ---
    // The verifier uses its own public parameters pp (circuit, index lists,
    // geometry, exp table, model commitment, public input X). The prover's
    // messages are its commitment to val0 and the claimed output y.
    fs::Transcript &tr = fs::tr();
    tr.reset("zkgpt-gkr-lasso-hyrax-v1");
    const bool sha_ok = fs::sha256_selftest();
    fprintf(stderr, "[transcript] SHA-256 self-test %s; public-parameter digest %s\n",
            sha_ok ? "passed" : "FAILED", fs::hex32(pp.digest).c_str());
    bool statement_ok = sha_ok;
    tr.label("public-parameters"); tr.bytes(pp.digest, 32);
    tr.label("input"); tr.u64(pp.input_val.size());
    for (const F &x : pp.input_val) tr.fr(x);
    tr.label("model"); tr.u64(pp.model_row_begin); tr.g1s(pp.comW.data(), pp.comW.size());
    const bool shape_ok = checkShape();
    if (!shape_ok) {
        fprintf(stderr, "[verifier] PROOF REJECTED: the proof does not match the public circuit.\n");
        printf("[VERDICT] REJECTED (shape=FAIL)\n");
        fflush(stdout);
        g_verifier_verdict = 0;
        fs::inbox().finish();
        return;
    }
    // With FUZZ_MSG set the verifier stops at the first failed check and
    // reports the last message it read.
    auto fuzz_stop = [&](bool ok, const char *stage) {
        if (ok || !fs::inbox().fuzz()) return false;
        printf("[FUZZ-REJECT] stage=%s %s\n", stage, fs::inbox().where().c_str());
        printf("[VERDICT] REJECTED (first failed check: %s)\n", stage);
        fflush(stdout);
        fs::inbox().finish();
        g_verifier_verdict = 0;
        return true;
    };
    tr.label("input-commitment");
    fs::recv(p->cc.comm, 1ull << (pp.in_log / 2), fs::MSG_COMMITMENT, "input-commitment");
    tr.label("claimed-output"); tr.u64(p->claimed_output.size());
    if (!p->claimed_output.empty())
        fs::recv(p->claimed_output.data(), p->claimed_output.size(), fs::MSG_CLAIM, "claimed-output");
    if (p->claimed_output.size() != pp.output_idx.size()) {
        statement_ok = false;
        fprintf(stderr, "[verifier] the claimed output has %zu values, the statement %zu (%d x %d)\n",
                p->claimed_output.size(), pp.output_idx.size(), pp.out_rows, pp.out_cols);
    }
    {
        // The reported statement: X is the verifier's, y is the prover's claim
        // (bound to val0 in the input-layer combine).
        fs::Sha256 hy;
        for (const F &y : p->claimed_output) { uint8_t b[64]; size_t n = y.serialize(b, sizeof(b)); hy.update(b, n); }
        uint8_t dy[32]; hy.final(dy);
        std::string first;
        for (size_t k = 0; k < p->claimed_output.size() && k < 4; ++k) {
            const F &y = p->claimed_output[k];
            first += (k ? " " : "") + std::string(y.isNegative() ? "-" : "") + (y.isNegative() ? -y : y).getStr(10);
        }
        printf("[STATEMENT] input X: %zu values; claimed output y: %zu values (%d x %d), sha256(y)=%s, y[0..3]=%s\n",
               pp.input_val.size(), p->claimed_output.size(), pp.out_rows, pp.out_cols,
               fs::hex32(dy).c_str(), first.c_str());
        fflush(stdout);
    }
    {
        // Statement bound: every public input value X lies in [-2^63, 2^63),
        // the bound the soundness analysis (tools/smt_gadgets, "Bounds used")
        // takes for the input of the first LayerNorm, which has no range check.
        Fr two63 = Fr(1); for (int b = 0; b < 63; ++b) two63 = two63 + two63;
        size_t bad = 0, first = 0;
        for (size_t k = 0; k < pp.input_val.size(); ++k) {
            const Fr x = pp.input_val[k] + two63;   // in [0, 2^64) iff X in range
            uint8_t b[32] = {0};
            x.getLittleEndian(b, sizeof(b));
            bool ok = true;
            for (int i = 8; i < 32; ++i) if (b[i]) { ok = false; break; }
            if (!ok) { if (!bad) first = k; ++bad; }
        }
        if (bad) {
            statement_ok = false;
            const F &x = pp.input_val[first];
            fprintf(stderr, "[verifier] statement: %zu public input value(s) outside [-2^63, 2^63); first X[%zu] = %s%s\n",
                    bad, first, x.isNegative() ? "-" : "", (x.isNegative() ? -x : x).getStr(10).c_str());
        }
    }
    if (fuzz_stop(statement_ok, "statement")) return;

    // --- Step 1: the input commitment must contain the committed model ---
    bool model_ok = !pp.comW.empty();
    {
        const u64 r0 = pp.model_row_begin;
        const u64 nrows = 1ull << (pp.in_log / 2);
        if (r0 + pp.comW.size() > nrows) model_ok = false;
        for (size_t r = 0; r < pp.comW.size() && model_ok; ++r)
            if (!(p->cc.comm[r0 + r] == pp.comW[r])) model_ok = false;
        if (!model_ok)
            fprintf(stderr, "[verifier] PROOF REJECTED: the input commitment does not contain the committed model.\n");
    }
    if (fuzz_stop(model_ok, "model")) return;

    // --- Step 2: GKR ---
    // Accounting check (print only): wall time of each step against the
    // prover / verifier timer increments in it.
    auto acct = [&](const char *step, std::chrono::high_resolution_clock::time_point t0, double p0, double v0, double l0) {
        const double w = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        const double dp = prover_time - p0 + (p->accumulated_lasso_time - l0), dv = verifier_time - v0;
        fprintf(stderr, "[ACCT] %s: wall %.3f s, prover %.3f s, verifier %.3f s, in neither %.3f s\n", step, w, dp, dv, w - dp - dv);
    };
    auto acct_t0 = std::chrono::high_resolution_clock::now();
    double acct_p0 = prover_time, acct_v0 = verifier_time, acct_l0 = p->accumulated_lasso_time;
    bool gkr_ok = verifyGKR();
    acct("GKR incl. matrix products", acct_t0, acct_p0, acct_v0, acct_l0);
    // This is the absolute CPU time spent on GKR arithmetic
    double gkr_snapshot = prover_time;
    if (fuzz_stop(gkr_ok, "gkr")) return;
    if (!gkr_ok) {
        fprintf(stderr, "[verifier] PROOF REJECTED: GKR verification failed.\n");
        fs::inbox().finish();
        printf("[VERDICT] REJECTED (statement=%s, model=%s, gkr=FAIL)\n", statement_ok ? "ok" : "FAIL", model_ok ? "ok" : "FAIL");
        fflush(stdout);
        g_verifier_verdict = 0;
        return;
    }

    // --- Step 3: Lasso lookups + input-layer claim (with witness binding) ---
    p->release_gkr_buffers();
    beta_g.clear(); beta_g.shrink_to_fit();
    beta_u.clear(); beta_u.shrink_to_fit();
    beta_v.clear(); beta_v.shrink_to_fit();
    acct_t0 = std::chrono::high_resolution_clock::now();
    acct_p0 = prover_time; acct_v0 = verifier_time; acct_l0 = p->accumulated_lasso_time;
    bool lasso_ok = verifyLasso();
    acct("lookups + input-layer combine", acct_t0, acct_p0, acct_v0, acct_l0);
    double lasso_snapshot = p->accumulated_lasso_time;
    if (!lasso_ok) {
        fprintf(stderr, "[verifier] PROOF REJECTED: lookup or input-layer check failed.\n");
    }
    if (fuzz_stop(lasso_ok, "lookups+input-layer")) return;

    // --- Step 4: Opening of the committed circuit input at the input-layer point ---
    acct_t0 = std::chrono::high_resolution_clock::now();
    acct_p0 = prover_time; acct_v0 = verifier_time; acct_l0 = p->accumulated_lasso_time;
    bool open_ok = openCommit();
    acct("input opening", acct_t0, acct_p0, acct_v0, acct_l0);
    if (!open_ok) {
        fprintf(stderr, "[verifier] PROOF REJECTED: input commitment opening failed.\n");
    }

    if (fuzz_stop(open_ok, "input-opening")) return;
    fs::inbox().finish();

    bool accepted = statement_ok && model_ok && gkr_ok && lasso_ok && open_ok;
    g_verifier_verdict = accepted ? 1 : 0;
    printf("[VERDICT] %s (statement=%s, model=%s, gkr=%s, lookups+input-layer=%s, input-opening=%s)\n",
           accepted ? "ACCEPTED" : "REJECTED", statement_ok ? "ok" : "FAIL", model_ok ? "ok" : "FAIL",
           gkr_ok ? "ok" : "FAIL", lasso_ok ? "ok" : "FAIL", open_ok ? "ok" : "FAIL");
    fflush(stdout);

    // Final Report Calculation (Summing parts instead of subtracting)
    double model_commit = p->initial_commitment_time;
    // Input-layer combine sumcheck (init, rounds, beta tables) and the prover
    // side of the input opening: prover_time after the GKR snapshot. Counted
    // in the total, as the release's "Total Prover time" counts them.
    double combine_open = prover_time - gkr_snapshot;
    double total_cpu    = model_commit + gkr_snapshot + lasso_snapshot + combine_open;

    printf("\n================================================\n");
    printf("      FINAL CRYPTOGRAPHIC AUDIT REPORT\n");
    printf("================================================\n");
    printf("1. Hyrax Model Commitment:         %7.2f s\n", model_commit);
    printf("2. GKR Layers (Arithmetic):        %7.2f s\n", gkr_snapshot);
    printf("3. Lasso Range Proof (Batch MSM):  %7.2f s\n", lasso_snapshot);
    printf("4. Input-layer combine + opening:  %7.2f s\n", combine_open);
    printf("------------------------------------------------\n");
    printf("TOTAL PROVER CPU TIME:             %7.2f s\n", total_cpu);
    printf("TOTAL VERIFIER TIME:               %7.2f s\n", verifier_time);
    printf("TOTAL PROOF SIZE:                  %7.2f KB\n", (double)(p->proof_size + p->input_commit_bytes + g_extra_proof_bytes) / 1024.0);
    printf("  of which input commitment:       %7.2f KB\n", (double)(p->input_commit_bytes) / 1024.0);
    printf("  of which matmul/combine sumcheck + input opening: %7.2f KB\n", (double)(g_extra_proof_bytes) / 1024.0);
    printf("FIAT-SHAMIR TRANSCRIPT:            %llu bytes absorbed, %llu challenges, %.3f s hashing\n",
           (unsigned long long)tr.num_bytes(), (unsigned long long)tr.num_challenges(), tr.seconds());
    printf("VERIFIER SETUP (public parameters): circuit %.2f s, model commitment %.2f s, digest %.2f s\n",
           pp.build_seconds, pp.commit_seconds, pp.digest_seconds);
    printf("================================================\n\n");

   
    //=====================================================================================

    
  
}

// The proof must have the public shape: the in-process prover's circuit and
// its input commitment have the sizes of pp. Every size and index the
// verifier uses afterwards comes from pp.
bool verifier::checkShape()
{
    bool ok = true;
    const layeredCircuit &PC = p->C;
    if (PC.size != C.size || PC.circuit.size() != C.circuit.size() || C.circuit.size() != C.size) ok = false;
    for (int i = 0; ok && i < (int)C.size; ++i) {
        const layer &a = PC.circuit[i], &b = C.circuit[i];
        if (a.ty != b.ty || a.size != b.size || a.bit_length != b.bit_length ||
            a.max_bl_u != b.max_bl_u || a.max_bl_v != b.max_bl_v || a.need_phase2 != b.need_phase2 ||
            a.bit_length_u[0] != b.bit_length_u[0] || a.bit_length_u[1] != b.bit_length_u[1] ||
            a.bit_length_v[0] != b.bit_length_v[0] || a.bit_length_v[1] != b.bit_length_v[1])
            ok = false;
    }
    if (ok && (C.circuit[0].bit_length > 28 || pp.in_log != C.circuit[0].bit_length)) ok = false;  // prover tables hold 2^28
    if (ok && (p->val.size() < C.size || p->val[0].size() != pp.in_size)) ok = false;
    if (ok && (p->cc.l != pp.in_log || p->cc.comm == nullptr || p->cc.w == nullptr)) ok = false;
    if (ok && p->mat_val == nullptr) ok = false;
    for (int t = 0; ok && t < pp.nfc; ++t) if (p->mat_val[t] == nullptr) ok = false;
    if (!ok) fprintf(stderr, "[verifier] circuit, input size or commitment size differs from the public parameters\n");
    return ok;
}

Fr * init_book_keeping(int m,int n,vector<Fr> &vec,int offset, vector<Fr> & ra)
{
    assert(ra.size()==m+n);
    Fr* pa[30];
    for(int j=0;j<=n;j++)
    {
        pa[j]=new Fr[1<<(m+n-j)];
    }
    int t=min((1<<(m+n)),(int)vec.size()-offset);
    memset(pa[0]+t,0,sizeof(Fr)*((1<<(m+n))-t));
    
    for(int j=0;j<t;j++)
        pa[0][j]=vec[j+offset];
    for(int j=1;j<=n;j++)
    {
        for(int kp=0;kp<(1<<(m+n-j));kp++)
        {
            pa[j][kp]=pa[j-1][kp+(1<<(m+n-j))]*ra[m+n-j]+pa[j-1][kp]*(1-ra[m+n-j]);
        }
    }
    for(int j=0;j<n;j++)
    {
        delete [] pa[j];
    }
    return pa[n];
}
Fr fm[1<<8][65536];
Fr * init_book_keeping_fast(int m,int n,int* vec,vector<Fr> & ra)
{
    assert(ra.size()==m+n);
    timer tt;
    
    Fr* ret=new Fr[1<<m];
    Fr *eqq=new Fr[1<<n],*eq1=new Fr[1<<(n/2)],*eq2=new Fr[1<<(n/2)];
    
    for(int j=0;j<(1<<n);j++)
    {
        eqq[j]=1;
        for(int i=0;i<n;i++)
        {
            if(j&(1<<(n-1-i)))
                eqq[j]*=ra[m+n-1-i];
            else
                eqq[j]*=1-ra[m+n-1-i];
        }
    }
    for(int j=0;j<(1<<(n/2));j++)
    {
        eq1[j]=1;
        for(int i=0;i<n/2;i++)
        {
            if(j&(1<<(n/2-1-i)))
                eq1[j]*=ra[m+n-1-i];
            else
                eq1[j]*=1-ra[m+n-1-i];
        }
    }
    for(int j=0;j<(1<<(n/2));j++)
    {
        eq2[j]=1;
        for(int i=0;i<n/2;i++)
        {
            if(j&(1<<(n/2-1-i)))
                eq2[j]*=ra[m+n/2-1-i];
            else
                eq2[j]*=1-ra[m+n/2-1-i];
        }
    }
    std::vector<std::thread> threads1,threads2;
    int num_threads=32;
    int chunk_size = (1<<(n/2))/num_threads;
    auto worker1 = [&](int start_id, int end_id) 
    {
        for(int R=start_id;R<end_id;R++)
        {
            fm[R][0]=0;
            fm[R][1]=eq2[R];
            for(int i=2;i<(1<<16);i++)
                fm[R][i]=fm[R][i-1]+eq2[R];
        }
    };
    for (int t = 0; t < num_threads; t++) 
    {
        int start_col = t * chunk_size;
        int end_col = min(start_col + chunk_size, (1<<(n/2)));
        threads1.emplace_back(worker1, start_col, end_col);
    }
    for (auto &th : threads1) 
    {
        if (th.joinable())
            th.join();
    }
    auto worker2 = [&](int start_id, int end_id) 
    {
        for(int kp=start_id;kp<end_id;kp++)
        {
            ret[kp]=0;
            Fr sum=0;
            for(int L=0;L<(1<<(n/2));L++)
            {
                Fr sumL=0;
                for(int R=0;R<(1<<(n/2));R++)
                {
                    int j=((L<<(n/2))+R)<<m;
                    if(vec[kp+j]!=0)
                        sumL+=fm[R][vec[kp+j]];
                }
                sum+=eq1[L]*sumL;
            }
            ret[kp]=sum;
        }
    };
    chunk_size = (1<<m)/num_threads;
    for (int t = 0; t < num_threads; t++) 
    {
        int start_col = t * chunk_size;
        int end_col = min(start_col + chunk_size, (1<<m));
        threads2.emplace_back(worker2, start_col, end_col);
    }
    for (auto &th : threads2) 
    {
        if (th.joinable())
            th.join();
    }
    return ret;
}

void sc_last_worker(Fr& A, Fr&B,Fr&C,Fr*& read_1,Fr*& read_2,Fr*& write_1,Fr*& write_2, int*& L,int*& R,Fr ran)
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];
        for(int kp=l;kp<r;kp++)
        {
            Fr & c=read_1[kp<<1|1], &d=read_1[kp<<1];
                if(c==d)
                    write_1[kp]=d;
                else
                    write_1[kp]=(c-d)*ran+d;
                Fr & a=read_2[kp<<1|1], &b=read_2[kp<<1];
                if(a==b)
                    write_2[kp]=b;
                else
                    write_2[kp]=(a-b)*ran+b;
                if(kp&1)
                {
                    bool az=write_2[kp-1].isZero(),bz=write_2[kp].isZero();
                    if(az && bz)
                        continue;
                    //if(!az)
                        A+=write_1[kp-1]*write_2[kp-1];
                    //if(!bz)
                        B+=write_1[kp]*write_2[kp];
                    C+=(write_1[kp]+write_1[kp]-write_1[kp-1])*(write_2[kp]+write_2[kp]-write_2[kp-1]);
                }
        }
        endq.Push(idx);
    }
}

void sc_last_worker_first(Fr& A, Fr&B,Fr&C,Fr*& read_1,Fr*& read_2, int*& L,int*& R)
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];
        for(int k=l;k<r;k++)
        {
            if(k&1)
            {
                bool a_z=read_2[k].isZero(),b_z=read_2[k-1].isZero();
                if(a_z && b_z)
                    continue;
                B+=read_1[k]*read_2[k];
                C+=(read_1[k]+read_1[k]-read_1[k-1])*(read_2[k]+read_2[k]-read_2[k-1]); 
            }
            else if(!read_2[k].isZero())
                A+=read_1[k]*read_2[k];  
        }
        endq.Push(idx);
    }
}



// lasso-fork (verdict enforcement): set when a matrix-multiplication
// sumcheck check fails; verifyGKR() rejects on it. Replaces exit(0) and an
// assert() that -DNDEBUG removed.
static bool g_fc_sumcheck_fail = false;

// Proof bytes the original counter omits: matrix-product sumcheck messages,
// the input-layer combine sumcheck, and the input Hyrax opening. Added to the
// reported proof size in prove().
u64 g_extra_proof_bytes = 0;

pair<Fr,Fr> sum_check_product(Fr* f,Fr* g,int m,Fr* r,Fr ans,const std::string &phase)
{
    g_extra_proof_bytes += 3 * F_BYTE_SIZE;            // round polynomial (degree 2)
    if (m == 0) g_extra_proof_bytes += 2 * F_BYTE_SIZE; // final claims f(r), g(r)
    Fr A=0,B=0,C=0;
    Fr *zf=new Fr[1<<m], *zg=new Fr[1<<m];
    for(int k=0;k<(1<<m);k++)
    {
        zf[k]=2*f[k*2+1]-f[k*2];
        zg[k]=2*g[k*2+1]-g[k*2];
        C+=zf[k]*zg[k];
    }
    for(int k=0;k<(1<<(m+1));k++)
    {
        if(k&1)
            B+=f[k]*g[k];
        else
        {
            A+=f[k]*g[k];
        }
    }
    Fr a=(C+A)/2-B,b=2*B-C/2-3*A/2,c=A;
    // Prover-side consistency of the round polynomial with its own tables.
    if(!(a+b+c-B).isZero())
    {
        cout<<"sum check fail! order 1 "<<m<<endl;
        g_fc_sumcheck_fail = true;
    }
    if(!(4*a+2*b+c-C).isZero())
    {
        cout<<"sum check fail! order 2 "<<m<<endl;
        g_fc_sumcheck_fail = true;
    }
    // The verifier receives the round polynomial, checks it against the
    // running claim, and draws the round challenge after it.
    {
        Fr msg[3] = {a, b, c};
        fs::recv(msg, 3, fs::MSG_SUMCHECK, phase);
        a = msg[0]; b = msg[1]; c = msg[2];
    }
    Fr g1=a+b+c,g0=c;
    if(!(ans-(g1+g0)).isZero())
    {
        cout<<"ans!=g(0)+g(1) "<<m<<endl;
        g_fc_sumcheck_fail = true;
        if (fs::inbox().fuzz()) return make_pair(F_ZERO, F_ZERO);
    }
    r[0] = fs::tr().challenge();
    Fr send_r=r[0];
    Fr * new_f=new Fr[1<<m], *new_g=new Fr[1<<m];
    for(int k=0;k<(1<<m);k++)
    {
        new_f[k]=(1-send_r)*f[k*2]+(send_r)*f[k*2+1];
        new_g[k]=(1-send_r)*g[k*2]+(send_r)*g[k*2+1];
    }
    Fr new_ans=send_r*send_r*a+send_r*b+c; //g(r)
    if(m==0)
    {
        // Final claims X~(r), W~(r): checked here against the reduced claim
        // and later against val0 in the input-layer combine.
        Fr fx = new_f[0], fw = new_g[0];
        fs::recv(fx, fw, fs::MSG_CLAIM, phase + ":claims");
        if (!(new_ans-fx*fw).isZero()) {
            cout<<"sum check fail! final claim "<<endl;
            g_fc_sumcheck_fail = true;
        }
        return make_pair(fx,fw);
    }
    else
        return sum_check_product(new_f,new_g,m-1,r+1,new_ans,phase);
}


bool verifier::verifyGKR()
{
    fs::Transcript &tr = fs::tr();
    F alpha = F_ONE, beta = F_ZERO, relu_rou, final_claim_u1, final_claim_v1;
    std::vector<std::vector<F>> zc_points(C.size + 1);   // fresh zero-check points
    g_fc_binds.clear();
    tr.label("gkr");
    r_u[C.size] = tr.challenges(C.circuit[C.size - 1].bit_length);
    vector<F>::const_iterator r_0 = r_u[C.size].begin();
    vector<F>::const_iterator r_1;

    // Claim on the top layer. When the public circuit makes it a zero-check
    // layer (its zero region covers every gate), the claim is 0 and no
    // prover value is read; otherwise it is the prover's output message.
    const layer &top = C.circuit[C.size - 1];
    bool top_zero = top.zero_start_id == 0;
    for (const auto &z : top.zero_intervals) if (z.first == 0 && z.second >= top.size) top_zero = true;
    F previousSum = F_ZERO;
    if (!top_zero) {
        previousSum = p->Vres(r_0, top.size, top.bit_length, C.size - 1);
        fs::recv(previousSum, fs::MSG_CLAIM, "gkr:output");
    }
    timer ptimer,vtimer;
    timer mat_timer;
    ptimer.start();
    p -> sumcheckInitAll(r_0);
    ptimer.stop();
    prover_time+=ptimer.elapse_sec();
    int fc_cnt=0,now_fc_id;
    Fr prev_u1=0,prev_v1=0;
    for (int i = C.size - 1; i; --i)
    {
        if(C.circuit[i].ty==layerType::FCONN)
            fc_cnt++;
    }
    if (fc_cnt != pp.nfc) {
        fprintf(stderr, "Verification fail, the public circuit has %d products, the parameters %d\n", fc_cnt, pp.nfc);
        return false;
    }

    timer init,sc;
    double init_t=0,sc_t=0;
    double matrix_tt_time=0;
    for (int i = C.size - 1; i; --i)
    {
        timer tmp;
        tmp.start();
        auto &cur = C.circuit[i];
        if (i + 1 < C.size && C.circuit[i + 1].ty == layerType::FCONN) {
            // The matrix product above reads its input from val0, so nothing
            // above consumes this layer: it is a pure check layer (rounding or
            // softmax division). The FC branch leaves alpha = beta = 0, which
            // would weight every gate by zero. Zero-check it at a fresh point.
            zc_points[i] = tr.challenges(cur.bit_length);
            p->setClaimPoint(i + 1, zc_points[i]);
            r_0 = zc_points[i].begin();
            alpha = F_ONE;
            beta = F_ZERO;
            previousSum = F_ZERO;
        }
        ptimer.start();
        p->sumcheckInit(alpha, beta);
        ptimer.stop();
        prover_time+=ptimer.elapse_sec();

        // phase 1
        if (cur.zero_start_id < cur.size || !cur.zero_intervals.empty())
        {
            relu_rou = tr.challenge();
        }
        else
            relu_rou = F_ONE;
        F previousRandom = F_ZERO;
        if(C.circuit[i].ty==layerType::FCONN)   //substitute matrix with thaler13
        {
            now_fc_id=--fc_cnt;
            int n,m,k;
            n=ceilPow2BitLength(pp.fc_input_row[now_fc_id]);
            k=ceilPow2BitLength(pp.fc_col[now_fc_id]);
            m=ceilPow2BitLength(pp.fc_row[now_fc_id]);
            // The prover's messages for this product are computed from its X
            // (val0 at its input offset) and its weight table. Both must have
            // the public size before they are read.
            const long long px_off = (long long)p->fc_input_id[now_fc_id];
            if (px_off < 0 || (u64)px_off > p->val[0].size() || n + m > 30 || k + m > 30) {
                fprintf(stderr, "Verification fail, matrix product %d: input offset or size out of range\n", now_fc_id);
                return false;
            }
            {
                const int *mv = p->mat_val[now_fc_id];
                const long long cnt = 1ll << (m + k);
                bool tbl_ok = true;
                #pragma omp parallel for reduction(&&:tbl_ok) schedule(static)
                for (long long j = 0; j < cnt; ++j) if (mv[j] < 0 || mv[j] >= 65536) tbl_ok = false;
                if (!tbl_ok) {
                    fprintf(stderr, "Verification fail, matrix product %d: weight table entry outside [0, 65536)\n", now_fc_id);
                    return false;
                }
            }
            r_u[i].resize(m+n);
            r_v[i].resize(m+k);
            for (int j = m; j < m+n; ++j)
                r_u[i][j]=r_u[i+1][j-m+k];
            for (int j = m; j < m+k; ++j)
                r_v[i][j]=r_u[i+1][j-m];

            prev_u1=final_claim_u1;
            previousRandom = F_ZERO;
            Fr sum=0;
            ptimer.start();
            mat_timer.start();
            Fr* pa=init_book_keeping(m,n,p->val[0],(int)px_off,r_u[i]);
            Fr* pb=init_book_keeping_fast(m,k,p->mat_val[now_fc_id],r_v[i]);
            // r_u[i][0..m) are the round challenges, derived inside.
            pair<Fr,Fr> oracle=sum_check_product(pa,pb,m-1,r_u[i].data(),prev_u1,fs::phase_str("gkr:L%lld:matmul-u", i));
            for (int j = 0; j < m; ++j) r_v[i][j] = r_u[i][j];
            if (g_fc_sumcheck_fail) {
                fprintf(stderr, "Verification fail, matrix-multiplication sumcheck, circuit %d\n", i);
                return false;
            }
            // The rounding layer above left two claims on this product's output:
            // at its u point (checked above) and at its v point. The v claim is
            // checked by a second matrix-product sumcheck.
            pair<Fr,Fr> oracle2;
            std::vector<F> ru2, rv2;
            const bool have_v = (~C.circuit[i + 1].bit_length_v[1]) != 0;
            if (have_v) {
                ru2.resize(m+n); rv2.resize(m+k);
                for (int j = m; j < m+n; ++j) ru2[j] = r_v[i+1][j-m+k];
                for (int j = m; j < m+k; ++j) rv2[j] = r_v[i+1][j-m];
                Fr* pa2=init_book_keeping(m,n,p->val[0],(int)px_off,ru2);
                Fr* pb2=init_book_keeping_fast(m,k,p->mat_val[now_fc_id],rv2);
                oracle2=sum_check_product(pa2,pb2,m-1,ru2.data(),final_claim_v1,fs::phase_str("gkr:L%lld:matmul-v", i));
                for (int j = 0; j < m; ++j) rv2[j] = ru2[j];
                if (g_fc_sumcheck_fail) {
                    fprintf(stderr, "Verification fail, matrix-multiplication sumcheck (v claim), circuit %d\n", i);
                    return false;
                }
            }
            mat_timer.stop();
            ptimer.stop();
            matrix_time+=mat_timer.elapse_sec();
            prover_time+=ptimer.elapse_sec();
            // The final evaluations of X and W are claims on val0: X is the
            // previous layer's output region, W the committed weights. Both are
            // checked in the input-layer combine (verifyLasso) at the regions of
            // the public parameters, so neither the prover's in-memory X nor its
            // weight table is trusted.
            const u64 x_off = (u64)pp.fc_input_id[now_fc_id];
            const u64 w_off = (u64)pp.fc_start_id[now_fc_id];
            const u64 px = (u64)px_off, pw = (u64)p->fc_start_id[now_fc_id];
            g_fc_binds.push_back({r_u[i], x_off, px, m+n, oracle.first});
            g_fc_binds.push_back({r_v[i], w_off, pw, m+k, oracle.second});
            if (have_v) {
                g_fc_binds.push_back({ru2, x_off, px, m+n, oracle2.first});
                g_fc_binds.push_back({rv2, w_off, pw, m+k, oracle2.second});
            }
            final_claim_u0[i]=oracle.first;
            final_claim_u1=0;
            final_claim_v0[i]=oracle.second;
            final_claim_v1=0;
        }
        else
        {
            timer normal_timer;
            normal_timer.start();
            ptimer.start();
            p->sumcheckInitPhase1(relu_rou);
            ptimer.stop();
            prover_time+=ptimer.elapse_sec();
            r_u[i].assign(cur.max_bl_u, F_ZERO);
            sc.start();
            for (i8 j = 0; j < cur.max_bl_u; ++j)
            {
                F cur_claim, nxt_claim;
                ptimer.start();
                quadratic_poly poly = p->sumcheckUpdate1(previousRandom);
                ptimer.stop();
                prover_time+=ptimer.elapse_sec();


                vtimer.start();
                fs::recv(poly, fs::MSG_SUMCHECK, fs::phase_str("gkr:L%lld:phase1", i));
                cur_claim = poly.eval(F_ZERO) + poly.eval(F_ONE);

                if (cur_claim != previousSum)
                {
                    cerr << cur_claim << ' ' << previousSum << endl;
                    fprintf(stderr, "Verification fail, phase1, circuit %d, current bit %d\n", i, j);
                    return false;
                }
                r_u[i][j] = tr.challenge();
                nxt_claim = poly.eval(r_u[i][j]);
                vtimer.stop();
                verifier_time+=vtimer.elapse_sec();
                previousRandom = r_u[i][j];
                previousSum = nxt_claim;
            }
            sc.stop();
            sc_t+=sc.elapse_sec();
            prev_u1=final_claim_u1;
            ptimer.start();
            p->sumcheckFinalize1(previousRandom, final_claim_u0[i], final_claim_u1);
            ptimer.stop();
            prover_time+=ptimer.elapse_sec();
            // The wiring predicate and its beta tables are the verifier's own
            // work, so they are timed as verifier time.
            vtimer.start();
            fs::recv(final_claim_u0[i], final_claim_u1, fs::MSG_CLAIM, fs::phase_str("gkr:L%lld:claims-u", i));
            betaInitPhase1(i, alpha, beta, r_0, r_1, relu_rou);
            predicatePhase1(i);
            vtimer.stop();
            verifier_time+=vtimer.elapse_sec();

            if (cur.need_phase2)
            {
                timer normal_timer2;
                normal_timer2.start();
                r_v[i].assign(cur.max_bl_v, F_ZERO);

                ptimer.start();
                p->sumcheckInitPhase2();
                ptimer.stop();
                prover_time+=ptimer.elapse_sec();
                previousRandom = F_ZERO;
                sc.start();
                for (u32 j = 0; j < cur.max_bl_v; ++j)
                {
                        ptimer.start();
                        quadratic_poly poly = p->sumcheckUpdate2(previousRandom);
                        ptimer.stop();
                        prover_time+=ptimer.elapse_sec();
                        vtimer.start();
                        fs::recv(poly, fs::MSG_SUMCHECK, fs::phase_str("gkr:L%lld:phase2", i));
                        if (poly.eval(F_ZERO) + poly.eval(F_ONE) != previousSum)
                        {
                            fprintf(stderr, "Verification fail, phase2, circuit level %d, current bit %d, total is %d\n", i, j,
                                    cur.max_bl_v);
                            return false;
                        }
                        r_v[i][j] = tr.challenge();
                        vtimer.stop();
                        verifier_time+=vtimer.elapse_sec();
                        previousRandom = r_v[i][j];
                        previousSum = poly.eval(previousRandom);
                }
                sc.stop();
                sc_t+=sc.elapse_sec();
                prev_v1=final_claim_v1;
                ptimer.start();
                p->sumcheckFinalize2(previousRandom, final_claim_v0[i], final_claim_v1);
                ptimer.stop();
                prover_time+=ptimer.elapse_sec();
                vtimer.start();
                fs::recv(final_claim_v0[i], final_claim_v1, fs::MSG_CLAIM, fs::phase_str("gkr:L%lld:claims-v", i));
                betaInitPhase2(i);
                predicatePhase2(i);
                vtimer.stop();
                verifier_time+=vtimer.elapse_sec();
            }

        }


        vtimer.start();
        if (C.circuit[i].ty!=layerType::FCONN )  // for thaler13 no need to check this
        {
            F test_value = getFinalValue(final_claim_u0[i], final_claim_u1, final_claim_v0[i], final_claim_v1);
            if(previousSum != test_value)
            {
                std::cerr << test_value << ' ' << previousSum << std::endl;
                fprintf(stderr, "Verification fail, final check, circuit %d\n", i);
                return false;
            }
        }



        if (~cur.bit_length_u[1])
            alpha = tr.challenge();
        else
            alpha.clear();
        if ((~cur.bit_length_v[1]) || cur.ty == layerType::FFT)
            beta = tr.challenge();
        else
            beta.clear();
        previousSum = alpha * final_claim_u1 + beta * final_claim_v1;
        vtimer.stop();
        verifier_time+=vtimer.elapse_sec();

        r_0 = r_u[i].begin();
        r_1 = r_v[i].begin();
        beta_u.clear();
        beta_v.clear();
        tmp.stop();
    }


    return true;
}

bool verifier::verifyLasso()
{
    timer ptimer,vtimer;
    auto &cur = C.circuit[0];
    bool input_ok = true;

    // lasso-fork (witness binding, step 1): run the two lookup arguments
    // first. Each commits to its lookup vectors, the verifier picks a random
    // point z over the lookup index space, and the committed vectors are
    // opened at z. Step 2 below ties those openings to the circuit witness.
    bool lasso_sound = true;
    lasso_core::LassoBenchmark bench_A, bench_B;
    {
        // lasso-fork: BUILD MARKER + diagnostics. If you run a stale
        // binary that does NOT contain this code, none of these messages will
        // appear and `accumulated_lasso_time` will read 0.00. The marker also
        // identifies the exact wiring in this binary so we can be sure the
        // Surge + c=1 unstructured Lasso variants are the ones actually in
        // use, not the older LogUp placeholder.
        std::fprintf(stderr,
            "\n[BUILD-MARKER:Lasso2025] verifyLasso reached the new Lasso "
            "block.\n"
            "  Wiring: Variant A = lasso_surge::run_range_check (Surge, c=4)\n"
            "          Variant B = lasso_unstructured::run_exp_lookup (c=1)\n"
            "  prover::lasso_range_indices.size() = %zu\n"
            "  prover::exp_lookup_pairs.size()    = %zu\n"
            "  prover::exp_table_padded.size()    = %zu (log_N=%d)\n",
            prover::lasso_range_indices.size(),
            prover::exp_lookup_pairs.size(),
            prover::exp_table_padded.size(),
            prover::exp_table_log_size);
        std::fflush(stderr);

        auto t_A0 = std::chrono::high_resolution_clock::now();
        std::fprintf(stderr,
            "[BUILD-MARKER:Lasso2025] >> entering lasso_surge::run_range_check\n");
        std::fflush(stderr);
        bench_A = lasso_surge::run_range_check(p);
        auto t_A1 = std::chrono::high_resolution_clock::now();
        double t_A = std::chrono::duration<double>(t_A1 - t_A0).count();
        std::fprintf(stderr,
            "[BUILD-MARKER:Lasso2025] << Surge returned in %.3f s, sound=%s\n",
            t_A, bench_A.sound ? "TRUE" : "FALSE");
        std::fflush(stderr);
        if (!bench_A.sound) {
            std::cerr << "[verifyLasso] Surge range-check Lasso FAILED — "
                         "refusing to accept proof.\n";
        }

        auto t_B0 = std::chrono::high_resolution_clock::now();
        std::fprintf(stderr,
            "[BUILD-MARKER:Lasso2025] >> entering lasso_unstructured::run_exp_lookup\n");
        std::fflush(stderr);
        // The table is the verifier's (pp): its evaluation T~(z) in the
        // memory check is computed from it.
        bench_B = lasso_unstructured::run_exp_lookup(
            p, prover::exp_lookup_pairs, pp.exp_table, pp.exp_log);
        auto t_B1 = std::chrono::high_resolution_clock::now();
        double t_B = std::chrono::duration<double>(t_B1 - t_B0).count();
        std::fprintf(stderr,
            "[BUILD-MARKER:Lasso2025] << Unstructured returned in %.3f s, sound=%s\n",
            t_B, bench_B.sound ? "TRUE" : "FALSE");
        // Accounting check (print only): wall time of each lookup argument
        // against its prover and verifier timers; the rest is in neither.
        std::fprintf(stderr, "[ACCT] Surge range check: wall %.3f s, prover %.3f s, verifier %.3f s, in neither %.3f s\n",
                     t_A, bench_A.prover_time_s, bench_A.verifier_time_s, t_A - bench_A.prover_time_s - bench_A.verifier_time_s);
        std::fprintf(stderr, "[ACCT] exp lookup: wall %.3f s, prover %.3f s, verifier %.3f s, in neither %.3f s\n",
                     t_B, bench_B.prover_time_s, bench_B.verifier_time_s, t_B - bench_B.prover_time_s - bench_B.verifier_time_s);
        std::fprintf(stderr,
            "[BUILD-MARKER:Lasso2025] p->accumulated_lasso_time = %.3f s "
            "(should equal Surge.t + Unstructured.t)\n",
            p->accumulated_lasso_time);
        std::fflush(stderr);
        if (!bench_B.sound) {
            std::cerr << "[verifyLasso] Unstructured exp-table Lasso FAILED — "
                         "refusing to accept proof.\n";
        }
        lasso_sound = bench_A.sound && bench_B.sound;
        // FIX (verifier-time accounting): charge only the Lasso VERIFIER time.
        // The vtimer below wraps the whole Lasso block, whose wall-clock is
        // dominated by proof GENERATION (grand-products over 2^M, commitments);
        // attributing that block to verifier_time conflated prover work.
        verifier_time += bench_A.verifier_time_s + bench_B.verifier_time_s;
    }
    fs::inbox().context("");
    if (!lasso_sound && fs::inbox().fuzz()) return false;   // stop at the first failed check


    // lasso-fork (witness binding, step 2): the input-layer sumcheck below
    // proves sum_x mult(x) * val0(x) = claim for the committed circuit input
    // val0. We add, with fresh random coefficients, the terms
    //     sum_k eq(z_A, k) * val0[idx_k]                  (= v(z_A), Surge)
    //     sum_k eq(z_B, k) * val0[t_idx_k]                (= dim(z_B), exp table)
    //     sum_k eq(z_B, k) * val0[E_idx_k]                (= E(z_B) - pad term)
    // so the single opening of the input commitment at the end of the
    // sumcheck also proves that the values the lookup arguments checked are
    // the values the circuit uses. The index lists are the verifier's (pp);
    // the prover's own lists only build its share of mult below.
    fs::Transcript &tr = fs::tr();
    auto log_lookups = [](size_t n) { int l = 1; while ((1ull << l) < n) ++l; return l; };
    const bool have_A = bench_A.has_bind && !pp.range_idx.empty();
    const bool have_B = bench_B.has_bind && !pp.exp_pairs.empty();
    if (!bench_A.has_bind && !pp.range_idx.empty()) lasso_sound = false;
    if (!bench_B.has_bind && !pp.exp_pairs.empty()) lasso_sound = false;
    if (have_A && (int)bench_A.bind_point.size() != log_lookups(pp.range_idx.size())) {
        fprintf(stderr, "[verifyLasso] range-check argument over %zu lookups, the statement has %zu\n",
                (size_t)1 << bench_A.bind_point.size(), pp.range_idx.size());
        return false;
    }
    if (have_B && (int)bench_B.bind_point.size() != log_lookups(pp.exp_pairs.size())) {
        fprintf(stderr, "[verifyLasso] exp-table argument over %zu lookups, the statement has %zu\n",
                (size_t)1 << bench_B.bind_point.size(), pp.exp_pairs.size());
        return false;
    }
    if (cur.bit_length > 28 || pp.in_size > (1ull << cur.bit_length) || p->val[0].size() != pp.in_size) {
        fprintf(stderr, "[verifyLasso] circuit input size differs from the public parameters\n");
        return false;
    }
    tr.label("input-layer");
    F sig_bA = tr.challenge(), sig_bD = tr.challenge(), sig_bE = tr.challenge();
    std::vector<F> eqA, eqB;
    if (have_A) eqA = lasso_core::eq_table(bench_A.bind_point.data(), (int)bench_A.bind_point.size());
    if (have_B) eqB = lasso_core::eq_table(bench_B.bind_point.data(), (int)bench_B.bind_point.size());
    // Constant cells: each gadget's "one" must equal 1. A random combination
    // sum_k rhoC[k] * val0[c_k] = sum_k rhoC[k] is added to the same sumcheck.
    std::vector<F> rhoC = tr.challenges(pp.const_one.size());
    // Statement cells: the public input X (the verifier's values) and the
    // claimed output y (the prover's message), bound the same way.
    const size_t n_in = pp.input_idx.size(), n_out = pp.output_idx.size();
    std::vector<F> rhoP = tr.challenges(n_in + n_out);
    // One random coefficient per matrix-product claim on val0.
    std::vector<F> sigFC = tr.challenges(g_fc_binds.size());

    vector<F> sig_u = tr.challenges(C.size - 1);
    vector<F> sig_v = tr.challenges(C.size - 1);
    // The combine-sumcheck challenges r_u[0][i] are drawn one per round,
    // after the prover's round polynomial (see the round loop below).
    r_u[0].assign(cur.bit_length, F_ZERO);
    auto r_0 = r_u[0].begin();

    F previousSum = F_ZERO;
    for (int i = 1; i < C.size; ++i)
    {
        if (~C.circuit[i].bit_length_u[0])
            previousSum = previousSum + sig_u[i - 1] * final_claim_u0[i];
        if (~C.circuit[i].bit_length_v[0])
            previousSum = previousSum + sig_v[i - 1] * final_claim_v0[i];
    }
    ptimer.start();
    p->sumcheckLassoInit(sig_u, sig_v,r_u,r_v);
    ptimer.stop();
    prover_time+=ptimer.elapse_sec();

    {
        // Prover side: add the binding terms to the mult vector, from the
        // prover's own lists.
        auto tb0 = std::chrono::high_resolution_clock::now();
        const u64 dom = std::min<u64>((u64)p->total_size[1], (u64)p->lasso_mult_v.size());
        if (have_A) {
            for (size_t k = 0; k < prover::lasso_range_indices.size() && k < eqA.size(); ++k) {
                u32 idx = prover::lasso_range_indices[k];
                if ((u64)idx < dom) p->lasso_mult_v[idx] += sig_bA * eqA[k];
            }
        }
        {
            std::vector<F> eqt;
            for (size_t t = 0; t < g_fc_binds.size(); ++t) {
                const auto &b = g_fc_binds[t];
                fc_eq_table(b.r, b.bits, eqt);
                const long long cnt = (long long)eqt.size();
                const F sg = sigFC[t];
                #pragma omp parallel for schedule(static)
                for (long long j = 0; j < cnt; ++j) {
                    const u64 idx = b.poff + (u64)j;
                    if (idx < dom) p->lasso_mult_v[idx] += sg * eqt[j];
                }
            }
        }
        for (size_t k = 0; k < prover::public_idx.size() && k < n_in; ++k) {
            u32 idx = prover::public_idx[k];
            if ((u64)idx < dom) p->lasso_mult_v[idx] += rhoP[k];
        }
        for (size_t k = 0; k < prover::output_idx.size() && k < n_out; ++k) {
            u32 idx = prover::output_idx[k];
            if ((u64)idx < dom) p->lasso_mult_v[idx] += rhoP[n_in + k];
        }
        for (size_t k = 0; k < prover::const_one_indices.size() && k < rhoC.size(); ++k) {
            u32 idx = prover::const_one_indices[k];
            if ((u64)idx < dom) p->lasso_mult_v[idx] += rhoC[k];
        }
        if (have_B) {
            for (size_t k = 0; k < prover::exp_lookup_pairs.size() && k < eqB.size(); ++k) {
                const auto &pr = prover::exp_lookup_pairs[k];
                if ((u64)pr.t_idx < dom) p->lasso_mult_v[pr.t_idx] += sig_bD * eqB[k];
                if ((u64)pr.E_idx < dom) p->lasso_mult_v[pr.E_idx] += sig_bE * eqB[k];
            }
        }
        p->accumulated_lasso_time += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - tb0).count();

        // Verifier side: add the opened lookup values to the claim. The
        // exp-table E vector is padded with T[0] beyond the real lookups, so
        // that padding's contribution is subtracted.
        auto tv0 = std::chrono::high_resolution_clock::now();
        for (const auto &r : rhoC) previousSum = previousSum + r;
        for (size_t k = 0; k < n_in; ++k) previousSum = previousSum + rhoP[k] * pp.input_val[k];
        for (size_t k = 0; k < n_out && k < p->claimed_output.size(); ++k)
            previousSum = previousSum + rhoP[n_in + k] * p->claimed_output[k];
        if (p->claimed_output.size() != n_out) input_ok = false;
        for (size_t t = 0; t < g_fc_binds.size(); ++t)
            previousSum = previousSum + sigFC[t] * g_fc_binds[t].claim;
        // Surge checked v_k = val0[idx_k] + off_k, so the public offsets are
        // removed before v is tied back to val0.
        if (have_A) {
            F offsum = F_ZERO, off = F_ZERO;
            u64 off_raw = 0;
            for (size_t k = 0; k < pp.range_off.size() && k < eqA.size(); ++k) {
                const u64 o = pp.range_off[k];
                if (!o) continue;
                if (o != off_raw) {
                    if (o == ~0ull) off = F_ZERO - F_ONE;   // "subtract one"
                    else off.setStr(std::to_string(o));
                    off_raw = o;
                }
                offsum += eqA[k] * off;
            }
            previousSum = previousSum + sig_bA * (bench_A.bind_val0 - offsum);
        }
        if (have_B) {
            F pad_eq = F_ZERO;
            for (size_t k = pp.exp_pairs.size(); k < eqB.size(); ++k) pad_eq += eqB[k];
            previousSum = previousSum + sig_bD * bench_B.bind_val0
                        + sig_bE * (bench_B.bind_val1 - pp.exp_table[0] * pad_eq);
        }
        verifier_time += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - tv0).count();
    }

    F previousRandom = F_ZERO;
    int n=C.circuit[0].bit_length;
    // The prover's combine reads val0 up to 2^n; the cells beyond the input are 0.
    p->val[0].resize(1ull << n, F_ZERO);
    // Round i >= 1 writes the folded tables pa*[i] (2^(n-i) entries); round 0
    // reads lasso_mult_v and val0 directly, so pa*[0] is not stored.
    Fr*pb1=new Fr[1ull<<n],* pa1[30],*pc1=pb1;
    Fr*pb2=new Fr[1ull<<n],* pa2[30],*pc2=pb2;
    pa1[0]=pa2[0]=nullptr;
    for(int j=1;j<=n;j++)
    {
        pa1[j]=pc1;
        pc1+=1<<(n-j);
        pa2[j]=pc2;
        pc2+=1<<(n-j);
    }

    const __int128 FILTER=65535,NEG_FILTER=-65535;
    int *L=new int[1<<10],*R=new int[1<<10];
    ptimer.start();
    for(int i=0;i<=n;i++)
    {
        Fr A=0,B=0,C=0;
        if(i==0)
        {
            Fr* read_1=p->lasso_mult_v.data(),*read_2=p->val[0].data();
            const int k=10;
            const int thread_n=32;
            int total_work=1<<n;
            int task_cnt=0;
            for (u64 j = 0; j < (1<<k); ++j)
            {
                L[j]=(total_work>>k)*j;
                if(L[j]>=p->total_size[1])
                    break;
                R[j]=(total_work>>k)*(1+j);
                task_cnt++;
                workerq.Push(j);
            }
            Fr Aa[40],Bb[40],Cc[40];
            memset(Aa,0,sizeof(Aa));
            memset(Bb,0,sizeof(Bb));
            memset(Cc,0,sizeof(Cc));
            for(int j=0;j<thread_n;j++)
            {
                g_phase_threads.emplace_back(sc_last_worker_first,std::ref(Aa[j]),std::ref(Bb[j]),std::ref(Cc[j]),std::ref(read_1),std::ref(read_2),std::ref(L),std::ref(R));
            }
            while(!workerq.Empty())
                this_thread::sleep_for (std::chrono::microseconds(1));
            while(endq.Size()!=task_cnt)
                this_thread::sleep_for (std::chrono::microseconds(1));
            endq.Clear(); join_phase_threads();
            //Fr ax=0,bx=0,cx=0;
            for(int j=0;j<thread_n;j++)
            {
                A+=Aa[j];
                B+=Bb[j];
                C+=Cc[j];
            }
        }
        else if(i<=9)
        {
            timer tt;
            tt.start();
            Fr* read_1=p->lasso_mult_v.data(),*read_2=p->val[0].data(),*write_1=pa1[i],*write_2=pa2[i];
            if(i!=1)
                read_1=pa1[i-1],read_2=pa2[i-1];
            const int k=10;
            const int thread_n=32;
            int total_work=1<<(n-i);
            int taskcnt=0;
            for (u64 j = 0; j < (1<<k); ++j)
            {
                L[j]=(total_work>>k)*j;
                R[j]=(total_work>>k)*(1+j);
                if((1<<i)*L[j]>=p->total_size[1])
                    break;
                ++taskcnt;
                workerq.Push(j);
            }
            Fr Aa[40],Bb[40],Cc[40];
            memset(Aa,0,sizeof(Aa));
            memset(Bb,0,sizeof(Bb));
            memset(Cc,0,sizeof(Cc));
            for(int j=0;j<thread_n;j++)
            {
                g_phase_threads.emplace_back(sc_last_worker,std::ref(Aa[j]),std::ref(Bb[j]),std::ref(Cc[j]),std::ref(read_1),std::ref(read_2),std::ref(write_1),std::ref(write_2),std::ref(L),std::ref(R),r_u[0][i-1]);
            }
            while(!workerq.Empty())
                this_thread::sleep_for (std::chrono::microseconds(10));
            while(endq.Size()!=taskcnt)
                this_thread::sleep_for (std::chrono::microseconds(10));
            endq.Clear(); join_phase_threads();
            tt.stop();
            for(int j=0;j<thread_n;j++)
            {
                A+=Aa[j];
                B+=Bb[j];
                C+=Cc[j];
            }
        }
        else
        {
            Fr* read_1=pa1[i-1],*read_2=pa2[i-1],*write_1=pa1[i],*write_2=pa2[i];
            for(int kp=0;kp<(1<<(n-i));kp++)
            {
                Fr & c=read_1[kp<<1|1], &d=read_1[kp<<1];
                if(c==d)
                    write_1[kp]=d;
                else
                    write_1[kp]=(c-d)*r_u[0][i-1]+d;
                Fr & a=read_2[kp<<1|1], &b=read_2[kp<<1];
                if(a==b)
                    write_2[kp]=b;
                else
                    write_2[kp]=(a-b)*r_u[0][i-1]+b;
                if(kp&1)
                {
                    B+=write_1[kp]*write_2[kp];
                    C+=(write_1[kp]+write_1[kp]-write_1[kp-1])*(write_2[kp]+write_2[kp]-write_2[kp-1]);
                }
                else
                    A+=write_1[kp]*write_2[kp];
            }
        }
        g_extra_proof_bytes += (i != n ? 3 : 2) * F_BYTE_SIZE;   // combine-sumcheck round polynomial; final claims
        vtimer.start();
        Fr aa=(C+A)/2-B,bb=2*B-C/2-3*A/2,cc=A;
        if(i!=n) {
            Fr msg[3] = {aa, bb, cc};
            fs::recv(msg, 3, fs::MSG_SUMCHECK, "input-layer");
            aa = msg[0]; bb = msg[1]; cc = msg[2];
        }
        Fr g1=aa+bb+cc,g0=cc;
        if(i!=n && !(previousSum==g0+g1)) {
            if (input_ok)
                fprintf(stderr, "[verifyLasso] input-layer sumcheck round %d: p(0)+p(1) != claim\n", i);
            input_ok = false;
        }
        if(i!=n) {
            r_u[0][i] = tr.challenge();   // challenge for this round, derived from its polynomial
            previousSum=aa*r_u[0][i]*r_u[0][i]+bb*r_u[0][i]+cc;
        }
        vtimer.stop();
        verifier_time+=vtimer.elapse_sec();
    }

    ptimer.stop();
    prover_time+=ptimer.elapse_sec();
    F gr = F_ZERO;

    eval_in=pa2[n][0];
    fs::recv(eval_in, fs::MSG_CLAIM, "input-layer:eval");
    delete[] pb1; delete[] pb2; delete[] L; delete[] R;

    beta_g.resize(1ULL << cur.bit_length);
    // gr is the verifier's own evaluation of the input-layer wiring, timed as
    // verifier time.
    vtimer.start();

    initBetaTable(beta_g, cur.bit_length, r_0, F_ONE);
    for (int i = 1; i < C.size; ++i)
    {
        if (~C.circuit[i].bit_length_u[0])
        {
            beta_u.resize(1ULL << C.circuit[i].bit_length_u[0]);
            initBetaTable(beta_u, C.circuit[i].bit_length_u[0], r_u[i].begin(), sig_u[i - 1]);
            for (u32 j = 0; j < C.circuit[i].size_u[0]; ++j)
                gr = gr + beta_g[C.circuit[i].ori_id_u[j]] * beta_u[j];
        }

        if (~C.circuit[i].bit_length_v[0])
        {
            beta_v.resize(1ULL << C.circuit[i].bit_length_v[0]);
            initBetaTable(beta_v, C.circuit[i].bit_length_v[0], r_v[i].begin(), sig_v[i - 1]);
            for (u32 j = 0; j < C.circuit[i].size_v[0]; ++j)
                gr = gr + beta_g[C.circuit[i].ori_id_v[j]] * beta_v[j];
        }
    }
    vtimer.stop();

    verifier_time+=vtimer.elapse_sec();

    beta_u.clear();
    beta_v.clear();

    vtimer.start();
    {
        // Verifier side of the binding terms: their contribution to mult(r),
        // from the verifier's own index lists.
        auto tv1 = std::chrono::high_resolution_clock::now();
        {
            F accC = F_ZERO;
            for (size_t k = 0; k < rhoC.size(); ++k) {
                u32 idx = pp.const_one[k];
                if ((u64)idx < beta_g.size()) accC += rhoC[k] * beta_g[idx];
            }
            gr = gr + accC;
            F accP = F_ZERO;
            for (size_t k = 0; k < n_in; ++k) {
                u32 idx = pp.input_idx[k];
                if ((u64)idx < beta_g.size()) accP += rhoP[k] * beta_g[idx];
            }
            for (size_t k = 0; k < n_out; ++k) {
                u32 idx = pp.output_idx[k];
                if ((u64)idx < beta_g.size()) accP += rhoP[n_in + k] * beta_g[idx];
            }
            gr = gr + accP;
        }
        {
            // mult contribution of the matrix-product claims at the combine
            // point z = r_u[0]. A region aligned to its own size factorizes:
            // sum_j eq(r, j) eq(z, off + j) = prod_{b<bits} eq1(r_b, z_b) *
            // prod_{b>=bits} eq1(bit_b(off), z_b). Unaligned regions (the
            // inputs X, at most 2^17 entries) are summed directly.
            const u64 dom = (u64)beta_g.size();
            const int nz = (int)r_u[0].size();
            F accF = F_ZERO;
            std::vector<F> eqt;
            for (size_t t = 0; t < g_fc_binds.size(); ++t) {
                const auto &b = g_fc_binds[t];
                const u64 len = 1ull << b.bits;
                F term;
                if ((b.off & (len - 1)) == 0 && b.off + len <= dom) {
                    term = F_ONE;
                    for (int q = 0; q < b.bits; ++q)
                        term *= b.r[q] * r_u[0][q] + (F_ONE - b.r[q]) * (F_ONE - r_u[0][q]);
                    for (int q = b.bits; q < nz; ++q)
                        term *= ((b.off >> q) & 1) ? r_u[0][q] : (F_ONE - r_u[0][q]);
                } else {
                    fc_eq_table(b.r, b.bits, eqt);
                    term = F_ZERO;
                    const long long cnt = (long long)len;
                    #pragma omp parallel for reduction(+:term) schedule(static)
                    for (long long j = 0; j < cnt; ++j) {
                        const u64 idx = b.off + (u64)j;
                        if (idx < dom) term += eqt[j] * beta_g[idx];
                    }
                }
                accF += sigFC[t] * term;
            }
            gr = gr + accF;
        }
        if (have_A) {
            F acc = F_ZERO;
            for (size_t k = 0; k < pp.range_idx.size(); ++k) {
                u32 idx = pp.range_idx[k];
                if ((u64)idx < beta_g.size()) acc += eqA[k] * beta_g[idx];
            }
            gr = gr + sig_bA * acc;
        }
        if (have_B) {
            F accD = F_ZERO, accE = F_ZERO;
            for (size_t k = 0; k < pp.exp_pairs.size(); ++k) {
                const auto &pr = pp.exp_pairs[k];
                if ((u64)pr.t_idx < beta_g.size()) accD += eqB[k] * beta_g[pr.t_idx];
                if ((u64)pr.E_idx < beta_g.size()) accE += eqB[k] * beta_g[pr.E_idx];
            }
            gr = gr + sig_bD * accD + sig_bE * accE;
        }
        verifier_time += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - tv1).count();
    }

    vtimer.start();
    if (!(eval_in * gr == previousSum)) {
        fprintf(stderr, "[verifyLasso] input-layer final check failed: "
                        "val0(r) * mult(r) != reduced claim\n");
        input_ok = false;
    }
    vtimer.stop();
    verifier_time += vtimer.elapse_sec();

    beta_g.clear();
    beta_gs.clear();
    beta_u.clear();
    beta_v.clear();
    r_u.resize(1);
    r_v.clear();

    sig_u.clear();
    sig_v.clear();

    if (!lasso_sound) {
        fprintf(stderr, "[verifyLasso] lookup argument checks FAILED, rejecting proof.\n");
    }
    if (!input_ok) {
        fprintf(stderr, "[verifyLasso] input-layer claim check FAILED (GKR claims "
                        "and/or lookup-witness binding), rejecting proof.\n");
    }
    if (!(lasso_sound && input_ok)) return false;
    fprintf(stderr, "Lookup arguments and input-layer claim verified.\n");
    return true;
}
__int128 convertx(Fr x)
{	
    int sign=0;	
    Fr abs;	
    if(x.isNegative())	
    {	
        sign=1;	
        abs=-x;	
    }	
    else	
        abs=x;	
    uint8_t bf[16]={0};	 //64 bit
    int size=abs.getLittleEndian(bf,16);	
    __int128 V=0;	
    for(int j=size-1;j>=0;j--)
    {	
        V=(V<<8)+bf[j];	
    }
    if(sign)	
        V=-V;	
    return V;	
}
bool verifier::openCommit() 
{
    // Sizes and generators are the verifier's (pp); w is the prover's witness,
    // used only by the prover side of the opening.
    const int l = pp.in_log;
    if (comm.l != l) return false;
    // L holds 2^ceil(l/2) and R 2^floor(l/2) entries (brute_force_compute_LR).
    Fr*Lp=new Fr[1<<(l-l/2)],*Rp=new Fr[1<<(l/2)];
    timer verify_input;
    verify_input.start();
    brute_force_compute_LR(Lp,Rp,r_u[0].data(),l);
    int rownum=(1<<l/2),colnum=(1<<(l-l/2));
    if ((u64)colnum > pp.gens.size()) return false;
    G1 base = pp.gens_base;
    // lasso-fork (verdict enforcement): use the Hyrax opening verdict. The
    // earlier code discarded it and returned true.
    bool open_ok = false;
    pair<double,double> tim=hyrax::open(comm.w,r_u[0].data(),eval_in,base,const_cast<G1*>(pp.gens.data()),Lp,Rp,comm.comm,l,&open_ok);

    prover_time+=tim.first;
    verifier_time+=tim.second;
    {   // same per-opening byte formula as the Lasso openings (lasso_surge.cpp open_at)
        int log_col=0; while((1<<log_col)<colnum) ++log_col;
        g_extra_proof_bytes += (u64)((1 + 2*log_col) * G_BYTE_SIZE + (log_col + 1) * F_BYTE_SIZE);
        g_extra_proof_bytes += F_BYTE_SIZE;   // the claimed evaluation eval_in
    }
    if (!open_ok)
        fprintf(stderr, "[openCommit] the committed circuit input does not open to the "
                        "claimed value at the input-layer point\n");
    return open_ok;
}
