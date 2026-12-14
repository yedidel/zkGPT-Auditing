#include <thread>
#include <vector>
#include "prover.hpp"
#include <iostream>
#include <cstdlib>
#include <utils.hpp>
#include "transcript.hpp"

#include <omp.h>
#pragma omp declare reduction(+: F: omp_out += omp_in) initializer(omp_priv = F_ZERO)
std::vector<u32> prover::lasso_range_indices;
std::vector<u64> prover::lasso_range_offsets;
std::vector<u32> prover::const_one_indices;
std::vector<u32> prover::public_idx;
std::vector<F>   prover::public_val;
std::vector<u32> prover::output_idx;
long long        prover::forge_fcx_idx = -1;
int              prover::forge_fcx_layer = -1;
// lasso-fork: storage for the c=1 exp-table lookup pairs and the static
// table itself (cast into the field and zero-padded). Populated by
// neuralNetwork::compute_e_table() and the Softmax checker, consumed by
// lasso_unstructured::run_exp_lookup() via verifier::verifyLasso.
std::vector<prover::ExpLookupPair> prover::exp_lookup_pairs;
std::vector<F>                     prover::exp_table_padded;
int                                prover::exp_table_log_size = 0;
//============================

static vector<F> beta_gs, beta_u;
using namespace mcl::bn;

// Adversarial harness: env var as an int, or -1 when unset.
static int forge_env_int(const char *name) {
    const char *e = std::getenv(name);
    return e ? std::atoi(e) : -1;
}
using std::unique_ptr;

linear_poly interpolate(const F &zero_v, const F &one_v) 
{
    return {one_v - zero_v, zero_v};
}

F prover::getCirValue(u8 layer_id, const vector<u32> &ori, u32 u) {
    return !layer_id ? val[0][ori[u]] : val[layer_id][u];
}

void prover::init() 
{
    proof_size = 0;
    r_u.resize(C.size + 1);
    r_v.resize(C.size + 1);
    // Sumcheck tables sized by the circuit: index b = 0 holds the input-layer
    // values a layer reads (1 << bit_length_u/v[0]), b = 1 the layer below.
    // The halving step writes into tmp_* only for tables of at least 2^15.
    // lasso_mult_v covers the padded input layer.
    int bl[2] = {1, 1};
    for (int i = 1; i < C.size; ++i)
        for (int b = 0; b < 2; ++b) {
            if (~C.circuit[i].bit_length_u[b]) bl[b] = max(bl[b], (int)C.circuit[i].bit_length_u[b]);
            if (~C.circuit[i].bit_length_v[b]) bl[b] = max(bl[b], (int)C.circuit[i].bit_length_v[b]);
        }
    for (int b = 0; b < 2; ++b) {
        V_mult[b].resize(1ULL << bl[b]);
        mult_array[b].resize(1ULL << bl[b]);
        tmp_V_mult[b].resize(1ULL << (bl[b] - 1));
        tmp_mult_array[b].resize(1ULL << (bl[b] - 1));
    }
    lasso_mult_v.assign(1ULL << C.circuit[0].bit_length, F_ZERO);
    fprintf(stderr, "[prover] sumcheck tables 2^%d / 2^%d, input layer 2^%d\n",
            bl[0], bl[1], (int)C.circuit[0].bit_length);
}

// The GKR layer tables and the values of layers 1.. are not read after the
// layer sumchecks; the input-layer combine reads val[0] and lasso_mult_v only.
void prover::release_gkr_buffers()
{
    for (int b = 0; b < 2; ++b) {
        vector<linear_poly>().swap(V_mult[b]);
        vector<linear_poly>().swap(mult_array[b]);
        vector<linear_poly>().swap(tmp_V_mult[b]);
        vector<linear_poly>().swap(tmp_mult_array[b]);
    }
    for (size_t i = 1; i < val.size(); ++i) vector<F>().swap(val[i]);
}

/**
 * This is to initialize all process.
 *
 * @param the random point to be evaluated at the output layer
 */
void prover::sumcheckInitAll(const vector<F>::const_iterator &r_0_from_v) 
{
    sumcheck_id = C.size;
    i8 last_bl = C.circuit[sumcheck_id - 1].bit_length;
    r_u[sumcheck_id].resize(last_bl);
    prove_timer.start();
    for (int i = 0; i < last_bl; ++i) 
        r_u[sumcheck_id][i] = r_0_from_v[i];
    prove_timer.stop();
}

/**
 * This is to initialize before the process of a single layer.
 *
 * @param the random combination coefficiants for multiple reduction points
 */
void prover::sumcheckInit(const F &alpha_0, const F &beta_0) 
{
    prove_timer.start();
    auto &cur = C.circuit[sumcheck_id];
    alpha = alpha_0;
    beta = beta_0;
    r_0 = r_u[sumcheck_id].begin();
    r_1 = r_v[sumcheck_id].begin();
    --sumcheck_id;
    prove_timer.stop();
    // FORGE_FCX: the first matrix product reads its input from val0. The
    // malicious prover shows it X' (one cell + 1, the X its output was computed
    // from) and restores the committed X before the layers below read the cell.
    if (forge_fcx_idx >= 0 && forge_fcx_idx < (long long)val[0].size()) {
        if ((int)sumcheck_id == forge_fcx_layer) {
            val[0][forge_fcx_idx] = val[0][forge_fcx_idx] + F_ONE;
            fprintf(stderr, "[FORGE_FCX] layer %d: matrix product reads val0[%lld] + 1\n", (int)sumcheck_id, forge_fcx_idx);
        } else if ((int)sumcheck_id == forge_fcx_layer - 1) {
            val[0][forge_fcx_idx] = val[0][forge_fcx_idx] - F_ONE;
            forge_fcx_idx = -1;
        }
    }
}
static ThreadSafeQueue<int> workerq,endq;
static std::vector<std::thread> g_phase_threads;   // workers of the current phase
static void join_phase_threads() {
    for (auto &th : g_phase_threads) if (th.joinable()) th.join();
    g_phase_threads.clear();
}


void sc_phase1_uni_worker(vector<uniGate> &beg, std::vector<linear_poly> (&mult_array)[2],vector<F>& beta_g, vector<F>& beta_u,int*&L,int*&R) //F*& uni_value, layer &cur_layer,
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];

        for (size_t i = l; i <r ; ++i) 
        {
            auto &gate = beg[i];
            bool idx = gate.lu != 0;
            mult_array[idx][gate.u] = mult_array[idx][gate.u] + beta_g[gate.g] * gate.sc;
        }
        endq.Push(idx);
    }
}

void sc_phase1_bin_worker(layer& cur, vector<binGate> &beg, std::vector<linear_poly> (&mult_array)[2],F& V_u0,F&V_u1,vector<vector<F> >& val,vector<F>& beta_g, vector<F>& beta_u,int*&L,int*&R,u8 sumcheck_id) //F*& uni_value, layer &cur_layer,
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];

        for (size_t i = l; i <r ; ++i) 
        {
            auto &gate = beg[i];
            bool idx = gate.getLayerIdU(sumcheck_id) != 0;
            auto val_lv =  !gate.getLayerIdV(sumcheck_id) ? val[0][cur.ori_id_v[gate.v]] : val[gate.getLayerIdV(sumcheck_id)][gate.v];
            mult_array[idx][gate.u] = mult_array[idx][gate.u] + val_lv * beta_g[gate.g] * gate.sc;  // Ahg for phase 1
        }
        endq.Push(idx);
    }
}

void prover::sumcheckInitPhase1(const F &relu_rou_0) 
{
    //fprintf(stderr, "sumcheck level %d, phase1 init start\n", sumcheck_id);
    auto &cur = C.circuit[sumcheck_id];
    total[0] = ~cur.bit_length_u[0] ? 1ULL << cur.bit_length_u[0] : 0;
    total_size[0] = cur.size_u[0];
    total[1] = ~cur.bit_length_u[1] ? 1ULL << cur.bit_length_u[1] : 0;
    total_size[1] = cur.size_u[1];

    r_u[sumcheck_id].resize(cur.max_bl_u);
    timer useless_t;
    useless_t.start();
    beta_g.resize(1ULL << cur.bit_length);
    relu_rou = relu_rou_0;
    add_term.clear();
    
    for (int b = 0; b < 2; ++b)
        for (u32 u = 0; u < total[b]; ++u)
            mult_array[b][u].clear();
    
    
        for (int b = 0; b < 2; ++b) 
        {
            auto dep = !b ? 0 : sumcheck_id - 1;
            for (u32 u = 0; u < total[b]; ++u) 
            {
                if (u >= cur.size_u[b])
                    V_mult[b][u].clear();
                else 
                {
                    V_mult[b][u] = getCirValue(dep, cur.ori_id_u, u);
                }
            }
        }
    useless_t.stop();
    throw_time[sumcheck_id].push_back(useless_t.elapse_sec());
    prove_timer.start();
    
    initBetaTable(beta_g, cur.bit_length, r_0, r_1, alpha, beta);
    for (size_t _iv = 0; _iv < cur.zero_intervals.size(); ++_iv)
        for (u32 _g = cur.zero_intervals[_iv].first; _g < cur.zero_intervals[_iv].second && _g < beta_g.size(); ++_g)
            beta_g[_g] = beta_g[_g] * relu_rou;  // prover-side zero fold

    
    if(cur.uni_interval.size()>=2)
    {
        const int thd=32;
        int *L=new int [cur.uni_interval.size()],*R=new int [cur.uni_interval.size()];
        for (u64 j = 0; j <cur.uni_interval.size(); ++j) 
        {
                workerq.Push(j);
                L[j]=cur.uni_interval[j].first;
                R[j]=cur.uni_interval[j].second;
        }
        for(int i=0;i<thd;i++)
        {
            g_phase_threads.emplace_back(sc_phase1_uni_worker, std::ref(cur.uni_gates),std::ref(mult_array),std::ref(beta_g),std::ref(beta_u),std::ref(L),std::ref(R));
        }
        while(!workerq.Empty())
            this_thread::sleep_for (std::chrono::microseconds(1));
        while(endq.Size()!=cur.uni_interval.size())
            this_thread::sleep_for (std::chrono::microseconds(1));
        endq.Clear(); join_phase_threads();
    }
    else for (auto &gate: cur.uni_gates) 
        {
            bool idx = gate.lu != 0;
            mult_array[idx][gate.u] = mult_array[idx][gate.u] + beta_g[gate.g] * gate.sc;
        }
    if(cur.bin_interval.size()>=2)
    {
        const int thd=32;
        int *L=new int [cur.bin_interval.size()],*R=new int [cur.bin_interval.size()];
        for (u64 j = 0; j <cur.bin_interval.size(); ++j) 
        {
                workerq.Push(j);
                L[j]=cur.bin_interval[j].first;
                R[j]=cur.bin_interval[j].second;
        }
        for(int i=0;i<thd;i++)
        {
            g_phase_threads.emplace_back(sc_phase1_bin_worker, std::ref(cur),std::ref(cur.bin_gates),std::ref(mult_array),std::ref(V_u0),std::ref(V_u1),std::ref(val),std::ref(beta_g),std::ref(beta_u),std::ref(L),std::ref(R),sumcheck_id);
        }
        while(!workerq.Empty())
            this_thread::sleep_for (std::chrono::microseconds(1));
        while(endq.Size()!=cur.bin_interval.size())
            this_thread::sleep_for (std::chrono::microseconds(1));
        endq.Clear(); join_phase_threads();
    }
    else  for (auto &gate: cur.bin_gates) 
        {
            bool idx = gate.getLayerIdU(sumcheck_id) != 0;
            auto val_lv = getCirValue(gate.getLayerIdV(sumcheck_id), cur.ori_id_v, gate.v);
            mult_array[idx][gate.u] = mult_array[idx][gate.u] + val_lv * beta_g[gate.g] * gate.sc;  // Ahg for phase 1
        }
    round = 0;
    prove_timer.stop();
    //fprintf(stderr, "sumcheck level %d, phase1 init finished\n", sumcheck_id);
}


void sc_phase2_uni_worker( vector<uniGate> &beg, F& sum_value,F& V_u0,F&V_u1,vector<F>& beta_g, vector<F>& beta_u,int*&L,int*&R) //F*& uni_value, layer &cur_layer,
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];
        F ss;
        ss.clear();
        for (size_t i = l; i <r ; ++i) 
        {
            auto &gate = beg[i];
            auto V_u = !gate.lu ? V_u0 : V_u1;                  //V_u0 is claim 0, V_u1 is claim 1
            ss +=beta_g[gate.g] * beta_u[gate.u] * V_u * gate.sc;
        }
        sum_value+=ss;
        endq.Push(idx);
    }
}

void sc_phase2_bin_worker( vector<binGate> &beg, std::vector<linear_poly> (&mult_array)[2],F& V_u0,F&V_u1,vector<F>& beta_g, vector<F>& beta_u,int*&L,int*&R,u8 sumcheck_id) //F*& uni_value, layer &cur_layer,
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];

        for (size_t i = l; i <r ; ++i) 
        {
            auto &gate = beg[i];
            bool idx = gate.getLayerIdV(sumcheck_id);
            auto V_u = !gate.getLayerIdU(sumcheck_id) ? V_u0 : V_u1;
            mult_array[idx][gate.v] =mult_array[idx][gate.v]+beta_g[gate.g] * beta_u[gate.u] * V_u * gate.sc;
        }
        endq.Push(idx);
    }
}
void prover::sumcheckInitPhase2() 
{
    //fprintf(stderr, "sumcheck level %d, phase2 init start\n", sumcheck_id);
    auto &cur = C.circuit[sumcheck_id];
    total[0] = ~cur.bit_length_v[0] ? 1ULL << cur.bit_length_v[0] : 0;
    total_size[0] = cur.size_v[0];
    total[1] = ~cur.bit_length_v[1] ? 1ULL << cur.bit_length_v[1] : 0;
    total_size[1] = cur.size_v[1];
    i8 fft_bl = cur.fft_bit_length;
    i8 cnt_bl = cur.max_bl_v;

    timer useless_time;
    useless_time.start();
    r_v[sumcheck_id].resize(cur.max_bl_v);


    beta_u.resize(1ULL << cur.max_bl_u);

    

    add_term.clear();
    for (int b = 0; b < 2; ++b) 
    {
        for (u32 v = 0; v < total[b]; ++v)
            mult_array[b][v].clear();
    }
    useless_time.stop();
    throw_time[sumcheck_id].push_back(useless_time.elapse_sec());
    prove_timer.start();
    initBetaTable(beta_u, cur.max_bl_u, r_u[sumcheck_id].begin(), F_ONE,32); //  beta_u is U in the code
    for (int b = 0; b < 2; ++b) 
    {
        auto dep = !b ? 0 : sumcheck_id - 1;
        for (u32 v = 0; v < total[b]; ++v) 
        {
            V_mult[b][v] = v >= cur.size_v[b] ? F_ZERO : getCirValue(dep, cur.ori_id_v, v);
        }
    }
    
    if(cur.uni_interval.size()>=2)
    {
        const int thd=32;
        F sum[40];
        
        int *L=new int [cur.uni_interval.size()],*R=new int [cur.uni_interval.size()];
        for (u64 j = 0; j <cur.uni_interval.size(); ++j) 
        {
                workerq.Push(j);
                L[j]=cur.uni_interval[j].first;
                R[j]=cur.uni_interval[j].second;
        }
            for(int i=0;i<thd;i++)
            {
                sum[i].clear(); 
                g_phase_threads.emplace_back(sc_phase2_uni_worker, std::ref(cur.uni_gates),std::ref(sum[i]),std::ref(V_u0),std::ref(V_u1),std::ref(beta_g),std::ref(beta_u),std::ref(L),std::ref(R));
            }
            while(!workerq.Empty())
                this_thread::sleep_for (std::chrono::microseconds(1));
            while(endq.Size()!=cur.uni_interval.size())
                this_thread::sleep_for (std::chrono::microseconds(1));
            endq.Clear(); join_phase_threads();
            for(int i=0;i<thd;i++)
                add_term+=sum[i];
    }
    else for (auto &gate: cur.uni_gates) 
    {
        auto V_u = !gate.lu ? V_u0 : V_u1;                  //V_u0 is claim 0, V_u1 is claim 1
        add_term = add_term + beta_g[gate.g] * beta_u[gate.u] * V_u * gate.sc;
    }
    if(cur.bin_interval.size()>=2)
    {
        const int thd=32;
        int *L=new int [cur.bin_interval.size()],*R=new int [cur.bin_interval.size()];
        for (u64 j = 0; j <cur.bin_interval.size(); ++j) 
        {
                workerq.Push(j);
                L[j]=cur.bin_interval[j].first;
                R[j]=cur.bin_interval[j].second;
        }
            for(int i=0;i<thd;i++)
            {
                g_phase_threads.emplace_back(sc_phase2_bin_worker, std::ref(cur.bin_gates),std::ref(mult_array),std::ref(V_u0),std::ref(V_u1),std::ref(beta_g),std::ref(beta_u),std::ref(L),std::ref(R),sumcheck_id);
            }
            while(!workerq.Empty())
                this_thread::sleep_for (std::chrono::microseconds(1));
            while(endq.Size()!=cur.bin_interval.size())
                this_thread::sleep_for (std::chrono::microseconds(1));
            endq.Clear(); join_phase_threads();
    }
    else for (auto &gate: cur.bin_gates) 
    {
        bool idx = gate.getLayerIdV(sumcheck_id);
        auto V_u = !gate.getLayerIdU(sumcheck_id) ? V_u0 : V_u1;
        mult_array[idx][gate.v] = mult_array[idx][gate.v] + beta_g[gate.g] * beta_u[gate.u] * V_u * gate.sc;
    }

    if (forge_env_int("FORGE_V1") == (int)sumcheck_id && total[1] >= 2) {
        // Malicious prover: change the layer-below values used in phase 2 by
        // d with sum_v mult(v) d(v) = 0, so the phase-2 sum is unchanged but
        // its final claim V(r_v) on the layer below is not the true one.
        const F m0 = mult_array[1][0].b, m1 = mult_array[1][1].b;
        V_mult[1][0] = linear_poly(V_mult[1][0].b + m1);
        V_mult[1][1] = linear_poly(V_mult[1][1].b - m0);
        fprintf(stderr, "[FORGE_V1] layer %d: phase-2 values of the layer below changed (sum kept)\n", (int)sumcheck_id);
    }

    round = 0;
    prove_timer.stop();
}

void prover::sumcheckLassoInit(const vector<F> &s_u, const vector<F> &s_v,const vector<vector<F>>& r_uu, const vector<vector<F>>& r_vv) 
{
    
    sumcheck_id = 0;
    total[1] = (1ULL << C.circuit[sumcheck_id].bit_length);
    total_size[1] = C.circuit[sumcheck_id].size;

    r_u[0].resize(C.circuit[0].bit_length);
    timer ggg;
    ggg.start();

    i8 max_bl = 0;
    for (int i = sumcheck_id + 1; i < C.size; ++i)
        max_bl = max(max_bl, max(C.circuit[i].bit_length_u[0], C.circuit[i].bit_length_v[0]));
    beta_g.resize(1ULL << max_bl);
    for (u8 i = sumcheck_id + 1; i < C.size; ++i) 
    {
        i8 bit_length_i = C.circuit[i].bit_length_u[0];
        u32 size_i = C.circuit[i].size_u[0];
        //timer a,b;
        if (~bit_length_i) 
        {
            r_u[i].resize(C.circuit[i].max_bl_u);
            for(int j=0;j<C.circuit[i].max_bl_u;j++)
                r_u[i][j]=r_uu[i][j];
            initBetaTable(beta_g, bit_length_i, r_u[i].begin(), s_u[i - 1],32);
            for (u32 hu = 0; hu < size_i; ++hu) 
            {
                u32 u = C.circuit[i].ori_id_u[hu];
                lasso_mult_v[u] += beta_g[hu];
            }
        }
        bit_length_i = C.circuit[i].bit_length_v[0];
        size_i = C.circuit[i].size_v[0];
        if (~bit_length_i) 
        {
            r_v[i].resize(C.circuit[i].max_bl_v);
            for(int j=0;j<C.circuit[i].max_bl_v;j++)
                r_v[i][j]=r_vv[i][j];
            initBetaTable( beta_g, bit_length_i, r_v[i].begin(), s_v[i - 1],32);
            for (u32 hv = 0; hv < size_i; ++hv) 
            {
                u32 v = C.circuit[i].ori_id_v[hv];
                lasso_mult_v[v] += beta_g[hv];
            }
        }
    }
    
    // (fork): removed the `lasso_mult_v[idx] += F_ONE` injection that previously
    // hijacked this vector for two purposes (GKR cross-layer batched-opening AND
    // marking lookup indices), which broke the sumcheck invariant
    // `eval_in * gr == previousSum` asserted in verifyLasso.
    // Range-check soundness is now provided by an independent LogUp protocol
    // (commitments to `m` and `f_vec`, real sumcheck, Hyrax openings) — see
    // execute_real_lasso_lookup_single_thread and verifyLasso.
    cout << "[Log] Prover: " << lasso_range_indices.size() << " range constraints will be enforced by independent LogUp lookup." << endl;
    //============================
    if (forge_fcx_idx >= 0 && forge_fcx_idx < (long long)val[0].size()) {
        val[0][forge_fcx_idx] = val[0][forge_fcx_idx] - F_ONE;
        forge_fcx_idx = -1;
    }
    if (std::getenv("FORGE_MULT_NULL")) {
        // Malicious prover: add d to mult with sum_x d(x) val0(x) = 0 and d != 0.
        long long i0 = -1, i1 = -1;
        for (size_t x = 0; x < val[0].size() && x < lasso_mult_v.size() && i1 < 0; ++x)
            if (!val[0][x].isZero()) { if (i0 < 0) i0 = (long long)x; else i1 = (long long)x; }
        if (i1 >= 0) {
            const F a = val[0][i0], b = val[0][i1];
            lasso_mult_v[i0] += b;
            lasso_mult_v[i1] -= a;
            fprintf(stderr, "[FORGE_MULT_NULL] mult[%lld] += val0[%lld], mult[%lld] -= val0[%lld]\n", i0, i1, i1, i0);
        } else fprintf(stderr, "[FORGE_MULT_NULL] not applicable: fewer than two nonzero input cells\n");
    }

    round = 0;
    prove_timer.stop();
}

quadratic_poly prover::sumcheckUpdate1(const F &previous_random) {
    return sumcheckUpdate(previous_random, r_u[sumcheck_id]);
}

quadratic_poly prover::sumcheckUpdate2(const F &previous_random) {
    return sumcheckUpdate(previous_random, r_v[sumcheck_id]);
}

quadratic_poly prover::sumcheckUpdate(const F &previous_random, vector<F> &r_arr) 
{
    prove_timer.start();

    if (round) r_arr.at(round - 1) = previous_random;
    ++round;
    quadratic_poly ret;

    add_term = add_term * (F_ONE - previous_random);
    for (int b = 0; b < 2; ++b)
        ret = ret + sumcheckUpdateEach(previous_random, b);
    ret = ret + quadratic_poly(F_ZERO, -add_term, add_term);

    if (round == 1 && &r_arr == &r_u[sumcheck_id] && forge_env_int("FORGE_FS") == (int)sumcheck_id) {
        // Malicious prover (zero-check layer, claim 0): derive the challenge c
        // for the honest round polynomial, then send ret + e with
        // e(0) + e(1) = -(ret(0) + ret(1)) and e(c) = 0. This passes only if
        // the verifier's challenge is c, i.e. if it does not hash the message
        // it actually received.
        fs::Transcript peek = fs::tr();
        peek.poly(ret);
        const F c = peek.challenge();
        const F d = F_ZERO - (ret.eval(F_ZERO) + ret.eval(F_ONE));
        F inv;
        F::inv(inv, F_ONE - c - c);
        ret = ret + quadratic_poly(F_ZERO, d * inv, F_ZERO - d * c * inv);
        fprintf(stderr, "[FORGE_FS] layer %d round 0: message changed after its challenge was derived\n", (int)sumcheck_id);
    }

    prove_timer.stop();
    proof_size += F_BYTE_SIZE * 3;
    return ret;
}



void sumcheckUpdate_worker(quadratic_poly &sum,vector<linear_poly> &tmp_v,vector<linear_poly> &tmp_mult,vector<linear_poly> &tmp_v_2,vector<linear_poly> &tmp_mult_2,int*&L,int*&R,Fr previous_random,int total_size)
{
    int idx;
    while (true)
    {
        bool ret=workerq.TryPop(idx);
        if(ret==false)
            return;
        int l=L[idx],r=R[idx];
        for(int i=l;i<r;i++)
        {
            u32 g0 = i << 1, g1 = i << 1 | 1;
            if (g0 >= total_size) 
                break;
            tmp_v_2[i] = interpolate(tmp_v[g0].eval(previous_random), tmp_v[g1].eval(previous_random));
            tmp_mult_2[i] = interpolate(tmp_mult[g0].eval(previous_random), tmp_mult[g1].eval(previous_random));
            sum = sum + tmp_mult_2[i] * tmp_v_2[i];
        }
        endq.Push(idx);
    }
}
quadratic_poly prover::sumcheckUpdateEach(const F &previous_random, bool idx) 
{
    auto &tmp_mult = mult_array[idx];
    auto &tmp_v = V_mult[idx];
    auto &tmp_mult_2 = tmp_mult_array[idx];
    auto &tmp_v_2 = tmp_V_mult[idx];

    if (total[idx] == 1) 
    {
        tmp_v[0] = tmp_v[0].eval(previous_random);
        tmp_mult[0] = tmp_mult[0].eval(previous_random);
        add_term = add_term + tmp_v[0].b * tmp_mult[0].b;
    }

    quadratic_poly ret;
    ret.clear();
    if(total[idx]<(1<<15))
    {
        for (u32 i = 0; i < (total[idx] >> 1); ++i) 
        {
            u32 g0 = i << 1, g1 = i << 1 | 1;
            if (g0 >= total_size[idx]) 
            {
                tmp_v[i].clear();
                tmp_mult[i].clear();
                continue;
            }
            tmp_v[i] = interpolate(tmp_v[g0].eval(previous_random), tmp_v[g1].eval(previous_random));
            tmp_mult[i] = interpolate(tmp_mult[g0].eval(previous_random), tmp_mult[g1].eval(previous_random));
            ret = ret + tmp_mult[i] * tmp_v[i];
        }
    }
    else
    {
        timer tt_f1,tt_f2;
        tt_f1.start();
        const int k=10;
        int total_work=(total[idx] >> 1);
        int *L=new int [(1<<k)],*R=new int [(1<<k)];
        const int thd=32;
        for (u64 j = 0; j < (1<<k); ++j) 
        {
            workerq.Push(j);
            L[j]=(total_work>>k)*j;
            R[j]=(total_work>>k)*(1+j);
        }
        quadratic_poly qp[thd];
        for(int j=0;j<thd;j++)
        {
            g_phase_threads.emplace_back(sumcheckUpdate_worker,std::ref(qp[j]),std::ref(tmp_v),std::ref(tmp_mult),std::ref(tmp_v_2),std::ref(tmp_mult_2),std::ref(L),std::ref(R),previous_random,total_size[idx]);
        }
        while(endq.Size()!=(1<<k))
            this_thread::sleep_for(std::chrono::microseconds(1));
        endq.Clear(); join_phase_threads();
        for(int j=0;j<thd;j++)
            ret=ret+qp[j];
        tt_f1.stop();
        tt_f2.start();
        for(int i=0;i<total_work;i++)
        {
            if((i<<1)<total_size[idx])
            {
                tmp_mult[i]=tmp_mult_2[i];
                tmp_v[i]=tmp_v_2[i];
            }
            else
            {
                tmp_mult[i].clear();
                tmp_v[i].clear();
            }
        }
        tt_f2.stop();
    }
    
    total[idx] >>= 1;
    total_size[idx] = (total_size[idx] + 1) >> 1;

    return ret;
}


/**
 * This is to evaluate a multi-linear extension at a random point.
 *
 * @param the value of the array & random point & the size of the array & the size of the random point
 * @return sum of `values`, or 0.0 if `values` is empty.
 */
F prover::Vres(const vector<F>::const_iterator &r, u32 output_size, u8 r_size,int layer_id,int start) 
{
    prove_timer.start();

    vector<F> output(output_size);
    for (u32 i = 0; i < output_size; ++i)
        output[i] = val[layer_id][i+start];
    u32 whole = 1ULL << r_size;
    for (u8 i = 0; i < r_size; ++i) {
        for (u32 j = 0; j < (whole >> 1); ++j) {
            if (j > 0)
                output[j].clear();
            if ((j << 1) < output_size)
                output[j] = output[j << 1] * (F_ONE - r[i]);
            if ((j << 1 | 1) < output_size)
                output[j] = output[j] + output[j << 1 | 1] * (r[i]);
        }
        whole >>= 1;
    }
    F res = output[0];

    prove_timer.stop();
    proof_size += F_BYTE_SIZE;
    return res;
}

void prover::sumcheckFinalize1(const F &previous_random, F &claim_0, F &claim_1) {
    prove_timer.start();
    r_u[sumcheck_id].at(round - 1) = previous_random;
    V_u0 = claim_0 = total[0] ? V_mult[0][0].eval(previous_random) : (~C.circuit[sumcheck_id].bit_length_u[0]) ? V_mult[0][0].b : F_ZERO;
    V_u1 = claim_1 = total[1] ? V_mult[1][0].eval(previous_random) : (~C.circuit[sumcheck_id].bit_length_u[1]) ? V_mult[1][0].b : F_ZERO;
    prove_timer.stop();

    mult_array[0].clear();
    mult_array[1].clear();
    V_mult[0].clear();
    V_mult[1].clear();
    proof_size += F_BYTE_SIZE * 2;
}

void prover::sumcheckFinalize2(const F &previous_random, F &claim_0, F &claim_1) {
    prove_timer.start();
    r_v[sumcheck_id].at(round - 1) = previous_random;
    claim_0 = total[0] ? V_mult[0][0].eval(previous_random) : (~C.circuit[sumcheck_id].bit_length_v[0]) ? V_mult[0][0].b : F_ZERO;
    claim_1 = total[1] ? V_mult[1][0].eval(previous_random) : (~C.circuit[sumcheck_id].bit_length_v[1]) ? V_mult[1][0].b : F_ZERO;
    prove_timer.stop();

    mult_array[0].clear();
    mult_array[1].clear();
    V_mult[0].clear();
    V_mult[1].clear();
    proof_size += F_BYTE_SIZE * 2;
}

void prover::sumcheck_lasso_Finalize(const F &previous_random, F &claim_1) 
{
    prove_timer.start();
    r_u[sumcheck_id].at(round - 1) = previous_random;
    claim_1 = total[1] ? V_mult[1][0].eval(previous_random) : V_mult[1][0].b;
    prove_timer.stop();
    proof_size += F_BYTE_SIZE;
}

// (fork): the previous implementations of these two functions implemented an
// unsound LogUp sketch and used a `& 0xFFFF` mask that silently accepted values
// outside [0, 2^16). They have been replaced by the sound LogUp protocol in
// `lasso_logup::run` (see lasso_logup.hpp). These wrappers remain only because
// their declarations are part of the public prover API (prover.hpp); they now
// (a) honestly compute the prover-side LogUp evaluation Σ counts[j]/(r+j)
//     using the signed `convert(Fr)` helper for explicit range validation, and
// (b) abort if any value is outside [0, 2^16) instead of masking it away.
// The proof-size and verifier-side checks that used to live here are now
// performed inside `lasso_logup::run`.
F prover::execute_real_lasso_lookup_multi_thread(const F &r_point, u32 val_idx) {
    return execute_real_lasso_lookup_single_thread(r_point, val_idx);
}

F prover::execute_real_lasso_lookup_single_thread(const F &r_point, u32 val_idx) {
    const u32 table_size = 1u << 16;
    vector<long long> counts(table_size, 0);

    for (u32 idx : lasso_range_indices) {
        if (idx >= val[val_idx].size()) continue;
        __int128 v = convert(val[val_idx][idx]);
        if (v < 0 || v >= (__int128)table_size) {
            cerr << "[prover::execute_real_lasso_lookup] range check FAILED at val["
                 << val_idx << "][" << idx << "] = " << (long long)v
                 << " (must be in [0, 2^16)). Aborting." << endl;
            return F_ZERO;
        }
        counts[(u32)v] += 1;
    }

    F eval_result = F_ZERO;
    for (u32 j = 0; j < table_size; ++j) {
        if (counts[j] == 0) continue;
        F den = r_point + F((int)j);
        if (den.isZero()) continue;  // skip negligible-probability collision
        F inv;
        F::inv(inv, den);
        eval_result += F((long long)counts[j]) * inv;
    }
    return eval_result;
}
//============================



void prover::commitInput(const vector<G1> &gens,int thr) 
{
    int len = (int)val[0].size();
    if (C.circuit[0].size != (1ULL << C.circuit[0].bit_length)) 
    {
        len=val[0].size();
        val[0].resize(1ULL << C.circuit[0].bit_length);

        
    }
    
    int l=ceil(log2(val[0].size()));
    ll* vi=new ll[1<<l];
    memset(vi,0,sizeof(ll)*(1<<l));
    ll mx=-1e9,mn=1e9;
    for(int i=0;i<val[0].size();i++)
    {
        vi[i]=convert(val[0][i]);
        mx=max(mx,vi[i]);
        mn=min(mn,vi[i]);
        
    }

    
    
    Fr* dat=new Fr[1<<l];
    memset(dat,0,sizeof(Fr)*(1<<l));
    memcpy(dat,val[0].data(),sizeof(Fr)*val[0].size());
    // The int64 Pippenger path commits convert(val0[i]), which is only the
    // committed value when val0[i] is a small signed integer. A witness that
    // holds any other field element (e.g. a malicious prover's advice q*) is
    // committed with full scalars instead, so the commitment always binds the
    // actual circuit input.
    bool all_small=true;
    for(int i=0;i<val[0].size() && all_small;i++)
        if(Fr((long long)vi[i])!=val[0][i]) all_small=false;
    G1* ret;
    if(all_small) ret=prover_commit(vi,(G1*)gens.data(),l,thr);
    else
    {
        fprintf(stderr,"[prover] input holds non-small field elements; committing with full scalars\n");
        int halfl=l/2, rownum=1<<halfl, colnum=1<<(l-halfl);
        ret=new G1[rownum];
        #pragma omp parallel for schedule(static)
        for(int i=0;i<rownum;i++) G1::mulVec(ret[i],(G1*)gens.data(),dat+(size_t)i*colnum,colnum);
    }
    cc.comm=ret;
    cc.G=gens.back();
    cc.g=(G1*)gens.data();
    cc.l=l;
    cc.w=dat;
    cc.ww=vi;
    val[0].resize(len);
    
}

__int128 convert(Fr x)	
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
    ll V=0;	
    for(int j=size-1;j>=0;j--)	
        V=V*256+bf[j];	
    if(sign)	
        V=-V;	
    return V;	
}