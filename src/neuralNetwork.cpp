//
// Created by 69029 on 3/16/2021.
//
#undef NDEBUG
#include <cstdlib>
#include <cstdio>
#include <cstring>
// Adversarial-harness helpers (env-gated). A malicious prover skips the
// prover-side asserts that would stop it from producing a proof.
// g_dry: the verifier's setup pass (buildPublic). No hook is read then.
static bool g_dry = false;
static const char* zk_env(const char* name) { return g_dry ? nullptr : std::getenv(name); }
static bool zk_malicious() {
    static const char* const vars[] = {
        "FORGE_ROUND", "FORGE_ROUNDQ", "FORGE_QR", "FORGE_EXP", "FORGE_RANGE",
        "TAMPER_INPUT", "FORGE_SDIV", "FORGE_PMAX", "FORGE_CONST", "FORGE_QONLY",
        "FORGE_SONLY", "FORGE_WEIGHT", "FORGE_V1", "FORGE_MATVAL", "FORGE_FCX",
        "FORGE_MULT_NULL", "FORGE_PUBLIC", "FORGE_LNSUM", "FORGE_LNPARAM",
        "FORGE_SIGMA0", "FORGE_LNY", "FORGE_GELUY", "FORGE_SPROD", "FORGE_ABS",
        "FORGE_TIE", "FORGE_GELU88", "FORGE_PMAX1", "FORGE_PADOUT", "FORGE_LIST",
        "FORGE_STATEMENT", "FORGE_FS", "FUZZ_MSG", "FORGE_LNW", "FORGE_MODELBOUND",
        "FORGE_XBOUND", "FORGE_PADLN"};
    for (const char* v : vars) if (zk_env(v)) return true;
    return false;
}
static int zk_env_int(const char* name) {
    const char* e = zk_env(name);
    return e ? std::atoi(e) : -1;
}
// Hook armed for gadget call `call`: the env value is that call, or "any".
static bool zk_hook_at(const char* name, int call) {
    const char* e = zk_env(name);
    return e && (std::strcmp(e, "any") == 0 || std::atoi(e) == call);
}
// Honest-prover sanity check. A malicious prover only reports it (rate-limited).
#define ZK_ASSERT(cond) do { if (!(cond)) { \
    if (zk_malicious()) { static int _n = 0; if (_n++ < 5) std::fprintf(stderr, \
        "[malicious-prover] stripped assert (%s) line %d\n", #cond, __LINE__); } \
    else { std::fprintf(stderr, "%s:%d: assertion failed: %s\n", __FILE__, __LINE__, #cond); \
           std::abort(); } } } while (0)
static long long g_last_q_off = -1, g_last_q_len = 0;
static int g_round_calls = 0;
// Per-pass call counters of the gadgets (reset in create).
static int g_round_call_idx = -1, g_sm1_call = -1, g_sm2_call = -1;
static int g_ln_call = -1, g_gelu_call = -1;
#include "neuralNetwork.hpp"
#include "utils.hpp"
#include "global_var.hpp"
#include <polynomial.h>
#include <circuit.h>
#include "prover.hpp"
#include "transcript.hpp"

// Signed 128-bit integer into the field.
static Fr fr_ll(__int128 x) {
    const bool neg = x < 0;
    unsigned __int128 a = neg ? (unsigned __int128)(-x) : (unsigned __int128)x;
    Fr hi = Fr((long long)(unsigned long long)(a >> 64) >> 1);
    hi = hi + hi;
    if ((unsigned long long)(a >> 64) & 1) hi = hi + Fr(1);
    Fr two64 = Fr(1ll << 62); two64 = two64 * Fr(4);
    const unsigned long long lo = (unsigned long long)a;
    Fr l = Fr((long long)(lo >> 1)); l = l + l; if (lo & 1) l = l + Fr(1);
    Fr r = hi * two64 + l;
    return neg ? -r : r;
}

// Debug labels for range-check entries: (first k, gadget name).
static std::vector<std::pair<size_t,const char*> > g_rc_marks;
static void rc_mark(const char* name) {
    if (g_rc_marks.empty() || g_rc_marks.back().second != name)
        g_rc_marks.emplace_back(prover::lasso_range_indices.size(), name);
}

// Range-check a SIGNED advice value: val0[idx] + 2^63 must lie in [0, 2^64),
// i.e. val0[idx] is an integer in [-2^63, 2^63). Advice values that the circuit
// constrains only through a range-checked product (s = f1(a) * f2(a)) need this:
// without it a prover can pick a field element a* that is not a small integer
// with f1(a*) * f2(a*) small, and the product's range check still passes.
// Range-check val0[idx] - 1 in [0, 2^64), i.e. val0[idx] >= 1. The offset
// value UINT64_MAX encodes "subtract one" (lasso_surge Phase A, verifyLasso).
static void range_check_ge1(u32 idx) {
    prover::lasso_range_offsets.resize(prover::lasso_range_indices.size(), 0);
    prover::lasso_range_indices.push_back(idx);
    prover::lasso_range_offsets.push_back(~0ull);
}

static Fr fr_from_u64_nn(unsigned long long x) {
    Fr r = Fr((long long)(x >> 1));
    r = r + r;
    if (x & 1) r = r + Fr(1);
    return r;
}

// Softmax division residual d3 can exceed 2^64, so it is split into two 64-bit
// limbs d3 = lo + 2^64 * hi, each range-checked; the split is a gate in
// SOFTMAX_3. Set in softmax_layer_1.
static int g_sm_d3lo_base = -1, g_sm_d3hi_base = -1;

static void range_check_signed(u32 idx) {
    prover::lasso_range_offsets.resize(prover::lasso_range_indices.size(), 0);
    prover::lasso_range_indices.push_back(idx);
    prover::lasso_range_offsets.push_back(1ull << 63);
}

// Every gadget keeps a constant cell val[0][orgsize] = 1 that its gates use as
// "the public input one". The verifier ties each such cell to 1 in the
// input-layer combine sumcheck (verifier::verifyLasso); without that a prover
// can put a larger constant there and widen every rounding tolerance.
static void pin_const_one(u32 idx) {
    prover::const_one_indices.push_back(idx);
}
#include <iostream>
#include <map>
#include <string>
#include <cmath>
#include <cstring>
#include <memory>
#include <array>
// Every prover-side check of this file goes through ZK_ASSERT.
#undef assert
#define assert(cond) ZK_ASSERT(cond)

// x is an integer of magnitude below 2^62; then v = x.
static bool fr_is_small(const Fr &x, long long &v) {
    const __int128 c = convert(x);
    const __int128 lim = (__int128)1 << 62;
    if (c >= lim || c <= -lim) return false;
    v = (long long)c;
    return Fr(v) == x;
}

static __int128 floor_div(__int128 a, __int128 b) {   // b > 0
    __int128 q = a / b;
    if ((a % b) != 0 && a < 0) --q;
    return q;
}

// Malicious prover: a field element z, not a small integer, with
// f * (K - f) = d for a small d, where f = a0 + k*z.
static bool forge_product(const Fr &a0, const Fr &k, const Fr &K, Fr &z, long long &d) {
    Fr inv2, invk;
    Fr::inv(inv2, Fr(2));
    Fr::inv(invk, k);
    for (d = 1; d < 100000; ++d) {
        Fr disc = K*K - Fr(4)*Fr(d), x;
        if (!Fr::squareRoot(x, disc)) continue;
        z = ((K + x) * inv2 - a0) * invk;
        long long v;
        if (!fr_is_small(z, v)) return true;
    }
    return false;
}

// Adversarial-harness state of the current pass (reset in create).
static bool g_hook_done[16];
enum { HK_TIE, HK_ABS, HK_GELU88, HK_PMAX1, HK_SIGMA0, HK_LNY, HK_GELUY, HK_SPROD, HK_LNPARAM, HK_LNSUM };
static void hook_report(const char* env, int idx, const char* what) {
    if (zk_env(env) && !g_hook_done[idx])
        std::fprintf(stderr, "[%s] not applicable: %s\n", env, what);
}

using std::cerr;
using std::endl;
using std::max;
using std::ifstream;
using std::ofstream;

ifstream in;
ifstream conf;
ofstream out;
namespace multi_max 
{
template<class T>
T max(T head) {
    return head;
}
template<class T, typename... Args>
T max(T head, Args... args) {
    T t = max<T>(args...);
    return (head > t)?head:t;
}
} // end of namespace

neuralNetwork::neuralNetwork(i64 psize_x, i64 psize_y, i64 pchannel, i64 pparallel, const string &i_filename,
                             const string &c_filename, const string &o_filename, bool i_llm) :
        pic_size_x(psize_x), pic_size_y(psize_y), pic_channel(pchannel), pic_parallel(pparallel),
        SIZE(0), NCONV_FAST_SIZE(1), NCONV_SIZE(2), FFT_SIZE(5),
        AVE_POOL_SIZE(1), FC_SIZE(1), RELU_SIZE(2), act_ty(RELU_ACT) 
    {
        is_llm=i_llm;
        // A second network object (prover after verifier setup) reopens them.
        if (in.is_open()) in.close();
        in.clear();
        in.open(i_filename);
        if (conf.is_open()) conf.close();
        conf.clear();
        conf.open(c_filename);
}


void Out_group(Fr a,Fr b,Fr c)
{ 
    char flaga=' ',flagb=' ',flagc=' ';
    if (a>1e10)
    {
        flaga='-';
        a=-a;
    }
    
    if (b>1e10)
    {
        b=-b;
        flagb='-';
    }
    if (c>1e10)
    {
        flagc='-';
        c=-c;
    }
}

// input:   [data]
//          [[conv_kernel || relu_conv_bit_decmp]{sec.size()}[max_pool]{if maxPool}[pool_bit_decmp]]{conv_section.size()}
//          [fc_kernel || relu_fc_bit_decmp]
static bool _forge_round_done=false;
// Model region of val0: [g_model_begin, g_model_end) holds every weight matrix
// (each aligned to its own size) and, last, a block of LayerNorm parameters.
static i64 g_model_begin = -1, g_model_end = -1, g_ln_base = -1, g_ln_next = -1;
static const i64 LN_BLOCK = 1 << 19;
// LayerNorm parameter slots of the model region, one per read_layer_norm call:
// {weight start, bias start, length}. Used by the setup bound check (A4).
static std::vector<std::array<i64, 3> > g_ln_slots;
// Real (unpadded) sequence length: the rows of the statement (X and y).
static i64 g_real_rows = -1;
void neuralNetwork::initParam(prover &pr,int depth) 
{
    total_in_size = 0;
    total_para_size = 0;
    total_relu_in_size = 0;
    total_ave_in_size = 0;
    total_max_in_size = 0;
    // data
    i64 pos = 32*1024;
    for (int i = 0; i < full_conn.size(); ++i) 
    {
        auto &fc = full_conn[i];
        refreshFCParam(fc);
        // fc_kernel
        if (i == 0) g_real_rows = len;
        pr.fc_real_input_row[i]=len;
        len=pr.fc_input_row[i]=1<<ceilPow2BitLength(len);
        pr.fc_real_input_col[i]=fc.channel_in;
        pr.fc_real_row[i]=fc.channel_in;
        pr.fc_input_col[i]=1<<ceilPow2BitLength(fc.channel_in);
        
        fc.channel_in=pr.fc_row[i]=1<<ceilPow2BitLength(fc.channel_in);
        pr.fc_real_col[i]=fc.channel_out;
        fc.channel_out=pr.fc_col[i]=1<<ceilPow2BitLength(fc.channel_out);
        
        // Align each weight matrix to a multiple of its own (power-of-two) size,
        // so the verifier evaluates its share of the input-layer combine in
        // O(log) time (verifier::verifyLasso, matrix-product claims).
        {
            const i64 psz = (i64)pr.fc_row[i] * pr.fc_col[i];
            pos = (pos + psz - 1) / psz * psz;
        }
        if (i == 0) g_model_begin = pos;
        fc.weight_start_id = pos;   // TODO calc FC pos
        pr.fc_start_id[i]=fc.weight_start_id;
        u32 para_size = pr.fc_row[i] * pr.fc_col[i];
        pos += para_size;
        total_para_size += para_size;
        //fc.bias_start_id = pos;
        //pos += channel_out;
        //total_para_size += channel_out;
        //fprintf(stderr, "full conn  bias   weight: %11lld%11lld\n", channel_out, total_para_size);
    }
    // LayerNorm parameters live in an aligned block right after the weights,
    // so the model region covers whole Hyrax rows.
    pos = (pos + LN_BLOCK - 1) / LN_BLOCK * LN_BLOCK;
    g_ln_base = g_ln_next = pos;
    g_ln_slots.clear();
    pos += LN_BLOCK;
    g_model_end = pos;
    total_in_size = pos;
    vector<string> layers={"l1","l2","l3","fcon","round","MHA_QK","softmax*V","softmax*v","soft_end","fcon2","round2","l1","l2","l3","fcon3","round","gelu1","g2","g3","fcon4","round"};
    SIZE=1+layers.size()*depth ;         //TODO here is very important to avoid strange memory errors
}
void neuralNetwork::merge_layer(prover &pr,i64 layer_id)
{
    int cntp=0;
    for(int i=0;i<layer_id;i++)
    {
        if( (int)pr.C.circuit[i].ty==4 || (int)pr.C.circuit[i].ty==11)
        {
            ++cntp;
            layer v;
            v.ty=pr.C.circuit[i].ty;
            pr.C.circuit.push_back(v);
            swap(pr.C.circuit[i],pr.C.circuit[pr.C.circuit.size()-1]);
            vector<F> f;
            pr.val.push_back(f);
            swap(pr.val[i],pr.val[pr.val.size()-1]);
        }
    }
    vector<vector<F> >::iterator itf=pr.val.begin(); 
    int cnt2=0;
    for (vector<layer>::iterator it = pr.C.circuit.begin(); it <pr.C.circuit.end() ;) 
    {
        if ((int)it->ty==4 || (int)it->ty==11) 
        {
            if (cnt2<cntp)
            {
                it = pr.C.circuit.erase(it);
                itf=pr.val.erase(itf);
                cnt2++;
            }
            else
            {
                ++it;
                ++itf;
            }
        } 
        else 
        {
            ++it;
            ++itf;
        }
    }
    int offset[5]={0,0,0,0,0};
    int lazy_offset[5]={0,0,0,0,0};
    for(int i=4;i<layer_id;i++)
    {
        auto t=pr.C.circuit[i].ty;
        int os=0;
        if(t==layerType::MHA_QK || t==layerType::GELU_1 || t==layerType::LAYER_NORM_1)
            os=1;
        else if(t==layerType::SOFTMAX_1 || t==layerType::GELU_2 || t==layerType::LAYER_NORM_2)
            os=2;
        else if(t==layerType::SOFTMAX_2 || t==layerType::GELU_3 || t==layerType::LAYER_NORM_3)
            os=3;
        else if(t==layerType::SOFTMAX_3)
            os=4;
        else
            break;
        assert(os!=0);
        assert(pr.val[i].size()==pr.C.circuit[i].size);
        
        for(int j=0;j<pr.C.circuit[i].size;j++)
        {
            pr.val[os].emplace_back(pr.val[i][j]);
        }
        // Slot 4 is the merge target of SOFTMAX_3, but before the merge it
        // holds the first MHA_QK, whose values were just moved to slot 1.
        // Clear them so the SOFTMAX_3 values land at the offsets their gates use.
        if (i == 4 && os != 4) pr.val[4].clear();
    }
    for(int i=1;i<4;i++)
    {
        auto t=pr.C.circuit[i].ty;
        int os=0, os1=0;
        if(t==layerType::MHA_QK || t==layerType::GELU_1 || t==layerType::LAYER_NORM_1)
            os=1;
        else if(t==layerType::SOFTMAX_1 || t==layerType::GELU_2 || t==layerType::LAYER_NORM_2)
            os=2;
        else if(t==layerType::SOFTMAX_2 || t==layerType::GELU_3 || t==layerType::LAYER_NORM_3)
            os=3;
        else if(t==layerType::SOFTMAX_3)
            os=4;
        if(os==i)
        {
            // The first sub-layer of each merged group sits at offset 0. Its
            // zero region must be recorded too: initLayer below resets
            // zero_start_id to size, so without this interval the equality
            // constraints of the first LayerNorm instance are never checked.
            if (pr.C.circuit[i].zero_start_id < (u32)pr.C.circuit[i].size)
                pr.C.circuit[os].zero_intervals.emplace_back((unsigned int)pr.C.circuit[i].zero_start_id,(unsigned int)pr.C.circuit[i].size);
            pr.C.circuit[os].uni_interval.emplace_back(make_pair(0,pr.C.circuit[i].uni_gates.size()));
            pr.C.circuit[os].bin_interval.emplace_back(make_pair(0,pr.C.circuit[i].bin_gates.size()));
        }
    }
    for(int i=4;i<layer_id;i++)
    {
        auto t=pr.C.circuit[i].ty;
        int os=0, os1=0;
        if(t==layerType::MHA_QK || t==layerType::GELU_1 || t==layerType::LAYER_NORM_1)
            os=1;
        else if(t==layerType::SOFTMAX_1 || t==layerType::GELU_2 || t==layerType::LAYER_NORM_2)
            os=2;
        else if(t==layerType::SOFTMAX_2 || t==layerType::GELU_3 || t==layerType::LAYER_NORM_3)
            os=3;
        else if(t==layerType::SOFTMAX_3)
            os=4;
        else
            break;
        assert(os!=0);
        
        auto t2=pr.C.circuit[i-1].ty;
        if(t2==layerType::MHA_QK || t2==layerType::GELU_1 || t2==layerType::LAYER_NORM_1)
            os1=1;
        else if(t2==layerType::SOFTMAX_1 || t2==layerType::GELU_2 || t2==layerType::LAYER_NORM_2)
            os1=2;
        else if(t2==layerType::SOFTMAX_2 || t2==layerType::GELU_3 || t2==layerType::LAYER_NORM_3)
            os1=3;
        else if (t2==layerType::SOFTMAX_3)
            os1=4;
        
        assert(i!=os);
        offset[os1]=offset[os]=0;
        for(int j=1;j<i;j++)
        {
            auto tp=pr.C.circuit[j].ty;
            int tos=0;
            if(tp==layerType::MHA_QK || tp==layerType::GELU_1 || tp==layerType::LAYER_NORM_1)
                tos=1;
            else if(tp==layerType::SOFTMAX_1 || tp==layerType::GELU_2 || tp==layerType::LAYER_NORM_2)
                tos=2;
            else if(tp==layerType::SOFTMAX_2 || tp==layerType::GELU_3 || tp==layerType::LAYER_NORM_3)
                tos=3;
            else if(tp==layerType::SOFTMAX_3)
                tos=4;
            if(tos==os)
                offset[os]+=pr.C.circuit[j].size;
        }
        for(int j=1;j<i-1;j++)
        {
            auto tp=pr.C.circuit[j].ty;
            int tos=0;
            if(tp==layerType::MHA_QK || tp==layerType::GELU_1 || tp==layerType::LAYER_NORM_1)
                tos=1;
            else if(tp==layerType::SOFTMAX_1 || tp==layerType::GELU_2 || tp==layerType::LAYER_NORM_2)
                tos=2;
            else if(tp==layerType::SOFTMAX_2 || tp==layerType::GELU_3 || tp==layerType::LAYER_NORM_3)
                tos=3;
            else if(tp==layerType::SOFTMAX_3)
                tos=4;
            if(tos==os1)
                offset[os1]+=pr.C.circuit[j].size;
        }
        if (pr.C.circuit[i].zero_start_id < (u32)pr.C.circuit[i].size)
            pr.C.circuit[os].zero_intervals.emplace_back((unsigned int)(offset[os]+pr.C.circuit[i].zero_start_id),(unsigned int)(offset[os]+pr.C.circuit[i].size));
        pr.C.circuit[os].uni_interval.emplace_back(make_pair(pr.C.circuit[os].uni_gates.size(),pr.C.circuit[os].uni_gates.size()+pr.C.circuit[i].uni_gates.size()));
        for(auto g=pr.C.circuit[i].uni_gates.begin();g!=pr.C.circuit[i].uni_gates.end();g++)
        {
            if((int)g->lu==0)
                pr.C.circuit[os].uni_gates.emplace_back(g->g+offset[os], g->u,0,g->sc);
            else
            {
                pr.C.circuit[os].uni_gates.emplace_back(g->g+offset[os], g->u+offset[os1],os1,g->sc);
                assert(os==os1+1);
                assert(g->u<pr.C.circuit[i-1].size);
                assert(g->u+offset[os1]<pr.val[os1].size());
            }
        }
        pr.C.circuit[os].bin_interval.emplace_back(make_pair(pr.C.circuit[os].bin_gates.size(),pr.C.circuit[os].bin_gates.size()+pr.C.circuit[i].bin_gates.size()));
        for(auto g=pr.C.circuit[i].bin_gates.begin();g!=pr.C.circuit[i].bin_gates.end();g++)
        {
            if((int)g->l==0)
                pr.C.circuit[os].bin_gates.emplace_back(g->g+offset[os],g->u,g->v,g->sc,g->l);
            else if((int)g->l==1)
                pr.C.circuit[os].bin_gates.emplace_back(g->g+offset[os],g->u+offset[os1],g->v+offset[os1],g->sc,g->l);
            else if((int)g->l==2)
                pr.C.circuit[os].bin_gates.emplace_back(g->g+offset[os],g->u+offset[os1],g->v,g->sc,g->l);
            assert(g->g+offset[os]<pr.val[os].size());
        }
        // Same for the gates of the first MHA_QK, now copied into slot 1.
        if (i == 4 && os != 4) { pr.C.circuit[4].uni_gates.clear(); pr.C.circuit[4].bin_gates.clear(); }
    }
    pr.C.circuit.erase(pr.C.circuit.begin()+5,pr.C.circuit.begin()+layer_id-cntp);
    pr.val.erase(pr.val.begin()+5,pr.val.begin()+layer_id-cntp);

    
    pr.C.size=pr.C.circuit.size();
    for(int i=1;i<pr.C.size;i++)
    {
        const u32 z0 = pr.C.circuit[i].zero_start_id, sz0 = pr.C.circuit[i].size;
        initLayer(pr.C.circuit[i], pr.val[i].size(), pr.C.circuit[i].ty);
        // initLayer resets zero_start_id. The unmerged layers (the rounding
        // checks) keep their zero region as an interval, which both the prover
        // and the verifier fold; without it the top rounding layer is unchecked.
        if (i >= 5 && z0 < sz0) pr.C.circuit[i].zero_intervals.emplace_back(z0, sz0);
        // A uni gate of an unmerged layer that reads the layer below stores
        // that layer's index, which the merge changed.
        if (i >= 5)
            for (auto &ug : pr.C.circuit[i].uni_gates)
                if (ug.lu) ug.lu = (u8)(i - 1);
        if(pr.C.circuit[i].ty!=layerType::FCONN)
            checkNormalLayer(pr.C.circuit[i],i,pr.val);
    }
}
void neuralNetwork::create(prover &pr, bool merge) 
{
    cout << "[DEBUG_LOG] neuralNetwork::create started. Prover address: " << &pr << endl;
    compute_e_table();
    
    prover::lasso_range_indices.clear();
    prover::lasso_range_offsets.clear();
    prover::const_one_indices.clear();
    prover::public_idx.clear();
    prover::public_val.clear();
    prover::output_idx.clear();
    prover::forge_fcx_idx = -1;
    prover::forge_fcx_layer = -1;
    pr.claimed_output.clear();
    g_rc_marks.clear();
    g_round_call_idx = g_sm1_call = g_sm2_call = g_ln_call = g_gelu_call = -1;
    g_last_q_off = -1; g_last_q_len = 0; g_round_calls = 0;
    _forge_round_done = false;
    for (bool &b : g_hook_done) b = false;
    //============================

    initParam(pr,layer_num);
    pr.C.init(Q_BIT_SIZE, SIZE);
    pr.val.resize(SIZE);
    val = pr.val.begin();
    i64 layer_id = 0;
    inputLayer(pr.C.circuit[layer_id++]);
    srand(1);   // the demo model: weights drawn by rand() from seed 1
    for (int i = 0; i < full_conn.size(); ++i) 
    {
        auto &fc = full_conn[i];
        refreshFCParam(fc);
        readFconWeight(fc.weight_start_id,pr.fc_real_row[i],pr.fc_real_col[i],i);
    }
    if (zk_env("FORGE_WEIGHT")) {
        // Malicious prover: use a different model (one weight + 1), consistently
        // in val0 and in the matrix-product tables. Only the model commitment
        // can reject it.
        mat_values[0][0] += 1;
        pr.val[0][full_conn[0].weight_start_id] = pr.val[0][full_conn[0].weight_start_id] + F(1);
        fprintf(stderr, "[FORGE_WEIGHT] weight 0 of matrix 0 changed by +1\n");
    }
    if (zk_env("FORGE_MATVAL")) {
        // Malicious prover: the matrix-product table holds W' (one weight + 1)
        // and the product output is computed with W'; val0 keeps W.
        mat_values[0][0] += 1;
        fprintf(stderr, "[FORGE_MATVAL] matrix 0 table entry 0 changed by +1, val0 unchanged\n");
    }
    if (const char* fl = zk_env("FORGE_LIST")) if (!strcmp(fl, "fc")) {
        // Malicious prover: the first product uses the weights of product 2
        // (same shape) and reports their location as its own.
        mat_values[0] = mat_values[2];
        full_conn[0].weight_start_id = full_conn[2].weight_start_id;
        pr.fc_start_id[0] = pr.fc_start_id[2];
        fprintf(stderr, "[FORGE_LIST] fc: product 0 uses the weights of product 2\n");
    }
    timer T;
    int logn = pr.C.circuit[0].bit_length;
    u64 n_sqrt = 1ULL << (logn - (logn >> 1));
    int c=0;
    pr.gens.resize(n_sqrt);
    G1 base=gen_gi(pr.gens.data(),n_sqrt);
    pr.gens.push_back(base);

    //(fork) - move -commitInput() after all auxiliaries added to val[0]
    // T.start();
    // pr.commitInput(pr.gens,32);  //commit weight
    // T.stop();
    // pr.proof_size+= 1<<(pr.cc.l/2);
    // cout<<"Model weight commit time: "<<T.elapse_sec()<<"s"<<endl;
    // cout<<"Start initiating circuit"<<endl;

    
    for (int i = 0; i < full_conn.size(); ++i) 
    {
        auto &fc = full_conn[i];
        refreshFCParam(fc);
        if(i==0)
        {
            q_offset=0;
        }
        read_layer_norm(0);
        bool * sparsity=new bool[pr.fc_input_row[i]*pr.fc_input_col[i]];
        memset(sparsity,0,sizeof(bool)*pr.fc_input_row[i]*pr.fc_input_col[i]);
        int cnt=0;
        for(int j=0;j<pr.fc_real_input_row[i];j++)
        for(int k=0;k<pr.fc_real_input_col[i];k++)
        {
            ++cnt;
            sparsity[j*pr.fc_input_col[i]+k]=true;
        }
        if(i%4==0 || i%4==2)
        {
            ln_checker_layer1(pr.C.circuit[layer_id], layer_id,0,input_e,input_c,pr.fc_real_input_col[0],sparsity);
            ln_checker_layer2(pr.C.circuit[layer_id], layer_id,0,input_e,input_c,sparsity);
            ln_checker_layer3(pr.C.circuit[layer_id], layer_id,0,input_e,input_c,pr.fc_real_input_col[0],sparsity);
        }
        pr.fc_input_id[i]=q_offset;
        const int fcx = (i == 0) ? zk_env_int("FORGE_FCX") : -1;
        if (fcx >= 0) {
            // Malicious prover: product 0 is computed from X' (one cell + 1);
            // val0 keeps X. The prover shows X' to the product sumcheck only.
            prover::forge_fcx_idx = (long long)q_offset + fcx;
            val[0][prover::forge_fcx_idx] += F_ONE;
            fprintf(stderr, "[FORGE_FCX] product 0 computed with val0[%lld] + 1\n", prover::forge_fcx_idx);
        }
        fullyConnLayer(pr.C.circuit[layer_id], layer_id, fc.weight_start_id,q_offset,0);
        if (fcx >= 0) val[0][prover::forge_fcx_idx] -= F_ONE;
        if (i == 0 && zk_env("FORGE_MATVAL") && !g_dry) {
            // Output column 0 with W'[0][0] = W[0][0] + 1.
            for (i64 r = 0; r < len; ++r)
                val[layer_id - 1][matIdx(r, 0, channel_out)] += val[0][q_offset + matIdx(r, 0, channel_in)];
        }
        int cx=7,ex=-8,cy=3,ey=-8;
        float c_A,e_A,c_B=1,e_B=-10,c_C=7,e_C=-8;
        c_A=input_c;
        e_A=input_e;
        
        roundLayer(pr.C.circuit[layer_id], layer_id,(float)c_A*c_B/c_C*pow(2,e_A+e_B-e_C));
        if(i%4==0)
        {
            multi_head_matrix_QK(pr.C.circuit[layer_id], layer_id);
            softmax_layer_1(pr.C.circuit[layer_id], layer_id,pow(2,e_C)*c_C,pow(2,e_C)*c_C,pow(2,e_C)*c_C,pow(1,-8));
            softmax_layer_2(pr.C.circuit[layer_id], layer_id,pow(2,e_C)*c_C,pow(2,e_C)*c_C,pow(2,e_C)*c_C,pow(1,-8));
            softmax_layer_3(pr.C.circuit[layer_id], layer_id,pow(2,e_C)*c_C,pow(2,e_C)*c_C,pow(2,e_C)*c_C,pow(1,-8));
        }
        if(i%4==2)
        {
            gelu_checker_layer1(pr.C.circuit[layer_id], layer_id,pr.fc_real_col[i],-8,48, -8,217,-8, 252,-8, 615,ex,cx,ey,cy);
            gelu_checker_layer2(pr.C.circuit[layer_id], layer_id,pr.fc_real_col[i],-8,48, -8,217,-8, 252,-8, 615,ex,cx,ey,cy);
            gelu_checker_layer3(pr.C.circuit[layer_id], layer_id,pr.fc_real_col[i],-8,48, -8,217,-8, 252,-8, 615,ex,cx,ey,cy);
        }
    }
   
    if(merge)
    {
        merge_layer(pr,layer_id);
    }
    if (prover::forge_fcx_idx >= 0) {
        // Layer index of product 0 after the merge.
        for (int i = 1; i < (int)pr.C.circuit.size(); ++i)
            if (pr.C.circuit[i].ty == layerType::FCONN) { prover::forge_fcx_layer = i; break; }
    }

    total_in_size += total_max_in_size + total_ave_in_size + total_relu_in_size;
    initLayer(pr.C.circuit[0], total_in_size, layerType::INPUT);
     assert(total_in_size == pr.val[0].size());

    pr.C.initSubset();
    if (const char* fl = zk_env("FORGE_LIST")) if (!strcmp(fl, "retype")) {
        // Malicious prover: its circuit treats the top layer as a plain output
        // layer instead of a zero-check layer.
        pr.C.circuit[pr.C.size - 1].zero_intervals.clear();
        fprintf(stderr, "[FORGE_LIST] retype: top layer %d no longer zero-checked in the prover's circuit\n",
                (int)pr.C.size - 1);
    }

    int cnt=0;
    for(int i=0;i<pr.C.size;i++)
        cnt+=pr.val[i].size();
    int bin=0,uni=0;
    for(int i=0;i<pr.C.size;i++)
    {
        bin+=pr.C.circuit[i].bin_gates.size();
        uni+=pr.C.circuit[i].uni_gates.size();
    }
    pr.mat_val=mat_values;
    if (const char* ti = zk_env("TAMPER_INPUT")) {
        long long i = std::atoll(ti);
        if (i >= 0 && i < (long long)pr.val[0].size()) {
            pr.val[0][i] = pr.val[0][i] + Fr(1);
            fprintf(stderr, "[TAMPER_INPUT] val0[%lld] += 1 after evaluation (circuit not recomputed)\n", i);
        }
    }
    // Statement output y: the real rows x real columns of the last rounding
    // layer. Its padding rows and columns are not part of the statement.
    // Real rows = the real sequence length (fc_real_input_row[0]); initParam
    // sets fc_real_input_row[i] = 32 for every later product, and the first
    // LayerNorm leaves rows >= real without gates, so padding rows of y are
    // not determined by X. Real row r of y depends only on rows <= r of every
    // layer (row-local gadgets; causal attention, keys j <= r), all of which
    // are fully constrained for r < real.
    {
        const int L = (int)full_conn.size() - 1;
        const int rows = pr.fc_real_input_row[0], cols = pr.fc_real_col[L], stride = pr.fc_col[L];
        assert(g_last_q_len == (long long)pr.fc_input_row[L] * stride);
        for (int r = 0; r < rows; ++r)
            for (int q = 0; q < cols; ++q)
                prover::output_idx.push_back((u32)(g_last_q_off + (long long)r * stride + q));
        if (!g_dry) {
            pr.claimed_output.reserve(prover::output_idx.size());
            for (u32 idx : prover::output_idx) pr.claimed_output.push_back(pr.val[0][idx]);
            Fr acc = 0;
            for (const F &y : pr.claimed_output) acc = acc * Fr(1315423911) + y;
            fprintf(stderr, "[OUTPUT] roundLayer calls=%d; claimed output %dx%d (%zu values) checksum=%s y[0]=%s\n",
                    g_round_calls, rows, cols, pr.claimed_output.size(), acc.getStr(16).c_str(),
                    pr.claimed_output.empty() ? "-" : pr.claimed_output[0].getStr(10).c_str());
            if (zk_env("FORGE_PUBLIC") && !pr.claimed_output.empty()) {
                pr.claimed_output[0] += F_ONE;
                fprintf(stderr, "[FORGE_PUBLIC] claimed output y[0] reported as val0 value + 1\n");
            }
            if (zk_env("FORGE_PADOUT")) {
                // Malicious prover: report y with its padding rows (the shape
                // the statement had before), so the claim covers 32 rows.
                for (int r = rows; r < pr.fc_input_row[L]; ++r)
                    for (int q = 0; q < cols; ++q)
                        pr.claimed_output.push_back(pr.val[0][g_last_q_off + (long long)r * stride + q]);
                fprintf(stderr, "[FORGE_PADOUT] claimed output reported with padding rows (%zu values)\n",
                        pr.claimed_output.size());
            }
        }
    }
    hook_report("FORGE_TIE", HK_TIE, "no rounding tie in the chosen layer");
    hook_report("FORGE_ABS", HK_ABS, "no |q| = 1 in the chosen GeLU");
    hook_report("FORGE_GELU88", HK_GELU88, "no |q| = 88 in the chosen GeLU");
    hook_report("FORGE_PMAX1", HK_PMAX1, "no score equal to the row maximum minus 1");
    hook_report("FORGE_SIGMA0", HK_SIGMA0, "no constant row (B = 1) in the chosen LayerNorm");
    hook_report("FORGE_LNY", HK_LNY, "no suitable LayerNorm output");
    hook_report("FORGE_GELUY", HK_GELUY, "no suitable GeLU output");
    hook_report("FORGE_SPROD", HK_SPROD, "no suitable softmax output");

    cout << "[Log] Total Lasso Range Indices collected: " << prover::lasso_range_indices.size() << endl;
    if (zk_env("DEBUG_RC")) {
        // Report range-check entries outside [0, 2^64) (after the offset), by gadget.
        Fr two63 = Fr(1); for (int b = 0; b < 63; ++b) two63 = two63 + two63;
        size_t shown = 0, bad = 0;
        std::map<std::string, size_t> per;
        for (size_t k = 0; k < prover::lasso_range_indices.size(); ++k) {
            Fr x = pr.val[0][prover::lasso_range_indices[k]];
            if (k < prover::lasso_range_offsets.size() && prover::lasso_range_offsets[k]) { if (prover::lasso_range_offsets[k] == ~0ull) x -= Fr(1); else x += two63; }
            uint8_t buf[40] = {0}; x.getLittleEndian(buf, sizeof(buf));
            bool ok = true; for (int bi = 8; bi < 40; ++bi) if (buf[bi]) ok = false;
            if (ok) continue;
            ++bad;
            const char* name = "?";
            for (auto &m : g_rc_marks) { if (m.first <= k) name = m.second; else break; }
            per[name]++;
            if (shown++ < 20) {
                Fr y = pr.val[0][prover::lasso_range_indices[k]];
                fprintf(stderr, "[DEBUG_RC] k=%zu idx=%u gadget=%s value=%s%s\n", k, prover::lasso_range_indices[k], name,
                        y.isNegative() ? "-" : "", (y.isNegative() ? -y : y).getStr(10).c_str());
            }
        }
        fprintf(stderr, "[DEBUG_RC] %zu out-of-range entries\n", bad);
        for (auto &e : per) fprintf(stderr, "[DEBUG_RC]   %s: %zu\n", e.first.c_str(), e.second);
    }
    if (const char* _fe = zk_env("FORGE_RANGE")) {
        long _w = atol(_fe); size_t _n = prover::lasso_range_indices.size();
        int _sh = zk_env("FORGE_SHIFT") ? atoi(zk_env("FORGE_SHIFT")) : 16;
        Fr _d = Fr(1); for (int _k=0;_k<_sh;_k++) _d = _d + _d;
        if (_n > 0) {
            size_t _pos = (_w < 0) ? (size_t)((long)_n + _w) : (size_t)_w;
            if (_pos >= _n) _pos = _n - 1;
            unsigned int _fi = prover::lasso_range_indices[_pos];
            pr.val[0][_fi] = pr.val[0][_fi] + _d;
            cout << "[FORGE_RANGE] pos=" << _pos << " val[0][" << _fi << "] +2^" << _sh << endl;
        }
    }
    if (g_dry) return;   // verifier setup: no commitment to a witness

    T.start();
    pr.commitInput(pr.gens,32);  //commit weight
    T.stop();
    // Accounting fix: the input commitment is 2^(l/2) G1 elements of
    // G_BYTE_SIZE bytes each (the release counted them as single bytes), and
    // prover::init() later resets proof_size, so it is kept separately.
    pr.input_commit_bytes = (u64)(1ull << (pr.cc.l/2)) * G_BYTE_SIZE;
    pr.initial_commitment_time = T.elapse_sec(); // store on the prover object
    cout << "[Step 1/4] Model Weights Commitment Finished: " << pr.initial_commitment_time << "s" << endl;
    cout<<"Start initiating circuit"<<endl;
    // original log line surfaced in the captured stdout
    cout << "[DEBUG_LOG] Full input commit time (weights+aux): " << T.elapse_sec() << "s" << endl;


    cout << "[DEBUG_LOG] neuralNetwork::create finished. Total in val[0]: " << pr.val[0].size() << endl;
}

void neuralNetwork::buildPublic(PublicParams &pp)
{
    // The verifier runs the circuit construction itself, with every adversarial
    // hook off and without the matrix products (their outputs are witness
    // values; the gates and index lists do not depend on them).
    timer TB; TB.start();
    g_dry = true;
    std::unique_ptr<prover> dp(new prover());
    create(*dp, 1);
    g_dry = false;

    pp.C = std::move(dp->C);
    pp.nfc = (int)full_conn.size();
    for (int i = 0; i < pp.nfc; ++i) {
        pp.fc_row[i] = dp->fc_row[i];
        pp.fc_col[i] = dp->fc_col[i];
        pp.fc_input_row[i] = dp->fc_input_row[i];
        pp.fc_input_id[i] = dp->fc_input_id[i];
        pp.fc_start_id[i] = dp->fc_start_id[i];
    }
    pp.in_size = dp->val[0].size();
    pp.in_log = pp.C.circuit[0].bit_length;
    pp.range_idx = std::move(prover::lasso_range_indices);
    pp.range_off = std::move(prover::lasso_range_offsets);
    pp.range_off.resize(pp.range_idx.size(), 0);
    pp.const_one = std::move(prover::const_one_indices);
    pp.exp_pairs = std::move(prover::exp_lookup_pairs);
    pp.exp_table = prover::exp_table_padded;
    pp.exp_log = prover::exp_table_log_size;
    pp.input_idx = std::move(prover::public_idx);
    pp.input_val = std::move(prover::public_val);
    pp.output_idx = std::move(prover::output_idx);
    {
        const int L = pp.nfc - 1;
        pp.out_rows = dp->fc_real_input_row[0];   // real rows (see the statement output y in create)
        pp.out_cols = dp->fc_real_col[L];
    }
    prover::lasso_range_indices.clear();
    prover::lasso_range_offsets.clear();
    prover::const_one_indices.clear();
    prover::exp_lookup_pairs.clear();
    prover::public_idx.clear();
    prover::public_val.clear();
    prover::output_idx.clear();
    TB.stop();
    pp.build_seconds = TB.elapse_sec();

    // Assumption A4, checked once at setup (publication of the model): every
    // value of the model region lies in the bound the soundness analysis
    // (tools/smt_gadgets, "Bounds used") takes for it. The region holds the
    // weight matrices (padded entries included: they are part of the weight
    // table that verifier.cpp checks per proof against [0, 65536)), the
    // LayerNorm weights qw and biases qb (analysis: qw, qb in [0, 65536)), and
    // unused alignment cells (0). The bound is [0, 65536) for every cell.
    {
        timer TA; TA.start();
        assert(g_model_begin >= 0 && (u64)g_model_end <= pp.in_size);
        const F *mv = dp->val[0].data();
        long long bad = -1;
        #pragma omp parallel for schedule(static) reduction(max:bad)
        for (long long j = g_model_begin; j < g_model_end; ++j) {
            uint8_t b[32] = {0};
            mv[j].getLittleEndian(b, sizeof(b));
            bool ok = true;
            for (int k = 2; k < 32; ++k) if (b[k]) { ok = false; break; }
            if (!ok && j > bad) bad = j;
        }
        TA.stop();
        if (bad >= 0) {
            std::string where = "unused alignment cell";
            for (int i = 0; i < pp.nfc; ++i) {
                const long long s = pp.fc_start_id[i], n = (long long)pp.fc_row[i] * pp.fc_col[i];
                if (bad >= s && bad < s + n)
                    where = "weight matrix " + std::to_string(i) + " entry " + std::to_string(bad - s);
            }
            for (size_t k = 0; k < g_ln_slots.size(); ++k) {
                const auto &sl = g_ln_slots[k];
                if (bad >= sl[0] && bad < sl[0] + sl[2])
                    where = "LayerNorm slot " + std::to_string(k) + " weight qw[" + std::to_string(bad - sl[0]) + "]";
                if (bad >= sl[1] && bad < sl[1] + sl[2])
                    where = "LayerNorm slot " + std::to_string(k) + " bias qb[" + std::to_string(bad - sl[1]) + "]";
            }
            const F &x = mv[bad];
            fprintf(stderr, "[setup] model value outside bound: val0[%lld] (%s) = %s%s, bound [0, 65536). "
                    "Setup refused; no public parameters are issued.\n", bad, where.c_str(),
                    x.isNegative() ? "-" : "", (x.isNegative() ? -x : x).getStr(10).c_str());
            pp.setup_ok = false;
            return;
        }
        fprintf(stderr, "[setup] model bound check: %lld cells of the model region in [0, 65536) "
                "(%zu LayerNorm slots), %.3f s\n", (long long)(g_model_end - g_model_begin),
                g_ln_slots.size(), TA.elapse_sec());
    }

    // Hyrax generators and the model commitment: the rows of val0 that hold
    // the weights and LayerNorm parameters, as the reference model sets them.
    timer TS; TS.start();
    const int l = pp.in_log;
    const u64 col = 1ull << (l - l / 2);
    pp.gens.resize(col);
    pp.gens_base = gen_gi(pp.gens.data(), (int)col);
    assert(g_model_begin % (i64)col == 0 && g_model_end % (i64)col == 0);
    assert((u64)g_model_end <= pp.in_size);
    const u64 rows = (u64)(g_model_end - g_model_begin) / col;
    pp.model_row_begin = (u64)g_model_begin / col;
    pp.comW.assign(rows, G1());
    const F *model = dp->val[0].data() + g_model_begin;
    #pragma omp parallel for schedule(dynamic)
    for (long long r = 0; r < (long long)rows; ++r) {
        const F *rowp = model + (size_t)r * col;
        bool zero = true;
        for (u64 q = 0; q < col && zero; ++q) if (!rowp[q].isZero()) zero = false;
        if (zero) pp.comW[r].clear();
        else G1::mulVec(pp.comW[r], pp.gens.data(), rowp, col);
    }
    TS.stop();
    pp.commit_seconds = TS.elapse_sec();
    for (int i = 0; i < pp.nfc; ++i) {
        delete[] mat_values[i];
        mat_values[i] = nullptr;
    }
    dp.reset();

    // Digest of the public parameters (absorbed first into the transcript).
    timer TD; TD.start();
    fs::Sha256 H;
    auto put_u64 = [&](u64 x) { uint8_t b[8]; for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(x >> (8 * i)); H.update(b, 8); };
    auto put_fr = [&](const F &x) { uint8_t b[32]; size_t n = x.serialize(b, sizeof(b)); put_u64(n); H.update(b, n); };
    auto put_g1 = [&](const G1 &x) { uint8_t b[64]; size_t n = x.serialize(b, sizeof(b)); put_u64(n); H.update(b, n); };
    put_u64(pp.C.size);
    // Gates: each layer hashed in parallel chunks, chunk digests in order.
    std::vector<std::array<uint8_t, 32>> layer_digest(pp.C.size);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < (int)pp.C.size; ++i) {
        const layer &ly = pp.C.circuit[i];
        fs::Sha256 h;
        std::vector<uint8_t> buf;
        buf.reserve(1 << 16);
        auto pu = [&](u64 x) {
            for (int k = 0; k < 8; ++k) buf.push_back((uint8_t)(x >> (8 * k)));
            if (buf.size() >= (1u << 16)) { h.update(buf.data(), buf.size()); buf.clear(); }
        };
        pu((u64)ly.ty); pu(ly.size); pu((u64)(int64_t)ly.bit_length); pu(ly.need_phase2);
        pu(ly.zero_start_id); pu(ly.size_u[0]); pu(ly.size_u[1]); pu(ly.size_v[0]); pu(ly.size_v[1]);
        pu((u64)(int64_t)ly.bit_length_u[0]); pu((u64)(int64_t)ly.bit_length_u[1]);
        pu((u64)(int64_t)ly.bit_length_v[0]); pu((u64)(int64_t)ly.bit_length_v[1]);
        pu((u64)(int64_t)ly.max_bl_u); pu((u64)(int64_t)ly.max_bl_v);
        pu(ly.zero_intervals.size());
        for (auto &z : ly.zero_intervals) { pu(z.first); pu(z.second); }
        pu(ly.uni_interval.size());
        for (auto &z : ly.uni_interval) { pu((u64)(int64_t)z.first); pu((u64)(int64_t)z.second); }
        pu(ly.bin_interval.size());
        for (auto &z : ly.bin_interval) { pu((u64)(int64_t)z.first); pu((u64)(int64_t)z.second); }
        pu(ly.uni_gates.size());
        for (auto &g : ly.uni_gates) { pu(g.g); pu(g.u); pu(g.lu); pu((u64)g.sc); pu((u64)(g.sc >> 64)); }
        pu(ly.bin_gates.size());
        for (auto &g : ly.bin_gates) { pu(g.g); pu(g.u); pu(g.v); pu(g.l); pu((u64)g.sc); pu((u64)(g.sc >> 64)); }
        pu(ly.ori_id_u.size()); for (u32 x : ly.ori_id_u) pu(x);
        pu(ly.ori_id_v.size()); for (u32 x : ly.ori_id_v) pu(x);
        h.update(buf.data(), buf.size());
        h.final(layer_digest[i].data());
    }
    for (auto &d : layer_digest) H.update(d.data(), 32);
    put_u64(pp.nfc);
    for (int i = 0; i < pp.nfc; ++i) {
        put_u64(pp.fc_row[i]); put_u64(pp.fc_col[i]); put_u64(pp.fc_input_row[i]);
        put_u64(pp.fc_input_id[i]); put_u64(pp.fc_start_id[i]);
    }
    put_u64(pp.in_size); put_u64(pp.in_log);
    put_u64(pp.range_idx.size());
    for (size_t k = 0; k < pp.range_idx.size(); ++k) { put_u64(pp.range_idx[k]); put_u64(pp.range_off[k]); }
    put_u64(pp.const_one.size()); for (u32 x : pp.const_one) put_u64(x);
    put_u64(pp.exp_pairs.size()); for (auto &e : pp.exp_pairs) { put_u64(e.t_idx); put_u64(e.E_idx); }
    put_u64(pp.exp_log); put_u64(pp.exp_table.size()); for (const F &x : pp.exp_table) put_fr(x);
    put_u64(pp.input_idx.size());
    for (size_t k = 0; k < pp.input_idx.size(); ++k) { put_u64(pp.input_idx[k]); put_fr(pp.input_val[k]); }
    put_u64(pp.output_idx.size()); for (u32 x : pp.output_idx) put_u64(x);
    put_u64(pp.out_rows); put_u64(pp.out_cols);
    put_u64(pp.model_row_begin); put_u64(pp.comW.size()); for (const G1 &x : pp.comW) put_g1(x);
    put_g1(pp.gens_base); put_u64(pp.gens.size()); for (const G1 &x : pp.gens) put_g1(x);
    H.final(pp.digest);
    TD.stop();
    pp.digest_seconds = TD.elapse_sec();
    fprintf(stderr, "[setup] public parameters: circuit build %.3f s, model commitment %llu rows %.3f s, "
            "digest %.3f s, digest %s\n", pp.build_seconds, (unsigned long long)rows, pp.commit_seconds,
            pp.digest_seconds, fs::hex32(pp.digest).c_str());
}

void neuralNetwork::inputLayer(layer &circuit) 
{
    initLayer(circuit, total_in_size, layerType::INPUT);
    for (i64 i = 0; i < total_in_size; ++i) 
        circuit.uni_gates.emplace_back(i, 0, 0, 1);

    calcInputLayer(circuit);
}


pair<int,int> search(double scale)
{
    double mindiff=1e9;
    int best_e,best_c;
    for(int e=-10;e<=10;e++)
    for(int c=1;c<=800;c++)
    {
        double s=pow(2,e)*c;
        if(abs(s-scale)<mindiff)
        {
            mindiff=abs(s-scale);
            best_e=e;
            best_c=c;
        }
    }
    return make_pair(best_e,best_c);
}

void neuralNetwork::read_layer_norm(int ln_id)
{
    //int layer_norm_w_c[30], layer_norm_w_e[30],layer_norm_b_c[30], layer_norm_b_e[30];
    //int layer_norm_w_q_start[30],layer_norm_b_q_start[30];
    // Parameters go to the next free slot of the LayerNorm block of the model
    // region (initParam), not to the end of val0.
    int orgsize=(int)g_ln_next;
    g_ln_next += 2*channel_out;
    assert(g_ln_next <= g_ln_base + LN_BLOCK);
    layer_norm_w_c[ln_id]=1;
    layer_norm_w_e[ln_id]=0;
    layer_norm_b_c[ln_id]=1;
    layer_norm_b_e[ln_id]=-8;
    layer_norm_w_q_start[ln_id]=orgsize;
    layer_norm_b_q_start[ln_id]=orgsize+channel_out;

    for(int i=0;i<channel_out;i++)
        val[0][i+layer_norm_w_q_start[ln_id]]=1;
    for(int i=0;i<channel_out;i++)
        val[0][i+layer_norm_b_q_start[ln_id]]=1;
    g_ln_slots.push_back({(i64)layer_norm_w_q_start[ln_id], (i64)layer_norm_b_q_start[ln_id], (i64)channel_out});
    if (g_dry && g_ln_slots.size() == 1 && std::getenv("FORGE_MODELBOUND")) {
        // Harness (setup side, so read with getenv in the dry pass): the
        // reference model's first LayerNorm weight is 65536, just outside the
        // bound [0, 65536) the analysis assumes. The setup bound check refuses it.
        val[0][layer_norm_w_q_start[ln_id]] = 65536;
        fprintf(stderr, "[FORGE_MODELBOUND] reference model: LayerNorm slot 0 weight 0 (val0[%d]) set to 65536, bound [0, 65536)\n",
                layer_norm_w_q_start[ln_id]);
    }
    if (zk_env("FORGE_LNPARAM") && !g_hook_done[HK_LNPARAM]) {
        // Malicious prover: a different LayerNorm weight, used consistently.
        val[0][layer_norm_w_q_start[ln_id]] = 2;
        g_hook_done[HK_LNPARAM] = true;
        fprintf(stderr, "[FORGE_LNPARAM] LayerNorm weight 0 of the first LayerNorm set to 2\n");
    }

}   
std::ostream& operator<<(std::ostream& os, __int128_t value) {
    if (value < 0) {
        os << '-';
        value = -value;
    }
    // save flags to restore them
    std::ios_base::fmtflags flags(os.flags());
    // set zero fill
    os << std::setfill('0') << std::setw(13);

    // 128-bit number has at most 39 digits,
    // so the below loop will run at most 3 times
    const int64_t modulus = 10000000000000; // 10**13
    do {
        int64_t val = value % modulus;
        value /= modulus;
        if (value == 0) {
            os.flags(flags);
            return os << val;
        }
        os << val;
    } while (1);
}
void neuralNetwork::ln_checker_layer1(layer &circuit, i64 &layer_id, int ln_id, int ey,int cy,int real_cn_in,bool* sparsity_map)
{
    
    int cw= layer_norm_w_c[ln_id]; //scale w  //TODO we need to fix all layer_norm value's read
    int ew= layer_norm_w_e[ln_id];
    int cb= layer_norm_b_c[ln_id];  //scale b
    int eb= layer_norm_b_e[ln_id];
    double sw=pow(2,ew)*cw,sb=pow(2,eb)*cb;
    double sy=pow(2,ey)*cy;
    int qw_off= layer_norm_w_q_start[ln_id];  // place of w vector
    int qb_off= layer_norm_b_q_start[ln_id];  // place of b vector
    
    int c1,e1,c2,e2;
    pair<int,int> S1,S2;
    S1=search(sw*sqrt(real_cn_in)/sy); // TODO: s1 is wrong, channel_out should be something else
    S2=search(sb/sy);
    e1=S1.first;
    c1=S1.second;
    e2=S2.first;
    c2=S2.second;
    layer_norm_c1[ln_id]=c1;
    layer_norm_e1[ln_id]=e1;
    layer_norm_c2[ln_id]=c2;
    layer_norm_e2[ln_id]=e2;
    int m=multi_max::max(1,-e1,-e2);
    i64 block_len = len* channel_in;
    // outputs: y-a (block_len), f1, f2, sum check, w check, e1 check (len each)
    int output_size=block_len+5*len;
    initLayer(circuit, output_size, layerType::LAYER_NORM_1);  //TODO: the output dim of the layer
    circuit.need_phase2=true;
    circuit.zero_start_id=block_len+2*len;
    int orgsize=val[0].size() ;
    val[0].resize(orgsize+10+block_len*4+6*len);// y(768*len), sum,B, sigma, delta1, delta2(768*len), delta2 lo, delta2 hi, w, e1
    for(int i=orgsize;i<val[0].size();i++)
        val[0][i]=0;
    ln_aux_start=orgsize; 
    val[0][orgsize]=1; pin_const_one(orgsize);
    total_relu_in_size += 10+ block_len*4+6*len;
    ll qx[1024]={0},a[1024]={0};
    ll qw[1024],qb[1024];
    for (i64 co = 0; co < channel_in; ++co) 
    {
        qw[co]=convert(val[0][qw_off+co]);
        qb[co]=convert(val[0][qb_off+co]);
    }
    __int128 mn=1;
    const int ln_call = ++g_ln_call;
    const bool forge_sigma0 = zk_hook_at("FORGE_SIGMA0", ln_call);
    const bool forge_lny = zk_env_int("FORGE_LNY") == ln_call;
    const bool forge_lnsum = zk_env_int("FORGE_LNSUM") == ln_call;
    for (i64 i = 0; i < len; i++)
    {
        ll sum=0,B=1,sigma;
        if(!sparsity_map[i*channel_in])
        {
            continue;
        }
        // The sum cell holds the field sum of the row, which the sum gate
        // checks (ll is __int128, but the Fr assignment below takes 64 bits).
        Fr sumF = 0;
        for (i64 co = 0; co < channel_in; ++co)
        {
            i64 g = matIdx(i, co, channel_in);
            qx[co]=convert(val[0][q_offset+g]);
            sum+=qx[co];
            sumF+=val[0][q_offset+g];
        }
        for (i64 co = 0; co < channel_in; ++co) 
        {
            if(!sparsity_map[i*channel_in+co])
                continue;
            a[co]=qx[co]*real_cn_in-sum;  //TODO here has to change
            B+=a[co]*a[co];
        }
        assert(B!=0);
        // sigma = round(sqrt(B)), ties impossible for integer B: the unique
        // sigma >= 1 with sigma^2 - sigma + 1 <= B <= sigma^2 + sigma. delta1 =
        // (sigma^2 + sigma - B) * (B - sigma^2 + sigma - 1), factors sum 2*sigma - 1.
        {
            ll s = (ll)sqrtl((long double)B);
            while (s > 0 && s*s > B) --s;
            while ((s+1)*(s+1) <= B) ++s;
            sigma = (s*s + s < B) ? s + 1 : s;
        }
        assert(sigma!=0);
        assert(sigma*sigma+sigma-B<(1ll<<32) && sigma*sigma+sigma-B>=0);
        assert(B-sigma*sigma+sigma-1<(1ll<<32) && B-sigma*sigma+sigma-1>=0);
        Fr delta1= Fr(sigma*sigma+sigma-B)*Fr(B-sigma*sigma+sigma-1);
        const bool sigma0_row = forge_sigma0 && !g_hook_done[HK_SIGMA0] && B == 1;
        if (sigma0_row) {
            // Malicious prover: a constant row (B = 1) with sigma = 0 has
            // delta1 = 0 and d2 = 0 for every qy; it shifts qy by 7.
            sigma = 0;
            delta1 = Fr(0);
            g_hook_done[HK_SIGMA0] = true;
            fprintf(stderr, "[FORGE_SIGMA0] LayerNorm call %d row %lld: sigma 1 -> 0, outputs + 7\n", ln_call, (long long)i);
        }
        for (i64 co = 0; co < channel_in; ++co) 
        {
            i64 g = matIdx(i, co, channel_in);
            if(!sparsity_map[g])
            {
                continue;
            }
            // Round half up: with Z = 2^(e1+m)*c1*qw*a + 2^(e2+m)*c2*qb*sigma,
            // H = 2^(m-1)*sigma and D = Z - 2H*qy, the gates give
            // term1 = H - 1 - D and term2 = H + D (sum 2H - 1), and d2 =
            // term1*term2 >= 0 forces D in [-H, H): qy = floor((Z + H) / 2H).
            const ll Z = (1ll<<(e1+m))*c1*qw[co]*a[co]+(1ll<<(e2+m))*c2*qb[co]*sigma;
            const ll H = (1ll<<(m-1))*sigma;
            ll qy = sigma0_row ? (ll)round(pow(2,e2)*c2*qb[co]) + 7 : (ll)floor_div(Z + H, 2*H);

            int y_off=orgsize+10+g;
            int d2_off=orgsize+10+block_len+len*4+matIdx(i, co, real_cn_in);
            val[0][y_off]=qy;
            ll term1,term2;
            term1=H-1-(Z-2*H*qy);
            term2=H+(Z-2*H*qy);
            assert(term1>=0&&term2>=0);
            val[0][d2_off]=Fr(term1)*Fr(term2);
            // d2 <= H^2 exceeds 2^64 once sigma > 2^23, so it is range-checked as
            // two 64-bit limbs d2 = lo + 2^64 * hi (split gate in LAYER_NORM_3).
            const int d2lo_off=orgsize+10+block_len*2+len*4+matIdx(i, co, real_cn_in);
            const int d2hi_off=d2lo_off+block_len;
            {
                unsigned __int128 prod = (term1 >= 0 && term2 >= 0)
                    ? (unsigned __int128)term1 * (unsigned __int128)term2 : 0;
                val[0][d2lo_off] = fr_from_u64_nn((unsigned long long)prod);
                val[0][d2hi_off] = fr_from_u64_nn((unsigned long long)(prod >> 64));
            }
            if (forge_lny && !g_hook_done[HK_LNY]) {
                // Malicious prover: qy* (not a small integer) with term1 * term2
                // = d small, so d2 is in range; only the range check on qy rejects it.
                // term1 = 2H*qy + (H - 1 - Z), term1 + term2 = 2H - 1.
                const Fr k = fr_ll(2*H);
                const Fr a0 = fr_ll(H - 1 - Z);
                Fr z; long long d;
                if (forge_product(a0, k, k - Fr(1), z, d)) {
                    val[0][y_off] = z;
                    val[0][d2_off] = Fr(d);
                    val[0][d2lo_off] = Fr(d);
                    val[0][d2hi_off] = Fr(0);
                    g_hook_done[HK_LNY] = true;
                    fprintf(stderr, "[FORGE_LNY] LayerNorm call %d elem %lld: qy %lld -> field element %s, d2 = %lld\n",
                            ln_call, (long long)g, (long long)qy, z.getStr(16).c_str(), d);
                }
            }
            positive_check+=1;  //add one d2

            rc_mark("LN.d2lo"); prover::lasso_range_indices.push_back(d2lo_off);
            rc_mark("LN.d2hi"); prover::lasso_range_indices.push_back(d2hi_off);
            // qy is otherwise bound only through the product term1*term2.
            rc_mark("LN.qy"); range_check_signed(y_off);
            //============================
        }
        int sum_off=orgsize+10+block_len+i;
        val[0][sum_off]=sumF;
        if (forge_lnsum && i == 0) {
            // Malicious prover: the row sum of row 0 is off by one.
            val[0][sum_off] += F_ONE;
            fprintf(stderr, "[FORGE_LNSUM] LayerNorm call %d row 0: sum + 1\n", ln_call);
        }
        int b_off=orgsize+10+block_len+len+i;
        val[0][b_off]=B;
        int sig_off=orgsize+10+block_len+len*2+i;
        val[0][sig_off]=sigma;
        int d1_off=orgsize+10+block_len+len*3+i;
        val[0][d1_off]=delta1;
        positive_check+=1;  //add one d1

         rc_mark("LN.d1"); prover::lasso_range_indices.push_back(d1_off);
         // sigma in [0, 2^64): the two factors of delta1 sum to 2*sigma-1, so
         // sigma >= 1 forces both factors to be non-negative.
         // sigma >= 1: sigma = 0 is accepted for a constant row (B = 1) and
         // then leaves every output of that row free.
         rc_mark("LN.sigma"); range_check_ge1(sig_off);
         // sigma <= 2^53: w = 2^11*(sigma-1) in U64. With this bound the d2
         // product stays below r and the limb split cannot wrap.
         // e1 = sigma^2 + sigma - B in U64: the factors of delta1 are then e1
         // and 2*sigma-1-e1, so the delta1 product stays below r.
         int w_off=orgsize+10+block_len*4+len*4+i;
         int e1_off=w_off+len;
         val[0][w_off]=Fr(sigma)*Fr(1ll<<11)-Fr(1ll<<11);
         val[0][e1_off]=Fr(sigma)*Fr(sigma)+Fr(sigma)-Fr(B);
         if (zk_env_int("FORGE_LNW") == ln_call && i == 0) {
             // Malicious prover: w and e1 of row 0 set to 0, which passes their
             // range checks; only the two zero gates tying them to sigma and B reject.
             val[0][w_off]=Fr(0);
             val[0][e1_off]=Fr(0);
             fprintf(stderr, "[FORGE_LNW] LayerNorm call %d row 0: w and e1 set to 0\n", ln_call);
         }
         rc_mark("LN.w"); prover::lasso_range_indices.push_back(w_off);
         rc_mark("LN.e1"); prover::lasso_range_indices.push_back(e1_off);
        //============================
    }
    if (zk_env_int("FORGE_PADLN") == ln_call) {
        // Malicious prover: change one LayerNorm output on the first row this
        // call leaves without gates (a padding row), before the next product
        // reads it; every later layer is computed honestly from it.
        i64 prow = -1;
        for (i64 i = 0; i < len && prow < 0; i++) if (!sparsity_map[i*channel_in]) prow = i;
        if (prow < 0) {
            fprintf(stderr, "[FORGE_PADLN] not applicable: LayerNorm call %d has gates on every row\n", ln_call);
        } else {
            const long long d = zk_env("FORGE_PADLN_DELTA") ? std::atoll(zk_env("FORGE_PADLN_DELTA")) : 100;
            const int y_off = orgsize + 10 + matIdx(prow, 0, channel_in);
            val[0][y_off] += Fr(d);
            fprintf(stderr, "[FORGE_PADLN] LayerNorm call %d row %lld col 0: output qy (val0[%d]) += %lld; this row has no LayerNorm gates\n",
                    ln_call, (long long)prow, y_off, d);
        }
    }
    Fr SUM=0;
    for (i64 i = 0; i < len; i++)
    {
        if(!sparsity_map[i*channel_in])
        {
            continue;
        }
        int sum_off=orgsize+10+block_len+i;
        int sig_off=orgsize+10+block_len+len*2+i;
        int b_off=orgsize+10+block_len+len+i;
        for (i64 co = 0; co < channel_in; ++co) 
        {
            int g = matIdx(i, co, channel_in);
            if(!sparsity_map[g])
            {
                continue;
            }
            circuit.uni_gates.emplace_back(g, q_offset+g, 0, real_cn_in); // verify a with x and sum 
            circuit.uni_gates.emplace_back(g, sum_off, 0, -1);
            if(i==2)
            {
                SUM+=val[0][q_offset+g];
            }
            circuit.uni_gates.emplace_back(block_len+len*2+i, q_offset+g, 0, 1); //+xi
        }
        circuit.bin_gates.emplace_back(block_len+i, sig_off,sig_off, 1,0);//sigma^2
        circuit.uni_gates.emplace_back(block_len+i, sig_off, 0, 1);  //sigma
        // sigma^2 + sigma - B (no +1: sigma = round(sqrt(B)) uniquely)
        circuit.uni_gates.emplace_back(block_len+i, b_off, 0, -1); //-B


        circuit.bin_gates.emplace_back(block_len+len+i, sig_off,sig_off, -1,0);//-sigma^2
        circuit.uni_gates.emplace_back(block_len+len+i, sig_off, 0, 1);  //sigma
        circuit.uni_gates.emplace_back(block_len+len+i, b_off, 0, 1); //+B
        circuit.uni_gates.emplace_back(block_len+len+i, orgsize, 0, -1); //-1: B - sigma^2 + sigma - 1
        circuit.uni_gates.emplace_back(block_len+len*2+i, sum_off, 0, -1);  //-SUM
        int w_off=orgsize+10+block_len*4+len*4+i;
        int e1_off=w_off+len;
        // w - 2^11*sigma + 2^11 = 0
        circuit.uni_gates.emplace_back(block_len+len*3+i, w_off, 0, 1);
        circuit.uni_gates.emplace_back(block_len+len*3+i, sig_off, 0, -(1ll<<11));
        circuit.uni_gates.emplace_back(block_len+len*3+i, orgsize, 0, 1ll<<11);
        // e1 - sigma^2 - sigma + B = 0
        circuit.uni_gates.emplace_back(block_len+len*4+i, e1_off, 0, 1);
        circuit.bin_gates.emplace_back(block_len+len*4+i, sig_off, sig_off, -1, 0);
        circuit.uni_gates.emplace_back(block_len+len*4+i, sig_off, 0, -1);
        circuit.uni_gates.emplace_back(block_len+len*4+i, b_off, 0, 1);
    }
    
    calcNormalLayer(circuit, layer_id);
    for (i64 i = 0; i < len; i++)
    {
        for (int k = 2; k <= 4; ++k) {
            const bool z = val[layer_id][block_len+len*k+i].isZero();
            if (zk_malicious()) { if (!z) std::fprintf(stderr,"[malicious-prover] stripped assert (isZero) layer=%lld i=%lld\n",(long long)layer_id,(long long)(block_len+len*k+i)); }
            else assert(z);
        }
    }

    layer_id++;
}

void neuralNetwork::ln_checker_layer2(layer &circuit, i64 &layer_id, int ln_id, int ey,int cy,bool* sparsity_map)
{
    int cw= layer_norm_w_c[ln_id]; //scale w  //TODO we need to fix all layer_norm value's read
    int ew= layer_norm_w_e[ln_id];
    int cb= layer_norm_b_c[ln_id];  //scale b
    int eb= layer_norm_b_e[ln_id];
    int qw_off= layer_norm_w_q_start[ln_id];  // place of w vector
    int qb_off= layer_norm_b_q_start[ln_id];  // place of b vector
    int c1,e1,c2,e2;
    c1=layer_norm_c1[ln_id];
    e1=layer_norm_e1[ln_id];
    c2=layer_norm_c2[ln_id];
    e2=layer_norm_e2[ln_id];
    int m=multi_max::max(-e1,-e2,1);
    i64 block_len = len* channel_in;
    int output_size=2*block_len+2*len;
    initLayer(circuit, output_size, layerType::LAYER_NORM_2);  //TODO: the output dim of the layer
    circuit.need_phase2=true;
    circuit.zero_start_id=2*block_len;
    int orgsize=ln_aux_start;
    //ll qx[1024],a[1024];
    //ll qw[1024],qb[1024];
    for (i64 i = 0; i < len; i++)
    {
        int sum_off=orgsize+10+block_len+i;
        int sig_off=orgsize+10+block_len+len*2+i;
        int b_off=orgsize+10+block_len+len+i;

        // (2*qy+1)*(1ll<<(m-1))*sigma+1  -(1ll<<(e1+m))*c1*qw[co]*a[co]  -(1ll<<(e2+m))*c2*qb[co]*sigma;

        ll SUM=0,cir=0;
        for (i64 co = 0; co < channel_in; ++co) 
        {
            int g = matIdx(i, co, channel_in);
            int y_off=orgsize+10+g;
            if(!sparsity_map[g])
            {
                continue;
            }
            circuit.bin_gates.emplace_back(g, g, qw_off+co, -(1ll<<(e1+m))*c1 ,2 ); // -qw[co]*a[co]
            circuit.bin_gates.emplace_back(g, sig_off, qb_off+co, -(1ll<<(e2+m))*c2 ,0); //-(1ll<<(e2+m))*c2*qb[co]*sigma;
            circuit.bin_gates.emplace_back(g, sig_off,y_off ,1<<m ,0 );
            circuit.uni_gates.emplace_back(g, orgsize,0 ,-1 );   // term1 = H - 1 - D (round half up)
            circuit.uni_gates.emplace_back(g, sig_off,0 ,(1<<(m-1)) );

            circuit.bin_gates.emplace_back(g+block_len, g, qw_off+co, (1ll<<(e1+m))*c1 ,2 ); // qw[co]*a[co]
            circuit.bin_gates.emplace_back(g+block_len, sig_off, qb_off+co, (1ll<<(e2+m))*c2 ,0); //(1ll<<(e2+m))*c2*qb[co]*sigma;
            circuit.bin_gates.emplace_back(g+block_len, sig_off,y_off ,-(1<<m) ,0 );
            // term2 = H + D: no constant (round half up)
            circuit.uni_gates.emplace_back(g+block_len, sig_off,0 ,(1<<(m-1)) );

            circuit.bin_gates.emplace_back(2*block_len+len+i, g, g ,1,1 );
            cir=convert(val[layer_id-1][g]);
            SUM+=cir*cir;
        }
        if(!sparsity_map[i*channel_in])
        {
            continue;
        }
        ll P=convert(val[0][b_off]);
        circuit.bin_gates.emplace_back(2*block_len+i, block_len+i,block_len+len+i, 1,1);
        int d1_off=orgsize+10+block_len+len*3+i;
        circuit.uni_gates.emplace_back(2*block_len+i, d1_off, 0, -1); 
        circuit.uni_gates.emplace_back(2*block_len+len+i, orgsize, 0, 1); 
        circuit.uni_gates.emplace_back(2*block_len+len+i, b_off, 0, -1);  //b=sigma^2+1
        /*circuit.bin_gates.emplace_back(block_len+i, sig_off,sig_off, 1,0);//sigma^2
        circuit.uni_gates.emplace_back(block_len+i, sig_off, 0, 1);  //sigma
        circuit.uni_gates.emplace_back(block_len+i, orgsize, 0, 1); //+1
        circuit.uni_gates.emplace_back(block_len+i, b_off, 0, -1); //-B


        circuit.bin_gates.emplace_back(block_len+len+i, sig_off,sig_off, -1,0);//-sigma^2
        circuit.uni_gates.emplace_back(block_len+len+i, sig_off, 0, 1);  //sigma
        circuit.uni_gates.emplace_back(block_len+len+i, b_off, 0, 1); //+B

        circuit.uni_gates.emplace_back(block_len+len*2+i, sum_off, 0, -1);  //-SUM
        */
    }
    
    calcNormalLayer(circuit, layer_id);
    for (i64 i = 0; i < block_len; i++)
    {
        if(zk_malicious()){ if(val[layer_id][i].isNegative()) std::fprintf(stderr,"[malicious-prover] stripped assert (isNegative) layer=%lld i=%d\n",(long long)layer_id,(int)i); } else { assert(!val[layer_id][i].isNegative()); }  //only need to check the sparse items of these
        assert(!val[layer_id][block_len+i].isNegative());  
        if(i<block_len)
        {
            if(sparsity_map[i]==false)
                if(zk_malicious()){ if(!val[layer_id][i].isZero()) std::fprintf(stderr,"[malicious-prover] stripped assert (isZero) layer=%lld i=%d\n",(long long)layer_id,(int)i); } else { assert(val[layer_id][i].isZero()); }
            if(sparsity_map[i]==false)
                assert(val[layer_id][i+block_len].isZero());
        }
    }
    for (i64 i = 0; i < len; i++)
    {
        int b_off=orgsize+10+block_len+len+i;
        assert(val[layer_id][2*block_len+len+i].isZero());
        assert(val[layer_id][2*block_len+i].isZero());
    }

    layer_id++;
}

void neuralNetwork::ln_checker_layer3(layer &circuit, i64 &layer_id, int ln_id, int ey,int cy,int real_cn_in,bool* sparsity_map)
{
    i64 block_len = len* channel_in;
    const int n_real=len*real_cn_in;
    int output_size=2*n_real;   // d2 check, d2 limb split
    initLayer(circuit, output_size, layerType::LAYER_NORM_3);  //TODO: the output dim of the layer
    circuit.need_phase2=true;
    circuit.zero_start_id=0;
    int orgsize=ln_aux_start;  // use previous layer's org size

    for (i64 i = 0; i < len; i++)
    {
        for (i64 co = 0; co < real_cn_in; ++co)
        {
            int g=matIdx(i,co,channel_in);
            int p=matIdx(i, co, real_cn_in);
            int d2_off=orgsize+10+block_len+len*4+p;
            int c1=orgsize;
            circuit.uni_gates.emplace_back(p, d2_off, 0, -1);
            circuit.bin_gates.emplace_back(p, g, g+block_len,1,1);
            // d2 - lo - 2^64 * hi = 0 (2^64 as four gates of 2^62).
            const int d2lo_off=orgsize+10+block_len*2+len*4+p;
            const int d2hi_off=d2lo_off+block_len;
            circuit.uni_gates.emplace_back(n_real+p, d2_off, 0, 1);
            circuit.uni_gates.emplace_back(n_real+p, d2lo_off, 0, -1);
            for (int q4 = 0; q4 < 4; ++q4)
                circuit.uni_gates.emplace_back(n_real+p, d2hi_off, 0, -(1ll<<62));
        }
        
    }
    calcNormalLayer(circuit, layer_id);
    for(int g=0;g<output_size;g++)
    {
        assert(val[layer_id][g].isZero());   // assert will fail without UNDEF NDEBUG on cmake
    }
    layer_id++;
    q_offset=ln_aux_start+10;  // get the rounded result for next computation
} 



void neuralNetwork::gelu_checker_layer1(layer &circuit, i64 &layer_id, int real_cn_out, int ea,int ca,int eb,int cb,int ec,int cc,int ed,int cd,int ex,int cx,int ey,int cy)
{
    int m1=multi_max::max(0,-ec,-eb-ex,-ea-2*ex,ex-ey);
    int m2=multi_max::max(0,-ed,-ex);
    ll C1 = cx*(1ll<<(m1));
    ll C2 = (1ll<<(ea +2*ex+m1))*cx*ca*cx*cx;
    ll C3 = (1ll<<(eb+ex+m1))*cx*cb*cx;
    ll    C4 = cx*cc * (1ll<<(ec +m1));
    ll    C5 = (1ll<<(ey-ex+m1))*cy;
    
    ll    C6 = cd * (1ll<<(ed +m2));
    ll    C7 = cx * (1ll<<(ex +m2));

    i64 block_len = len* channel_out;
    int output_size=6*block_len;
    initLayer(circuit, output_size, layerType::GELU_1);  //TODO: the output dim of the layer
    circuit.need_phase2=true;
    circuit.zero_start_id=block_len*2;
    int orgsize=val[0].size() ;
    val[0].resize(orgsize +10 + block_len*3 + len*real_cn_out*3 );// Const; y; abs; t; d1; d2; d3
    for(int i=orgsize;i<val[0].size();i++)
        val[0][i]=0;
    gelu_aux_start=orgsize; 
    positive_check+=len*real_cn_out*3; //add positive check
    total_relu_in_size += 10+ len*real_cn_out*3 + block_len*3;
    const int gelu_call = ++g_gelu_call;
    const bool forge_abs = zk_hook_at("FORGE_ABS", gelu_call);
    const bool forge_88 = zk_hook_at("FORGE_GELU88", gelu_call);
    const bool forge_y = zk_env_int("FORGE_GELUY") == gelu_call;
    for (i64 g = 0; g < block_len; ++g)
    {
        if(g%channel_out>=real_cn_out)
            continue;
        ll qx=convert(val[0][g+q_offset]);
        
        int y_off=orgsize+10;
        int abs_off=orgsize+10+block_len;
        int t_off=orgsize+10+block_len*2;
        int d1_off=orgsize+10+block_len*3;  
        int d2_off=orgsize+10+block_len*3+ len*real_cn_out;
        int d3_off=orgsize+10+block_len*3+ len*real_cn_out*2;
        
        ll abs,t;
        if(qx<0)
            abs=-qx;
        else
            abs=qx;
        if (forge_abs && !g_hook_done[HK_ABS] && (qx == 1 || qx == -1)) {
            // Malicious prover: abs = -1 also satisfies abs^2 = q^2 and
            // d1 = abs + 1 >= 0; only the range check on abs rejects it.
            abs = -1;
            g_hook_done[HK_ABS] = true;
            fprintf(stderr, "[FORGE_ABS] GeLU call %d elem %lld: q = %lld, abs set to -1\n", gelu_call, (long long)g, (long long)qx);
        }
        val[0][abs_off+g]=abs;
        // Selector: t = 1 iff C7*abs <= C6. d2 = t*(C6 - C7*abs) +
        // (1-t)*(C7*abs - C6 - 1) >= 0 holds for exactly one t in {0, 1}.
        t = (C6>=C7*abs) ? 1 : 0;
        if (forge_88 && !g_hook_done[HK_GELU88] && C7*abs == C6 + 1) {
            // Malicious prover: at C7*abs = C6 + 1 (|q| = 88) take the
            // polynomial branch, which the old selector admitted (d2 = 0).
            t = 1;
            g_hook_done[HK_GELU88] = true;
            fprintf(stderr, "[FORGE_GELU88] GeLU call %d elem %lld: q = %lld, t set to 1\n", gelu_call, (long long)g, (long long)qx);
        }
        val[0][t_off+g]=t;
        int gp=g/channel_out* real_cn_out+g%channel_out;
        val[0][d1_off+gp]=abs+1;
        val[0][d2_off+gp]= t ? (C6-C7*abs) : (C7*abs-C6-1);
        assert(!val[0][d1_off+gp].isNegative());
        assert(!val[0][d2_off+gp].isNegative());
        // Round half up: with X = C1*q + C1*abs - C2*t*abs^3 + C3*t*abs^2 -
        // C4*t*abs and D = X - 2*C5*y, the gates give term1 = C5 - 1 - D and
        // term2 = C5 + D (sum 2*C5 - 1); d3 = term1*term2 >= 0 forces D in
        // [-C5, C5): y = floor((X + C5) / (2*C5)).
        const ll X = C1 * qx + C1 * abs - C2 *t*abs*abs*abs + C3 *t* abs*abs - C4 *t* abs;
        ll y=(ll)floor_div(X + C5, 2*C5);
        val[0][y_off+g]=(ll)y;
        ll term1=C5 - 1 - (X - 2*C5*y);
        ll term2=C5 + (X - 2*C5*y);
        assert(term1>=0);
        assert(term2>=0);
        val[0][d3_off+gp]= Fr(term1)*Fr(term2);
        if (forge_y && !g_hook_done[HK_GELUY]) {
            // Malicious prover: y* (not a small integer) with term1 * term2 = d
            // small, so d3 is in range; only the range check on y rejects it.
            // term1 = 2*C5*y + (C5 - 1 - X), term1 + term2 = 2*C5 - 1.
            Fr z; long long d;
            if (forge_product(fr_ll(C5 - 1 - X), fr_ll(2*C5), fr_ll(2*C5 - 1), z, d)) {
                val[0][y_off+g] = z;
                val[0][d3_off+gp] = Fr(d);
                g_hook_done[HK_GELUY] = true;
                fprintf(stderr, "[FORGE_GELUY] GeLU call %d elem %lld: y %lld -> field element %s, d3 = %lld\n",
                        gelu_call, (long long)g, (long long)y, z.getStr(16).c_str(), d);
            }
        }

        rc_mark("GeLU.d123"); prover::lasso_range_indices.push_back(d1_off+gp);
        prover::lasso_range_indices.push_back(d2_off+gp);
        prover::lasso_range_indices.push_back(d3_off+gp);
        // abs^2 = q^2 leaves abs = -q open, and d1 = abs+1 >= 0 still admits
        // abs = -1 when q = +-1, so abs itself must be non-negative.
        rc_mark("GeLU.abs"); prover::lasso_range_indices.push_back(abs_off+g);
        // y is otherwise bound only through the product inside d3.
        rc_mark("GeLU.y"); range_check_signed(y_off+g);
        //============================
    }
    val[0][orgsize]=1; pin_const_one(orgsize);
    for (i64 g = 0; g < block_len; ++g) 
    {
        if(g%channel_out>=real_cn_out)
            continue;
        int gp=g/channel_out* real_cn_out+g%channel_out;
        int abs_off=orgsize+10+block_len+g;
        
        int t_off=orgsize+10+block_len*2+g;

        int d1_off=orgsize+10+block_len*3+gp;  
        int d2_off=orgsize+10+block_len*3+ len*real_cn_out+gp;

        int c1=orgsize;

        int q_off=g+q_offset;

        int abs_mult_t_off=g;
        int q_square_off=g+block_len;
        int dt1_off=g+block_len*2;
        int dt2_off=g+block_len*3;
        int t2_off=g+block_len*4;
        int abs_check_off=g+block_len*5;
        circuit.bin_gates.emplace_back(abs_mult_t_off, abs_off, t_off, 1, 0);  // sc, layer
        
        circuit.bin_gates.emplace_back(q_square_off, q_off, q_off, 1, 0);  // sc, layer

        circuit.uni_gates.emplace_back(dt1_off,abs_off,0,1);  //g,u,lu,sc
        circuit.uni_gates.emplace_back(dt1_off,c1,0,1);  //g,u,lu,sc
        circuit.uni_gates.emplace_back(dt1_off,d1_off,0,-1);  //g,u,lu,sc

        circuit.uni_gates.emplace_back(dt2_off,c1,0,-(C6+1));   // d2 = (1-t)(C7*abs - C6 - 1) + t(C6 - C7*abs) 
        circuit.uni_gates.emplace_back(dt2_off,t_off,0,2ll*C6+1); 
        circuit.uni_gates.emplace_back(dt2_off,abs_off,0,C7); 
        circuit.bin_gates.emplace_back(dt2_off, abs_off, t_off, -2ll*C7, 0);
        circuit.uni_gates.emplace_back(dt2_off,d2_off,0,-1);  //g,u,lu,sc

        circuit.bin_gates.emplace_back(t2_off, t_off, t_off, 1, 0);  // sc, layer
        circuit.uni_gates.emplace_back(t2_off, t_off, 0,-1);  //g,u,lu,sc

        circuit.bin_gates.emplace_back(abs_check_off, q_off, q_off, 1, 0);  // sc, layer
        circuit.bin_gates.emplace_back(abs_check_off, abs_off, abs_off, -1, 0);  // sc, layer
    }
    calcNormalLayer(circuit, layer_id);
    

    for(int g=0;g<block_len;g++)
    {
        //TODO round for python, work wierd
        assert(!val[layer_id][g].isNegative());   // assert will fail without UNDEF NDEBUG on cmake
        assert(!val[layer_id][g+block_len].isNegative());
        if(g%channel_out>=real_cn_out)
        {
            assert(val[layer_id][g].isZero());   
            assert(val[layer_id][g+block_len].isZero());
        }
        assert(val[layer_id][g+block_len*2].isZero());
        assert(val[layer_id][g+block_len*3].isZero());
        assert(val[layer_id][g+block_len*4].isZero());
        assert(val[layer_id][g+block_len*5].isZero());
    }
    layer_id++;
} 

void neuralNetwork::gelu_checker_layer2(layer &circuit, i64 &layer_id, int real_cn_out,int ea,int ca,int eb,int cb,int ec,int cc,int ed,int cd,int ex,int cx,int ey,int cy)
{
    int m1=multi_max::max(0,-ec,-eb-ex,-ea-2*ex,ex-ey);
    int m2=multi_max::max(0,-ed,-ex);
    ll C1 = cx*(1ll<<(m1));
    ll C2 = (1ll<<(ea +2*ex+m1))*cx*ca*cx*cx;
    ll C3 = (1ll<<(eb+ex+m1))*cx*cb*cx;
    ll    C4 = cx*cc * (1ll<<(ec +m1));
    ll    C5 = (1ll<<(ey-ex+m1))*cy;
    
    ll    C6 = cd * (1ll<<(ed +m2));
    ll    C7 = cx * (1ll<<(ex +m2));
    i64 block_len = len* channel_out;
    int output_size=2*block_len;
    initLayer(circuit, output_size, layerType::GELU_2);  //TODO: the output dim of the layer
    circuit.need_phase2=true;
    int orgsize=gelu_aux_start;  // use previous layer's org size

    for (i64 g = 0; g < block_len; ++g) 
    {
        if(g%channel_out>=real_cn_out)
            continue;
        int y_off=orgsize+10+g;
        int abs_off=orgsize+10+block_len+g;
        
        int t_off=orgsize+10+block_len*2+g;
        int c1=orgsize;

        int q_off=g+q_offset;

        int term1_off=g;
        int term2_off=g+block_len;

        int abs_mult_t_off=g;
        int q_square_off=g+block_len;

        circuit.uni_gates.emplace_back(term1_off, c1, 0, C5-1);  // C5-1 (round half up)
        circuit.uni_gates.emplace_back(term1_off, y_off, 0, C5*2);  // 2*C5*y
        circuit.uni_gates.emplace_back(term1_off, abs_off, 0, -C1);  
        circuit.uni_gates.emplace_back(term1_off, q_off, 0, -C1);  
        circuit.uni_gates.emplace_back(term1_off, abs_mult_t_off, layer_id-1, C4);  
        circuit.bin_gates.emplace_back(term1_off, abs_mult_t_off,q_square_off,C2,1);
        circuit.bin_gates.emplace_back(term1_off, q_square_off, t_off,-C3,2);


        circuit.uni_gates.emplace_back(term2_off, c1, 0, C5);  // C5
        circuit.uni_gates.emplace_back(term2_off, y_off, 0, -C5*2);  // 2*C5*y
        circuit.uni_gates.emplace_back(term2_off, abs_off, 0, C1);  
        circuit.uni_gates.emplace_back(term2_off, q_off, 0, C1);  
        circuit.uni_gates.emplace_back(term2_off, abs_mult_t_off, layer_id-1, -C4);  
        circuit.bin_gates.emplace_back(term2_off, abs_mult_t_off,q_square_off,-C2,1);
        circuit.bin_gates.emplace_back(term2_off, q_square_off, t_off,C3,2);
    }
    calcNormalLayer(circuit, layer_id);
    for(int g=0;g<block_len;g++)
    {
        
        if(g%channel_out>=real_cn_out)
        {
            assert(val[layer_id][g].isZero());   
            assert(val[layer_id][g+block_len].isZero());
        }
        assert(!val[layer_id][g].isNegative());   // assert will fail without UNDEF NDEBUG on cmake
        assert(!val[layer_id][g+block_len].isNegative());
    }
    layer_id++;
} 


void neuralNetwork::gelu_checker_layer3(layer &circuit, i64 &layer_id,int real_cn_out, int ea,int ca,int eb,int cb,int ec,int cc,int ed,int cd,int ex,int cx,int ey,int cy)
{

    i64 block_len = len* channel_out;
    int output_size=len* real_cn_out;
    initLayer(circuit, output_size, layerType::GELU_3);  //TODO: the output dim of the layer
    circuit.need_phase2=true;
    circuit.zero_start_id=0;
    int orgsize=gelu_aux_start;  // use previous layer's org size

    for (i64 g = 0; g < block_len; ++g) 
    {
        if(g%channel_out>=real_cn_out)
            continue;
        int gp=g/channel_out* real_cn_out+g%channel_out;

        int d3_off=orgsize+10+block_len*3+2*real_cn_out*len+gp;
        int c1=orgsize;

        circuit.uni_gates.emplace_back(gp, d3_off, 0, -1);  
        circuit.bin_gates.emplace_back(gp, g, g+block_len,1,1);
    }
    calcNormalLayer(circuit, layer_id);
    for(int g=0;g<output_size;g++)
        assert(val[layer_id][g].isZero());   
    layer_id++;
    q_offset=gelu_aux_start+10;  
} 


// we place the computation of after fcon layer here
void neuralNetwork::roundLayer(layer &circuit, i64 &layer_id, float scale,bool* sparsity_map)
{
    const int round_call_idx = ++g_round_call_idx;
    const char* fq_env = zk_env("FORGE_ROUNDQ");
    const char* qr_env = zk_env("FORGE_QR");
    const bool forge_q_here  = fq_env && std::atoi(fq_env) == round_call_idx;
    const bool forge_qr_here = qr_env && std::atoi(qr_env) == round_call_idx;
    const long long forge_delta = zk_env("FORGE_ROUND_DELTA") ? std::atoll(zk_env("FORGE_ROUND_DELTA")) : 1000;
    const bool forge_qonly_here = zk_env_int("FORGE_QONLY") == round_call_idx;
    const bool forge_tie_here = zk_hook_at("FORGE_TIE", round_call_idx);
    const char* list_env = zk_env("FORGE_LIST");
    const bool forge_list_range = list_env && !strcmp(list_env, "range");
    i64 block_len = len* channel_out;
    int c,m;
    pair<int,int> pm=search(scale);
    m=pm.first;
    c=pm.second;
    float virtual_scale=c*pow(2,m);
    i64 size = block_len;
    initLayer(circuit, size, layerType::RELU);  //TODO: the output dim of the layer
    circuit.need_phase2=true;
    circuit.zero_start_id=0;
    int orgsize=val[0].size() ;
    val[0].resize(orgsize + 20 + block_len*2);// Const; Q; delta

    q_offset=orgsize + 20 ; g_last_q_off = orgsize + 20; g_last_q_len = block_len; g_round_calls = round_call_idx + 1;  //TODO set the input offset of the next matrix
    total_relu_in_size += 20+ block_len*2; //TODO: need to update here, for all aux vars added
    val[0][orgsize]=1; pin_const_one(orgsize);
    const char* fc_env = zk_env("FORGE_CONST");
    const bool forge_c_here = fc_env && std::atoi(fc_env) == round_call_idx;
    if (forge_c_here) {
        // Malicious prover: set this layer's constant cell to 16 instead of 1.
        // The gate then reads s = 16*(4^M - 2^M) - D^2 - D, which leaves room to move q.
        val[0][orgsize] = 16;
        fprintf(stderr, "[FORGE_CONST] roundLayer call %d: constant cell set to 16, q[0] moved by +1\n", round_call_idx);
    }
    int M=max(-m,0);
    // Half-open rounding: with A = p*c*2^(m+M+1), h = 2^M and B = q*2^(M+1),
    // term1 = A + h - B and term2 = B + h - A, the gate below sets
    //     s = term1 * (term2 - 1) = h^2 - h - (A - B)^2 - A + B
    // and s is range-checked. term1 + (term2 - 1) = 2h - 1 > 0, so s >= 0
    // forces term1 >= 0 and term2 >= 1, i.e. B in (A - h, A + h]: exactly one
    // q, q = floor((A + h) / 2^(M+1)). A tie no longer admits two values.
    const __int128 kA = (__int128)c << (m + M + 1);
    const __int128 h = (__int128)1 << M, h2 = h << 1;
    const Fr kAf = fr_ll(kA), hF = fr_ll(h), h2F = fr_ll(h2);
    const Fr oneF = val[0][orgsize];
    for(i64 g = 0; g < block_len; ++g)
    {
        int qq=g+orgsize+20;
        int s=qq+block_len;
        const Fr pF = val[layer_id-1][g];
        long long p = 0;
        const bool p_small = fr_is_small(pF, p);
        // A malicious prover whose matrix-product output is not an integer
        // (it forged an advice value below) sets q = 0 and s to the gate value.
        assert(p_small);
        const __int128 A = (__int128)p * kA;
        __int128 q = p_small ? floor_div(A + h, h2) : 0;
        const bool forge_elem = (forge_q_here || forge_qr_here) && g == 0;
        if (forge_q_here && g == 0) {
            fprintf(stderr, "[FORGE_ROUNDQ] roundLayer call %d elem 0: q %lld -> %lld (malicious prover)\n",
                    round_call_idx, (long long)q, (long long)(q + forge_delta));
            q += forge_delta;
        }
        if (forge_tie_here && !g_hook_done[HK_TIE] && p_small && (A + h) % h2 == 0) {
            // A tie: B = A + h and B - 2^(M+1) = A - h are both at distance h.
            // The malicious prover takes the lower one.
            g_hook_done[HK_TIE] = true;
            fprintf(stderr, "[FORGE_TIE] roundLayer call %d elem %lld: tie, q %lld -> %lld\n",
                    round_call_idx, (long long)g, (long long)q, (long long)(q - 1));
            q -= 1;
        }
        if (forge_c_here && g == 0) q += 1;
        val[0][qq] = fr_ll(q);
        // s as the gate evaluates it (equal to term1*(term2-1) when the constant is 1).
        auto gate_s = [&](const Fr &qF) {
            const Fr Af = pF * kAf, Bf = qF * h2F, D = Af - Bf;
            return oneF * (hF * hF - hF) - D * D - Af + Bf;
        };
        val[0][s] = gate_s(val[0][qq]);
        if (forge_qr_here && g == 0) {
            // term1 = base - B, term2 - 1 = K - term1 with K = 2^(M+1) - 1.
            // Pick a small d whose K^2 - 4d has a field square root x that is
            // not a small integer, set term1 = (K + x)/2, so term1*(term2-1) = d.
            Fr K = h2F - Fr(1);
            Fr base = pF * kAf + hF;
            Fr two = Fr(2), inv2; Fr::inv(inv2, two);
            Fr invK; Fr::inv(invK, h2F);
            bool found = false;
            for (long long d = 1; d < 100000 && !found; ++d) {
                Fr disc = K*K - Fr(4)*Fr(d), x;
                if (!Fr::squareRoot(x, disc)) continue;
                Fr At = (K + x) * inv2;
                Fr qf = (base - At) * invK;
                uint8_t buf[40] = {0};
                qf.getLittleEndian(buf, sizeof(buf));
                bool small = true;
                for (int bi = 16; bi < 40; ++bi) if (buf[bi]) small = false;
                if (small) continue;
                val[0][qq] = qf;
                val[0][s]  = Fr(d);
                found = true;
                fprintf(stderr, "[FORGE_QR] roundLayer call %d elem 0: honest q=%lld replaced by a "
                        "field element q*=%s; gate product term1*(term2-1) = %lld (in range)\n",
                        round_call_idx, (long long)q, qf.getStr(16).c_str(), d);
            }
            if (!found) fprintf(stderr, "[FORGE_QR] no suitable d found\n");
        }
        if (forge_qonly_here && g == 0) {
            // Malicious prover: move q but keep the honest s, so the range
            // checks on q and s both pass and only the gate q <-> s can reject.
            const long long qd = zk_env("FORGE_QDELTA") ? std::atoll(zk_env("FORGE_QDELTA")) : 1;
            val[0][qq] = fr_ll(q + qd);
            fprintf(stderr, "[FORGE_QONLY] roundLayer call %d elem 0: q %lld -> %lld, s kept honest\n",
                    round_call_idx, (long long)q, (long long)(q + qd));
        }
        if (forge_elem) fprintf(stderr, "[FORGE] range auxiliary s is %s\n",
                                val[0][s].isNegative() ? "NEGATIVE (out of range)" : "non-negative");
        if (!forge_elem) assert(!val[0][s].isNegative());

        // FORGE_LIST=range: the malicious prover leaves the forged element's s
        // out of its range-check list.
        if (!(forge_list_range && forge_elem)) {
            rc_mark("Round.s"); prover::lasso_range_indices.push_back(s);
        } else fprintf(stderr, "[FORGE_LIST] range: s of roundLayer call %d elem 0 left out of the prover's list\n",
                       round_call_idx);
         // q itself must be a small integer, otherwise a field element q* with
         // term1(q*) * (term2(q*) - 1) small passes the range check on s.
         rc_mark("Round.q"); range_check_signed(qq);
        //============================
    }
    const long long kA_ll = (long long)kA;
    for (i64 g = 0; g < block_len; ++g)
    {
        int p=g;
        int q=g+orgsize+20;
        int c1=orgsize;
        int s=q+block_len;
        if(sparsity_map)
        {
            if(!sparsity_map[g])
                continue;
        }
        circuit.bin_gates.emplace_back(g, p, p, -(1ll<<(2*m+2*M+2))*c*c , 1); //  -A^2
        circuit.bin_gates.emplace_back(g, p, q, (1ll<<(m+2*M+3))*c ,2);      //  +2AB
        circuit.bin_gates.emplace_back(g, q, q, -(1ll<<(2*M+2)) ,0);          //  -B^2
        circuit.uni_gates.emplace_back(g, c1, 0, (1ll<<(2*M)) - (1ll<<M));    //  +(h^2 - h), public input one
        circuit.uni_gates.emplace_back(g, p, (u8)(layer_id-1), -kA_ll);       //  -A
        circuit.uni_gates.emplace_back(g, q, 0, 1ll<<(M+1));                  //  +B
        circuit.uni_gates.emplace_back(g, s, 0, -1);
    }
    calcNormalLayer(circuit, layer_id);
    for(int i=0;i<block_len;i++)
    {
        if(zk_malicious()){ if(!val[layer_id][i].isZero()) std::fprintf(stderr,"[malicious-prover] stripped assert (isZero) layer=%lld i=%d\n",(long long)layer_id,i); } else { assert(val[layer_id][i].isZero()); }
    }
    layer_id++;
}


void neuralNetwork::multi_head_matrix_QK(layer &circuit, i64 &layer_id)
{
    const int HEAD=12;
    const int HSIZE=64;
    int output_size=HEAD*len*(len+1)/2;
    initLayer(circuit, output_size, layerType::MHA_QK);
    circuit.need_phase2 = true;
    for(int head=0;head<HEAD;head++)
    {
        int T=0;
        for(int i=0;i<len;i++)
        for(int j=0;j<=i;j++)
        {
            int targ_gate=head*len*(len+1)/2+T;
            for(int k=0;k<HSIZE;k++)
            {
                // (i, head*64+k)
                // (j, HEAD*HSIZE+head*64+k)
                int col_i=head*64+k;
                int col_j=HEAD*HSIZE+head*64+k;
                int idi=i*channel_out+col_i;
                int idj=j*channel_out+col_j;
                int gate_i=q_offset+idi;
                int gate_j=q_offset+idj;
                circuit.bin_gates.emplace_back(targ_gate, gate_i,gate_j, 1,0 );
            }
            ++T;
        }
    }
    calcNormalLayer(circuit, layer_id);
    layer_id++;
}

void neuralNetwork::compute_e_table()
{
    double St=pow(2,-9),Se=pow(2,-20);
    for(int i=0;i<655360;i++)
    {
        int t=round(exp(-St*i)/Se);
        table[i]=max(t,1);  //TODO: avoid sum_Ei=0, occasionally happens
    }

    // lasso-fork: mirror the static exp table into the field, padded to
    // the next power of two (655360 → 2^20 = 1048576).
    int log_N = 1;
    while ((1u << log_N) < 655360u) ++log_N;
    prover::exp_table_log_size = log_N;
    // Padding fix: pad with 1, the value the clamped table max(round(exp(-St*t)/Se), 1)
    // takes for every t >= 655360 (its last real entries are already 1). Zero
    // padding admitted the pairs (t, 0), which the real function never produces.
    prover::exp_table_padded.assign(1u << log_N, F_ONE);
    for (int i = 0; i < 655360; ++i) {
        prover::exp_table_padded[i] = F((long long)table[i]);
    }
    // Reset the per-inference (t, E) pair list; collected anew during
    // softmax_layer_1.
    prover::exp_lookup_pairs.clear();
}

static bool forge_call(const char* name, int call) {
    const char* e = zk_env(name);
    return e && std::atoi(e) == call;
}

void neuralNetwork::softmax_layer_1(layer &circuit, i64 &layer_id,float SQ,float SK,float Sv, float Sy)
{
    const int sm1_call = ++g_sm1_call;
    const int HEAD=12;
    const int HSIZE=64;
    int orgsize=val[0].size();
    // NB = number of (row, column) score entries over all heads. After the
    // original aux block (sumE,pmax,delta1,delta2,t,E,delta3,Y) we append NB
    // selector bits b: per row exactly one b_j = 1, and pmax - p_j = 0 there.
    // This pins pmax to a score of the row. Without it pmax is only bounded
    // below, and a large pmax drives every E to 0, after which sumE = 0 and the
    // division check accepts any attention output.
    const int NB=HEAD*len*(len+1)/2;
    const int aux_old=10+HEAD*2*len+4*NB+HEAD*len*HSIZE+len*channel_in;
    const int b_base=orgsize+aux_old;
    const int ND3=HEAD*len*HSIZE;   // one division residual per attention output
    g_sm_d3lo_base=b_base+NB;
    g_sm_d3hi_base=g_sm_d3lo_base+ND3;
    val[0].resize(orgsize+aux_old+NB+2*ND3);//sumE,pmax,delta1,delta2,t,E,delta3,Y,b,d3lo,d3hi
    for(int i=orgsize;i<val[0].size();i++)
        val[0][i].clear();
    val[0][orgsize]=1; pin_const_one(orgsize);
    softmax_aux_start=orgsize;
    positive_check+=2*HEAD*len*(len+1)/2+HEAD*len*HSIZE; //add positive check for delta1,delta2,delta3
    exp_check+=HEAD*len*(len+1)/2;  //exp check for (t,E) pair
    total_relu_in_size += aux_old+NB+2*ND3;
    const int old_output_size=3*NB+HEAD*len+HEAD*len*HSIZE;
    const int bool_base=old_output_size;          // b_j^2 - b_j = 0
    const int rowsum_base=old_output_size+NB;     // sum_j b_j - 1 = 0
    const int rowdot_base=rowsum_base+HEAD*len;   // sum_j b_j*(pmax - p_j) = 0
    int output_size=rowdot_base+HEAD*len;
    initLayer(circuit, output_size, layerType::SOFTMAX_1);
    circuit.need_phase2 = true;
    circuit.zero_start_id=2*HEAD*len*(len+1)/2+HEAD*len*HSIZE;
    int e1,c1;
    const float St=pow(2,-9);
    const float Se=pow(2,-16);
    pair<int,int> pm=search(SQ*SK/St);
    e1=pm.first;
    c1=pm.second;
    int eprime=max(-e1-1,0);
    for(int head=0;head<HEAD;head++)
    {
        for(int i=1;i<=len;i++)
        {
            int sum_E_offset=orgsize+10+head*len+i-1;
            int pmax_offset=orgsize+10+HEAD*len+head*len+i-1;
            val[0][sum_E_offset]=0;
            //for(int j=0;j<i;j++)
            //{
            //    int offset=head*len*(len+1)/2+T;
            //    val[0][sum_E_offset]+=val[layer_id-1][offset];
            //}
            // pmax is the row maximum (the original code started from 0, which
            // is not a score of the row when every score is negative).
            ll mx=0; int kmax=-1;
            for(int j=0;j<i;j++)
            {
                int offset=head*len*(len+1)/2+i*(i-1)/2+j;
                ll S=convert(val[layer_id-1][offset]);
                if(kmax<0 || S>mx) { mx=S; kmax=j; }
            }
            if (zk_hook_at("FORGE_PMAX1", sm1_call) && !g_hook_done[HK_PMAX1]) {
                // Malicious prover: pin pmax to a score one below the row
                // maximum. Then pmax - p_j = -1 at the maximum, which rounds
                // to t = 0; only the range check on pmax - p_j rejects it.
                for (int j = 0; j < i; ++j) {
                    ll S = convert(val[layer_id-1][head*len*(len+1)/2+i*(i-1)/2+j]);
                    if (S == mx - 1) {
                        fprintf(stderr, "[FORGE_PMAX1] head %d row %d: pmax %lld -> %lld (score %d)\n",
                                head, i, (long long)mx, (long long)(mx - 1), j);
                        mx -= 1; kmax = j; g_hook_done[HK_PMAX1] = true;
                        break;
                    }
                }
            }
            val[0][b_base+head*len*(len+1)/2+i*(i-1)/2+kmax]=1;
            if (forge_call("FORGE_PMAX", sm1_call) && head == 0 && i == len) {
                // Malicious prover: raise pmax above the row maximum. Every t
                // and E below is recomputed from it, so only the pin rejects it.
                fprintf(stderr, "[FORGE_PMAX] head 0 row %d: pmax %lld -> %lld\n", i, (long long)mx, (long long)(mx + 1));
                mx += 1;
            }
            val[0][pmax_offset]=Fr(mx);
            for(int j=0;j<i;j++) // i is length, j is id
            {
                int offset=head*len*(len+1)/2+i*(i-1)/2+j; //global offset
                int dt1_off=orgsize+10+HEAD*2*len+offset;
                int dt2_off=orgsize+10+HEAD*2*len+HEAD*len*(len+1)/2+offset;
                //int dt3_off=orgsize+10+HEAD*2*len+2*HEAD*len*(len+1)/2+offset;
                int t_off=orgsize+10+HEAD*2*len+2*HEAD*len*(len+1)/2+offset;
                int E_off=orgsize+10+HEAD*2*len+3*HEAD*len*(len+1)/2+offset;
                val[0][dt1_off]=val[0][pmax_offset]-val[layer_id-1][offset]; //pmax-pj
                ll pj_=convert(val[0][dt1_off]);
                
                // Round half up: A = c1*2^(e1+e'+1)*(pmax-p_j), H = 2^e',
                // D = A - 2H*t. The gates give term1 = H + D and term2 =
                // H - D - 1 (sum 2H - 1); dt2 = term1*term2 >= 0 forces D in
                // [-H, H): t = floor((A + H) / (2H)).
                const ll smA = (ll)c1*(1ll<<(e1+eprime+1))*pj_;
                const ll smH = 1ll<<eprime;
                ll tj=(ll)floor_div(smA + smH, 2*smH);
                assert(tj>=0 && tj<655360);  //TODO change to 65536
                // A malicious prover (forged value upstream) stays inside the
                // table; its t is then rejected by the rounding check on dt2.
                if (tj < 0) tj = 0;
                if (tj >= 655360) tj = 655359;
                val[0][t_off]=tj;
                val[0][E_off]=table[tj];
                val[0][dt2_off]=fr_ll(smH + smA - 2*smH*tj)*fr_ll(smH - smA + 2*smH*tj - 1);
                val[0][sum_E_offset]+=table[tj];
                // FORGE_ROUND: force ONE wrong Softmax rounding (tj -> tj+1).
                // dt2 becomes NEGATIVE (wrong rounding); now_off=term1*term2-dt2
                // stays 0 (GKR satisfied) because dt2 is set to the consistent
                // product and the circuit recomputes term1,term2 from the forged
                // t_off. E=table[tj+1] keeps the exp-lookup consistent. Only the
                // range-check's non-negativity can catch this.
                if (zk_env("FORGE_ROUND") && !_forge_round_done && tj+1 < 655360) {
                    ll tjb = tj + 1;
                    val[0][t_off]   = tjb;
                    val[0][E_off]   = table[tjb];
                    val[0][dt2_off] = fr_ll(smH + smA - 2*smH*tjb)*fr_ll(smH - smA + 2*smH*tjb - 1);
                    if (zk_env("FORGE_ROUND2")) val[0][dt2_off] = Fr(1); // FAKE positive dt2 -> tests now_off/GKR
                    val[0][sum_E_offset] += (table[tjb] - table[tj]);
                    _forge_round_done = true;
                    std::cout << "[FORGE_ROUND] tj " << tj << " -> " << tjb
                              << "  dt2_off=" << dt2_off
                              << "  dt2=" << convert(val[0][dt2_off]) << std::endl;
                }
                
                if (zk_env("FORGE_EXP") && !_forge_round_done) {
                    val[0][E_off] = val[0][E_off] + Fr(1);
                    val[0][sum_E_offset] += Fr(1);
                    _forge_round_done = true;
                    fprintf(stderr, "[FORGE_EXP] softmax E at t=%lld set to table[t]+1 (sum kept consistent)\n",
                            (long long)convert(val[0][t_off]));
                }
                rc_mark("Softmax.dt2"); prover::lasso_range_indices.push_back(dt2_off);
                // pmax - p_j >= 0 for every j: with the pin (some b_j = 1 where
                // pmax = p_j) this makes pmax the row maximum exactly.
                rc_mark("Softmax.dt1"); prover::lasso_range_indices.push_back(dt1_off);
                //============================

                // lasso-fork: record the (t, E) pair so that the c=1
                // unstructured Lasso (lasso_unstructured::run_exp_lookup) can
                // verify E = table[t] for every Softmax exponent lookup.
                prover::exp_lookup_pairs.push_back({(u32)t_off, (u32)E_off});

                ++T;
            }
        }
    }
    for(int head=0;head<HEAD;head++)
    {
        for(int i=0;i<len;i++)
        {
            for(int j=0;j<HSIZE;j++)
            {
                int out_ij=head*len*HSIZE+i*HSIZE+j;
                for(int k=0;k<=i;k++)
                {
                    int Vkj_offset=q_offset+channel_out*k+2*HEAD*HSIZE+head*HSIZE+j; //Vkj, offset   
                    int E_off=orgsize+10+HEAD*2*len+3*HEAD*len*(len+1)/2+head*len*(len+1)/2+(i*(i+1))/2+k;
                    circuit.bin_gates.emplace_back(out_ij, Vkj_offset,E_off,1,0);
                }
            }
        }
        
        for(int i=1;i<=len;i++)
        {
            int pmax_offset=orgsize+10+HEAD*len+head*len+i-1;
            int sum_E_offset=orgsize+10+head*len+i-1;
            for(int j=0;j<i;j++)
            {
                int offset=head*len*(len+1)/2+(i*(i-1))/2+j; //global offset
                int dt1_off=orgsize+10+HEAD*2*len+offset;
                int check_seg1_offset=2*HEAD*len*(len+1)/2+HEAD*len*HSIZE+offset;
                circuit.uni_gates.emplace_back(check_seg1_offset, dt1_off,0,-1); //-(pm-pi)
                circuit.uni_gates.emplace_back(check_seg1_offset, offset,layer_id-1,-1); //-pi
                circuit.uni_gates.emplace_back(check_seg1_offset, pmax_offset,0,1); //+pmax
                int term1_offset=HEAD*len*HSIZE+offset;
                int term2_offset=HEAD*len*(len+1)/2+HEAD*len*HSIZE+offset;
                int t_off=orgsize+10+HEAD*2*len+2*HEAD*len*(len+1)/2+offset;
                circuit.uni_gates.emplace_back(term1_offset, dt1_off,0,c1*(1<<(e1+1+eprime))); //c1*2^(e1+1+e')
                circuit.uni_gates.emplace_back(term1_offset, orgsize,0,1<<eprime); //+2^e'
                circuit.uni_gates.emplace_back(term1_offset, t_off,0,-(1<<(eprime+1))); //-2^(e'+1)*ti

                circuit.uni_gates.emplace_back(term2_offset, dt1_off,0,-c1*(1<<(e1+1+eprime))); //c1*2^(e1+1+e')
                circuit.uni_gates.emplace_back(term2_offset, orgsize,0,(1<<eprime)-1); //+2^e' - 1 (round half up)
                circuit.uni_gates.emplace_back(term2_offset, t_off,0,(1<<(eprime+1))); //-2^(e'+1)*ti
            }
            int sum_e_check=3*HEAD*len*(len+1)/2+HEAD*len*HSIZE+head*len+i-1;
            circuit.uni_gates.emplace_back(sum_e_check, sum_E_offset,0,-1); //-2^(e'+1)*ti
            for(int j=0;j<i;j++) // i is length, j is id
            {
                int offset=head*len*(len+1)/2+(i*(i-1))/2+j; //global offset
                int E_off=orgsize+10+HEAD*2*len+3*HEAD*len*(len+1)/2+offset;
                circuit.uni_gates.emplace_back(sum_e_check, E_off,0,1);
            }
            // pmax pin: b boolean, one b per row, and b_j*(pmax - p_j) sums to 0.
            int rowsum_out=rowsum_base+head*len+i-1;
            int rowdot_out=rowdot_base+head*len+i-1;
            circuit.uni_gates.emplace_back(rowsum_out, orgsize,0,-1);
            for(int j=0;j<i;j++)
            {
                int offset=head*len*(len+1)/2+(i*(i-1))/2+j;
                int b_off=b_base+offset;
                int dt1_off=orgsize+10+HEAD*2*len+offset;
                circuit.bin_gates.emplace_back(bool_base+offset, b_off, b_off, 1, 0);
                circuit.uni_gates.emplace_back(bool_base+offset, b_off, 0, -1);
                circuit.uni_gates.emplace_back(rowsum_out, b_off, 0, 1);
                circuit.bin_gates.emplace_back(rowdot_out, b_off, dt1_off, 1, 0);
            }
        }
    }
    
    calcNormalLayer(circuit, layer_id);
    for(int i=circuit.zero_start_id;i<val[layer_id].size();i++)
    {
        if(zk_malicious()){ if(!val[layer_id][i].isZero()) std::fprintf(stderr,"[malicious-prover] stripped assert (isZero) layer=%lld i=%d\n",(long long)layer_id,i); } else { assert(val[layer_id][i].isZero()); }
    }
    for(int i=HEAD*len*HSIZE;i<circuit.zero_start_id;i++)
    {
        if(zk_malicious()){ if(val[layer_id][i].isNegative()) std::fprintf(stderr,"[malicious-prover] stripped assert (isNegative) layer=%lld i=%d\n",(long long)layer_id,i); } else { assert(!val[layer_id][i].isNegative()); }
    }
    layer_id++;
}

void neuralNetwork::softmax_layer_2(layer &circuit, i64 &layer_id,float SQ,float SK,float Sv, float Sy)
{
    const int sm2_call = ++g_sm2_call;
    const int HEAD=12;
    const int HSIZE=64;
    int orgsize=softmax_aux_start;
    
    int output_size=2*HEAD*len*HSIZE+HEAD*len*(len+1)/2; //delta3_term1, delta3_term2, delta2_check 
    initLayer(circuit, output_size, layerType::SOFTMAX_2);
    circuit.need_phase2 = true;
    circuit.zero_start_id=2*HEAD*len*HSIZE;
    int e1,c1;
    pair<int,int> pm=search(Sv/Sy);
    e1=pm.first;
    c1=pm.second;
    int eprime=max(-e1,1);
    ll f=0,f2=0;
    for(int head=0;head<HEAD;head++)
    {
        for(int i=0;i<len;i++)
        {
            int sum_E_offset=orgsize+10+head*len+i;
            ll sumE=convert(val[0][sum_E_offset]);
            assert(sumE!=0);
            for(int j=0;j<HSIZE;j++)
            {
                int out_ij=head*len*HSIZE+i*HSIZE+j; //on layer_id-1
                int term1_off=out_ij;
                int term2_off=out_ij+HEAD*len*HSIZE;
                int s_ij=orgsize+10+HEAD*2*len+4*HEAD*len*(len+1)/2+HEAD*len*HSIZE+i*channel_in+head*HSIZE+j;
                int d3_off=orgsize+10+HEAD*2*len+4*HEAD*len*(len+1)/2+head*len*HSIZE+i*HSIZE+j;
                ll Qij=convert(val[layer_id-1][out_ij]);
                // Round half up: H = sumE*2^(e'-1), A = Q*c1*2^(e'+e1),
                // D = A - 2H*S. The gates give term1 = H + D and term2 =
                // H - D - 1 (sum 2H - 1); d3 = term1*term2 >= 0 forces D in
                // [-H, H): S = floor((A + H) / (2H)).
                const ll sH = sumE*(1ll<<(eprime-1));
                const ll sA = Qij*c1*(1ll<<(eprime+e1));
                ll S=(ll)floor_div(sA + sH, 2*sH);
                val[0][s_ij]=S;
                ll d1=sH + sA - 2*sH*S;
                ll d2=sH - sA + 2*sH*S - 1;
                if (forge_call("FORGE_SDIV", sm2_call) && head == 0 && i == len - 1 && j == 0) {
                    // Malicious prover: shift one attention output by 1 and keep
                    // d3 = term1*term2 consistent, so only the range check on d3
                    // can reject it.
                    fprintf(stderr, "[FORGE_SDIV] softmax output S[0][%d][0]: %lld -> %lld\n", i, (long long)S, (long long)(S + 1));
                    S += 1;
                    val[0][s_ij] = S;
                    d1 = sH + sA - 2*sH*S;
                    d2 = sH - sA + 2*sH*S - 1;
                } else if (!zk_malicious()) {
                    assert(d1 >= 0 && d2 >= 0);
                }
                val[0][d3_off]=Fr(d1)*Fr(d2);
                if (forge_call("FORGE_SONLY", sm2_call) && head == 0 && i == len - 1 && j == 0) {
                    // Malicious prover: shift S after d3 was computed from the
                    // honest S, so only the gate S <-> d3 can reject.
                    val[0][s_ij] = S + 1;
                    fprintf(stderr, "[FORGE_SONLY] softmax output S[0][%d][0]: %lld -> %lld, d3 kept honest\n", i, (long long)S, (long long)(S + 1));
                }
                // d3 = term1*term2 with term1+term2 = sumE*2^eprime - 1 > 0. Range
                // checking d3 and S makes S the rounded quotient; without these
                // two checks S is unconstrained.
                {
                    const int t3 = head*len*HSIZE+i*HSIZE+j;
                    unsigned __int128 prod = (d1 >= 0 && d2 >= 0)
                        ? (unsigned __int128)(unsigned long long)d1 * (unsigned long long)d2 : 0;
                    val[0][g_sm_d3lo_base+t3] = fr_from_u64_nn((unsigned long long)prod);
                    val[0][g_sm_d3hi_base+t3] = fr_from_u64_nn((unsigned long long)(prod >> 64));
                    rc_mark("Softmax.d3lo"); prover::lasso_range_indices.push_back(g_sm_d3lo_base+t3);
                    rc_mark("Softmax.d3hi"); prover::lasso_range_indices.push_back(g_sm_d3hi_base+t3);
                    if (forge_call("FORGE_SPROD", sm2_call) && head == 0 && i == len - 1 && j == 0
                        && !g_hook_done[HK_SPROD]) {
                        // Malicious prover: S* (not a small integer) with
                        // term1 * term2 = d small, so d3 and its limbs are in range.
                        // term2 = 2H*S + (H - 1 - A), term1 + term2 = 2H - 1.
                        Fr z; long long d;
                        if (forge_product(fr_ll(sH - 1 - sA), fr_ll(2*sH), fr_ll(2*sH - 1), z, d)) {
                            val[0][s_ij] = z;
                            val[0][d3_off] = Fr(d);
                            val[0][g_sm_d3lo_base+t3] = Fr(d);
                            val[0][g_sm_d3hi_base+t3] = Fr(0);
                            g_hook_done[HK_SPROD] = true;
                            fprintf(stderr, "[FORGE_SPROD] softmax output S[0][%d][0]: %lld -> field element %s, "
                                    "d3 = %lld\n", i, (long long)S, z.getStr(16).c_str(), d);
                        }
                    }
                }
                rc_mark("Softmax.S"); range_check_signed(s_ij);
                f2=min(f2,S);
                circuit.uni_gates.emplace_back(term1_off, out_ij,layer_id-1,c1*(1ll<<(e1+eprime)));
                circuit.uni_gates.emplace_back(term1_off, sum_E_offset,0,1ll<<(eprime-1));

                circuit.bin_gates.emplace_back(term1_off, s_ij, sum_E_offset,-(1<<eprime),0);
                circuit.uni_gates.emplace_back(term2_off, out_ij,layer_id-1,-c1*(1ll<<(e1+eprime)));
                circuit.uni_gates.emplace_back(term2_off, sum_E_offset,0,1ll<<(eprime-1));
                circuit.bin_gates.emplace_back(term2_off, s_ij, sum_E_offset,(1<<eprime),0);
                circuit.uni_gates.emplace_back(term2_off, orgsize,0,-1); // -1 (round half up)
            }
        }
    }
    for(int head=0;head<HEAD;head++)
    {        
        for(int i=1;i<=len;i++)
        {
            for(int j=0;j<i;j++)
            {
                int offset=head*len*(len+1)/2+i*(i-1)/2+j; //global offset
                int dt2_off=orgsize+10+HEAD*2*len+HEAD*len*(len+1)/2+offset;
                int term1_offset=HEAD*len*HSIZE+offset;
                int term2_offset=HEAD*len*(len+1)/2+HEAD*len*HSIZE+offset;
                int now_off=2*HEAD*len*HSIZE+offset;
                circuit.bin_gates.emplace_back(now_off, term1_offset, term2_offset,1,1);
                circuit.uni_gates.emplace_back(now_off,dt2_off,0,-1);
            }
        }
    }
    
    
    calcNormalLayer(circuit, layer_id);
    for(int i=circuit.zero_start_id;i<val[layer_id].size();i++)
    {
        if(zk_malicious()){ if(!val[layer_id][i].isZero()) std::fprintf(stderr,"[malicious-prover] stripped assert (isZero) layer=%lld i=%d\n",(long long)layer_id,i); } else { assert(val[layer_id][i].isZero()); }
    }
    for(int i=0;i<circuit.zero_start_id;i++)
    {
        if(zk_malicious()){ if(val[layer_id][i].isNegative()) std::fprintf(stderr,"[malicious-prover] stripped assert (isNegative) layer=%lld i=%d\n",(long long)layer_id,i); } else { assert(!val[layer_id][i].isNegative()); }
    }
    layer_id++;
    
}
void neuralNetwork::softmax_layer_3(layer &circuit, i64 &layer_id,float SQ,float SK,float Sv, float Sy)
{
    const int HEAD=12;
    const int HSIZE=64;
    int orgsize=softmax_aux_start;
    
    int output_size=2*HEAD*len*HSIZE; //delta3_check, delta3 limb split
    initLayer(circuit, output_size, layerType::SOFTMAX_3);
    circuit.need_phase2 = true;
    circuit.zero_start_id=0;
    for(int head=0;head<HEAD;head++)
    {
        for(int i=0;i<len;i++)
        {
            int sum_E_offset=orgsize+10+head*len+i;
            ll sumE=convert(val[0][sum_E_offset]);
            assert(sumE!=0);
            for(int j=0;j<HSIZE;j++)
            {
                int now=head*len*HSIZE+i*HSIZE+j; //on layer_id-1
                int term1_off=now;
                int term2_off=now+HEAD*len*HSIZE;
                int d3_off=orgsize+10+HEAD*2*len+4*HEAD*len*(len+1)/2+head*len*HSIZE+i*HSIZE+j;
                
                
                circuit.bin_gates.emplace_back(now,term1_off, term2_off, 1,1);
                circuit.uni_gates.emplace_back(now,d3_off ,0,-1);
                // d3 - lo - 2^64 * hi = 0 (2^64 as four gates of 2^62).
                const int split=HEAD*len*HSIZE+now;
                circuit.uni_gates.emplace_back(split,d3_off,0,1);
                circuit.uni_gates.emplace_back(split,g_sm_d3lo_base+now,0,-1);
                for (int q4 = 0; q4 < 4; ++q4)
                    circuit.uni_gates.emplace_back(split,g_sm_d3hi_base+now,0,-(1ll<<62));
            }
        }
    }

    calcNormalLayer(circuit, layer_id);
    for(int i=circuit.zero_start_id;i<val[layer_id].size();i++)
    {
        if(zk_malicious()){ if(!val[layer_id][i].isZero()) std::fprintf(stderr,"[malicious-prover] stripped assert (isZero) layer=%lld i=%d\n",(long long)layer_id,i); } else { assert(val[layer_id][i].isZero()); }
    }
    layer_id++;
    q_offset=orgsize+10+HEAD*2*len+4*HEAD*len*(len+1)/2+HEAD*len*HSIZE; 
}

void neuralNetwork::fullyConnLayer(layer &circuit, i64 &layer_id, i64 first_fc_id,  int x_offset, int x_layer) 
{
    i64 size = channel_out*len;
    initLayer(circuit, size, layerType::FCONN);
    circuit.need_phase2 = true;
    val[layer_id].resize(circuit.size);
    if (g_dry) {
        // Verifier setup: the product output is witness data, not needed.
        for (auto &x : val[layer_id]) x.clear();
        layer_id++;
        return;
    }
    for (i64 i = 0; i < len; i++)
    {
        for (i64 co = 0; co < channel_out; ++co) 
        {
            i64 g = matIdx(i, co, channel_out);
            val[layer_id][g]=0;
            //circuit.uni_gates.emplace_back(g, first_bias_id + co, 0, 1);  // our protocol doesn't support adding bias for simplicity
            for (i64 ci = 0; ci < channel_in; ++ci) 
            {
                i64 u = x_offset+matIdx(i, ci, channel_in);
                i64 v = first_fc_id + matIdx(co, ci, channel_in);  // the matrix is distributed as (i,ci)*(co,ci)
                val[layer_id][g]+=val[x_layer][u]*val[0][v];
            }
        }
    }
    layer_id++;
}


void neuralNetwork::refreshFCParam(const fconKernel &fc) {
    channel_in = fc.channel_in;
    channel_out = fc.channel_out;
}

i64 neuralNetwork::getFFTLen() const {
    return 1L << getFFTBitLen();
}

i8 neuralNetwork::getFFTBitLen() const {
    return 0;
}









void neuralNetwork::calcSizeAfterPool(const poolKernel &p) {
}

void neuralNetwork::calcInputLayer(layer &circuit) 
{
    val[0].resize(circuit.size);

    assert(val[0].size() == total_in_size);
    auto val_0 = val[0].begin();

    double num = 0, mx = -10000, mn = 10000;
    vector<double> input_dat;
    int hidden=768;
    // Statement input X: the real rows only (g_real_rows, set in initParam);
    // padding rows are 0 and not public. No gate reads them (the first
    // LayerNorm has gates on real rows only).
    assert(g_real_rows > 0 && g_real_rows <= len);
    for (i64 i=0;i<g_real_rows;i++)
    {
        for(i64 j=0;j<hidden;j++)
        {
            in >> num; 
            input_dat.push_back(num);
            mx = max(mx, num);
            mn = min(mn, num);
        }
    }
    pair<int,int> pm=search(0.01);  
    input_e=pm.first;
    input_c=pm.second;
    
    double sc=input_c*pow(2,input_e);
    int k=0;
    for (i64 i=g_real_rows;i<len;i++)
        for(i64 j=0;j<1024;j++)
            val[0][i*1024+j] = 0;
    for (i64 i=0;i<g_real_rows;i++)
    {
        for(i64 j=0;j<hidden;j++)
        {
            ll s=input_dat[k++]/sc;
            if (i == 0 && j == 0 && zk_env("FORGE_STATEMENT")) {
                // Malicious prover: proves the computation on X' (X[0] + 1).
                s += 1;
                fprintf(stderr, "[FORGE_STATEMENT] the prover's input X[0] is the public X[0] + 1\n");
            }
            val[0][i*1024+j] = F(s);
            prover::public_idx.push_back((u32)(i*1024+j));   // public input
            prover::public_val.push_back(F(s));
        }
        for(i64 j=hidden;j<1024;j++)
            val[0][i*1024+j] =0;
    }
    if (std::getenv("FORGE_XBOUND")) {
        // Harness: a statement whose X has a value just outside the signed
        // 64-bit bound the analysis assumes for the LayerNorm input. Applied
        // in both passes (getenv, not zk_env), so the verifier's statement and
        // the prover's val0 hold the same X'. Row 0 is shifted by the constant
        // c = 2^63 - max(row 0): its maximum becomes 2^63 (outside the bound),
        // every other entry stays below 2^63. LayerNorm reads a row only
        // through a = n x - sum, which a constant shift leaves unchanged, so
        // the honest witness on X' equals the witness on X from the first
        // LayerNorm output on and satisfies every gate and range check. Only
        // the verifier's X bound check can reject. (calcInputLayer parses X
        // into a 64-bit integer, so a CSV cannot produce such a value.)
        __int128 mx = convert(val[0][0]);
        for (i64 j = 1; j < hidden; ++j) { const __int128 v = convert(val[0][j]); if (v > mx) mx = v; }
        const __int128 c = ((__int128)1 << 63) - mx;
        int outside = 0;
        for (i64 j = 0; j < hidden; ++j) {
            const __int128 v = convert(val[0][j]) + c;
            if (v >= ((__int128)1 << 63)) ++outside;
            val[0][j] = fr_ll(v);
            prover::public_val[j] = val[0][j];
        }
        fprintf(stderr, "[FORGE_XBOUND] %s: statement X row 0 shifted by c = 2^63 - max(row 0) = %lld; "
                "%d value(s) of X now equal 2^63 = %s, outside [-2^63, 2^63)\n",
                g_dry ? "setup (verifier statement)" : "prover", (long long)c, outside,
                fr_ll((__int128)1 << 63).getStr(10).c_str());
    }

    val_0=val[0].begin()+len*1024;
    for (; val_0 < val[0].begin() + circuit.size; ++val_0) 
        val_0 -> clear();
}



void neuralNetwork::readBias(i64 first_bias_id) {
    auto val_0 = val[0].begin() + first_bias_id;

    double num, mx = -10000, mn = 10000;
    vector<double> input_dat;
    for (i64 co = 0; co < channel_out; ++co) 
    {
        in >> num;
        input_dat.push_back(num);
        mx = max(mx, num);
        mn = min(mn, num);
    }

    for (double i : input_dat)  
        *val_0++ = F((i64) (i * exp2(w_bit + x_bit)));

}

void neuralNetwork::readFconWeight(i64 first_fc_id,int real_r,int real_c,int id) 
{
    double num, mx = -10000, mn = 10000;
    auto val_0 = val[0].begin() + first_fc_id;
    mat_values[id]=new int[4096*1024];
    for (i64 co = 0; co < channel_out; ++co)
        for (i64 ci = 0; ci < channel_in; ++ci) 
        {
            if(co<real_c && ci<real_r)
            {
                mat_values[id][co*channel_in+ci]=rand()%1024;
                val_0[co*channel_in+ci]=mat_values[id][co*channel_in+ci];
            }
            else
            {
                mat_values[id][co*channel_in+ci]=0;
                val_0[co*channel_in+ci]=0;
            }
        }
}

void neuralNetwork::prepareDecmpBit(i64 layer_id, i64 idx, i64 dcmp_id, i64 bit_shift) {
    auto data = abs(val[layer_id].at(idx).getInt64());
    val[0].at(dcmp_id) = (data >> bit_shift) & 1;
}

void neuralNetwork::prepareFieldBit(const F &data, i64 dcmp_id, i64 bit_shift) {
    auto tmp = abs(data.getInt64());
    val[0].at(dcmp_id) = (tmp >> bit_shift) & 1;
}

void neuralNetwork::prepareSignBit(i64 layer_id, i64 idx, i64 dcmp_id) {
    val[0].at(dcmp_id) = val[layer_id].at(idx).isNegative() ? F_ONE : F_ZERO;
}

void neuralNetwork::prepareMax(i64 layer_id, i64 idx, i64 max_id) {
    auto data = val[layer_id].at(idx).isNegative() ? F_ZERO : val[layer_id].at(idx);
    if (data > val[0].at(max_id)) val[0].at(max_id) = data;
}

void neuralNetwork::calcNormalLayer(const layer &circuit, i64 layer_id,bool output) 
{
    val[layer_id].resize(circuit.size);
    for (auto &x: val[layer_id]) 
        x.clear();
    for (auto &gate: circuit.uni_gates) 
    {
        val[layer_id].at(gate.g) = val[layer_id].at(gate.g) + val[gate.lu].at(gate.u) * gate.sc;
    }

    for (auto &gate: circuit.bin_gates) 
    {
        u8 bin_lu = gate.getLayerIdU(layer_id), bin_lv = gate.getLayerIdV(layer_id);
        
        val[layer_id].at(gate.g) = val[layer_id].at(gate.g) + val[bin_lu].at(gate.u) * val[bin_lv][gate.v] * gate.sc;
    }
}

void neuralNetwork::checkNormalLayer(const layer &circuit, i64 layer_id,vector<vector<F> > & val) 
{
    vector<F> valp;

    valp.resize(val[layer_id].size());
    
    for (auto &x: valp) 
        x.clear();
    for (auto &gate: circuit.uni_gates) 
    {
        assert(gate.g>=0 && gate.g<valp.size());
        assert(gate.u>=0 && gate.u<val[gate.lu].size());
        valp.at(gate.g) += val[gate.lu].at(gate.u) * gate.sc;
    }
    for (auto &gate: circuit.bin_gates) 
    {
        u8 bin_lu = gate.getLayerIdU(layer_id), bin_lv = gate.getLayerIdV(layer_id);
        assert(gate.g>=0 && gate.g<valp.size());
        valp.at(gate.g)+=  val[bin_lu].at(gate.u) * val[bin_lv][gate.v] * gate.sc;
    }
    long long fixed = 0;
    for(int i=0;i<circuit.size;i++) {
        if (valp[i] == val[layer_id][i]) continue;
        // A malicious prover reports what the gates actually evaluate to and
        // relies on the verifier not checking this layer; an honest one aborts.
        if (zk_malicious()) { val[layer_id][i] = valp[i]; ++fixed; }
        else assert(valp[i]==val[layer_id][i]);
    }
    if (fixed) fprintf(stderr, "[malicious-prover] layer %lld: %lld gate values set to their evaluation\n", (long long)layer_id, fixed);
}

void neuralNetwork::calcDotProdLayer(const layer &circuit, i64 layer_id) {
    val[layer_id].resize(circuit.size);
    for (int i = 0; i < circuit.size; ++i) val[layer_id][i].clear();

    char fft_bit = circuit.fft_bit_length;
    u32 fft_len = 1 << fft_bit;
    u8 l = layer_id - 1;
    for (auto &gate: circuit.bin_gates)
        for (int s = 0; s < fft_len; ++s)
            val[layer_id][gate.g << fft_bit | s] = val[layer_id][gate.g << fft_bit | s] +
                    val[l][gate.u << fft_bit | s] * val[l][gate.v << fft_bit | s];
}


int neuralNetwork::getNextBit(int layer_id) {
    F mx = F_ZERO, mn = F_ZERO;
    for (const auto &x: val[layer_id]) {
        if (!x.isNegative()) mx = max(mx, x);
        else mn = max(mn, -x);
    }
    i64 x = (mx + mn).getInt64();
    double real_scale = x / exp2(x_bit + w_bit);
    int res = (int) log2( ((1 << (Q - 1)) - 1) / real_scale );
    return res;
}

void neuralNetwork::printLayerValues(prover &pr) {
    for (i64 i = 0; i < SIZE; ++i) 
    {
        for (i64 j = 0; j < std::min(200u, pr.C.circuit[i].size); ++j)
            if (!pr.val[i][j].isZero()) cerr << pr.val[i][j] << ' ';
        cerr << endl;
        for (i64 j = pr.C.circuit[i].zero_start_id; j < pr.C.circuit[i].size; ++j)
            if (pr.val[i].at(j) != F_ZERO) 
            {
                exit(EXIT_FAILURE);
            }
    }
}

void neuralNetwork::printInfer(prover &pr) {
    // output the inference result with the size of (pic_parallel x n_class)
    if (out.is_open()) 
    {
        int n_class = full_conn.back().channel_out;
        for (int p = 0; p < pic_parallel; ++p) {
            int k = -1;
            F v;
            for (int c = 0; c < n_class; ++c) {
                auto tmp = val[SIZE - 1].at(matIdx(p, c, n_class));
                if (!tmp.isNegative() && (k == -1 || v < tmp)) {
                    k = c;
                    v = tmp;
                }
            }
            out << k << endl;
        }
    }
    out.close();
}