#include "hyrax.hpp"
#include "timer.hpp"
#include "transcript.hpp"
#include <cmath>
#include <thread>
#include <vector>
#include <mutex>
#include <iostream>
#include <chrono>
using namespace std;
using namespace mcl::bn;

const int MAX_MSM_LEN=1e4;
const int COMM_OPT_MAX=65536; //don't optimize if larger than this
const int logmax=16;  /// max number=2^18-1
const int block_num=5;  //2^80


G1 perdersen_commit(G1* g,ll* f,int n,G1* W)
{
    G1 ret;
    ret.clear();
    //timer t(true);
    //t.start();

    bool *used=new bool[COMM_OPT_MAX*block_num];
    memset(used,0,sizeof(bool)*COMM_OPT_MAX*block_num);


    ll bar[10];
    ll bar_t=1;
    for(int i=0;i<8;i++)
    {
        bar[i]=bar_t;
        bar_t<<=logmax;
    }
    for(int i=0;i<n;i++)
    {
    
            if(f[i]==0)
                continue;
            
            if(f[i]<0)
            {
                ll tmp=-f[i];
                for(int j=0;j<block_num;j++)
                {
                    if(tmp<bar[j])
                        break;
                    ll fnow=(tmp>>(logmax*j))&65535;
                    W[fnow+(j<<logmax)]-=g[i];
                    used[fnow+(j<<logmax)]=1;
                }
            }
            else
            {
                ll tmp=f[i];
                for(int j=0;j<block_num;j++)
                {
                    if(tmp<bar[j])
                        break;
                    ll fnow=(tmp>>(logmax*j))&65535;
                    W[fnow+(j<<logmax)]+=g[i];
                    used[fnow+(j<<logmax)]=1;
                }
            }
    }
    G1 gg[logmax*block_num];
    for(int j=0;j<logmax*block_num;j++)
        gg[j].clear();
    for(int j=0;j<COMM_OPT_MAX*block_num;j++)
    {
        if(used[j])
        {
            int jj=j%COMM_OPT_MAX;
            int blk=j/COMM_OPT_MAX;
            for(int k=0;k<logmax;k++)
            {
                if(jj&(1<<k))
                    gg[k+logmax*blk]+=W[j];
            }
            W[j].clear();
            used[j]=0;            
        }
    }
    for(int j=0;j<logmax*block_num;j++)
    {
        if(j>60)
        {
            G1 gd=gg[j]*(1ll<<48);
            ret+=gd*(1ll<<(j-48)); //split
        }
        else
            ret+=gg[j]*(1ll<<j);
    }
 
    return ret;
}

G1 perdersen_commit_new(G1* g, ll* f, int n, G1* W_buckets)
{
    G1 ret;
    ret.clear();
    
    // local "used" allocation: fast enough and avoids cross-call memory aliasing
    bool *used = new bool[COMM_OPT_MAX * block_num];
    memset(used, 0, sizeof(bool) * COMM_OPT_MAX * block_num);

    // clear the buckets before starting (critical: stale state breaks the commit)
    for(int j = 0; j < COMM_OPT_MAX * block_num; j++) W_buckets[j].clear();

    ll bar[10];
    ll bar_t = 1;
    for(int i = 0; i < 8; i++) {
        bar[i] = bar_t;
        bar_t <<= logmax;
    }

    for(int i = 0; i < n; i++) {
        if(f[i] == 0) continue;
        
        ll tmp = (f[i] < 0) ? -f[i] : f[i];
        for(int j = 0; j < block_num; j++) {
            if(tmp < bar[j]) break;
            ll fnow = (tmp >> (logmax * j)) & 65535;
            int idx = fnow + (j << logmax);
            
            if(f[i] < 0) W_buckets[idx] -= g[i];
            else         W_buckets[idx] += g[i];
            
            used[idx] = 1;
        }
    }

    G1 gg[logmax * block_num];
    for(int j = 0; j < logmax * block_num; j++) gg[j].clear();

    for(int j = 0; j < COMM_OPT_MAX * block_num; j++) {
        if(used[j]) {
            int jj = j % COMM_OPT_MAX;
            int blk = j / COMM_OPT_MAX;
            for(int k = 0; k < logmax; k++) {
                if(jj & (1 << k)) gg[k + logmax * blk] += W_buckets[j];
            }
            // no need to clear W[j] here -- we cleared it at the top of the function
        }
    }

    for(int j = 0; j < logmax * block_num; j++) {
        if(j > 60) {
            G1 gd = gg[j] * (1ll << 48);
            ret += gd * (1ll << (j - 48));
        } else {
            ret += gg[j] * (1ll << j);
        }
    }

    delete[] used;
    return ret;
}

G1 perdersen_commit(G1* g,int* f,int n,G1* W)
{
    G1 ret;
    ret.clear();
    bool *used=new bool[COMM_OPT_MAX];
    memset(used,0,sizeof(bool)*COMM_OPT_MAX);
    for(int i=0;i<n;i++)
    {
            if(f[i]==0)
                continue;
            
            if(f[i]<0)
            {
                W[-f[i]]-=g[i];
                used[-f[i]]=1;
                assert(-f[i]<COMM_OPT_MAX);
            }
            else
            {
                W[f[i]]+=g[i];
                used[f[i]]=1;
                assert(f[i]<COMM_OPT_MAX);
            }
    }
    //t.stop("add ",false);
    const int logn=log2(COMM_OPT_MAX)+1;
    G1 gg[40];
    for(int j=0;j<logn;j++)
        gg[j].clear();
    for(int j=1;j<COMM_OPT_MAX;j++)
    {
        if(used[j])
        {
            for(int k=0;k<logn;k++)
            {
                if(j&(1<<k))
                    gg[k]+=W[j];
            }
            W[j].clear();
            used[j]=0;            
        }
    }
    for(int j=0;j<logn;j++)
        ret+=gg[j]*(1<<j);

    //t.stop("accu",false);
    //t.stop("ALL: ",true);

    delete []used;
    return ret;
}

G1 perdersen_commit(G1* g,Fr* f,int n)
{
    G1 ret;
    G1::mulVec(ret,g,f,n);
    return ret;
}

Fr lagrange(Fr *r,int l,int k)
{
    assert(k>=0 && k<(1<<l));
    Fr ret=1;
    for(int i=0;i<l;i++)
    {
        if(k&(1<<i))
            ret*=r[i];
        else
            ret*=1-r[i];
    }
    return ret;
}
void brute_force_compute_LR(Fr* L,Fr* R,Fr* r,int l)
{
    int halfl=l/2,c=l-halfl;
    for(int k=0;k<(1<<c);k++)
        L[k]=lagrange(r,c,k);
    for(int k=0;k<(1<<halfl);k++)
        R[k]=lagrange(r+c,halfl,k);
}

Fr brute_force_compute_eval_naive(Fr* w,Fr* r,int l)
{
    Fr ret=0;
    for(int k=0;k<(1<<l);k++)
        ret+=lagrange(r,l,k)*w[k];
    return ret;
}
// Linear-time O(2^l) multilinear evaluation by successive variable folding
// (LSB-first): a[j] <- a[2j]*(1-r[i]) + a[2j+1]*r[i]. Replaces the naive
// O(l*2^l) sum above; a one-time self-check asserts it equals the naive form.
Fr brute_force_compute_eval(Fr* w,Fr* r,int l)
{
    static bool checked=false;
    if(!checked){
        checked=true;
        int tl=10, tn=1<<tl;
        std::vector<Fr> tw(tn), tr(tl);
        for(int i=0;i<tn;i++) tw[i]=(Fr)(i+1);
        for(int i=0;i<tl;i++) tr[i]=(Fr)(i*7+3);
        Fr nv=0; for(int k=0;k<tn;k++) nv+=lagrange(tr.data(),tl,k)*tw[k];
        std::vector<Fr> b(tw); int m=tn;
        for(int i=0;i<tl;i++){int h=m>>1;Fr om=1-tr[i];for(int j=0;j<h;j++)b[j]=b[2*j]*om+b[2*j+1]*tr[i];m=h;}
        if(!(b[0]==nv)){fprintf(stderr,"[A6 FATAL] linear MLE != naive self-check\n");abort();}
        fprintf(stderr,"[A6] linear MLE self-check PASSED\n");
    }
    if(l==0) return w[0];
    std::vector<Fr> a(w, w+(1<<l));
    int n=1<<l;
    for(int i=0;i<l;i++){int half=n>>1;Fr om=1-r[i];for(int j=0;j<half;j++)a[j]=a[2*j]*om+a[2*j+1]*r[i];n=half;}
    return a[0];
}


G1 compute_Tprime(int l,Fr* R,G1* Tk) 
{
    //w has 2^l length
    //assert(l%2==0);
    int halfl=l/2;
    int rownum=(1<<halfl),colnum=(1<<(l-halfl));
    G1 ret=perdersen_commit(Tk,R,rownum);
    return ret;
}

G1 compute_RT_singlethread(Fr*w ,Fr*R,int l,G1*g,Fr*& ret) // L is row number length
{
    int halfl=l/2;
    int rownum=(1<<halfl),colnum=(1<<(l-halfl));
    Fr* res=new Fr[colnum];
    for(int i=0;i<colnum;i++)
        res[i]=0;
    timer TT;
    TT.start();
    for(int j=0;j<colnum;j++)
    for(int i=0;i<rownum;i++)
    {
        if(!w[j+i*colnum].isZero())
            res[j]+=R[i]*w[j+i*colnum];  // mat mult  (1,row)*(row,col)=(1,col)
    }
    TT.stop();
    G1 comm=perdersen_commit(g,res,colnum);
    ret=res;
    return comm;
}
G1 compute_RT(Fr *w, Fr *R, int l, G1 *g, Fr *&ret) // L is row number length
{
    int halfl = l / 2;
    int rownum = (1 << halfl), colnum = (1 << (l - halfl));
    Fr *res = new Fr[colnum];
    for (int i = 0; i < colnum; i++)
        res[i] = 0;

    auto start = std::chrono::high_resolution_clock::now();

    // Define the number of threads
    const int num_threads = std::thread::hardware_concurrency();
    std::vector<std::thread> threads;
    std::mutex res_mutex;

    auto worker = [&](int start_col, int end_col) {
        Fr *local_res = new Fr[colnum]; // Thread-local result storage
        for (int i = start_col; i < end_col; i++)
            local_res[i] = 0;

        for (int j = start_col; j < end_col; j++) {
            for (int i = 0; i < rownum; i++) {
                if (!w[j + i * colnum].isZero()) {
                    local_res[j] += R[i] * w[j + i * colnum];
                }
            }
        }

        // Merge local results into global result
        std::lock_guard<std::mutex> guard(res_mutex);
        for (int j = start_col; j < end_col; j++) {
            res[j] += local_res[j];
        }

        delete[] local_res; // Free thread-local storage
    };

    // Split columns into chunks for each thread
    int chunk_size = (colnum + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; t++) {
        int start_col = t * chunk_size;
        int end_col = std::min(start_col + chunk_size, colnum);
        if (start_col < colnum) { // Avoid starting threads if no work is left
            threads.emplace_back(worker, start_col, end_col);
        }
    }

    // Join threads
    for (auto &th : threads) {
        if (th.joinable())
            th.join();
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    // Commit the result
    G1 comm = perdersen_commit(g, res, colnum);
    ret = res;
    return comm;
}

G1 gen_gi(G1* g,int n)
{
    // FIX (completeness): `base` was default-constructed and left UNINITIALISED.
    // All Pedersen generators g[i]=base*tmp and the blinder were derived from
    // garbage memory, so mcl's GLV-based mulVec (used only for vectors >=2048)
    // produced code-path-inconsistent results -> Hyrax binding rejected honest
    // openings at log_M=23. Initialise base to a valid, fixed on-curve generator.
    G1 base;
    mcl::bn::hashAndMapToG1(base, "zkgpt-hyrax-generator-base", 26);
    // FIX (transparent setup): every generator is hashed to the curve from a
    // public label. The earlier code set g[i] = base * s_i for random scalars
    // s_i that the process generating the parameters knows, so that party
    // could open a commitment to any vector. With hashed generators nobody
    // knows a discrete-logarithm relation among them.
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++)
    {
        char label[64];
        int len = snprintf(label, sizeof(label), "zkgpt-hyrax-generator-%d", i);
        mcl::bn::hashAndMapToG1(g[i], label, len);
    }
    return base;
}

double blt_vtime=0;
Pack bullet_reduce(G1 gamma, Fr*a,G1*g,int n,G1& G,Fr* x,Fr y,bool need_free) // length n
{
    timer vtimer;
    if(n==1)
    {
        Pack p(gamma,a[0],g[0],x[0],y);
        return p;
    }
    
    //step2  prover fold
    G1 gamma_minus1,gamma_1;
    Fr x1a2=0,x2a1=0;
    for(int i=0;i<n/2;i++)
    {
        x1a2+=x[i]*a[n/2+i];
        x2a1+=x[n/2+i]*a[i];
    }
    gamma_minus1=G*x1a2+perdersen_commit(g+n/2,x,n/2);
    gamma_1=G*x2a1+perdersen_commit(g,x+n/2,n/2);
    Fr c,invc;
    // step3: challenge c from the transcript after the two cross terms
    {
        G1 cross[2] = {gamma_minus1, gamma_1};
        fs::recv(cross, 2, fs::MSG_IPA, "ipa:cross-terms");
        gamma_minus1 = cross[0]; gamma_1 = cross[1];
    }
    c = fs::tr().challenge();
    //prover verifier both comp
    vtimer.start();
    Fr::inv(invc,c);
    G1 gamma_prime=gamma_minus1*c*c+gamma_1*invc*invc+gamma;
    Fr* aprime=new Fr[n/2];       
    for(int i=0;i<n/2;i++)
        aprime[i]=a[i]*invc+a[i+n/2]*c;
    G1* gprime=new G1[n/2];        
    if(n<2048)
    {   
        for(int i=0;i<n/2;i++)
            gprime[i]=g[i]*invc+g[i+n/2]*c;
    }
    else  
    {
        int num_threads=16;
        int chunk_size = n/2/num_threads;
        std::vector<std::thread> threads1;
        auto worker1 = [&](int start_id, int end_id) 
        {
            for(int i=start_id;i<end_id;i++)
                gprime[i]=g[i]*invc+g[i+n/2]*c;
        };
        for (int t = 0; t < num_threads; t++) 
        {
            int start_col = t * chunk_size;
            int end_col = min(start_col + chunk_size, n/2);
            threads1.emplace_back(worker1, start_col, end_col);
        }
        for (auto &th : threads1) 
        {
            if (th.joinable())
                th.join();
        }
    }
    vtimer.stop();

    blt_vtime+=vtimer.elapse_sec();

    //prover single compute
    Fr* xprime=new Fr[n/2];         
    Fr yprime;
    for(int i=0;i<n/2;i++)
        xprime[i]=c*x[i]+invc*x[i+n/2];
    yprime=c*c*x1a2+invc*invc*x2a1+y;

    if(need_free)
    {
        delete []a;
        delete []g;
        delete []x;
    }
    
    return bullet_reduce(gamma_prime,aprime,gprime,n/2,G,xprime,yprime,true);
}   

bool prove_dot_product(G1 comm_x, G1 comm_y, Fr* a, G1*g ,G1& G,Fr* x,Fr y,int n)  // y= <a,x> ,
{
    G1 gamma=comm_x+comm_y;
    Pack p=bullet_reduce(gamma,a,g,n,G,x,y);
    fs::recv(p.x, fs::MSG_IPA, "ipa:final");   // the prover's last message
    // lasso-fork (binding fix): these two equations ARE the Hyrax opening
    // verdict (inner-product consistency + commitment binding). They used to
    // live in assert(...), which -DNDEBUG (Release) strips, so the binding was
    // never enforced in the timed build. Compute the verdict into a bool and
    // RETURN it so callers can reject; the MSMs in bullet_reduce already ran
    // above regardless, so this adds no elliptic-curve work.
    bool ok = (p.y == p.x * p.a) && (p.gamma == p.g * p.x + G * p.y);
    assert(ok);   // debug-only tripwire; Release now relies on the return value
    return ok;
}
static ThreadSafeQueue<int> workerq,endq;
static std::vector<std::thread> g_phase_threads;   // workers of the current phase
static void join_phase_threads() {
    for (auto &th : g_phase_threads) if (th.joinable()) th.join();
    g_phase_threads.clear();
}



void ll_commit_worker(G1*& Tk,G1*& g, ll*& row,int colnum,G1*& W)
{
    int idx;
    while (true)
    {
            bool ret=workerq.TryPop(idx);
            if(ret==false)
                return;
            Tk[idx]=perdersen_commit(g,row+idx*colnum,colnum,W);
            endq.Push(idx);
    }
}
G1* prover_commit(ll* w, G1* g, int l,int thread_n) //compute Tk, int version with pippenger
{
    int halfl=l/2;
    int rownum=(1<<halfl),colnum=(1<<(l-halfl));
    G1 *Tk=new G1[rownum];
    ll* row=new ll[1<<l];
    G1** W=new G1*[thread_n];
    for(int i=0;i<thread_n;i++)
        W[i]=new G1[COMM_OPT_MAX*block_num];
    for(int i=0;i<thread_n;i++)
        memset(W[i],0,sizeof(G1)*COMM_OPT_MAX*block_num);
    
    for (u64 i = 0; i < rownum; ++i)  //work for rownum 
        workerq.Push(i);
    for(int i=0;i<thread_n;i++)
    {
        g_phase_threads.emplace_back(ll_commit_worker,std::ref(Tk),std::ref(g),std::ref(w),colnum,std::ref(W[i]));
    }
    while(!workerq.Empty())
        this_thread::sleep_for (std::chrono::microseconds(10));
    while(endq.Size()!=rownum)
        this_thread::sleep_for (std::chrono::microseconds(10));
    endq.Clear(); join_phase_threads();
    assert(endq.Size()==0);
    for(int i=0;i<thread_n;i++)
        delete [] W[i];
    delete []W;
    return Tk;
}



Fr prover_evaluate(Fr*w ,Fr*r,G1& G,G1* g, Fr*L,Fr*R,int l)  // nlogn brute force 
{
    int halfl=l/2;
    int rownum=(1<<halfl),colnum=(1<<(l-halfl));
    timer t(true);
    t.start();
    brute_force_compute_LR(L,R,r,l);
    Fr eval=brute_force_compute_eval(w,r,l);
    t.stop("eval total ",true,false);
    return eval;
}
namespace hyrax
{
pair<double,double> open(Fr*w,Fr*r,Fr eval,G1&G,G1*g,Fr*L,Fr*R,G1*tk,int l,bool*open_ok)
{
    double prover_time=0,verifier_time=0;
    // FIX (verifier-time accounting): blt_vtime is a cumulative program-global
    // (see its definition), so returning it as this call's verifier time and
    // summing across openings double-counts. Capture the baseline here and
    // charge only this call's delta below.
    double blt_entry = blt_vtime;
    fs::tr().fr(eval);   // the claimed evaluation precedes the IPA challenges
    int halfl=l/2;
    int rownum=(1<<halfl),colnum=(1<<(l-halfl));
    timer verf;
    verf.start();
    Fr* RT=new Fr[colnum];
    compute_RT(w,R,l,g,RT);  
    verf.stop();
    prover_time+=verf.elapse_sec();
    verf.start();
    G1 tprime=compute_Tprime(l,R,tk);
    verf.stop();
    prover_time+=verf.elapse_sec();
    verifier_time+=verf.elapse_sec();
    verf.start();
    bool ok = prove_dot_product(tprime, G*eval, L, g , G,RT,eval,colnum);
    verf.stop();
    prover_time+=verf.elapse_sec();
    verifier_time+=(blt_vtime - blt_entry);  // per-call bullet_reduce verifier time, not the cumulative global
    if (open_ok) *open_ok = ok;   // propagate the Hyrax binding verdict
    return make_pair(prover_time,verifier_time);
}
}