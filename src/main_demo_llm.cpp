//
// Created by 69029 on 4/12/2021.
//

#undef NDEBUG
#include "circuit.h"
#include "neuralNetwork.hpp"
#include "verifier.hpp"
#include "models.hpp"
#include "global_var.hpp"
#include <iostream>
#include <cstdio>
#include <cstdlib>

using namespace mcl::bn;
using namespace std;
extern int g_verifier_verdict;




int main(int argc, char **argv) 
{
    initPairing(mcl::BN254);
    // Verifier setup: public parameters from the architecture, the public
    // input and the reference model (no prover state is read).
    // ZK_BLOCKS: number of transformer blocks (GPT-2 has 12). The prover
    // arrays hold 100 products (25 blocks) and the input layer is capped at
    // 2^28 cells, so only 1..12 is accepted.
    int blocks = 12;
    if (const char* zb = getenv("ZK_BLOCKS")) {
        blocks = atoi(zb);
        if (blocks < 1 || blocks > 12) {
            fprintf(stderr, "ZK_BLOCKS must be in [1, 12], got '%s'\n", zb);
            return 1;
        }
    }
    fprintf(stderr, "[setup] transformer blocks: %d\n", blocks);
    PublicParams pp;
    {
        LLM nv(blocks);
        nv.buildPublic(pp);
    }
    if (!pp.setup_ok) {
        // A4 setup check failed: no public parameters, so no proof is produced or verified.
        printf("[VERDICT] REFUSED (setup: model value outside bound; no proof produced or verified)\n");
        fflush(stdout);
        return 3;
    }
    prover p;
    LLM nn(blocks);
    nn.create(p, 1);
    verifier v(&p, pp);
    v.prove(32); // prove with 32 threads
    // exit status: 0 = proof accepted, 2 = rejected
    return g_verifier_verdict == 1 ? 0 : 2;
}

