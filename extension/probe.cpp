// Export the last-position hidden vector and digit logits for each input line.
// Targets and verifier outcomes are never read by this program.
#include "llama.h"
#include "ggml-backend.h"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool yes, const char *reason) {
    if (!yes) throw std::runtime_error(reason);
}

int main(int argc, char **argv) try {
    require(argc == 3, "usage: probe CHECKPOINT.gguf BACKEND_DIRECTORY");
    ggml_backend_load_all_from_path(argv[2]);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], model_params);
    require(model, "load failed");
    const auto *vocab = llama_model_get_vocab(model);
    auto params = llama_context_default_params();
    params.n_ctx = params.n_batch = params.n_ubatch = 512;
    params.n_threads = params.n_threads_batch = 2;
    params.offload_kqv = false;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    auto *ctx = llama_init_from_model(model, params);
    require(ctx, "no context");
    llama_token digits[10];
    for (int i = 0; i < 10; ++i) {
        std::string value = std::to_string(i);
        require(llama_tokenize(vocab,value.c_str(),1,&digits[i],1,false,false)==1,
                "digit must be one token");
    }
    auto *batch = llama_batch_ext_init(ctx);
    require(batch, "no batch");
    const int width = llama_model_n_embd_out(model);
    require(width == 1024, "unexpected last-layer width");
    std::string line;
    std::cout << std::setprecision(9);
    while (std::getline(std::cin,line)) {
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        std::vector<llama_token> tokens(512);
        const int n = llama_tokenize(vocab,line.data(),line.size(),tokens.data(),512,true,false);
        require(n>0 && n<=512,"invalid prompt length");
        int last = -1;
        for (int j=0; j<n; ++j) {
            last = llama_batch_ext_add_token(batch,0,tokens[j]);
            llama_pos p = j;
            require(last>=0 && llama_batch_ext_set_pos(batch,last,&p),"position");
        }
        require(llama_batch_ext_set_output_logits(batch,last,true),"logit flag");
        require(llama_batch_ext_set_output_embd(batch,last,true),"embedding flag");
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
        llama_synchronize(ctx);
        auto *logits = llama_get_logits_ith(ctx,last);
        auto *hidden = llama_get_embeddings_ith(ctx,last);
        require(logits && hidden, "need both hidden state and logits");
        std::cout << n;
        for (auto id: digits) {
            require(std::isfinite(logits[id]),"invalid logit");
            std::cout << ' ' << logits[id];
        }
        for (int i=0; i<width; ++i) {
            require(std::isfinite(hidden[i]),"invalid hidden feature");
            std::cout << ' ' << hidden[i];
        }
        std::cout << std::endl;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
}
