#include "kv_cache_storage.h"
#include <iostream>
#include <optional>
#include <string_view>

int run_softmax_attention_causal_cache_tests(std::optional<ninfer::KvCacheStorage> storage);
int run_softmax_attention_packed_tests();

int main(int argc, char** argv) {
    bool causal_only = false;
    bool packed_only = false;
    std::optional<ninfer::KvCacheStorage> storage;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view argument(argv[i]);
            if (argument == "--causal-only")
                causal_only = true;
            else if (argument == "--packed-only")
                packed_only = true;
            else if (argument == "--kv-dtype" && i + 1 < argc) {
                const std::string_view name(argv[++i]);
                storage     = name == "all" ? std::nullopt
                                            : std::optional(ninfer::test::parse_kv_cache_storage(name));
                causal_only = true;
            } else
                throw std::invalid_argument("invalid attention test option");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what()
                  << "\nusage: ninfer_softmax_attention_test [--causal-only|--packed-only] "
                     "[--kv-dtype bf16|int8|fp8|nvfp4|k8v4|all]\n";
        return 2;
    }
    if (packed_only) return run_softmax_attention_packed_tests();
    const int causal = run_softmax_attention_causal_cache_tests(storage);
    if (causal == 77) return 77;
    if (causal_only) return causal;

    const int packed = run_softmax_attention_packed_tests();
    if (packed == 77) return 77;

    const int failures = causal + packed;
    std::cout << (failures == 0 ? "softmax_attention: PASS\n" : "softmax_attention: FAIL\n");
    return failures == 0 ? 0 : 1;
}
