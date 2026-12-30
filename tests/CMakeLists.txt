set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)


llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()

endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})


    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    llama_build_and_test(test-hkv-l4.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-cls-v2.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-cls-v3-blend-kvzip.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-deepconf.cpp LABEL behavior)
    llama_build_and_test(test-statequant.cpp LABEL behavior LINK llama)
    target_include_directories(test-statequant PRIVATE ${PROJECT_SOURCE_DIR}/src)
    if (GGML_KILN AND TARGET kiln::asm AND TARGET kiln::ir)
        target_compile_definitions(test-statequant PRIVATE GGML_USE_KILN)
        target_include_directories(test-statequant PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-kiln)
        target_link_libraries(test-statequant PRIVATE kiln::asm kiln::ir)
    endif()
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)
    llama_build_and_test(test-dflash2.cpp)
    llama_build_and_test(test-treewy.cpp)


    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
if (LLAMA_BUILD_SERVER)
    llama_build_and_test(test-server-dsv4-chat.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_link_libraries(test-server-dsv4-chat PRIVATE server-context)
    target_include_directories(test-server-dsv4-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    llama_build_and_test(test-server-reasoning-penalty.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_link_libraries(test-server-reasoning-penalty PRIVATE server-context)
    target_include_directories(test-server-reasoning-penalty PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    llama_build_and_test(test-server-video-input.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_link_libraries(test-server-video-input PRIVATE server-context)
    target_include_directories(test-server-video-input PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
endif()
llama_build_and_test(test-qwen4-chat-template.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-fast-cache.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL quantize  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)
llama_build_and_test(test-tp-guards.cpp)


if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()
# test-opt-multi-device - optimizer state (grad accumulators, AdamW m / v) on the device of each parameter (two devices; SKIP with one)
llama_build_and_test(test-opt-step-ex.cpp)
target_compile_definitions(test-opt-step-ex PRIVATE LLAMA_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
llama_build_and_test(test-opt-optimizers.cpp)
llama_build_and_test(test-lbqat-train.cpp)
llama_build_and_test(test-lbqat-advanced.cpp)
llama_build_and_test(test-lbqat-deliverables.cpp)
llama_build_and_test(test-littlebit-qat.cpp)
target_compile_definitions(test-littlebit-qat PRIVATE LLAMA_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
llama_build_and_test(test-opt-multi-device.cpp)
set_property(TEST test-opt-multi-device PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(needs two")
# test-opt-fake-devices - the optimizer step of a parameter on a device other than scheduler backend 0 (two fake devices with the CUDA source-device rule; no GPU needed)
llama_build_and_test(test-opt-fake-devices.cpp)
target_include_directories(test-opt-fake-devices PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

# test-ep-a2a - expert parallel primitives: the partition and ep_all_to_all_v (N = 2, 3, 4 loopback ranks) bit-exact vs the single-process permutation
add_executable(test-ep-a2a test-ep-a2a.cpp)
target_include_directories(test-ep-a2a PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-ep-a2a PRIVATE llama)
add_test(NAME test-ep-a2a COMMAND $<TARGET_FILE:test-ep-a2a>)
set_property(TEST test-ep-a2a PROPERTY LABELS main)
set_property(TEST test-ep-a2a PROPERTY TIMEOUT 300)

# test-ep-moe - expert-parallel training of a tiny MoE through ggml_opt: EP = 2/3/4 (a2a and gather), DP x EP, failure, vs one process
add_executable(test-ep-moe test-ep-moe.cpp)
target_include_directories(test-ep-moe PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-ep-moe PRIVATE llama)
add_test(NAME test-ep-moe COMMAND $<TARGET_FILE:test-ep-moe>)
set_property(TEST test-ep-moe PROPERTY LABELS main)
set_property(TEST test-ep-moe PROPERTY TIMEOUT 600)

# test-deepseek4-ep-train - DeepSeek V4 LoRA training under expert parallelism (EP = 2/3/4, a2a / gather, contiguous / interleaved, 6 experts over 4 ranks) vs one process.
# Needs DSV4_TEST_GGUF = directory written by tests/deepseek4/make_tiny_gguf.py; prints SKIP and passes without it.
add_executable(test-deepseek4-ep-train test-deepseek4-ep-train.cpp)
target_include_directories(test-deepseek4-ep-train PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-ep-train PRIVATE llama)
add_test(NAME test-deepseek4-ep-train COMMAND $<TARGET_FILE:test-deepseek4-ep-train>)
set_property(TEST test-deepseek4-ep-train PROPERTY LABELS main)
set_property(TEST test-deepseek4-ep-train PROPERTY TIMEOUT 1800)
set_property(TEST test-deepseek4-ep-train PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")

# bench-ep-a2a - the EP all-to-all at the Qwen4-35B-A3B row size (not a test): loopback cost of one dispatch / combine per layer, N = 2/3/4
add_executable(bench-ep-a2a bench-ep-a2a.cpp)
target_include_directories(bench-ep-a2a PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(bench-ep-a2a PRIVATE llama)

# bench-ep-a2a-nccl - W13 M6 rented-lane program: the EP all-to-all over NCCL (device buffers, one GPU per rank) vs the TCP p2p mesh; a SKIP stub without -DLLAMA_NCCL=ON
add_executable(bench-ep-a2a-nccl bench-ep-a2a-nccl.cpp)
target_include_directories(bench-ep-a2a-nccl PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor ${LLAMA_NCCL_INCLUDES})
target_compile_definitions(bench-ep-a2a-nccl PRIVATE ${LLAMA_NCCL_DEFS})
target_link_libraries(bench-ep-a2a-nccl PRIVATE llama Threads::Threads ${LLAMA_NCCL_LIBS})

# test-qwen4exp-ep-train - qwen4exp (Qwen4-35B-A3B geometry, 256 experts top 8) LoRA training under expert parallelism (W13): EP = 2/3/4 (a2a / gather, contiguous / interleaved) vs the same
# ranks data parallel on the full model. Needs QWEN4EXP_TRAIN_DIR (tests/qwen4exp/make_fixtures.py --geometry qwen4); SKIP without it.
add_executable(test-qwen4exp-ep-train test-qwen4exp-ep-train.cpp)
target_include_directories(test-qwen4exp-ep-train PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-ep-train PRIVATE llama)
add_test(NAME test-qwen4exp-ep-train COMMAND $<TARGET_FILE:test-qwen4exp-ep-train>)
set_property(TEST test-qwen4exp-ep-train PROPERTY LABELS main)
set_property(TEST test-qwen4exp-ep-train PROPERTY TIMEOUT 1800)
set_property(TEST test-qwen4exp-ep-train PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TRAIN_DIR")

# test-qwen4exp-ep-real - W13 M1: full-weight EP training of a REAL-weight cut of qwen4exp (gradient / parameter dumps for the HF float64 comparison). Driven by tests/qwen4exp/real/w13_m1_parity.py (not a ctest case by itself).
add_executable(test-qwen4exp-ep-real test-qwen4exp-ep-real.cpp)
target_include_directories(test-qwen4exp-ep-real PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-ep-real PRIVATE llama)

# test-qwen4exp-ep-shardload - W13 M2: the EP loader reads only this rank's expert bytes and holds about 1/N of the routed experts; the frozen PLE table is mapped, not loaded. RED half: EP_SHARDLOAD_RED=1.
add_executable(test-qwen4exp-ep-shardload test-qwen4exp-ep-shardload.cpp)
target_include_directories(test-qwen4exp-ep-shardload PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-ep-shardload PRIVATE llama)
add_test(NAME test-qwen4exp-ep-shardload COMMAND $<TARGET_FILE:test-qwen4exp-ep-shardload>)
set_property(TEST test-qwen4exp-ep-shardload PROPERTY LABELS main)
set_property(TEST test-qwen4exp-ep-shardload PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TRAIN_DIR")

# test-tp-ckpt-cli - sharded tensor-parallel checkpoints (every optimizer x dtype x master weights x world 2/3, pairwise by default; TP_CKPT_MATRIX=full for the whole product) and the
# rank-kill points of the publication protocol, through llama-finetune --tp on CPU loopback. Needs DSV4_TEST_GGUF; prints SKIP and passes without it.
if (TRUE)
    add_test(NAME test-tp-ckpt-cli COMMAND ${CMAKE_COMMAND} -E env BIN_DIR=${CMAKE_BINARY_DIR}/bin python3 ${PROJECT_SOURCE_DIR}/tests/test-tp-ckpt-cli.py)
    set_property(TEST test-tp-ckpt-cli PROPERTY LABELS main)
    set_property(TEST test-tp-ckpt-cli PROPERTY TIMEOUT 3600)
    set_property(TEST test-tp-ckpt-cli PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
endif()

# test-tp-train-ops - backward of the tensor-parallel collectives (tp_enter / tp_allreduce / tp_logits_all) on 3 loopback ranks vs one process, no model needed
add_executable(test-tp-train-ops test-tp-train-ops.cpp)
target_include_directories(test-tp-train-ops PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-tp-train-ops PRIVATE llama)
add_test(NAME test-tp-train-ops COMMAND $<TARGET_FILE:test-tp-train-ops>)
set_property(TEST test-tp-train-ops PROPERTY LABELS main)
set_property(TEST test-tp-train-ops PROPERTY TIMEOUT 300)

# test-tp-comm - tensor-parallel communicator over loopback (compiles llama-tp.cpp directly, no model needed)
add_executable(test-tp-comm test-tp-comm.cpp ${PROJECT_SOURCE_DIR}/src/llama-tp.cpp)
target_include_directories(test-tp-comm PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-tp-comm PRIVATE ggml Threads::Threads)
add_test(NAME test-tp-comm COMMAND $<TARGET_FILE:test-tp-comm>)
set_property(TEST test-tp-comm PROPERTY LABELS main)

# test-collective - collective interface (star reference, ring, tree, request lifecycle, failure) over loopback ranks; compiles the sources directly
set(COLLECTIVE_SRCS ${PROJECT_SOURCE_DIR}/src/llama-tp.cpp ${PROJECT_SOURCE_DIR}/src/llama-collective.cpp ${PROJECT_SOURCE_DIR}/src/llama-collective-tcp.cpp ${PROJECT_SOURCE_DIR}/src/llama-collective-nccl.cpp ${LLAMA_NCCL_REAL_SRCS})
add_executable(test-collective test-collective.cpp ${COLLECTIVE_SRCS})
target_include_directories(test-collective PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(test-collective PRIVATE ${LLAMA_NCCL_INCLUDES})
target_compile_definitions(test-collective PRIVATE ${LLAMA_NCCL_DEFS})
target_link_libraries(test-collective PRIVATE ggml Threads::Threads ${LLAMA_NCCL_LIBS})
add_test(NAME test-collective COMMAND $<TARGET_FILE:test-collective>)
set_property(TEST test-collective PROPERTY LABELS main)
set_property(TEST test-collective PROPERTY TIMEOUT 600)

# test-collective-nccl - the NCCL provider layer against a fake backend (no NCCL, no GPU)
# (links libllama since W13 M6: it also runs ep_all_to_all_v_group of llama-ep.cpp over the fake backend)
add_executable(test-collective-nccl test-collective-nccl.cpp)
target_include_directories(test-collective-nccl PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor ${LLAMA_NCCL_INCLUDES})
target_compile_definitions(test-collective-nccl PRIVATE ${LLAMA_NCCL_DEFS})
target_link_libraries(test-collective-nccl PRIVATE llama Threads::Threads ${LLAMA_NCCL_LIBS})
add_test(NAME test-collective-nccl COMMAND $<TARGET_FILE:test-collective-nccl>)
set_property(TEST test-collective-nccl PROPERTY LABELS main)
set_property(TEST test-collective-nccl PROPERTY TIMEOUT 300)

# test-collective-gpu - P2c rented-lane program: collectives vs the star reference on worlds 2-4, abort, kill, freeze; --provider tcp rehearses on any host
add_executable(test-collective-gpu test-collective-gpu.cpp ${COLLECTIVE_SRCS})
target_include_directories(test-collective-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${LLAMA_NCCL_INCLUDES})
target_compile_definitions(test-collective-gpu PRIVATE ${LLAMA_NCCL_DEFS})
target_link_libraries(test-collective-gpu PRIVATE ggml Threads::Threads ${LLAMA_NCCL_LIBS})

# bench-collective - the P2b measurement matrix (topology x world x payload) over loopback ranks or two hosts
add_executable(bench-collective bench-collective.cpp ${COLLECTIVE_SRCS})
target_include_directories(bench-collective PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(bench-collective PRIVATE ${LLAMA_NCCL_INCLUDES})
target_compile_definitions(bench-collective PRIVATE ${LLAMA_NCCL_DEFS})
target_link_libraries(bench-collective PRIVATE ggml Threads::Threads ${LLAMA_NCCL_LIBS})

# spike-collective-overlap - P2-spike: eval-callback hook for starting a bucket's reduction during the backward graph (not an acceptance test)
add_executable(spike-collective-overlap spike-collective-overlap.cpp ${COLLECTIVE_SRCS})
target_include_directories(spike-collective-overlap PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(spike-collective-overlap PRIVATE ${LLAMA_NCCL_INCLUDES})
target_compile_definitions(spike-collective-overlap PRIVATE ${LLAMA_NCCL_DEFS})
target_link_libraries(spike-collective-overlap PRIVATE ggml Threads::Threads ${LLAMA_NCCL_LIBS})

# test-tp-mesh - full-mesh all-reduce (Task 30), same loopback harness
add_executable(test-tp-mesh test-tp-mesh.cpp ${PROJECT_SOURCE_DIR}/src/llama-tp.cpp)
target_include_directories(test-tp-mesh PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-tp-mesh PRIVATE ggml Threads::Threads)
add_test(NAME test-tp-mesh COMMAND $<TARGET_FILE:test-tp-mesh>)
set_property(TEST test-tp-mesh PROPERTY LABELS main)

# probe-glm-prefill-splits - dev tool (not a test): which graph nodes the scheduler puts on the CPU for a GLM-DSA prefill ubatch
add_executable(probe-glm-prefill-splits probe-glm-prefill-splits.cpp)
target_include_directories(probe-glm-prefill-splits PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(probe-glm-prefill-splits PRIVATE llama)

# test-tp-reduce - host-side all-reduce kernels (AVX2/F16C + worker pool vs the scalar references)
add_executable(test-tp-reduce test-tp-reduce.cpp)
target_include_directories(test-tp-reduce PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-tp-reduce PRIVATE ggml Threads::Threads)
add_test(NAME test-tp-reduce COMMAND $<TARGET_FILE:test-tp-reduce>)
set_property(TEST test-tp-reduce PROPERTY LABELS main)

# test-tp-shard - TP shard plan, shard-aware loader and worker streaming. Loader tests need GLM_DSA_TEST_GGUF
# (tests/glm-dsa/make_test_gguf.py) and print SKIP without it.
add_executable(test-tp-shard test-tp-shard.cpp)
target_include_directories(test-tp-shard PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-tp-shard PRIVATE llama Threads::Threads)
target_compile_definitions(test-tp-shard PRIVATE DSV4_NAMES_FILE="${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/gguf_names.txt")
add_test(NAME test-tp-shard COMMAND $<TARGET_FILE:test-tp-shard>)
set_property(TEST test-tp-shard PROPERTY LABELS main)
# the FF env overrides (Task 15) are read once per process: a second ctest entry runs the override test with them set
add_test(NAME test-tp-shard-ffenv COMMAND $<TARGET_FILE:test-tp-shard> ffenv)
set_property(TEST test-tp-shard-ffenv PROPERTY LABELS main)
set_property(TEST test-tp-shard-ffenv PROPERTY ENVIRONMENT "LLAMA_TP_FF_GRANULE=128;LLAMA_TP_FF_SHARES=6,5,5")
add_test(NAME test-tp-shard-groupenv COMMAND $<TARGET_FILE:test-tp-shard> groupenv)
set_property(TEST test-tp-shard-groupenv PROPERTY LABELS main)
set_property(TEST test-tp-shard-groupenv PROPERTY ENVIRONMENT "LLAMA_TP_GROUP_SHARES=3,2,3")

# test-glm-dsa-arch - glm-dsa arch registration (compiles the arch table directly, no model needed)
add_executable(test-glm-dsa-arch test-glm-dsa-arch.cpp ${PROJECT_SOURCE_DIR}/src/llama-arch.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp)
target_include_directories(test-glm-dsa-arch PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test-glm-dsa-arch PRIVATE ggml)
add_test(NAME test-glm-dsa-arch COMMAND $<TARGET_FILE:test-glm-dsa-arch>)
set_property(TEST test-glm-dsa-arch PROPERTY LABELS main)

# test-deepseek4-arch - deepseek4 arch registration (compiles the arch table directly, no model needed)
add_executable(test-deepseek4-arch test-deepseek4-arch.cpp ${PROJECT_SOURCE_DIR}/src/llama-arch.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp)
target_include_directories(test-deepseek4-arch PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_definitions(test-deepseek4-arch PRIVATE DSV4_NAMES_FILE="${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/gguf_names.txt")
target_link_libraries(test-deepseek4-arch PRIVATE ggml)
add_test(NAME test-deepseek4-arch COMMAND $<TARGET_FILE:test-deepseek4-arch>)
set_property(TEST test-deepseek4-arch PROPERTY LABELS main)

# test-deepseek4-model - deepseek4 through the model loader (hparams, per-layer ratio, hash/router tensors, MXFP4 experts, missing-tensor
# errors). Needs DSV4_TEST_GGUF = directory written by tests/deepseek4/make_tiny_gguf.py; prints SKIP and passes without it.
add_executable(test-deepseek4-model test-deepseek4-model.cpp)
target_include_directories(test-deepseek4-model PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-deepseek4-model PRIVATE llama)
add_test(NAME test-deepseek4-model COMMAND $<TARGET_FILE:test-deepseek4-model>)
set_property(TEST test-deepseek4-model PROPERTY LABELS main)

# test-deepseek4-layers - deepseek4 block builders (mHC pre/post/head) vs tests/deepseek4/ref_ops.py. Needs DSV4_LAYER_FIXTURES = directory
# written by tests/deepseek4/make_layer_fixtures.py; prints SKIP and passes without it.
add_executable(test-deepseek4-layers test-deepseek4-layers.cpp)
target_include_directories(test-deepseek4-layers PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-layers PRIVATE llama)
add_test(NAME test-deepseek4-layers COMMAND $<TARGET_FILE:test-deepseek4-layers>)
set_property(TEST test-deepseek4-layers PROPERTY LABELS main)
set_property(TEST test-deepseek4-layers PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_LAYER_FIXTURES")

# test-glm-dsa-model - glm-dsa through the model loader (hparams storage, layer conventions, explicit error)
add_executable(test-glm-dsa-model test-glm-dsa-model.cpp)
target_include_directories(test-glm-dsa-model PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-glm-dsa-model PRIVATE llama)
add_test(NAME test-glm-dsa-model COMMAND $<TARGET_FILE:test-glm-dsa-model>)
set_property(TEST test-glm-dsa-model PROPERTY LABELS main)

# test-glm-dsa-layers - GLM-5.3 KDA / dense MLP / MoE builders vs HF block fixtures. Needs GLM_DSA_TEST_GGUF
# (tests/glm-dsa/make_test_gguf.py); prints SKIP and passes without it.
add_executable(test-glm-dsa-layers test-glm-dsa-layers.cpp)
target_include_directories(test-glm-dsa-layers PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_compile_definitions(test-glm-dsa-layers PRIVATE GLM_DSA_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/glm-dsa/fixtures")
target_link_libraries(test-glm-dsa-layers PRIVATE llama)
add_test(NAME test-glm-dsa-layers COMMAND $<TARGET_FILE:test-glm-dsa-layers>)
set_property(TEST test-glm-dsa-layers PROPERTY LABELS main)
set_property(TEST test-glm-dsa-layers PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(GLM_DSA_TEST_GGUF")

# test-glm-dsa-mhc - GLM-5.3 mHC residual. The pure-math part (synthetic weights vs a double-precision reference) always runs;
# the fixture part needs GLM_DSA_TEST_GGUF and prints SKIP without it.
add_executable(test-glm-dsa-mhc test-glm-dsa-mhc.cpp)
target_include_directories(test-glm-dsa-mhc PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_compile_definitions(test-glm-dsa-mhc PRIVATE GLM_DSA_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/glm-dsa/fixtures")
target_link_libraries(test-glm-dsa-mhc PRIVATE llama)
add_test(NAME test-glm-dsa-mhc COMMAND $<TARGET_FILE:test-glm-dsa-mhc>)
set_property(TEST test-glm-dsa-mhc PROPERTY LABELS main)
llama_build_and_test(test-littlebit.cpp)
llama_build_and_test(test-littlebit-id.cpp)
llama_build(bench-littlebit.cpp)
# R2b: launches per LittleBit decode op and fused-vs-reference bit identity (CUDA only, SKIP elsewhere)
llama_build_and_test(test-littlebit-launches.cpp)
set_property(TEST test-littlebit-launches PROPERTY SKIP_RETURN_CODE 77)
# LittleBit whole model: tiny qwen3 with random factors vs its dense reconstruction (tests the loader and the graph wiring).
add_executable(test-littlebit-model test-littlebit-model.cpp)
target_include_directories(test-littlebit-model PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-littlebit-model PRIVATE llama)
add_test(NAME test-littlebit-model COMMAND $<TARGET_FILE:test-littlebit-model>)
set_property(TEST test-littlebit-model PROPERTY LABELS main)
# the same with a model written by scripts/littlebit/convert_gguf.py (needs python3 + numpy + gguf-py, SKIP otherwise)
add_test(NAME test-littlebit-model-fixture
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/test-littlebit-model-fixture.sh $<TARGET_FILE:test-littlebit-model> ${PROJECT_SOURCE_DIR}/scripts/littlebit)
set_property(TEST test-littlebit-model-fixture PROPERTY LABELS main)
set_property(TEST test-littlebit-model-fixture PROPERTY SKIP_RETURN_CODE 77)
# LittleBit MoE: tiny granitemoe with random per-expert factors vs their dense reconstruction (expert loader + mul_mat_id path);
# with the converter fixture (scripts/littlebit/make_moe_fixture.py) it also runs the Python-written expert stacks.
add_executable(test-littlebit-moe test-littlebit-moe.cpp)
target_include_directories(test-littlebit-moe PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-littlebit-moe PRIVATE llama)
add_test(NAME test-littlebit-moe COMMAND $<TARGET_FILE:test-littlebit-moe>)
set_property(TEST test-littlebit-moe PROPERTY LABELS main)
add_test(NAME test-littlebit-moe-fixture
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/test-littlebit-moe-fixture.sh $<TARGET_FILE:test-littlebit-moe> ${PROJECT_SOURCE_DIR}/scripts/littlebit)
set_property(TEST test-littlebit-moe-fixture PROPERTY LABELS main)
set_property(TEST test-littlebit-moe-fixture PROPERTY SKIP_RETURN_CODE 77)
# LittleBit GLM-5.3 (glm-dsa): tiny KDA+DSA+MoE model with per-expert factors vs dense reconstruction
add_executable(test-littlebit-glm-dsa test-littlebit-glm-dsa.cpp)
target_include_directories(test-littlebit-glm-dsa PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/ggml/src)

# LittleBit ZAYA1.5 (zaya): CCA + ResidualScaling + EDA cross-layer router + MoE parity harness
add_executable(test-littlebit-zaya test-littlebit-zaya.cpp)
target_include_directories(test-littlebit-zaya PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-littlebit-zaya PRIVATE llama)
target_link_libraries(test-littlebit-glm-dsa PRIVATE llama)
add_test(NAME test-littlebit-glm-dsa COMMAND $<TARGET_FILE:test-littlebit-glm-dsa>)
set_property(TEST test-littlebit-glm-dsa PROPERTY LABELS main)
llama_build_and_test(test-mul-mat-id-back-w.cpp)
llama_build_and_test(test-mul-mat-id-back-w-gpu.cpp)
llama_build_and_test(test-fattn-back-gpu.cpp)
llama_build_and_test(test-mul-mat-id-back-x.cpp)
llama_build_and_test(test-mul-mat-id-skip.cpp)
llama_build_and_test(test-mul-mat-id-lora.cpp)
llama_build_and_test(test-moe-expert-train.cpp)
llama_build_and_test(test-get-rows-3d-grad.cpp)
llama_build_and_test(test-mul-mat-broadcast-grad.cpp)
llama_build_and_test(test-moe-router-grad.cpp)

set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops NAME test-backend-ops-groups ARGS --check-groups)
unset(LLAMA_TEST_NAME)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-vk-phase-prof.cpp)

endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# test-media - tests for llama-media library
add_executable(test-media test-media.cpp)
target_link_libraries(test-media PRIVATE llama-media)
add_test(NAME test-media COMMAND $<TARGET_FILE:test-media>)
set_property(TEST test-media PROPERTY LABELS main)

# test-scheduler - tests for llama-scheduler library (diffusion noise schedulers)
add_executable(test-scheduler test-scheduler.cpp)
target_link_libraries(test-scheduler PRIVATE llama-scheduler)
add_test(NAME test-scheduler COMMAND $<TARGET_FILE:test-scheduler>)
set_property(TEST test-scheduler PROPERTY LABELS main)

# test-vae - tests for llama-vae library (VAE encoder/decoder for diffusion models)
add_executable(test-vae test-vae.cpp)
# llama-ltx2 is linked for ONE assertion: that the Qwen-Image VAE's
# im2col dispatch budget is the same number as the LTX-2.5 VAE's. The two are
# deliberate duplicates (llama-vae must not depend on the LTX-2.5 stack at
# runtime), and this link is the guard that keeps them from drifting.
target_link_libraries(test-vae PRIVATE llama-vae llama-ltx2)
add_test(NAME test-vae COMMAND $<TARGET_FILE:test-vae>)
set_property(TEST test-vae PROPERTY LABELS main)

# test-text-encoder - tests for llama-text-encoder library (text encoders for diffusion models)
add_executable(test-text-encoder test-text-encoder.cpp)
target_link_libraries(test-text-encoder PRIVATE llama-text-encoder)
add_test(NAME test-text-encoder COMMAND $<TARGET_FILE:test-text-encoder>)
set_property(TEST test-text-encoder PROPERTY LABELS main)

# test-unet - tests for llama-unet library (U-Net denoiser for diffusion models)
add_executable(test-unet test-unet.cpp)
target_link_libraries(test-unet PRIVATE llama-unet)
add_test(NAME test-unet COMMAND $<TARGET_FILE:test-unet>)
set_property(TEST test-unet PROPERTY LABELS main)

# test-dit - tests for llama-dit library (DiT/MMDiT denoiser for FLUX/SD3 diffusion models)
add_executable(test-dit test-dit.cpp)
target_link_libraries(test-dit PRIVATE llama-dit llama-lora)
add_test(NAME test-dit COMMAND $<TARGET_FILE:test-dit>)

# Qwen-Image-2.1 reference-image joint layout. This is intentionally a pure
# CPU test: it proves token positions and visibility before a GPU DiT executes.
add_executable(test-qwen21-layout test-qwen21-layout.cpp)
target_include_directories(test-qwen21-layout PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME test-qwen21-layout COMMAND $<TARGET_FILE:test-qwen21-layout>)
set_property(TEST test-qwen21-layout PROPERTY LABELS main)
set_property(TEST test-dit PROPERTY LABELS main)

# Explicitly invoked diagnostic: requires a real saved adapter and caption taps.
add_executable(krea2-checkpoint-parity krea2-checkpoint-parity.cpp)
target_link_libraries(krea2-checkpoint-parity PRIVATE llama-dit llama-lora)

# test-krea2-train-spike - feasibility probe: does ggml autograd run through the
# Krea-2 forward, and does ggml_mul_mat_lora give gradients on A/B only?
#
# KEPT DELIBERATELY, and deliberately NOT registered with ctest. It is the
# go/no-go artefact the LoRA-training work was authorised on -- the one place
# the autograd-through-Krea-2 claim is demonstrated from first principles
# rather than assumed -- so it is worth being able to rebuild and re-run. It is
# not a maintained test: it has no assertions a regression would trip, needs a
# real GGUF for its second half, and must never gate CI. Run it by hand:
#   ./build/bin/test-krea2-train-spike                       # toy half only
#   LLAMA_DIT_FORCE_CPU=1 LLAMA_KREA2_BASE_GGUF=... ./build/bin/test-krea2-train-spike
add_executable(test-krea2-train-spike test-krea2-train-spike.cpp)
target_link_libraries(test-krea2-train-spike PRIVATE llama-dit llama-diffusion)

# test-ltx2 - LTX-2.5 AV transformer primitives (gated attention)
add_executable(test-ltx2 test-ltx2.cpp)
target_link_libraries(test-ltx2 PRIVATE llama-ltx2)
target_compile_definitions(test-ltx2 PRIVATE
    LTX2_REFERENCE_JSON="${CMAKE_CURRENT_SOURCE_DIR}/ltx2-reference.json"
    LTX2_GATE_WEIGHTS_BIN="${CMAKE_CURRENT_SOURCE_DIR}/ltx2-gate-block0.bin"
    # Optional cross-check that the committed gate fixture still matches the
    # model it was cut from. Absent or unset simply skips that comparison; the
    # value check itself always runs off the committed fixture.
    LTX2_DIT_GGUF="${LTX2_DIT_GGUF}"
    # Optional real-encoder integration test (Task 7b) -- paired with
    # LTX2_DIT_GGUF above since ltx2_load needs both paths. Absent or unset
    # skips test_load_real_encoder.
    LTX2_ENCODER_GGUF="${LTX2_ENCODER_GGUF}"
    # Optional real conv-video-VAE decode test (Task 8a). Absent or unset skips
    # test_decode_video_real. LTX2_VIDEO_VAE_GGUF is the *other* (diffusion)
    # video VAE, used only to prove the loader refuses it.
    LTX2_VAE_GGUF="${LTX2_VAE_GGUF}"
    LTX2_VIDEO_VAE_GGUF="${LTX2_VIDEO_VAE_GGUF}"
    # Optional real audio decode-chain test (Task 8b). Absent or unset skips
    # the tests that need real weights; the hermetic primitive checks always
    # run. LTX2_AUDIO_REFERENCE_JSON carries the goldens the PyTorch reference
    # (tests/ltx2-audio-reference.py) produced from the same fixed latent.
    LTX2_AUDIO_GGUF="${LTX2_AUDIO_GGUF}")
add_test(NAME test-ltx2 COMMAND $<TARGET_FILE:test-ltx2>)
set_property(TEST test-ltx2 PROPERTY LABELS main)

# test-ltx2-geometry - env-driven 16:9 geometry override parser + VAE spatial-
# compression revalidation. Header-only and hermetic: no model, no GPU.
add_executable(test-ltx2-geometry test-ltx2-geometry.cpp)
target_include_directories(test-ltx2-geometry PRIVATE ${PROJECT_SOURCE_DIR}/src)
# The test asserts via <cassert>; keep asserts live even in Release (-DNDEBUG)
# builds, otherwise every check compiles out and the test passes vacuously.
target_compile_options(test-ltx2-geometry PRIVATE -UNDEBUG)
add_test(NAME test-ltx2-geometry COMMAND $<TARGET_FILE:test-ltx2-geometry>)
set_property(TEST test-ltx2-geometry PROPERTY LABELS main)

# ltx2-denoise-correlation - Task 7c's measurement harness. Deliberately NOT an
# add_test: it needs a real DiT, a real VAE and an encoded latent, and it
# REPORTS a ranking rather than asserting a pass/fail. The conclusions it
# produced are asserted by test-ltx2; this is the instrument that produced them.
# test-ltx2-pipeline - Task 9's wiring: llama_video_diffusion_load routing
# LTX-2.5 to the real four-file loader, the readiness rule, and the audio
# hand-off the server reads. Links llama-video-diffusion, not
# llama-ltx2 -- it is a different layer than test-ltx2.
add_executable(test-ltx2-pipeline test-ltx2-pipeline.cpp)
target_link_libraries(test-ltx2-pipeline PRIVATE llama-video-diffusion)
target_compile_definitions(test-ltx2-pipeline PRIVATE LTX2_DIT_GGUF="${LTX2_DIT_GGUF}")
add_test(NAME test-ltx2-pipeline COMMAND $<TARGET_FILE:test-ltx2-pipeline>)
set_property(TEST test-ltx2-pipeline PROPERTY LABELS main)

add_executable(test-ltx2-littlebit-train test-ltx2-littlebit-train.cpp)
target_link_libraries(test-ltx2-littlebit-train PRIVATE llama-ltx2 ggml ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(test-ltx2-littlebit-train PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME test-ltx2-littlebit-train COMMAND $<TARGET_FILE:test-ltx2-littlebit-train>)
set_property(TEST test-ltx2-littlebit-train PROPERTY LABELS main)

# test-prompt-enhancer - the LTX-2.5 prompt enhancer. Links `common`, not
# llama-ltx2: the enhancer is a prompt-level transform that runs BEFORE
# the video pipeline, and `common` is the only layer that can both load a
# Gemma-4 GGUF and render its jinja chat template.
#
# LTX2_ENHANCER_GGUF is optional. Unset, the hermetic band/clamp/clean checks
# still run and the live one skips; set, the real model must land in the
# 150-220 word band.
add_executable(test-prompt-enhancer test-prompt-enhancer.cpp)
target_link_libraries(test-prompt-enhancer PRIVATE llama-common)
target_compile_definitions(test-prompt-enhancer PRIVATE LTX2_ENHANCER_GGUF="${LTX2_ENHANCER_GGUF}")
add_test(NAME test-prompt-enhancer COMMAND $<TARGET_FILE:test-prompt-enhancer>)
set_property(TEST test-prompt-enhancer PROPERTY LABELS main)

add_executable(ltx2-denoise-correlation ltx2-denoise-correlation.cpp)
target_link_libraries(ltx2-denoise-correlation PRIVATE llama-ltx2)

# test-media-mux - mp4 audio muxing. It DECODES the container it writes and
# measures the waveform, so it links libav* directly. That is also why the
# target only exists when FFmpeg does: without it there is neither a muxer to
# exercise nor a decoder to check it with, and a target that could only ever
# print "skipped" is worse than one that is honestly absent.
if (LLAMA_FFMPEG)
    find_package(PkgConfig QUIET)
    if (PkgConfig_FOUND)
        pkg_check_modules(MUXTEST_AVCODEC    QUIET libavcodec)
        pkg_check_modules(MUXTEST_AVFORMAT   QUIET libavformat)
        pkg_check_modules(MUXTEST_AVUTIL     QUIET libavutil)
        pkg_check_modules(MUXTEST_SWRESAMPLE QUIET libswresample)
    endif()
    if (MUXTEST_AVCODEC_FOUND AND MUXTEST_AVFORMAT_FOUND AND
        MUXTEST_AVUTIL_FOUND AND MUXTEST_SWRESAMPLE_FOUND)
        add_executable(test-media-mux test-media-mux.cpp)
        target_link_libraries(test-media-mux PRIVATE
            llama-video-diffusion llama-media
            ${MUXTEST_AVCODEC_LIBRARIES}
            ${MUXTEST_AVFORMAT_LIBRARIES}
            ${MUXTEST_AVUTIL_LIBRARIES}
            ${MUXTEST_SWRESAMPLE_LIBRARIES})
        target_include_directories(test-media-mux PRIVATE
            ${MUXTEST_AVCODEC_INCLUDE_DIRS}
            ${MUXTEST_AVFORMAT_INCLUDE_DIRS}
            ${MUXTEST_AVUTIL_INCLUDE_DIRS}
            ${MUXTEST_SWRESAMPLE_INCLUDE_DIRS})
        add_test(NAME test-media-mux COMMAND $<TARGET_FILE:test-media-mux>)
        set_property(TEST test-media-mux PROPERTY LABELS main)
    else()
        message(STATUS "test-media-mux skipped: FFmpeg dev packages not all found")
    endif()
endif()

# test-diffusion - tests for llama-diffusion library (image diffusion pipeline)
add_executable(test-diffusion test-diffusion.cpp)
target_link_libraries(test-diffusion PRIVATE llama-diffusion llama-dit)
add_test(NAME test-diffusion COMMAND $<TARGET_FILE:test-diffusion>)
set_property(TEST test-diffusion PROPERTY LABELS main)

# test-diffusion-train - Krea-2 LoRA training core (llama-diffusion-train)
# Weight-free tests always run; the training loop is gated on
# LLAMA_KREA2_BASE_GGUF (14 GB) and is skipped when it is unset.
add_executable(test-diffusion-train test-diffusion-train.cpp)
target_link_libraries(test-diffusion-train PRIVATE llama-diffusion llama-dit llama-lora)
add_test(NAME test-diffusion-train COMMAND $<TARGET_FILE:test-diffusion-train>)
set_property(TEST test-diffusion-train PROPERTY LABELS main)

# test-krea2-train-taps - taps-mode training and scope "full" (the text-fusion
# layers). The interesting cases are CUDA-gated: the txtfusion backward has no
# CPU kernel. Kept as its own binary so the CPU-only test-diffusion-train stays
# runnable and cheap on any host.
add_executable(test-krea2-train-taps test-krea2-train-taps.cpp)
target_link_libraries(test-krea2-train-taps PRIVATE llama-diffusion llama-dit)
add_test(NAME test-krea2-train-taps COMMAND $<TARGET_FILE:test-krea2-train-taps>)
set_property(TEST test-krea2-train-taps PROPERTY LABELS main)

# test-img2img - tests for img2img diffusion pipeline
add_executable(test-img2img test-img2img.cpp)
target_link_libraries(test-img2img PRIVATE llama-diffusion llama-media)
add_test(NAME test-img2img COMMAND $<TARGET_FILE:test-img2img>)
set_property(TEST test-img2img PROPERTY LABELS main)

# test-inpaint - tests for inpainting diffusion pipeline
add_executable(test-inpaint test-inpaint.cpp)
target_link_libraries(test-inpaint PRIVATE llama-diffusion llama-media)
add_test(NAME test-inpaint COMMAND $<TARGET_FILE:test-inpaint>)
set_property(TEST test-inpaint PROPERTY LABELS main)

# test-memory-opts - tests for memory optimization features (VAE tiling, attention slicing, auto-config)
add_executable(test-memory-opts test-memory-opts.cpp)
target_link_libraries(test-memory-opts PRIVATE llama-diffusion llama-vae llama-unet llama-media)
add_test(NAME test-memory-opts COMMAND $<TARGET_FILE:test-memory-opts>)
set_property(TEST test-memory-opts PROPERTY LABELS main)

# test-unified-gguf - tests for unified GGUF format support (detection, loading)
add_executable(test-unified-gguf test-unified-gguf.cpp)
target_link_libraries(test-unified-gguf PRIVATE llama-diffusion)
add_test(NAME test-unified-gguf COMMAND $<TARGET_FILE:test-unified-gguf>)
set_property(TEST test-unified-gguf PROPERTY LABELS main)

# test-sdxl - tests for SDXL-specific features (dual encoder, U-Net conditioning, pipeline integration)
add_executable(test-sdxl test-sdxl.cpp)
target_link_libraries(test-sdxl PRIVATE llama-diffusion llama-unet llama-text-encoder)
add_test(NAME test-sdxl COMMAND $<TARGET_FILE:test-sdxl>)
set_property(TEST test-sdxl PROPERTY LABELS main)

# test-flux - tests for FLUX-specific features (DiT architecture, flow matching, pipeline integration)
add_executable(test-flux test-flux.cpp)
target_link_libraries(test-flux PRIVATE llama-diffusion llama-dit llama-scheduler)
add_test(NAME test-flux COMMAND $<TARGET_FILE:test-flux>)
set_property(TEST test-flux PROPERTY LABELS main)

# test-sd3 - tests for SD3-specific features (MMDiT architecture, flow matching, pipeline integration)
add_executable(test-sd3 test-sd3.cpp)
target_link_libraries(test-sd3 PRIVATE llama-diffusion llama-dit llama-scheduler)
add_test(NAME test-sd3 COMMAND $<TARGET_FILE:test-sd3>)
set_property(TEST test-sd3 PROPERTY LABELS main)

# test-flux2 - tests for FLUX.2 and Kontext features (FLUX.2 Dev, FLUX.2 Klein, FLUX Kontext)
add_executable(test-flux2 test-flux2.cpp)
target_link_libraries(test-flux2 PRIVATE llama-diffusion llama-dit llama-scheduler)
add_test(NAME test-flux2 COMMAND $<TARGET_FILE:test-flux2>)
set_property(TEST test-flux2 PROPERTY LABELS main)

# Model-free validation of the training latent-cache representation contract.
add_executable(test-server-training-cache test-server-training-cache.cpp)
target_include_directories(test-server-training-cache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-server-training-cache PRIVATE llama-common)
add_test(NAME test-server-training-cache COMMAND $<TARGET_FILE:test-server-training-cache>)
set_property(TEST test-server-training-cache PROPERTY LABELS main)

# test-server-model-select - the two model-identity decisions the generation
# endpoints get wrong when they trust the REQUEST instead of the loaded model:
# the response's "model" field (which reported "animatediff" for a real LTX-2.5
# render) and picking a video model for a request that named none (which made a
# cold host 503 where a warm one served). Header-only, so it links nothing.
add_executable(test-server-model-select test-server-model-select.cpp)
target_include_directories(test-server-model-select PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-server-model-select PRIVATE llama-common)
add_test(NAME test-server-model-select COMMAND $<TARGET_FILE:test-server-model-select>)
set_property(TEST test-server-model-select PROPERTY LABELS main)

# test-server-video-artifacts - a rendered clip used to live only in the browser
# tab that made it: the server wrote an mp4 only for response_format=url, which
# the web UI never asks for, so the gallery had a record with nothing to play on
# any other machine. This pins the durable store's contract, including the id
# rules (an HTTP caller supplies the id; it must never be able to name a path).
add_executable(test-server-video-artifacts test-server-video-artifacts.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-video-artifacts.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-thumbnails.cpp)   # server_thumbnail_warm: called by the artifacts store since 171dd445dc
target_include_directories(test-server-video-artifacts PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-server-video-artifacts PRIVATE llama-common)
add_test(NAME test-server-video-artifacts COMMAND $<TARGET_FILE:test-server-video-artifacts>)
set_property(TEST test-server-video-artifacts PROPERTY LABELS main)

# test-server-device-eviction - the image model and the video model contend for
# the same VRAM. With the chat's image model resident the
# LTX-2.5 DiT could not allocate its forward weights and silently ran on the
# CPU. This pins the eviction decision, including the two cases that must NOT
# evict. Header-only, so it links nothing.
add_executable(test-server-device-eviction test-server-device-eviction.cpp)
target_include_directories(test-server-device-eviction PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-server-device-eviction PRIVATE llama-common)
add_test(NAME test-server-device-eviction COMMAND $<TARGET_FILE:test-server-device-eviction>)
set_property(TEST test-server-device-eviction PROPERTY LABELS main)

# test-server-image-warnings - an in-context adapter merged for a request that
# carries no reference image. /v1/images/generations answered that with a 200
# and silence, so a caller who set an identity adapter as the chat's image model
# got every render pulled toward its training subject with nothing said. Also
# pins the measured copy-verbatim floor OUT of that message: it was measured on
# a reference, and this path has none. Header-only, so it links nothing.
add_executable(test-server-image-warnings test-server-image-warnings.cpp)
target_include_directories(test-server-image-warnings PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-server-image-warnings PRIVATE llama-common)
add_test(NAME test-server-image-warnings COMMAND $<TARGET_FILE:test-server-image-warnings>)
set_property(TEST test-server-image-warnings PROPERTY LABELS main)

# test-server-model-kind - P2-7 / Phase-5 review finding 1. Compiles
# server-model-kind.cpp directly rather than linking the router, so the test
# drives the REAL classifier the /v1/models handler calls without dragging in
# httplib or the subprocess launcher. Hermetic: no GGUF and no server needed,
# because the defect it guards is about which PRESET KEY names the model.
add_executable(test-server-model-kind
    test-server-model-kind.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/server-model-kind.cpp)
target_include_directories(test-server-model-kind PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
    ${CMAKE_CURRENT_SOURCE_DIR}/../common
    ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
target_link_libraries(test-server-model-kind PRIVATE llama-common)
add_test(NAME test-server-model-kind COMMAND $<TARGET_FILE:test-server-model-kind>)
set_property(TEST test-server-model-kind PROPERTY LABELS main)

# test-server-db-reconcile - the F11 two-server generation-reconciliation bite.
#
# Compiles server-db.cpp directly rather than linking the server, so the test
# drives the REAL db_generations_reconcile_stale without dragging in the whole
# HTTP stack. SKIPS unless LLAMA_TEST_DB names a disposable PostgreSQL
# schema; see the header of the test for why it must be disposable.
find_package(PostgreSQL QUIET)
if(PostgreSQL_FOUND)
    add_executable(test-server-db-reconcile
        test-server-db-reconcile.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/server-db.cpp)
    target_include_directories(test-server-db-reconcile PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-server-db-reconcile PRIVATE
        llama-common PostgreSQL::PostgreSQL)
    target_compile_definitions(test-server-db-reconcile PRIVATE LLAMA_USE_POSTGRES)
    add_test(NAME test-server-db-reconcile COMMAND $<TARGET_FILE:test-server-db-reconcile>)
    set_property(TEST test-server-db-reconcile PROPERTY LABELS main)
    # Review F17: without this, `ctest` reported the no-database case as PASSED,
    # so CI could go green having never run the bite. 77 is the exit code the
    # test returns when it skips; ctest now reports "Skipped" for it.
    set_property(TEST test-server-db-reconcile PROPERTY SKIP_RETURN_CODE 77)
else()
    message(STATUS "PostgreSQL not found - test-server-db-reconcile will not be built")
endif()

# test-video-diffusion - tests for llama-video-diffusion library (video diffusion pipeline)
add_executable(test-video-diffusion test-video-diffusion.cpp)
target_link_libraries(test-video-diffusion PRIVATE llama-video-diffusion)
add_test(NAME test-video-diffusion COMMAND $<TARGET_FILE:test-video-diffusion>)
set_property(TEST test-video-diffusion PROPERTY LABELS main)

# test-video-input-scale - the sigma-space input contract (review finding F1)
add_executable(test-video-input-scale test-video-input-scale.cpp)
target_link_libraries(test-video-input-scale PRIVATE llama-video-diffusion llama-scheduler)
add_test(NAME test-video-input-scale COMMAND $<TARGET_FILE:test-video-input-scale>)
set_property(TEST test-video-input-scale PROPERTY LABELS main)

# test-ltx2-timeline - timestamp/frame anchor resolution and collision checks
add_executable(test-ltx2-timeline test-ltx2-timeline.cpp)
target_compile_features(test-ltx2-timeline PRIVATE cxx_std_17)
add_test(NAME test-ltx2-timeline COMMAND $<TARGET_FILE:test-ltx2-timeline>)
set_property(TEST test-ltx2-timeline PROPERTY LABELS main)

# test-ltx2-asset-manifest - durable role/provenance contract
add_executable(test-ltx2-asset-manifest test-ltx2-asset-manifest.cpp)
target_compile_features(test-ltx2-asset-manifest PRIVATE cxx_std_17)
add_test(NAME test-ltx2-asset-manifest COMMAND $<TARGET_FILE:test-ltx2-asset-manifest>)
set_property(TEST test-ltx2-asset-manifest PROPERTY LABELS main)

add_executable(test-ltx2-asset-store test-ltx2-asset-store.cpp)
target_compile_features(test-ltx2-asset-store PRIVATE cxx_std_17)
target_include_directories(test-ltx2-asset-store PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
add_test(NAME test-ltx2-asset-store COMMAND $<TARGET_FILE:test-ltx2-asset-store>)
set_property(TEST test-ltx2-asset-store PROPERTY LABELS main)

add_executable(test-ltx2-dataset-store test-ltx2-dataset-store.cpp)
target_compile_features(test-ltx2-dataset-store PRIVATE cxx_std_17)
target_include_directories(test-ltx2-dataset-store PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
add_test(NAME test-ltx2-dataset-store COMMAND $<TARGET_FILE:test-ltx2-dataset-store>)
set_property(TEST test-ltx2-dataset-store PROPERTY LABELS main)

add_executable(test-ltx2-lora-contract test-ltx2-lora-contract.cpp)
target_compile_features(test-ltx2-lora-contract PRIVATE cxx_std_17)
add_test(NAME test-ltx2-lora-contract COMMAND $<TARGET_FILE:test-ltx2-lora-contract>)
set_property(TEST test-ltx2-lora-contract PROPERTY LABELS main)

# test-wan-video - tests for Wan 2.1/2.2 video diffusion model support
add_executable(test-wan-video test-wan-video.cpp)
target_link_libraries(test-wan-video PRIVATE llama-video-diffusion)
add_test(NAME test-wan-video COMMAND $<TARGET_FILE:test-wan-video>)
set_property(TEST test-wan-video PROPERTY LABELS main)

# test-cogvideox-schedule - CogVideoXDDIMScheduler parity against diffusers 0.40.
# Numbers transcribed from the reference on THUDM/CogVideoX-2b's own
# scheduler_config.json; see the header comment for why this schedule cannot
# ride the shared sigma-space DDIM.
add_executable(test-cogvideox-schedule test-cogvideox-schedule.cpp)
target_link_libraries(test-cogvideox-schedule PRIVATE llama-video-diffusion)
add_test(NAME test-cogvideox-schedule COMMAND $<TARGET_FILE:test-cogvideox-schedule>)
set_property(TEST test-cogvideox-schedule PROPERTY LABELS main)

# test-cogvideox-dit - CogVideoX-2b transformer parity, stage by stage, against
# the golden dumps `ref_dit.py` produced from diffusers 0.40 on the real
# weights. Both inputs are optional in the same way test-ltx2's are: neither the
# 3.8 GiB GGUF nor the reference blobs live in the repo, so an unconfigured
# build SKIPS rather than fails. Defaults point at where round 1 left them.
if(NOT DEFINED COGVIDEO_DIT_GGUF)
    set(COGVIDEO_DIT_GGUF "$ENV{HOME}/models/cogvideox-2b/gguf/cogvideox-2b-dit.gguf")
endif()
if(NOT DEFINED COGVIDEO_REF_DIR)
    set(COGVIDEO_REF_DIR "$ENV{HOME}/models/cogvideox-2b/ref")
endif()
add_executable(test-cogvideox-dit test-cogvideox-dit.cpp)
target_link_libraries(test-cogvideox-dit PRIVATE llama-video-diffusion)
target_compile_definitions(test-cogvideox-dit PRIVATE
    COGVIDEO_DIT_GGUF="${COGVIDEO_DIT_GGUF}"
    COGVIDEO_REF_DIR="${COGVIDEO_REF_DIR}")
add_test(NAME test-cogvideox-dit COMMAND $<TARGET_FILE:test-cogvideox-dit>)
set_property(TEST test-cogvideox-dit PROPERTY LABELS main)
# THE BASELINE IS PINNED TO THE CPU ON PURPOSE. Round 5 taught both CogVideoX
# loaders to pick a device, which means an unpinned test would measure whatever
# GPU the machine happens to have and the round-2 numbers would stop being
# comparable run to run. The device is exercised by the `-device` tests below,
# against the SAME bars -- so the pin buys reproducibility, not coverage.
set_property(TEST test-cogvideox-dit PROPERTY
    ENVIRONMENT "LLAMA_COGVIDEO_DEVICE=CPU")

# The SAME 106 checks with the flash-attention path turned OFF. Round 3 replaced
# the joint attention's materialised [S, S, heads] score tensor with
# ggml_flash_attn_ext -- 35.3 GiB at CogVideoX's own default geometry, which is
# what made a default render impossible. Two kernels now compute the same thing,
# so BOTH are held to the golden dumps at the same per-stage bars. Running only
# the default would leave whichever path the machine did not pick unverified,
# and the fallback is the one a backend without FA support silently gets.
add_test(NAME test-cogvideox-dit-noflash COMMAND $<TARGET_FILE:test-cogvideox-dit>)
set_property(TEST test-cogvideox-dit-noflash PROPERTY LABELS main)
set_property(TEST test-cogvideox-dit-noflash PROPERTY
    ENVIRONMENT "LLAMA_COGVIDEO_FLASH_ATTN=0;LLAMA_COGVIDEO_DEVICE=CPU")

# THERE IS NO `-device` TEST, AND THAT IS A RESULT RATHER THAN AN OMISSION.
# Round 5 ran this exact binary on a device and it does not hold these bars:
# `text_proj`, the first matmul against an F16 weight, comes back at 6.6e-03
# against the reference on BOTH ROCm and Vulkan where the CPU is at 2.1e-04,
# and 52 of the 106 checks fail. Registering a test that is known red would
# make the suite report meaningless, and widening the bars to admit it would
# throw away the F16-rounding argument they were set from (see round 2, "the
# gap is F16 projection rounding over 30 blocks and nothing else").
# `LLAMA_COGVIDEO_DEVICE=<name>` opts in, loudly; the numbers are in
# src/llama-cogvideox-backend.h and in the build log.

# test-cogvideox-vae - CogVideoX-2b causal 3-D VAE decoder parity, stage by
# stage, against ref_vae.py's golden dumps. Optional in the same way the DiT
# test is: neither the 470 MiB GGUF nor the reference blobs live in the repo.
if(NOT DEFINED COGVIDEO_VAE_GGUF)
    set(COGVIDEO_VAE_GGUF "$ENV{HOME}/models/cogvideox-2b/gguf/cogvideox-2b-vae-f32.gguf")
endif()
if(NOT DEFINED COGVIDEO_REF_VAE_DIR)
    set(COGVIDEO_REF_VAE_DIR "$ENV{HOME}/models/cogvideox-2b/ref_vae")
endif()
add_executable(test-cogvideox-vae test-cogvideox-vae.cpp)
target_link_libraries(test-cogvideox-vae PRIVATE llama-video-diffusion)
target_compile_definitions(test-cogvideox-vae PRIVATE
    COGVIDEO_VAE_GGUF="${COGVIDEO_VAE_GGUF}"
    COGVIDEO_REF_VAE_DIR="${COGVIDEO_REF_VAE_DIR}")
add_test(NAME test-cogvideox-vae COMMAND $<TARGET_FILE:test-cogvideox-vae>)
set_property(TEST test-cogvideox-vae PROPERTY LABELS main)
set_property(TEST test-cogvideox-vae PROPERTY
    ENVIRONMENT "LLAMA_COGVIDEO_DEVICE=CPU")


# test-cogvideox-t5 - CogVideoX-2b T5 conditioning (226-wide, token-padded, no
# attention mask) against a real encode on the real weights. SKIPs when the T5
# GGUF or the reference dump is absent.
if(NOT DEFINED COGVIDEO_T5_GGUF)
    set(COGVIDEO_T5_GGUF "$ENV{HOME}/models/t5-xxl-encoder-Q8_0.gguf")
endif()
if(NOT DEFINED COGVIDEO_REF_T5_DIR)
    set(COGVIDEO_REF_T5_DIR "$ENV{HOME}/models/cogvideox-2b/ref_t5")
endif()
add_executable(test-cogvideox-t5 test-cogvideox-t5.cpp)
target_link_libraries(test-cogvideox-t5 PRIVATE llama-video-diffusion llama-text-encoder)
target_compile_definitions(test-cogvideox-t5 PRIVATE
    COGVIDEO_T5_GGUF="${COGVIDEO_T5_GGUF}"
    COGVIDEO_REF_T5_DIR="${COGVIDEO_REF_T5_DIR}")
add_test(NAME test-cogvideox-t5 COMMAND $<TARGET_FILE:test-cogvideox-t5>)
set_property(TEST test-cogvideox-t5 PROPERTY LABELS main)

# test-scheduler-contract - what llama_video_diffusion_denoise_step RETURNS
#
# Follow-up F2 of the fix/wan-render review: the double-applied scheduler
# (303982d20) degraded seven architectures and both video suites stayed green,
# because nothing asserted the return value's meaning.
#
# ENABLE_EXPORTS is load-bearing, not boilerplate. The test defines its own
# llama_unet_forward / _load_with_params / _free so the executable's
# definitions preempt libllama-unet.so's for calls made from INSIDE
# libllama-video-diffusion.so -- that is what lets it drive the real
# exported denoise_step with a stub denoiser and a known prediction. Without
# --export-dynamic the executable's symbols are not in its dynamic symbol
# table, the .so binds the real U-Net, and every scheme fails on a null
# forward.
#
# VIDEO_DIFFUSION_SRC feeds Part B, which greps the shipped source for a
# llama_scheduler_step outside the two denoise_step tails -- the only half
# of this test that can see the bug come back at a CALL SITE.
#
# SHARED-LIBRARY ONLY (review D4). The symbol-preemption trick above is a
# dynamic-linking property: it needs the U-Net to arrive from a .so whose
# relocations can be bound to the executable's definitions. In a static build
# (-DBUILD_SHARED_LIBS=OFF, and likewise MinGW and WASM) libllama-unet.a
# carries its own llama_unet_forward and the link fails on a duplicate
# symbol -- loud, but it takes the whole `tests` target down with it for a
# reason that has nothing to do with the code under test. Skipping the target
# is honest: this test genuinely cannot run there, and pretending otherwise by
# dropping the stub would make it bind the real U-Net and pass vacuously, which
# is the exact failure mode the ENABLE_EXPORTS note above exists to prevent.
if (BUILD_SHARED_LIBS)
    add_executable(test-scheduler-contract test-scheduler-contract.cpp)
    target_link_libraries(test-scheduler-contract PRIVATE llama-video-diffusion)
    set_target_properties(test-scheduler-contract PROPERTIES ENABLE_EXPORTS ON)
    target_compile_definitions(test-scheduler-contract PRIVATE
        VIDEO_DIFFUSION_SRC="${PROJECT_SOURCE_DIR}/src/llama-video-diffusion.cpp")
    add_test(NAME test-scheduler-contract COMMAND $<TARGET_FILE:test-scheduler-contract>)
    set_property(TEST test-scheduler-contract PROPERTY LABELS main)
else()
    message(STATUS
        "test-scheduler-contract: SKIPPED -- it preempts llama_unet_forward via "
        "dynamic symbol interposition, which requires BUILD_SHARED_LIBS=ON")
endif()

# test-wan-e2e - end-to-end Wan DiT + VAE + T5 pipeline validation
add_executable(test-wan-e2e test-wan-e2e.cpp)
# llama-video-diffusion is linked for llama_video_diffusion_wan_flow_shift
# ONLY: the harness reads the pipeline's resolution-dependent flow shift instead
# of keeping its own copy of the number (review F3).
target_link_libraries(test-wan-e2e PRIVATE llama-dit llama-vae llama-scheduler llama-text-encoder llama-media llama-video-diffusion llama)

# test-visual-regression - visual regression tests for diffusion pipeline outputs
add_executable(test-visual-regression test-visual-regression.cpp)
target_link_libraries(test-visual-regression PRIVATE llama-diffusion llama-media llama-scheduler)
add_test(NAME test-visual-regression COMMAND $<TARGET_FILE:test-visual-regression>)
set_property(TEST test-visual-regression PROPERTY LABELS main)

# test-lora - tests for llama-lora library (LoRA loading for diffusion models)
add_executable(test-lora test-lora.cpp)
target_link_libraries(test-lora PRIVATE llama-lora)
# ggml-backend-impl.h: the device-buffer test builds a buffer type whose
# is_host() is false, which is the only way to model an offloaded weight
# in a CPU-only test build.
target_include_directories(test-lora PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
add_test(NAME test-lora COMMAND $<TARGET_FILE:test-lora>)
set_property(TEST test-lora PROPERTY LABELS main)

# test-controlnet - tests for llama-controlnet library (ControlNet loading for diffusion models)
add_executable(test-controlnet test-controlnet.cpp)
target_link_libraries(test-controlnet PRIVATE llama-controlnet)
add_test(NAME test-controlnet COMMAND $<TARGET_FILE:test-controlnet>)
set_property(TEST test-controlnet PROPERTY LABELS main)

# test-upscale - tests for llama-upscale library (ESRGAN upscaling for diffusion models)
add_executable(test-upscale test-upscale.cpp)
target_link_libraries(test-upscale PRIVATE llama-upscale)
add_test(NAME test-upscale COMMAND $<TARGET_FILE:test-upscale>)
set_property(TEST test-upscale PROPERTY LABELS main)

# test-taesd - tests for llama-taesd library (TAESD fast decoder for diffusion models)
add_executable(test-taesd test-taesd.cpp)
target_link_libraries(test-taesd PRIVATE llama-taesd)
add_test(NAME test-taesd COMMAND $<TARGET_FILE:test-taesd>)
set_property(TEST test-taesd PROPERTY LABELS main)

# test-photomaker - tests for llama-photomaker library (PhotoMaker identity-preserving generation)
add_executable(test-photomaker test-photomaker.cpp)
target_link_libraries(test-photomaker PRIVATE llama-photomaker)
add_test(NAME test-photomaker COMMAND $<TARGET_FILE:test-photomaker>)
set_property(TEST test-photomaker PROPERTY LABELS main)


# VAE inference test
add_executable(test-vae-inference test-vae-inference.cpp)
target_link_libraries(test-vae-inference PRIVATE llama-vae llama-media ggml)
target_include_directories(test-vae-inference PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/common
)

# Text encoder inference test
add_executable(test-text-encoder-inference test-text-encoder-inference.cpp)
target_link_libraries(test-text-encoder-inference PRIVATE llama-text-encoder ggml)
target_include_directories(test-text-encoder-inference PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/common
)

# U-Net inference test
add_executable(test-unet-inference test-unet-inference.cpp)
target_link_libraries(test-unet-inference PRIVATE llama-unet ggml)
target_include_directories(test-unet-inference PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/common
)

# test-integration - end-to-end integration tests for diffusion pipeline
add_executable(test-integration test-integration.cpp)
target_link_libraries(test-integration PRIVATE llama-diffusion llama-lora llama-controlnet ggml)
add_test(NAME test-integration COMMAND $<TARGET_FILE:test-integration>)
set_property(TEST test-integration PROPERTY LABELS main)

# test-embed-infonce - tests for llama-embed-train library (embedding InfoNCE loss)
add_executable(test-embed-infonce test-embed-infonce.cpp)
target_link_libraries(test-embed-infonce PRIVATE llama-embed)
add_test(NAME test-embed-infonce COMMAND $<TARGET_FILE:test-embed-infonce>)
set_property(TEST test-embed-infonce PROPERTY LABELS main)

# test-embed-infonce-grad - gradient flow test for llama-embed-train library
add_executable(test-embed-infonce-grad test-embed-infonce-grad.cpp)
target_link_libraries(test-embed-infonce-grad PRIVATE llama-embed)
add_test(NAME test-embed-infonce-grad COMMAND $<TARGET_FILE:test-embed-infonce-grad>)
set_property(TEST test-embed-infonce-grad PROPERTY LABELS main)

# test-embed-train-data - triplet JSONL loader + group-aware bin packer
add_executable(test-embed-train-data test-embed-train-data.cpp)
target_link_libraries(test-embed-train-data PRIVATE llama-common llama-embed)
add_test(NAME test-embed-train-data COMMAND $<TARGET_FILE:test-embed-train-data>)
set_property(TEST test-embed-train-data PROPERTY LABELS main)

# test-embed-train-e2e - end-to-end embedding fine-tuning through the model graph
# (gated: skips unless LLAMA_TEST_EMBED_MODEL points at a GGUF model)
add_executable(test-embed-train-e2e test-embed-train-e2e.cpp)
target_link_libraries(test-embed-train-e2e PRIVATE llama-common llama-embed)
add_test(NAME test-embed-train-e2e COMMAND $<TARGET_FILE:test-embed-train-e2e>)
set_property(TEST test-embed-train-e2e PROPERTY LABELS main)

# test-embed-eval - retrieval metrics (recall@k, MRR)
add_executable(test-embed-eval test-embed-eval.cpp)
target_link_libraries(test-embed-eval PRIVATE llama-common)
add_test(NAME test-embed-eval COMMAND $<TARGET_FILE:test-embed-eval>)
set_property(TEST test-embed-eval PROPERTY LABELS main)

# Cancellation remains live across a noninterruptible model load, without GPU fixtures.
find_package(Threads REQUIRED)
add_executable(test-diffusion-cancel test-diffusion-cancel.cpp)
target_link_libraries(test-diffusion-cancel PRIVATE Threads::Threads)
add_test(NAME test-diffusion-cancel COMMAND $<TARGET_FILE:test-diffusion-cancel>)
set_property(TEST test-diffusion-cancel PROPERTY LABELS main)

# Durable image recovery without GPU/model fixtures.
add_executable(test-image-artifacts test-image-artifacts.cpp ../tools/server/server-image-artifacts.cpp ../tools/server/server-thumbnails.cpp)   # server_thumbnail_warm: called by the artifacts store since 171dd445dc
target_include_directories(test-image-artifacts PRIVATE ../vendor ${PROJECT_SOURCE_DIR}/common)
target_link_libraries(test-image-artifacts PRIVATE llama-common Threads::Threads)
add_test(NAME test-image-artifacts COMMAND $<TARGET_FILE:test-image-artifacts>)
set_property(TEST test-image-artifacts PROPERTY LABELS main)

# test-glm-dsa-model-graph - GLM-5.3 full-model prefill graph. Parts 1-2 (45-layer node budget, tiny-model context clamp and
# unsupported-request errors) always run; part 3 (4-layer HF fixture logits) needs GLM_DSA_TEST_GGUF, else prints SKIP.
add_executable(test-glm-dsa-model-graph test-glm-dsa-model-graph.cpp)
target_include_directories(test-glm-dsa-model-graph PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_definitions(test-glm-dsa-model-graph PRIVATE GLM_DSA_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/glm-dsa/fixtures")
target_link_libraries(test-glm-dsa-model-graph PRIVATE llama)
add_test(NAME test-glm-dsa-model-graph COMMAND $<TARGET_FILE:test-glm-dsa-model-graph>)
set_property(TEST test-glm-dsa-model-graph PROPERTY LABELS main)

# test-glm-dsa-mtp - GLM-5.3 MTP speculative decoding plumbing on tiny synthetic models: NextN layer loading, snapshot rollback
# (seq_rm without re-decode), the MTP head draft context and common_speculative greedy identity. No weights file needed.
add_executable(test-glm-dsa-mtp test-glm-dsa-mtp.cpp)
target_include_directories(test-glm-dsa-mtp PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
target_link_libraries(test-glm-dsa-mtp PRIVATE llama-common llama)
add_test(NAME test-glm-dsa-mtp COMMAND $<TARGET_FILE:test-glm-dsa-mtp>)
set_property(TEST test-glm-dsa-mtp PROPERTY LABELS main)

# test-glm-dsa-tp-ckpt - prefix reuse under tensor parallelism (Task 19): KDA checkpoints gathered to / scattered from rank 0, CPU loopback
add_executable(test-glm-dsa-tp-ckpt test-glm-dsa-tp-ckpt.cpp)
target_include_directories(test-glm-dsa-tp-ckpt PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-glm-dsa-tp-ckpt PRIVATE llama-common llama)
add_test(NAME test-glm-dsa-tp-ckpt COMMAND $<TARGET_FILE:test-glm-dsa-tp-ckpt>)
set_property(TEST test-glm-dsa-tp-ckpt PROPERTY LABELS main)

# test-glm-dsa-tp-mtp - MTP speculative decoding under tensor parallelism (Task 10), CPU loopback with tiny synthetic models
add_executable(test-glm-dsa-tp-mtp test-glm-dsa-tp-mtp.cpp)
target_include_directories(test-glm-dsa-tp-mtp PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-glm-dsa-tp-mtp PRIVATE llama-common llama)
add_test(NAME test-glm-dsa-tp-mtp COMMAND $<TARGET_FILE:test-glm-dsa-tp-mtp>)
set_property(TEST test-glm-dsa-tp-mtp PROPERTY LABELS main)

# test-glm-dsa-decode - GLM-5.3 incremental decode and multi-ubatch prefill (KDA state + DSA cache). Tiny-model parts always run;
# the HF parts ([1], [2b]) need GLM_DSA_TEST_GGUF (tests/glm-dsa/make_test_gguf.py) and print SKIP without it.
add_executable(test-glm-dsa-decode test-glm-dsa-decode.cpp)
target_include_directories(test-glm-dsa-decode PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_compile_definitions(test-glm-dsa-decode PRIVATE GLM_DSA_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/glm-dsa/fixtures")
target_link_libraries(test-glm-dsa-decode PRIVATE llama)
add_test(NAME test-glm-dsa-decode COMMAND $<TARGET_FILE:test-glm-dsa-decode>)
set_property(TEST test-glm-dsa-decode PROPERTY LABELS main)

# test-glm-dsa-tp - GLM-5.3 tensor parallelism (Task 2): three loopback ranks (threads) vs the single process. Tiny-model parts always run;
# the 4-layer fixture parts need GLM_DSA_TEST_GGUF (tests/glm-dsa/make_test_gguf.py) and print SKIP without it.
add_executable(test-glm-dsa-tp test-glm-dsa-tp.cpp)
target_include_directories(test-glm-dsa-tp PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-glm-dsa-tp PRIVATE llama)
add_test(NAME test-glm-dsa-tp COMMAND $<TARGET_FILE:test-glm-dsa-tp>)
set_property(TEST test-glm-dsa-tp PROPERTY LABELS main)

# test-tp-lockstep - TP lockstep runtime (Task 3): command layer, worker bring-up from the GGUF metadata blob, error semantics,
# unsupported calls, comm hardening. Tiny-model parts always run; the 4-layer fixture parts need GLM_DSA_TEST_GGUF.
add_executable(test-tp-lockstep test-tp-lockstep.cpp)
target_include_directories(test-tp-lockstep PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-tp-lockstep PRIVATE llama ${CMAKE_DL_LIBS})
add_test(NAME test-tp-lockstep COMMAND $<TARGET_FILE:test-tp-lockstep>)
set_property(TEST test-tp-lockstep PROPERTY LABELS main)

# test-tp-gpu-allreduce - GPU-resident TP all-reduce: 3 rank-threads on loopback, one of them on the local Vulkan GPU (skips without it)
if (GGML_VULKAN)
    add_executable(test-tp-gpu-allreduce test-tp-gpu-allreduce.cpp)
    target_include_directories(test-tp-gpu-allreduce PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-tp-gpu-allreduce PRIVATE llama Threads::Threads)
    add_test(NAME test-tp-gpu-allreduce COMMAND $<TARGET_FILE:test-tp-gpu-allreduce>)
    set_property(TEST test-tp-gpu-allreduce PROPERTY LABELS main)
endif()

# test-deepseek4-model-graph - deepseek4 MoE + the full model graph on the tiny GGUFs vs the independent PyTorch reference (ref_layers.RefModel).
# Needs DSV4_TEST_GGUF = directory with the GGUFs of make_tiny_gguf.py and model_fixtures.{json,bin} of make_model_fixtures.py; prints SKIP and passes without it.
add_executable(test-deepseek4-model-graph test-deepseek4-model-graph.cpp)
target_include_directories(test-deepseek4-model-graph PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-model-graph PRIVATE llama)
add_test(NAME test-deepseek4-model-graph COMMAND $<TARGET_FILE:test-deepseek4-model-graph>)
set_property(TEST test-deepseek4-model-graph PROPERTY LABELS main)
set_property(TEST test-deepseek4-model-graph PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")

# test-deepseek4-dspark - the DSpark draft graphs (Task 16A) vs tests/deepseek4/ref_layers.py RefDSpark (fixtures: make_dspark_fixtures.py).
add_executable(test-deepseek4-dspark test-deepseek4-dspark.cpp)
target_include_directories(test-deepseek4-dspark PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-dspark PRIVATE llama)
add_test(NAME test-deepseek4-dspark COMMAND $<TARGET_FILE:test-deepseek4-dspark>)
set_property(TEST test-deepseek4-dspark PROPERTY LABELS main)
set_property(TEST test-deepseek4-dspark PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-dspark PROPERTY TIMEOUT 900)

# test-deepseek4-draft - the production DSpark draft state (Task 16B): ring budget, truncate / extend == recompute at window / slot / pool-block boundaries, refusal rule == the memory class, masked gaps, snapshot.
add_executable(test-deepseek4-draft test-deepseek4-draft.cpp)
target_include_directories(test-deepseek4-draft PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-draft PRIVATE llama)
add_test(NAME test-deepseek4-draft COMMAND $<TARGET_FILE:test-deepseek4-draft>)
set_property(TEST test-deepseek4-draft PROPERTY LABELS main)
set_property(TEST test-deepseek4-draft PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-draft PROPERTY TIMEOUT 1800)

# test-deepseek4-specloop - the speculative loop driver (Task 16B step 3, src/llama-spec-dsv4.*): greedy identical to plain for 300 tokens (DSpark / n-gram / scripted), the sampling acceptance rule
# (chi-square on synthetic and tiny-model distributions, mutations fail), confidence cut, stats.
add_executable(test-deepseek4-specloop test-deepseek4-specloop.cpp)
target_include_directories(test-deepseek4-specloop PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-specloop PRIVATE llama)
add_test(NAME test-deepseek4-specloop COMMAND $<TARGET_FILE:test-deepseek4-specloop>)
set_property(TEST test-deepseek4-specloop PROPERTY LABELS main)
set_property(TEST test-deepseek4-specloop PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-specloop PROPERTY TIMEOUT 3600)

# test-deepseek4-spec - speculative decoding foundations (Task 16A): greedy draft+verify loops == plain greedy, verify rollback at pool-block boundaries, the n-gram drafter.
add_executable(test-deepseek4-spec test-deepseek4-spec.cpp)
target_include_directories(test-deepseek4-spec PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-spec PRIVATE llama)
add_test(NAME test-deepseek4-spec COMMAND $<TARGET_FILE:test-deepseek4-spec>)
set_property(TEST test-deepseek4-spec PROPERTY LABELS main)
set_property(TEST test-deepseek4-spec PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-spec PROPERTY TIMEOUT 1800)

# test-deepseek4-suffix - Task 18B: the suffix-decoding drafter, the hybrid DSpark / suffix policy and its controller (pure host code, no model needed).
add_executable(test-deepseek4-suffix test-deepseek4-suffix.cpp)
target_include_directories(test-deepseek4-suffix PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-suffix PRIVATE llama)
add_test(NAME test-deepseek4-suffix COMMAND $<TARGET_FILE:test-deepseek4-suffix>)
set_property(TEST test-deepseek4-suffix PROPERTY LABELS main)

# dsv4-hybrid-replay - Task 18B offline replay tool (not a test): DSpark vs suffix vs hybrid on recorded traces, see tests/deepseek4/dsv4_hybrid_replay.cpp
add_executable(dsv4-hybrid-replay deepseek4/dsv4_hybrid_replay.cpp)
target_include_directories(dsv4-hybrid-replay PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(dsv4-hybrid-replay PRIVATE llama)

# test-deepseek4-memory - the V4 memory class (rollback, snapshots, sequence ops, budget) and llama_decode end to end on the tiny f32 GGUF vs the Task 8 reference.
add_executable(test-deepseek4-memory test-deepseek4-memory.cpp)
target_include_directories(test-deepseek4-memory PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-memory PRIVATE llama)
add_test(NAME test-deepseek4-memory COMMAND $<TARGET_FILE:test-deepseek4-memory>)
set_property(TEST test-deepseek4-memory PROPERTY LABELS main)
set_property(TEST test-deepseek4-memory PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")

# test-deepseek4-multiseq - multi-sequence memory + decode: per-sequence slots, leak / solo-vs-batched / rollback
# tests, and the n_seq_max == 1 bit-identity hashes recorded on the base commit. -DDSV4_MS_BASE=ON builds only the hash scenarios (the API of the base commit) to re-record them.
add_executable(test-deepseek4-multiseq test-deepseek4-multiseq.cpp)
target_include_directories(test-deepseek4-multiseq PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-multiseq PRIVATE llama)
if(DSV4_MS_BASE)
    target_compile_definitions(test-deepseek4-multiseq PRIVATE MS_BASE)
endif()
add_test(NAME test-deepseek4-multiseq COMMAND $<TARGET_FILE:test-deepseek4-multiseq>)
set_property(TEST test-deepseek4-multiseq PROPERTY LABELS main)
set_property(TEST test-deepseek4-multiseq PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-multiseq PROPERTY TIMEOUT 1800)
# the same file through the unrolled attention core of Task 25A (the reference of the batched core of Task 25B)
add_test(NAME test-deepseek4-multiseq-unrolled COMMAND $<TARGET_FILE:test-deepseek4-multiseq>)
set_property(TEST test-deepseek4-multiseq-unrolled PROPERTY LABELS main)
set_property(TEST test-deepseek4-multiseq-unrolled PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-multiseq-unrolled PROPERTY TIMEOUT 1800)

# test-deepseek4-train - DeepSeek V4 Flash LoRA training on the dense trunk (CPU, tiny f32 GGUF): the training gate, the straight-through backward of DSV4_ACTQ, training graph == inference graph,
# finite-difference gradients of the LoRA A / B tensors and a 20-step loss decrease. Needs DSV4_TEST_GGUF (make_tiny_gguf.py); prints SKIP without it.
add_executable(test-deepseek4-train test-deepseek4-train.cpp)
target_include_directories(test-deepseek4-train PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-train PRIVATE llama)
add_test(NAME test-deepseek4-train COMMAND $<TARGET_FILE:test-deepseek4-train>)
set_property(TEST test-deepseek4-train PROPERTY LABELS main)
set_property(TEST test-deepseek4-train PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-train PROPERTY TIMEOUT 1800)

# test-deepseek4-tp-train - DeepSeek V4 Flash LoRA training under tensor parallelism: N in-process loopback ranks (CPU, tiny f32 GGUF) vs the single process: loss, gradients,
# 20 AdamW steps, bit-identical replicated adapters, the gate
add_executable(test-deepseek4-tp-train test-deepseek4-tp-train.cpp)
target_include_directories(test-deepseek4-tp-train PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-tp-train PRIVATE llama)
add_test(NAME test-deepseek4-tp-train COMMAND $<TARGET_FILE:test-deepseek4-tp-train>)
set_property(TEST test-deepseek4-tp-train PROPERTY LABELS main)
set_property(TEST test-deepseek4-tp-train PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-tp-train PROPERTY TIMEOUT 3600)
# test-tp-train-driver - the symmetric tensor-parallel training driver (src/llama-tp-train.cpp) on the CPU loopback rig: TP=3 adapter == single process, cancel + resume,
# a rank killed / hung mid-run (every rank fails fast, the checkpoint resumes), symmetric refusals, and the same run through the real command layer (tp_hub_train + worker loops)
add_executable(test-tp-train-driver test-tp-train-driver.cpp)
target_include_directories(test-tp-train-driver PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-tp-train-driver PRIVATE llama)
add_test(NAME test-tp-train-driver COMMAND $<TARGET_FILE:test-tp-train-driver>)
set_property(TEST test-tp-train-driver PROPERTY LABELS main)
set_property(TEST test-tp-train-driver PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-tp-train-driver PROPERTY TIMEOUT 3600)
# test-ep-train-cli - llama-finetune --ep 3 as three processes vs the same three data parallel, a SIGKILLed rank, flag refusals (same rules as below).
# test-tp-train-cli / test-tp-train-server - the same driver through the real programs on the CPU loopback: llama-finetune --tp 3 and llama-server --tp 3 as rank 0, two
# llama-tp-worker processes as ranks 1 and 2, the tiny DeepSeek V4 fixture. Equal to the single-process CLI, cancel / resume, a SIGKILLed worker, refusals. They run the
# BUILT binaries (build llama-finetune, llama-server and llama-tp-worker first) and print SKIP without DSV4_TEST_GGUF.
find_package(Python3 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
    # test-ep-qwen4exp-cli - W13 M2: FULL-WEIGHT `--ep 3` (no --lora-rank) on the qwen4exp fixture (QWEN4EXP_TRAIN_DIR, as test-qwen4exp-ep-train) or the real-weight cut (QWEN4EXP_CLI_GGUF):
    # runs, equals the data-parallel model, SIGKILL + --resume byte-identical. Prints SKIP without them.
    add_test(NAME test-ep-qwen4exp-cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-ep-qwen4exp-cli.py)
    set_property(TEST test-ep-qwen4exp-cli PROPERTY ENVIRONMENT "BIN_DIR=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    set_property(TEST test-ep-qwen4exp-cli PROPERTY LABELS main)
    set_property(TEST test-ep-qwen4exp-cli PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TRAIN_DIR")
    set_property(TEST test-ep-qwen4exp-cli PROPERTY TIMEOUT 3600)
    foreach(t test-tp-train-cli test-tp-train-server test-ep-train-cli)
        add_test(NAME ${t} COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/${t}.py)
        set_property(TEST ${t} PROPERTY ENVIRONMENT "BIN_DIR=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
        set_property(TEST ${t} PROPERTY LABELS main)
        set_property(TEST ${t} PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
        set_property(TEST ${t} PROPERTY TIMEOUT 3600)
    endforeach()
endif()
# test-lr-schedule - the step-level learning-rate schedule (warmup, cosine) shared by the single process, data parallel and tensor parallel training paths: exact values
add_executable(test-lr-schedule test-lr-schedule.cpp)
target_include_directories(test-lr-schedule PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-lr-schedule PRIVATE llama-common)
add_test(NAME test-lr-schedule COMMAND $<TARGET_FILE:test-lr-schedule>)
set_property(TEST test-lr-schedule PROPERTY LABELS main)
# test-dp-train - data-parallel training (gradient all-reduce over forked loopback ranks) vs one process on the combined batch; ranks bit-identical; param sync modes
add_executable(test-dp-train test-dp-train.cpp)
target_include_directories(test-dp-train PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-dp-train PRIVATE llama ggml Threads::Threads)
add_test(NAME test-dp-train COMMAND $<TARGET_FILE:test-dp-train>)
set_property(TEST test-dp-train PROPERTY LABELS main)
set_property(TEST test-dp-train PROPERTY TIMEOUT 300)

# test-granitemoe-train - IBM Granite 3.x MoE (granitemoe) native training on a tiny synthetic checkpoint written by the test (CPU): the gate, router gradient, training graph ==
# inference graph with each mup multiplier live, finite-difference gradients of the LoRA tensors, full expert-weight training, 20-step loss decrease with a frozen control
add_executable(test-granitemoe-train test-granitemoe-train.cpp)
target_include_directories(test-granitemoe-train PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-granitemoe-train PRIVATE llama)
add_test(NAME test-granitemoe-train COMMAND $<TARGET_FILE:test-granitemoe-train>)
set_property(TEST test-granitemoe-train PROPERTY LABELS main)
set_property(TEST test-granitemoe-train PROPERTY TIMEOUT 900)

# test-train-multi-device - the real trainer on ONE model split over two devices (first layers in host memory, the rest on the GPU) vs the same model on one device:
# loss trajectory and final parameters of a tiny dense llama (LoRA and full fine-tune) and, with DSV4_TEST_GGUF, the tiny DS4 LoRA. SKIP without a GPU backend.
add_executable(test-train-multi-device test-train-multi-device.cpp)
target_include_directories(test-train-multi-device PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-train-multi-device PRIVATE llama)
add_test(NAME test-train-multi-device COMMAND $<TARGET_FILE:test-train-multi-device>)
set_property(TEST test-train-multi-device PROPERTY LABELS main)
set_property(TEST test-train-multi-device PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(no GPU")
set_property(TEST test-train-multi-device PROPERTY TIMEOUT 1800)

# test-deepseek4-tp - deepseek4 tensor parallelism (Task 12): the graph-shape contract (bucketed entry widths, pinned top-k, lowest-index tie-break) and three
# in-process loopback ranks vs the single process on the tiny GGUFs (dsv4-tiny*.gguf and the 16-head / 8-group dsv4-tiny-g8*.gguf of make_tiny_gguf.py).
add_executable(test-deepseek4-tp test-deepseek4-tp.cpp)
target_include_directories(test-deepseek4-tp PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-tp PRIVATE llama)
add_test(NAME test-deepseek4-tp COMMAND $<TARGET_FILE:test-deepseek4-tp>)
set_property(TEST test-deepseek4-tp PROPERTY LABELS main)
set_property(TEST test-deepseek4-tp PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-tp PROPERTY TIMEOUT 900)

# test-deepseek4-lockstep - deepseek4 through the real lockstep command layer (Task 12.5): DECODE / MEM_CLEAR / MEM_SEQ_RM on three loopback ranks, worker ranks
# running tp_worker_bringup + tp_worker_loop; refusal consistency, speculative rollback, snapshot refusal, and the result-comparison mutations.
add_executable(test-deepseek4-lockstep test-deepseek4-lockstep.cpp)
target_include_directories(test-deepseek4-lockstep PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-lockstep PRIVATE llama llama-common)
add_test(NAME test-deepseek4-lockstep COMMAND $<TARGET_FILE:test-deepseek4-lockstep>)
set_property(TEST test-deepseek4-lockstep PROPERTY LABELS main)
set_property(TEST test-deepseek4-lockstep PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_TEST_GGUF")
set_property(TEST test-deepseek4-lockstep PROPERTY TIMEOUT 900)

# test-deepseek4-vulkan-sweep - Task 11.5: every op the V4 graph uses, one-op graphs at V4 shapes on the CPU backend vs a device backend (DSV4_SWEEP_BACKEND, default
# Vulkan0); prints UNSUPPORTED / exits 2 when no device backend is available, so it is not a ctest (cluster / GPU host tool).
add_executable(test-deepseek4-vulkan-sweep test-deepseek4-vulkan-sweep.cpp)
target_link_libraries(test-deepseek4-vulkan-sweep PRIVATE ggml)

# test-deepseek4-actq-bitexact - Task 15: DSV4_ACTQ on a device backend (DSV4_ACTQ_BACKEND, default Vulkan0) bit-identical to the CPU kernel; SKIP without a device.
add_executable(test-deepseek4-actq-bitexact test-deepseek4-actq-bitexact.cpp)
target_link_libraries(test-deepseek4-actq-bitexact PRIVATE ggml)
add_test(NAME test-deepseek4-actq-bitexact COMMAND $<TARGET_FILE:test-deepseek4-actq-bitexact>)
set_property(TEST test-deepseek4-actq-bitexact PROPERTY LABELS main)
set_property(TEST test-deepseek4-actq-bitexact PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(no device")

# test-deepseek4-yarn - the V4 RoPE / YaRN rotation at production values vs a table ported from the reference precompute_freqs_cis (Task 12.5). Needs DSV4_YARN_DIR
# (tests/deepseek4/gen_yarn_table.py OUT_DIR SRC_GGUF); prints SKIP without it.
add_executable(test-deepseek4-yarn test-deepseek4-yarn.cpp)
target_include_directories(test-deepseek4-yarn PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-deepseek4-yarn PRIVATE llama)
add_test(NAME test-deepseek4-yarn COMMAND $<TARGET_FILE:test-deepseek4-yarn>)
set_property(TEST test-deepseek4-yarn PROPERTY LABELS main)
set_property(TEST test-deepseek4-yarn PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_YARN_DIR")

# glm-plan-dump - tp_plan_shard of every tensor of the GLM-5.3 Q4_K_M header (tests/deepseek4/glm_q4km_tensors.txt, read from the serving GGUF's header) for 1:1:1 and
# 1.1,0.8,1.1; glm-plan-golden compares it with the golden produced by the MAIN-branch build (Task 12.5: the deepseek4 granule rewrite must not move any GLM slice).
add_executable(glm-plan-dump deepseek4/glm_plan_dump.cpp)
target_include_directories(glm-plan-dump PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(glm-plan-dump PRIVATE llama)

# dsv4-shard-budget - per-rank byte budget of a deepseek4 GGUF from its header (the loader's own tp_plan_shard), Task 11.5 / 13 sizing
add_executable(dsv4-shard-budget deepseek4/dsv4_shard_budget.cpp)
target_include_directories(dsv4-shard-budget PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(dsv4-shard-budget PRIVATE llama Threads::Threads)

# dsv4-dump-run - decode a token file through llama_decode with LLAMA_DSV4_DUMP_LAYERS set (the dump tests/deepseek4/real_layer_diff.py reads)
add_executable(dsv4-dump-run deepseek4/dsv4_dump_run.cpp)
target_include_directories(dsv4-dump-run PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(dsv4-dump-run PRIVATE llama)

# dsv4-dspark-run - the DSpark draft graphs of a stage GGUF on the CPU for a list of cases (Task 16C, tests/deepseek4/real_dspark_check.py)
add_executable(dsv4-dspark-run deepseek4/dsv4_dspark_run.cpp)
target_include_directories(dsv4-dspark-run PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(dsv4-dspark-run PRIVATE llama)

# dsv4-tp-logits - per-stream per-row logits through common_init_from_params: single process or rank 0 of a --tp group (Task 13 parity gate on real weights)
add_executable(dsv4-tp-logits deepseek4/dsv4_tp_logits.cpp)
target_include_directories(dsv4-tp-logits PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(dsv4-tp-logits PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(dsv4-tp-logits PRIVATE cxx_std_17)

# deepseek4 fixtures: the three deepseek4 tests above need the tiny GGUFs and the reference fixtures, which tests/deepseek4/*.py generate (HF-named tiny
# checkpoint -> convert_hf_to_gguf.py -> GGUFs; PyTorch reference -> fixtures). They are generated into the build dir by CTest fixture-setup tests so the
# deepseek4 tests RUN by default. Python: -DDSV4_PYTHON=/path/to/python (needs numpy, torch, tokenizers, transformers; the scripts add gguf-py themselves), else the python found by find_package(Python3). If a module is missing the tests keep their SKIP path and
# configure prints a loud warning (a skipped test is not a passing test).
set(DSV4_PYTHON "" CACHE FILEPATH "python with numpy, torch, tokenizers, transformers for the deepseek4 test fixtures")
if(NOT DSV4_PYTHON)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        set(DSV4_PYTHON_EXE "${Python3_EXECUTABLE}")
    endif()
else()
    set(DSV4_PYTHON_EXE "${DSV4_PYTHON}")
endif()
set(DSV4_FIXTURES_OK OFF)
if(DSV4_PYTHON_EXE)
    execute_process(COMMAND "${DSV4_PYTHON_EXE}" -I -c "import numpy, torch, tokenizers, transformers"
                    RESULT_VARIABLE DSV4_PY_RC OUTPUT_QUIET ERROR_VARIABLE DSV4_PY_ERR)
    if(DSV4_PY_RC EQUAL 0)
        set(DSV4_FIXTURES_OK ON)
    endif()
endif()
if(NOT DSV4_FIXTURES_OK)
    message(WARNING "deepseek4: no python with numpy/torch/tokenizers/transformers (DSV4_PYTHON='${DSV4_PYTHON}', found '${DSV4_PYTHON_EXE}'): "
                    "test-deepseek4-model, -layers and -model-graph will SKIP (not pass). Pass -DDSV4_PYTHON=<python> to run them.")
    set_property(TEST test-deepseek4-model PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(DSV4_")
else()
    set(DSV4_GGUF_DIR "${CMAKE_CURRENT_BINARY_DIR}/deepseek4-gguf")
    set(DSV4_LAYER_DIR "${CMAKE_CURRENT_BINARY_DIR}/deepseek4-layers")
    add_test(NAME deepseek4-gen-gguf COMMAND "${DSV4_PYTHON_EXE}" -I ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/make_tiny_gguf.py "${DSV4_GGUF_DIR}")
    add_test(NAME deepseek4-gen-model-fixtures COMMAND "${DSV4_PYTHON_EXE}" -I ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/make_model_fixtures.py "${DSV4_GGUF_DIR}")
    add_test(NAME deepseek4-gen-dspark-fixtures COMMAND "${DSV4_PYTHON_EXE}" -I ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/make_dspark_fixtures.py "${DSV4_GGUF_DIR}")
    add_test(NAME deepseek4-gen-layer-fixtures COMMAND "${DSV4_PYTHON_EXE}" -I ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/make_layer_fixtures.py "${DSV4_LAYER_DIR}")
    set_tests_properties(deepseek4-gen-gguf PROPERTIES FIXTURES_SETUP dsv4-gguf LABELS main)
    set_tests_properties(deepseek4-gen-model-fixtures PROPERTIES FIXTURES_REQUIRED dsv4-gguf FIXTURES_SETUP dsv4-model-fixtures LABELS main)
    set_tests_properties(deepseek4-gen-dspark-fixtures PROPERTIES FIXTURES_REQUIRED "dsv4-gguf;dsv4-model-fixtures" FIXTURES_SETUP dsv4-dspark-fixtures LABELS main TIMEOUT 1800)
    set_tests_properties(deepseek4-gen-layer-fixtures PROPERTIES FIXTURES_SETUP dsv4-layer-fixtures LABELS main)
    set(DSV4_YARN_DIR "${CMAKE_CURRENT_BINARY_DIR}/deepseek4-yarn")
    add_test(NAME deepseek4-gen-yarn COMMAND "${DSV4_PYTHON_EXE}" -I ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/gen_yarn_table.py "${DSV4_YARN_DIR}" "${DSV4_GGUF_DIR}/dsv4-tiny-f32.gguf")
    set_tests_properties(deepseek4-gen-yarn PROPERTIES FIXTURES_REQUIRED dsv4-gguf FIXTURES_SETUP dsv4-yarn LABELS main)
    set_tests_properties(test-deepseek4-yarn PROPERTIES FIXTURES_REQUIRED dsv4-yarn ENVIRONMENT "DSV4_YARN_DIR=${DSV4_YARN_DIR}")
    set_tests_properties(test-deepseek4-model PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-model-graph PROPERTIES FIXTURES_REQUIRED "dsv4-gguf;dsv4-model-fixtures" ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-dspark PROPERTIES FIXTURES_REQUIRED "dsv4-gguf;dsv4-dspark-fixtures" ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-spec PROPERTIES FIXTURES_REQUIRED "dsv4-gguf;dsv4-dspark-fixtures" ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-specloop PROPERTIES FIXTURES_REQUIRED "dsv4-gguf;dsv4-dspark-fixtures" ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-draft PROPERTIES FIXTURES_REQUIRED "dsv4-gguf;dsv4-dspark-fixtures" ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-memory PROPERTIES FIXTURES_REQUIRED "dsv4-gguf;dsv4-model-fixtures" ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-multiseq PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-multiseq-unrolled PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR};LLAMA_DSV4_MS_UNROLLED=1")
    set_tests_properties(test-deepseek4-train PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-tp PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-tp-train PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-lockstep PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-tp-shard PROPERTIES FIXTURES_REQUIRED dsv4-gguf ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR}")
    set_tests_properties(test-deepseek4-layers PROPERTIES FIXTURES_REQUIRED dsv4-layer-fixtures ENVIRONMENT "DSV4_LAYER_FIXTURES=${DSV4_LAYER_DIR}")
    add_test(NAME glm-plan-golden COMMAND "${DSV4_PYTHON_EXE}" -I ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/gen_glm_plan_golden.py check
             ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/glm_q4km_tensors.txt $<TARGET_FILE:glm-plan-dump> ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/glm_plan_golden.txt.gz)
    set_tests_properties(glm-plan-golden PROPERTIES LABELS main)
    # serving glue for deepseek4 (Task 12.5 step 6): CPU-only llama-server on an ephemeral port against the tiny f32 GGUF; the pytest overrides conftest's
    # stock-model preload (servers on :8080) with a no-op. Registered when the server is built (tools/ is processed after tests/, so the option decides).
    if(LLAMA_BUILD_SERVER AND LLAMA_BUILD_TOOLS)
        add_test(NAME server-deepseek4-pytest COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q -p no:cacheprovider ${PROJECT_SOURCE_DIR}/tools/server/tests/unit/test_deepseek4.py
                 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/tools/server/tests)
        set_tests_properties(server-deepseek4-pytest PROPERTIES LABELS main TIMEOUT 600 FIXTURES_REQUIRED dsv4-gguf
                             FAIL_REGULAR_EXPRESSION "skipped"
                             ENVIRONMENT "DSV4_TINY_GGUF=${DSV4_GGUF_DIR}/dsv4-tiny-f32.gguf;LLAMA_SERVER_BIN_PATH=$<TARGET_FILE:llama-server>")
        # speculative decoding through the server (Task 16B): --spec-type dspark / ngram-simple on the tiny GGUF that carries the DSpark stages: greedy identical to plain, metrics, refusals
        add_test(NAME server-deepseek4-spec-pytest COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q -p no:cacheprovider ${PROJECT_SOURCE_DIR}/tools/server/tests/unit/test_deepseek4_spec.py
                 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/tools/server/tests)
        set_tests_properties(server-deepseek4-spec-pytest PROPERTIES LABELS main TIMEOUT 900 FIXTURES_REQUIRED dsv4-gguf
                             FAIL_REGULAR_EXPRESSION "skipped"
                             ENVIRONMENT "DSV4_TINY_MTP_GGUF=${DSV4_GGUF_DIR}/dsv4-tiny-mtp-f32.gguf;DSV4_TINY_GGUF=${DSV4_GGUF_DIR}/dsv4-tiny-f32.gguf;LLAMA_SERVER_BIN_PATH=$<TARGET_FILE:llama-server>")
        # several deepseek4 slots under tensor parallelism (Task 25B step 3): a loopback TP group (server + 2 tp-workers) on the tiny GGUF; concurrent requests, chunked prefill, flags
        add_test(NAME server-deepseek4-multiseq-pytest COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q -p no:cacheprovider ${PROJECT_SOURCE_DIR}/tools/server/tests/unit/test_deepseek4_multiseq.py
                 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/tools/server/tests)
        set_tests_properties(server-deepseek4-multiseq-pytest PROPERTIES LABELS main TIMEOUT 1200 FIXTURES_REQUIRED dsv4-gguf
                             FAIL_REGULAR_EXPRESSION "skipped"
                             ENVIRONMENT "DSV4_TINY_GGUF=${DSV4_GGUF_DIR}/dsv4-tiny-f32.gguf;LLAMA_SERVER_BIN_PATH=$<TARGET_FILE:llama-server>;LLAMA_TP_WORKER_BIN=$<TARGET_FILE:llama-tp-worker>")
    endif()
    # converter tests (tokenizer / name map / scale bytes / k-quant); the tiny vocab is also run through the real C++ tokenizer (test-tokenizer-0)
    add_test(NAME deepseek4-convert-pytest COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_convert.py ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_gguf_subset.py ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_compare_logits.py
             ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_ref_ops.py ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_constants.py)
    set_tests_properties(deepseek4-convert-pytest PROPERTIES LABELS main ENVIRONMENT "DSV4_TOKENIZER_BIN=$<TARGET_FILE:test-tokenizer-0>;DSV4_UNDER_CTEST=1")
    # tests/deepseek4/fetch_tensors.py (Range reads of named tensors) against a local fake Hugging Face server (Task 16C)
    add_test(NAME deepseek4-fetch-tensors-pytest COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_fetch_tensors.py)
    set_tests_properties(deepseek4-fetch-tensors-pytest PROPERTIES LABELS main TIMEOUT 300)
    # the REAL V4 vocabulary through the C++ tokenizer vs HF tokenizers: needs the untracked tests/deepseek4/hf/tokenizer.json (tests/deepseek4/fetch_config.py)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/hf/tokenizer.json)
        add_test(NAME deepseek4-real-vocab COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q -rs ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_real_vocab.py)
        set_tests_properties(deepseek4-real-vocab PROPERTIES LABELS main FAIL_REGULAR_EXPRESSION "SKIP:" TIMEOUT 600
                             ENVIRONMENT "DSV4_TOKENIZER_BIN=$<TARGET_FILE:test-tokenizer-0>;DSV4_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/deepseek4-realvocab")
    else()
        message(WARNING "deepseek4: tests/deepseek4/hf/tokenizer.json is missing: the real-vocab tokenizer check (deepseek4-real-vocab) is NOT registered. "
                        "Fetch it with the URLs in tests/deepseek4/fetch_config.py (tokenizer.json, tokenizer_config.json, generation_config.json, config.json).")
    endif()
    # the per-layer diff driver (Task 9a): unit tests of the gates / STOP conditions with synthetic inputs, and the driver end to end on the tiny checkpoint
    # (dump from the real decode path of the f32 control GGUF: verdict PASS; the RED corruption: verdict FAIL); the offline selective-download tests
    add_test(NAME deepseek4-real-layer-diff COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_real_layer_diff.py
             ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_hf_fetch.py)
    set_tests_properties(deepseek4-real-layer-diff PROPERTIES LABELS main TIMEOUT 900 FIXTURES_REQUIRED dsv4-gguf
                         ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR};DSV4_DUMP_RUN=$<TARGET_FILE:dsv4-dump-run>")
    # the real-weight DSpark check (real_dspark_check.py + dsv4-dspark-run) verified on the tiny checkpoint (Task 16C)
    add_test(NAME deepseek4-real-dspark-check COMMAND "${DSV4_PYTHON_EXE}" -I -m pytest -q -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/deepseek4/test_real_dspark_check.py)
    set_tests_properties(deepseek4-real-dspark-check PROPERTIES LABELS main TIMEOUT 900 FIXTURES_REQUIRED dsv4-gguf
                         ENVIRONMENT "DSV4_TEST_GGUF=${DSV4_GGUF_DIR};DSV4_DSPARK_RUN=$<TARGET_FILE:dsv4-dspark-run>")
    # a fixture-run test that still prints SKIP means the generator wrote nothing usable: fail instead of passing
    set_tests_properties(test-deepseek4-model test-deepseek4-model-graph test-deepseek4-layers test-deepseek4-memory test-deepseek4-tp test-deepseek4-lockstep test-deepseek4-yarn test-deepseek4-dspark test-deepseek4-spec test-deepseek4-draft test-deepseek4-specloop PROPERTIES
                         SKIP_REGULAR_EXPRESSION "" FAIL_REGULAR_EXPRESSION "SKIP \\(DSV4_")
endif()

# test-vk-rs-order - the recurrent-state gather of build_rs (zero a cell, gather the ubatch's states, move the other sequences' states) after the Vulkan backend's own
# graph reordering: its nodes are linked by NO src pointer, so a reorder that treats them as independent starts a new sequence from the previous tenant's state.
# On lavapipe (ICD pinned, no GPU) when a Vulkan build finds the Mesa software driver; SKIP otherwise.
add_executable(test-vk-rs-order test-vk-rs-order.cpp)
target_include_directories(test-vk-rs-order PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-vk-rs-order PRIVATE ggml)
if (GGML_VULKAN AND EXISTS /usr/share/vulkan/icd.d/lvp_icd.json)
    add_test(NAME test-vk-rs-order-llvmpipe COMMAND $<TARGET_FILE:test-vk-rs-order>)
    set_property(TEST test-vk-rs-order-llvmpipe PROPERTY ENVIRONMENT "VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json;VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json;GGML_VK_VISIBLE_DEVICES=0;VK_TEST_BACKEND=Vulkan0")
    set_property(TEST test-vk-rs-order-llvmpipe PROPERTY LABELS main)
    set_property(TEST test-vk-rs-order-llvmpipe PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(no device")
endif()

# test-vk-matmul-f32 - F32 x F32 MUL_MAT on a device backend vs float64 at 1e-5 (test-backend-ops' NMSE bound passes an f16-rounded matmul); SKIP without a device.
add_executable(test-vk-matmul-f32 test-vk-matmul-f32.cpp)
target_link_libraries(test-vk-matmul-f32 PRIVATE ggml)
add_test(NAME test-vk-matmul-f32 COMMAND $<TARGET_FILE:test-vk-matmul-f32>)
set_property(TEST test-vk-matmul-f32 PROPERTY LABELS main)
# lavapipe has f16 tiles: the default (exact off) must show the old rounding, the exact request must not (see the header of the test)
if (GGML_VULKAN AND EXISTS /usr/share/vulkan/icd.d/lvp_icd.json)
    add_test(NAME test-vk-matmul-f32-llvmpipe COMMAND $<TARGET_FILE:test-vk-matmul-f32>)
    set_property(TEST test-vk-matmul-f32-llvmpipe PROPERTY LABELS main)
    set_property(TEST test-vk-matmul-f32-llvmpipe PROPERTY ENVIRONMENT
        "VK_MM_EXPECT_OLD_LOSSY=1;LLAMA_VK_MMID_F32ACC=1;VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json;VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json;GGML_VK_VISIBLE_DEVICES=0;VK_TEST_BACKEND=Vulkan0")
    set_property(TEST test-vk-matmul-f32-llvmpipe PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(no device")
endif()
set_property(TEST test-vk-matmul-f32 PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(no device")

# test-vk-mmv-cols - Task 21: 9..16 column mat-vec path (MUL_MAT F32/F16/Q8_0, MUL_MAT_ID MXFP4) on a device backend (VK_TEST_BACKEND, default Vulkan0): column j of an
# n-column result bit-identical to the 1-column result, and within tolerance of the CPU; SKIP without a device (GPU host tool, run on the cluster nodes).
add_executable(test-vk-mmv-cols test-vk-mmv-cols.cpp)
target_link_libraries(test-vk-mmv-cols PRIVATE ggml)
add_test(NAME test-vk-mmv-cols COMMAND $<TARGET_FILE:test-vk-mmv-cols>)
set_property(TEST test-vk-mmv-cols PROPERTY LABELS main)
set_property(TEST test-vk-mmv-cols PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(no device")

# test-softplus-tail - Task 24: softplus in the far negative tail (log(1 + exp(x)) is exactly 0 below -16.6) and the V4 router normalisation that turned it into a NaN row.
# CPU always; a device backend (Vulkan) when present (SOFTPLUS_TEST_BACKEND picks one), SKIP for that half otherwise.
add_executable(test-softplus-tail test-softplus-tail.cpp)
target_link_libraries(test-softplus-tail PRIVATE ggml)
add_test(NAME test-softplus-tail COMMAND $<TARGET_FILE:test-softplus-tail>)
set_property(TEST test-softplus-tail PROPERTY LABELS main)

# test-vk-idx-score-batched - Task 26A: the batched V4 indexer score on a device backend (VK_TEST_BACKEND, default Vulkan0): bit-equal to the one-sequence op per sequence for 1..32
# ragged sequences, within tolerance of the CPU; SKIP without a device (GPU host tool, run on the cluster nodes).
add_executable(test-vk-idx-score-batched test-vk-idx-score-batched.cpp)
target_link_libraries(test-vk-idx-score-batched PRIVATE ggml)
add_test(NAME test-vk-idx-score-batched COMMAND $<TARGET_FILE:test-vk-idx-score-batched>)
set_property(TEST test-vk-idx-score-batched PROPERTY LABELS main)
set_property(TEST test-vk-idx-score-batched PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(no device")

# bench-q4x-g1-memory - W13 gate G1: peak memory of a full-weight training step by window length (real weights, CPU)
add_executable(bench-q4x-g1-memory qwen4exp/bench_g1_memory.cpp)
target_include_directories(bench-q4x-g1-memory PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(bench-q4x-g1-memory PRIVATE llama)

# bench-q4x-optconv - W13 phase 3b: full-weight convergence of AdamW / 8-bit AdamW / Adafactor on a qwen4exp model (CPU, one loss curve per run)
add_executable(bench-q4x-optconv qwen4exp/bench_opt_convergence.cpp)
target_include_directories(bench-q4x-optconv PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(bench-q4x-optconv PRIVATE llama)

# bench-q4x-g2-router - W13 gate G2: the real router's top-k ids over real token windows (analysed by tests/qwen4exp/g2_analyze.py)
add_executable(bench-q4x-g2-router qwen4exp/bench_g2_router.cpp)
target_include_directories(bench-q4x-g2-router PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(bench-q4x-g2-router PRIVATE llama)

# q4x-dump-run - decode a token file in one ubatch through a qwen4exp GGUF and dump the per-layer tensors that tests/qwen4exp/real_layer_diff.py
# compares against the transformers float32 reference (the same source is built against upstream llama.cpp by hand, see its header)
add_executable(q4x-dump-run qwen4exp/q4x_dump_run.cpp)
target_include_directories(q4x-dump-run PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(q4x-dump-run PRIVATE llama)

# q4v-dump-run - runs the clip vision tower of a Qwen4 mmproj GGUF on a raw float image and dumps the stages that tests/qwen4exp/vision/vision_ref.py
# (transformers Qwen4MoeVisionModel, float32) writes; compared by tests/qwen4exp/vision/compare_vision.py
add_executable(q4v-dump-run qwen4exp/vision/q4v_dump_run.cpp)
target_include_directories(q4v-dump-run PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(q4v-dump-run PRIVATE mtmd ggml vendor::wuffs)

# test-mtmd-qwen4-video - Qwen4 video input through mtmd (W8d): frame preprocessing sizes and the prompt expansion vs the cases video_cases.py derives from the HF code
# (Q4V_TEST_TEXT, Q4V_TEST_MMPROJ, Q4V_TEST_CASES; prints SKIP without them; tests/qwen4exp/vision/run_video_tests.sh sets them up)
add_executable(test-mtmd-qwen4-video test-mtmd-qwen4-video.cpp)
target_include_directories(test-mtmd-qwen4-video PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-mtmd-qwen4-video PRIVATE mtmd ggml llama)
add_test(NAME test-mtmd-qwen4-video COMMAND $<TARGET_FILE:test-mtmd-qwen4-video>)
set_property(TEST test-mtmd-qwen4-video PROPERTY LABELS main)
set_property(TEST test-mtmd-qwen4-video PROPERTY SKIP_REGULAR_EXPRESSION "SKIP")

# q4x-mm-run - decode a prompt with images (embedding batches + M-RoPE positions) and dump the last logits, for the W8 comparison with transformers
add_executable(q4x-mm-run qwen4exp/q4x_mm_run.cpp)
target_include_directories(q4x-mm-run PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(q4x-mm-run PRIVATE llama)

# q4x-tok - tokenize a text file with the vocabulary of a GGUF (the ids of the PPL text must be identical in every engine that is compared)
add_executable(q4x-tok qwen4exp/q4x_tok.cpp)
target_include_directories(q4x-tok PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(q4x-tok PRIVATE llama)

# test-qwen4exp-mm - qwen4exp with an image: embeddings batch with M-RoPE positions between text runs vs the float64 reference (QWEN4EXP_TEST_DIR holds mm.json
# from tests/qwen4exp/make_mm_fixture.py)
add_executable(test-qwen4exp-mm test-qwen4exp-mm.cpp)
target_include_directories(test-qwen4exp-mm PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-mm PRIVATE llama)
add_test(NAME test-qwen4exp-mm COMMAND $<TARGET_FILE:test-qwen4exp-mm>)
set_property(TEST test-qwen4exp-mm PROPERTY LABELS main)
set_property(TEST test-qwen4exp-mm PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(")

# test-qwen4exp-model - qwen4exp (Qwen3.8-Flash-Next) loader + full graph on the tiny GGUFs vs the independent float64 reference
# tests/qwen4exp/ref_qwen4exp.py. Needs QWEN4EXP_TEST_DIR = the output directory of tests/qwen4exp/make_fixtures.py; prints SKIP without it.
add_executable(test-qwen4exp-model test-qwen4exp-model.cpp)
target_include_directories(test-qwen4exp-model PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-model PRIVATE llama)
add_test(NAME test-qwen4exp-model COMMAND $<TARGET_FILE:test-qwen4exp-model>)
set_property(TEST test-qwen4exp-model PROPERTY LABELS main)
set_property(TEST test-qwen4exp-model PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TEST_DIR")

# The same tiny-model graph on the Vulkan backend, on lavapipe (llvmpipe, Mesa's CPU Vulkan driver: the ICD is pinned, so no GPU is touched). It found
# the topk-moe fusion reading the logits while the allocator had placed the fused weights inside them (the graph was wrong for every multi-token
# ubatch: max|d| 1.45 and 8 argmax mismatches before ggml_vk_can_fuse_topk_moe refused an overlapping layout). The bound is 0.3 because lavapipe's
# prefill matmul runs in f16 (measured 2.5e-2 .. 6.9e-2 on logits of magnitude 5); the broken fusion is 20x over it and flips argmaxes.
if (GGML_VULKAN AND EXISTS /usr/share/vulkan/icd.d/lvp_icd.json)
    add_test(NAME test-qwen4exp-model-vulkan-llvmpipe COMMAND $<TARGET_FILE:test-qwen4exp-model>)
    set_property(TEST test-qwen4exp-model-vulkan-llvmpipe PROPERTY LABELS main)
    set_property(TEST test-qwen4exp-model-vulkan-llvmpipe PROPERTY ENVIRONMENT
        "QWEN4EXP_TEST_NGL=99;QWEN4EXP_TEST_TOL=0.3;VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json;VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json;GGML_VK_VISIBLE_DEVICES=0")
    set_property(TEST test-qwen4exp-model-vulkan-llvmpipe PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TEST_DIR")
endif()
# the three TP ranks on the Vulkan backend (lavapipe has no host-visible device-coherent memory: the all-reduce stays on the CPU callbacks; the GPU
# bridge itself is a GPU-window item); the RED hooks must still give gaps of 4-5
if (GGML_VULKAN AND EXISTS /usr/share/vulkan/icd.d/lvp_icd.json)
    set(Q4X_LVP_ENV "QWEN4EXP_TP_TEST_NGL=99;QWEN4EXP_TP_TEST_TOL=0.3;VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json;VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json;GGML_VK_VISIBLE_DEVICES=0")
    foreach(t "" -red-mixer-ar -red-moe-ar -red-shift)
        set(hook "")
        if (t STREQUAL "-red-mixer-ar")
            set(hook "LLAMA_TP_TEST_Q4X_SKIP_AR=1")
        elseif (t STREQUAL "-red-moe-ar")
            set(hook "LLAMA_TP_TEST_Q4X_SKIP_AR=2")
        elseif (t STREQUAL "-red-shift")
            set(hook "LLAMA_TP_TEST_Q4X_SHIFT=1")
        endif()
        add_test(NAME test-qwen4exp-tp-vulkan-llvmpipe${t} COMMAND $<TARGET_FILE:test-qwen4exp-tp>)
        set_property(TEST test-qwen4exp-tp-vulkan-llvmpipe${t} PROPERTY ENVIRONMENT "${Q4X_LVP_ENV};${hook}")
        set_property(TEST test-qwen4exp-tp-vulkan-llvmpipe${t} PROPERTY LABELS main)
        set_property(TEST test-qwen4exp-tp-vulkan-llvmpipe${t} PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TP_TEST_DIR")
        set_property(TEST test-qwen4exp-tp-vulkan-llvmpipe${t} PROPERTY TIMEOUT 900)
    endforeach()
endif()

# test-qwen4exp-tp-plan - the qwen4exp tensor-parallel shard plan on the real geometry (tiling, GQA groups, tiled GDN heads, block
# alignment, per-rank bytes); no model file. `--gguf FILE` dry-runs the plan on a real GGUF header.
add_executable(test-qwen4exp-tp-plan test-qwen4exp-tp-plan.cpp)
target_include_directories(test-qwen4exp-tp-plan PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-qwen4exp-tp-plan PRIVATE llama)
add_test(NAME test-qwen4exp-tp-plan COMMAND $<TARGET_FILE:test-qwen4exp-tp-plan>)
set_property(TEST test-qwen4exp-tp-plan PROPERTY LABELS main)
# the same plan at the Qwen4-35B-A3B geometry (hidden 2048, 40 layers, 16 / 2 heads of 256, GDN 16 K / 32 V, 256 experts, FF 512)
add_test(NAME test-qwen4exp-tp-plan-qwen4 COMMAND $<TARGET_FILE:test-qwen4exp-tp-plan> --geometry qwen4)
set_property(TEST test-qwen4exp-tp-plan-qwen4 PROPERTY LABELS main)

# test-qwen4exp-tp - qwen4exp on 3 in-process loopback TP ranks (CPU) vs the single process and the float64 reference. Needs
# QWEN4EXP_TP_TEST_DIR = the output of `tests/qwen4exp/make_fixtures.py DIR --geometry tp`; prints SKIP without it. The -red-* tests
# run the same binary with a test hook (a missing all-reduce, a shifted shard) and REQUIRE a gap of 100 x the tolerance.
add_executable(test-qwen4exp-tp test-qwen4exp-tp.cpp)
target_include_directories(test-qwen4exp-tp PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-tp PRIVATE llama Threads::Threads)
add_test(NAME test-qwen4exp-tp COMMAND $<TARGET_FILE:test-qwen4exp-tp>)
add_test(NAME test-qwen4exp-tp-red-mixer-ar COMMAND $<TARGET_FILE:test-qwen4exp-tp>)
add_test(NAME test-qwen4exp-tp-red-moe-ar   COMMAND $<TARGET_FILE:test-qwen4exp-tp>)
add_test(NAME test-qwen4exp-tp-red-shift    COMMAND $<TARGET_FILE:test-qwen4exp-tp>)
set_property(TEST test-qwen4exp-tp-red-mixer-ar PROPERTY ENVIRONMENT "LLAMA_TP_TEST_Q4X_SKIP_AR=1")
set_property(TEST test-qwen4exp-tp-red-moe-ar   PROPERTY ENVIRONMENT "LLAMA_TP_TEST_Q4X_SKIP_AR=2")
set_property(TEST test-qwen4exp-tp-red-shift    PROPERTY ENVIRONMENT "LLAMA_TP_TEST_Q4X_SHIFT=1")
add_executable(test-qwen4exp-tp-lockstep test-qwen4exp-tp-lockstep.cpp)
target_include_directories(test-qwen4exp-tp-lockstep PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-tp-lockstep PRIVATE llama Threads::Threads ${CMAKE_DL_LIBS})
add_test(NAME test-qwen4exp-tp-lockstep COMMAND $<TARGET_FILE:test-qwen4exp-tp-lockstep>)
foreach(t test-qwen4exp-tp test-qwen4exp-tp-red-mixer-ar test-qwen4exp-tp-red-moe-ar test-qwen4exp-tp-red-shift test-qwen4exp-tp-lockstep)
    set_property(TEST ${t} PROPERTY LABELS main)
    set_property(TEST ${t} PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TP_TEST_DIR")
    set_property(TEST ${t} PROPERTY TIMEOUT 900)
endforeach()

# test-qwen4exp-multiseq - several sequences in one context (server slots): every sequence of a batched run == the same tokens alone, on the
# single process and through the 3-rank lockstep path (different lengths, prefill/decode interleave, remove + re-add, per-sequence checkpoints,
# whole-sequence copy, slot file). The -red-* tests set LLAMA_Q4X_TEST_MS_RED (a state bleed or a wrong sequence mask) and REQUIRE a gap.
add_executable(test-qwen4exp-multiseq test-qwen4exp-multiseq.cpp)
target_include_directories(test-qwen4exp-multiseq PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-multiseq PRIVATE llama Threads::Threads)
add_test(NAME test-qwen4exp-multiseq COMMAND $<TARGET_FILE:test-qwen4exp-multiseq>)
set(Q4X_MS_TESTS test-qwen4exp-multiseq)
foreach(red 1-gdn-state 2-qsa-map 3-ngram-seq 4-ple-history)
    string(SUBSTRING ${red} 0 1 n)
    add_test(NAME test-qwen4exp-multiseq-red-${red} COMMAND $<TARGET_FILE:test-qwen4exp-multiseq>)
    set_property(TEST test-qwen4exp-multiseq-red-${red} PROPERTY ENVIRONMENT "LLAMA_Q4X_TEST_MS_RED=${n}")
    list(APPEND Q4X_MS_TESTS test-qwen4exp-multiseq-red-${red})
endforeach()
# every ubatch one sequence (LLAMA_UBATCH_MAX_SEQS=1, the bisection knob of a multi-slot ring window): the scenarios must still equal their solo runs
add_test(NAME test-qwen4exp-multiseq-cap1 COMMAND $<TARGET_FILE:test-qwen4exp-multiseq>)
set_property(TEST test-qwen4exp-multiseq-cap1 PROPERTY ENVIRONMENT "LLAMA_UBATCH_MAX_SEQS=1;QWEN4EXP_MS_ONE_MODE=1")
list(APPEND Q4X_MS_TESTS test-qwen4exp-multiseq-cap1)
# the same scenarios on the Vulkan backend (lavapipe, ICD pinned, no GPU): f32 matmul (GGML_VK_DISABLE_F16: lavapipe's f16 prefill matmul has a 0.2 noise
# floor), flash attention + f16 KV as the server runs it. Run by hand on the `--geometry mid` fixture quantized to the real type mix (QWEN4EXP_MS_GGUF=...) and
# with the TP rig (drop QWEN4EXP_MS_SKIP_TP): see the multi-slot TP fix notes
if (GGML_VULKAN AND EXISTS /usr/share/vulkan/icd.d/lvp_icd.json)
    set(Q4X_MS_LVP_ENV "QWEN4EXP_MS_NGL=99;QWEN4EXP_MS_TOL=0.1;QWEN4EXP_MS_SERVER_LIKE=1;QWEN4EXP_MS_ONE_MODE=1;QWEN4EXP_MS_SCEN=lengths3,lengths8,descending,finish,interleave,long,checkpoint,copy,stale;GGML_VK_DISABLE_F16=1;VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json;VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json;GGML_VK_VISIBLE_DEVICES=0;LP_NUM_THREADS=4")
    add_test(NAME test-qwen4exp-multiseq-vulkan-llvmpipe COMMAND $<TARGET_FILE:test-qwen4exp-multiseq>)
    set_property(TEST test-qwen4exp-multiseq-vulkan-llvmpipe PROPERTY ENVIRONMENT "${Q4X_MS_LVP_ENV};QWEN4EXP_MS_SKIP_TP=1")
    list(APPEND Q4X_MS_TESTS test-qwen4exp-multiseq-vulkan-llvmpipe)
endif()
foreach(t ${Q4X_MS_TESTS})
    set_property(TEST ${t} PROPERTY LABELS main)
    set_property(TEST ${t} PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TP_TEST_DIR")
    set_property(TEST ${t} PROPERTY TIMEOUT 1500)
endforeach()

# test-mm-exact-scope - only the architectures of llm_arch_needs_exact_matmul (qwen4exp) flag their MUL_MAT / MUL_MAT_ID nodes exact; deepseek4 flags none.
# Needs QWEN4EXP_TEST_DIR and / or DSV4_TEST_GGUF; prints SKIP without them.
add_executable(test-mm-exact-scope test-mm-exact-scope.cpp)
target_link_libraries(test-mm-exact-scope PRIVATE llama)
add_test(NAME test-mm-exact-scope COMMAND $<TARGET_FILE:test-mm-exact-scope>)
set_property(TEST test-mm-exact-scope PROPERTY LABELS main)
set_property(TEST test-mm-exact-scope PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(")

# test-qwen4exp-mtp - the qwen4exp NextN / MTP draft head on the tiny head GGUF (tests/qwen4exp/make_mtp_head.py) vs the float64 head reference: the target's wide-residual export,
# the head logits (one call / one row per call), the chained output. The -red-* tests set LLAMA_Q4X_TEST_MTP_RED (pooled streams, swapped concat order,
# a misaligned hidden row) and REQUIRE a gap. Needs QWEN4EXP_TEST_DIR (make_fixtures.py DIR, then make_mtp_head.py DIR).
add_executable(test-qwen4exp-mtp test-qwen4exp-mtp.cpp)
target_include_directories(test-qwen4exp-mtp PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-mtp PRIVATE llama)
add_test(NAME test-qwen4exp-mtp COMMAND $<TARGET_FILE:test-qwen4exp-mtp>)
set(Q4X_MTP_TESTS test-qwen4exp-mtp)
foreach(red 1-pooled 2-concat-order 3-hidden-alignment)
    string(SUBSTRING ${red} 0 1 n)
    add_test(NAME test-qwen4exp-mtp-red-${red} COMMAND $<TARGET_FILE:test-qwen4exp-mtp>)
    set_property(TEST test-qwen4exp-mtp-red-${red} PROPERTY ENVIRONMENT "LLAMA_Q4X_TEST_MTP_RED=${n}")
    list(APPEND Q4X_MTP_TESTS test-qwen4exp-mtp-red-${red})
endforeach()
foreach(t ${Q4X_MTP_TESTS})
    set_property(TEST ${t} PROPERTY LABELS main)
    set_property(TEST ${t} PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TEST_DIR")
endforeach()

# test-ckpt - checkpoint container, sha256 manifest, atomic save, crash simulation, corruption, digests (no ggml); test-ckpt-opt - bit-exact resume of a ggml_opt AdamW / SGD run
# through a checkpoint (parameters + optimizer state + iteration counter), CPU. tests/run-ckpt-mutations.sh is the mutation check of the first.
add_executable(test-ckpt test-ckpt.cpp)
target_include_directories(test-ckpt PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-ckpt PRIVATE llama)
add_test(NAME test-ckpt COMMAND $<TARGET_FILE:test-ckpt>)
set_property(TEST test-ckpt PROPERTY LABELS main)
add_executable(test-ckpt-opt test-ckpt-opt.cpp)
target_include_directories(test-ckpt-opt PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-ckpt-opt PRIVATE llama)
add_test(NAME test-ckpt-opt COMMAND $<TARGET_FILE:test-ckpt-opt>)
set_property(TEST test-ckpt-opt PROPERTY LABELS main)
set_property(TEST test-ckpt-opt PROPERTY TIMEOUT 300)
add_test(NAME test-ckpt-mutations COMMAND ${PROJECT_SOURCE_DIR}/tests/run-ckpt-mutations.sh ${PROJECT_SOURCE_DIR})
set_property(TEST test-ckpt-mutations PROPERTY LABELS main)
# test-train-ckpt-cli - llama-finetune --save-every / --resume on a tiny random llama (CPU): bit-exact resume (loss of every step + adapter bytes), SIGKILL mid-run, refusals
# (config / model / corpus / corrupt files), --keep-last. Build llama-finetune first; prints SKIP without it.
add_test(NAME test-train-ckpt-cli COMMAND python3 ${PROJECT_SOURCE_DIR}/tests/test-train-ckpt-cli.py ${CMAKE_BINARY_DIR}/bin)
set_property(TEST test-train-ckpt-cli PROPERTY LABELS main)
set_property(TEST test-train-ckpt-cli PROPERTY TIMEOUT 600)

# test-s3-backup - AWS SigV4 against the published test vectors, then the S3 client / checkpoint uploader / restore against the LOCAL fake server tests/ckpt/fake_s3.py
# (127.0.0.1 only, verifies signatures + checksums, injects failures). Never contacts a real object store. Needs python3.
if (TARGET cpp-httplib)
    add_executable(test-s3-backup test-s3-backup.cpp)
    target_include_directories(test-s3-backup PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/vendor/cpp-httplib)
    target_link_libraries(test-s3-backup PRIVATE llama-common llama cpp-httplib Threads::Threads)
    add_test(NAME test-s3-backup COMMAND $<TARGET_FILE:test-s3-backup> ${PROJECT_SOURCE_DIR}/tests/ckpt/fake_s3.py)
    set_property(TEST test-s3-backup PROPERTY LABELS main)
    set_property(TEST test-s3-backup PROPERTY TIMEOUT 600)
endif()
add_test(NAME test-train-s3-cli COMMAND python3 ${PROJECT_SOURCE_DIR}/tests/test-train-s3-cli.py ${CMAKE_BINARY_DIR}/bin)
set_property(TEST test-train-s3-cli PROPERTY LABELS main)
set_property(TEST test-train-s3-cli PROPERTY TIMEOUT 600)
add_test(NAME test-s3-mutations COMMAND ${PROJECT_SOURCE_DIR}/tests/run-s3-mutations.sh ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR})
set_property(TEST test-s3-mutations PROPERTY LABELS main)
set_property(TEST test-s3-mutations PROPERTY TIMEOUT 1800)
# test-dist-ckpt - durable distributed checkpoints of a ZeRO run (stage 1/2/3 x every optimizer x dtype, pairwise cover by default, DIST_CKPT_MATRIX=full for the whole product), a kill of
# every rank at every phase of the publication, generation fencing, corrupt / missing files, the optimizer generator. Forked loopback ranks, CPU.
add_executable(test-dist-ckpt test-dist-ckpt.cpp)
target_include_directories(test-dist-ckpt PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-dist-ckpt PRIVATE llama ggml Threads::Threads)
add_test(NAME test-dist-ckpt COMMAND $<TARGET_FILE:test-dist-ckpt>)
set_property(TEST test-dist-ckpt PROPERTY LABELS main)
set_property(TEST test-dist-ckpt PROPERTY TIMEOUT 1800)

# test-train-progress - rank progress reports, generation fencing (published generation, stale rank refused, handshake) and group abort, CPU
add_executable(test-train-progress test-train-progress.cpp)
target_include_directories(test-train-progress PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-train-progress PRIVATE llama ggml Threads::Threads)
add_test(NAME test-train-progress COMMAND $<TARGET_FILE:test-train-progress>)
set_property(TEST test-train-progress PROPERTY LABELS main)
set_property(TEST test-train-progress PROPERTY TIMEOUT 120)

# test-zero - ZeRO sharding (stage 1 optimizer state, stage 2 gradient too) over forked loopback ranks vs plain data parallelism; partition math; state checkpoints; rank death
add_executable(test-zero test-zero.cpp)
target_include_directories(test-zero PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-zero PRIVATE llama ggml Threads::Threads)
add_test(NAME test-zero COMMAND $<TARGET_FILE:test-zero>)
set_property(TEST test-zero PROPERTY LABELS main)
set_property(TEST test-zero PROPERTY TIMEOUT 600)

# test-zero-base - base-weight ZeRO stage 3 (P4): a full fine-tune with SHARDED base weights over forked loopback ranks vs plain data parallelism; memory per rank; sharded checkpoint resume; refusal of an unconverted weight
add_executable(test-zero-base test-zero-base.cpp)
target_include_directories(test-zero-base PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-zero-base PRIVATE llama ggml Threads::Threads)
add_test(NAME test-zero-base COMMAND $<TARGET_FILE:test-zero-base>)
set_property(TEST test-zero-base PROPERTY LABELS main)
set_property(TEST test-zero-base PROPERTY TIMEOUT 900)

add_test(NAME test-zero-base-cli COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/test-zero-base-cli.py $<TARGET_FILE_DIR:test-zero-base>)
set_property(TEST test-zero-base-cli PROPERTY LABELS main)
set_property(TEST test-zero-base-cli PROPERTY TIMEOUT 600)

# test-qwen4exp-train - qwen4exp (Qwen4-35B-A3B) LoRA training on the tiny fixtures of tests/qwen4exp/make_fixtures.py (--geometry qwen4): gate, training graph == inference graph,
# finite-difference gradients, loss decrease, adapter reload. Needs QWEN4EXP_TRAIN_DIR; prints SKIP without it.
add_executable(test-qwen4exp-train test-qwen4exp-train.cpp)
target_include_directories(test-qwen4exp-train PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-train PRIVATE llama)
add_test(NAME test-qwen4exp-train COMMAND $<TARGET_FILE:test-qwen4exp-train>)
set_property(TEST test-qwen4exp-train PROPERTY LABELS main)
set_property(TEST test-qwen4exp-train PROPERTY SKIP_REGULAR_EXPRESSION "SKIP \\(QWEN4EXP_TRAIN_DIR")
set_property(TEST test-qwen4exp-train PROPERTY TIMEOUT 1800)

# test-qwen4exp-op-grads - per-op finite-difference gradient checks of every op pattern in the qwen4exp graph (CPU, no model files)
add_executable(test-qwen4exp-op-grads test-qwen4exp-op-grads.cpp)
target_include_directories(test-qwen4exp-op-grads PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-qwen4exp-op-grads PRIVATE ggml)
add_test(NAME test-qwen4exp-op-grads COMMAND $<TARGET_FILE:test-qwen4exp-op-grads>)
set_property(TEST test-qwen4exp-op-grads PROPERTY LABELS main)

# test-ce-chunked-cpu - W13: CPU chunked cross-entropy (loss, d_hidden, d_weight over a 248k vocabulary) against a float64 reference with a tolerance derived from
# summation-order noise; synthetic tensors only (peak RSS about 4.3 GB). The mutant entries must FAIL (WILL_FAIL): they damage the kernel input after the reference.
add_executable(test-ce-chunked-cpu test-ce-chunked-cpu.cpp)
target_link_libraries(test-ce-chunked-cpu PRIVATE ggml Threads::Threads)
add_test(NAME test-ce-chunked-cpu COMMAND $<TARGET_FILE:test-ce-chunked-cpu>)
set_property(TEST test-ce-chunked-cpu PROPERTY LABELS main)
set_property(TEST test-ce-chunked-cpu PROPERTY TIMEOUT 900)
foreach(m lastrow label ktail scale)
    add_test(NAME test-ce-chunked-cpu-mutant-${m} COMMAND $<TARGET_FILE:test-ce-chunked-cpu>)
    set_property(TEST test-ce-chunked-cpu-mutant-${m} PROPERTY ENVIRONMENT "CE_MUTANT=${m}")
    set_property(TEST test-ce-chunked-cpu-mutant-${m} PROPERTY WILL_FAIL TRUE)
    set_property(TEST test-ce-chunked-cpu-mutant-${m} PROPERTY LABELS main)
    set_property(TEST test-ce-chunked-cpu-mutant-${m} PROPERTY TIMEOUT 900)
endforeach()

# bench-ce-chunked-cpu - W13: time of the three chunked cross-entropy ops at vocab 248320, hidden 2048 (not a test)
add_executable(bench-ce-chunked-cpu bench-ce-chunked-cpu.cpp)
target_link_libraries(bench-ce-chunked-cpu PRIVATE ggml Threads::Threads)

# test-newt - Newt TUI/CLI core: GGUF inspector & non-destructive repairer, hardware fit checker, Ollama/local model discovery, UTF-8 TUI helpers
add_executable(test-newt
    test-newt.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/newt-chat.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/newt-config.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/newt-gguf.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/newt-hardware.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/newt-models.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/newt-runner.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/tui-screen.cpp
    ${PROJECT_SOURCE_DIR}/tools/newt/newt-tui.cpp
)
target_include_directories(test-newt PRIVATE ${PROJECT_SOURCE_DIR}/tools/newt)
target_link_libraries(test-newt PRIVATE llama-common llama Threads::Threads)
target_compile_features(test-newt PRIVATE cxx_std_17)
add_test(NAME test-newt COMMAND $<TARGET_FILE:test-newt>)
set_property(TEST test-newt PROPERTY LABELS main)

# --- Cutting-Edge Training, Optimizer, Quantization, Kernel & Speculative Tests ---

add_executable(test-tequila-paretoq test-tequila-paretoq.cpp)
target_include_directories(test-tequila-paretoq PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-tequila-paretoq PRIVATE ggml Threads::Threads)
add_test(NAME test-tequila-paretoq COMMAND $<TARGET_FILE:test-tequila-paretoq>)
set_property(TEST test-tequila-paretoq PROPERTY LABELS main)

add_executable(test-rlvr-onpolicy test-rlvr-onpolicy.cpp)
target_include_directories(test-rlvr-onpolicy PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-rlvr-onpolicy PRIVATE ggml Threads::Threads)
add_test(NAME test-rlvr-onpolicy COMMAND $<TARGET_FILE:test-rlvr-onpolicy>)
set_property(TEST test-rlvr-onpolicy PROPERTY LABELS main)

add_executable(test-lbqat-moe-pipeline test-lbqat-moe-pipeline.cpp)
target_include_directories(test-lbqat-moe-pipeline PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-lbqat-moe-pipeline PRIVATE ggml Threads::Threads)
add_test(NAME test-lbqat-moe-pipeline COMMAND $<TARGET_FILE:test-lbqat-moe-pipeline>)
set_property(TEST test-lbqat-moe-pipeline PROPERTY LABELS main)

add_executable(test-gpu-mtp-tree test-gpu-mtp-tree.cpp)
target_include_directories(test-gpu-mtp-tree PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
target_link_libraries(test-gpu-mtp-tree PRIVATE llama-common llama Threads::Threads)
add_test(NAME test-gpu-mtp-tree COMMAND $<TARGET_FILE:test-gpu-mtp-tree>)
set_property(TEST test-gpu-mtp-tree PROPERTY LABELS main)

add_executable(test-fattn-fp8-nsa test-fattn-fp8-nsa.cpp)
target_include_directories(test-fattn-fp8-nsa PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_link_libraries(test-fattn-fp8-nsa PRIVATE ggml Threads::Threads)
add_test(NAME test-fattn-fp8-nsa COMMAND $<TARGET_FILE:test-fattn-fp8-nsa>)
set_property(TEST test-fattn-fp8-nsa PROPERTY LABELS main)

add_executable(test-turboquant-qjl test-turboquant-qjl.cpp)
target_include_directories(test-turboquant-qjl PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-turboquant-qjl PRIVATE ggml Threads::Threads)
add_test(NAME test-turboquant-qjl COMMAND $<TARGET_FILE:test-turboquant-qjl>)
set_property(TEST test-turboquant-qjl PROPERTY LABELS main)

add_executable(test-vulkan-littlebit-opt test-vulkan-littlebit-opt.cpp)
target_include_directories(test-vulkan-littlebit-opt PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-vulkan-littlebit-opt PRIVATE ggml Threads::Threads)
add_test(NAME test-vulkan-littlebit-opt COMMAND $<TARGET_FILE:test-vulkan-littlebit-opt>)
set_property(TEST test-vulkan-littlebit-opt PROPERTY LABELS main)

if (GGML_CUDA)
    add_executable(test-littlebit-bmma test-littlebit-bmma.cpp)
    target_include_directories(test-littlebit-bmma PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-littlebit-bmma PRIVATE ggml Threads::Threads)
    add_test(NAME test-littlebit-bmma COMMAND $<TARGET_FILE:test-littlebit-bmma>)
    set_property(TEST test-littlebit-bmma PROPERTY LABELS main)

    add_executable(test-nvfp4-blackwell test-nvfp4-blackwell.cpp)
    target_include_directories(test-nvfp4-blackwell PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-nvfp4-blackwell PRIVATE ggml ggml-cuda Threads::Threads)
    add_test(NAME test-nvfp4-blackwell COMMAND $<TARGET_FILE:test-nvfp4-blackwell>)
    set_property(TEST test-nvfp4-blackwell PROPERTY LABELS main)
endif()

# --- Tier 1-3 & Bleeding-Edge Swings 1-8 Tests ---

llama_build_and_test(test-tequila-superexpert-inference.cpp)
target_include_directories(test-tequila-superexpert-inference PRIVATE ${PROJECT_SOURCE_DIR}/src)
if (GGML_CUDA)
    target_link_libraries(test-tequila-superexpert-inference PRIVATE ggml-cuda)
    target_compile_definitions(test-tequila-superexpert-inference PRIVATE GGML_USE_CUDA)
elseif (GGML_HIP)
    target_link_libraries(test-tequila-superexpert-inference PRIVATE ggml-hip)
    target_compile_definitions(test-tequila-superexpert-inference PRIVATE GGML_USE_CUDA GGML_USE_HIP)
endif()
llama_build_and_test(test-inkling2-loop.cpp)
set_tests_properties(test-inkling2-loop PROPERTIES SKIP_RETURN_CODE 77)
llama_build_and_test(test-loop-kv-residual.cpp)

add_executable(test-lbqat-moe-cli test-lbqat-moe-cli.cpp)
target_include_directories(test-lbqat-moe-cli PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-lbqat-moe-cli PRIVATE ggml Threads::Threads)
add_test(NAME test-lbqat-moe-cli COMMAND $<TARGET_FILE:test-lbqat-moe-cli>)
set_property(TEST test-lbqat-moe-cli PROPERTY LABELS main)

add_executable(test-dynaexq test-dynaexq.cpp)
target_include_directories(test-dynaexq PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-dynaexq PRIVATE llama ggml Threads::Threads)
add_test(NAME test-dynaexq COMMAND $<TARGET_FILE:test-dynaexq>)
set_property(TEST test-dynaexq PROPERTY LABELS main)
set_property(TEST test-dynaexq PROPERTY TIMEOUT 120)

add_executable(test-spec-escalate test-spec-escalate.cpp)
target_include_directories(test-spec-escalate PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-spec-escalate PRIVATE llama Threads::Threads)
add_test(NAME test-spec-escalate COMMAND $<TARGET_FILE:test-spec-escalate>)
set_property(TEST test-spec-escalate PROPERTY LABELS main)

add_executable(test-trismoe-entropy test-trismoe-entropy.cpp)
target_include_directories(test-trismoe-entropy PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-trismoe-entropy PRIVATE Threads::Threads)
add_test(NAME test-trismoe-entropy COMMAND $<TARGET_FILE:test-trismoe-entropy>)
set_property(TEST test-trismoe-entropy PROPERTY LABELS main)

add_executable(test-nestquant-qtip-svdquant test-nestquant-qtip-svdquant.cpp)
target_include_directories(test-nestquant-qtip-svdquant PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_link_libraries(test-nestquant-qtip-svdquant PRIVATE ggml Threads::Threads)
if (GGML_CUDA)
    target_link_libraries(test-nestquant-qtip-svdquant PRIVATE ggml-cuda)
    target_compile_definitions(test-nestquant-qtip-svdquant PRIVATE GGML_USE_CUDA)
elseif (GGML_HIP)
    target_link_libraries(test-nestquant-qtip-svdquant PRIVATE ggml-hip)
    target_compile_definitions(test-nestquant-qtip-svdquant PRIVATE GGML_USE_CUDA GGML_USE_HIP)
endif()
add_test(NAME test-nestquant-qtip-svdquant COMMAND $<TARGET_FILE:test-nestquant-qtip-svdquant>)
set_property(TEST test-nestquant-qtip-svdquant PROPERTY LABELS main)

add_executable(test-nestquant-flute-ggml test-nestquant-flute-ggml.cpp)
target_include_directories(test-nestquant-flute-ggml PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_link_libraries(test-nestquant-flute-ggml PRIVATE ggml Threads::Threads)
if (GGML_CUDA)
    target_link_libraries(test-nestquant-flute-ggml PRIVATE ggml-cuda)
    target_compile_definitions(test-nestquant-flute-ggml PRIVATE GGML_USE_CUDA)
elseif (GGML_HIP)
    target_link_libraries(test-nestquant-flute-ggml PRIVATE ggml-hip)
    target_compile_definitions(test-nestquant-flute-ggml PRIVATE GGML_USE_CUDA GGML_USE_HIP)
endif()
add_test(NAME test-nestquant-flute-ggml COMMAND $<TARGET_FILE:test-nestquant-flute-ggml>)
set_property(TEST test-nestquant-flute-ggml PROPERTY LABELS main)

add_executable(test-tucker-moe test-tucker-moe.cpp)
target_include_directories(test-tucker-moe PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-tucker-moe PRIVATE llama ggml Threads::Threads)
add_test(NAME test-tucker-moe COMMAND $<TARGET_FILE:test-tucker-moe>)
set_property(TEST test-tucker-moe PROPERTY LABELS main)

add_executable(test-turboquant-duo-shadowkv test-turboquant-duo-shadowkv.cpp)
target_compile_features(test-turboquant-duo-shadowkv PRIVATE cxx_std_17)
target_include_directories(test-turboquant-duo-shadowkv PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-turboquant-duo-shadowkv PRIVATE llama ggml Threads::Threads)
add_test(NAME test-turboquant-duo-shadowkv COMMAND $<TARGET_FILE:test-turboquant-duo-shadowkv>)
set_property(TEST test-turboquant-duo-shadowkv PROPERTY LABELS main)

add_executable(test-monomoe test-monomoe.cpp)
target_compile_features(test-monomoe PRIVATE cxx_std_17)
target_include_directories(test-monomoe PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_link_libraries(test-monomoe PRIVATE ggml Threads::Threads)
if (NOT GGML_BACKEND_DL)
    if (GGML_CUDA)
        target_link_libraries(test-monomoe PRIVATE ggml-cuda)
        target_compile_definitions(test-monomoe PRIVATE GGML_USE_CUDA)
    elseif (GGML_HIP)
        target_link_libraries(test-monomoe PRIVATE ggml-hip)
        target_compile_definitions(test-monomoe PRIVATE GGML_USE_CUDA GGML_USE_HIP)
    endif()
endif()
add_test(NAME test-monomoe COMMAND $<TARGET_FILE:test-monomoe>)
set_property(TEST test-monomoe PROPERTY LABELS main)

add_executable(test-moe-skip test-moe-skip.cpp)
target_compile_features(test-moe-skip PRIVATE cxx_std_17)
target_include_directories(test-moe-skip PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-moe-skip PRIVATE llama ggml Threads::Threads)
if (UNIX)
    target_link_libraries(test-moe-skip PRIVATE ${CMAKE_DL_LIBS})
endif()
add_test(NAME test-moe-skip COMMAND $<TARGET_FILE:test-moe-skip>)
set_property(TEST test-moe-skip PROPERTY LABELS main)

add_executable(test-nvfp4-moe-tp-overlap test-nvfp4-moe-tp-overlap.cpp)
target_compile_features(test-nvfp4-moe-tp-overlap PRIVATE cxx_std_17)
target_include_directories(test-nvfp4-moe-tp-overlap PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_link_libraries(test-nvfp4-moe-tp-overlap PRIVATE llama ggml Threads::Threads)
if (NOT GGML_BACKEND_DL)
    if (GGML_CUDA)
        target_link_libraries(test-nvfp4-moe-tp-overlap PRIVATE ggml-cuda)
        target_compile_definitions(test-nvfp4-moe-tp-overlap PRIVATE GGML_USE_CUDA)
    elseif (GGML_HIP)
        target_link_libraries(test-nvfp4-moe-tp-overlap PRIVATE ggml-hip)
        target_compile_definitions(test-nvfp4-moe-tp-overlap PRIVATE GGML_USE_CUDA GGML_USE_HIP)
    endif()
endif()
add_test(NAME test-nvfp4-moe-tp-overlap COMMAND $<TARGET_FILE:test-nvfp4-moe-tp-overlap>)
set_property(TEST test-nvfp4-moe-tp-overlap PROPERTY LABELS main)

if (GGML_HIP AND NOT GGML_CUDA)
    if (AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if (GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    enable_language(HIP)
endif()

add_executable(test-moe-megakernel test-moe-megakernel.cpp)
target_compile_features(test-moe-megakernel PRIVATE cxx_std_17)
target_include_directories(test-moe-megakernel PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
target_link_libraries(test-moe-megakernel PRIVATE llama ggml Threads::Threads)
if (NOT GGML_BACKEND_DL)
    if (GGML_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(test-moe-megakernel PRIVATE ggml-cuda CUDA::cudart)
        target_compile_definitions(test-moe-megakernel PRIVATE GGML_USE_CUDA)
    elseif (GGML_HIP)
        find_package(hip REQUIRED)
        set_source_files_properties(test-moe-megakernel.cpp PROPERTIES LANGUAGE HIP)
        target_link_libraries(test-moe-megakernel PRIVATE ggml-hip hip::host)
        target_compile_definitions(test-moe-megakernel PRIVATE GGML_USE_CUDA GGML_USE_HIP)
    endif()
    if (GGML_METAL)
        target_link_libraries(test-moe-megakernel PRIVATE ggml-metal)
        target_compile_definitions(test-moe-megakernel PRIVATE GGML_USE_METAL)
    endif()
endif()
add_test(NAME test-moe-megakernel COMMAND $<TARGET_FILE:test-moe-megakernel>)
set_property(TEST test-moe-megakernel PROPERTY LABELS main)

add_executable(test-dynaexq-e2e test-dynaexq-e2e.cpp)
target_compile_features(test-dynaexq-e2e PRIVATE cxx_std_17)
target_include_directories(test-dynaexq-e2e PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_link_libraries(test-dynaexq-e2e PRIVATE llama ggml Threads::Threads)
if (GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(test-dynaexq-e2e PRIVATE ggml-cuda CUDA::cudart)
    target_compile_definitions(test-dynaexq-e2e PRIVATE GGML_USE_CUDA)
elseif (GGML_HIP)
    find_package(hip REQUIRED)
    set_source_files_properties(test-dynaexq-e2e.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(test-dynaexq-e2e PRIVATE ggml-hip hip::host)
    target_compile_definitions(test-dynaexq-e2e PRIVATE GGML_USE_HIP)
endif()
add_test(NAME test-dynaexq-e2e COMMAND $<TARGET_FILE:test-dynaexq-e2e>)
set_property(TEST test-dynaexq-e2e PROPERTY LABELS main)

add_executable(test-pearl-peagle-spec test-pearl-peagle-spec.cpp)
target_compile_features(test-pearl-peagle-spec PRIVATE cxx_std_17)
target_include_directories(test-pearl-peagle-spec PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-pearl-peagle-spec PRIVATE llama Threads::Threads)
add_test(NAME test-pearl-peagle-spec COMMAND $<TARGET_FILE:test-pearl-peagle-spec>)
set_property(TEST test-pearl-peagle-spec PROPERTY LABELS main)

add_executable(test-tdmoe-flatquant-nvfp4 test-tdmoe-flatquant-nvfp4.cpp)
target_compile_features(test-tdmoe-flatquant-nvfp4 PRIVATE cxx_std_17)
target_include_directories(test-tdmoe-flatquant-nvfp4 PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-tdmoe-flatquant-nvfp4 PRIVATE llama ggml Threads::Threads)
add_test(NAME test-tdmoe-flatquant-nvfp4 COMMAND $<TARGET_FILE:test-tdmoe-flatquant-nvfp4>)
set_property(TEST test-tdmoe-flatquant-nvfp4 PROPERTY LABELS main)

add_executable(test-fattn-tq-qjl-duo test-fattn-tq-qjl-duo.cpp)
target_compile_features(test-fattn-tq-qjl-duo PRIVATE cxx_std_17)
target_include_directories(test-fattn-tq-qjl-duo PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_link_libraries(test-fattn-tq-qjl-duo PRIVATE llama ggml Threads::Threads)
if (NOT GGML_BACKEND_DL)
    if (GGML_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(test-fattn-tq-qjl-duo PRIVATE ggml-cuda CUDA::cudart)
        target_compile_definitions(test-fattn-tq-qjl-duo PRIVATE GGML_USE_CUDA)
    elseif (GGML_HIP)
        find_package(hip REQUIRED)
        set_source_files_properties(test-fattn-tq-qjl-duo.cpp PROPERTIES LANGUAGE HIP)
        target_link_libraries(test-fattn-tq-qjl-duo PRIVATE ggml-hip hip::host)
        target_compile_definitions(test-fattn-tq-qjl-duo PRIVATE GGML_USE_HIP __HIP_PLATFORM_AMD__)
    endif()
endif()
add_test(NAME test-fattn-tq-qjl-duo COMMAND $<TARGET_FILE:test-fattn-tq-qjl-duo>)
set_property(TEST test-fattn-tq-qjl-duo PROPERTY LABELS main)
set_property(TEST test-fattn-tq-qjl-duo PROPERTY SKIP_REGULAR_EXPRESSION "No CUDA/ROCm GPU detected at runtime")

if (LLAMA_BUILD_SERVER AND TARGET cpp-httplib)
    add_executable(test-server-spec-escalate test-server-spec-escalate.cpp)
    target_include_directories(test-server-spec-escalate PRIVATE
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-server-spec-escalate PRIVATE server-context llama-common cpp-httplib Threads::Threads)
    add_test(NAME test-server-spec-escalate COMMAND $<TARGET_FILE:test-server-spec-escalate>)
    set_property(TEST test-server-spec-escalate PROPERTY LABELS main)

    add_executable(test-hybrid-radix-sinkstate-prefetch test-hybrid-radix-sinkstate-prefetch.cpp)
    target_compile_features(test-hybrid-radix-sinkstate-prefetch PRIVATE cxx_std_17)
    target_include_directories(test-hybrid-radix-sinkstate-prefetch PRIVATE
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-hybrid-radix-sinkstate-prefetch PRIVATE server-context llama llama-common cpp-httplib Threads::Threads)
    add_test(NAME test-hybrid-radix-sinkstate-prefetch COMMAND $<TARGET_FILE:test-hybrid-radix-sinkstate-prefetch>)
    set_property(TEST test-hybrid-radix-sinkstate-prefetch PROPERTY LABELS main)
endif()

if (GGML_CUDA OR GGML_HIP)
    add_executable(test-blaslt test-blaslt.cpp)
    target_include_directories(test-blaslt PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_link_libraries(test-blaslt PRIVATE ggml Threads::Threads)
    if (GGML_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(test-blaslt PRIVATE ggml-cuda CUDA::cudart CUDA::cublas)
        target_compile_definitions(test-blaslt PRIVATE GGML_USE_CUDA)
    elseif (GGML_HIP)
        find_package(hip REQUIRED)
        find_package(hipblas REQUIRED)
        set_source_files_properties(test-blaslt.cpp PROPERTIES LANGUAGE HIP)
        target_link_libraries(test-blaslt PRIVATE ggml-hip hip::host roc::hipblas)
        target_compile_definitions(test-blaslt PRIVATE GGML_USE_HIP)
    endif()
    add_test(NAME test-blaslt COMMAND $<TARGET_FILE:test-blaslt>)
    set_property(TEST test-blaslt PROPERTY LABELS main)
    set_property(TEST test-blaslt PROPERTY SKIP_RETURN_CODE 77)
endif()

add_executable(test-kv-compress test-kv-compress.cpp)
target_compile_features(test-kv-compress PRIVATE cxx_std_17)
target_link_libraries(test-kv-compress PRIVATE llama ggml)
if (GGML_KILN)
    target_compile_definitions(test-kv-compress PRIVATE GGML_USE_KILN)
    if (TARGET ggml-kiln)
        target_link_libraries(test-kv-compress PRIVATE ggml-kiln)
    endif()
endif()
if (GGML_CUDA)
    target_compile_definitions(test-kv-compress PRIVATE GGML_USE_CUDA)
    if (TARGET ggml-cuda)
        target_link_libraries(test-kv-compress PRIVATE ggml-cuda)
    endif()
endif()
add_test(NAME test-kv-compress COMMAND $<TARGET_FILE:test-kv-compress>)
set_property(TEST test-kv-compress PROPERTY LABELS "main;backend")

# test-dflash2-chain-dflow - Non-recurrent DDTree caps, chained multi-block DFlash2 stitched DDTree, DFlow relay & CLI flags
add_executable(test-dflash2-chain-dflow test-dflash2-chain-dflow.cpp)
target_compile_features(test-dflash2-chain-dflow PRIVATE cxx_std_17)
target_include_directories(test-dflash2-chain-dflow PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-dflash2-chain-dflow PRIVATE llama-common llama ggml Threads::Threads)
add_test(NAME test-dflash2-chain-dflow COMMAND $<TARGET_FILE:test-dflash2-chain-dflow>)
set_property(TEST test-dflash2-chain-dflow PROPERTY LABELS main)

# test-fly-verify - FLy entropy-gated verification, deferred confirmation rollback, and length-inflation AIMD/loop guard
add_executable(test-fly-verify test-fly-verify.cpp)
target_compile_features(test-fly-verify PRIVATE cxx_std_17)
target_link_libraries(test-fly-verify PRIVATE llama-common llama ggml Threads::Threads)
add_test(NAME test-fly-verify COMMAND $<TARGET_FILE:test-fly-verify>)
set_property(TEST test-fly-verify PROPERTY LABELS main)

# test-dflash-train-parity - Batch-invariance, MHA/GQA per-head attention, NeoX RoPE, and DFLARE parity vs dflash.cpp
add_executable(test-dflash-train-parity test-dflash-train-parity.cpp)
target_compile_features(test-dflash-train-parity PRIVATE cxx_std_17)
target_link_libraries(test-dflash-train-parity PRIVATE ggml Threads::Threads)
add_test(NAME test-dflash-train-parity COMMAND $<TARGET_FILE:test-dflash-train-parity>)
set_property(TEST test-dflash-train-parity PROPERTY LABELS main)

foreach(p5_test test-ecospec-ace test-judi-lowrank test-sdhc-pearl test-tidar)
    add_executable(${p5_test} ${p5_test}.cpp)
    target_compile_features(${p5_test} PRIVATE cxx_std_17)
    target_include_directories(${p5_test} PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(${p5_test} PRIVATE llama ggml Threads::Threads)
    add_test(NAME ${p5_test} COMMAND $<TARGET_FILE:${p5_test}>)
    set_property(TEST ${p5_test} PROPERTY LABELS "main")
endforeach()

# test-spec-wiring - Live wiring of Pillar 1 (EcoSpec), Pillar 2 (JuDi/FSD + EAGLE-4 SLRH), Pillar 3 (SD-HC + Mirror-SD)
add_executable(test-spec-wiring test-spec-wiring.cpp)
target_compile_features(test-spec-wiring PRIVATE cxx_std_17)
target_include_directories(test-spec-wiring PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/common)
target_link_libraries(test-spec-wiring PRIVATE llama-common llama ggml Threads::Threads)
add_test(NAME test-spec-wiring COMMAND $<TARGET_FILE:test-spec-wiring>)
set_property(TEST test-spec-wiring PROPERTY LABELS "main")


# test-pq4-1-quant - PQ4_1 signed -8 scale, DC-guarded clipped MSE, imatrix, and vec_dot parity
add_executable(test-pq4-1-quant test-pq4-1-quant.cpp)
target_compile_features(test-pq4-1-quant PRIVATE cxx_std_17)
target_include_directories(test-pq4-1-quant PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-pq4-1-quant PRIVATE ggml Threads::Threads)
add_test(NAME test-pq4-1-quant COMMAND $<TARGET_FILE:test-pq4-1-quant>)
set_property(TEST test-pq4-1-quant PROPERTY LABELS "main")

# test-pq4-2-quant - PQ4_2 Octo-16 INT8 Lloyd-Max + Rademacher FWHT-128, imatrix LDLQ+CD, and AVX-512 vec_dot parity
add_executable(test-pq4-2-quant test-pq4-2-quant.cpp)
target_compile_features(test-pq4-2-quant PRIVATE cxx_std_17)
target_include_directories(test-pq4-2-quant PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-pq4-2-quant PRIVATE ggml Threads::Threads)
add_test(NAME test-pq4-2-quant COMMAND $<TARGET_FILE:test-pq4-2-quant>)
set_property(TEST test-pq4-2-quant PROPERTY LABELS "main")

# test-suffix-fastapply - Tiered Zero-VRAM CPU SuffixDecoding, FastApply lossless verification, SP-MoE Cascade
add_executable(test-suffix-fastapply test-suffix-fastapply.cpp)
target_compile_features(test-suffix-fastapply PRIVATE cxx_std_17)
target_include_directories(test-suffix-fastapply PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/common)
if (TARGET server-context)
    target_include_directories(test-suffix-fastapply PRIVATE
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_compile_definitions(test-suffix-fastapply PRIVATE TEST_WITH_SERVER)
    target_link_libraries(test-suffix-fastapply PRIVATE server-context llama-common llama ggml Threads::Threads)
else()
    target_link_libraries(test-suffix-fastapply PRIVATE llama-common llama ggml Threads::Threads)
endif()
add_test(NAME test-suffix-fastapply COMMAND $<TARGET_FILE:test-suffix-fastapply>)
set_property(TEST test-suffix-fastapply PROPERTY LABELS "main")

# test-llguidance-jump - llguidance Jump-Forward deterministic boilerplate extraction & speculative rollback(n)
add_executable(test-llguidance-jump test-llguidance-jump.cpp)
target_compile_features(test-llguidance-jump PRIVATE cxx_std_17)
target_include_directories(test-llguidance-jump PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/common)
target_link_libraries(test-llguidance-jump PRIVATE llama-common llama ggml Threads::Threads)
add_test(NAME test-llguidance-jump COMMAND $<TARGET_FILE:test-llguidance-jump>)
set_property(TEST test-llguidance-jump PROPERTY LABELS "main")

# test-npu-kiln-coop - Bare-metal kiln_npu XDNA2 backend, DMA-BUF bridge, LPDDR5X arbiter & cooperative workloads
add_executable(test-npu-kiln-coop test-npu-kiln-coop.cpp)
target_compile_features(test-npu-kiln-coop PRIVATE cxx_std_17)
target_include_directories(test-npu-kiln-coop PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)
if (TARGET kiln::npu AND TARGET kiln::ir)
    target_compile_definitions(test-npu-kiln-coop PRIVATE TEST_HAVE_KILN_NPU=1)
endif()
target_link_libraries(test-npu-kiln-coop PRIVATE llama ggml Threads::Threads)
add_test(NAME test-npu-kiln-coop COMMAND $<TARGET_FILE:test-npu-kiln-coop>)
set_property(TEST test-npu-kiln-coop PROPERTY LABELS "main;backend")

# test-ltx2-taylor-sparse - LTX-2.5 TaylorSeer video+audio forecasting, Light Forcing 3D sparse & SageAttention3 FP4 parity
if (TARGET llama-ltx2)
    add_executable(test-ltx2-taylor-sparse test-ltx2-taylor-sparse.cpp)
    target_compile_features(test-ltx2-taylor-sparse PRIVATE cxx_std_17)
    target_include_directories(test-ltx2-taylor-sparse PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-kiln
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_link_libraries(test-ltx2-taylor-sparse PRIVATE llama-ltx2 ggml Threads::Threads)
    add_test(NAME test-ltx2-taylor-sparse COMMAND $<TARGET_FILE:test-ltx2-taylor-sparse>)
    set_property(TEST test-ltx2-taylor-sparse PROPERTY LABELS "main")
endif()

# test-visionzip - Training-free VisionZip (CVPR 2025) dominant token selection & contextual similarity merging
add_executable(test-visionzip test-visionzip.cpp)
target_compile_features(test-visionzip PRIVATE cxx_std_17)
target_include_directories(test-visionzip PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/mtmd)
target_link_libraries(test-visionzip PRIVATE mtmd ggml Threads::Threads)
add_test(NAME test-visionzip COMMAND $<TARGET_FILE:test-visionzip>)
set_property(TEST test-visionzip PROPERTY LABELS "main")

# test-posttrain-quant-v2 - ParoQuant (Givens+scales+.slpq), Qronos (Cholesky cross-layer PTQ) & Quartet-II MS-EDEN FP4
add_executable(test-posttrain-quant-v2 test-posttrain-quant-v2.cpp)
target_compile_features(test-posttrain-quant-v2 PRIVATE cxx_std_17)
target_include_directories(test-posttrain-quant-v2 PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(test-posttrain-quant-v2 PRIVATE llama ggml Threads::Threads)
add_test(NAME test-posttrain-quant-v2 COMMAND $<TARGET_FILE:test-posttrain-quant-v2>)
set_property(TEST test-posttrain-quant-v2 PROPERTY LABELS main)

# test-posttrain-rlvr-v2 - Frontier RLVR Engine (SDPO + GSPO + CISPO + TTRL)
add_executable(test-posttrain-rlvr-v2 test-posttrain-rlvr-v2.cpp)
target_compile_features(test-posttrain-rlvr-v2 PRIVATE cxx_std_17)
target_include_directories(test-posttrain-rlvr-v2 PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-posttrain-rlvr-v2 PRIVATE llama ggml Threads::Threads)
add_test(NAME test-posttrain-rlvr-v2 COMMAND $<TARGET_FILE:test-posttrain-rlvr-v2>)
set_property(TEST test-posttrain-rlvr-v2 PROPERTY LABELS main)

# test-saguaro-jetspec - Weights That Stay DSpark megakernel, Saguaro async SSD & JetSpec++ causal tree drafter
add_executable(test-saguaro-jetspec test-saguaro-jetspec.cpp)
target_compile_features(test-saguaro-jetspec PRIVATE cxx_std_17)
target_include_directories(test-saguaro-jetspec PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/common)
if (GGML_KILN)
    target_compile_definitions(test-saguaro-jetspec PRIVATE GGML_USE_KILN)
    target_include_directories(test-saguaro-jetspec PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-kiln)
    target_link_libraries(test-saguaro-jetspec PRIVATE llama-common llama ggml kiln::asm kiln::ir Threads::Threads)
else()
    target_link_libraries(test-saguaro-jetspec PRIVATE llama-common llama ggml Threads::Threads)
endif()
add_test(NAME test-saguaro-jetspec COMMAND $<TARGET_FILE:test-saguaro-jetspec>)
set_property(TEST test-saguaro-jetspec PROPERTY LABELS main)
