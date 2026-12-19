set(TARGET llama-finetune)
add_executable(${TARGET} finetune.cpp finetune-ckpt.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)   # the tensor-parallel trainer (src/llama-tp-train.h), as tools/tp-worker
target_compile_features(${TARGET} PRIVATE cxx_std_17)

set(TARGET_VLM llama-finetune-vlm)
add_executable(${TARGET_VLM} finetune-vlm.cpp vlm-dataset.cpp vlm-training.cpp vlm-eval-ocr.cpp)
install(TARGETS ${TARGET_VLM} RUNTIME)
target_link_libraries(${TARGET_VLM} PRIVATE llama-common llama mtmd cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(${TARGET_VLM} PRIVATE
    ${CMAKE_SOURCE_DIR}/tools/mtmd
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/src)
target_compile_features(${TARGET_VLM} PRIVATE cxx_std_17)

set(TARGET_HE llama-heldout-eval)
add_executable(${TARGET_HE} heldout-eval.cpp)
install(TARGETS ${TARGET_HE} RUNTIME)
target_link_libraries(${TARGET_HE} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET_HE} PRIVATE cxx_std_17)
