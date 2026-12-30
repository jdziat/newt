# Stage 5 JetSpec++ Causal Parallel Tree Drafter Distillation CLI
add_executable(llama-jetspec-train
    stage5-jetspec.cpp
)
target_compile_features(llama-jetspec-train PRIVATE cxx_std_17)
target_include_directories(llama-jetspec-train PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/common
    ${PROJECT_SOURCE_DIR}/vendor
)
target_link_libraries(llama-jetspec-train PRIVATE llama-common llama ggml Threads::Threads)
install(TARGETS llama-jetspec-train RUNTIME)
