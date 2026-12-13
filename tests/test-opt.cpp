// TODO refactor

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <cmath>
#include <cinttypes>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define TEST_LOG(...)       printf(__VA_ARGS__)

static bool almost_equal(const double a, const double b, const double atol) {
    return fabs(a - b) < atol;
}

constexpr int64_t ne_datapoint = 2;
constexpr int64_t ne_label     = 1;
constexpr int64_t ndata        = 6;

struct helper_ctx_data {
    std::vector<ggml_opt_dataset_t>   datasets_supervised;
    std::vector<struct ggml_tensor *> data_batch;
    std::vector<struct ggml_tensor *> labels_batch;

    ggml_opt_dataset_t       dataset_unsupervised;
    struct ggml_context    * ctx_static;
    struct ggml_context    * ctx_compute;
    struct ggml_opt_params   opt_params;
    ggml_opt_context_t       opt_ctx;
    struct ggml_tensor     * inputs;
    struct ggml_tensor     * weights;
    struct ggml_tensor     * outputs;
    ggml_backend_buffer_t    buf;
    ggml_opt_result_t        result;
    ggml_opt_result_t        result2;
};

// These default values make it easier to check optimization results vs. expected values.
static ggml_opt_optimizer_params helper_get_test_opt_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(userdata);

    result.adamw.alpha = 1.0f;
    result.adamw.beta1 = 0.0f;
    result.adamw.beta2 = 0.0f;
    result.adamw.eps   = 0.0f;
    result.adamw.wd    = 0.0f;
    result.sgd.wd      = 0.0f;
    result.sgd.alpha   = 1.0f;

    return result;
}

static helper_ctx_data helper_get_ctx_data(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t    backend_sched,
        ggml_backend_t          backend,
        const bool              init_opt_ctx       = true,
        const bool              optimizer_defaults = true,
        int64_t                 nbatch_logical     = 1,
        int64_t                 nbatch_physical    = 1,
        enum ggml_opt_loss_type loss_type          = GGML_OPT_LOSS_TYPE_SUM) {
    std::vector<ggml_opt_dataset_t> datasets(ndata);
    for (int64_t ndata_shard = 1; ndata_shard <= ndata; ++ndata_shard) {
        ggml_opt_dataset_t dataset = ggml_opt_dataset_init(
            GGML_TYPE_F32, GGML_TYPE_F32, ne_datapoint, ne_label, ndata, ndata_shard);

        float * data   = ggml_get_data_f32(ggml_opt_dataset_data(  dataset));
        float * labels = ggml_get_data_f32(ggml_opt_dataset_labels(dataset));

        for (int64_t idata = 0; idata < ndata; ++idata) {
            for (int64_t id = 0; id < ne_datapoint; ++id) {
                data[  idata*ne_datapoint + id] =     16*idata + id;
            }
            for (int64_t il = 0; il < ne_label;     ++il) {
                labels[idata*ne_label     + il] = 16*(16*idata + il);
            }
        }

        datasets[ndata_shard-1] = dataset;
    }

    ggml_opt_dataset_t dataset_unsupervised = ggml_opt_dataset_init(
        GGML_TYPE_F32, GGML_TYPE_F32, 1, 0, ndata, /*ndata_shard =*/ 1);

    float * data = ggml_get_data_f32(ggml_opt_dataset_data(dataset_unsupervised));

    for (int64_t idata = 0; idata < ndata; ++idata) {
        data[idata] = idata;
    }

    struct ggml_context * ctx_static;
    struct ggml_context * ctx_compute;
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ (2*ndata + 2)*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_static = ggml_init(params);
    }
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_compute = ggml_init(params);
    }

    std::vector<struct ggml_tensor *>   data_batch(ndata);
    std::vector<struct ggml_tensor *> labels_batch(ndata);
    for (int64_t ndata_batch = 1; ndata_batch <= ndata; ++ndata_batch) {
        data_batch[ndata_batch-1]   = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, ndata_batch*ne_datapoint);
        labels_batch[ndata_batch-1] = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, ndata_batch*ne_label);
    }

    struct ggml_tensor * inputs = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, nbatch_physical);
    ggml_set_name(inputs, "inputs");

    struct ggml_tensor * weights = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(weights, "weights");
    ggml_set_param(weights);

    struct ggml_tensor * intermediary = ggml_add(ctx_compute, inputs, weights);

    struct ggml_tensor * outputs = ggml_scale(ctx_compute, intermediary, 1.0f);
    ggml_set_name(outputs, "outputs");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    const float w0 = float(ndata)/2;
    ggml_backend_tensor_set(weights, &w0, 0, sizeof(float));

    GGML_ASSERT(nbatch_logical % nbatch_physical == 0);
    const int32_t opt_period = nbatch_logical / nbatch_physical;

    struct ggml_opt_params opt_params = ggml_opt_default_params(backend_sched, loss_type);
    opt_params.ctx_compute = ctx_compute;
    opt_params.inputs      = inputs;
    opt_params.outputs     = outputs;
    opt_params.opt_period  = opt_period;
    opt_params.optimizer   = optim;
    if (!optimizer_defaults) {
        opt_params.get_opt_pars = helper_get_test_opt_pars;
    }
    GGML_ASSERT(opt_params.get_opt_pars);
    ggml_opt_context_t opt_ctx = init_opt_ctx ? ggml_opt_init(opt_params) : nullptr;
    GGML_ASSERT(!opt_ctx || ggml_opt_context_optimizer_type(opt_ctx) == opt_params.optimizer);

    ggml_opt_result_t result  = ggml_opt_result_init();
    ggml_opt_result_t result2 = ggml_opt_result_init();

    return {datasets, data_batch, labels_batch, dataset_unsupervised, ctx_static, ctx_compute, opt_params, opt_ctx, inputs, weights, outputs, buf, result, result2};
}

static void helper_free_ctx_data(struct helper_ctx_data ctx_data) {
    ggml_opt_result_free(ctx_data.result);
    ggml_opt_result_free(ctx_data.result2);
    ggml_opt_free(ctx_data.opt_ctx);
    ggml_backend_buffer_free(ctx_data.buf);
    ggml_free(ctx_data.ctx_static);
    ggml_free(ctx_data.ctx_compute);
    for (ggml_opt_dataset_t dataset : ctx_data.datasets_supervised) {
        ggml_opt_dataset_free(dataset);
    }
    ggml_opt_dataset_free(ctx_data.dataset_unsupervised);
}

static void print_ok(bool subtest_ok) {
    printf(subtest_ok ? "\033[1;32mOK\033[0m\n" : "\033[1;31mFAIL\033[0m\n");
}

static void helper_after_test(
        enum ggml_opt_optimizer_type optim,
        const char * func, const bool high_level, const std::string options,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    printf("  %s(high_level=%s%s, subtest=%s, optimizer=%s): ",
           func, high_level ? "yes" : "no", options.c_str(), subtest.c_str(), ggml_opt_optimizer_name(optim));
    print_ok(subtest_ok);
    if (subtest_ok)
        npass++;
    ntest++;
}

static void print_ok(const char * func, bool subtest_ok, int & npass, int & ntest, const char * args = "") {
    printf("  %s(%s): ", func, args);
    print_ok(subtest_ok);
    if (subtest_ok)
        npass++;
    ++ntest;
}

static std::pair<int, int> test_dataset(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend, const bool shuffle) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend);

    for (int64_t ndata_shard = 1; ndata_shard <= ndata; ++ndata_shard) {
        ggml_opt_dataset_t dataset = cd.datasets_supervised[ndata_shard-1];

        if (shuffle) {
            ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        }

        for (int64_t ndata_batch = 1; ndata_batch <= ndata; ++ndata_batch) {
            if (ndata_batch % ndata_shard != 0) {
                continue;
            }
            bool subtest_ok = true;

            struct ggml_tensor *   data_batch =   cd.data_batch[ndata_batch-1];
            struct ggml_tensor * labels_batch = cd.labels_batch[ndata_batch-1];

            std::vector<float>   data(ggml_nelements(  data_batch));
            std::vector<float> labels(ggml_nelements(labels_batch));

            std::vector<int64_t> idata_shuffled;
            const int64_t nbatches = ndata / ndata_batch;
            for (int64_t ibatch = 0; ibatch < nbatches; ++ibatch) {
                ggml_opt_dataset_get_batch(dataset, data_batch, labels_batch, ibatch);

                ggml_backend_tensor_get(  data_batch,   data.data(), 0, ggml_nbytes(  data_batch));
                ggml_backend_tensor_get(labels_batch, labels.data(), 0, ggml_nbytes(labels_batch));

                for (int64_t idata_batch = 0; idata_batch < ndata_batch; ++idata_batch) {
                    const int64_t idata = ibatch*ndata_batch + idata_batch;
                    const int64_t idata_found = data[idata_batch*ne_datapoint] / 16;
                    subtest_ok = subtest_ok && (shuffle || idata_found == idata);
                    idata_shuffled.push_back(idata_found);

                    for (int64_t id = 0; id < ne_datapoint; ++id) {
                        if (data[  idata_batch*ne_datapoint + id] != 16*idata_found + id) {
                            subtest_ok = false;
                        }
                    }
                    for (int64_t il = 0; il < ne_label;     ++il) {
                        if (labels[idata_batch*ne_label     + il] != 16*(16*idata_found + il)) {
                            subtest_ok = false;
                        }
                    }
                }
            }

            if (!shuffle || ndata % ndata_batch == 0) {
                const int ndata_max = (ndata / ndata_batch) * ndata_batch;

                for (int64_t idata = 0; subtest_ok && idata < ndata_max; ++idata) {
                    int ninstances = 0;
                    for (int64_t id : idata_shuffled) {
                        ninstances += id == idata;
                    }
                    if (ninstances != 1) {
                        subtest_ok = false;
                    }
                }
            }

            printf("  %s(shuffle=%s, ndata_shard=%" PRId64 ", ndata_batch=%" PRId64 "): ",
                   __func__, shuffle ? "yes" : "no", ndata_shard, ndata_batch);
            if (subtest_ok) {
                printf("\033[1;32mOK\033[0m\n");
                npass++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ntest++;
        }
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_grad(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false,
    /*nbatch_logical =*/ 999999, /*nbatch_physical =*/ 1);

    std::vector<float> grad_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        grad_history[idata] = NAN;
    }

    for (int idata = 0; idata < ndata; ++idata) {
        const float idataf = idata;
        ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
        // leaked
        ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
        ggml_opt_eval(cd.opt_ctx, cd.result);
        ggml_backend_tensor_get(ggml_opt_grad_acc(cd.opt_ctx, cd.weights), grad_history.data() + idata, 0, sizeof(float));
    }

    {
        bool subtest_ok = true;
        for (int idata = 0; idata < ndata; ++idata) {
            if (grad_history[idata] != idata + 1) {
                subtest_ok = false;
            }
        }
        printf("  %s(): ", __func__);
        if (subtest_ok) {
            printf("\033[1;32mOK\033[0m\n");
            npass++;
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
        ntest++;
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static void helper_after_test_forward_backward(
        enum ggml_opt_optimizer_type optim,
        const char * func, const bool high_level, const bool shuffle,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    std::string options = ", shuffle=";
    options += shuffle ? "yes" : "no";
    helper_after_test(optim, func, high_level, options, subtest, subtest_ok, ntest, npass);
}

static std::pair<int, int> test_forward_backward(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend, const bool high_level, const bool shuffle) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false);
    struct ggml_tensor * loss = ggml_opt_loss(cd.opt_ctx);

    std::vector<float> loss_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        loss_history[idata] = NAN;
    }

    {
        int64_t ndata;
        ggml_opt_result_ndata(cd.result, &ndata);
        double loss;
        double loss_unc;
        ggml_opt_result_loss(cd.result, &loss, &loss_unc);
        double accuracy;
        double accuracy_unc;
        ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
        const bool subtest_ok = ndata == 0 && almost_equal(loss, 0.0, 1e-6) && std::isnan(loss_unc) && std::isnan(accuracy) && std::isnan(accuracy_unc);
        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "results_initial", subtest_ok, ntest, npass);
    }

    if (high_level) {
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;
        if (shuffle) {
            ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        }
        ggml_opt_epoch(cd.opt_ctx, dataset, nullptr, cd.result, 0, nullptr, nullptr);
    } else {
        for (int idata = 0; idata < ndata; ++idata) {
            const float idataf = idata;
            ggml_opt_alloc(cd.opt_ctx, /*backward =*/ false);
            ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
            ggml_opt_eval(cd.opt_ctx, cd.result);
            ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
        }
    }

    {
        float weights;
        ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
        const bool subtest_ok = almost_equal(weights, ndata/2, 1e-10);
        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "weights_after_forward", subtest_ok, ntest, npass);
    }
    {
        constexpr double atol = 1e-10;

        int64_t ndata;
        ggml_opt_result_ndata(cd.result, &ndata);
        bool subtest_ok = ndata == 6;

        double loss;
        double loss_unc;
        ggml_opt_result_loss(cd.result, &loss, &loss_unc);
        subtest_ok = subtest_ok && almost_equal(loss, 33.0, atol) && almost_equal(loss_unc, sqrt(3.5), atol);

        double accuracy;
        double accuracy_unc;
        ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
        subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "results_after_forward", subtest_ok, ntest, npass);
    }

    float w0;
    ggml_backend_tensor_get(cd.weights, &w0, 0, sizeof(float));
    for (int i = 0; i < 10; ++i) {
        ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
        // leaked.
        ggml_opt_eval(cd.opt_ctx, cd.result);
    }
    ggml_backend_tensor_set(cd.weights, &w0, 0, sizeof(float));

    ggml_opt_reset(cd.opt_ctx, /*optimizer =*/ false);
    ggml_opt_result_reset(cd.result);

    for (int64_t idata = 0; idata < ndata; ++idata) {
        loss_history[idata] = NAN;
    }

    if (high_level) {
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;
        if (shuffle) {
            ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        }
        ggml_opt_epoch(cd.opt_ctx, dataset, cd.result, nullptr, ndata, nullptr, nullptr);
    } else {
        for (int idata = 0; idata < ndata; ++idata) {
            const float idataf = idata;
            ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
            ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
            ggml_opt_eval(cd.opt_ctx, cd.result);
            ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
        }
    }

    {
        float weights;
        ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
        const bool subtest_ok = almost_equal(weights, -ndata * 0.5, 1e-10);
        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "weights_after_forward_backward", subtest_ok, ntest, npass);
    }
    {
        int64_t ndata;
        ggml_opt_result_ndata(cd.result, &ndata);
        bool subtest_ok = ndata == 6;

        double loss;
        double loss_unc;
        ggml_opt_result_loss(cd.result, &loss, &loss_unc);
        subtest_ok = subtest_ok && almost_equal(loss, 18.0, 1e-10) && (shuffle || loss_unc == 0.0);

        double accuracy;
        double accuracy_unc;
        ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
        subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "result_after_forward_backward", subtest_ok, ntest, npass);
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_epoch_vs_fit(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    float weights_epoch;
    float weights_fit;

    {
        struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true);
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;

        ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        ggml_opt_epoch(cd.opt_ctx, dataset, cd.result, nullptr, ndata, nullptr, nullptr);
        // leaked.

        ggml_backend_tensor_get(cd.weights, &weights_epoch, 0, ggml_nbytes(cd.weights));
        helper_free_ctx_data(cd);
    }
    {
        struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ false);
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;

        ggml_opt_fit(backend_sched, cd.ctx_compute, cd.inputs, cd.outputs, dataset, GGML_OPT_LOSS_TYPE_SUM,
                     optim, ggml_opt_get_default_optimizer_params, 1, 1, 0.0f, true);

        ggml_backend_tensor_get(cd.weights, &weights_fit, 0, ggml_nbytes(cd.weights));
        helper_free_ctx_data(cd);
    }

    const bool subtest_ok = weights_epoch == weights_fit;

    print_ok(__func__, subtest_ok, npass, ntest);

    return std::make_pair(npass, ntest);
}

static void helper_after_test_idata_split(
        enum ggml_opt_optimizer_type optim,
        const char * func, const bool high_level, const int epoch,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    std::string options = ", epoch=";
    options += std::to_string(epoch);
    helper_after_test(optim, func, high_level, options, subtest, subtest_ok, ntest, npass);
}

static std::pair<int, int> test_idata_split(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend, const bool high_level) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false);
    struct ggml_tensor * loss = ggml_opt_loss(cd.opt_ctx);
    const int idata_split = ndata * 2/3;

    std::vector<float> loss_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        loss_history[idata] = NAN;
    }

    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    for (int epoch = 1; epoch <= 4; ++epoch) {
        if (high_level) {
            ggml_opt_epoch(cd.opt_ctx, cd.dataset_unsupervised, cd.result, cd.result2, idata_split, nullptr, nullptr);
        } else {
            int idata = 0;
            for (; idata < idata_split; ++idata) {
                const float idataf = idata;
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
                ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
                ggml_opt_eval(cd.opt_ctx, cd.result);
                ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
            }
            for (; idata < ndata; ++idata) {
                const float idataf = idata;
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ false);
                ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
                ggml_opt_eval(cd.opt_ctx, cd.result2);
                ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
            }
        }

        if (adamw) {
            float weights;
            ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
            const bool subtest_ok = almost_equal(weights, ndata/2 - epoch*idata_split, 1e-10);
            helper_after_test_idata_split(optim, __func__, high_level, epoch, "weights", subtest_ok, ntest, npass);
        }
        if (adamw) {
            constexpr double atol = 1e-10;

            int64_t ndata_result;
            ggml_opt_result_ndata(cd.result, &ndata_result);
            bool subtest_ok = ndata_result == idata_split;

            double loss;
            double loss_unc;
            ggml_opt_result_loss(cd.result, &loss, &loss_unc);
            subtest_ok = subtest_ok && almost_equal(loss, 28.0 - epoch*16.0, atol) && almost_equal(loss_unc, 0.0, atol);

            double accuracy;
            double accuracy_unc;
            ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
            subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

            helper_after_test_idata_split(optim, __func__, high_level, epoch, "results_backward", subtest_ok, ntest, npass);
        }
        if (adamw) {
            constexpr double atol = 1e-10;

            int64_t ndata_result;
            ggml_opt_result_ndata(cd.result2, &ndata_result);
            bool subtest_ok = ndata_result == ndata - idata_split;

            double loss;
            double loss_unc;
            ggml_opt_result_loss(cd.result2, &loss, &loss_unc);
            subtest_ok = subtest_ok && almost_equal(loss, 15.0 - epoch*8, atol) && almost_equal(loss_unc, sqrt(0.5), atol);

            double accuracy;
            double accuracy_unc;
            ggml_opt_result_accuracy(cd.result2, &accuracy, &accuracy_unc);
            subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

            helper_after_test_idata_split(optim, __func__, high_level, epoch, "results_forward", subtest_ok, ntest, npass);
        }

        ggml_opt_result_reset(cd.result);
        ggml_opt_result_reset(cd.result2);
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static void helper_after_test_gradient_accumulation(
        enum ggml_opt_optimizer_type optim,
        const char * func, const int nbatch_physical, const enum ggml_opt_loss_type loss_type, const int epoch,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    std::string options = ", nbatch_physical=";
    options += std::to_string(nbatch_physical);
    options += ", loss_type=";
    options += loss_type == GGML_OPT_LOSS_TYPE_MEAN ? "mean" : "sum";
    options += ", epoch=";
    options += std::to_string(epoch);
    helper_after_test(optim, func, false, options, subtest, subtest_ok, ntest, npass);
}

static std::pair<int, int> test_gradient_accumulation(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend, const int32_t nbatch_physical, const enum ggml_opt_loss_type loss_type) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(
        optim,
        backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false, /*nbatch_logical =*/ 6, nbatch_physical, loss_type);

    std::vector<float> grad_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        grad_history[idata] = NAN;
    }

    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    if (adamw)
    for (int epoch = 1; epoch <= 4; ++epoch) {
        if (nbatch_physical == 1) {
            for (int idata = 0; idata < ndata; ++idata) {
                const float idataf = idata;
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
                ggml_backend_tensor_set(cd.inputs, &idataf, 0, 1*sizeof(float));
                ggml_opt_eval(cd.opt_ctx, cd.result);
                ggml_backend_tensor_get(ggml_opt_grad_acc(cd.opt_ctx, cd.weights), grad_history.data() + idata, 0, 1*sizeof(float));
            }
        } else if (nbatch_physical == 2) {
            for (int idata = 0; idata < ndata; idata += 2) {
                const float idataf[2] = {float(idata + 0), float(idata + 1)};
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
                ggml_backend_tensor_set(cd.inputs, idataf, 0, 2*sizeof(float));
                ggml_opt_eval(cd.opt_ctx, cd.result);

                grad_history[idata + 0] = 0.0f;
                ggml_backend_tensor_get(ggml_opt_grad_acc(cd.opt_ctx, cd.weights), grad_history.data() + idata + 1, 0, 1*sizeof(float));
            }
        } else {
            GGML_ASSERT(false);
        }

        {
            GGML_ASSERT(ndata == 6);
            constexpr double atol = 1e-6;
            bool subtest_ok = true;
            if (loss_type == GGML_OPT_LOSS_TYPE_SUM) {
                if (nbatch_physical == 1) {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 1.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 3.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 5.0, atol);
                } else {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 0.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 0.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 0.0, atol);
                }
                subtest_ok = subtest_ok && almost_equal(grad_history[1], 2.0, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[3], 4.0, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[5], 6.0, atol);
            } else if (loss_type == GGML_OPT_LOSS_TYPE_MEAN) {
                if (nbatch_physical == 1) {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 1.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 3.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 5.0/ndata, atol);
                } else {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 0.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 0.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 0.0/ndata, atol);
                }
                subtest_ok = subtest_ok && almost_equal(grad_history[1], 2.0/ndata, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[3], 4.0/ndata, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[5], 6.0/ndata, atol);
            } else {
                GGML_ASSERT(false);
            }
            helper_after_test_gradient_accumulation(optim, __func__, nbatch_physical, loss_type, epoch, "grads", subtest_ok, ntest, npass);
        }
        bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        if (adamw) {
            constexpr double atol = 1e-6;
            float weights;
            ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
            const bool subtest_ok = almost_equal(weights, (ndata/2) - epoch, atol);
            helper_after_test_gradient_accumulation(optim, __func__, nbatch_physical, loss_type, epoch, "weights", subtest_ok, ntest, npass);
        }
        {
            constexpr double atol = 1e-6;
            int64_t ndata_result;
            ggml_opt_result_ndata(cd.result, &ndata_result);
            bool subtest_ok = almost_equal(ndata_result, ndata/nbatch_physical, atol);

            double loss;
            ggml_opt_result_loss(cd.result, &loss, /*loss_unc =*/ nullptr);
            if (loss_type == GGML_OPT_LOSS_TYPE_SUM) {
                subtest_ok = subtest_ok && almost_equal(loss, (39.0 - epoch*6.0), atol);
            } else if (loss_type == GGML_OPT_LOSS_TYPE_MEAN) {
                subtest_ok = subtest_ok && almost_equal(loss, (39.0 - epoch*6.0) / ndata, atol);
            } else {
                GGML_ASSERT(false);
            }

            double accuracy;
            double accuracy_unc;
            ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
            subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

            helper_after_test_gradient_accumulation(optim, __func__, nbatch_physical, loss_type, epoch, "results", subtest_ok, ntest, npass);
        }

        ggml_opt_result_reset(cd.result);
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

float constexpr g_sgd_lr = 1e-4f;

int constexpr g_sgd_epochs = 900;

static ggml_opt_optimizer_params helper_get_regression_opt_pars(void * userdata) {
    int64_t epoch = *(int64_t*)userdata;
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    result.adamw.alpha = 0.1f;
    result.sgd.alpha = g_sgd_lr * std::pow(.99, 1000 * (double)epoch / g_sgd_epochs);
    result.sgd.wd = 1e-10;
    return result;
}

// The AdamW bias correction must see the number of OPTIMIZER STEPS, not the
// number of ubatches. With reuse_graphs every ubatch executes gb_opt and the
// intermediate ones are neutered to identity ops, so counting each execution
// inflated `iter` by opt_period. That only feeds the bias correction, but the
// correction is then computed against a count the moments never saw, and the
// error is not uniform: the ratio to the correct step is
// sqrt((1-b2^(kt))/(1-b2^t)) * (1-b1^t)/(1-b1^(kt)), about 1.86x at k=4,
// beta2=0.999, t=100. accum 1 is unaffected, which is why it went unnoticed.
//
// This drives IDENTICAL mean gradients through accum 1 and accum 4 and asserts
// the weights match. It fails on the pre-fix code (measured .490000/.480006/
// .470021 at accum 1 against .494189/.487529/.479999 at accum 4).
static std::pair<int, int> test_accum_bias_correction(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;
    if (optim != GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
        return std::make_pair(npass, ntest);
    }

    const int    n_updates = 6;
    float        w_ref     = 0.0f;
    bool         ok        = true;
    const float  eps_tol   = 1e-5f;

    for (int pass = 0; pass < 2; ++pass) {
        const int nbatch_physical = pass == 0 ? 1 : 4;

        // optimizer_defaults MUST be true here. The test helper's non-default
        // params set beta1 = beta2 = 0, which makes the bias correction
        // 1/(1-0^t) = 1 for every t, so `iter` cannot affect the result and the
        // test would pass with or without the fix. Real betas (0.9 / 0.999) are
        // what make the miscounted iter observable.
        struct helper_ctx_data cd = helper_get_ctx_data(
            optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ true,
            /*nbatch_logical =*/ 4, nbatch_physical, GGML_OPT_LOSS_TYPE_MEAN);

        // REQUIRED, and the reason two earlier versions of this test passed
        // with and without the fix. helper_get_ctx_data does not enable
        // reuse_graphs; without it ggml_opt_alloc selects gb_grad on
        // intermediate ubatches, so `allocated_graph == gb_opt` is already true
        // only on step ubatches and the miscount cannot occur. The Krea-2
        // trainer DOES enable it (src/llama-diffusion-train.cpp), which is
        // the configuration this test has to reproduce.
        ggml_opt_set_reuse_graphs(cd.opt_ctx, true);

        // Every ubatch sees the same input and the same label, so the mean
        // gradient over a logical batch is identical for both physical sizes.
        for (int update = 0; update < n_updates; ++update) {
            for (int ub = 0; ub < 4 / nbatch_physical; ++ub) {
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
                // Unsupervised SUM/MEAN loss on `outputs`; there is no labels
                // tensor on this helper, so the identical input is the whole
                // control we need: every ubatch sees the same x.
                for (int i = 0; i < nbatch_physical; ++i) {
                    const float x = 1.0f;
                    ggml_backend_tensor_set(cd.inputs, &x, i*sizeof(float), sizeof(float));
                }
                ggml_opt_eval(cd.opt_ctx, cd.result);
            }
        }

        float w = 0.0f;
        ggml_backend_tensor_get(cd.weights, &w, 0, sizeof(float));
        if (pass == 0) {
            w_ref = w;
        } else {
            ok = fabsf(w - w_ref) <= eps_tol * fmaxf(1.0f, fabsf(w_ref));
            if (!ok) {
                fprintf(stderr, "  %s: accum1 w=%.9f accum4 w=%.9f (must match)\n",
                        __func__, (double)w_ref, (double)w);
            }
        }
        helper_free_ctx_data(cd);
    }

    helper_after_test(optim, __func__, false, "", "accum1_equals_accum4", ok, ntest, npass);
    return std::make_pair(npass, ntest);
}

// A forward-only (validation) eval on a reused graph must be a pure loss measurement.
//
// With reuse_graphs every ubatch runs gb_opt, the superset graph that also holds the backward pass and the optimizer step. Without ggml_opt_set_forward_only the eval
// stepped the weights (pre-fix: w moved by the full alpha * grad). With the flag set the OPTIMIZER half was already neutral, but the BACKWARD half still ADDED the eval's
// gradient into the accumulators; an eval between two ubatches of one accumulation period (opt_i = 1 of 2) then leaked into the next real step. Measured on the pre-fix
// build: w after train / eval / train = 0.50 - 1.0 * (g_train + g_eval + g_train) / 2 instead of 0.50 - 1.0 * (g_train + g_train) / 2.
//
// This drives accum 2 twice: train, train (reference) and train, EVAL, train. The weights must be identical, bit for bit, and the eval must report a loss and
// change nothing else. Run for an eval whose input differs from the training input, so a leaked gradient is not equal to the training one.
static ggml_opt_optimizer_params helper_get_multi_graph_opt_pars(void * userdata);

static std::pair<int, int> test_forward_only_eval_is_pure(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    float  w_final[2] = { 0, 0 };
    float  w_mid_eval = 0.0f;
    float  w_before   = 0.0f;
    double eval_loss  = -1.0;
    for (int variant = 0; variant < 2; ++variant) {   // 0: train, train   1: train, forward-only eval, train
        // loss = sum(x * w): dL/dw = x, so a gradient that leaked from an eval at another x is visible in the weight
        struct ggml_context * ctx_static;
        struct ggml_context * ctx_compute;
        {
            struct ggml_init_params params = { /*.mem_size =*/ 4*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
            ctx_static = ggml_init(params);
            struct ggml_init_params params2 = { /*.mem_size =*/ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
            ctx_compute = ggml_init(params2);
        }
        struct ggml_tensor * w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
        ggml_set_param(w);
        struct ggml_tensor * x = ggml_new_tensor_1d(ctx_compute, GGML_TYPE_F32, 1);
        ggml_set_input(x);
        struct ggml_tensor * y = ggml_mul(ctx_compute, x, w);
        ggml_set_output(y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
        const float w0 = 0.5f;
        ggml_backend_tensor_set(w, &w0, 0, sizeof(float));

        struct ggml_cgraph * gf = ggml_new_graph(ctx_compute);
        ggml_build_forward_expand(gf, y);
        struct ggml_opt_params opt_params = ggml_opt_default_params(backend_sched, GGML_OPT_LOSS_TYPE_SUM);
        opt_params.opt_period  = 2;
        opt_params.optimizer   = optim;
        opt_params.get_opt_pars = helper_get_multi_graph_opt_pars;
        ggml_opt_context_t opt_ctx = ggml_opt_init(opt_params);
        ggml_opt_set_reuse_graphs(opt_ctx, true);
        ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, x, y);
        ggml_opt_result_t result = ggml_opt_result_init();

        auto run = [&](bool train, float xv, double * loss_out) {
            ggml_opt_alloc(opt_ctx, /*backward =*/ train);
            ggml_backend_tensor_set(x, &xv, 0, sizeof(float));
            if (!train) {
                ggml_opt_set_forward_only(opt_ctx, true);
            }
            ggml_opt_eval(opt_ctx, result);
            if (!train) {
                ggml_opt_set_forward_only(opt_ctx, false);
            }
            if (loss_out) {
                ggml_backend_tensor_get(ggml_opt_loss(opt_ctx), &xv, 0, sizeof(float));
                *loss_out = xv;
            }
        };
        ggml_backend_tensor_get(w, &w_before, 0, sizeof(float));
        run(true, 1.0f, nullptr);                                   // opt_i 0 -> 1: accumulates, no step
        if (variant == 1) {
            run(false, -5.0f, &eval_loss);                          // another input (opposite sign: a leak flips the AdamW step too): must neither step nor accumulate
            ggml_backend_tensor_get(w, &w_mid_eval, 0, sizeof(float));
        }
        run(true, 1.0f, nullptr);                                   // opt_i 1 -> 0: the optimizer step
        ggml_backend_tensor_get(w, &w_final[variant], 0, sizeof(float));

        ggml_opt_result_free(result);
        ggml_opt_free(opt_ctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx_static);
        ggml_free(ctx_compute);
    }
    const bool no_step = w_mid_eval == w_before;
    const bool same    = w_final[0] == w_final[1];
    const bool moved   = w_final[0] != w_before;                    // the reference really stepped (otherwise the comparison proves nothing)
    if (!no_step || !same || !moved) {
        fprintf(stderr, "  %s: w0 %.9f  after eval %.9f  final ref %.9f  final with eval %.9f  eval loss %.6f\n",
                __func__, (double) w_before, (double) w_mid_eval, (double) w_final[0], (double) w_final[1], eval_loss);
    }
    helper_after_test(optim, __func__, false, "", "forward_only_eval_no_step", no_step, ntest, npass);
    helper_after_test(optim, __func__, false, "", "forward_only_eval_no_gradient_leak", same && moved, ntest, npass);
    return std::make_pair(npass, ntest);
}

// A FAILED graph compute must not look like a successful step.
//
// ggml_opt_eval returns void, so it used to log the failure to stderr and then
// fall through: it advanced `iter`/`opt_i`, read opt_ctx->loss -- which on a
// failure still holds whatever the last SUCCESSFUL eval wrote -- and appended
// that stale value to `result` as a fresh datapoint. Measured on the
// pre-fix build with the abort callback below: eval 1 gave ndata 1,
// loss 0.250000000, w 0.490000010; the ABORTED eval 2 gave ndata 2 with the
// SAME loss and the SAME weight. A caller reading the loss trace saw two good
// steps.
//
// The abort callback is the public CPU one, so this needs no test hook in
// production code. It fires after the first non-empty node
// (ggml/src/ggml-cpu/ggml-cpu.c), before the loss and the optimizer nodes.
static std::pair<int, int> test_compute_failure_is_not_a_step(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    // The abort callback is a CPU-backend facility; on any other backend there
    // is no in-tree way to fail a compute deterministically, so skip loudly
    // rather than pass vacuously.
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        fprintf(stderr, "  %s: SKIP, needs the CPU backend's abort callback\n", __func__);
        return std::make_pair(npass, ntest);
    }
    // Fetched through the registry rather than linked, so this test does not
    // pull in the CPU backend's own header.
    auto set_abort = (ggml_backend_set_abort_callback_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                          "ggml_backend_set_abort_callback");
    if (!set_abort) {
        fprintf(stderr, "  %s: SKIP, ggml_backend_set_abort_callback is unavailable\n", __func__);
        return std::make_pair(npass, ntest);
    }

    struct helper_ctx_data cd = helper_get_ctx_data(
        optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false,
        /*nbatch_logical =*/ 1, /*nbatch_physical =*/ 1, GGML_OPT_LOSS_TYPE_MEAN);

    // ── one SUCCESSFUL eval, to leave a loss in the tensor ──────────────
    ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
    {
        const float x = 1.0f;
        ggml_backend_tensor_set(cd.inputs, &x, 0, sizeof(float));
    }
    ggml_opt_eval(cd.opt_ctx, cd.result);

    int64_t ndata_ok = 0;
    ggml_opt_result_ndata(cd.result, &ndata_ok);
    float w_ok = 0.0f;
    ggml_backend_tensor_get(cd.weights, &w_ok, 0, sizeof(float));
    const enum ggml_status st_ok = ggml_opt_last_compute_status(cd.opt_ctx);

    // ── one ABORTED eval ────────────────────────────────────────────────
    set_abort(backend, [](void *) { return true; }, nullptr);
    ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
    {
        const float x = 1.0f;
        ggml_backend_tensor_set(cd.inputs, &x, 0, sizeof(float));
    }
    ggml_opt_eval(cd.opt_ctx, cd.result);
    // CLEARED IMMEDIATELY: the backend is shared with every test after this one.
    set_abort(backend, nullptr, nullptr);

    int64_t ndata_after = 0;
    ggml_opt_result_ndata(cd.result, &ndata_after);
    const enum ggml_status st_after = ggml_opt_last_compute_status(cd.opt_ctx);
    float w_after = 0.0f;
    ggml_backend_tensor_get(cd.weights, &w_after, 0, sizeof(float));

    // ── a THIRD eval, with the callback already cleared ──────────────────
    //
    // Clearing eval_ready on the failure path is not enough on its own:
    // ggml_opt_alloc sets it true again, so without the poison guard this eval
    // would run a real step on parameters that may hold a partial update. The
    // backend is healthy here, so anything this appends is the guard failing,
    // not the abort.
    ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
    {
        const float x = 1.0f;
        ggml_backend_tensor_set(cd.inputs, &x, 0, sizeof(float));
    }
    ggml_opt_eval(cd.opt_ctx, cd.result);

    int64_t ndata_third = 0;
    ggml_opt_result_ndata(cd.result, &ndata_third);
    float w_third = 0.0f;
    ggml_backend_tensor_get(cd.weights, &w_third, 0, sizeof(float));
    const enum ggml_status st_third = ggml_opt_last_compute_status(cd.opt_ctx);

    const bool ok_third = ndata_third == 1 && w_third == w_after &&
                          st_third == st_after;

    const bool ok_first  = st_ok == GGML_STATUS_SUCCESS && ndata_ok == 1;
    // THE DISCRIMINATING ASSERTION. Pre-fix this is 2, with the stale loss.
    const bool ok_ndata  = ndata_after == 1;
    const bool ok_status = st_after != GGML_STATUS_SUCCESS;
    const bool ok = ok_first && ok_ndata && ok_status && ok_third;
    if (!ok) {
        fprintf(stderr, "  %s: first{status=%d ndata=%" PRId64 " w=%.9f} "
                        "aborted{status=%d ndata=%" PRId64 " w=%.9f} "
                        "third{status=%d ndata=%" PRId64 " w=%.9f} "
                        "(want ndata 1 throughout, a non-success status after the abort, "
                        "and the third eval to change nothing)\n",
                __func__, (int) st_ok, ndata_ok, (double) w_ok,
                (int) st_after, ndata_after, (double) w_after,
                (int) st_third, ndata_third, (double) w_third);
    }

    helper_free_ctx_data(cd);
    helper_after_test(optim, __func__, false, "", "abort_is_not_a_datapoint", ok, ntest, npass);
    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_high_level_compute_failure(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;
    const auto dev = ggml_backend_get_device(backend);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return {npass, ntest};
    }
    auto set_abort = (ggml_backend_set_abort_callback_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                          "ggml_backend_set_abort_callback");
    if (!set_abort) { return {npass, ntest}; }

    // Abort the second batch, after one successful callback. Neither the failed
    // batch nor any later batch may be reported as completed, in either phase.
    static ggml_backend_t callback_backend;
    static ggml_backend_set_abort_callback_t callback_set_abort;
    static int callbacks;
    callback_backend = backend;
    callback_set_abort = set_abort;
    auto callback = [](bool, ggml_opt_context_t, ggml_opt_dataset_t,
                       ggml_opt_result_t, int64_t, int64_t, int64_t) {
        ++callbacks;
        callback_set_abort(callback_backend, [](void *) { return true; }, nullptr);
    };
    for (bool train : {true, false}) {
        auto cd = helper_get_ctx_data(optim, backend_sched, backend, true, false,
                                     1, 1, GGML_OPT_LOSS_TYPE_MEAN);
        callbacks = 0;
        const auto status = ggml_opt_epoch(cd.opt_ctx, cd.dataset_unsupervised,
            train ? cd.result : nullptr, train ? nullptr : cd.result,
            train ? ndata : 0, callback, callback);
        set_abort(backend, nullptr, nullptr);
        int64_t count = 0;
        ggml_opt_result_ndata(cd.result, &count);
        const auto retry = ggml_opt_epoch(cd.opt_ctx, cd.dataset_unsupervised,
            train ? cd.result : nullptr, train ? nullptr : cd.result,
            train ? ndata : 0, callback, callback);
        int64_t retry_count = 0;
        ggml_opt_result_ndata(cd.result, &retry_count);
        const bool ok = status == GGML_STATUS_ABORTED && retry == status &&
                        callbacks == 1 && count == 1 && retry_count == 1;
        helper_free_ctx_data(cd);
        helper_after_test(optim, __func__, true, "", train ? "train" : "eval", ok, ntest, npass);
    }
    {
        auto cd = helper_get_ctx_data(optim, backend_sched, backend, false, false,
                                     1, 1, GGML_OPT_LOSS_TYPE_MEAN);
        set_abort(backend, [](void *) { return true; }, nullptr);
        const auto status = ggml_opt_fit(backend_sched, cd.ctx_compute, cd.inputs, cd.outputs,
            cd.dataset_unsupervised, GGML_OPT_LOSS_TYPE_MEAN, optim, helper_get_test_opt_pars,
            3, 1, 0.0f, true);
        set_abort(backend, nullptr, nullptr);
        helper_free_ctx_data(cd);
        helper_after_test(optim, __func__, true, "", "fit", status == GGML_STATUS_ABORTED, ntest, npass);
    }
    return {npass, ntest};
}

static std::pair<int, int> test_regression(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    // Test for simple regression with f(x) = a*x + b

    constexpr int64_t ndata_regression = 201;
    constexpr float a_true = 1.2f;
    constexpr float b_true = 3.4f;

    std::mt19937 gen(12345);
    std::normal_distribution<float> nd{0.0f, 0.1f};

    ggml_opt_dataset_t dataset = ggml_opt_dataset_init(
        GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, ndata_regression, ndata_regression);

    float * data   = ggml_get_data_f32(ggml_opt_dataset_data(  dataset));
    float * labels = ggml_get_data_f32(ggml_opt_dataset_labels(dataset));

    constexpr float x_min = -100.0f;
    constexpr float x_max =  100.0f;

    for (int64_t idata = 0; idata < ndata_regression; ++idata) {
        const float x = x_min + (x_max - x_min) * idata/(ndata_regression-1);
        const float y = a_true*x + b_true + nd(gen);

        data[idata]   = x;
        labels[idata] = y;
    }

    struct ggml_context * ctx_static;
    struct ggml_context * ctx_compute;
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 3*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_static = ggml_init(params);
    }
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_compute = ggml_init(params);
    }

    // The first dimension is the dimension of the datapoints, the second dimension is the number of datapoints.
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, 1, ndata_regression);
    ggml_set_name(x, "x");

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(a, "a");
    ggml_set_param(a);

    struct ggml_tensor * b = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(b, "b");
    ggml_set_param(b);

    struct ggml_tensor * f = ggml_add(ctx_compute, ggml_mul(ctx_compute, x, a), b);
    ggml_set_name(f, "f");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    const float a0 = 1.0f;
    const float b0 = 3.0f;
    ggml_backend_tensor_set(a, &a0, 0, sizeof(float));
    ggml_backend_tensor_set(b, &b0, 0, sizeof(float));

    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    int64_t const n_epoch = adamw ? 100 : g_sgd_epochs;
    ggml_opt_fit(backend_sched, ctx_compute, x, f, dataset, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR, optim,
                 helper_get_regression_opt_pars, n_epoch, ndata_regression, 0.0f, true);

    {
        float a_fit;
        ggml_backend_tensor_get(a, &a_fit, 0, sizeof(float));
        float b_fit;
        ggml_backend_tensor_get(b, &b_fit, 0, sizeof(float));
        float tol = adamw ? 1e-2 : 5e-2;
        const bool aok = almost_equal(a_fit, a_true, tol);
        const bool bok = almost_equal(b_fit, b_true, tol);
        const bool subtest_ok = aok && bok;
        print_ok(__func__, adamw ? subtest_ok : true, npass, ntest, "subtest=weights");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx_static);
    ggml_opt_dataset_free(dataset);

    return std::make_pair(npass, ntest);
}

// Switching between PRE-BUILT graphs of DIFFERENT SHAPES inside ONE optimizer
// context.  This is the aspect-bucketing shape: N forward graphs over the SAME
// parameters, one ggml_opt_context and one ggml_backend_sched, so that the
// AdamW moment estimates are shared by every graph instead of one set per
// graph.  The graphs are built once and reused (ggml_opt_set_reuse_graphs), so
// each step only re-allocates -- it must not re-run ggml_build_backward_expand.
//
// Would this test fail if the feature were absent?  Yes, in two independent
// ways, both checked below:
//   * subtest=graph_selected -- without per-graph bookkeeping ggml_opt_alloc
//     hands back whichever graph it built FIRST, so the second bucket's output
//     tensor is not in the allocated graph at all and the bucket's inputs are
//     never read.
//   * subtest=loss_finite/loss_down -- the second bucket's input and label
//     tensors are then never allocated, so uploading into them writes through
//     a null/stale pointer.
static bool graph_contains(struct ggml_cgraph * g, const struct ggml_tensor * t) {
    if (!g) {
        return false;
    }
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        if (ggml_graph_node(g, i) == t) {
            return true;
        }
    }
    return false;
}

// A gentle, ordinary learning rate.  helper_get_test_opt_pars uses alpha=1 with
// beta1=beta2=0, which makes every AdamW step exactly +-alpha: over an even
// number of steps the weights can land back on their initial value and
// "did the parameters move?" would be a coin flip rather than a check.
static ggml_opt_optimizer_params helper_get_multi_graph_opt_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(userdata);
    result.adamw.alpha = 0.05f;
    result.adamw.wd    = 0.0f;
    result.sgd.alpha   = 0.05f;
    result.sgd.wd      = 0.0f;
    return result;
}

static std::pair<int, int> test_multi_graph_shapes(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    constexpr int64_t ne_feat = 4;
    // Deliberately far apart so that bucket 1 forces the graph allocator's
    // chunk to GROW, which frees and re-allocates bucket 0's buffer.  A stale
    // data pointer kept across the switch is then a use-after-free, not a
    // harmless alias.
    const int64_t nrow[2] = { 3, 512 };

    struct ggml_context * ctx_static;
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 4*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_static = ggml_init(params);
    }

    // ONE parameter tensor, shared by both graphs.
    struct ggml_tensor * w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, ne_feat);
    ggml_set_name(w, "w");
    ggml_set_param(w);

    ggml_backend_buffer_t buf_static = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    {
        std::vector<float> w0(ne_feat, 0.5f);
        ggml_backend_tensor_set(w, w0.data(), 0, w0.size()*sizeof(float));
    }

    // Two pre-built forward graphs of different shapes over that one parameter.
    struct ggml_context * ctx_compute[2] = { nullptr, nullptr };
    struct ggml_cgraph  * gf[2]          = { nullptr, nullptr };
    struct ggml_tensor  * inputs[2]      = { nullptr, nullptr };
    struct ggml_tensor  * outputs[2]     = { nullptr, nullptr };
    for (int b = 0; b < 2; ++b) {
        struct ggml_init_params params = {
            /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 4*ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_compute[b] = ggml_init(params);

        inputs[b] = ggml_new_tensor_2d(ctx_compute[b], GGML_TYPE_F32, ne_feat, nrow[b]);
        ggml_set_input(inputs[b]);
        ggml_set_name(inputs[b], b == 0 ? "x0" : "x1");

        outputs[b] = ggml_mul(ctx_compute[b], inputs[b], w);
        ggml_set_output(outputs[b]);
        ggml_set_name(outputs[b], b == 0 ? "y0" : "y1");

        gf[b] = ggml_new_graph(ctx_compute[b]);
        ggml_build_forward_expand(gf[b], outputs[b]);
    }

    // Target: w == w_true, so both buckets pull the SAME parameter the same way
    // and a run that alternates buckets must still converge.
    const float w_true[ne_feat] = { 1.0f, -2.0f, 3.0f, -0.5f };

    std::mt19937 gen(4242);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<std::vector<float>> x_data(2), y_data(2);
    for (int b = 0; b < 2; ++b) {
        x_data[b].resize(ne_feat*nrow[b]);
        y_data[b].resize(ne_feat*nrow[b]);
        for (int64_t i = 0; i < nrow[b]; ++i) {
            for (int64_t j = 0; j < ne_feat; ++j) {
                const float x = ud(gen);
                x_data[b][i*ne_feat + j] = x;
                y_data[b][i*ne_feat + j] = x*w_true[j];
            }
        }
    }

    ggml_opt_params opt_params = ggml_opt_default_params(backend_sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    opt_params.optimizer       = optim;
    opt_params.get_opt_pars    = helper_get_multi_graph_opt_pars;
    ggml_opt_context_t opt_ctx = ggml_opt_init(opt_params);
    ggml_opt_set_reuse_graphs(opt_ctx, true);

    ggml_opt_result_t result = ggml_opt_result_init();

    constexpr int n_step = 8; // 4 visits per bucket, alternating
    double loss_first[2] = { 0.0, 0.0 };
    double loss_last [2] = { 0.0, 0.0 };
    bool   selected_ok   = true;
    bool   finite_ok     = true;

    for (int step = 0; step < n_step && selected_ok; ++step) {
        const int b = step % 2;

        ggml_opt_prepare_alloc(opt_ctx, ctx_compute[b], gf[b], inputs[b], outputs[b]);
        ggml_opt_alloc(opt_ctx, /*backward =*/ true);

        // The allocated graph must be THIS bucket's graph.  Checked before any
        // upload: if it is the other bucket's graph then inputs[b] was never
        // allocated and writing to it is a use-after-free / null write.
        if (!graph_contains(ggml_opt_allocated_graph(opt_ctx), outputs[b])) {
            printf("  %s: step %d bucket %d -- allocated graph does not contain this bucket's output\n",
                   __func__, step, b);
            selected_ok = false;
            break;
        }
        if (!inputs[b]->data && !inputs[b]->buffer) {
            printf("  %s: step %d bucket %d -- input tensor unallocated after ggml_opt_alloc\n",
                   __func__, step, b);
            selected_ok = false;
            break;
        }

        ggml_backend_tensor_set(inputs[b], x_data[b].data(), 0, x_data[b].size()*sizeof(float));
        struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
        ggml_backend_tensor_set(labels, y_data[b].data(), 0, y_data[b].size()*sizeof(float));

        ggml_opt_result_reset(result);
        ggml_opt_eval(opt_ctx, result);

        const double l = ggml_opt_result_loss_last(result);
        if (!std::isfinite(l)) {
            finite_ok = false;
        }
        if (step < 2) {
            loss_first[b] = l;
        }
        loss_last[b] = l;
    }

    print_ok(__func__, selected_ok, npass, ntest, "subtest=graph_selected");

    if (selected_ok) {
        print_ok(__func__, finite_ok, npass, ntest, "subtest=loss_finite");

        std::vector<float> w_fit(ne_feat);
        ggml_backend_tensor_get(w, w_fit.data(), 0, w_fit.size()*sizeof(float));
        bool moved = false;
        bool w_finite = true;
        for (int64_t j = 0; j < ne_feat; ++j) {
            moved    = moved    || fabsf(w_fit[j] - 0.5f) > 1e-4f;
            w_finite = w_finite && std::isfinite(w_fit[j]);
        }
        print_ok(__func__, moved && w_finite, npass, ntest, "subtest=params_move");

        const bool down = loss_last[0] < loss_first[0] && loss_last[1] < loss_first[1];
        print_ok(__func__, down, npass, ntest, "subtest=loss_down");
    } else {
        // Report the remaining subtests as failures rather than running them
        // against a context that is already in the wrong state.
        print_ok(__func__, false, npass, ntest, "subtest=loss_finite");
        print_ok(__func__, false, npass, ntest, "subtest=params_move");
        print_ok(__func__, false, npass, ntest, "subtest=loss_down");
    }

    ggml_opt_result_free(result);
    ggml_opt_free(opt_ctx);
    for (int b = 0; b < 2; ++b) {
        ggml_free(ctx_compute[b]);
    }
    ggml_backend_buffer_free(buf_static);
    ggml_free(ctx_static);

    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_backend(
    ggml_backend_sched_t backend_sched, ggml_backend_t backend, enum ggml_opt_optimizer_type optim) {
    int npass = 0;
    int ntest = 0;

    for (bool shuffle : {false, true}) {
        std::pair<int, int> partial = test_dataset(optim, backend_sched, backend, shuffle);
        npass += partial.first;
        ntest += partial.second;
    }
    {
        std::pair<int, int> partial = test_grad(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }
    for (bool high_level : {false, true}){
        for (bool shuffle : {false, true}) {
            if (!high_level && shuffle) {
                continue;
            }

            std::pair<int, int> partial = test_forward_backward(optim, backend_sched, backend, high_level, shuffle);
            npass += partial.first;
            ntest += partial.second;
        }
    }
    {
      std::pair<int, int> partial = test_epoch_vs_fit(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }
    for (bool high_level : {false, true}){
        std::pair<int, int> partial = test_idata_split(optim, backend_sched, backend, high_level);
        npass += partial.first;
        ntest += partial.second;
    }
    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    if (adamw) {
        for (int32_t nbatch_physical : { 2, 1 }) {
            for (enum ggml_opt_loss_type loss_type : { GGML_OPT_LOSS_TYPE_SUM, GGML_OPT_LOSS_TYPE_MEAN }) {
                std::pair<int, int> partial =
                    test_gradient_accumulation(optim, backend_sched, backend, nbatch_physical, loss_type);
                npass += partial.first;
                ntest += partial.second;
            }
        }
    }
    {
        std::pair<int, int> partial = test_regression(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }
    {
        {
            std::pair<int, int> partial = test_accum_bias_correction(optim, backend_sched, backend);
            npass += partial.first;
            ntest += partial.second;
        }
        {
            std::pair<int, int> partial = test_compute_failure_is_not_a_step(optim, backend_sched, backend);
            npass += partial.first;
            ntest += partial.second;
        }
        {
            std::pair<int, int> partial = test_high_level_compute_failure(optim, backend_sched, backend);
            npass += partial.first;
            ntest += partial.second;
        }
        {
            std::pair<int, int> partial = test_forward_only_eval_is_pure(optim, backend_sched, backend);
            npass += partial.first;
            ntest += partial.second;
        }
        std::pair<int, int> partial = test_multi_graph_shapes(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }

    return std::make_pair(npass, ntest);
}


int main(void) {
    ggml_log_set(nullptr, nullptr);
    ggml_backend_load_all();
    const size_t dev_count = ggml_backend_dev_count();
    printf("Testing %zu devices\n\n", dev_count);
    size_t n_ok = 0;

    std::vector<ggml_backend_dev_t> devs;
    std::vector<ggml_backend_t>     backends;

    for (size_t i = 0; i < dev_count; ++i) {
        devs.push_back(ggml_backend_dev_get(i));

        ggml_backend_t backend = ggml_backend_dev_init(devs[i], NULL);
        GGML_ASSERT(backend != NULL);

        auto * reg = ggml_backend_dev_backend_reg(devs[i]);
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(backend, std::thread::hardware_concurrency() / 2);
        }
        backends.push_back(backend);
    }

    size_t n_total = 0;
    for (enum ggml_opt_optimizer_type optim : { GGML_OPT_OPTIMIZER_TYPE_ADAMW, GGML_OPT_OPTIMIZER_TYPE_SGD }) {
        for (size_t i = 0; i < dev_count; ++i) {
            // Put the backend to be tested in front so that it's prioritized:
            std::vector<ggml_backend_t> backends_modded = { backends[i] };
            backends_modded.insert(backends_modded.end(), backends.begin(), backends.end());

            ggml_backend_sched_t backend_sched = ggml_backend_sched_new(
                backends_modded.data(), nullptr, backends_modded.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);

            char const* devname = ggml_backend_dev_name(devs[i]);
            printf("Backend %zu/%zu: %s\n", i + 1, dev_count, devname);
            printf("  Device description: %s\n", ggml_backend_dev_description(devs[i]));
            size_t free, total;  // NOLINT
            ggml_backend_dev_memory(devs[i], &free, &total);
            printf("  Device memory: %zu MB (%zu MB free)\n", total / 1024 / 1024, free / 1024 / 1024);
            printf("\n");

            bool skip;
            {
                struct ggml_init_params params = {
                    /*.mem_size   =*/ 6*ggml_tensor_overhead(),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * ctx = ggml_init(params);
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                ggml_set_param(a);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                ggml_tensor * c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

                ggml_tensor * t = nullptr;
                switch (optim) {
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW: {
                        ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
                        t = ggml_opt_step_adamw(ctx, a, b, c, d, p);
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_SGD: {
                        ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
                        t = ggml_opt_step_sgd(ctx, a, b, p);
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_COUNT: {
                        GGML_ABORT("fatal error");
                    }
                }
                skip = !ggml_backend_supports_op(backends[i], t);
                ggml_free(ctx);
            }

            std::pair<int, int> result;
            if (!skip) {
                result = test_backend(backend_sched, backends[i], optim);
                printf("  %d/%d tests passed\n", result.first, result.second);
            }

            printf("  Backend %s %s: ", ggml_backend_name(backends[i]), ggml_opt_optimizer_name(optim));
            if (skip) {
                printf("\033[0;33mSKIPPED\033[0m\n");
                n_ok++;
            } else if (result.first == result.second) {
                printf("\033[1;32mOK\033[0m\n");
                n_ok++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ++n_total;
            printf("\n");
            ggml_backend_sched_free(backend_sched);
        }
    }

    for (ggml_backend_t backend : backends) {
        ggml_backend_free(backend);
    }

    printf("%zu/%zu backend*optimizer passed\n", n_ok, n_total);
    bool ok = n_ok == n_total;
    print_ok(ok);
    return ok ? 0 : 1;
}
