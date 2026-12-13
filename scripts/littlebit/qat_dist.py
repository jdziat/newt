"""Data-parallel and sharded training support for scripts/littlebit/qat.py.

Launch with torchrun; without the torchrun environment (RANK, WORLD_SIZE) everything here is a
no-op and qat.py runs the single-process path. Usage and the measured runs: docs/littlebit/qat.md.

Data: every rank derives the same global batch from (seed, step, global batch size) and takes a
contiguous, disjoint slice of it (rank_slice). The local loss is weighted by W * n_local / B so that
the averaged gradient equals the gradient of the mean over the global batch also when B is not a
multiple of W. Because the data position is a pure function of the step, a checkpoint resumes at
any world size.

Modes: "ddp" (replicated student and teacher, gradient all-reduce) and "fsdp" (FSDP1 with
use_orig_params; each LittleBit linear and each decoder layer is its own unit, so every unit holds
one dtype; the teacher is sharded too and can be CPU-offloaded).
"""
import functools
import os
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist


class Ctx:
    """Rank, world size, device and backend of this process."""

    def __init__(self, device="auto", backend="auto", timeout_s=1800):
        self.enabled = "RANK" in os.environ and "WORLD_SIZE" in os.environ
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            self.device = torch.device("cuda", self.local_rank if self.enabled else torch.cuda.current_device())
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device(device)
        if backend == "auto":
            # on ROCm builds of torch the "nccl" backend is RCCL
            backend = "nccl" if self.device.type == "cuda" else "gloo"
        self.backend = backend
        if self.enabled and not dist.is_initialized():
            dist.init_process_group(backend, timeout=timedelta(seconds=timeout_s))

    @property
    def is_main(self):
        return self.rank == 0

    @property
    def comm_device(self):
        """Device of the tensors handed to collectives: NCCL needs device tensors, gloo takes both
        CPU and CUDA tensors for broadcast and all-reduce (the only collectives used outside FSDP)."""
        return self.device if self.backend == "nccl" else torch.device("cpu")

    def barrier(self):
        if self.enabled:
            dist.barrier()

    def all_reduce_sum(self, values):
        """Sum a list of python floats over ranks (float64)."""
        t = torch.tensor(values, dtype=torch.float64, device=self.comm_device)
        if self.enabled:
            dist.all_reduce(t)
        return t.cpu().tolist()

    def any_true(self, flag):
        return self.all_reduce_sum([1.0 if flag else 0.0])[0] > 0

    def close(self):
        if self.enabled and dist.is_initialized():
            dist.destroy_process_group()


# ------------------------------------------------------------------------------------------------
# data


class SeqOrder:
    """The order in which the training sequences are visited: epoch e uses the (e+1)-th permutation
    drawn from np.random.default_rng(seed), as the single-process loop always did."""

    def __init__(self, seed, n):
        self.n = n
        self._rng = np.random.default_rng(seed)
        self._perms = []

    def perm(self, epoch):
        while len(self._perms) <= epoch:
            self._perms.append(self._rng.permutation(self.n))
        return self._perms[epoch]

    def global_rows(self, step, batch):
        """Sequence indices of the global batch of `step` (step counts from 0)."""
        k0 = step * batch
        return [int(self.perm(k // self.n)[k % self.n]) for k in range(k0, k0 + batch)]


def rank_slice(batch, world, rank):
    """[lo, hi) of the global batch that `rank` processes. Contiguous and disjoint; sizes differ by
    at most one row."""
    if batch < world:
        raise ValueError(f"global batch {batch} is smaller than the world size {world}")
    return (rank * batch) // world, ((rank + 1) * batch) // world


def ids_fingerprint(ids):
    """Cheap fingerprint of a token array, to check that every rank tokenised the same data."""
    a = np.asarray(ids, dtype=np.int64)
    w = (np.arange(len(a), dtype=np.int64) % 1000003) + 1
    return [float(len(a)), float(int((a * w).sum() % (1 << 50)))]


def check_same_on_all_ranks(ctx, values, what):
    if not ctx.enabled:
        return
    lo = torch.tensor(values, dtype=torch.float64, device=ctx.comm_device)
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if not torch.equal(lo, hi):
        raise RuntimeError(f"{what} differs between ranks (min {lo.tolist()}, max {hi.tolist()})")


# ------------------------------------------------------------------------------------------------
# broadcasting state from rank 0


def broadcast_flat(ctx, flat):
    """Broadcast a {key: tensor} dict from rank 0 (other ranks pass None). Returns the dict on CPU on
    every rank, every tensor with its own dtype (floats, bf16/f16 and the int8/uint8 codes of the
    8-bit optimizer states travel as float32, which holds all of them exactly). One packed buffer,
    so the cost does not scale with the tensor count."""
    if not ctx.enabled:
        return flat
    spec = [[(k, tuple(v.shape), str(v.dtype)) for k, v in flat.items()] if ctx.is_main else None]
    dist.broadcast_object_list(spec, src=0)
    spec = spec[0]
    total = sum(int(np.prod(s)) for _, s, _ in spec)
    if ctx.is_main:
        buf = torch.cat([v.reshape(-1).float() for v in flat.values()]).to(ctx.comm_device)
    else:
        buf = torch.empty(total, dtype=torch.float32, device=ctx.comm_device)
    dist.broadcast(buf, 0)
    buf = buf.cpu()
    out, off = {}, 0
    for k, s, dt in spec:
        n = int(np.prod(s))
        out[k] = buf[off:off + n].reshape(s).clone().to(getattr(torch, dt.split(".")[-1]))
        off += n
    return out


def table_to_flat(table):
    return {f"{g}/{n}": p.detach().float().cpu().clone() for g, m in table.items() for n, p in m.named_parameters()}


def flat_to_linears(flat):
    linears = {}
    for k, v in flat.items():
        g, _, n = k.rpartition("/")
        linears.setdefault(g, {})[n] = v
    return linears


# ------------------------------------------------------------------------------------------------
# wrapping


def _decoder_layer_classes(model):
    names = set(getattr(model, "_no_split_modules", None) or [])
    classes = {type(m) for m in model.modules() if type(m).__name__ in names}
    if not classes:
        raise ValueError("cannot find the decoder layer class (model._no_split_modules) for FSDP wrapping")
    return classes


def wrap_student(ctx, model, mode, lb_class):
    if not ctx.enabled or mode == "none":
        return model
    if mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        ids = [ctx.device.index] if ctx.device.type == "cuda" else None
        return DDP(model, device_ids=ids, broadcast_buffers=False)
    return _fsdp(ctx, model, extra=(lb_class,), offload=False)


def wrap_teacher(ctx, model, mode, offload):
    if mode == "fsdp" and ctx.enabled:
        return _fsdp(ctx, model, extra=(), offload=offload)
    if offload:
        stream_layers(model, ctx.device)
    else:
        model.to(ctx.device)
    return model


def _fsdp(ctx, model, extra, offload):
    from torch.distributed.fsdp import CPUOffload
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

    if ctx.device.type == "cuda" and ctx.backend != "nccl":
        raise ValueError("FSDP on GPUs needs the nccl backend (gloo has no GPU all-gather / reduce-scatter)")
    untie_head(model)
    classes = tuple(_decoder_layer_classes(model)) + tuple(extra)
    policy = functools.partial(lambda_auto_wrap_policy, lambda_fn=lambda m: isinstance(m, classes))
    return FSDP(model, auto_wrap_policy=policy, use_orig_params=True, device_id=ctx.device,
                cpu_offload=CPUOffload(offload_params=True) if offload and ctx.device.type == "cuda" else None)


def untie_head(model):
    """Give a tied output head its own (frozen) copy of the embedding. FSDP cannot keep one parameter
    shared between the embedding and the head across a step on CUDA (torch 2.10: _use_unsharded_views
    asserts from the second step on); the values, and so the model, are unchanged."""
    head, emb = model.get_output_embeddings(), model.get_input_embeddings()
    if head is not None and head.weight is emb.weight:
        head.weight = torch.nn.Parameter(emb.weight.detach().clone(), requires_grad=False)
        model.config.tie_word_embeddings = False


def stream_layers(model, device):  # a no-op in effect on a CPU device
    """Keep the decoder layers of a frozen model in (pinned) host memory and copy each one to the
    device just before it runs; embeddings, final norm and head stay on the device. For a teacher
    that does not fit next to the student on one GPU."""
    layers = model.model.layers
    for layer in layers:
        layer.to("cpu")
    for name, mod in model.named_children():
        if name != "model":
            mod.to(device)
    for name, mod in model.model.named_children():
        if name != "layers":
            mod.to(device)
    for layer in layers:
        host = {}
        for n, p in layer.named_parameters():
            h = p.data
            if device.type == "cuda":
                h = h.pin_memory()
            host[n] = h
            p.data = h

        def pre(mod, args, host=host):
            for n, p in mod.named_parameters():
                p.data = host[n].to(device, non_blocking=True)

        def post(mod, args, out, host=host):
            for n, p in mod.named_parameters():
                p.data = host[n]

        layer.register_forward_pre_hook(pre)
        layer.register_forward_hook(post)


def clip_grad(model, params, mode, ctx, max_norm):
    if ctx.enabled and mode == "fsdp":
        return model.clip_grad_norm_(max_norm)
    return torch.nn.utils.clip_grad_norm_(params, max_norm)


# ------------------------------------------------------------------------------------------------
# checkpoint state (full, unsharded, keyed by name, so it loads at any world size)


def gather_table(ctx, model, mode, table):
    """Full factors as a flat dict on rank 0 (None elsewhere). Collective under FSDP."""
    if ctx.enabled and mode == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        with FSDP.summon_full_params(model, writeback=False):
            flat = table_to_flat(table) if ctx.is_main else None
        return flat
    return table_to_flat(table) if ctx.is_main else None


_ADAM_KEYS = ("step", "exp_avg", "exp_avg_sq")


def gather_optim(ctx, model, mode, opt, fqn_of):
    """Adam state as {fqn/key: float32 tensor} on rank 0 (None elsewhere). Collective under FSDP.
    (torch.distributed.checkpoint's API, not FSDP.optim_state_dict: with torch 2.5.1 on gloo the
    latter returned exp_avg_sq in the exp_avg slot; test_fsdp_matches_ddp catches that.)"""
    if ctx.enabled and mode == "fsdp":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

        osd = get_optimizer_state_dict(model, opt, options=StateDictOptions(full_state_dict=True))
        if not ctx.is_main:
            return None
        return {f"{fqn}/{k}": torch.as_tensor(st[k]).detach().float().cpu().clone()
                for fqn, st in osd["state"].items() for k in _ADAM_KEYS}
    if not ctx.is_main:
        return None
    if hasattr(opt, "state_flat"):  # qat_opt.LBOpt: any rule, each state tensor with its own dtype
        return opt.state_flat(fqn_of)
    return {f"{fqn_of[p]}/{k}": st[k].detach().float().cpu().clone() for p, st in opt.state.items() for k in _ADAM_KEYS}


def load_optim(ctx, model, mode, opt, flat, params_by_fqn):
    """Inverse of gather_optim; `flat` must be present on every rank (see broadcast_flat)."""
    if ctx.enabled and mode == "fsdp":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_optimizer_state_dict

        state = {}
        for k, v in flat.items():
            fqn, _, key = k.rpartition("/")
            state.setdefault(fqn, {})[key] = v
        hyper = {k: v for k, v in opt.param_groups[0].items() if k != "params"}
        osd = {"state": state, "param_groups": [dict(hyper, params=list(params_by_fqn))]}
        set_optimizer_state_dict(model, opt, optim_state_dict=osd,
                                 options=StateDictOptions(full_state_dict=True))
        return
    if hasattr(opt, "load_state_flat"):
        opt.load_state_flat(flat, params_by_fqn)
        return
    for fqn, p in params_by_fqn.items():
        opt.state[p] = {
            "step": flat[f"{fqn}/step"].clone().reshape(()),
            "exp_avg": flat[f"{fqn}/exp_avg"].to(p.device).reshape(p.shape).clone(),
            "exp_avg_sq": flat[f"{fqn}/exp_avg_sq"].to(p.device).reshape(p.shape).clone(),
        }


def clean_fqn(name):
    """Parameter name without the DDP / FSDP wrapper prefixes (the name in the unwrapped model)."""
    name = name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
    return name[len("module."):] if name.startswith("module.") else name


# ------------------------------------------------------------------------------------------------
# Large-model FSDP & frozen-embedding helpers (ported from littlebit-biteme & glm-5.3-flash-little-bit)


class CpuMmapEmbedding(torch.nn.Module):
    """Frozen CPU embedding lookup invisible to FSDP (avoids 40+ GB GPU materialize/all-gather spikes).

    Stores its weight directly in `__dict__` rather than as an `nn.Parameter` or buffer so FSDP never
    shards or transfers it to GPU. Accepts integer indices on any device and returns embeddings on the
    input's device.
    """

    def __init__(self, cpu_weight: torch.Tensor):
        super().__init__()
        self.__dict__["_cpu_weight"] = cpu_weight

    @property
    def weight(self) -> torch.Tensor:
        return self.__dict__["_cpu_weight"]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        out = torch.nn.functional.embedding(input_ids.to("cpu"), self.__dict__["_cpu_weight"])
        return out.to(dev, non_blocking=True) if dev.type != "cpu" else out


def prepare_cpu_mmap_tables(model, predicate, cache_dir: str, ctx=None, log=print) -> dict[str, torch.Tensor]:
    """Dump frozen embedding weights matching `predicate(name, mod)` once on rank 0 to raw `.bf16` files,
    then OS-mmap them read-only (`torch.from_file(..., shared=False)`) on every rank so all ranks share
    one host page-cache copy with 0.00 GB GPU VRAM."""
    import json

    is_main = ctx.is_main if ctx is not None else True
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "mmap_emb_meta.json")
    if is_main:
        meta = {}
        for name, mod in model.named_modules():
            if predicate(name, mod):
                w = mod.weight.detach().to(torch.bfloat16).contiguous().cpu()
                bin_path = os.path.join(cache_dir, name.replace(".", "_") + ".bf16")
                if not (os.path.exists(bin_path) and os.path.getsize(bin_path) == w.numel() * 2):
                    log(f"[cpu_mmap] writing {name} {tuple(w.shape)} ({w.numel()*2/1e9:.2f} GB) -> {bin_path}")
                    with open(bin_path + ".tmp", "wb") as f:
                        f.write(memoryview(w.view(torch.uint8).numpy()))
                    os.replace(bin_path + ".tmp", bin_path)
                meta[name] = {"path": bin_path, "shape": list(w.shape), "numel": int(w.numel())}
        with open(meta_path + ".tmp", "w") as f:
            json.dump(meta, f)
        os.replace(meta_path + ".tmp", meta_path)
    if ctx is not None:
        ctx.barrier()
    with open(meta_path) as f:
        meta = json.load(f)
    tables = {}
    for name, info in meta.items():
        tables[name] = torch.from_file(
            info["path"], shared=False, size=info["numel"], dtype=torch.bfloat16,
        ).view(*info["shape"])
    log(f"[cpu_mmap] mmapped {len(tables)} frozen embedding table(s) on CPU (0.00 GB GPU VRAM)")
    return tables


def fsdp_flush_skip_backward(loss: torch.Tensor) -> None:
    """Flush FSDP1 backward hooks cleanly on a skipped outlier/NaN batch so handles never leak and cause OOMs."""
    try:
        (loss * 0.0).backward()
    except Exception:
        pass


def assert_no_missing_non_expert_keys(missing_keys, expert_marker: str = ".mlp.experts.") -> None:
    """Fail loudly if any non-expert key (e.g. mHC hyper-connections, KDA/DSA projections, norms) was missing on load."""
    bad = [k for k in missing_keys if expert_marker not in k]
    if bad:
        raise RuntimeError(f"Missing {len(bad)} non-expert weight key(s) on load (first 10): {bad[:10]}")

