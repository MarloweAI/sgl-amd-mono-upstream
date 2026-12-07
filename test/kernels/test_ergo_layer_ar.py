"""The layer launches (``swa_segment`` and ``global_segment``, the wide layout: the MoE tail, both in-launch
all-reduces, the block norm and the launch's own front with its routing) on four gfx950 GPUs with the real in-launch
all-reduces (``ar_stages``), against the same launch on one GPU with the all-reduces stubbed and the weights scaled by
the TP size (wo, the experts' norm scales and the shared down x4, exact): bit for bit on every rank, at 21 to 56
rows. Every rank gets the same inputs, so the rank-order sum of four equal partials is the stub's x4 partial (exact for
the bf16-valued routed rows and O; the shared down weight is zero, whose fp32 partial's 3x step would round). The
global launch takes its local experts from its rank, so off rank 0 its route ids and sort are not compared."""

import os
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
H = 8192
NBS = (3, 4, 5, 6, 7, 8)
ROUTE_KEYS = ("ids", "sorted_ids", "expert_ids", "num_post")

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and torch.cuda.device_count() >= WORLD
        and "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs 4 gfx950 GPUs",
)


def inputs(nb, dev, kind, seed=0):
    from sgl_amd_mono.ergo.gfx950 import swa_segment as S

    g = torch.Generator(device=dev).manual_seed(seed + nb)
    rn = lambda *s, sc=1.0: torch.randn(*s, generator=g, device=dev) * sc  # noqa: E731
    rows = 7 * nb
    d = dict(rows=rows, nb=nb)
    d["wqkv"] = rn(S.N_QKV, H, sc=0.02).to(torch.bfloat16)
    d["wo"] = rn(H, S.O_K, sc=0.02).to(torch.bfloat16)
    d["qw"] = 1.0 + rn(S.HEAD, sc=0.1)
    d["kw"] = 1.0 + rn(S.HEAD, sc=0.1)
    ctx = S.WINDOW if kind == "swa" else 8192
    slots = nb * ctx + 1024
    d["kc"] = rn(slots, S.KV_SIZE).to(torch.float8_e4m3fn).view(torch.uint8)
    d["vc"] = rn(slots, S.KV_SIZE, sc=0.05).to(torch.float8_e4m3fn).view(torch.uint8)
    lens = [ctx - 37 * b for b in range(nb)]
    perm = torch.randperm(nb * ctx, generator=g, device=dev)
    d["kvi"] = torch.cat([perm[b * ctx : b * ctx + lens[b]] for b in range(nb)]).to(
        torch.int64
    )
    d["kvp"] = torch.tensor(
        [0] + [sum(lens[: b + 1]) for b in range(nb)], dtype=torch.int32, device=dev
    )
    d["loc"] = (nb * ctx + torch.arange(rows, device=dev)).to(torch.int64)
    d["pos"] = torch.cat(
        [1000 + 600 * b + torch.arange(7, device=dev) for b in range(nb)]
    ).to(torch.int64)
    d["cs"] = rn(8192, S.HEAD)
    nw = lambda: 1.0 + rn(H, sc=0.1)  # noqa: E731
    both = rn(2048 + 256, H, sc=0.02).to(torch.bfloat16)
    d["front"] = dict(
        branch_norm=nw(),
        branch_coefficient=nw(),
        residual_coefficient=nw(),
        next_norm=nw(),
        eps=1e-6,
        gate=both[2048:],
        bias=rn(256, sc=0.01),
        shared_up=both[:2048],
        scale=2.5,
        num_local=64,
        ahead=2,
        sh_whole=True,
        lowb=True,
        first_local=0,
    )
    d["tail"] = dict(
        residual=rn(rows, H),
        shared_norm=nw(),
        branch_norm=nw(),
        branch_coefficient=nw(),
        residual_coefficient=nw(),
        next_norm=nw(),
    )
    ids = torch.randint(-1, 64, (rows, 8), generator=g, device=dev, dtype=torch.int32)
    wts = torch.rand((rows, 8), generator=g, device=dev)
    routes = rn(rows * 8, H).to(torch.bfloat16)
    sumsq = (routes.float().view(rows * 8, H // 16, 16) ** 2).sum(-1)
    sd = torch.zeros((H, H), dtype=torch.bfloat16, device=dev)
    d["moe"] = dict(
        routes=routes,
        sumsq=sumsq,
        ids=ids,
        weights=wts,
        norm_scale=1.0 + rn(64, H, sc=0.1),
        shared_mid=rn(rows, 2048).to(torch.bfloat16),
        shared_down=sd[:, :2048],
        eps=1e-6,
    )
    return d


def run(d, kind, dev, ar=None, x4=False):
    from sgl_amd_mono.ergo.gfx950 import global_segment as G
    from sgl_amd_mono.ergo.gfx950 import swa_segment as S

    rows = d["rows"]
    x = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    front = dict(
        d["front"], residual=torch.empty((rows, H), dtype=torch.float32, device=dev)
    )
    tail = dict(
        d["tail"],
        shared=torch.zeros((rows, H), device=dev),
        routed=torch.zeros((rows, H), device=dev),
    )
    moe = dict(d["moe"])
    wo = d["wo"]
    if x4:
        wo = (wo.float() * 4).to(torch.bfloat16)
        moe["norm_scale"] = moe["norm_scale"] * 4
    kc, vc = d["kc"].clone(), d["vc"].clone()
    kw = dict(
        k_cache=kc,
        v_cache=vc,
        cache_loc=d["loc"],
        kv_indptr=d["kvp"],
        kv_indices=d["kvi"],
        sm_scale=0.088,
        front=front,
        tail=tail,
        moe=moe,
        ar=ar,
    )
    if kind == "swa":
        q, k, v, att, o, fo = S.ergo_lowb_swa_segment(
            x,
            d["wqkv"],
            wo,
            d["qw"],
            d["kw"],
            1e-6,
            positions=d["pos"],
            cos_sin_cache=d["cs"],
            state=_STATES["swa"],
            **kw,
        )
    else:
        q, k, v, att, o, fo = G.ergo_lowb_global_layer(
            x,
            d["wqkv"],
            wo,
            d["qw"],
            d["kw"],
            1e-6,
            state=_STATES["global"],
            layer=3,
            **kw,
        )
    torch.cuda.synchronize()
    out = dict(
        x_attn=x,
        res_m=front["residual"],
        q=q,
        k=k,
        v=v,
        attn=att.clone(),
        kc=kc[d["loc"]],
        vc=vc[d["loc"]],
    )
    for kk, vv in fo.items():
        if torch.is_tensor(vv):
            out[kk] = vv.clone()
    return out


_STATES = {}


def bits(t):
    return (
        t.contiguous().view(torch.uint8).view(t.shape[0], -1)
        if t.dim() >= 1 and t.shape[0] > 0
        else t
    )


def _worker(rank, port, out_dir):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    dev = torch.device("cuda", rank)
    from sgl_amd_mono.ergo.gfx950 import global_segment as G
    from sgl_amd_mono.ergo.gfx950 import swa_segment as S
    from sgl_amd_mono.ergo.gfx950.ar_stages import ArStages

    stages = ArStages(dist.group.WORLD, rank, dev)
    _STATES["swa"] = S.SegState(dev)
    _STATES["global"] = G.GlobalState(dev, launches_per_step=4)
    errors = []
    for kind in ("swa", "global"):
        for nb in NBS:
            d = inputs(nb, dev, kind)
            ref = run(d, kind, dev, ar=None, x4=True)
            for rep in range(2):
                stages.begin_step()
                got = run(
                    d,
                    kind,
                    dev,
                    ar=dict(
                        peers=stages.peers,
                        epoch=stages.epoch,
                        slot=1,
                        rank=rank,
                        sync=dist.barrier,
                    ),
                )
                for kk in sorted(set(ref) & set(got)):
                    if kind == "global" and rank != 0 and kk in ROUTE_KEYS:
                        continue
                    if not torch.equal(bits(ref[kk]), bits(got[kk])):
                        errors.append(
                            f"{kind} {d['rows']} rows, rank {rank}, rep {rep}: {kk} differs"
                        )
            guard = [_STATES["swa"].error_site(), _STATES["global"].error_site()]
            if guard != [0, 0]:
                errors.append(f"{kind} {d['rows']} rows, rank {rank}: guard {guard}")
            dist.barrier()
    with open(os.path.join(out_dir, f"rank{rank}"), "w") as f:
        f.write("\n".join(errors))
    dist.barrier()
    dist.destroy_process_group()


def test_layer_launches_real_all_reduces_match_the_stub():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as out_dir:
        mp.spawn(_worker, args=(port, out_dir), nprocs=WORLD, join=True)
        errors = [
            line
            for r in range(WORLD)
            for line in open(os.path.join(out_dir, f"rank{r}")).read().splitlines()
        ]
    assert errors == []


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
