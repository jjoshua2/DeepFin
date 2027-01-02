"""Our Muon and Aurora against the published code, on small and real shapes. CPU, one thread."""
import importlib.util
import math
import sys

sys.path.insert(0, sys.argv[1])
PUB = sys.argv[2]
import torch

torch.set_num_threads(1)
torch.manual_seed(0)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


polar = load("polar", f"{PUB}/pub_polar.py")
pub_aurora = load("pub_aurora", f"{PUB}/pub_aurora.py")
pub_muon = load("pub_muon", f"{PUB}/pub_muon.py")
from chess_anti_engine.train import aurora as A
from chess_anti_engine.train.muon import MuonWithAuxAdam, _zeropower_via_newton_schulz5

SHAPES = {"square": (24, 24), "wide": (16, 40), "tall": (40, 16), "very_wide": (8, 128), "near_sq_wide": (23, 24), "near_sq_tall": (24, 23)}
LR, WD, MU, STEPS = 0.01, 0.1, 0.9, 6


def grads(shape):
    g = torch.Generator().manual_seed(hash(shape) % 1000)
    u = torch.randn(shape, generator=g) * torch.logspace(0, -2, shape[1])
    return [u * 0.5 + torch.randn(shape, generator=g) * 0.3 * (i + 1) for i in range(STEPS)]


def pub_ns_f32(G, steps):   # the published iteration, with its bfloat16 cast taken out
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        AA = X @ X.mT
        B = b * AA + c * AA @ AA
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


print("== Muon: optimizer trajectories, max relative difference of the weights' movement")
for name, shape in SHAPES.items():
    w0 = torch.randn(shape) * 0.1
    gs = grads(shape)
    p = torch.nn.Parameter(w0.clone())
    opt = MuonWithAuxAdam([{"params": [p], "use_muon": True, "lr": LR, "weight_decay": WD}], muon_momentum=MU)
    for g in gs:
        p.grad = g.clone()
        opt.step()
    real = pub_muon.zeropower_via_newtonschulz5
    pub_muon.zeropower_via_newtonschulz5 = pub_ns_f32
    q, buf = w0.clone(), torch.zeros(shape)
    for g in gs:
        up = pub_muon.muon_update(g.clone(), buf, beta=MU)
        q.mul_(1 - LR * WD)
        q.add_(up, alpha=-LR)
    pub_muon.zeropower_via_newtonschulz5 = real
    print(f"{name:14s} {shape}  {float((p.detach() - q).norm() / (q - w0).norm()):.2e}")
    # one call in bfloat16, the width that the card uses
    x = gs[-1]
    ours = _zeropower_via_newton_schulz5(x, steps=5, work_dtype=torch.bfloat16)
    theirs = real(x, steps=5).float()
    print(f"{'':14s} bf16 one call {float((ours - theirs).norm() / theirs.norm()):.2e}")

print("== Aurora: trajectories with the published polar factor put in ours (wide_polar on / off), published polar in both")


def cans(mat, **_kw):
    return polar.polar(mat)


for wide_on in (True, False):
    for name, shape in SHAPES.items():
        w0 = torch.randn(shape) * 0.1
        gs = grads(shape)
        keep = A._polar_factor
        A._polar_factor = cans
        p = torch.nn.Parameter(w0.clone())
        group = {"params": [p], "use_aurora": True, "lr": LR, "weight_decay": WD}
        if wide_on:
            group["aurora_wide_polar"] = True
        opt = A.AuroraWithAuxAdam([group], aurora_momentum=MU)
        for g in gs:
            p.grad = g.clone()
            opt.step()
        A._polar_factor = keep
        q, buf = w0.clone(), torch.zeros(shape)
        for g in gs:
            pub_aurora.aurora(q, g.clone(), buf, eta=LR, weight_decay=WD, mu=MU)
        # and ours as the arm runs it: 12 quintic steps, fp32 and bf16
        res = {}
        for dt in ("fp32", "bf16"):
            r = torch.nn.Parameter(w0.clone())
            group = {"params": [r], "use_aurora": True, "lr": LR, "weight_decay": WD}
            if wide_on:
                group["aurora_wide_polar"] = True
            opt = A.AuroraWithAuxAdam([group], aurora_momentum=MU, aurora_polar_dtype=dt)
            for g in gs:
                r.grad = g.clone()
                opt.step()
            res[dt] = float((r.detach() - q).norm() / (q - w0).norm())
        print(f"wide_polar {wide_on!s:5s} {name:14s} {shape}  same polar {float((p.detach() - q).norm() / (q - w0).norm()):.2e}"
              f"   ours fp32 {res['fp32']:.2e}   ours bf16 {res['bf16']:.2e}")

print("== The polar factor itself on ill-conditioned matrices: error against the SVD's, |X - UV'| / |UV'|, and the row norms' spread")
for shape in ((256, 256), (256, 384), (384, 256), (256, 2048), (256, 4096)):
    for cond in (1e1, 1e3, 1e5):
        n = min(shape)
        g = torch.Generator().manual_seed(3)
        U, _ = torch.linalg.qr(torch.randn(shape[0], n, generator=g, dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn(shape[1], n, generator=g, dtype=torch.float64))
        s = torch.logspace(0, -math.log10(cond), n, dtype=torch.float64)
        M, true = (U * s @ V.T).float(), (U @ V.T).float()

        def err(x):
            return float((x.float() - true).norm() / true.norm())
        print(shape, f"cond {cond:.0e}", f"CANS fp32 {err(polar.polar(M)):.3f}",
              f"quintic12 fp32 {err(A._polar_quintic(M, steps=12, work_dtype=torch.float32)):.3f}",
              f"quintic12 bf16 {err(A._polar_quintic(M, steps=12, work_dtype=torch.bfloat16)):.3f}",
              f"muon5 bf16 {err(_zeropower_via_newton_schulz5(M, steps=5, work_dtype=torch.bfloat16)):.3f}",
              f"|upd|/sqrt(n): quintic bf16 {float(A._polar_quintic(M, steps=12, work_dtype=torch.bfloat16).norm()) / n**.5:.3f}"
              f" muon5 {float(_zeropower_via_newton_schulz5(M, steps=5, work_dtype=torch.bfloat16).norm()) / n**.5:.3f}", flush=True)
