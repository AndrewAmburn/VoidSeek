"""Optional PyTorch inference for a disjoint union of independent protein graphs."""

from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from voidseek import uses_static_return, Predictor, select


def pack(graphs, device, stats):
    n = np.array([len(g.x) for g in graphs])
    m = np.array([len(g.q) for g in graphs])

    def combine(name, sizes=None):
        offsets = np.r_[0, np.cumsum(sizes)[:-1]] if sizes is not None else None
        arrays = [
            getattr(g, name) if offsets is None else getattr(g, name) + offsets[i]
            for i, g in enumerate(graphs)
        ]
        return torch.as_tensor(np.concatenate(arrays), device=device)

    def normalize(name, source):
        return (
            (combine(source) - stats[name + "mu"]) / stats[name + "sd"].clamp_min(0.005)
        ).clamp(-5, 5)

    return SimpleNamespace(
        C=normalize("C", "cf"),
        Z=normalize("Z", "z"),
        nb=combine("nb", n),
        I=combine("I", n),
        j=combine("j", m),
        dx=combine("dx"),
        qr=combine("qr"),
        rq=combine("rq"),
        side=combine("side"),
    )


def predict_one(state, d, static):
    def linear(k, x):
        return F.linear(x, state[k + ".weight"], state[k + ".bias"])

    def mlp(k, x):
        z = linear(k + ".0", x)
        z = F.layer_norm(z, (z.shape[-1],), state[k + ".1.weight"], state[k + ".1.bias"])
        return linear(k + ".4", F.silu(z))

    def message(k, source, neighbors, dx, side=None, weight=None):
        dist = dx.norm(dim=-1, keepdim=True)
        s = dist if side is None else side.unsqueeze(-1)
        w = torch.zeros_like(dist) if weight is None else weight.unsqueeze(-1)
        radial = torch.exp(-0.5 * (dist - state[k + ".r"]).square())
        x = torch.cat(
            (
                source[:, None].expand_as(neighbors),
                neighbors,
                radial,
                s.clamp_max(16) / 8,
                torch.exp(-0.25 * (s - 4).square()),
                w,
            ),
            dim=2,
        )
        a = mlp(k + ".phi", x)
        p = (
            a[:, :, :4].softmax(dim=1).unsqueeze(-1) * a[:, :, 4:].unflatten(-1, (4, 8))
        ).flatten(2)
        v = (dx / dist.clamp_min(0.01)).transpose(1, 2) @ p
        return torch.cat((p.sum(1), v.norm(dim=1)), 1), v[:, :, :8]

    r = mlp("start", d.C)
    local, D = message("rr", r, r[d.nb], d.dx)
    r = r + mlp("rrout", torch.cat((r, local), 1))
    q0 = mlp("qinit", d.Z)
    inward, B = message("inward", q0, r[d.I], d.qr)
    q = q0 + mlp("qout", torch.cat((q0, inward), 1))
    feed = q0 if static else q
    out, H = message(
        "outward",
        r,
        feed[d.j],
        d.rq,
        d.side,
        linear("peak", feed).flatten().sigmoid()[d.j],
    )
    r = r + mlp("rout", torch.cat((r, out, (D * H).sum(1)), 1))
    y = mlp("contact", r).flatten()
    p = d.qr / d.qr.norm(dim=-1, keepdim=True).clamp_min(0.01)
    C = p.transpose(1, 2) @ (y[d.I].softmax(1).unsqueeze(-1) * r[d.I, :8])
    pred = mlp("vote", torch.cat((q, inward, (B * C).sum(1)), 1))
    step = (torch.cat((B, C), dim=2) @ pred[:, 3:, None]).squeeze(2)
    step *= 6 / step.norm(dim=1, keepdim=True).clamp_min(6)
    return y, torch.cat((pred[:, :3], step), 1)


class TorchEnsemble:
    def __init__(self, mode="updated", device="cuda"):
        self.device = "cpu" if device == "torch-cpu" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Use --device cpu or install a CUDA-capable PyTorch distribution."
            )
        net = Predictor(mode)

        def convert(state):
            return {k: torch.as_tensor(v, device=self.device) for k, v in state.items()}

        self.models = [convert(m) for m in net.nets]
        self.stats = convert(net.stats)
        self.static = uses_static_return(mode)

    @torch.inference_mode()
    def forward(self, items):
        graphs, seqs = zip(*items)
        d = pack(graphs, self.device, self.stats)
        out = [predict_one(m, d, self.static) for m in self.models]
        y, h = (torch.stack(s).mean(0).cpu().numpy() for s in zip(*out))
        if not np.isfinite(y).all() or not np.isfinite(h).all():
            raise ValueError("Nonfinite predictions")
        i = j = 0
        result = []
        for g, seq in items:
            n = len(seq)
            m = len(g.q)
            result.append((seq, y[i : i + n], select(g.q, h[j : j + m]), g.q))
            i += n
            j += m
        return result
