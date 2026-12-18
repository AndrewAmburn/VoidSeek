"""Trainable PyTorch definition of the structure-only Voidseek network.

The compact NumPy and packed PyTorch inference backends use this state-dict
layout. All graph indices except the feature channels index the packed batch.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _mlp(inputs, hidden, outputs, dropout=0.0):
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, outputs),
    )


class GeometricAttention(nn.Module):
    """Four heads, each with eight scalar values and their directional moments."""

    def __init__(self):
        super().__init__()
        self.phi = _mlp(2 * 40 + 16, 48, 36)
        self.register_buffer("r", torch.arange(13, dtype=torch.float32))

    def forward(self, receiver, sources, delta, side=None, gate=None):
        # delta always points from the receiver to a source.
        distance = delta.norm(dim=-1, keepdim=True)
        separation = distance if side is None else side[..., None]
        weight = torch.zeros_like(distance) if gate is None else gate[..., None]
        edges = torch.cat(
            [
                receiver[:, None].expand_as(sources),
                sources,
                torch.exp(-0.5 * (distance - self.r).square()),
                separation.clamp_max(16) / 8,
                torch.exp(-0.25 * (separation - 4).square()),
                weight,
            ],
            dim=2,
        )
        output = self.phi(edges)
        alpha = output[..., :4].softmax(dim=1)
        values = output[..., 4:].unflatten(-1, (4, 8))
        messages = (alpha[..., None] * values).flatten(2)
        unit = delta / distance.clamp_min(0.01)
        moments = unit.transpose(1, 2) @ messages
        features = torch.cat([messages.sum(1), moments.norm(dim=1)], dim=1)
        return features, moments[:, :, :8]


class Voidseek(nn.Module):
    """Residue and cavity states with a contact head and equivariant site votes.

    static=True only changes the information returned to the residue nodes.
    The optional extra residue step reproduces the depth controls in the SI.
    """

    def __init__(self, static=False, extra="none", *, sender="full"):
        super().__init__()
        if extra not in ("none", "tied", "independent"):
            raise ValueError("extra must be none, tied or independent")
        if sender not in ("full", "edge", "packing", "initial"):
            raise ValueError("Unsupported residue message source")
        self.sender = sender
        self.static = static
        self.extra = extra
        self.start = _mlp(15, 72, 40)
        self.rr = GeometricAttention()
        self.rrout = _mlp(104, 64, 40)
        self.qinit = _mlp(36, 64, 40)
        self.inward = GeometricAttention()
        self.qout = _mlp(104, 80, 40)
        self.outward = GeometricAttention()
        self.rout = _mlp(112, 72, 40)
        self.contact = _mlp(40, 48, 1, 0.15)
        self.vote = _mlp(112, 96, 19, 0.14)
        self.peak = nn.Linear(40, 1)
        if extra == "independent":
            with torch.random.fork_rng(devices=[]):
                self.second = GeometricAttention()
                self.skip = _mlp(104, 80, 40)

    def forward(self, graph):
        raw = residue = self.start(graph.C)
        local, axes = self.rr(residue, residue[graph.nb], graph.dx)
        residue = residue + self.rrout(torch.cat([residue, local], 1))

        initial = self.qinit(graph.Z)
        # The control routes change only the residue state read by the token.
        # Distances, directions, wall descriptors and the direct branch stay fixed.
        if self.sender == "edge":
            source = initial[:, None, :].expand(-1, graph.I.size(1), -1)
        elif self.sender == "packing":
            geometry = graph.C.clone()
            # Impute pLDDT, hydrophobicity and their local means at training means.
            geometry[:, [0, 1, 13, 14]] = 0
            source = self.start(geometry)[graph.I]
        elif self.sender == "initial":
            source = raw[graph.I]
        else:
            source = residue[graph.I]
        inward, basis = self.inward(initial, source, graph.qr)
        updated = initial + self.qout(torch.cat([initial, inward], 1))
        if self.extra != "none":
            layer, mix = (
                (self.second, self.skip)
                if self.extra == "independent"
                else (self.inward, self.qout)
            )
            step, _ = layer(residue, residue[graph.nb], graph.dx)
            residue = residue + mix(torch.cat([residue, step], 1))

        returned = initial if self.static else updated
        gate = self.peak(returned).squeeze(1)[graph.j].sigmoid()
        outward, directions = self.outward(
            residue, returned[graph.j], graph.rq, graph.side, gate
        )
        cross = (axes * directions).sum(1)
        residue = residue + self.rout(torch.cat([residue, outward, cross], 1))
        contacts = self.contact(residue).flatten()

        # Sixteen vector channels carry the displacement. Only invariant
        # scalar coefficients are learned by the final voting MLP.
        weights = contacts[graph.I].softmax(dim=1)
        unit = graph.qr / graph.qr.norm(dim=2, keepdim=True).clamp_min(0.01)
        context = unit.transpose(1, 2) @ (weights[..., None] * residue[graph.I, :8])
        vote = self.vote(torch.cat([updated, inward, (basis * context).sum(1)], 1))
        move = (torch.cat([basis, context], 2) @ vote[:, 3:, None]).squeeze(2)
        move = move * (6.0 / move.norm(dim=1, keepdim=True).clamp_min(6))
        return contacts, vote[:, :3], move


# Retain the original class name for existing imports and serialized models.
VoidSeek = Voidseek


def objective(target, outputs, *, contact_only=False):
    """Three losses, normalized within each protein before averaging the batch.

    target provides residue and token graph ids (ri, qi), binary residue
    labels y and mask known, token coordinates q, nearest center true and
    nearest ligand atom distance near. A graph with no close tokens contributes
    zero to the displacement term.
    """
    contact, scores, move = outputs

    def weighted(loss, ids, weights):
        def reduce(values):
            return values.new_zeros(target.n).index_add_(0, ids, values)

        return (reduce(loss * weights) / reduce(weights).clamp_min(1)).mean()

    def bce(logits, labels):
        return F.binary_cross_entropy_with_logits(logits, labels, reduction="none")

    residue_loss = weighted(
        bce(contact, target.y), target.ri, target.known * (1 + 6 * target.y)
    )
    if contact_only:
        return residue_loss
    delta = target.true - target.q
    distance = delta.norm(dim=1)
    centers = torch.stack(
        [
            (distance < 5).float(),
            (target.near < 4).float(),
            torch.exp(-0.5 * (distance / 4).square()),
        ],
        1,
    )
    token_loss = weighted(bce(scores, centers).mean(1), target.qi, 1 + 3 * centers[:, 0])
    step_loss = weighted(
        F.smooth_l1_loss(move, delta, reduction="none", beta=1.6).mean(1),
        target.qi,
        (distance < 7).float(),
    )
    return residue_loss + token_loss + 0.13 * step_loss
