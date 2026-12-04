"""Earlier and later experiments (not part of the final test table).

Position: different weights for word locations.
Neighbor: let the previous word affect the current word's weight.
Attention: weighted mean using word and position features (not self-attention).
GRU: read words one at a time; two variants.
Position formulas: addition, multiplication, residual multiplication.

These experiments used validation or separate experimental splits.
"""
from models import AggregatedHypergraphClassifier, occurrence_grid

# ===== position =====
"""Idea 1: weight words by their location in the sentence.

Learn a weight for left versus right, and another for middle versus ends.
"""
import torch
from torch import nn


class PositionMean(nn.Module):
    def __init__(self, grid, mask):
        super().__init__()
        self.register_buffer('grid', grid)
        self.register_buffer('mask', mask)
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, nodes):
        seq = nodes[self.grid]
        lengths = self.mask.sum(1).clamp_min(1)
        steps = torch.arange(self.grid.size(1), device=nodes.device)
        r = 1 - 2 * steps[None, :] / (lengths[:, None] - 1).clamp_min(1)
        r = torch.where(lengths[:, None] > 1, r, 0.0)
        score = self.alpha * r + self.beta * r.abs()
        score = score.masked_fill(~self.mask, -1e9)
        weights = torch.softmax(score, dim=1)
        return (weights.unsqueeze(-1) * seq).sum(dim=1)


class PositionClassifier(AggregatedHypergraphClassifier):
    def __init__(self, graph, hidden=32, dropout=.25):
        super().__init__(graph.num_nodes, hidden, dropout)
        grid, mask = occurrence_grid(graph.hyperedge_index, graph.positions,
                                     graph.num_edges, graph.num_nodes, canonical=False)
        self.aggregator = PositionMean(grid, mask)


# ===== neighbor =====
"""Idea 2: look at the previous word when weighting the current word.

We still take a weighted mean, but its weights can use word-pair information.
"""
import torch
from torch import nn
from torch.nn import functional as F


class NeighborMean(nn.Module):
    def __init__(self, hidden, grid, mask):
        super().__init__()
        self.register_buffer('grid', grid)
        self.register_buffer('mask', mask)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))
        self.current = nn.Parameter(torch.zeros(hidden))
        self.previous = nn.Parameter(torch.zeros(hidden))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, nodes):
        seq = nodes[self.grid] * self.mask.unsqueeze(-1)
        prev = torch.cat((torch.zeros_like(seq[:, :1]), seq[:, :-1]), 1)
        length = self.mask.sum(1).clamp_min(1)
        pos = torch.arange(seq.shape[1], device=seq.device)
        r = 1 - 2 * pos[None, :] / (length[:, None] - 1).clamp_min(1)
        r = torch.where(length[:, None] > 1, r, 0.0)
        gate = (seq * self.current).sum(-1) + (prev * self.previous).sum(-1) + self.bias
        scores = self.alpha * r + self.beta * r.abs() + F.logsigmoid(gate)
        scores = scores.masked_fill(~self.mask, -1e9)
        weights = torch.softmax(scores, 1)
        return (weights.unsqueeze(-1) * seq).sum(1)


class NeighborClassifier(AggregatedHypergraphClassifier):
    def __init__(self, graph, hidden=32, dropout=.25):
        super().__init__(graph.num_nodes, hidden, dropout)
        grid, mask = occurrence_grid(graph.hyperedge_index, graph.positions,
                                     graph.num_edges, graph.num_nodes, canonical=False)
        self.aggregator = NeighborMean(hidden, grid, mask)


# ===== attention =====
"""Idea 3: learn how much attention to give each word and its position.

This is a weighted mean for a sentence, not full Transformer self-attention.
"""
import math
import torch
from torch import nn


class PositionAttention(nn.Module):
    def __init__(self, hidden, grid, mask, use_positions=True):
        super().__init__()
        self.register_buffer('grid', grid)
        self.register_buffer('mask', mask)
        self.use_positions = use_positions
        self.scorer = nn.Sequential(nn.Linear(2 * hidden, max(8, hidden // 2)),
                                    nn.Tanh(), nn.Linear(max(8, hidden // 2), 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, nodes):
        seq = nodes[self.grid] * self.mask.unsqueeze(-1)
        n, length, hidden = seq.shape
        p = torch.arange(length, device=seq.device).float()
        angle = p[:, None] * torch.exp(-math.log(10000) *
                           torch.arange(0, hidden, 2, device=seq.device).float() / hidden)[None, :]
        encoding = torch.zeros((length, hidden), device=seq.device, dtype=seq.dtype)
        encoding[:, 0::2] = torch.sin(angle)
        encoding[:, 1::2] = torch.cos(angle[:, :encoding[:, 1::2].shape[1]])
        if not self.use_positions:
            encoding = encoding[:1].expand(length, -1)
        position = encoding.unsqueeze(0).expand(n, -1, -1)
        scores = self.scorer(torch.cat((seq, position), -1)).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~self.mask, -1e9), 1)
        return (weights.unsqueeze(-1) * seq).sum(1)


class AttentionClassifier(AggregatedHypergraphClassifier):
    def __init__(self, graph, hidden=32, dropout=.25, use_positions=True):
        super().__init__(graph.num_nodes, hidden, dropout)
        grid, mask = occurrence_grid(graph.hyperedge_index, graph.positions,
                                     graph.num_edges, graph.num_nodes, canonical=False)
        self.aggregator = PositionAttention(hidden, grid, mask, use_positions)


# ===== gru =====
"""Later idea: read each sentence in order using a GRU.

We tried both a small correction to the mean and a direct GRU readout.
Sorting the words first gives the matched order-disabled control.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class GRUAggregation(nn.Module):
    def __init__(self, hidden, grid, mask):
        super().__init__()
        self.register_buffer('grid', grid)
        self.register_buffer('mask', mask)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        # Start from mean; learn how much the recurrent correction helps.
        self.mix = nn.Parameter(torch.zeros(()))

    def forward(self, nodes):
        seq = nodes[self.grid] * self.mask.unsqueeze(-1)
        lengths = self.mask.sum(1).clamp_min(1)
        mean = seq.sum(1) / lengths.unsqueeze(1)
        packed = pack_padded_sequence(seq, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, last = self.gru(packed)
        return mean + self.mix * torch.tanh(last.squeeze(0))


class GRUClassifier(AggregatedHypergraphClassifier):
    def __init__(self, graph, hidden=32, dropout=.25, use_order=True):
        super().__init__(graph.num_nodes, hidden, dropout)
        grid, mask = occurrence_grid(graph.hyperedge_index, graph.positions,
                                     graph.num_edges, graph.num_nodes, canonical=not use_order)
        self.aggregator = GRUAggregation(hidden, grid, mask)


# Direct GRU is a separate validation-only follow-up.

class DirectGRUAggregation(nn.Module):
    def __init__(self, hidden, grid, mask):
        super().__init__()
        self.register_buffer('grid', grid)
        self.register_buffer('mask', mask)
        self.gru = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)

    def forward(self, nodes):
        # One row = one sentence. The grid retains repeated words.
        words = nodes[self.grid] * self.mask.unsqueeze(-1)
        lengths = self.mask.sum(dim=1)
        # Packing skips padding, so it cannot act like extra words.
        packed = pack_padded_sequence(
            words, lengths.clamp_min(1).cpu(),
            batch_first=True, enforce_sorted=False
        )
        _, final_state = self.gru(packed)
        # Sentence with no occurrences (if one exists) gets a zero vector.
        return final_state[0] * (lengths > 0).unsqueeze(1)


class DirectGRUClassifier(AggregatedHypergraphClassifier):
    def __init__(self, graph, hidden=32, dropout=0.25, use_order=True):
        super().__init__(graph.num_nodes, hidden, dropout)
        grid, mask = occurrence_grid(
            graph.hyperedge_index, graph.positions,
            graph.num_edges, graph.num_nodes, canonical=not use_order
        )
        self.aggregator = DirectGRUAggregation(hidden, grid, mask)


# ===== position_encoding =====
"""Three later position-encoding ideas, shown as small math examples.

These are NOT the final ordered-window model, and they are not used in run.py.
The separate position experiments used their own training notebooks and splits.
Positions belong to word OCCURRENCES, not permanent vocabulary nodes.
"""
import math
import torch


def sinusoidal_positions(length, hidden, device="cpu"):
    """Make the fixed position vectors from the original Transformer."""
    steps = torch.arange(length, device=device).float()[:, None]
    scale = torch.exp(-math.log(10000) *
                      torch.arange(0, hidden, 2, device=device).float() / hidden)
    angles = steps * scale
    p = torch.zeros(length, hidden, device=device)
    p[:, 0::2] = torch.sin(angles)
    p[:, 1::2] = torch.cos(angles[:, :p[:, 1::2].shape[1]])
    return p


def use_position(x, p, method):
    """x and p have the same shape: [number of words, embedding size]."""
    if method == "add":
        return x + p           # Position added, but mean still loses word order.
    if method == "multiply":
        return x * p           # Word-position pairs can affect the mean.
    if method == "residual":
        return x + x * p       # Keep the original word vector, plus the interaction.
    raise ValueError("Choose add, multiply, or residual")


if __name__ == "__main__":
    # A tiny example, not a trained classifier.
    torch.manual_seed(0)
    a = torch.randn(3, 4)
    p = sinusoidal_positions(3, 4)
    b = a[[2, 1, 0]]
    for method in ("add", "multiply", "residual"):
        gap = (use_position(a, p, method).mean(0) -
               use_position(b, p, method).mean(0)).abs().max().item()
        print(f"{method:8s}: maximum pooled difference after reversing: {gap:.6f}")
