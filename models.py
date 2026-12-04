"""Final models: the PyG set baseline, ordered word pairs, and sorted-pair control.

Baseline: PyG HypergraphConv + mean readout (no positions).
Ordered: same graph and classifier, but use mean + a two-word CNN correction.
Sorted: same CNN, with each sentence's words sorted by ID to remove order.

The aggregation change is used during node-to-edge pooling AND final readout.
"""

# ===== baseline =====
"""Set baseline: PyG HypergraphConv with mean pooling.

We use word embeddings without word positions. The final sentence readout
is another mean, so rearranging the same words does not change its output.
"""
import torch
from torch import nn
from torch.nn import functional as F


def set_readout(node_embeddings: torch.Tensor, hyperedge_index: torch.Tensor,
                num_hyperedges: int) -> torch.Tensor:
    """Average all token OCCURRENCES per sentence; no position data are used.

    Each repeated occurrence contributes separately, so token counts are retained.
    This is invariant to rearranging the occurrence rows or word order.
    """
    word_ids, sentence_ids = hyperedge_index
    sums = node_embeddings.new_zeros(num_hyperedges, node_embeddings.shape[1])
    sums.index_add_(0, sentence_ids, node_embeddings[word_ids])
    counts = node_embeddings.new_zeros(num_hyperedges, 1)
    counts.index_add_(0, sentence_ids, node_embeddings.new_ones((word_ids.numel(), 1)))
    return sums / counts.clamp_min(1)


class SetHypergraphClassifier(nn.Module):
    """PyG hypergraph layer + order-invariant sentence classifier.

    residual=True adds original lexical embeddings back after convolution,
    reducing the risk that message passing erases word identity. It is a
    standard architectural choice, NOT a change to the PyG public layer.
    """
    def __init__(self, num_nodes: int, hidden: int = 64,
                 dropout: float = 0.25, residual: bool = True):
        super().__init__()
        try:
            from torch_geometric.nn import HypergraphConv
        except ImportError as exc:
            raise ImportError('Install PyTorch Geometric: pip install torch_geometric') from exc
        self.residual = residual
        self.dropout = dropout
        self.embed = nn.Embedding(num_nodes, hidden, padding_idx=0)
        self.conv = HypergraphConv(hidden, hidden, use_attention=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, graph) -> torch.Tensor:
        ids = torch.arange(graph.num_nodes, device=graph.hyperedge_index.device)
        x0 = self.embed(ids)
        x1 = F.relu(self.conv(x0, graph.hyperedge_index, num_edges=graph.num_edges))
        if self.residual:
            x1 = x1 + x0
        x1 = self.norm(x1)
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        edge_vectors = set_readout(x1, graph.hyperedge_index, graph.num_edges)
        return self.head(edge_vectors)


# ===== shared =====
"""Steps shared by the models that change aggregation.

The models swap the node-to-sentence aggregation rule. The same rule is
also used for final sentence readout; edge-to-node propagation stays the same.
"""
import torch
from torch.nn import functional as F


class AggregatedHypergraphClassifier(SetHypergraphClassifier):
    def forward(self, graph):
        incidence = graph.hyperedge_index
        node_ids, edge_ids = incidence
        ids = torch.arange(graph.num_nodes, device=incidence.device)
        original = self.embed(ids)

        # PyG's own learned projection, then our node-to-edge step.
        projected = self.conv.lin(original)
        edges = self.aggregator(projected)

        # Same edge-to-node message passing as non-attention HypergraphConv.
        degree = projected.new_zeros(graph.num_nodes)
        degree.index_add_(0, node_ids, projected.new_ones(node_ids.numel()))
        degree = degree.reciprocal()
        degree.masked_fill_(torch.isinf(degree), 0)
        updated = self.conv.propagate(
            incidence.flip([0]), x=edges, norm=degree,
            alpha=None, size=(graph.num_edges, graph.num_nodes)
        )
        updated = updated.reshape(graph.num_nodes, projected.shape[1])
        if self.conv.bias is not None:
            updated = updated + self.conv.bias

        updated = F.relu(updated)
        if self.residual:
            updated = updated + original
        updated = self.norm(updated)
        updated = F.dropout(updated, p=self.dropout, training=self.training)

        # We use the same aggregator at readout. Otherwise the last mean
        # would erase ordering differences between equal-bag sentences.
        return self.head(self.aggregator(updated))


# ===== windows =====
"""Chosen idea: mean pooling plus a CNN over neighboring word windows.

Pairs (k=2), triples (k=3), and the word-ID-sorted control share this code.
The same aggregation rule is used for message passing and sentence readout.
"""
import torch
from torch import nn
from torch.nn import functional as F


def occurrence_grid(incidence: torch.Tensor, positions: torch.Tensor,
                    n_edges: int, n_nodes: int, canonical: bool):
    """(sentence, rank)-to-word-id grid, masking padding.

    `canonical` sorts by node_id, retaining multiplicity but hiding actual order.
    Real order sorts (edge_id, position). This is only a different VIEW of the
    existing (node_id, hyperedge_id, position) incidence triples.
    """
    nodes, edges = incidence
    if canonical:
        key = edges.long() * (n_nodes + 1) + nodes.long()
    else:
        scale = max(int(positions.max().item()) + 2, 2)
        key = edges.long() * scale + positions.long()
    order = torch.argsort(key, stable=True)
    sorted_nodes, sorted_edges = nodes[order], edges[order]
    counts = torch.bincount(sorted_edges, minlength=n_edges)
    max_len = int(counts.max().item())
    starts = torch.cumsum(counts, 0) - counts
    ranks = torch.arange(sorted_edges.numel(), device=sorted_edges.device) - starts[sorted_edges]
    grid = torch.zeros((n_edges, max_len), dtype=torch.long, device=nodes.device)
    mask = torch.zeros((n_edges, max_len), dtype=torch.bool, device=nodes.device)
    grid[sorted_edges, ranks] = sorted_nodes
    mask[sorted_edges, ranks] = True
    return grid, mask


class OrderedWindowAggregation(nn.Module):
    """Mean + learned local-window correction; one shared aggregation operator.

    A(x) = mean_occ(x) + mean_valid_t(tanh(Conv1d_k(x_t...x_(t+k-1))))
    At zero conv weights, A is EXACTLY set mean. Gradients flow from step 1.
    The pair/triple window size k is a VALIDATION-SELECTED hyperparameter.
    """
    def __init__(self, hidden: int, grid: torch.Tensor, mask: torch.Tensor,
                 kernel_size: int):
        super().__init__()
        if kernel_size not in (2, 3):
            raise ValueError('The planned validation search uses only k=2 or k=3')
        self.kernel_size = kernel_size
        self.register_buffer('grid', grid)
        self.register_buffer('mask', mask)
        # Grouped convolution: each 4-channel group learns joint features of its
        # current/next word(s). Hidden=32 -> 512/768 learned weights (k=2/3).
        if hidden % 4:
            raise ValueError('hidden size must be divisible by 4')
        self.conv = nn.Conv1d(hidden, hidden, kernel_size,
                              groups=4, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        seq = node_embeddings[self.grid]  # [num_sentences, max_length, hidden]
        mask = self.mask.unsqueeze(-1)
        seq = seq * mask
        length = mask.sum(dim=1).clamp_min(1)
        mean = seq.sum(dim=1) / length
        # Windows start at each real occurrence and pad at right sentence boundary.
        # seq zeros are padded across edges; do not combine a word from two edges.
        window_input = F.pad(seq.transpose(1, 2), (0, self.kernel_size - 1))
        local = torch.tanh(self.conv(window_input)).transpose(1, 2)
        correction = (local * mask).sum(dim=1) / length
        return mean + correction


class OrderWindowClassifier(AggregatedHypergraphClassifier):
    """Reuse public PyG parameters and PyG edge->node propagation, replace A only."""
    def __init__(self, num_nodes: int, hidden: int, graph, kernel_size: int,
                 canonical: bool = False, dropout: float = .25, residual: bool = True):
        super().__init__(num_nodes, hidden=hidden, dropout=dropout, residual=residual)
        grid, mask = occurrence_grid(graph.hyperedge_index, graph.positions,
                                     graph.num_edges, graph.num_nodes, canonical)
        self.aggregator = OrderedWindowAggregation(hidden, grid, mask, kernel_size)
        self.kernel_size = kernel_size
        self.canonical = canonical
        # No extra independent classifier, embedding, or node propagation layer.



class PairClassifier(OrderWindowClassifier):
    """Our final model: neighboring word pairs in their original order."""
    def __init__(self, graph, hidden=32, dropout=.25):
        super().__init__(graph.num_nodes, hidden, graph, 2, canonical=False, dropout=dropout)


class TripleClassifier(OrderWindowClassifier):
    """Same idea with three-word windows instead of pairs."""
    def __init__(self, graph, hidden=32, dropout=.25):
        super().__init__(graph.num_nodes, hidden, graph, 3, canonical=False, dropout=dropout)


class SortedPairClassifier(OrderWindowClassifier):
    """Same pair CNN, but the original word order is hidden."""
    def __init__(self, graph, hidden=32, dropout=.25):
        super().__init__(graph.num_nodes, hidden, graph, 2, canonical=True, dropout=dropout)
