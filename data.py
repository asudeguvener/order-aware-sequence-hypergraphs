"""Download public CoLA labels and build an occurrence-level transductive hypergraph.

The baseline uses (word_id, sentence_id) pairs but intentionally IGNORES position.
We still export position so the input records match the assignment specification.
"""
from __future__ import annotations
import csv
import json
import re
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from types import SimpleNamespace
import torch
from sklearn.model_selection import GroupShuffleSplit

COLA_URL = 'https://nyu-mll.github.io/CoLA/cola_public_1.1.zip'
LABELED_FILES = ('in_domain_train.tsv', 'in_domain_dev.tsv', 'out_of_domain_dev.tsv')
TOKEN_REGEX = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)


def tokenize(sentence: str) -> list[str]:
    return TOKEN_REGEX.findall(sentence.lower())


def ensure_cola(data_dir: Path, *, allow_download: bool = True) -> Path:
    """Get official CoLA public zip, extract, return folder with raw *.tsv files."""
    raw_dir = data_dir / 'cola_public' / 'raw'
    if all((raw_dir / n).is_file() for n in LABELED_FILES):
        return raw_dir
    if not allow_download:
        raise FileNotFoundError(f'Expected the official public CoLA files in {raw_dir}')
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / 'cola_public_1.1.zip'
    if not archive_path.exists():
        print(f'Downloading CoLA 1.1 from {COLA_URL}', flush=True)
        urllib.request.urlretrieve(COLA_URL, archive_path)
    with zipfile.ZipFile(archive_path) as zf:
        safe_root = data_dir.resolve()
        for item in zf.infolist():
            resolved = (data_dir / item.filename).resolve()
            if not resolved.is_relative_to(safe_root):
                raise ValueError('Archive contains unsafe file path')
        zf.extractall(data_dir)
    if not all((raw_dir / n).is_file() for n in LABELED_FILES):
        raise FileNotFoundError('Extracted archive has unexpected directory layout')
    return raw_dir


def read_cola(raw_dir: Path) -> list[tuple[str, int, str]]:
    """Read labels from 3 public train/dev files, NOT the hidden test set."""
    rows = []
    for name in LABELED_FILES:
        with (raw_dir / name).open(encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                parts = line.rstrip('\r\n').split('\t', 3)
                if len(parts) != 4 or parts[1] not in ('0', '1'):
                    raise ValueError(f'Invalid CoLA row: {name}:{line_no}')
                sentence = parts[3].strip()
                if sentence:
                    rows.append((sentence, int(parts[1]), name))
    if not rows:
        raise ValueError('No labeled CoLA sentences found')
    return rows


@dataclass
class HypergraphData:
    sentences: list[str]
    source_files: list[str]
    labels: torch.Tensor
    hyperedge_index: torch.Tensor
    positions: torch.Tensor
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    vocab: dict[str, int]

    @property
    def num_nodes(self) -> int:
        return len(self.vocab)

    @property
    def num_edges(self) -> int:
        return len(self.sentences)

    def to(self, device: torch.device) -> 'HypergraphData':
        fields = ('labels', 'hyperedge_index', 'positions',
                  'train_idx', 'val_idx', 'test_idx')
        return replace(self, **{k: getattr(self, k).to(device) for k in fields})


def build_graph(rows: list[tuple[str, int, str]], split_seed: int = 42,
                min_count: int = 2) -> HypergraphData:
    """Sentence -> hyperedge; word type (frequency >= min_count) -> node.

    Occurrences of rare words use <rare> to preserve positions and sentence lengths.
    All public sentence features are part of the graph, but the labels are split.
    """
    sentences = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    files = [r[2] for r in rows]
    tokenized = [tokenize(s) or ['<empty>'] for s in sentences]
    counts = Counter(word for tokens in tokenized for word in tokens)
    # The pad entry is unused in incidence pairs and receives no learned gradient.
    vocab = {'<pad>': 0, '<rare>': 1, '<empty>': 2}
    for word in sorted(word for word, count in counts.items() if count >= min_count):
        if word not in vocab:
            vocab[word] = len(vocab)
    triples = []
    for sentence_id, tokens in enumerate(tokenized):
        for position, word in enumerate(tokens):
            triples.append((vocab.get(word, vocab['<rare>']), sentence_id, position))
    occurrences = torch.tensor(triples, dtype=torch.long)
    groups = np.array([' '.join(tokens) for tokens in tokenized])
    indices = np.arange(len(rows))
    train, remainder = next(GroupShuffleSplit(
        n_splits=1, train_size=0.70, random_state=split_seed
    ).split(indices, groups=groups))
    val_local, test_local = next(GroupShuffleSplit(
        n_splits=1, train_size=0.50, random_state=split_seed + 1
    ).split(remainder, groups=groups[remainder]))
    return HypergraphData(
        sentences=sentences, source_files=files,
        labels=torch.tensor(labels, dtype=torch.long),
        hyperedge_index=occurrences[:, :2].T.contiguous(),
        positions=occurrences[:, 2].contiguous(),
        train_idx=torch.tensor(train, dtype=torch.long),
        val_idx=torch.tensor(remainder[val_local], dtype=torch.long),
        test_idx=torch.tensor(remainder[test_local], dtype=torch.long),
        vocab=vocab,
    )


def export_graph(graph: HypergraphData, output_dir: Path):
    output_dir.mkdir(exist_ok=True, parents=True)
    with (output_dir / 'incidence.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['node_id', 'hyperedge_id', 'position'])
        writer.writerows(zip(graph.hyperedge_index[0].tolist(),
                             graph.hyperedge_index[1].tolist(), graph.positions.tolist()))
    (output_dir / 'vocab.json').write_text(json.dumps(graph.vocab, indent=2), encoding='utf-8')
    split = [''] * graph.num_edges
    for name, ids in [('train', graph.train_idx), ('val', graph.val_idx),
                      ('test', graph.test_idx)]:
        for idx in ids.tolist():
            split[idx] = name
    with (output_dir / 'sentences.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['hyperedge_id', 'sentence', 'label', 'source', 'split'])
        writer.writerows((idx, sentence, int(graph.labels[idx]), graph.source_files[idx],
                          split[idx]) for idx, sentence in enumerate(graph.sentences))
    print(f'Saved {graph.num_edges} sentences, {graph.num_nodes} vocabulary nodes, '
          f'{graph.hyperedge_index.shape[1]} occurrence triples to {output_dir}')


# Load the saved graph and reproduce the original grouped split.
def load_preprocessed(data_dir, split_seed=2037, device='cpu'):
    d=Path(data_dir)
    sentences=pd.read_csv(d/'sentences.csv', keep_default_na=False)
    occurrences=pd.read_csv(d/'incidence.csv')
    vocab=json.loads((d/'vocab.json').read_text(encoding='utf-8'))
    label=torch.as_tensor(sentences['label'].to_numpy(dtype=np.int64))
    inc=torch.as_tensor(occurrences[['node_id','hyperedge_id']].to_numpy(dtype=np.int64).T.copy())
    pos=torch.as_tensor(occurrences['position'].to_numpy(dtype=np.int64))
    # Always rebuild the grouped split from sentence text and the chosen seed.
    # The data CSV also records the split used for the submitted experiment (2037).
    groups=np.array([' '.join(tokenize(s) or ['<empty>']) for s in sentences['sentence']])
    idx=np.arange(len(sentences))
    train, rem=next(GroupShuffleSplit(n_splits=1, train_size=.70, random_state=split_seed).split(idx,groups=groups))
    vlocal,tlocal=next(GroupShuffleSplit(n_splits=1, train_size=.50, random_state=split_seed+1).split(rem,groups=groups[rem]))
    splits=dict(train=torch.as_tensor(train),val=torch.as_tensor(rem[vlocal]),test=torch.as_tensor(rem[tlocal]))
    if split_seed == 2037:
        from_file=sentences['split'].to_numpy()
        for name, indices in splits.items():
            assert all(from_file[indices] == name), 'Saved split does not match split seed 2037'
    n=len(sentences)
    assert set(splits['train'].tolist()).isdisjoint(splits['val'].tolist())
    assert set(splits['train'].tolist()).isdisjoint(splits['test'].tolist())
    assert set(splits['val'].tolist()).isdisjoint(splits['test'].tolist())
    assert sorted(splits['train'].tolist()+splits['val'].tolist()+splits['test'].tolist())==list(range(n))
    assert len(inc[0])==len(pos)
    return SimpleNamespace(
        sentences=sentences['sentence'].tolist(),labels=label.to(device),
        hyperedge_index=inc.to(device), positions=pos.to(device),
        train_idx=splits['train'].to(device),val_idx=splits['val'].to(device),
        test_idx=splits['test'].to(device), num_nodes=len(vocab),num_edges=n,
    )


