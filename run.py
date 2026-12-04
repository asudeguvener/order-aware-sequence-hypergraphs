"""Run the final three models on CoLA using their saved weights.

Only baseline, ordered pairs, and sorted pairs are in the final comparison.
Recomputes MCC and accuracy from the model predictions, not from the table.

Reproduce the final result table with ONE command.

  python run.py            -> run nine saved PyG models on the held-out set
  python run.py --saved    -> recompute from their archived predictions
  python run.py --retrain  -> train the fixed three models from scratch

The new GRU is intentionally NOT part of the submitted test comparison.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import accuracy_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parent
SEEDS = (13, 21, 42)
MODES = ('baseline', 'ordered2', 'canonical2')
NAMES = {'baseline': 'Set baseline', 'ordered2': 'Ordered pairs (k=2)',
         'canonical2': 'Sorted-pair control'}


def saved_rows():
    rows = []
    for mode in MODES:
        for seed in SEEDS:
            path = ROOT / 'saved' / 'results' / f'predictions_{mode}_seed{seed}.csv'
            with path.open(newline='', encoding='utf-8') as f:
                predictions = list(csv.DictReader(f))
            actual = [int(p['true_label']) for p in predictions]
            predicted = [int(p['prediction']) for p in predictions]
            rows.append(dict(model=mode, seed=seed,
                             test_mcc=matthews_corrcoef(actual, predicted),
                             test_accuracy=accuracy_score(actual, predicted)))
    return rows


def file_hash(path):
    hasher = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def checkpoint_rows():
    # This is the real model inference, NOT just reading results from a CSV.
    import torch
    import torch_geometric  # noqa: F401 -- required public implementation
    from data import load_preprocessed
    from train import build_model, evaluate

    frozen = json.loads((ROOT / 'saved' / 'settings.json').read_text())
    chosen = frozen['chosen']
    assert chosen['hidden'] == 32 and chosen['lr'] == 0.003
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    graph = load_preprocessed(ROOT / 'saved' / 'data', 2037, device)
    print(f'Evaluating saved PyG models on {device} ({len(graph.test_idx)} test sentences)...')
    rows = []
    for mode in MODES:
        for seed in SEEDS:
            info = frozen['checkpoints'][f'{mode}_{seed}']
            path = ROOT / 'saved' / info['path']
            assert file_hash(path) == info['sha256'], f'Checkpoint changed: {path}'
            state = torch.load(path, map_location='cpu', weights_only=True)
            assert state['seed'] == seed and state['mode'] == mode
            model = build_model(graph, mode, chosen['hidden'], .25).to(device)
            model.load_state_dict(state['state_dict'], strict=True)
            model.eval()
            with torch.no_grad():
                logits = model(graph)
            result = evaluate(logits, graph.labels, graph.test_idx)
            rows.append(dict(model=mode, seed=seed,
                             test_mcc=result['mcc'], test_accuracy=result['accuracy']))
    return rows


def retrain_rows():
    # Same architecture and fixed training recipe as the original selected run.
    # Scores can move slightly between PyTorch/PyG or hardware versions.
    import torch
    import torch_geometric  # noqa: F401
    from data import load_preprocessed
    from train import train_one, evaluate, build_model

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    graph = load_preprocessed(ROOT / 'saved' / 'data', 2037, device)
    args = SimpleNamespace(hidden=32, dropout=.25, lr=.003, balance=True,
                           epochs=45, patience=10, stage='validate',
                           device=device, diagnostic=False)
    out = ROOT / 'retrained'
    if out.exists():
        raise SystemExit('retrained/ exists. Move it before another full rerun.')
    out.mkdir(parents=True)
    rows = []
    for mode in MODES:
        for seed in SEEDS:
            # train_one saves the validation-selected checkpoint, using only
            # training and validation labels. Test labels are opened afterwards.
            train_one(graph, mode, seed, args, out)
            ckpt = torch.load(out / 'checkpoints' / f'{mode}_seed{seed}.pt',
                              map_location='cpu', weights_only=True)
            model = build_model(graph, mode, 32, .25).to(device)
            model.load_state_dict(ckpt['state_dict'], strict=True)
            model.eval()
            with torch.no_grad():
                result = evaluate(model(graph), graph.labels, graph.test_idx)
            rows.append(dict(model=mode, seed=seed,
                             test_mcc=result['mcc'], test_accuracy=result['accuracy']))
    return rows


def report(rows, compare=True):
    # One table: the three seeds and the mean. Accuracy is included too.
    print('\nCoLA final test (same seeds and split)')
    print(f'{"Model":24s} {"13":>7s} {"21":>7s} {"42":>7s} {"Mean MCC":>10s} {"Mean acc":>10s}')
    print('-' * 72)
    table = []
    for mode in MODES:
        runs = {r['seed']: r for r in rows if r['model'] == mode}
        mccs = [runs[s]['test_mcc'] for s in SEEDS]
        accuracies = [runs[s]['test_accuracy'] for s in SEEDS]
        item = dict(model=NAMES[mode], mcc_seed13=mccs[0], mcc_seed21=mccs[1],
                    mcc_seed42=mccs[2], mean_mcc=float(np.mean(mccs)),
                    sd_mcc=float(np.std(mccs, ddof=1)),
                    mean_accuracy=float(np.mean(accuracies)))
        print(f'{NAMES[mode]:24s} {mccs[0]:7.4f} {mccs[1]:7.4f} {mccs[2]:7.4f} '
              f'{item["mean_mcc"]:10.4f} {item["mean_accuracy"]:10.2%}')
        table.append(item)
    if compare:
        with (ROOT / 'saved' / 'results' / 'final_runs.csv').open(newline='') as f:
            expected = {(r['model'], int(r['seed'])): r for r in csv.DictReader(f)}
        max_diff = max(abs(r[k] - float(expected[(r['model'],r['seed'])][k]))
                       for r in rows for k in ('test_mcc', 'test_accuracy'))
        if max_diff > 1e-6:
            raise SystemExit('Results differ from the original checkpoints. Check PyG/Torch versions.')
        print('\nVerified: all nine runs match the saved final results.')
    with (ROOT / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('Saved results.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--saved', action='store_true',
                        help='recompute table from saved per-sentence predictions (no PyG required)')
    parser.add_argument('--retrain', action='store_true',
                        help='train new checkpoints with frozen settings, then evaluate (slow)')
    args = parser.parse_args()
    if args.saved and args.retrain:
        parser.error('Choose only one mode.')
    if args.saved:
        report(saved_rows())
    elif args.retrain:
        report(retrain_rows(), compare=False)
    else:
        report(checkpoint_rows())
