"""Train several aggregation ideas with the same CoLA split and optimizer.

Validation is the default. Do not use this to tune after seeing final test scores.
Run exploratory validation: python train.py --stage validate --modes position neighbor attention --seeds 13 21 42
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, matthews_corrcoef
from data import load_preprocessed
from models import (SetHypergraphClassifier, OrderWindowClassifier,
                    PairClassifier, TripleClassifier, SortedPairClassifier)
from other_ideas import (PositionClassifier, NeighborClassifier,
                         AttentionClassifier, GRUClassifier, DirectGRUClassifier)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def evaluate(logits, y, idx):
    # Access labels for the given partition ONLY.
    actual = y[idx].detach().cpu().numpy()
    pred = logits[idx].argmax(-1).detach().cpu().numpy()
    return dict(mcc=float(matthews_corrcoef(actual, pred)),
                accuracy=float(accuracy_score(actual, pred)),
                predicted_negative=int((pred == 0).sum()))


def build_model(graph, mode, hidden, dropout):
    """Keep model names simple; all experiments use the same training loop."""
    if mode == 'baseline':
        return SetHypergraphClassifier(graph.num_nodes, hidden, dropout, True)
    if mode == 'ordered2': return PairClassifier(graph, hidden, dropout)
    if mode == 'ordered3': return TripleClassifier(graph, hidden, dropout)
    if mode == 'canonical2': return SortedPairClassifier(graph, hidden, dropout)
    if mode == 'canonical3':
        return OrderWindowClassifier(graph.num_nodes, hidden, graph, 3,
                                     canonical=True, dropout=dropout)
    if mode == 'position':
        return PositionClassifier(graph, hidden, dropout)
    if mode == 'neighbor':
        return NeighborClassifier(graph, hidden, dropout)
    if mode in ('attention', 'attention_no_position'):
        return AttentionClassifier(graph, hidden, dropout,
            use_positions=(mode == 'attention'))
    if mode in ('gru', 'canonical_gru'):
        return GRUClassifier(graph, hidden, dropout, use_order=(mode == 'gru'))
    if mode in ('direct_gru', 'sorted_direct_gru'):
        return DirectGRUClassifier(graph, hidden, dropout,
                                   use_order=(mode == 'direct_gru'))
    raise ValueError('Unknown model: ' + mode)


def write_csv(path, records):
    if not records: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def train_one(graph, mode, seed, args, out_dir):
    seed_everything(seed)
    model = build_model(graph, mode, args.hidden, args.dropout).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    counts = torch.bincount(graph.labels[graph.train_idx], minlength=2).float()
    weights = counts.sum() / (2 * counts.clamp_min(1))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights if args.balance else None)
    best = (-float('inf'), -float('inf'))
    best_state, best_epoch, stale = None, None, 0
    history=[]
    ckpt = out_dir/'checkpoints'/f'{mode}_seed{seed}.pt'
    ckpt.parent.mkdir(exist_ok=True, parents=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(graph)
        loss = loss_fn(logits[graph.train_idx], graph.labels[graph.train_idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(graph)
            vm = evaluate(val_logits, graph.labels, graph.val_idx)
            val_loss = float(torch.nn.functional.cross_entropy(
                val_logits[graph.val_idx], graph.labels[graph.val_idx]))
        key = (vm['mcc'], -val_loss)
        if key > best:
            best, best_epoch, best_state = key, epoch, deepcopy(model.state_dict())
            stale = 0
            torch.save(dict(state_dict=best_state, mode=mode, seed=seed,
                           best_epoch=epoch, val_mcc=vm['mcc'], hidden=args.hidden,
                           diagnostic_only=args.diagnostic), ckpt)
        else:
            stale += 1
        history.append(dict(epoch=epoch,train_loss=float(loss.item()),
                            val_loss=val_loss,val_mcc=vm['mcc'],val_accuracy=vm['accuracy']))
        if epoch==1 or epoch%10==0 or stale>=args.patience:
            print(f'{mode:12s} seed {seed} epoch {epoch:2d}: '
                  f'MCC={vm["mcc"]:+.4f}; accuracy={vm["accuracy"]:.3f}', flush=True)
        if stale>=args.patience: break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits=model(graph)
        val=evaluate(logits,graph.labels,graph.val_idx)
    result=dict(model=mode,seed=seed,hidden=args.hidden,lr=args.lr,
                params=sum(p.numel() for p in model.parameters()),
                best_epoch=best_epoch,val_mcc=val['mcc'],
                val_accuracy=val['accuracy'],val_predicted_negative=val['predicted_negative'],
                checkpoint=ckpt.relative_to(out_dir).as_posix())
    if args.stage=='final':
        test=evaluate(logits, graph.labels, graph.test_idx)
        result.update(test_mcc=test['mcc'],test_accuracy=test['accuracy'])
        predictions=[]
        pred=logits.argmax(-1).detach().cpu().numpy()
        for idx in graph.test_idx.detach().cpu().tolist():
            predictions.append(dict(sentence_id=idx,sentence=graph.sentences[idx],
                     true_label=int(graph.labels[idx]),prediction=int(pred[idx]),
                     correct=int(pred[idx]==int(graph.labels[idx]))))
        write_csv(out_dir/f'predictions_{mode}_seed{seed}.csv',predictions)
    write_csv(out_dir/f'history_{mode}_seed{seed}.csv',history)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['validate','final'],default='validate')
    p.add_argument('--data-dir',default='saved/data')
    p.add_argument('--out',default='results_pyg')
    p.add_argument('--split-seed',type=int,default=2037)
    p.add_argument('--epochs',type=int,default=45)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--dropout',type=float,default=.25)
    p.add_argument('--balance',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--modes',nargs='+',default=['baseline','ordered2','canonical2','ordered3','canonical3'],
                   choices=['baseline','ordered2','canonical2','ordered3','canonical3','position','neighbor','attention','attention_no_position','gru','canonical_gru','direct_gru','sorted_direct_gru'])
    p.add_argument('--seeds',nargs='+',type=int,default=[13,21,42])
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    args=p.parse_args()
    args.device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    args.diagnostic=bool(getattr(sys.modules.get('torch_geometric'),'_diagnostic_backend',False))
    if args.stage=='final' and args.diagnostic:
        raise RuntimeError('Final test evaluation is prohibited with the local diagnostic. Run with actual PyG.')
    if args.stage=='final' and (len(args.seeds)<3 or len(args.modes)<2):
        raise ValueError('Final run requires at least 3 seeds and both models')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    graph=load_preprocessed(args.data_dir,args.split_seed,args.device)
    print(f'{graph.num_edges} sentences, {graph.num_nodes} word nodes, '
          f'{graph.hyperedge_index.shape[1]} word occurrences; '
          f'{len(graph.train_idx)} train, {len(graph.val_idx)} val, '
          f'{len(graph.test_idx)} untouched test; backend: '
          f'{"CPU equations only" if args.diagnostic else "PUBLIC PyG"}', flush=True)
    config=dict(split_seed=args.split_seed,epochs=args.epochs,patience=args.patience,
                hidden=args.hidden,lr=args.lr,dropout=args.dropout,balance=args.balance,
                backend='CPU-equation-diagnostic' if args.diagnostic else 'PyG')
    config_file=out/'configuration.json'
    if args.stage=='final':
        if not config_file.exists():
            raise ValueError('Validate and save configuration before final stage')
        old=json.loads(config_file.read_text())
        if config!=old:
            raise ValueError('Configuration changed after validation')
        choice_file=out/'selected_window.json'
        if not choice_file.exists():
            raise ValueError('Validation must finish to select window size')
        selected=json.loads(choice_file.read_text())['selected_ordered_model']
        required={'baseline',selected}
        if not required.issubset(set(args.modes)):
            raise ValueError(f'Final modes must include baseline and validation-selected {selected}')
        other={'ordered2','ordered3'}-{selected}
        if other & set(args.modes):
            raise ValueError('Do not evaluate nonselected window sizes on the test partition')
    else:
        config_file.write_text(json.dumps(config,indent=2))
    records=[]
    for mode in args.modes:
        for seed in args.seeds:
            print(f'\nRunning {mode} seed {seed}',flush=True)
            records.append(train_one(graph,mode,seed,args,out))
            write_csv(out/('validation_runs.csv' if args.stage=='validate' else 'final_runs.csv'),records)
    print('\nFINISHED. Mean validation MCC:',flush=True)
    averages={}
    for mode in args.modes:
        v=[r['val_mcc'] for r in records if r['model']==mode]
        averages[mode]=float(np.mean(v))
        print(f' {mode}: {averages[mode]:+.4f}',flush=True)
    if args.stage=='validate' and {'ordered2','ordered3'}.issubset(averages):
        chosen=max(('ordered2','ordered3'),key=lambda mode:averages[mode])
        (out/'selected_window.json').write_text(json.dumps({
            'selected_ordered_model':chosen,'selection_metric':'mean validation MCC across supplied seeds',
            'averages':averages,'note':'freeze before final test, do not select by test results'
        },indent=2),encoding='utf8')
        print('SELECTED window on validation:',chosen,flush=True)

if __name__=='__main__':main()
