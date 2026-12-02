#!/usr/bin/env python
"""Compare truncation and sliding-window inference for SheepDog checkpoints."""
import argparse
import os
import pickle
import statistics

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from transformers import RobertaModel, RobertaTokenizer


class RobertaClassifier(nn.Module):
    def __init__(self, n_classes=4):
        super(RobertaClassifier, self).__init__()
        self.roberta = RobertaModel.from_pretrained('roberta-base')
        self.dropout = nn.Dropout(p=0.5)
        self.fc_out = nn.Linear(self.roberta.config.hidden_size, n_classes)
        self.binary_transform = nn.Linear(self.roberta.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs[1])
        return self.fc_out(pooled), self.binary_transform(pooled)


def make_windows(tokenizer, text, max_len, stride):
    content = tokenizer.encode(text, add_special_tokens=False)
    body_len = max_len - tokenizer.num_special_tokens_to_add(pair=False)
    # A document that fits in one model input must remain a single window.
    # Longer documents advance by stride until a final (possibly partial)
    # window covers the remaining tokens; the final window is padded below.
    starts = [0]
    while starts[-1] + body_len < len(content):
        starts.append(starts[-1] + stride)
    windows = []
    for start in starts:
        ids = tokenizer.build_inputs_with_special_tokens(content[start:start + body_len])
        ids = ids[:max_len]
        mask = [1] * len(ids)
        pad = max_len - len(ids)
        ids += [tokenizer.pad_token_id] * pad
        mask += [0] * pad
        windows.append((ids, mask))
    tail_start = max(0, len(content) - body_len)
    tail_ids = tokenizer.build_inputs_with_special_tokens(content[tail_start:tail_start + body_len])
    tail_ids = tail_ids[:max_len]
    tail_mask = [1] * len(tail_ids)
    pad = max_len - len(tail_ids)
    tail_ids += [tokenizer.pad_token_id] * pad
    tail_mask += [0] * pad
    return len(content) + tokenizer.num_special_tokens_to_add(pair=False), windows, (tail_ids, tail_mask)


def predict_window_probabilities(model, windows, device, batch_size):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size]
            ids = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
            masks = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
            _, logits = model(ids, masks)
            outputs.extend(torch.softmax(logits, dim=-1).cpu().numpy())
    return outputs


def metrics(y_true, probs):
    pred = np.asarray(probs).argmax(axis=1)
    return accuracy_score(y_true, pred), f1_score(y_true, pred, average='macro', zero_division=0)


def describe(name, y_true, probs, selected):
    selected = np.asarray(selected, dtype=bool)
    if selected.sum() == 0:
        return None
    acc, f1 = metrics(np.asarray(y_true)[selected], np.asarray(probs)[selected])
    return {'name': name, 'n': int(selected.sum()), 'accuracy': float(acc), 'macro_f1': float(f1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='../SheepDog/data/news_articles/politifact_test.pkl')
    parser.add_argument('--checkpoint-dir', default='../SheepDog/checkpoints')
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--max-len', type=int, default=512)
    parser.add_argument('--stride', type=int, default=384)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output', default='results/politifact_long_document_window_eval.txt')
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    with open(args.data, 'rb') as f:
        dataset = pickle.load(f)
    texts = dataset['news']
    labels = np.asarray(dataset['labels'], dtype=np.int64)

    print('Tokenizing {} articles...'.format(len(texts)), flush=True)
    lengths, windows_by_doc = [], []
    tails_by_doc = []
    for text in texts:
        length, windows, tail_window = make_windows(tokenizer, text, args.max_len, args.stride)
        lengths.append(length)
        windows_by_doc.append(windows)
        tails_by_doc.append(tail_window)
    lengths = np.asarray(lengths)
    print('Token length: median={} p90={} max={} >512={}/{} ({:.1%})'.format(
        int(np.median(lengths)), int(np.percentile(lengths, 90)), int(lengths.max()),
        int((lengths > args.max_len).sum()), len(lengths), (lengths > args.max_len).mean()))

    bins = [
        ('all', np.ones(len(texts), dtype=bool)),
        ('<=512', lengths <= 512),
        ('513-1024', (lengths > 512) & (lengths <= 1024)),
        ('>1024', lengths > 1024),
    ]
    results = {'head': [], 'tail': [], 'window_mean': []}
    for iteration in range(args.iterations):
        checkpoint = os.path.join(args.checkpoint_dir, 'politifact_iter{}.m'.format(iteration))
        if not os.path.exists(checkpoint):
            raise IOError('Missing checkpoint: {}'.format(checkpoint))
        print('Loading checkpoint {}'.format(checkpoint), flush=True)
        model = RobertaClassifier().to(device)
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state)
        model.eval()

        all_windows, mapping = [], []
        head_idx, tail_idx = [], []
        for doc_idx, windows in enumerate(windows_by_doc):
            head_idx.append(len(all_windows))
            all_windows.append(windows[0])
            mapping.append(doc_idx)
            tail_idx.append(len(all_windows))
            all_windows.append(tails_by_doc[doc_idx])
            mapping.append(doc_idx)
        # Add every full-document window once; head and tail are included in this set.
        full_windows, full_mapping = [], []
        for doc_idx, windows in enumerate(windows_by_doc):
            for window in windows:
                full_windows.append(window)
                full_mapping.append(doc_idx)

        head_tail_probs = predict_window_probabilities(model, all_windows, device, args.batch_size)
        full_probs = predict_window_probabilities(model, full_windows, device, args.batch_size)
        head_probs = np.asarray([head_tail_probs[i] for i in head_idx])
        tail_probs = np.asarray([head_tail_probs[i] for i in tail_idx])
        accum = np.zeros((len(texts), 2), dtype=np.float64)
        counts = np.zeros(len(texts), dtype=np.int64)
        for doc_idx, prob in zip(full_mapping, full_probs):
            accum[doc_idx] += prob
            counts[doc_idx] += 1
        window_probs = accum / counts[:, None]

        for name, probs in [('head', head_probs), ('tail', tail_probs), ('window_mean', window_probs)]:
            run = [describe(name, labels, probs, mask) for _, mask in bins]
            results[name].append(run)
        del model
        torch.cuda.empty_cache()

    lines = []
    lines.append('SheepDog inference-only long-document comparison')
    lines.append('Data: {}; checkpoints: {} seeds (iterations 0..{})'.format(args.data, args.iterations, args.iterations - 1))
    lines.append('Tokenizer: roberta-base; max_len={}; stride={}; no model retraining'.format(args.max_len, args.stride))
    lines.append('Full-window aggregation: arithmetic mean of per-window softmax probabilities.')
    for bin_idx, (bin_name, mask) in enumerate(bins):
        lines.append('\n[{}] n={}'.format(bin_name, int(mask.sum())))
        for method in ['head', 'tail', 'window_mean']:
            accs = [r[bin_idx]['accuracy'] for r in results[method]]
            f1s = [r[bin_idx]['macro_f1'] for r in results[method]]
            lines.append('{}: accuracy {:.4f} +/- {:.4f}; macro-F1 {:.4f} +/- {:.4f}'.format(
                method, statistics.mean(accs), statistics.stdev(accs) if len(accs) > 1 else 0.0,
                statistics.mean(f1s), statistics.stdev(f1s) if len(f1s) > 1 else 0.0))
    report = '\n'.join(lines) + '\n'
    print('\n' + report)
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(args.output, 'w') as f:
        f.write(report)
    print('Saved report to {}'.format(args.output))


if __name__ == '__main__':
    main()
