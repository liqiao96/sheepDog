#!/usr/bin/env python
"""Train SheepDog on a train-only split, then compare inference window policies."""
import argparse
import json
import os
import pickle
import statistics

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AdamW, RobertaModel, RobertaTokenizer, get_linear_schedule_with_warmup

from long_document_window_eval import make_windows, predict_window_probabilities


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


def encode(tokenizer, text, max_len):
    item = tokenizer.encode_plus(
        text, add_special_tokens=True, max_length=max_len,
        pad_to_max_length=True, truncation=True,
        return_token_type_ids=False, return_attention_mask=True,
        return_tensors='pt')
    return item['input_ids'].view(-1), item['attention_mask'].view(-1)


class TrainDataset(Dataset):
    def __init__(self, indices, texts, aug1, aug2, labels, fg, fg1, fg2, tokenizer, max_len):
        self.indices = indices
        self.texts, self.aug1, self.aug2 = texts, aug1, aug2
        self.labels, self.fg, self.fg1, self.fg2 = labels, fg, fg1, fg2
        self.tokenizer, self.max_len = tokenizer, max_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        ids, mask = encode(self.tokenizer, self.texts[j], self.max_len)
        ids1, mask1 = encode(self.tokenizer, self.aug1[j], self.max_len)
        ids2, mask2 = encode(self.tokenizer, self.aug2[j], self.max_len)
        return {
            'input_ids': ids, 'attention_mask': mask,
            'input_ids_aug1': ids1, 'attention_mask_aug1': mask1,
            'input_ids_aug2': ids2,
            # Preserve the original SheepDog loader behavior for a faithful
            # baseline comparison (it returns the aug1 mask for aug2).
            'attention_mask_aug2': mask1,
            'labels': torch.tensor(int(self.labels[j]), dtype=torch.long),
            'fg_label': torch.tensor(self.fg[j], dtype=torch.float32),
            'fg_label_aug1': torch.tensor(self.fg1[j], dtype=torch.float32),
            'fg_label_aug2': torch.tensor(self.fg2[j], dtype=torch.float32),
        }


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_training_material(data_root):
    base = os.path.join(data_root, 'news_articles', 'politifact_train.pkl')
    data = load_pickle(base)
    styles = {
        name: load_pickle(os.path.join(data_root, 'reframings', 'politifact_train_{}.pkl'.format(name)))['rewritten']
        for name in ['objective', 'neutral', 'emotionally_triggering', 'sensational']
    }
    att_a = load_pickle(os.path.join(data_root, 'veracity_attributions',
                                     'politifact_fake_standards_objective_emotionally_triggering.pkl'))
    att_b = load_pickle(os.path.join(data_root, 'veracity_attributions',
                                     'politifact_fake_standards_neutral_sensational.pkl'))
    return data, styles, att_a, att_b


def select_epoch_augmentations(styles, att_a, att_b, indices, rng):
    # Match SheepDog's per-epoch 50/50 choice between its two paired style sets.
    aug1 = list(styles['objective'])
    aug2 = list(styles['emotionally_triggering'])
    fg = np.array(att_a['orig_fg'], copy=True)
    fg1 = np.array(att_a['mainstream_fg'], copy=True)
    fg2 = np.array(att_a['tabloid_fg'], copy=True)
    replace = rng.choice(len(aug1), len(aug1) // 2, replace=False)
    for i in replace:
        aug1[i] = styles['neutral'][i]
        aug2[i] = styles['sensational'][i]
        fg[i] = att_b['orig_fg'][i]
        fg1[i] = att_b['mainstream_fg'][i]
        fg2[i] = att_b['tabloid_fg'][i]
    return aug1, aug2, fg, fg1, fg2


def train_one(seed, args, data, styles, att_a, att_b, tokenizer, train_idx, val_idx):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = RobertaClassifier().to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = args.epochs * int(np.ceil(len(train_idx) / float(args.batch_size)))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                                num_training_steps=10000)
    labels = np.asarray(data['labels'], dtype=np.int64)

    for epoch in range(args.epochs):
        model.train()
        aug1, aug2, fg, fg1, fg2 = select_epoch_augmentations(
            styles, att_a, att_b, train_idx, np.random.RandomState(seed * 100 + epoch))
        loader = DataLoader(TrainDataset(train_idx, data['news'], aug1, aug2, labels,
                                         fg, fg1, fg2, tokenizer, args.max_len),
                            batch_size=args.batch_size, shuffle=True, num_workers=0)
        losses = []
        for batch in loader:
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            ids1 = batch['input_ids_aug1'].to(device)
            mask1 = batch['attention_mask_aug1'].to(device)
            ids2 = batch['input_ids_aug2'].to(device)
            mask2 = batch['attention_mask_aug2'].to(device)
            target = batch['labels'].to(device)
            fg0 = batch['fg_label'].to(device)
            fg_a = batch['fg_label_aug1'].to(device)
            fg_b = batch['fg_label_aug2'].to(device)

            out, logits = model(ids, mask)
            out1, logits1 = model(ids1, mask1)
            out2, logits2 = model(ids2, mask2)
            finegrain = (F.binary_cross_entropy(torch.sigmoid(out), fg0) +
                         F.binary_cross_entropy(torch.sigmoid(out1), fg_a) +
                         F.binary_cross_entropy(torch.sigmoid(out2), fg_b)) / 3.0
            supervised = F.cross_entropy(logits, target)
            p = F.softmax(logits, dim=-1)
            consistency = (F.kl_div(F.log_softmax(logits1, dim=-1), p, reduction='batchmean') +
                           F.kl_div(F.log_softmax(logits2, dim=-1), p, reduction='batchmean')) / 2.0
            loss = supervised + consistency + finegrain
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.item()))
        print('seed={} epoch={}/{} mean_loss={:.4f}'.format(
            seed, epoch + 1, args.epochs, float(np.mean(losses))), flush=True)

    # Validation only: compare the checkpoint under three fixed inference policies.
    model.eval()
    val_texts = [data['news'][i] for i in val_idx]
    val_labels = labels[val_idx]
    lengths, all_windows, tails = [], [], []
    for text in val_texts:
        length, windows, tail = make_windows(tokenizer, text, args.max_len, args.stride)
        lengths.append(length)
        all_windows.append(windows)
        tails.append(tail)
    flat_head = [doc[0] for doc in all_windows]
    flat_tail = tails
    full_flat, full_map = [], []
    for doc_i, windows in enumerate(all_windows):
        for window in windows:
            full_flat.append(window)
            full_map.append(doc_i)
    head_probs = np.asarray(predict_window_probabilities(model, flat_head, device, args.eval_batch_size))
    tail_probs = np.asarray(predict_window_probabilities(model, flat_tail, device, args.eval_batch_size))
    full_chunks = predict_window_probabilities(model, full_flat, device, args.eval_batch_size)
    sums = np.zeros((len(val_idx), 2), dtype=np.float64)
    counts = np.zeros(len(val_idx), dtype=np.float64)
    for doc_i, prob in zip(full_map, full_chunks):
        sums[doc_i] += prob
        counts[doc_i] += 1
    window_probs = sums / counts[:, None]
    lengths = np.asarray(lengths)

    output = {}
    for group, selected in [
        ('all', np.ones(len(val_idx), dtype=bool)),
        ('<=512', lengths <= 512),
        ('>512', lengths > 512),
        ('>1024', lengths > 1024),
    ]:
        if selected.sum() == 0:
            continue
        output[group] = {'n': int(selected.sum())}
        for name, probs in [('head', head_probs), ('tail', tail_probs), ('window_mean', window_probs)]:
            pred = probs[selected].argmax(axis=1)
            output[group][name] = {
                'accuracy': float(accuracy_score(val_labels[selected], pred)),
                'macro_f1': float(f1_score(val_labels[selected], pred, average='macro', zero_division=0)),
            }
    del model
    torch.cuda.empty_cache()
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='../SheepDog/data')
    parser.add_argument('--split-seed', type=int, default=1202)
    parser.add_argument('--val-fraction', type=float, default=0.20)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=8)
    parser.add_argument('--max-len', type=int, default=512)
    parser.add_argument('--stride', type=int, default=384)
    parser.add_argument('--split-output', default='results/politifact_longdoc_validation_split.json')
    parser.add_argument('--report-output', default='results/politifact_longdoc_validation.txt')
    args = parser.parse_args()

    data, styles, att_a, att_b = load_training_material(args.data_root)
    labels = np.asarray(data['labels'], dtype=np.int64)
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(indices, test_size=args.val_fraction,
                                          random_state=args.split_seed, stratify=labels)
    os.makedirs(os.path.dirname(args.split_output), exist_ok=True)
    with open(args.split_output, 'w') as f:
        json.dump({'split_seed': args.split_seed, 'val_fraction': args.val_fraction,
                   'train_indices': train_idx.tolist(), 'validation_indices': val_idx.tolist(),
                   'label_counts': {'train': np.bincount(labels[train_idx]).tolist(),
                                    'validation': np.bincount(labels[val_idx]).tolist()}}, f, indent=2)
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    results = []
    for seed in seeds:
        print('Training baseline on {} articles; validation={} seed={}'.format(
            len(train_idx), len(val_idx), seed), flush=True)
        results.append(train_one(seed, args, data, styles, att_a, att_b, tokenizer, train_idx, val_idx))

    groups = sorted(set(group for result in results for group in result))
    lines = [
        'SheepDog train-only validation: first-512 vs tail-512 vs window-mean inference',
        'Train/validation split: stratified {:.0%}; split seed {}; train={} validation={}'.format(
            args.val_fraction, args.split_seed, len(train_idx), len(val_idx)),
        'Model seeds: {}; epochs={}; batch_size={}; max_len={}; stride={}'.format(
            seeds, args.epochs, args.batch_size, args.max_len, args.stride),
        'No official test examples were used; all methods use the same trained checkpoint per seed.',
    ]
    for group in groups:
        lines.append('\n[{}] n={}'.format(group, results[0][group]['n']))
        for method in ['head', 'tail', 'window_mean']:
            accs = [r[group][method]['accuracy'] for r in results]
            f1s = [r[group][method]['macro_f1'] for r in results]
            lines.append('{}: accuracy {:.4f} +/- {:.4f}; macro-F1 {:.4f} +/- {:.4f}'.format(
                method, statistics.mean(accs), statistics.stdev(accs) if len(accs) > 1 else 0.0,
                statistics.mean(f1s), statistics.stdev(f1s) if len(f1s) > 1 else 0.0))
    report = '\n'.join(lines) + '\n'
    print('\n' + report)
    with open(args.report_output, 'w') as f:
        f.write(report)
    print('Saved report to {}'.format(args.report_output))


if __name__ == '__main__':
    main()
