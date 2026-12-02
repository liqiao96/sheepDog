# Experiment log: long-document windows in SheepDog

**Date:** 2026-12-02
**Branch:** `dev1202`
**Status:** exploratory evaluation complete; no long-document model change accepted.

## Research context

The project studies pure-text fake-news detection using SheepDog and its RoBERTa-base model. Style robustness remains relevant, but it is not the only candidate direction. We are looking for mechanisms that improve detection while retaining the original task and keeping experiments affordable and reproducible.

This experiment tested one specific hypothesis: **does truncating articles to the first 512 RoBERTa tokens discard useful classification information, and does averaging predictions from multiple windows help?** It does not test a learned chunk-attention module.

## Data and implementation facts

- SheepDog's current input pipeline sets `max_len=512` and truncates longer texts.
- `data/news_articles/*.pkl` entries contain only `news` and `labels`; source IDs/event IDs are not present in these records.
- In the available source-match metadata, no PolitiFact train/test items were matched to upstream FakeNewsNet records (0/360 train; 0/90 test). Thus these runs could not use source- or event-grouped splits.
- Token counts below used the `roberta-base` tokenizer. The initial count ran under Transformers 4.46.3; the actual model experiments used the project environment (Python 3.7, PyTorch 1.10.0+cu111, Transformers 4.13.0, RTX 4080 SUPER). Recompute lengths under the locked project environment before treating small boundary differences as exact.

### Fraction of articles over 512 tokens

| Dataset | Split | Over 512 | Proportion |
|---|---:|---:|---:|
| PolitiFact | train | 182/360 | 50.6% |
| PolitiFact | test | 57/90 | 63.3% |
| GossipCop | train | 3,212/6,332 | 50.7% |
| GossipCop | test | 883/1,584 | 55.7% |

This establishes that truncation affects many rows, but does not establish that it causes classification errors.

## Experiment A: inference-only comparison on the existing PolitiFact test set

Used the ten available baseline checkpoints, `politifact_iter0.m` through `politifact_iter9.m`, without further training. Compared:

1. the first 512 tokens (current baseline behavior);
2. the last 512 tokens;
3. overlapping windows with stride 384, averaging each window's softmax probabilities.

Results are mean ± standard deviation across the ten checkpoints. Article groups are fixed by full tokenizer length.

| Test group | n | First window Macro-F1 | Last window Macro-F1 | Window-mean Macro-F1 |
|---|---:|---:|---:|---:|
| All | 90 | 0.8874 ± 0.0257 | 0.8738 ± 0.0347 | 0.8951 ± 0.0283 |
| ≤512 | 33 | 0.8541 ± 0.0551 | 0.8541 ± 0.0551 | 0.8541 ± 0.0551 |
| 513–1,024 | 21 | 0.9275 ± 0.0415 | 0.8758 ± 0.0459 | 0.9281 ± 0.0337 |
| >1,024 | 36 | 0.8698 ± 0.0119 | 0.8660 ± 0.0438 | 0.8913 ± 0.0421 |

The window mean was about +0.77 Macro-F1 points overall and +2.15 points in the >1,024-token subset. This was an exploratory test-set result, not a final claim; the test set was subsequently not used for selecting a method.

## Experiment B: train-only validation comparison

To check whether the test-set trend repeated without training/validation leakage:

- Stratified 80/20 split of the original PolitiFact training set: 288 train / 72 validation, 36 examples per class in validation.
- Fixed split seed: 1202. Split indices are in `results/politifact_longdoc_validation_split.json`.
- Trained the unmodified SheepDog architecture/training objectives for five epochs at batch size 4, for model seeds 0, 1, and 2.
- Preserved the original loader behavior for the second reframing's attention mask for baseline fidelity.
- On each resulting model, evaluated first-window, last-window, and the same stride-384 window-mean inference on the same validation articles.
- The official test set was not used in this experiment.

| Validation group | n | First window Macro-F1 | Last window Macro-F1 | Window-mean Macro-F1 |
|---|---:|---:|---:|---:|
| All | 72 | 0.9211 ± 0.0163 | 0.9118 ± 0.0082 | 0.9117 ± 0.0216 |
| ≤512 | 35 | 0.8732 ± 0.0156 | 0.8732 ± 0.0156 | 0.8732 ± 0.0156 |
| >512 | 37 | 0.9621 ± 0.0170 | 0.9430 ± 0.0008 | 0.9422 ± 0.0296 |
| >1,024 | 16 | 0.8992 ± 0.0932 | 0.9605 ± 0.0684 | 0.8774 ± 0.1062 |

The larger-than-1,024 group is small (16 articles), and its seed-to-seed variance is high. Do not interpret the last-window score there as a stable improvement.

## Conclusion

The validation result **did not reproduce** the modest window-mean gain seen on the test set. On the full validation set, first-window Macro-F1 was 0.9211 and window-mean Macro-F1 was 0.9117; for articles over 512 tokens, the corresponding scores were 0.9621 and 0.9422.

Therefore:

- The tested mechanism—**unweighted averaging of predictions from multiple article windows—has no stable benefit in the current evidence.**
- Do not claim this as a working innovation, and do not train a learned chunk aggregator yet based only on these results.
- This does **not** prove that truncation is harmless or that all long-document methods are ineffective. The model was trained with article-level labels, then applied to individual windows at inference; window predictions may not be reliable instance-level signals.
- The test/validation discrepancy, small validation size, and lack of event/source IDs mean more evaluation is needed before making a broader claim.

## Reproduction commands

Run from the `dev1202` checkout in the SheepDog conda environment. The data and baseline checkpoints used in this workspace were available in a sibling checkout at `../SheepDog`; they are not included in this record commit.

```bash
/root/miniconda3/envs/sheepdog/bin/python tools/long_document_window_eval.py \
  --data ../SheepDog/data/news_articles/politifact_test.pkl \
  --checkpoint-dir ../SheepDog/checkpoints \
  --iterations 10 --batch-size 8 \
  --output results/politifact_long_document_window_eval.txt

/root/miniconda3/envs/sheepdog/bin/python tools/validate_longdoc_signal.py \
  --data-root ../SheepDog/data \
  --split-seed 1202 --val-fraction 0.20 \
  --seeds 0,1,2 --epochs 5 --batch-size 4 --eval-batch-size 8
```

## Recommended next step

Before adding any long-document module, repeat the train-only validation with several stratified splits (or cross-validation), keeping all model selection inside the training data. If window averaging continues to lose, close this specific direction. If a signal appears consistently, test a validation-selected chunk strategy and only then run a final evaluation on a separate untouched test set. Recovering reliable event/source IDs is also necessary for group-disjoint evaluation; current source-match metadata did not provide them.

## Artifacts

- `tools/long_document_window_eval.py` — inference-only evaluation with existing checkpoints.
- `results/politifact_long_document_window_eval.txt` — Experiment A output.
- `tools/validate_longdoc_signal.py` — baseline training on a stratified train-only split plus validation window comparison.
- `results/politifact_longdoc_validation_split.json` — exact train/validation row indices.
- `results/politifact_longdoc_validation.txt` — Experiment B output.
