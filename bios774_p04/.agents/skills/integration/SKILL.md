---
name: integration
description: Only when the plan includes a LEARNED joint representation (train.py) — choose fusion method, encoder and baselines, size hyperparameters, and run training health checks.
---

# Is learned integration needed at all?
Most questions are answered faster and more transparently by the analysis
tools on preprocessed features: `classify.py` on A, B and A+B (weighted
concatenation) answers "does B add to A"; `cluster.py` + `concordance.py`
answer "which groups do both modalities support". Plan `train.py` only when
the objective needs a shared space (cross-modal retrieval, predicting one
modality from the other) or a cheap test showed complementary information
that early fusion does not capture. A learned embedding can then be passed
to `cluster.py --embedding` / `classify.py --embedding`.

Log the choice as a `method_selection` decision; training-side decisions as
`hyperparameters` and `training_check`.

# Part 1 — fusion method (from Project 3)


## When to apply
After preprocessing, before choosing hyperparameters. Log one `fusion`
decision (strategy + baselines) and one `model_selection` decision (method +
encoder) — or a single `fusion` decision if they are inseparable.

# The options (train.py --method)

| Method | What it does | Lecture idea | Gives per-modality embeddings in one space? | Uses labels? |
|---|---|---|---|---|
| `pca_concat` (1 input) | single-modality baseline: PCA of one modality | PCA | — | no |
| `pca_concat` (all inputs) | early fusion: z-score, weight modalities equally, concatenate, PCA | PCA / early fusion | no (joint only) | no |
| `identity` | use a pretrained encoder's features as they are | foundation model, zero-shot | yes, if the encoder was trained jointly (e.g. BiomedCLIP image + text) | no |
| `clip` | one encoder per modality; paired samples pulled together, other pairs in the batch pushed apart (symmetric InfoNCE) | contrastive / CLIP (L23–L24) | yes | no |
| `vicreg` | one encoder per modality; paired embeddings close + each dimension keeps variance + dimensions decorrelated; no negatives | non-contrastive SSL (L24) | yes | no |
| `supcon_clip` | `clip` + supervised contrastive term: same-label samples are also positives | SupCon (L23) | yes | **yes** |
| `simclr` | ONE modality, two augmented views of each sample | SSL (L24) | — | no |

Encoders (`--encoder`): `mlp` (default for inputs from PCA/LSI/TF-IDF),
`linear` (tiny n, or to test whether nonlinearity matters), `adapter`
(residual MLP starting at the identity: light fine-tuning of pretrained
features; requires input dim = `--dim`, e.g. 512 for BiomedCLIP).

# Decision rules

**1. Always build the baselines** (planning skill): each modality alone and
`pca_concat` of all inputs; `identity` of the pretrained features when they
exist. They cost seconds.

**2. Pick the primary method from the objective and the data:**

| Situation (evidence) | Primary | Why / alternative worth one comparison |
|---|---|---|
| Paired samples, objective includes retrieval or cross-modal prediction, no pretrained shared-space encoder | `clip` with `mlp` encoders | a shared space is required; contrastive alignment is the standard way to get it. Alternative: `vicreg` |
| Same, but small n_train (< ~2,000) or many near-duplicate pairs (duplicate texts, cells of one type that look alike) | `vicreg` | contrastive loss treats look-alike pairs as negatives (false negatives) and is batch-size hungry; VICReg has no negatives. Alternative: `clip` with a smaller batch |
| A pretrained encoder already maps both modalities into one space (`identity` works: retrieval well above chance on val) | `clip` with `--encoder adapter --select-by val_recall` on the pretrained features (= light fine-tuning) | starts exactly at the zero-shot model, and epoch 0 is kept unless an epoch beats it on val matching, so it can only end at or above the zero-shot model on val; cheap. Alternative: `mlp` projection heads on the same features (more capacity, more overfitting risk) |
| Objective is only integration/classification and modalities are unpaired or retrieval is irrelevant | `pca_concat` may already be enough — test `clip`/`vicreg` joint against it | a learned method is justified only if it beats early fusion |
| Objective explicitly allows labels for training | `supcon_clip` next to the label-free primary | report both; the label-free one answers "what do the modalities share?" |
| Only one modality has signal for the objective (e.g. single-modality baseline ≈ joint everywhere) | say so; keep the multimodal model only if it adds retrieval/prediction | |

**3. Embedding size** (`--dim`): ~ the number of meaningful directions —
16–64 for cell types (tens of classes), the pretrained dimension (512) for
an adapter. Bigger is not better for contrastive training at n ~10⁴.

**4. At most one alternative** to the primary in the first round; more only
as a logged iteration that a specific val result motivated.

# Pitfalls to check (and log if relevant)
- **False negatives** in contrastive training: many samples that genuinely
  match each other (same cell type; duplicate captions) are treated as
  negatives. Symptom: retrieval good within class, poor across. VICReg or a
  supervised term changes this — note the label policy.
- **Modality gap**: aligned embeddings can still sit in two separate clouds
  (`collapse.modality_gap_centroid_dist`); retrieval works anyway, but a joint
  embedding computed as their average then mixes two offsets — compare the
  joint vs per-modality probes.
- **Unequal modality strength**: if one modality alone matches the joint
  model, the second adds nothing for that task. That is a result.

# Part 2 — training and health checks (from Project 3)


## When to apply
After the fusion decision (log `hyperparameters`), and after every training
run (log `training_check`).

# Defaults and how to adjust them

| Knob | Starting value | Adjust when |
|---|---|---|
| `--batch-size` | 512 for `clip`/`supcon_clip` with n_train ≥ 5,000; 256 below; ≤ n_train/4 | contrastive losses get more negatives from bigger batches; VICReg is fine at 256 |
| `--lr` | 1e-3 (`mlp`, `linear`); 1e-4 (`adapter`: move gently away from a good pretrained start) | loss oscillates → halve; flat from epoch 1 → double once; adapter worse than its start already at epoch 1 → divide by 3–10 |
| `--select-by` | `val_recall` when the objective's primary task is retrieval / cross-modal matching, and always for `adapter`; `val_loss` otherwise | the kept epoch should be the best on what the objective measures; the batch loss can keep falling while matching gets worse |
| `--hidden` / `--layers` | 256 / 2 (`mlp`); 256 / – (`adapter`) | strong overfitting (below) → 128 or `--layers 1`; underfitting on train → 512 |
| `--dropout` | 0.1 | overfitting → 0.2–0.3 |
| `--weight-decay` | 1e-4 | overfitting → 1e-3 |
| `--dim` | Part 1, rule 3 | |
| `--temperature` | 0.07, learned | stuck → `--fixed-temperature` with 0.1 |
| `--epochs` / `--patience` | 300 / 20 (early stopping on val loss keeps the best epoch) | |
| `--max-minutes` | split the budget: primary ≈ 50%, alternative ≈ 25%, ≥ 25% kept for iterations | |

Precomputed inputs (PCA/LSI/pretrained features) make an epoch take
seconds at n ~ 10⁴, so budget is rarely the binding constraint — overfitting
is. Always run `--smoke` first for each new configuration.

Every learned run also scores **epoch 0**, the model before any update, and
keeps it if no later epoch beats it on `--select-by`. Compare
`summary.val_recall_at_1_initial` with `summary.val_recall_at_1_kept_model`
to see what training actually bought.

# Health checks — read `train_log.json`, `loss.png`, `run_config.json → summary`

| Check | Where | Healthy | Problem → action |
|---|---|---|---|
| Overfitting | train vs val loss curves; `best_epoch` | val loss flattens near train | val loss rises while train falls and `best_epoch` ≲ 10% of epochs run → more dropout/weight decay, smaller `--hidden`, fewer layers, or `vicreg` |
| Matching above chance | `val_recall_at_1` vs `val_recall_at_1_chance`; `summary.val_recall_at_1_kept_model` | many times chance | ≈ chance → inputs not paired correctly, lr wrong, or no shared signal; check the inputs' own baselines before tuning |
| Collapse | `val_embedding_sd_mean`; later `collapse.effective_rank`, `dead_dims` | sd stays well above 0; effective rank ≳ a few | sd → 0 or effective rank ≈ 1 → collapse: for `vicreg` raise the variance weight (not exposed: switch to `clip`), for `clip` check the temperature |
| Temperature | `temperature` column | settles between ~0.01 and ~0.2 | runs to the clamp (0.01) early with rising val loss → `--fixed-temperature` |
| Stop reason | `summary.stop_reason` | early stop or epochs | "time budget" → the model may be undertrained: say so or give it more minutes in an iteration |
| Starting point | epoch 0 in `train_log.json` (scored BEFORE any update) and `summary.kept_initial_model` | some epoch beats epoch 0 | `kept_initial_model: true` → no epoch improved on the start. For an `adapter` this means the pretrained model is already as good as this data can make it: that is a finding, report the zero-shot model. At most one iteration with a 3–10× smaller `--lr` is justified; if it is also kept at epoch 0, stop |

Log a `training_check` decision per model with the numbers you looked at
(best epoch, val loss, val R@1 vs chance, embedding sd) and what you did.

# When to iterate (training-side)
Only for a concrete symptom from the table above, or when val evaluation
shows a specific weakness (evaluation skill). Change one or two knobs at a
time, name the new folder after the change (`clip_mlp_d32_drop03`), and log
an `iteration` decision with the before/after val numbers.
