# Transaction-level fraud scoring with pragmatiq

Plan for scoring every transaction for fraud with the pragma model, using only what is known at the
moment the transaction happens.

---

## 1. Flow

```
1. RAW TABLES
   txn_event, fraud_case, fraud_case_snapshot, profile, app events …
        │
        ▼
2. INTAKE (fix leaks)
   • drop is_fraud_flagged, decision, posting_status, decline_category, is_customer_caused
   • keep event_key (txn_event_id) to attach labels (not fed to the model)
        │
        ▼
3. LABELS  (labels/txn_fraud.parquet)
   alert outcome → per transaction:
   CONFIRMED_FRAUD = 1 (655) │ false positive / not fraud = 0 (hard) │ normal txns = 0 (sampled)
        │
        ▼
4. TOKENIZE  (same tokenizer as today)
        │
        ▼
5. PRAGMA MODEL
   EventEncoder   → z_e for each transaction        (unchanged)
   ProfileEncoder → z_a for the customer            (unchanged)
   HistoryEncoder → CAUSAL mode: z_h(i) sees only the profile + events up to i  ◄── NEW
        │
        ▼
6. NEW HEAD:  [ z_e(i), z_h(i), z_a ] → fraud probability for transaction i  ◄── NEW
        │
        ▼
7. TRAIN   a) continued pretraining, mixed causal / two-way steps (no labels)  ◄── NEW
           b) LoRA fine-tune on labelled transactions (weighted loss, rare positives)
        │
        ▼
8. EVALUATE   time split (train ≤ mid-2027, test later)
   PR-AUC, recall at alert budget (top 0.1%), compare against GBDT + velocity features
```

---

## 2. What is different from today's pragma model

| | Today (default prediction) | Transaction-level fraud |
|---|---|---|
| **What's predicted** | One score per **customer** | One score per **transaction** |
| **Output used** | `z_h[USR]`, the user embedding | Each event's own vector: `[z_e, z_h(event), z_a]` |
| **History encoder attention** | Two-way: every event sees all events, past and future | **One-way (causal)**: each event sees only the past |
| **History cut** | Once, at the cut date | Effectively at every transaction, all in one forward pass |
| **Head** | LR / GBDT / MLP on the frozen embedding | New `EventClassificationHead` inside the model, fine-tuned with LoRA |
| **Labels** | `(user_id, eval_ts, label)` | `(user_id, event_key, label)` |

### Why one-way (causal) attention matters

With two-way attention, a transaction's vector would include the fraud alert that arrives about
2 minutes later, so the model would "detect" fraud by peeking at the answer. One-way attention makes
the score use only what is known at that moment, like a real-time system.

### What stays the same

- All four parts of the model: token embedding, event encoder, profile encoder, history encoder.
- The tokenizer.
- The pretraining objective in two-way steps (masking, tied logits, label smoothing). Only the
  causal steps of continued pretraining use a different MLM context (see section 3).
- The default-prediction path, which keeps using two-way mode on the same weights.

The additions are a causal switch on the history encoder, a continued-pretraining stage with mixed
causal / two-way steps, an event-level head, and event-level labels.

---

## 3. Training: causal adaptation, then fine-tuning

The existing checkpoint was pretrained with the history encoder in two-way mode only. Switching on
the causal mask without adapting the model would give it an input pattern it never saw, and weaker
outputs. So training runs in two stages.

### Stage 1: continued pretraining with mixed modes (no labels)

Start from the existing checkpoint and continue the same self-supervised MLM pretraining, with one
change:

- Each step randomly runs the history encoder in **two-way** or **causal** mode (for example 50/50,
  set by a `history_causal_prob` setting).
- **Two-way steps:** unchanged. The MLM context is `[ẑ_e, z_h(event), z_h(USR)]`.
- **Causal steps:** the MLM context becomes `[ẑ_e, z_h_causal(event), z_a]`. In causal mode the
  `[USR]` slot sits at position 0 and sees only itself, so it carries no history; `z_a` (the
  profile state) takes its place.
- Masking (token / event / key), tied logits and label smoothing stay the same.

This teaches the same weights to work in both modes. The two-way mode, used for default prediction,
keeps working; the causal mode becomes usable for transaction scoring.

### Stage 2: fine-tune on the fraud labels

- Add the `EventClassificationHead`: `[z_e(i), z_h_causal(i), z_a]` → fraud probability.
- Train the head fully, and the backbone through LoRA adapters only.
- Weighted loss (or focal loss) because fraud is rare; false-positive alerts get a higher weight as
  hard negatives.
- Early stopping on validation PR-AUC.

**Pros**

- The backbone is adapted to causal mode, so this is expected to give the best quality.
- One forward pass scores every transaction of a customer, and the causal setup suits real-time
  scoring.
- Stage 1 needs no labels, so most of the adaptation does not depend on the small number of
  confirmed fraud cases (655).

**Cons**

- Needs a continued-pretraining run (GPU time) before fine-tuning.
- With only 655 positives, Stage 2 can overfit: keep the head small, use LoRA rather than full
  fine-tuning, and report confidence intervals.
- Stage 1 changes the shared weights. Re-check `default_12m` results on the new checkpoint, or keep
  the old checkpoint for default prediction.
