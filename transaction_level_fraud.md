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
7. TRAIN   LoRA fine-tune on labelled transactions (weighted loss, rare positives)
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
- The tokenizer and the pretraining objective.
- The default-prediction path, which keeps using two-way mode on the same weights.

The only additions are a causal switch on the history encoder, an event-level head, and
event-level labels.
