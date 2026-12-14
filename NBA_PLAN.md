# Next Best Action (NBA) on PRAGMA: Plan

## Summary

Next Best Action can be built on PRAGMA by adding new task heads. The encoders don't change.

PRAGMA already has the extension points this needs:

- The backbone returns a set of representations in `PragmaOutput` (`pragmatiq/pragmatiq/models/pragmatiq.py`).
- Task heads are added through a registry with `@register_head` (`pragmatiq/pragmatiq/models/heads.py`).
- The fine-tuner looks up its head by name through `config.head` (`pragmatiq/pragmatiq/training/finetuner.py`).

The first version only needs one new head class.

---

## 1. What the backbone already provides

```
PackedBatch ──► PragmaModel (frozen, or LoRA)
                 ├─ token_repr          ẑ_e      [T, d]   per token
                 ├─ event_repr          z_e      [E, d]   per event
                 ├─ history_event_repr  z_h      [E, d]   per event, in context of history
                 └─ user_repr           z_h[USR] [U, d]   ◄── the user's "current state"
```

`user_repr` summarises the user's profile and full event history. NBA asks one question: given this state, which action should we take next? That makes it a head on top of `user_repr`.

---

## 2. End-to-end flow

```
 User profile + event history
            │
            ▼
   ┌─────────────────────┐
   │  PRAGMA backbone    │  (unchanged: profile → event → history encoders)
   └─────────────────────┘
            │  user_repr  [U, d]
            ▼
   ┌─────────────────────┐
   │   NBA head (new)    │
   │  ┌───────────────┐  │
   │  │ Action head   │──┼──► P(action_k | user)          "what will they do / respond to"
   │  ├───────────────┤  │
   │  │ Value head    │──┼──► E[reward | user, action_k]  "how much is it worth" (optional)
   │  └───────────────┘  │
   └─────────────────────┘
            │
            ▼
   score_k = P(action_k) × value_k   (+ business rules / eligibility mask)
            │
            ▼
   argmax / top-K  ──►  Next Best Action
```

---

## 3. Implementation levels (simplest first)

### Level 1: NBA as multi-class classification

- **Labels:** the action each user took next (or responded to) after a cutoff time.
- **Model:** a head that maps `user_repr` to `K` action logits.
- **Training:** the existing `Finetuner` with `head="nba"`. It already calls `head(z)` and applies cross-entropy, so the trainer doesn't change.
- **Fastest start:** `head="classification"` with `n_classes=K` works today without any new code.

```python
@register_head("nba")
class NBAHead(nn.Module):
    def __init__(self, dim, n_classes, hidden=None, dropout=0.1):
        super().__init__()
        self.action = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, n_classes),
        )

    def forward(self, user_repr):  # [U, d] -> [U, K]
        return self.action(user_repr)
```

### Level 2: action embeddings (two-tower)

Use this when there are many actions or when new actions get added often.

```
score(user, action_k) = MLP(user_repr) · action_emb[k]
```

- The action catalogue becomes an `nn.Embedding`.
- Action vectors can be initialised from each action's text description with the Nemotron text encoder that's already in the repo. This helps with cold-start actions.

### Level 3: multi-task NBA (propensity × value)

- **Action head:** cross-entropy on which action was taken or responded to.
- **Value head:** regression or binary target on the outcome (conversion, revenue, retention).
- **Ranking:** `propensity × value`, after masking out ineligible actions.
- **Change needed:** a small update to the fine-tuner's loss block, around line 330 of `finetuner.py`.

**Optional extension:** the repo already has uplift utilities (`api.py`, `data/synthetic/labels.py`). For a causal NBA ("which action *changes* the outcome most"), an uplift-style head that predicts the outcome with and without each action is the natural next step.

---

## 4. Work breakdown

| Piece | Location | Change |
|---|---|---|
| NBA label table (`user_id, cutoff_ts, action_id, [reward]`) | data / labels | New data only |
| `NBAHead` | `pragmatiq/pragmatiq/models/heads.py` | New class, registered |
| Training | `Finetuner` with `head="nba"` | None for Level 1 |
| Multi-task loss | `finetuner.py` loss block (~line 330) | Small, Level 3 only |
| Serving | embed user → head → top-K | Reuses existing embedder |

---

## 5. Risks and guardrails

- **Leakage:** build the user's history only from events *before* the cutoff, and take the label from the first action *after* it. Reuse `cutoffs_from_labels` and the staleness handling in `pragmatiq/pragmatiq/training/probe.py`.
- **Class imbalance:** a few common actions can dominate training. Use class weights or sampling, and report top-K accuracy and per-action recall, not just overall accuracy.
- **Eligibility:** apply business rules (which actions are allowed for which user) as a mask at inference time. Don't try to make the model learn them.

---

## 6. Recommended next steps

1. Build the NBA label table with cutoff-based splits.
2. Run Level 1 with `head="classification"`, `n_classes=K` as a baseline.
3. Add the `NBAHead` class and compare it against the baseline.
4. Move to Level 2 or Level 3 based on the size of the action catalogue and whether outcome values are available.
