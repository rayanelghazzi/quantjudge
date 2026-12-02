# quantjudge: high-level plan

CSC2701H course project · Last updated: 2026-12-02

This is the plan we work from. Keep it short and current: when a decision changes, update the
"Decisions" section and anything it affects. Detailed implementation steps live in a separate
document (to be written).

## 1. What we are building

A chat model writes N answers to a prompt. A **reward model** (the judge), trained on human
preferences, scores each answer, and the user gets the top-scoring one. This is called best-of-N.

The judge runs N times per request, so it has to be cheap. We make it cheap by **quantizing** it
(storing its weights with fewer bits), and we wrap the whole thing in an **MLOps pipeline** that
retrains and redeploys the judge on its own when the incoming data changes.

The question we want to answer: if a smaller judge is slightly less accurate but cheaper to run,
is it still good enough to pick the best answer?

## 2. What we will show at the end

Due: early December 2026 (exact date to be confirmed).

1. **A live loop.** A new data batch arrives, drift is detected, the judge retrains, and the gate
   decides whether to deploy it. No one presses buttons.
2. **Three result tables.**
   - Judge accuracy per domain (general, STEM, code, multilingual), against simple baselines.
   - INT8 and INT4 accuracy and speed compared with FP16.
   - Best-of-N quality against latency and GPU cost for N = 1, 2, 4, 8.
3. **A public repo** with a clear README.

**Which judge the tables use.** The tables come from a judge trained offline on the full replay
pool, not from the small judges the live loop produces (section 5, "Two kinds of judge").

**Demo format.** Each cycle retrains, quantizes and evaluates, so a full replay of eight batches
takes hours. We first planned to show one cycle live; the talk is 10 minutes, so nothing runs
live: the demo is a recorded walkthrough of the real replay (dashboards, the gate's decisions,
the MLflow registry). One cycle took about 2 to 3 hours on one L4.

**Outcome (2026-12-02).** All of the above was delivered: the three tables are in
[reports/tables.md](reports/tables.md), and the live loop's record is in
[reports/replay.md](reports/replay.md). Over batches 2 to 8 the loop started four retrains on
its own; the gate rejected three it could not confirm and shipped one (version 2, INT4), which
scored 76.5% on the last batch. README.md summarizes the results; IMPLEMENTATION_PLAN.md
records how each phase went.

## 3. Scope

| In scope | Out of scope (only if the core is done early) |
| --- | --- |
| Reward model trained with LoRA on HelpSteer3 | Fine-tuning the chat model on the judge's picks (the proposal's stretch goal) |
| INT8 (W8A8) and INT4 (W4A16) versions, and the gate | TensorRT-LLM and vLLM on ROCm |
| Best-of-N service and its evaluation on a sample of prompts | Best-of-N evaluation on the full dataset |
| Drift replay, monitoring, automatic retrain and deploy | Canary rollout; dashboards beyond what the demo needs |

If the core falls behind, stretch work stops until it catches up. The live loop comes before the
best-of-N table. If in-scope work has to go, we cut in this order:

1. The embedding drift check (keep the domain and language mix, lengths and scores).
2. The learned domain classifier (fall back to language detection plus a simple code detector).
3. The margin experiment.
4. Best-of-N on fewer prompts and fewer values of N.
5. The separate pipeline VM (pause the replay and retrain on the serving VM instead).

## 4. The dataset and how we transform it

Everything downstream (training, the gate, drift batches, traffic replay, best-of-N) is built from
one dataset, so this section is the contract the rest of the system relies on.

### 4.1 What HelpSteer3 contains

[HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) (NVIDIA, CC-BY-4.0) has several
subsets. We use only **`preference`**. The others (`feedback`, `edit`, `edit_quality`,
`principle`) are for other kinds of training and are out of scope.

Each row of `preference` is one comparison:

| Field | Type | What it holds |
| --- | --- | --- |
| `context` | list of `{role, content}` messages | The conversation so far. It can have several turns, including earlier assistant replies, and always ends with a user message. |
| `response1`, `response2` | text | Two candidate replies to the last user message, written by different open models. |
| `overall_preference` | integer, −3 to +3 | The final human verdict. Negative means response 1 is better, positive means response 2 is better, 0 is a tie. The size is how strong the preference is. |
| `individual_preference` | list of `{score, reasoning, feedback1, feedback2}` | Each annotator's own score and written reasoning (several annotators per row). `overall_preference` is aggregated from these. |
| `domain` | text | `general`, `stem`, `code` or `multilingual`. |
| `language` | text | Depends on the domain (see below). |

Rows have no ID field, so we create one (a hash of the context and both responses).

**`language` means different things in different domains.** We checked this against the full
training split:

| Domain | Train rows | Share | What `language` holds |
| --- | --- | --- | --- |
| general | 17,707 | 46% | always `english` |
| code | 8,419 | 22% | the programming language: `python` (3,207), `javascript_html_css` (1,969), and 12 others |
| multilingual | 7,660 | 20% | the natural language: `chinese` (2,306), `korean`, `french`, `spanish` and 9 others, never English |
| stem | 4,673 | 12% | always `english` |

So "multilingual" means exactly "the conversation is not in English", and code rows carry a
programming language instead of a spoken one. Monitoring and drift batches both depend on this.

**Sizes and labels.** Train has 38,459 rows and validation 2,017. In train, about 2,160 rows
(6%) are ties. Among the rest, response 1 wins about as often as response 2 (roughly 18,100
each), so there is no strong position bias in the labels.

**What the data analysis found** (full report: [reports/eda.md](reports/eda.md)):

- **Many rows are copies.** 35% of train rows repeat another row exactly, annotations included.
  After removing copies and ties there are **24,232 unique pairs** in about 23,500
  conversations: 11,588 general, 5,531 code, 4,040 multilingual, 3,073 STEM.
- **The official split leaks.** 1,170 validation pairs appear verbatim in train. We therefore
  ignore HelpSteer3's split and build our own sets (4.3).
- **Ties are mostly multilingual:** 21% of multilingual rows are ties, about 2% elsewhere.
- **Every tie is a disagreement, and every non-tie is unanimous on direction.** Annotators
  only differ on how strong the preference is. There is nothing to gain from dropping
  "low-agreement" pairs.
- **"Pick the longer answer" is right 59% of the time** (65% on code), the baseline to beat.

### 4.2 From a row to a training pair

The judge does not learn from rows directly. Each row goes through these steps:

1. **Drop ties and copies.** A score of 0 has no winner, so it gives the judge nothing to
   learn. Exact copies are kept once. This leaves 24,232 pairs.
2. **The sign picks the winner.** The better response becomes `chosen`, the other `rejected`.
3. **The conversation becomes the prompt.** `context` is kept as a list of messages; `chosen`
   and `rejected` are stored as the answer texts. Training and serving both turn a
   (conversation, answer) into judge input with the one shared formatting function.
4. **The size becomes an optional margin.** `|overall_preference|` (1 to 3) is stored as
   `margin`. We train without it first and try it as one experiment.
5. **Add metadata** used for evaluation, batching and monitoring, never as a model input:
   `id`, `domain`, `language`, `language_kind` (natural or programming), number of turns, token
   lengths of the prompt and both responses, and annotator agreement (the share of annotators
   whose score has the same sign as the overall verdict).
6. **Apply length limits.** Pairs whose longer judge input exceeds **3,072 tokens** are
   dropped. The EDA chose that length as the smallest that keeps at least 90% of every domain;
   it removes 4% of general and STEM, 7% of multilingual and 8% of code
   ([reports/split.json](reports/split.json)).

**Example.** A made-up row, short enough to show in full.

*Before*, one row of HelpSteer3 `preference`:

```json
{
  "domain": "code",
  "language": "python",
  "context": [
    {"role": "user", "content": "How do I reverse a list in Python without changing the original?"}
  ],
  "response1": "Use slicing: rev = items[::-1]. It returns a new list and leaves items unchanged.",
  "response2": "Call items.reverse(). This reverses the list.",
  "overall_preference": -2,
  "individual_preference": [
    {"score": -2, "reasoning": "@Response 1 is better because ...", "feedback1": "...", "feedback2": "..."},
    {"score": -3, "reasoning": "...", "feedback1": "...", "feedback2": "..."},
    {"score": -1, "reasoning": "...", "feedback1": "...", "feedback2": "..."}
  ]
}
```

*After*, one training pair. The score is −2, so response 1 wins: it becomes `chosen`, and
response 2 becomes `rejected`. The written reasoning and feedback are not kept.

```json
{
  "id": "a3f9c2...",
  "conv_id": "7b1e04...",
  "prompt":   [{"role": "user", "content": "How do I reverse a list in Python without changing the original?"}],
  "chosen":   "Use slicing: rev = items[::-1]. It returns a new list and leaves items unchanged.",
  "rejected": "Call items.reverse(). This reverses the list.",
  "chosen_position": 1,
  "margin": 2,
  "domain": "code",
  "language": "python",
  "language_kind": "programming",
  "n_turns": 1,
  "prompt_tokens": 27, "chosen_len": 52, "rejected_len": 39,
  "agreement": 1.0
}
```

| Field after | Comes from |
| --- | --- |
| `id` | Hash of `context`, `response1` and `response2` |
| `conv_id` | Hash of `context` only; keeps a conversation's pairs together in one set |
| `prompt` | `context`, unchanged |
| `chosen`, `rejected` | `response1` and `response2`, ordered by the sign of `overall_preference` |
| `chosen_position` | Which response won (1 or 2); the "first answer wins" baseline needs it |
| `margin` | Size of `overall_preference` |
| `domain`, `language` | Copied |
| `language_kind` | `programming` for code rows, `natural` otherwise |
| `n_turns` | Number of user messages |
| `prompt_tokens`, `chosen_len`, `rejected_len` | Tokens in the prompt alone, and in the full judge input for each answer |
| `agreement` | Share of `individual_preference` scores with the same sign as the overall score (here all three are negative, so 1.0) |

*What the judge actually reads.* The judge never sees JSON. For each pair it reads two texts,
the conversation followed by one of the answers, written out with Qwen3's chat template (the
empty thinking block is part of that template):

```
<|im_start|>user
How do I reverse a list in Python without changing the original?<|im_end|>
<|im_start|>assistant
<think>

</think>

Use slicing: rev = items[::-1]. It returns a new list and leaves items unchanged.<|im_end|>
```

It outputs one number for each text, for example 2.1 for the chosen text and −0.4 for the
rejected one. Training pushes the chosen number above the rejected one. At serving time the judge
reads the same kind of text for each of the N candidates, and the highest number wins. Only
`prompt`, `chosen` and `rejected` reach the model; the other fields are for evaluation, batching
and monitoring.

**Why we keep pairs instead of splitting each row into two scored responses.** HelpSteer3's
score is *relative*: −2 says "response 1 is clearly better than response 2", not "response 1 is
good". Splitting a row into two rows with their own scores would invent an absolute quality that
the data does not contain: two weak answers where one is slightly less weak would get the same
targets as two excellent answers.

The pair lives in the data, not in the model. The judge still reads one response at a time and
outputs one number. For each pair it runs twice with the same weights, once on the chosen text and
once on the rejected text, and the loss only looks at the difference, `−log σ(r_chosen −
r_rejected)`. The absolute level of the scores is never trained, so only comparisons between
answers to the same prompt are meaningful. That is exactly what best-of-N needs: score each of the
N candidates on its own and pick the highest.

The same formatting code is used at serving time, when the judge scores a live candidate. If
training and serving format conversations differently, the judge silently gets worse.

### 4.3 How the data is split

| Set | Built from | Used for | Ever trained on? |
| --- | --- | --- | --- |
All sets are built from the 24,232 unique pairs after the length cut, ignoring HelpSteer3's
own split (it leaks, 4.1), and always from whole conversations.

| Set | Size | Used for | Ever trained on? |
| --- | --- | --- | --- |
| **Fixed evaluation set** | 2,000 pairs, 500 per domain | The gate. The same set for every model version, so gate decisions stay comparable. | Never |
| **Final test set** | 2,000 pairs, 500 per domain | Result tables 1 and 2. Never seen by training or by the gate. | Never |
| **Replay pool** | The other 18,844 pairs | Cut into drift batches (4.4). Every loop judge is trained only on batches it has "received". The offline judge trains on all of it. | Yes |
| **Best-of-N prompts** | 500 conversations from the fixed evaluation set, 125 per domain, prompts of at most 2,048 tokens | Table 3. Only the conversation is used; the chat model writes its own candidates. | Never |

Both evaluation sets are balanced across domains, so every domain gets 500 pairs and
per-domain numbers are equally precise (about ±4 points at 95% confidence).

**Why a separate final test set.** The gate picks models on the fixed evaluation set again and
again. Reporting final numbers on that same set would flatter them, so the tables use pairs the
gate never saw.

**Held-out slices inside each batch.** Each batch has two slices that are never trained on:

- A **gate slice** of 500 pairs (1,000 for batch 1). The gate uses the newest batch's slice to
  check that a retrain improved on the new data (section 5, "The gate"). The slices of the
  batches a judge trained on also give its **reference accuracy** (section 6).
- A small slice for early stopping, so the fixed evaluation set is never used to make training
  choices.

**No conversation in two sets.** If the same conversation appears in several rows, all of those
rows go to the same set and the same batch. Otherwise a judge could be tested on a conversation
it trained on.

We report every number with a confidence interval.

### 4.4 Drift batches

The replay pool is cut into eight batches, sampled without replacement with a fixed seed. Batch 1
is larger (4,000 pairs) because it has to train the first judge from nothing. Batches 2 to 8 have
1,800 pairs each and move the mix toward domains the first judge has barely seen:

| Batch | Pairs | general | stem | code | multilingual | Held out (gate + early stop) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 4,000 | 90% | 10% | 0% | 0% | 1,000 + 200 |
| 2 | 1,800 | 70% | 15% | 15% | 0% | 500 + 200 |
| 3 | 1,800 | 60% | 15% | 20% | 5% | 500 + 200 |
| 4 | 1,800 | 50% | 10% | 25% | 15% | 500 + 200 |
| 5 | 1,800 | 40% | 10% | 30% | 20% | 500 + 200 |
| 6 | 1,800 | 30% | 10% | 30% | 30% | 500 + 200 |
| 7 | 1,800 | 25% | 10% | 30% | 35% | 500 + 200 |
| 8 | 1,800 | 20% | 10% | 30% | 40% | 500 + 200 |

This uses 16,600 of the 18,844 pairs in the pool. STEM and multilingual are the binding limits:
only about 90 STEM and 130 multilingual pairs are left unused
([reports/batches.json](reports/batches.json)). Each batch therefore trains on 2,800 (batch 1)
or 1,100 (later batches) new pairs.

**Checking that the drift is real.** The loop was first built on the assumption that a judge
trained on general and STEM is clearly worse on code and multilingual. Stage 1 tested it, and it
does not hold: a judge trained on batch 1 scored 72% on code and 78% on multilingual, against 69%
on general and 66% on STEM, and its accuracy rose rather than fell as the batches drifted (71% on
batch 2, 73% on batch 8; [phase 3 results](IMPLEMENTATION_PLAN.md#3a-status)). Code and
multilingual pairs are easier to call in this data, and the base model already knows code and
many languages. So drift does not cause an accuracy drop to react to, and the retrain trigger is
the drift itself (section 6).

Each batch is stored as two parts, to match how data arrives in production (section 6):

- **Prompts** (`prompts.parquet`): one row per conversation, with its domain and language. The
  load generator replays these as user traffic.
- **Labels** (`labels.parquet`): the full pairs from 4.2, each marked `train`, `gate` or
  `early_stop`. These "arrive" after the batch's traffic has been served, and are what the
  accuracy check and retrains use.

### 4.5 EDA: what we checked, and what it decided

Full report: [reports/eda.md](reports/eda.md).

| Check | Finding | Decision |
| --- | --- | --- |
| Copies and the official split | 35% of train rows are copies; 1,170 validation pairs are in train | Deduplicate; build our own sets (4.3) |
| Ties and preference strength | 6% ties overall, 21% in multilingual | Drop ties; margin stays an optional experiment |
| Response 1 vs response 2 | 49.9% vs 50.1% | No swapping needed (the judge scores answers independently) |
| Pairs per domain and language | STEM and multilingual are scarce | Drift batch sizes (4.4) |
| Lengths and turns | 3,072 tokens keeps at least 91% of every domain | Maximum input length 3,072 |
| Does the longer answer win? | 59% of the time (65% for code) | "Pick the longer answer" baseline in table 1 and the gate |
| Annotator disagreement | Every disagreement is a tie; all non-ties agree on direction | No low-agreement filtering |
| Conversations with several pairs | 686 conversations | Sets and batches use whole conversations |

### 4.6 Versioning

Every stage is a DVC stage with its output tracked, so any model can be traced back to the exact
data it saw:

```
raw snapshot of HelpSteer3 (pinned Hugging Face revision)
  └─> processed pairs + metadata (4.2)
        ├─> fixed evaluation set, final test set, best-of-N prompts (4.3)
        └─> drift batches 1..8, each as prompts + labels (4.4)
```

Each MLflow training run records the DVC version of the batches it was trained on.

## 5. How the system works

```
new data batch ──> drift report + accuracy check ──> accuracy OK? ──yes──> keep serving
   (DVC)            (current judge, Evidently)            │
                                                          no
                                                          ▼
        train judge ──> gate part 1 ──pass──> quantize ──> gate part 2 ──> deploy
      (LoRA, MLflow)   new FP16 vs           (INT8, INT4)  cheapest version
                       deployed judge                      close to new FP16
                            │
                           fail ──> current judge keeps serving
```

| Stage | What happens | Tools |
| --- | --- | --- |
| Data | Raw rows become training pairs and drift batches (section 4). | DVC, stored in a Google Cloud Storage bucket |
| Train | The judge learns one score per answer with a pairwise loss, so the chosen answer scores above the rejected one. | PyTorch, Transformers, PEFT (LoRA), TRL, MLflow |
| Quantize | Produce INT8 and INT4 versions of the trained judge. | llm-compressor |
| Gate | Part 1: the new FP16 judge must beat the deployed one. Part 2: ship the cheapest version that stays close to the new FP16. See "The gate" below. | Our own evaluation code |
| Deploy | The judge runs in its own vLLM process. A deploy starts a second process with the new judge, checks it answers, points the API at it, and stops the old one. The previous version stays in the MLflow model registry, so rolling back is one command. | vLLM, MLflow model registry |
| Serve | The chat model generates N candidates in one batched request; the judge scores them; the API returns the winner. | vLLM, FastAPI |
| Monitor | System health (latency, throughput) and data drift (domain and language mix, reward-score distribution). | Prometheus, Grafana, Evidently |
| Automate | Tests, container builds, and the pipeline trigger. | GitHub Actions, Docker |

**Where things run**

- Experiments, offline benchmarks and the offline judge: UofT Teaching Labs GPUs (RTX A4000,
  2080 Ti) through Slurm.
- The serving API: a GCP VM with one L4 GPU, holding the chat model and the judge. It only serves.
- The automated pipeline (retrain, quantize, gate): a second, short-lived GCP VM with one L4. The
  trigger starts it and it shuts down when the run ends. Training does not fit next to two model
  servers on one GPU, and it would distort the latency numbers we monitor.

### Two kinds of judge

| | Offline judge | Loop judges |
| --- | --- | --- |
| **Trained on** | The full replay pool, once | Batch 1, then the batches received so far, one retrain at a time |
| **Where** | Teaching Labs | The pipeline VM on GCP |
| **Used for** | Result tables 1, 2 and 3 | The live loop and the demo |

The loop judges train on a few thousand pairs at a time, so they are weaker than the best judge
we can build. They show that the pipeline works; the offline judge shows how good the judge and
its quantized versions can be.

### Best-of-N evaluation

For each of the 500 prompts, the chat model writes 8 candidates, and the reference judge scores
every candidate once. Quality for a given N is the average reference score of the answer that
gets picked from the first N candidates. Table 3 compares three ways of picking:

- **Random pick:** the baseline, equal to N = 1.
- **Our judge's pick:** the result we care about.
- **The reference judge's own pick:** the most any judge could gain, an upper bound.

We report our judge's gain over the random pick, and what share of the upper bound it captures,
next to latency and GPU cost for each N.

The reference judge is itself a model, so "quality" here means "what a much larger judge
prefers", not a human verdict. We say so next to the table.

**Models**

- Judge base model: Qwen3-1.7B, fine-tuned with LoRA. Fallback: Qwen3-0.6B.
- Chat model: Qwen2.5-1.5B-Instruct.
- Reference judge, for evaluation only: Skywork-Reward-V2-Llama-3.1-8B. It scores our generated
  answers so we can measure best-of-N quality. Scores are computed once and cached.

### The gate

The gate answers two questions, in order. If either answer is no, nothing ships and the deployed
judge keeps serving.

**Part 1: is the new judge actually better than the one we have?** The new FP16 judge and the
deployed judge are scored on the same pairs:

- **Newest data.** On the 500-pair gate slice of the newest batch (section 4.3), the new judge
  must be better than the deployed one. This new data is the reason we retrained, so a retrain
  that does not improve on it is not worth shipping.
- **Everything else.** On the fixed evaluation set, the new judge must not be more than half a
  point worse overall, and
  no domain may drop by more than 2 points. This catches a retrain that fixes code but forgets
  STEM.
- **Floor.** On the fixed evaluation set it must beat the simple baselines ("pick the longer
  answer", "always pick response 1"), and its scores must be finite and not all the same. This
  catches a broken training run even when there is no deployed judge to compare with, as for the
  very first judge.

"Better" and "not worse" are decided with a **paired test**, not by comparing two accuracy
numbers. With about 2,000 evaluation pairs, each accuracy number is only accurate to about
±2 points, so comparing them directly would let noise decide. Both judges score the same pairs,
so only the pairs where they disagree matter, and a paired bootstrap of the accuracy difference
gives a much tighter answer. Concretely:

- "Better" on the gate slice: the paired test shows a gain at 90% confidence. With 500 pairs
  this can confirm a gain of about 3 points or more.
- "Not worse" overall: fails only if the drop is over 0.5 points and the paired test confirms
  it. With 2,000 shared pairs the test can confirm losses far too small to matter, so a
  confirmed 0.2-point loss alone must not block a retrain that fixed the newest data.
- "No domain drops more than 2 points": a domain fails only if its measured drop is over
  2 points and the paired test confirms the drop is not noise. For STEM, 2 points is only five
  pairs, so the raw number alone cannot decide.

**Part 2: which version ships?** The new FP16 judge is quantized, and the versions are checked
cheapest first: INT4, then INT8. A version passes if its accuracy loss against the new FP16 is at
most 1 point overall, no domain drops more than 2 points, and it is not slower. Losses are
measured the same paired way as in part 1. The first one that passes ships; if neither passes,
FP16 ships, which is safe because it already passed part 1. Whichever version ships must also
pass part 1's comparison with the deployed judge, so a small quantization loss cannot undo a
small improvement. (Quantization details, including how latency is timed, are to be discussed
separately.)

**After deploy.** There is no canary. When the next batch's labels arrive, both the new judge and
the previous one score it. We roll back, with one command, if the paired test shows the new judge
is worse on that batch, or if its error rate or latency is clearly worse than the previous
judge's.

## 6. Monitoring and when to retrain

The judge is trained on batch 1, which is mostly general and STEM. Later batches shift toward code
and multilingual (section 4.4), so the judge serves traffic unlike its training data.

There are two ways to notice this:

- **Drift score.** Compare the new traffic with the training data without any labels: the mix of
  domains and languages, prompt lengths, and the distribution of the judge's own scores. It is
  available immediately, but it measures change, not harm.
- **Accuracy.** Score the new batch with the current judge and compare its picks with the human
  labels. This measures exactly what we care about, but it needs labels, which in real
  deployments arrive late or never. In our replay every batch comes with labels.

The plan was for accuracy to decide and drift to warn. Stage 1 showed that this cannot work here:
the drift does not lower accuracy (section 4.4), so an accuracy trigger would never fire. So:

- **Drift triggers the retrain.** Retrain when the domain mix of the new traffic has moved at
  least **0.30** from the serving judge's training mix. The measure is the total variation
  distance between the two mixes: the share of traffic that would have to change domain to make
  them equal (0 = same mix, 1 = nothing in common). With our batch schedule this retrains three
  times, after batches 3, 5 and 7.
- **The gate decides whether the retrain ships** (section 5). A retrained judge is deployed only
  if it is provably better on the new data and no worse elsewhere. So the trigger can afford to
  be generous: a retrain that does not help is simply not deployed.
- **Accuracy is reported, and is a safety net.** Every batch's accuracy, overall and per domain,
  is logged and shown in Grafana. If it ever falls more than 3 points below the deployed judge's
  **reference accuracy**, a retrain starts even without a large mix shift.

This is also how a real system would work: the label-free signal decides when to act, and the
labelled evaluation in the gate decides whether the result is good enough.

**Training mix** and **reference accuracy** both describe the data a judge was trained on: the
latest batches in full plus a sample of older ones (see "What a retrain trains on" below). The
drift reference is replayed traffic from the held-out prompts of those batches, weighted the same
way. Reference accuracy is the judge's accuracy on their gate slices (section 4.3): data it never
trained on, but with the same mix as its training data.

### What we monitor

We monitor two different things. In our simulation both come from the same replayed batch (its
prompts part and its labels part, section 4.4), but they arrive at different times and answer
different questions.

| | Production traffic | Labelled data |
| --- | --- | --- |
| **What it is** | Prompts sent to the best-of-N API. A load generator replays each batch's prompts as if they were real users. | The same batch's human preference labels, which "arrive" after its traffic has been served. Versioned with DVC. |
| **When it is available** | Immediately, on every request. | Later, once per batch. |
| **Needs labels?** | No | Yes |
| **What we measure** | System health and drift score (below). | Accuracy of the current judge against the human labels. |
| **What it answers** | Is the service healthy? Is the traffic different from what the judge was trained on? | Did the judge get worse? Is a new judge better? |
| **What it decides** | Rollback to the previous judge (health). Whether to retrain (domain-mix shift). | Whether a retrained judge ships (the gate). Retrain as a safety net if accuracy drops. |

This mirrors a real system, where user traffic is visible right away and human labels come in
much later, if at all.

**Production traffic: system health.** Tracked per judge version: request latency, judge scoring
latency, throughput, GPU memory and error rate. Exported to Prometheus, shown in Grafana.

**Production traffic: drift score.** Real prompts do not come tagged with a domain or language,
so the API labels each one itself, on CPU, in a few milliseconds:

- **Language:** an off-the-shelf language detector (fastText `lid.176`) on the last user message.
  Since multilingual means exactly "not English" (section 4.1), this also identifies that domain.
- **Domain (general, STEM, code):** a small classifier trained on HelpSteer3's own domain labels.
  Each prompt becomes an embedding from a small multilingual model (`multilingual-e5-small`), and
  a logistic regression predicts the domain. Its accuracy is measured on the validation split.

For each batch, Evidently compares the live traffic with a reference built from the training
data and turns the difference into a drift score. It compares:

- the predicted domain and language mix,
- prompt lengths,
- the prompt embeddings themselves, which catches shifts the four domain labels cannot describe,
- the distribution of the judge's scores, including the gap between the best and second-best
  candidate.

The reference uses the classifier's *predictions* on the training data, not the true labels.
Any bias in the classifier then appears on both sides and cancels out, so only a real change in
traffic moves the drift score. The reference is rebuilt after every deploy, from the data the new
judge was trained on, so drift is always measured against the judge that is serving. The prompts
part of each batch still carries the true domain and language, but only to check the classifier,
never as a monitoring input.

**The retrain trigger.** Of the drift report's measures, the predicted domain mix is the one that
decides: when it has moved 0.30 or more from the training mix, a retrain starts. The other
measures (prompt lengths, embeddings, scores) are shown in Grafana but do not trigger, because
with a thousand prompts per batch their statistical tests flag even tiny shifts.

**Labelled data: accuracy check.** The current judge scores each pair in the new batch, and we
count how often it agrees with the human label, overall and per domain. This is reported for
every batch; if accuracy falls more than 3 points below the deployed judge's reference accuracy,
a retrain starts as a safety net.

### What a retrain trains on

The latest few batches plus a random sample of older batches, capped in size so a retrain
finishes in roughly half an hour. Starting from the current judge rather than from scratch keeps
it fast. The sample of older data stops the judge from forgetting domains it already handled well.

## 7. Decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Judge base model | **Qwen3-1.7B**, LoRA. Qwen3-0.6B as a fallback if retrains are too slow. | Fits LoRA training on a 16 GB A4000. Trained on many languages, which matters for the multilingual domain. Large enough that INT8 and INT4 savings are visible. **Not yet verified:** that vLLM serves an INT8 or INT4 version of it as a scoring model, and does so fast. This is the first technical check in stage 1; if it fails we try Qwen2.5-1.5B. Skywork publishes reward models on the same base (Skywork-Reward-V2-Qwen3-1.7B), which gives a ready-made upper bound for table 1. |
| Cloud | **GCP**, two VMs with one NVIDIA L4 (24 GB) each: one that only serves, and a short-lived one for pipeline runs. | Cheapest common GCP GPU that holds the chat model, the judge and, offline, the 8B reference judge. Ampere-or-newer, so vLLM's INT8 and INT4 kernels apply. Training next to two model servers does not fit on one GPU and would distort latency. Both kept off outside tests and the demo. |
| Judges for the tables | An offline judge trained on the full replay pool; loop judges are only for the demo. | Loop judges train on a few thousand pairs and would understate what the judge can do. |
| Demo format | One cycle live, the full eight-batch run as a recording. | A full replay takes hours. |
| Data subset | `preference` only. | The other subsets are for other kinds of training. |
| Tracking and data storage | MLflow self-hosted on a small always-on GCP VM (`qj-mlflow`), with artifacts in a Cloud Storage bucket. DVC data in the same bucket. Replaces DagsHub. | DagsHub refused the sign-up. Self-hosting needs no extra account; the cost is that teammates need access to the GCP project to browse runs. |
| Retrain trigger | Drift decides: retrain when the predicted domain mix has moved 0.30 or more (total variation distance) from the deployed judge's training mix. Accuracy is reported, and retrains as a safety net if it drops more than 3 points. The gate decides whether a retrain ships. | Stage 1 showed drift does not lower accuracy here, so an accuracy trigger would never fire. 0.30 gives three retrains in the replay. See section 6. |
| Retrain data | Latest batches plus a sample of older data, capped, warm-started. | See section 6. |
| Gate rule | Part 1: the new FP16 judge must beat the deployed judge on the newest batch's 500-pair gate slice, not be more than 0.5 points worse on the fixed evaluation set (no domain down more than 2 points), and beat the simple baselines. Part 2: ship the cheapest version within 1 point of the new FP16 (2 points per domain) and not slower; it must also pass part 1. Every comparison is a paired test. | Checking against the deployed judge stops a worse retrain from shipping. Per-domain checks stop a model that is fine on average but broken on one domain. See section 5, "The gate". |
| Canary | None. The judge is swapped in one step; the previous version is kept for one-command rollback. | Simpler. The gate's comparison with the deployed judge does most of what a canary would. |
| Drift batches | Eight batches: 4,000 pairs for batch 1, 1,800 for the rest (schedule in 4.4). | Batch 1 must train a judge from nothing. STEM and multilingual pairs limit the rest. |
| Ties and margins | Drop ties. Train without a margin first; try the score size as a margin as one experiment. | Ties have no winner. The margin is a cheap experiment, not a default. |
| Low-agreement examples | No filtering. | In HelpSteer3 every annotator disagreement is a tie, so after dropping ties all pairs agree on direction (4.1). |
| Copies and the official split | Keep one copy of each pair; ignore HelpSteer3's train/validation split. | 35% of train rows are copies, and 1,170 validation pairs appear in train (4.1). |
| Maximum input length | 3,072 tokens. | Smallest length keeping at least 90% of every domain (4.2). |
| Evaluation data | A fixed evaluation set (2,000 pairs, 500 per domain) for the gate, and a separate final test set (2,000 pairs, 500 per domain) for tables 1 and 2, both carved from the deduplicated data by conversation. Neither is ever trained on. | Every model version is gated on the same data, and the reported numbers come from data the gate never selected on. |
| Best-of-N evaluation size | 500 validation prompts, balanced across domains, N up to 8. | 4,000 generated answers: small enough to score once with the 8B judge, large enough for per-domain numbers. |

**Still open:**

- The exact due date and any course checkpoints.
- The maximum input length and the final drift batch schedule (both set by the EDA).
- Quantization details, to be discussed separately:
  - How latency is timed fairly across FP16, INT8 and INT4.
  - Whether table 3 also varies the judge version. As planned it only varies N, so it does not
    yet answer section 1's question (is a cheaper, slightly worse judge still good enough?).

## 8. Progression

The work moves in three stages. Each one ends with a checkpoint that must work before the next
stage starts.

Every part of the system depends on a trained judge. So that nothing waits on it, the first stage
builds every part against a **placeholder judge** (any small off-the-shelf reward model) behind an
agreed interface, and the real judge is swapped in later.

### Stage 1: foundations

Two checks come first, because the rest of the plan depends on their answers:

- **Can vLLM serve a quantized judge?** Quantize an untrained Qwen3-1.7B scoring model to INT8
  and INT4 and serve it with vLLM. If it does not work or is not faster, switch base model
  before building anything on it.
- **Is the drift real?** Train a judge on batch 1 and measure accuracy per domain (section 4.4).
  If the drop on code and multilingual is too small, make the batch schedule harsher.

Then:

- Repo skeleton, shared interfaces (the pair format from section 4.2, how a judge is loaded and
  called), CI running tests.
- HelpSteer3 downloaded, versioned with DVC, and converted to training pairs, the fixed evaluation
  set and drift batches.
- EDA (section 4.5), which fixes the maximum input length and the batch schedule.
- First judge trained on batch 1 and logged to MLflow.
- Quantization and the gate working on the placeholder judge; first INT8 and INT4 speed numbers.
- vLLM serving the chat model; a first best-of-N endpoint with the placeholder judge.
- Both GCP VMs set up (GPU quota for two L4s requested on day one); Prometheus and Grafana
  running.

**Checkpoint:** each stage of the system runs on its own, by hand.

### Stage 2: connect the stages

- Real judge replaces the placeholder everywhere.
- Both parts of the gate working with real accuracy and latency numbers.
- Pipeline runs end to end from one trigger: train, gate, quantize, deploy.
- Deploy swaps the served judge; rollback to the previous version with one command.
- Domain and language classifiers in the API; Evidently reports on the traffic.
- Time for one full cycle measured, which fixes the demo format.
- Offline judge trained on the full replay pool; result tables 1 and 2 drafted from it.

**Checkpoint:** one command takes a data batch to a deployed judge.

### Stage 3: close the loop and measure

- Load generator replays each batch's prompts; a large enough shift in their domain mix triggers
  the pipeline automatically, and the batch's labels feed the accuracy check.
- Full replay of all eight batches run and recorded: batches arrive, drift is detected, retrain,
  gate, deploy. One cycle rehearsed for showing live.
- Best-of-N evaluation for N = 1, 2, 4, 8 with the offline judge (table 3).
- README, final tables, presentation, demo rehearsal.

**Checkpoint:** the demo runs without anyone touching it.

## 9. Main risks

| Risk | What we do about it |
| --- | --- |
| The drift does not hurt the judge enough to trigger a retrain, so the loop never runs | **Happened** (stage 1: accuracy rises with drift). The trigger is now the domain-mix shift, and the gate decides whether a retrain ships. New risk: retraining may not improve the new domains much, so retrains get rejected by the gate; that is still a valid demo of the gate, and the per-domain numbers show it. |
| vLLM cannot serve a quantized scoring model, or it is not faster | First check in stage 1. Fall back to Qwen2.5-1.5B; failing that, serve the judge outside vLLM and report memory savings instead of speed. |
| One full cycle is too slow to show | Measure it in stage 2; show one cycle live and the full run as a recording. |
| The judge is late and blocks other parts | Placeholder judge and agreed interfaces in stage 1. |
| Training and serving format conversations differently | One shared formatting function (section 4.2), with a test that checks both paths give the same input. |
| INT4 is not faster than FP16 for the judge. Scoring is one forward pass over the whole input, which is limited by compute, and W4A16 mainly saves memory. | Measure in stage 1. If INT4 fails the speed rule, the gate ships INT8, and that is a result worth reporting, not a failure. |
| "Always pick the longer answer" is nearly as good as the judge | Report it as a baseline in table 1 so the accuracy number is honest. |
| The length limit removes one domain much more than others (code conversations tend to be long) | Record what the cut removes per domain; raise the limit or truncate old turns instead of dropping. |
| Per-domain numbers are noisy (500 pairs per domain, about ±4 points) | Report confidence intervals; do not let the gate's per-domain rule fail on noise alone. |
| STEM and multilingual data run out | The batch schedule already uses almost all of them; a harsher drift schedule in phase 3 must shrink other domains' shares, not add STEM or multilingual pairs. |
| GCP GPU quota is zero on a new project, and we need two L4s | Request the quota at the very start; it can take days to approve. If only one is granted, pause the replay and retrain on the serving VM. |
| Cloud credits run out | Keep both VMs off outside tests and the demo; the pipeline VM shuts itself down after each run. |
| Retrains are too slow for a live demo | Cap retrain data, warm-start, and fall back to Qwen3-0.6B. |
| The gate passes or fails a model on noise | Paired test on the same pairs instead of comparing two accuracy numbers (section 5). |
| Not enough time for everything | Scope table in section 3; the live loop comes before the best-of-N table. |

## 10. Glossary

| Term | What it means here |
| --- | --- |
| Judge, reward model | An LLM with a scoring head: one conversation plus one answer in, one number out. |
| Best-of-N | The chat model writes N answers, the judge scores each, and the user gets the highest. |
| Chosen, rejected | The answer humans preferred, and the other one, in a training pair. |
| Margin | How strongly humans preferred the chosen answer (1 to 3). Optional in training. |
| Bradley–Terry loss | The pairwise loss `−log σ(r_chosen − r_rejected)`. Pushes the chosen score above the rejected one. |
| LoRA | Training small adapter matrices added to the model instead of all its weights. |
| TRL | Hugging Face library with a built-in reward model trainer. |
| FP16, INT8, INT4 | 16, 8 or 4 bits per weight. Fewer bits: smaller and often faster, but less precise. |
| W8A8, W4A16 | 8-bit weights and 8-bit activations; 4-bit weights and 16-bit activations. |
| GPTQ | A method for rounding weights to 4 bits while keeping accuracy. |
| llm-compressor | The tool that produces our INT8 and INT4 versions. |
| vLLM | Fast inference server. Generates the N candidates in one batch. |
| Prefix caching | Reusing the prompt's computation across all N candidates. |
| Replay pool | The 18,844 pairs left after the two evaluation sets, cut into eight drift batches. |
| Fixed evaluation set | 2,000 pairs (500 per domain). Never trained on; the gate compares every model version on it. |
| Final test set | 2,000 pairs (500 per domain). Never seen by training or the gate; used for tables 1 and 2. |
| Gate slice | 500 pairs held out of each batch (1,000 for batch 1). Used by the gate and for reference accuracy. |
| Offline judge, loop judge | The judge trained once on the full replay pool (for the tables), and the judges the live loop retrains batch by batch (for the demo). |
| Accuracy check | How often the deployed judge agrees with the human labels on a new batch. Reported every batch; retrains as a safety net if it drops more than 3 points. |
| Mix shift | How far the predicted domain mix of new traffic has moved from the judge's training mix (total variation distance, 0 to 1). Retrain at 0.30. |
| Reference accuracy | The deployed judge's accuracy on held-out data with the same mix as its training data. The accuracy check is compared with it. |
| Drift, drift score | A change in the incoming data compared with the training data, and a label-free number measuring it. |
| The gate | The checks a new judge must pass before it ships (section 5). |
| Paired test | Comparing two judges on the same pairs, using only the pairs where they disagree. |
| Load generator | A script that replays a batch's prompts to the API as simulated users. |
| Reference judge | A larger reward model (Skywork-Reward-V2-Llama-3.1-8B) used only to grade best-of-N. |
| DVC | Version control for data: every batch is a version we can go back to. |
| MLflow | Where training runs, metrics and model versions are logged. Self-hosted on a small always-on GCP VM. |
| Evidently | Library that compares data distributions and produces the drift score. |
