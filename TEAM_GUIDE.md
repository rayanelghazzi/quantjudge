# quantjudge: the team guide

**Reading time:** 15 to 20 minutes. Read it top to bottom once;
sections 9 and 10 are the ones to reread before the demo.

You don't need to read [PLAN.md](PLAN.md) or [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
first. Those documents hold the full design and every decision; this guide is the part you need
to explain the project.

## 1. The project in one minute

A chat model writes several answers to a question. A second, small model (the **judge**) scores
each one, and the user gets the best. This is **best-of-N**. It works, but the judge runs N times
per request, so it has to be cheap.

We made the judge cheap in two ways: it is small (1.7 billion parameters), and we **quantized**
it (stored its weights in 8 or 4 bits instead of 16). Around it we built an **MLOps loop**: it
watches the traffic, notices when the traffic no longer looks like what the judge was trained
on, retrains the judge, and deploys the new one only if it passes a quality gate. No one presses
buttons.

**The question we answer:** if a cheaper judge is slightly less accurate, is it still good enough
to pick the best answer? **Our answer:** yes. The 8-bit judge is as accurate as the 16-bit one
with 27% lower latency, and it keeps almost all of the best-of-N gain (section 5).
In the live replay the loop retrained four times on its own; the gate shipped one new judge (in
4-bit) and held back three it couldn't confirm (section 8).

## 2. Four ideas you need

**Reward model (the judge).** A language model with its text output replaced by a single number.
You give it a conversation plus one answer; it returns a score. Higher means "people would
prefer this answer". Scores only mean something compared with other answers to the same
question.

**Best-of-N.** Ask the chat model for N answers (we test N = 1, 2, 4, 8), score each with the
judge, return the highest. More candidates give the judge more to choose from, at the cost of
more compute.

**Quantization.** Storing weights with fewer bits. We compare three versions of the same judge:

| Version | What it stores | In one line |
| --- | --- | --- |
| FP16 | 16-bit weights | The original |
| INT8 (W8A8) | 8-bit weights and 8-bit activations | Uses the GPU's fast integer units, so it is faster |
| INT4 (W4A16) | 4-bit weights, 16-bit activations | Smallest, but still computes in 16 bits, so barely faster |

**MLOps loop.** Data drifts over time. The loop detects drift, retrains, tests the new model
against the old one, and deploys only a confirmed improvement, all automatically and with every
step logged.

## 3. The data

We use **HelpSteer3** (NVIDIA), subset `preference`. Each row is a conversation, two candidate
answers written by different models, and a human verdict from −3 (answer 1 is much better) to +3
(answer 2 is much better). Rows come from four **domains**: general, STEM, code and multilingual
(multilingual means "not in English").

Each row becomes a **training pair**: the conversation, the **chosen** answer (the winner) and the
**rejected** one. Ties (verdict 0) are dropped because they have no winner.

What the data analysis found, and what it changed:

| Finding | What we did |
| --- | --- |
| 35% of rows are exact copies | Kept one copy: 24,232 unique pairs |
| 1,170 of HelpSteer3's validation pairs are also in its training split | Ignored the official split and built our own |
| "Pick the longer answer" is right 58–59% of the time | It is the baseline the judge must beat |
| 3,072 tokens keeps at least 90% of every domain | Longer pairs are dropped |

The pairs are split, by whole conversation so nothing leaks:

| Set | Size | Used for |
| --- | --- | --- |
| Fixed evaluation set | 2,000 pairs (500 per domain) | The gate compares every judge on it |
| Final test set | 2,000 pairs (500 per domain) | Tables 1 and 2; never seen by training or the gate |
| Best-of-N prompts | 500 conversations | Table 3 |
| Replay pool | the remaining ~18,800 pairs | Cut into 8 **drift batches** |

**The drift batches** simulate traffic changing over time. Batch 1 is almost all general and is
used to train the first judge. Each later batch moves toward code and multilingual:

![Domain mix of the eight drift batches](reports/figures/batch_mix.png)

Each batch has two parts, like real production data. The **prompts** arrive first and are
replayed through the API as user traffic. The **labels** (the human verdicts) "arrive" after the
batch is served, and are used to check accuracy and to retrain.

## 4. The judge

- **Base model:** Qwen3-1.7B, fine-tuned with **LoRA** (only small adapter matrices are trained,
  not the whole model).
- **Training signal:** for each pair the judge scores both answers, and the loss pushes the
  chosen score above the rejected one (the Bradley–Terry loss, `−log σ(r_chosen − r_rejected)`).
  Only the difference is trained, which is all best-of-N needs.
- **One formatting function** turns a (conversation, answer) into the judge's input, for both
  training and serving. If those two ever differ, the judge silently gets worse; a test checks
  they match.
- **Quantization:** llm-compressor, an open-source quantization tool, produces the INT8 and
  INT4 versions from the trained FP16 judge.
- **Serving:** vLLM, which runs the judge as a scoring model and the chat model
  (Qwen2.5-1.5B-Instruct) as a generator.

There are **two kinds of judge**, and people mix them up:

| | Offline judge | Loop judges |
| --- | --- | --- |
| Trained on | The whole replay pool, once | The batches received so far, one retrain at a time |
| Used for | Tables 1, 2 and 3 | The live loop and the demo |
| How good | As good as we could make it | Weaker (fewer pairs); they show the pipeline works |

## 5. The results

Full tables with confidence intervals: [reports/tables.md](reports/tables.md).

**Table 1: is the judge any good?** Accuracy is how often the judge prefers the answer people
preferred, on the 2,000-pair final test set.

| Judge | Accuracy |
| --- | --- |
| **Our judge (FP16)** | **73.8%** |
| Skywork-Reward-V2-Qwen3-1.7B (same size, published) | 74.9% |
| Pick the longer answer | 58.2% |
| Random | 49.8% |

We are within about one point of a published reward model of the same size. Skywork may have
trained on HelpSteer3, so it is an upper reference, not a fair competitor.

**Table 2: what does quantization cost?**

| Version | Accuracy change vs FP16 | Size | Median time to score 8 answers |
| --- | --- | --- | --- |
| FP16 | — | 3.45 GB | 0.264 s |
| INT8 | +0.1 points | 2.04 GB | 0.194 s |
| INT4 | −0.9 points | 1.36 GB | 0.235 s |

INT8 is free: same accuracy, 27% lower latency. INT4 is the smallest but loses almost a point and is
barely faster. The gate makes this choice for every new judge (section 6); for the first loop
judge it chose INT8 (section 8).

**Table 3: does best-of-N with our judge help?** The chat model wrote 8 answers to each of 500
prompts. A much larger reward model (Skywork-Reward-V2-Llama-3.1-8B, the **reference judge**)
graded every answer. Quality is the reference score of the answer that gets picked.

![Best-of-N quality by N](reports/figures/bon.png)

- At N = 8, our pick scores **+0.14** above a random pick. The reference judge picking for itself
  gets +0.22, so we capture **64%** of the possible gain.
- INT8 and INT4 judges get **+0.13**: quantization costs almost nothing here.
- Cost: $0.157 per 1,000 requests at N = 1, $0.315 at N = 8, on one L4 GPU.

The honest caveat: "quality" means "what a bigger model prefers", not a human verdict.

## 6. How the system works

### The machines

```mermaid
flowchart TB
  subgraph serve["qj-serve: GPU VM (1x L4)"]
    direction LR
    Ctl["Controller<br/>(runs the loop)"] -->|replays traffic| API["Best-of-N API"]
    API --> Chat["Chat model (vLLM)"]
    API --> Judge["Judge (vLLM)"]
  end
  subgraph retrain["A retrain"]
    direction LR
    GH["GitHub Actions<br/>retrain workflow"] -->|"2. start cycle k"| Pipe["qj-pipeline: GPU VM (1x L4)<br/>train, gate, quantize"]
    Pipe -->|"3. register the new judge"| ML["qj-mlflow<br/>model registry"]
  end
  Ctl -->|"1. retrain batch k"| GH
  ML -->|"4. new champion? swap it in"| Ctl
```

Two terms you'll hear constantly:

- The **controller** is a program on the serving VM that runs the loop. For each batch it plays
  the batch's prompts to the API as if they were users (the **load generator**), checks for drift
  and accuracy, and decides whether to retrain.
- A **cycle** is one retrain job on the pipeline VM: train a new judge, run the gate, quantize,
  and register the result.

**MLflow** records every training run and holds the **model registry** (every judge version);
**DVC** versions the data, so every model traces back to the exact batches it saw. **Prometheus**
collects metrics and **Grafana** shows them as dashboards.

Not drawn: a Cloud Storage bucket holds the data, job results and model files for every
machine, and Prometheus and Grafana run on the serving VM.

Everything runs on Google Cloud. No VM accepts traffic from the internet; we reach Grafana,
MLflow and the API through SSH tunnels. GitHub reaches Google Cloud with short-lived
credentials (Workload Identity Federation), so no keys are stored anywhere.

### One request

```mermaid
sequenceDiagram
  participant U as User (load generator)
  participant A as API
  participant C as Chat model
  participant J as Judge
  U->>A: prompt, N = 4
  A->>C: generate 4 answers (one batched call)
  C-->>A: 4 answers
  A->>J: score each (conversation + answer)
  J-->>A: 4 scores
  A-->>U: highest-scoring answer
  Note over A,C: logs domain, language, length,<br/>scores and an embedding (for drift)
```

The API also labels each prompt with its language (fastText) and domain (a small classifier on
prompt embeddings, 86% accurate), because real traffic doesn't come labelled.

### The loop, batch by batch

```mermaid
flowchart TD
  T["Replay batch k's prompts<br/>(1,000 requests)"] --> D["Drift report<br/>(Evidently + domain-mix shift)"]
  D --> A["Accuracy check<br/>(judge vs batch k's labels)"]
  A --> Q{"Mix shift ≥ 0.30 or<br/>accuracy drop > 3 pts?"}
  Q -->|no| N["Next batch"]
  Q -->|yes| R["Trigger the retrain workflow"]
  R --> G{"Gate"}
  G -->|pass| S["Swap in the new judge,<br/>rebuild the drift reference"] --> N
  G -->|fail| K["Old judge keeps serving"] --> N
```

The **drift report** uses **Evidently**, an open-source library that compares two sets of
traffic feature by feature: predicted domain and language, prompt length, the judge's scores, and
prompt embeddings. It needs no labels.

**What triggers a retrain, and why.** We planned to retrain when accuracy dropped. Our
feasibility check showed that doesn't happen here: the first judge, trained on general and STEM,
was *better* on code and multilingual (those pairs are easier to call, and the base model already
knows code and many languages). An accuracy trigger would never fire. So:

- **Drift triggers the retrain:** when the predicted domain mix of the traffic has moved
  **0.30** or more from the mix the serving judge was trained on. The measure is total variation
  distance: the share of traffic that would have to change domain to make the two mixes equal.
- **Accuracy is a safety net:** each judge has a **reference accuracy**, its accuracy on pairs
  that look like its training data but were never trained on. If accuracy on a new batch falls
  more than 3 points below it, a retrain starts too.
- **The gate decides whether the retrain ships.** The trigger can be generous because a retrain
  that doesn't help is never deployed.

After each deploy, the **drift reference** (the traffic the judge is compared against) is
rebuilt from the data the new judge trained on, so drift is always measured against the judge
that is serving.

### The gate

```mermaid
flowchart TD
  New["New judge (FP16)"] --> P1{"Part 1: better than<br/>the deployed judge?"}
  P1 -->|"no"| Rej["Rejected: logged in MLflow,<br/>deployed judge keeps serving"]
  P1 -->|"yes"| Q["Quantize to INT8 and INT4"]
  Q --> P2["Part 2: ship the cheapest version<br/>within 1 point of the new FP16<br/>and not slower"]
  P2 --> Ship["Register in MLflow,<br/>move the champion alias"]
```

Part 1 has three checks. The new judge must:

1. be **confirmed better** on 500 pairs of the newest batch that were kept out of training
   (that new data is why we retrained),
2. be **no more than 0.5 points worse** on the fixed evaluation set, with no domain down more
   than 2 points (so it didn't forget something),
3. **beat the simple baselines** (catches a broken training run).

"Better" and "worse" use a **paired bootstrap test**: both judges score the same pairs, and only
the pairs where they disagree count. With 500 pairs, two accuracy numbers are each only accurate
to about ±4 points, so comparing them directly would let noise decide.

Part 2 tries INT4 first, then INT8, and ships the first that passes; FP16 ships if neither does.

### Deploying and rolling back

The registry (MLflow) holds every judge version, with two aliases: `champion` (the one to serve)
and `previous`. The controller checks the alias before each batch; when it has moved, it does a
**blue/green swap**: start the new judge in a second vLLM process, check it answers, point the API at it, wait for
in-flight requests on the old judge to finish, then stop the old one. We tested this under load:
500 requests, 0 failed. Rollback is one command: `qj model rollback`.

## 7. Things that went differently from the plan

These make good presentation material; real projects hit the same problems.

- **Drift didn't hurt accuracy** (section 6). We changed the trigger rather than making the data
  artificially harder, and said so.
- **One GPU, not two.** Google refused our GPU quota increase twice, so only one L4 can run at a
  time. During a retrain the workflow **stops the serving VM**, runs the cycle, then starts it
  again; the controller saves where it was and resumes. Over the replay that cost 11.4 hours of
  stopped serving for four retrains.
- **GPUs sold out.** L4s are often unavailable in a zone for hours. The pipeline VM can rebuild
  itself in any of about 30 zones (it holds only caches); the serving VM moves with a snapshot of
  its disk. During the replay the serving VM moved from London to Virginia to Seoul; US and
  European zones had no L4 for hours, while Seoul had one at once.
- **A swap lost requests.** Our first judge swap under load lost 8 of 500 requests: the old judge
  was stopped while requests were still using it. We added request draining; the rerun lost 0.
- **The credits ran out mid-replay.** The education credit ran out during the first retrain and
  Google stopped everything. Nothing was lost; we moved to another billing account and resumed.
  (A free-trial account gets no GPUs at all, so it had to be upgraded to a paid one.)
- **A restart replayed a batch.** Right after the serving VM boots, the judge's vLLM sometimes
  failed its startup memory check while the chat model was still loading, and the controller
  crashed after a retrain. Once, the restarted controller replayed batch 4 and asked for a second
  retrain. Two fixes: the controller never replays a batch its log shows as finished, and it
  retries starting the judge.

## 8. The live replay

The controller replayed batches 2 to 8 between 1 and 2 December, unattended. The full record is
[reports/replay.md](reports/replay.md), generated by `qj report replay` from the controller's
event log and the gate results.

| Batch | Judge | Mix shift | Accuracy (reference) | Decision |
| --- | --- | --- | --- | --- |
| 2 | v1 (INT8) | 0.18 | 70.6% (69.7%) | no retrain |
| 3 | v1 | 0.24 | 72.1% | no retrain |
| 4 | v1 | 0.36 | 71.2% | retrain: **rejected**, +1.6 points not confirmed (range −0.4 to +3.6) |
| 5 | v1 | 0.47 | 72.4% | retrain: **rejected**, −1.2 points |
| 6 | v1 | 0.54 | 72.1% | retrain: **rejected**, +0.6 points not confirmed |
| 7 | v1 | 0.61 | 71.6% | retrain: **shipped as v2, INT4**: +4.4 points (at least +2.4) |
| 8 | v2 (INT4) | 0.23 | 76.5% (73.5%) | no retrain |

![Replay: mix shift and accuracy per batch](reports/figures/replay.png)

The story in four sentences:

1. **The trigger worked:** the mix shift climbed every batch and every batch past 0.30 started a
   retrain on its own (4 in total).
2. **Accuracy never fell,** as the feasibility check predicted, so the accuracy safety net never
   fired.
3. **The gate was strict:** with 500 pairs per gate slice it can only confirm gains of about 3
   points, so three retrains that looked slightly better were rejected and logged, never shipped.
4. **The one that shipped was clearly better:** version 2, trained on batches 1 to 7, scored
   76.5% on batch 8, about 4 to 5 points above version 1 on the drifted batches. Its INT4 version
   was within 0.5 points of FP16 and faster, so the gate shipped INT4 this time (for version 1,
   INT4 lost 1.2 points and INT8 shipped).

Earlier tests of the retrain pipeline (run by hand) showed the same gate rejecting a batch 2
retrain (+1.4 points not confirmed) and a deliberately broken judge.

## 9. The demo

We have **10 minutes in total**, and one live batch takes about 20 minutes and needs a GPU that
may be sold out. So nothing in the talk runs live: the demo is a **recorded walkthrough of the
real system**, captured once the replay has finished.

**Suggested run of show (10 minutes):**

| Time | Part | Show |
| --- | --- | --- |
| 0:00–1:00 | The problem and the question | Section 1 |
| 1:00–2:30 | Data and the judge | The batch-mix chart (section 3), table 1 |
| 2:30–4:00 | Quantization and best-of-N | Table 2, the best-of-N figure |
| 4:00–7:00 | **The loop, recorded walkthrough** | The machines diagram (30 s), then the recording (below) |
| 7:00–8:30 | What went differently | Section 7: pick two (drift didn't hurt accuracy; one GPU) |
| 8:30–10:00 | Conclusion and questions | Section 1's answer |

**The recorded walkthrough (about 2.5 minutes),** in this order. Each step is a screenshot (or a
short screen recording) taken from the real run, in `reports/figures/demo/`:

1. **Grafana, loop dashboard** ([captured](reports/figures/demo/grafana-loop.png)): not a slide
   of its own. It repeated the replay chart, and its "reference accuracy" tile still shows v1's
   69.7%. The replay slide says the run was tracked live in Grafana; keep the screenshot for
   questions. The retrain itself (a GitHub Actions workflow: tests, pause serving, train and
   gate, resume) is a sentence on the loop slide.
2. **The gate's decisions:** the deck's chart of the four replay retrains (estimate and 90%
   range; three cross zero and were rejected, batch 7's doesn't). *Say:* "a retrain only ships if
   the paired test confirms it is better."
3. **MLflow registry** ([captured](reports/figures/demo/mlflow-registry.png)): version 2 (INT4,
   batches 1 to 7) is the champion, version 1 is "previous".
4. **Grafana, service dashboard during a judge swap:** requests keep flowing, none fail
   ([already captured](reports/figures/grafana-service-swap.jpg)).
5. **The replay timeline** (`reports/figures/replay.png`): the whole run on one slide.

Keep the recording on a laptop, not online, so the talk depends on nothing but the slides.

**The live demo (about 45 seconds, right after the idea slide, by the first speaker).** One real best-of-N request to judge v2
on `qj-serve`: the page shows the four answers, the judge's score for each, the time for each step,
and which answer was sent. It's the only live part of the talk; the loop stays recorded.

- **Keep the GPU:** `infra/hold_serve.sh on 48` starts `qj-serve` if it's stopped, loads the
  champion judge if none is loaded, and sends a tiny request every 40 minutes so the 60-minute idle
  shutdown leaves it up (a stopped VM may not get an L4 back). `infra/hold_serve.sh status` shows
  the hold; `infra/hold_serve.sh off --stop` ends it after the talk. About $0.71 an hour while held.
- **Run the page:** `qj demo` opens the IAP tunnel if needed, serves the page on
  http://127.0.0.1:8765 and opens it. It needs a laptop signed in to `gcloud` with access to the
  project. If `qj` reports `No module named 'quantjudge'`, macOS has hidden the virtualenv's
  `.pth` file; run `PYTHONPATH=src uv run --no-sync qj demo` instead.
- **Live Grafana:** `qj demo` also forwards Grafana (http://127.0.0.1:3000) and sends a small
  background request every 10 seconds (tagged `demo-bg`, stops by itself after 3 hours; turn it off
  with `--no-background`), so the service dashboard shows moving lines. The page's "Live dashboard
  in Grafana" button opens it on the last 15 minutes, refreshing every 5 seconds. Start `qj demo`
  at least 10 minutes before the talk so the charts have history.
- **Before the talk:** run one prompt as a warm-up. The "Trick question" preset works well: on
  2026-12-02 three of four answers said the feathers were lighter and the judge sent the only
  correct one.
- **If it fails on stage:** stay on the demo slide; it shows that run
  ([reports/figures/demo/live-demo-trick-question.png](reports/figures/demo/live-demo-trick-question.png)).

`scripts/demo_one_cycle.sh` still exists for showing one batch live outside the talk (it takes
about 20 minutes and stops the serving VM for a retrain).

## 10. Questions you'll likely get

**Why not just use a bigger judge?** Best-of-N runs the judge N times per request. A small,
quantized judge keeps that cheap: N = 8 costs about twice N = 1.

**Is 73.8% accuracy good?** Human annotators themselves disagree on many pairs; a published
reward model of the same size gets 74.9%, and picking the longer answer gets 58%. So yes, for
this size.

**Why does INT8 help speed but INT4 doesn't?** Scoring reads the whole input in one pass, which
is limited by compute, not memory. INT8 (W8A8) computes in 8 bits on the GPU's integer units.
INT4 (W4A16) only shrinks the weights and still computes in 16 bits.

**How do you know drift is real if you made the batches?** We did make it (it is a simulation),
and we say so. The point is that the monitor measures it without labels: the domain classifier
and Evidently only see the prompts.

**Why trigger on drift if accuracy doesn't drop?** A judge should learn from the traffic it
serves. The gate guarantees a retrain only ships if it is better, so retraining on drift is safe.

**What stops a bad model from shipping?** The gate: the paired test against the deployed judge,
per-domain checks, and the baselines. We tested it with a deliberately broken judge.

**What happens if the new judge is bad in production anyway?** `qj model rollback` makes the
previous version the champion, and the controller swaps it back at the start of the next
batch.

**How much did it cost?** Our estimate is $30 to $50 of GPU and storage up to the replay; the
exact number, from the billing reports, goes in the README. GPUs run only when needed, and VMs
stop after each job.

**What would you do with more time?** Two GPUs (no traffic gap during retrains), real user
traffic instead of a replay, and a canary rollout instead of an all-at-once swap.

## 11. Glossary

| Term | Meaning |
| --- | --- |
| Judge, reward model | Conversation + one answer in, one score out |
| Best-of-N | Generate N answers, return the judge's top pick |
| Chosen, rejected | The answer people preferred, and the other one |
| LoRA | Training small adapter matrices instead of the whole model |
| FP16, INT8, INT4 | 16, 8 or 4 bits per weight |
| vLLM | The fast inference server we use for both models |
| Drift | Incoming data no longer looks like the training data |
| Mix shift | How far the traffic's domain mix moved from the training mix (0 to 1); retrain at 0.30 |
| Reference accuracy | The judge's accuracy on pairs like its training data that it never trained on |
| Gate | The checks a new judge must pass to ship |
| Paired test | Comparing two judges on the same pairs, counting only disagreements |
| Champion | The registry alias for the judge that should be serving |
| Blue/green swap | Start the new version beside the old, switch, then stop the old |
| Reference judge | The large model (Skywork 8B) used only to grade best-of-N |
| DVC, MLflow, Evidently | Data versioning; experiment tracking and model registry; drift reports |

## 12. Where things are

| You want | Look at |
| --- | --- |
| How to run everything | [README.md](README.md) |
| All result tables | [reports/tables.md](reports/tables.md) |
| The replay record | `reports/replay.md`, demo screenshots in `reports/figures/demo/` |
| The data analysis | [reports/eda.md](reports/eda.md) |
| The feasibility checks | [reports/feasibility.md](reports/feasibility.md) |
| Every design decision | [PLAN.md](PLAN.md), section 7 |
| Build status, phase by phase | [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), section 3a |
| Grafana, MLflow | `infra/tunnel.sh serve`, `infra/tunnel.sh mlflow` (needs access to the GCP project) |
