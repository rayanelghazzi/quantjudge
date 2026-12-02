# quantjudge: implementation plan

Written 2026-11-25. This is the step-by-step plan Claude follows to build the whole project with as
little help as possible. [PLAN.md](PLAN.md) says *what* we build and why; this file says *how*,
in what order, and how each step is checked. The owner's to-do list is
[OWNER_CHECKLIST.md](OWNER_CHECKLIST.md).

When a step here changes a decision in PLAN.md, update PLAN.md in the same commit.

## 0. Ground rules

**Working mode**

- Work in phases (section 3). A phase is done only when every check in its "Done when" list
  passes. Commit at the end of each phase and push (as allowed in the owner checklist).
- Phase 3 is a go/no-go gate. Do not build phases 4 to 9 on assumptions it has not confirmed.
- Every number that drives a decision (thresholds, max length, batch mix) is read from
  `params.yaml`, never hard-coded, and its final value is copied into PLAN.md.

**Secrets**

- Claude never reads, prints, types or commits a token. Tokens live in two places only, both
  filled in by the owner:
  - Locally: `quantjudge/.env` (gitignored), loaded by scripts with `python-dotenv`.
  - On GCP: Secret Manager, read at runtime by the VMs' service accounts.
- GitHub Actions authenticates to GCP with Workload Identity Federation, so no cloud keys are
  stored in GitHub.
- Before every commit: `git diff --cached` is checked for anything token-like
  (pre-commit hook with `detect-secrets`).

**Spending**

- Budget: $100 of GCP without asking. Track it in `infra/cost_log.md` (VM, start, stop, hours,
  estimated cost) and stop to ask the owner before going over.
- Expected cost: about $40 to $55 (section 6).
- No VM runs idle: the pipeline VM shuts itself down after each job; the serving VM shuts itself
  down after 60 minutes without requests.

**Stop and ask the owner when**

- Both the planned approach and its documented fallback fail.
- Spending would go over $100.
- Anything would be published or shared (making the repo public, adding collaborators).
- A step needs an account, permission or token not covered by the owner checklist.

## 1. Architecture

### 1.1 Machines

| Machine | Type | Runs | Lifetime |
| --- | --- | --- | --- |
| Owner's Mac | Apple M3 Pro, no CUDA | Code, CPU tests, data preparation, DVC pushes, driving `gcloud` and `gh` | Always |
| `qj-serve` | GCP `g2-standard-8` (1× L4 24 GB), us-central1 | vLLM chat server, vLLM judge server(s), FastAPI, Prometheus, Grafana, controller | Started for the loop and the demo; stops itself when idle |
| `qj-pipeline` | GCP `g2-standard-8` (1× L4 24 GB), us-central1 | One job at a time: retrain cycle, offline training, benchmarks, best-of-N generation | Started per job; shuts down when the job ends |
| `qj-mlflow` | GCP `e2-small` (no GPU), us-central1 | MLflow tracking server and model registry; SQLite on its disk, artifacts in Cloud Storage | Always on (about $13 a month; try `e2-micro`, which is in the free tier, first) |
| GitHub Actions | GitHub-hosted runners | Lint, tests, image builds, the retrain workflow | Per run |

Both VMs use a GCP Deep Learning VM image with the NVIDIA driver, Docker and the NVIDIA container
toolkit preinstalled (exact image family checked at setup time). No VM accepts traffic from the
internet: a firewall rule allows SSH only through Google's IAP range, and the VMs reach each
other over the project's internal network (`qj-mlflow:5000`). From the Mac, Grafana, the API and
MLflow are reached through `gcloud compute ssh --tunnel-through-iap` port forwarding.

### 1.2 Services and stores

| Thing | Where |
| --- | --- |
| Code | GitHub `rayanelghazzi/quantjudge` |
| Data versions (DVC remote) | `gs://quantjudge-555719984034/dvc` |
| Experiments, model registry | MLflow on `qj-mlflow`; artifacts in `gs://quantjudge-555719984034/mlflow` |
| Pipeline job results | `gs://quantjudge-555719984034/results/` (one JSON per job, read by GitHub Actions) |
| Container images | GCP Artifact Registry, repo `quantjudge` in us-central1 |
| Secrets | GCP Secret Manager: `github-dispatch-token`, optional `hf-token` |

Access to the bucket uses Google credentials everywhere: the Mac uses the owner's application
default credentials, the VMs use their service accounts. No storage keys exist.
| Models | MLflow registered model `quantjudge-judge`; aliases `champion` (served) and `previous` |

### 1.3 The loop, end to end

```
controller (qj-serve)
  for batch k = 2..8:
    1. load generator replays a sample of batch k's prompts through the API  ──> request log
    2. "labels arrive": pull batch k's labels with DVC
    3. drift report: Evidently on request log vs the champion's reference       ──> MLflow, Prometheus
    4. accuracy check: champion scores batch k's pairs; compare with reference accuracy
    5. if the domain mix moved >= 0.30 from the training mix (or, as a safety net, accuracy
       dropped > 3 points):
         POST GitHub repository_dispatch "retrain" {batch: k}
         wait until MLflow shows the cycle result (new champion, or gate failed)
    6. if a new champion appeared: swap the judge, rebuild the drift reference

GitHub Actions workflow "retrain"
  tests ──> start qj-pipeline with the job "cycle k" ──> wait for the VM to stop ──> read result

qj-pipeline job "cycle k"
  pull data ──> train (warm start from champion) ──> gate part 1 ──> quantize INT8, INT4
  ──> gate part 2 ──> register in MLflow; if it passed, move alias "champion"
  ──> shut down
```

The controller polls the MLflow alias, so the pipeline never connects to the serving VM.

### 1.4 Repository layout

```
quantjudge/
  PLAN.md  IMPLEMENTATION_PLAN.md  OWNER_CHECKLIST.md  README.md
  pyproject.toml  uv.lock  params.yaml  dvc.yaml  .env.example
  src/quantjudge/
    config.py            settings, paths, params.yaml loader
    formatting.py        the ONE function that turns (conversation, answer) into judge text
    data/                download, transform, split, batches, eda, domain classifier training
    judge/               Judge interface; HF, vLLM-HTTP and baseline judges
    train/               reward training with TRL + LoRA, merge, warm start
    quantize/            llm-compressor recipes for W8A8 and W4A16
    evaluate/            accuracy, paired bootstrap, latency benchmark, the gate
    serve/               FastAPI app, judge router, chat client, classifiers, metrics, request log
    monitor/             drift features, Evidently reports, accuracy check, reference building
    controller/          replay loop, retrain trigger, champion watcher, judge swap
    loadgen/             replays prompts through the API
    bestofn/             candidate generation, reference scoring, table 3 analysis
    pipeline/            job entry points: cycle, offline_train, benchmark, bestofn
    cli.py               `qj <command>` entry point for everything above
  docker/                pipeline.Dockerfile, serve-api.Dockerfile
  deploy/                docker-compose.yml, prometheus.yml, grafana/ (provisioned dashboards)
  infra/                 gcp_bootstrap.sh, create_vms.sh, run_job.sh, startup scripts, cost_log.md
  .github/workflows/     ci.yml, images.yml, retrain.yml
  tests/                 unit and CPU integration tests
  reports/               EDA report, tables, figures, replay timeline (generated, committed)
```

### 1.5 Software

- Python 3.12, managed with `uv`. The Mac's default Python (3.15) is too new for the ML stack.
- Dependency groups so the Mac can run everything except GPU code:
  - `core` (pandas, pyarrow, datasets, pydantic, mlflow, dvc[http], python-dotenv, typer)
  - `train` (torch, transformers, trl, peft, accelerate, llmcompressor)
  - `serve` (fastapi, uvicorn, httpx, prometheus-client, sentence-transformers, scikit-learn,
    fasttext-predict)
  - `monitor` (evidently)
  - `dev` (pytest, ruff, detect-secrets, pre-commit)
- vLLM is never installed with pip in our images. We use the official `vllm/vllm-openai` image,
  pinned to one version, for every vLLM process (chat, judge, evaluation).
- Pin exact versions in `uv.lock` and in the Dockerfiles. Pinned in phase 1: torch 2.14.1,
  transformers 5.21.0, trl 1.19.0, peft 0.22.0, llmcompressor 0.15.0 (the newest stable release;
  it caps transformers at 5.21 and torch at 2.14.1), evidently 0.7.23, mlflow-skinny 3.18.0,
  dvc 3.67.1. vLLM runs from its own image (version picked in phase 3), so its dependencies do
  not need to match ours.

## 2. Facts already checked, and facts still to verify

Checked on 2026-11-25:

- HelpSteer3 `preference`: 38,459 train and 2,017 validation rows; field layout as in PLAN.md 4.1.
  After removing copies and ties: 24,232 unique pairs (phase 2, reports/eda.md).
- No model we need is gated on Hugging Face: Qwen3-1.7B, Qwen2.5-1.5B-Instruct,
  Skywork-Reward-V2-Llama-3.1-8B (Llama 3.1 license), Skywork-Reward-V2-Qwen3-1.7B,
  multilingual-e5-small. A Hugging Face token is optional.
- TRL 1.19 `RewardTrainer` loads `AutoModelForSequenceClassification` with one label, accepts
  preference data in plain-text or conversational form, supports LoRA via `peft_config` (with
  `modules_to_save=["score"]`), filters pairs longer than `max_length`, and has
  `center_rewards_coefficient`. **It no longer documents a `margin` column**, so the margin
  experiment needs a small subclass that overrides `compute_loss`.
- vLLM supports `Qwen3ForSequenceClassification` and `LlamaForSequenceClassification` as pooling
  (scoring) models (`--runner pooling`; offline `LLM.encode(..., pooling_task="classify")`).
  `LLM.reward` was removed in v0.24.
- llm-compressor examples quantize causal LMs with `ignore=["lm_head"]`; for our model the head
  is called `score` and must be ignored instead.

Still to verify (phase 3, before anything is built on them):

1. vLLM serves our **quantized** INT8 and INT4 scoring model, and its scores rank answers the
   same way as the Transformers model.
2. The INT8 and INT4 versions are faster, or at least not slower, than FP16 for scoring.
3. Which vLLM endpoint returns the raw score, and whether it applies an activation (any
   increasing function is fine for ranking, but the same one must be used everywhere).
4. The text TRL tokenizes for training is token-for-token the text vLLM scores at serving time.
5. The drift actually lowers accuracy enough to trigger a retrain. **It does not** (phase 3): the
   trigger became the domain-mix shift, see PLAN.md section 6.

## 3. Phases

### Phase 0: access and cloud setup

Needs: owner checklist sections 1 to 4 done.

1. Install the Google Cloud CLI on the Mac (`brew install --cask gcloud-cli`) if the owner has
   not; the owner logs in.
2. `infra/gcp_bootstrap.sh` (idempotent), run against the owner's project:
   - Enable APIs: compute, artifactregistry, secretmanager, iam, iamcredentials, sts,
     cloudresourcemanager.
   - Artifact Registry Docker repo `quantjudge` in us-central1.
   - Service accounts, least privilege:
     - `qj-serve`: read secrets, pull images, write logs.
     - `qj-pipeline`: read secrets, pull images, write logs, stop its own instance.
     - `qj-github`: push images, start/stop `qj-pipeline`, set its metadata.
   - Workload Identity Federation pool and provider limited to the repository
     `rayanelghazzi/quantjudge`, bound to `qj-github`.
   - Empty secrets `github-dispatch-token`, `hf-token`, then hand the owner the one-line
     command to fill the first.
   - Bucket `quantjudge-555719984034` (us-central1, uniform access): read/write for
     `qj-pipeline` and `qj-mlflow`, read for `qj-serve` and `qj-github`.
   - Firewall rule allowing SSH only from Google's IAP range, and port 5000 to `qj-mlflow`
     only from the project's internal network.
   - `qj-mlflow` VM: MLflow server (pinned version) as a systemd service,
     `--backend-store-uri sqlite:////var/lib/mlflow/mlflow.db`,
     `--artifacts-destination gs://quantjudge-555719984034/mlflow`, nightly copy of the SQLite
     file to the bucket as a backup.
3. `infra/create_vms.sh`: create `qj-serve` and `qj-pipeline` (stopped after creation), 150 GB
   balanced disks, no external ports, OS Login, startup scripts that run the job named in the
   instance metadata and then shut down (pipeline) or start the compose stack (serve).
4. Local `.env.example` with the variable names; the owner fills `.env`.

**Done when**

- `gcloud compute instances list` shows both VMs, stopped.
- A test job on `qj-pipeline` runs `nvidia-smi` in a container and the VM shuts itself down.
- A GitHub Actions run authenticates to GCP through WIF and lists the instances.
- `dvc push` from the Mac writes to the bucket.
- The MLflow UI opens on the Mac through the IAP tunnel, and a test run logged from the Mac
  stores its artifact in the bucket.

### Phase 1: repository skeleton and CI

1. `pyproject.toml` with the groups above, `uv lock`, `ruff` config, `pytest` config.
2. Package skeleton (section 1.4) with `qj` CLI.
3. `formatting.py`: `render(conversation, answer, tokenizer) -> str`. Uses the judge tokenizer's
   chat template with thinking disabled, and is the only code path that produces judge input
   anywhere in the repo.
4. `judge/interface.py`: `Judge.score(conversation, answers) -> list[float]`, plus
   `LengthJudge` ("longer wins"), `FirstJudge` ("response 1 wins") and `RandomJudge`.
5. Pre-commit: ruff, detect-secrets, end-of-file fixes.
6. `ci.yml`: on every push and PR, `uv sync` (core, serve, monitor, dev), ruff, pytest on CPU.
7. `images.yml`: on pushes that touch `docker/`, `src/` or `pyproject.toml`, build
   `pipeline` and `serve-api` images for linux/amd64 and push them to Artifact Registry tagged
   with the commit SHA and `latest`.

**Done when** CI is green on GitHub, and both images appear in Artifact Registry.

### Phase 2: data

All CPU work, run on the Mac, versioned with DVC to the Cloud Storage bucket. Stages in
`dvc.yaml`:

| Stage | Output | Details |
| --- | --- | --- |
| `download` | `data/raw/` | HelpSteer3 `preference`, pinned to the Hugging Face commit hash recorded in `params.yaml`. |
| `transform` | `data/pairs.parquet` | PLAN.md 4.2: create `id` (hash of context and both responses), `conv_id` (hash of context only), drop ties, chosen and rejected, margin, metadata, token lengths with the Qwen3 tokenizer. Also keep `chosen_position` (1 or 2), because the "first answer wins" baseline needs the original order. No length cut yet. |
| `eda` | `reports/eda.md`, `reports/eda.json`, figures | The checks in PLAN.md 4.5, including copies and leaks across HelpSteer3's splits. Writes the recommended `max_length`. |
| `split` | `data/splits/`, `reports/split.json` | Apply `max_length`, then carve from the deduplicated pairs (ignoring HelpSteer3's split, which leaks): fixed evaluation set and final test set, 500 pairs per domain each; best-of-N prompts = 500 of the evaluation set's conversations, 125 per domain; replay pool = the rest. Grouped by `conv_id` so a conversation never crosses sets. |
| `batches` | `data/batches/b{1..8}/`, `reports/batches.json` | Schedule from `params.yaml`; each batch has `prompts.parquet` (one row per conversation) and `labels.parquet` (every pair, with `role` = `gate` (1,000 pairs for batch 1, 500 otherwise), `early_stop` (200) or `train`). Grouped by `conv_id`. |
| `domain_clf` | `models/domain_clf/`, `reports/domain_clf.json` | fastText `lid.176` decides English vs not (not English = multilingual); for English prompts, multilingual-e5-small embeddings of the user turns plus logistic regression choose general, stem or code. Trained on replay-pool conversations, scored on the fixed evaluation set. |

Tests: no `conv_id` in two sets; batch sizes and domain shares within 1 point of the schedule;
ties absent; chosen/rejected follow the sign; transform of the example row in PLAN.md 4.2
produces exactly the documented output.

**Done when**

- `dvc repro` runs clean from an empty cache, and `dvc push` succeeded.
- `reports/eda.md` is committed and the chosen `max_length` and batch schedule are copied into
  PLAN.md.
- The domain classifier's accuracy on the fixed evaluation set is in `reports/domain_clf.json`.

**Result (2026-11-25):** done. 24,232 unique pairs; max length 3,072; batches as in PLAN.md 4.4;
classifier 86% accurate overall, 97% of multilingual prompts detected. Data is 394 MB in the bucket.

### Phase 3: feasibility checks (go / no-go)

Runs on `qj-pipeline` through `infra/run_job.sh`. Each check writes a short Markdown result into
`reports/feasibility.md`.

**Check A: the quantized judge serves correctly in vLLM**

1. Train a LoRA judge on 2,000 pairs of batch 1 for one short epoch (it only needs to be better
   than random).
2. Merge LoRA into the base and save a full `Qwen3ForSequenceClassification` (one label,
   `pad_token_id` set).
3. Quantize with llm-compressor, calibration set of 512 rendered training texts:
   - INT8: SmoothQuant (strength 0.8) then GPTQ, scheme W8A8, `ignore=["score"]`.
   - INT4: GPTQ, scheme W4A16, group size 128, `ignore=["score"]`.
4. Serve FP16, INT8 and INT4 in turn with the pinned vLLM image, `--runner pooling`.
5. Score 1,000 fixed-evaluation pairs with each, and the FP16 model also with Transformers.

Pass if:

- vLLM FP16 and Transformers FP16 agree on the winner for at least 98% of pairs (first set at
  99%; measured 98.4%, the rest being near-ties that bf16 rounding flips).
- INT8 and INT4 load, serve and give accuracies within a few points of FP16.
- Token check: the token IDs TRL produced for 100 training texts equal vLLM's `/tokenize`
  output for the same texts (proves training and serving read the same input).
- The endpoint and activation used are recorded.

Fallbacks, in order: try the previous minor vLLM version; try Qwen2.5-1.5B as the base; serve
the quantized judge with Transformers instead of vLLM and report memory savings rather than
speed.

**Check B: quantization is not slower**

Latency harness (provisional, final method decided in the quantization discussion): one judge
server alone on the GPU, 20 warm-up requests, then 300 requests, each scoring the 8 candidates of
one prompt, sequentially, then again at concurrency 8. Report p50, p95 and throughput for FP16,
INT8 and INT4. No pass/fail; the numbers decide what the gate can expect and are reported.

**Check C: the drift is real**

1. Train the batch-1 judge with the real settings (phase 4).
2. Accuracy per domain on its own gate slice and on the fixed evaluation set.
3. Accuracy of the same judge on batches 2 to 8, by batch.

Pass if accuracy on code and multilingual is at least 4 points below general and STEM, and
batches 4 to 8 fall more than 3 points below the reference accuracy. If not, in order: make the
schedule harsher (batches 5 to 8 made of 90% code and multilingual), shrink batch 1, or lower the
threshold to what the measured drop supports. Update PLAN.md either way.

Result: failed the other way. The batch-1 judge is better on code (72%) and multilingual (78%)
than on general (69%) and STEM (66%), and accuracy rises with drift. Decision (owner, 2026-11-28):
drift triggers the retrain (domain-mix shift of 0.30 or more), the gate decides whether it ships,
and accuracy is reported and kept as a safety-net trigger.

**Done when** `reports/feasibility.md` records A, B and C, the decisions they forced are in
PLAN.md, and the base model and vLLM version are pinned.

### Phase 4: training, evaluation and gate library

Training (`train/`):

- `RewardTrainer` on plain-text preference data that `formatting.render` produced (not
  TRL's own templating), so phase 3's token check holds by construction.
- LoRA: r 16, alpha 32, dropout 0.05, all linear layers, `modules_to_save=["score"]`.
- bf16, gradient checkpointing, 16 pairs per step (4 per device × 4 accumulation), learning rate
  1e-4 with cosine decay and 3% warm-up, 1 epoch, `center_rewards_coefficient` 0.01,
  `max_length` from params. Early stopping on the batch's early-stop slice.
- Warm start: load the champion's LoRA adapter from MLflow and continue training it.
- Retrain data: the latest two batches (minus held-out slices) plus a 30% random sample of all
  older batches, capped at 6,000 pairs.
- Every run logs to MLflow: params, DVC revision of the data, git SHA, loss curve, accuracy, the
  adapter and the merged model as artifacts.
- Margin experiment (optional, cut item 3): `MarginRewardTrainer.compute_loss` computes
  `−log σ(r_c − r_r − m)`.

Evaluation (`evaluate/`):

- `accuracy(judge, pairs)` overall and per domain, plus 95% bootstrap confidence intervals.
- `paired_bootstrap(correct_a, correct_b)`: 10,000 resamples of pairs; returns the accuracy
  difference and its one-sided 90% bound.
- `gate.part1(new, deployed, gate_slice, eval_set)` and `gate.part2(fp16, int8, int4, ...)`
  as pure functions over per-pair correctness and latency numbers, returning a decision and a
  report. Unit-tested against a table of hand-made cases (clear win, tie, noise-sized drop, one
  domain broken, no deployed judge yet).
- Reference accuracy: the judge's accuracy on the gate slices of the batches it trained on,
  stored as a tag on the registered model version.

**Done when** the gate unit tests pass, and a batch-1 judge trained on GCP appears in MLflow with
all of the above logged.

### Phase 5: offline judge and tables 1 and 2

1. Train the offline judge on the whole replay pool (18,844 pairs),
   same settings, on `qj-pipeline`. Expected 3 to 4 GPU hours.
2. Quantize it to INT8 and INT4.
3. Table 1 (final test set): accuracy overall and per domain with confidence intervals for the
   offline judge (FP16), the length and position baselines, random, and
   Skywork-Reward-V2-Qwen3-1.7B as an upper bound. Note that Skywork's training data may overlap
   with HelpSteer3, so its number is a reference point, not a fair competitor.
4. Table 2 (final test set): FP16, INT8 and INT4 accuracy per domain, paired difference to FP16,
   model size, GPU memory, and latency from the phase 3 harness.
5. Write both to `reports/tables.md` with the generating commit and MLflow run IDs.

**Done when** both tables are in `reports/tables.md` and every number traces to an MLflow run.

### Phase 6: serving stack

`deploy/docker-compose.yml` on `qj-serve`:

| Service | Image | Role |
| --- | --- | --- |
| `chat` | vllm-openai (pinned) | Qwen2.5-1.5B-Instruct, `--gpu-memory-utilization 0.40`, prefix caching on, max model length 4,096 |
| `judge-blue`, `judge-green` | vllm-openai (pinned) | The judge, `--runner pooling`, `--gpu-memory-utilization 0.22` each; only one runs except during a swap |
| `api` | serve-api | FastAPI |
| `controller` | serve-api | Replay loop and judge swaps (phase 8) |
| `prometheus`, `grafana` | official images | Metrics and dashboards (provisioned from `deploy/`) |

API (`serve/`):

- `POST /v1/best_of_n {messages, n, max_tokens}`: one chat request with `n` samples, then one
  judge request scoring all `n`, returns the winner, all scores, the judge version and timings.
- `GET /healthz`, `GET /metrics` (Prometheus).
- `POST /admin/judge {url, version}`: switch the judge backend; local-only.
- Each request is labelled on CPU with the language detector (fastText `lid.176` on the last user
  message) and the domain classifier, and appended to a request log (Parquet, rotated per batch)
  with: time, judge version, predicted language and domain, prompt tokens, scores, best and
  second-best score, latencies.
- Prometheus metrics: request and judge latency histograms, requests and errors by judge
  version, GPU memory (from the NVIDIA exporter), predicted domain counts.

Judge swap (`controller/swap.py`): start the idle colour with the new model, wait for
`/health`, score 20 known pairs and compare with the gate's numbers, switch the API, stop the old
colour. Rollback: `qj rollback` moves the MLflow alias `champion` back to `previous`; the
controller sees the change and swaps.

Idle shutdown: a systemd timer on `qj-serve` stops the VM after 60 minutes with no API requests.

**Done when** a request through an SSH tunnel returns a best-of-N answer; a swap between two
judge versions happens with no failed requests under the load generator; Grafana shows the
service dashboard.

### Phase 7: the retrain pipeline

`pipeline/cycle.py` (runs in the pipeline image on `qj-pipeline`, given batch `k`):

1. Pull the batches up to `k` with DVC; read the champion and its adapter from MLflow.
2. Train (warm start, retrain data rule from phase 4).
3. Start a vLLM container with the merged FP16 model; score the gate slice of batch `k` and the
   fixed evaluation set; do the same for the champion. Gate part 1. On failure: register the
   version with tag `gate=failed-part1` and stop.
4. Quantize INT8 and INT4; serve and score each, run the latency harness. Gate part 2.
5. Register the chosen version with the gate report, reference accuracy and the selected
   precision as tags; move `previous` to the old champion and `champion` to the new one.
6. Write the result to MLflow and shut down.

`retrain.yml` (GitHub Actions, triggered by `repository_dispatch: retrain` or by hand):

1. Run the test suite.
2. Authenticate with WIF; set `qj-pipeline` metadata `job=cycle`, `batch=k`, `image=<sha>`;
   start the VM.
3. Poll every 2 minutes until the VM is stopped (timeout 3 hours); read
   `results/cycle-k.json` from the bucket; fail the run if it timed out or the result is missing.

`infra/run_job.sh <job> [args]` does the same from the Mac for one-off jobs (feasibility,
offline training, benchmarks, best-of-N).

**Done when** a manual `retrain` run for batch 2 goes from GitHub to a registered, gated model
and the VM is stopped afterwards; a forced gate failure (a judge trained on 50 pairs) is rejected
by part 1.

### Phase 8: monitoring and the controller

Reference for drift (`monitor/reference.py`), rebuilt after every deploy: replay up to 500 prompts
from the gate slices of the batches the champion trained on through the API (n = 4), and keep the
logged features. This produces the reference through exactly the same path as live traffic.

Drift report (`monitor/drift.py`), per batch, Evidently on request log versus reference:

- Predicted domain and language mix (categorical tests).
- Prompt length, best score, best-minus-second score (numeric tests).
- Prompt embeddings (embedding drift method).
- Output: an overall drift share and per-feature results; HTML report logged to MLflow,
  numbers exported to Prometheus.

Mix shift (`monitor/drift.py`): total variation distance between the reference's and the batch's
predicted domain mix. The retrain trigger: retrain at `retrain.mix_shift_threshold` (0.30).

Accuracy check (`monitor/accuracy.py`): the champion scores all pairs in batch `k`'s labels;
compare with its reference accuracy; a safety-net retrain if lower by more than
`retrain.accuracy_drop_threshold`.

The reference is weighted like the champion's training data: held-out prompts of its latest
`retrain.latest_batches` batches in full, `retrain.older_sample_fraction` of older ones.

Controller loop (`controller/loop.py`), state in a small JSON file so it can resume after a
restart:

1. For batch `k`: load generator replays 1,000 sampled prompts at concurrency 8, n = 4.
2. Drift report; accuracy check; export both; log the decision and its reasons.
3. If the mix shift or the accuracy check says retrain: call `repository_dispatch` with the token from Secret Manager, pause, and poll
   MLflow every minute until a result for batch `k` exists.
4. If the champion alias moved: swap the judge and rebuild the reference.
5. Next batch.

Grafana dashboards (provisioned JSON):

- **Service:** request rate, latency p50/p95, errors, GPU memory, by judge version.
- **Loop:** mix shift per batch with the threshold, accuracy per batch, drift share per batch,
  domain mix of traffic over time, retrain and deploy events as annotations, current champion.

**Done when** running the controller for batches 2 to 4 produces drift reports, accuracy checks
and at least one automatic retrain that ends in a deploy or a logged gate failure.

### Phase 9: best-of-N experiment (table 3)

1. On `qj-pipeline`: vLLM with Qwen2.5-1.5B-Instruct generates 8 candidates for each of the 500
   prompts (temperature 0.8, top-p 0.95, max 1,024 new tokens). Store the candidates.
2. Score every candidate with the reference judge (Skywork-Reward-V2-Llama-3.1-8B in vLLM) and
   with the offline judge in FP16, INT8 and INT4. Scoring all three versions is cheap; whether
   table 3 shows them is part of the quantization discussion.
3. For N = 1, 2, 4, 8 (first N candidates): quality of random pick, our pick and the reference
   judge's pick, as PLAN.md section 5 defines, overall and per domain, with bootstrap intervals.
4. Cost per N: end-to-end latency (p50, p95) and GPU-seconds per request measured through the
   API on `qj-serve` with each N, converted to dollars per 1,000 requests at the L4 hourly price.

**Done when** `reports/tables.md` has table 3 and its figure (`reports/figures/bon.png`).

### Phase 10: full replay and demo material

1. Reset the loop: champion = batch-1 judge, controller state at batch 2.
2. Run all eight batches unattended. Expected 8 to 12 hours of wall-clock.
3. Export the record: controller event log, Grafana screenshots of both dashboards at the end
   (taken through the SSH tunnel with the browser pane), MLflow runs and registry history, and
   a timeline figure (`reports/figures/replay.png`) built from the event log.
4. Write `reports/replay.md`: what happened at each batch, with drift share, accuracy,
   retrain decision, gate outcome and deployed precision.
5. The talk is 10 minutes, so the demo is a recorded walkthrough of the real run (decided
   2026-12-01): screenshots of Grafana's loop and service dashboards, one GitHub Actions retrain
   run, one gate decision and the registry history in MLflow, and the replay timeline, in
   `reports/figures/demo/`; TEAM_GUIDE.md section 9 has the run of show.
   `scripts/demo_one_cycle.sh` (one batch live from a saved state, about 20 minutes) stays as a
   tool, not part of the talk.

**Done when** the replay report and figure are committed and the demo screenshots are in
`reports/figures/demo/`.

### Phase 11: README and wrap-up

- README: what it is, the three tables and two figures, the architecture diagram, how to run
  each part, costs, limitations (simulated drift, reference judge as the quality measure, Skywork
  overlap caveat).
- Final pass on PLAN.md so it matches what was built.
- Stop both VMs; record total cost in `infra/cost_log.md`; list what can be deleted to stop all
  charges (disks, images, the Artifact Registry repo).

**Done when** a teammate could follow the README to reproduce the tables, and nothing on GCP is
running.

## 3a. Status

Updated 2026-12-02.

| Phase | State |
| --- | --- |
| 0 | Done. `qj-pipeline` is a g2-standard-8 in `northamerica-northeast2-a` (Toronto): L4s were sold out across the US. `qj-serve` is not created yet (needs a free L4, and a GPU quota of 2 to run beside the pipeline VM). |
| 1, 2 | Done. |
| 3 | Done; see [reports/feasibility.md](reports/feasibility.md). A and B pass; C showed drift does not lower accuracy, so the trigger changed (PLAN.md section 6). |
| 4 | Code done and tested on CPU: training (tiny Qwen3 end to end, warm start, merge), gate, scoring, judges. TRL's training tokens match plain tokenization of `render()` on real pairs. |
| 5 | Done; see [reports/tables.md](reports/tables.md). FP16 judge 73.8% on the final test set (Skywork upper bound 74.9%, longer-answer baseline 58.2%); INT8 +0.1 points, INT4 −0.9 points. MLflow run `2845835f924943379eadf05dd0ade3ba` holds the metrics, report, adapter and all three model versions. |
| 7 | Done. Batch 1 (GitHub) deployed v1, INT8, reference accuracy 69.7%. Batch 2 ran from GitHub end to end (moved the VM to `us-east4-c` for a free L4, VM stopped after) and part 1 rejected it: +1.4 points on the newest data, lower bound −0.6, so not confirmed better (MLflow run `4369042e1aa84b4093090e890cbe0f1e`). The forced failure (50 pairs, no warm start, 50.9% eval accuracy) was rejected by part 1, below both baselines. Champion is still v1. Rejected judges are logged as MLflow runs, not registered as versions. |
| 6 | Done. `qj-serve` (g2-standard-4, `us-central1-c`) serves a best-of-N answer through the IAP tunnel. Swap under load (`qj serve judge`, v1 INT8 to v1 FP16, 500 best-of-4 requests at concurrency 8): 0 failed after adding request draining (the first try lost 8, the in-flight requests). Grafana service dashboard: [reports/figures/grafana-service-swap.jpg](reports/figures/grafana-service-swap.jpg). v1's FP16 model was merged from its adapter and logged to its MLflow run as `fp16/`. |
| 8 | Done (2026-12-01). Live replay on `qj-serve` (`europe-west2-a`): batches 2 and 3 no retrain (mix shift 0.18, 0.24); batch 4 (0.36) retrained automatically, and the gate rejected the new judge: +1.6 points on the newest data, lower bound −0.4, not confirmed (MLflow run `549a1ff4536c40468c5e4d469ec5eb7b`). The retrain workflow paused and resumed serving. The first dispatch was cut off when the education billing account closed; the project moved to another billing account and the cycle was re-dispatched. Incident: after the cycle, the resumed controller replayed batch 4 and requested a second retrain (06:05 UTC). That run was cancelled before it trained anything, but cancelling it also skipped its "resume serving" step, so `qj-serve` stayed stopped. Cause, confirmed when it happened again after batch 5's retrain: right after `qj-serve` boots, the chat model's vLLM is still claiming GPU memory, so the judge's vLLM exits on its startup memory check; the controller (which had already cleared `pending`) crashed, and its restarted container replayed the batch. Fixes: the controller never replays a batch the event log shows as finished (`64dbd9f`; after batch 5 it skipped the batch as intended), and the swap starts the judge's vLLM up to three times (`c70237c`). The duplicate batch 4 events were removed from the state (backup kept on the VM). Starting `qj-serve` again needed a paid billing account (free-trial accounts get no GPUs) and a move to `us-east4-c`; the replay resumed at batch 5 on 2026-12-01 at 21:30 UTC. Batch 5 (mix shift 0.47) retrained and the gate rejected it: 73.0% against the champion's 74.2% on batch 5's gate slice (MLflow run `ab01dccf85c64222b70f185ab55f999e`). No L4 was free in `us-east4-c` to restart serving, so `qj-serve` moved again, to `asia-northeast3-a` (Seoul); the replay's traffic starts on that VM, so its region does not change latency. |
| 9 | Done, with the cost columns measured through the API on `qj-serve` ($0.157 per 1,000 requests at N = 1, $0.315 at N = 8, at $0.7068/hour); see [reports/tables.md](reports/tables.md), table 3. At N = 8 the FP16 judge gains +0.14 reference score over a random pick (64% of the reference judge's own gain); INT8 +0.13, INT4 +0.13. MLflow run `5e2e3520917d4dbda234e8f13af301f6`. |
| 10 | Done (2026-12-02). The replay finished at 07:53 UTC: 7 batches, 7,000 requests (19 failed), 4 automatic retrains (batches 4 to 7), 3 rejected by the gate (+1.6, −1.2, +0.6 points on the newest batch, not confirmed) and 1 shipped: batch 7's judge, +4.4 points (lower bound +2.4), deployed as v2 in INT4 (within 0.5 points of FP16, 218 against 251 ms); MLflow run `ebc6f0be83d14b7695012db3c53c1f3d`. v2 scored 76.5% on batch 8 (mix shift 0.23, no retrain). Record: [reports/replay.md](reports/replay.md). Demo screenshots in `reports/figures/demo/` (Grafana loop and service dashboards, MLflow registry); the GitHub Actions run still needs capturing by someone signed in. The loop dashboard now reads its gauges over the whole time range (`max_over_time`), since they live in the controller process. Deck and TEAM_GUIDE.md updated. |
| 11 | Done (2026-12-02): total spend $241.45, all on credits; README, PLAN.md and TEAM_GUIDE.md final pass; VMs stopped; [infra/cost_log.md](infra/cost_log.md) lists what can be deleted, for the owner to decide. |

Changes made while building:
- Gate: "not worse than deployed" tolerates a confirmed drop of up to 0.5 points
  (`params.yaml` `gate.overall_max_drop`), like the per-domain rule.
- vLLM never shares an image with our code (different PyTorch); jobs and the controller start
  it as a sibling container through the Docker socket.
- Job results are JSON files in the bucket (`results/<job>.json`), read by GitHub Actions and the
  controller; the controller watches the MLflow `champion` alias to know when to swap.
- The serving image installs CPU-only PyTorch for the prompt classifier.
- GPU VMs can live in any zone with an L4 (`run_job.sh --relocate`); their zone is kept in the
  bucket (`config/<vm>-zone`). The VM image has no Docker, so startup scripts install it.
- The pipeline image has gcc: Triton compiles kernel launchers at run time during GPTQ.
- Latency workloads only draw candidates that fit the judge's context (vLLM rejects longer input).
- Retrain trigger: domain-mix shift instead of accuracy (phase 3, check C).
- MLflow server: lists its allowed hosts (MLflow 3.18 rejects unknown Host headers) and runs
  without its background job workers (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`), which filled
  the e2-micro's memory.
- The offline job saves `results/offline.json` before MLflow logging and caches each model's
  scores on disk; `run_job.sh` moves an old result to `<name>.prev.json` instead of deleting it.
- `qj report tables` writes reports/tables.md from `results/offline.json` (and table 3 from
  `results/bestofn.json`).
- GitHub's service account may manage VMs project-wide, so the retrain workflow uses
  `run_job.sh --relocate`; `run_job.sh` finds the VM's zone by listing VMs.
- Serving fixes found on the real VM: the serving image sets `QJ_ROOT=/app` (the package is
  installed into site-packages), the API mounts `/work/models` for tokenizers, and a swap waits
  for the old judge's in-flight requests (`/admin/status` `in_flight`) before stopping it.
- One GPU: the retrain workflow pauses serving (stops `qj-serve`, restarts it after the cycle);
  the controller keeps a `pending` retrain in its state and ignores cycle results written before
  its request; `qj-serve`'s startup script resumes a replay marked active by `start_replay.sh`.
- `qj job cycle --max-train-pairs N` is the forced gate test: no warm start, never deploys,
  result `cycle-<k>-forced`.
- Controller: never replays a batch its event log shows as finished, and retries starting the
  judge's vLLM (it can fail its startup memory check while the chat model loads after a boot).
- `infra/relocate_serve.sh` also tries Asian L4 zones; the replay's traffic starts on the serving
  VM, so its region does not change request latency.

## 4. Order and dependencies

```
0 access ─> 1 skeleton ─> 2 data ─> 3 feasibility ─┬─> 4 train/eval ─┬─> 5 offline judge, tables 1-2 ─┐
                                                   │                 └─> 7 pipeline ─┐               │
                                                   └─> 6 serving ───────────────────┴─> 8 monitor ──┴─> 9 best-of-N ─> 10 replay ─> 11 wrap-up
```

Phases 5 and 6 can run in parallel: offline training occupies `qj-pipeline` while the serving
stack is built on `qj-serve`.

## 5. Tests

| Level | What | Where it runs |
| --- | --- | --- |
| Unit | transform, splits, batching, formatting, paired bootstrap, gate decisions, drift feature extraction, controller state machine | CI (CPU) |
| CPU integration | Train a tiny randomly initialised Qwen3 scoring model for a few steps with the real training code; API with fake chat and judge backends; controller loop against fakes | CI (CPU) |
| GPU integration | Phase 3 checks, re-runnable as a job (`run_job.sh feasibility`) | `qj-pipeline` |
| End to end | Phases 7, 8 and 10 "Done when" checks | GCP |

## 6. Time and cost

Hands-on build time is roughly a day of work. Wall-clock is longer because of GPU jobs: the
offline training run (3 to 4 hours) and the full replay (8 to 12 hours) run unattended, and the
GPU quota approval (owner checklist) can take from minutes to a few days.

| Item | L4 hours | Approx. cost |
| --- | --- | --- |
| Setup, debugging, feasibility | 10 | $9 |
| Offline judge and quantization | 5 | $4 |
| Loop judges and retrain cycles (about 7) | 8 | $7 |
| Best-of-N generation and scoring | 2 | $2 |
| Serving VM during development and the replay | 20 | $17 |
| Disks, images, network, bucket | | $5 to $10 |
| `qj-mlflow` (always on, about 2 weeks) | | $0 (`e2-micro` free tier) to $7 (`e2-small`) |
| **Total** | **~45** | **~$45 to $55** |

At about $0.85 per L4 hour on demand in us-central1 (to be confirmed against the owner's
billing). Spot VMs could halve the GPU cost but can be interrupted; use them only for re-runnable
offline jobs if the budget gets tight.
