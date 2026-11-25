# What Claude needs from you

Everything below is a one-time setup, about 30 to 45 minutes in total, mostly waiting on web
pages. After that, Claude builds and runs the project on its own and only comes back to you for
the few decisions listed at the end.

**Rule for all tokens:** you paste them yourself, using the commands below. Never paste a token
into the chat. Claude's scripts read them from where you put them, without Claude seeing them.

---

## 1. Start the GPU quota request first (it can take days)

New Google Cloud projects are not allowed any GPUs until you ask.

1. Create or choose a Google Cloud project with billing set up on your credits.
   Note its **project ID** (for example `quantjudge-123456`).
2. Open **IAM & Admin → Quotas & system limits** in that project and request:
   - **GPUs (all regions)**: 2
   - **NVIDIA L4 GPUs**, region **us-central1**: 2
3. Optional but recommended: **Billing → Budgets & alerts**, create a $100 budget with email
   alerts, so you are warned if anything runs away.

Tell Claude the project ID. You will get an email when the quota is approved.

## 2. Log in to Google Cloud on this Mac

Claude can install the Google Cloud CLI for you; the login must be you.

```bash
brew install --cask gcloud-cli
```
```bash
gcloud auth login
```
```bash
gcloud auth application-default login
```
```bash
gcloud config set project YOUR_PROJECT_ID
```

Each login opens a browser page; sign in with the Google account that owns the project.

## 3. Approve what Claude will create in your Google Cloud project

Reply "approved" to this list (one approval covers all of it):

- Two GPU virtual machines (`qj-serve`, `qj-pipeline`), one L4 GPU each, in us-central1.
  They stay stopped except while working, and shut themselves down when idle.
- Three service accounts (machine identities with only the permissions they need):
  `qj-serve`, `qj-pipeline`, `qj-github`.
- A trust link that lets GitHub Actions in `rayanelghazzi/quantjudge` (and only that repo) start
  the pipeline machine, with no stored keys.
- A container image registry, and empty secret slots for the tokens below.
- Spending up to **$100** without asking you again. Expected total: about $45 to $55.

✅ Approved and done (2026-11-25), apart from the two GPU machines, which wait for the quota.

## 4. Approve the MLflow server and storage bucket

DagsHub refused the sign-up, so experiment tracking and data storage move into your Google Cloud
project. Reply "approved" to:

- One small always-on machine without a GPU (`qj-mlflow`) running the MLflow server. It starts
  on the free-tier size (`e2-micro`, $0); if that is too small, `e2-small` (about $13 a month,
  under $7 for the project).
- One Cloud Storage bucket (`quantjudge-555719984034`) for data versions, model files and
  results. A few GB, well under $1.
- A firewall rule so these machines accept SSH only through Google's secure tunnel, and the
  MLflow port only from your other project machines. Nothing is open to the internet.

Nothing to set up on your side: no account, no token. Teammates who want to browse MLflow need to
be added to the Google Cloud project.

✅ Approved and done (2026-11-25). The default rules that opened SSH and Remote Desktop to the
internet were deleted. To browse MLflow, run this and open http://localhost:5000:

```bash
gcloud compute ssh qj-mlflow --zone us-central1-a --tunnel-through-iap -- -N -L 5000:localhost:5000
```

## 5. Create one GitHub token (so the system can start a retrain on its own)

1. GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens →
   Generate new token**.
2. Name: `quantjudge-dispatch`. Expiration: 30 days.
   **Repository access:** only `rayanelghazzi/quantjudge`.
   **Permissions:** Contents → Read and write. Nothing else.
3. Copy the token, then:

   ```bash
   pbpaste | gcloud secrets versions add github-dispatch-token --data-file=-
   ```

✅ Done (2026-11-25). The token expires after 30 days; renew it the same way if the project runs
longer.

## 6. Tell Claude how to handle git

✅ Decided: commit and push to `main` at the end of each phase.

## 7. Resubmit the GPU quota request (on or after November 27)

Google asked new projects to wait 48 hours. Request **1** GPU in each of the two quotas from
step 1 (not 2): a second rejection would mean another wait, and the plan works with one GPU.

## Not needed

- **Hugging Face token:** every model we use is public. Only needed if downloads get
  rate-limited; Claude will ask then.
- **Teaching Labs access:** everything runs on Google Cloud.
- **DagsHub:** replaced by MLflow and storage in your Google Cloud project (step 4).
- **Any GitHub Actions secrets:** GitHub reaches Google Cloud through the trust link in step 3.

---

## Later: the only times Claude will come back to you

- A step and its backup plan both fail (for example, the quantized model cannot be served at all).
- Spending would go over $100.
- Anything would be made public or shared: making the GitHub repo public, or adding your
  teammates to the GitHub repo or the Google Cloud project. You do these yourself when you are
  ready.
- At the end: a short summary, the results tables, and how to run the demo.
