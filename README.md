# Diabetic Retinopathy Screening — End-to-End ML Pipeline

A MobileNetV2 transfer-learning model that reads a colour **retina (fundus) photograph** and decides **DR**
(diabetic retinopathy, refer to an eye specialist) or **No_DR** (routine re-screen). It ships as a production-style
pipeline: data acquisition with duplicate detection, preprocessing, training, evaluation, a FastAPI service with a
monitoring dashboard, bulk upload, manual and automatic retraining, Docker scaling and Locust load testing.

| Resource | Link |
|---|---|
| Video demo | <https://youtu.be/Y-XLFJNFaKw> |
| Live app (UI) | <http://4.222.217.124/> (Azure VM, 2 API replicas behind nginx) · [API docs](http://4.222.217.124/docs) |
| API docs (Swagger) | `<live URL>/docs` |
| Notebook | [`notebook/retina_pipeline.ipynb`](notebook/retina_pipeline.ipynb) |
| Model file | [`models/retina_cnn.h5`](models/retina_cnn.h5) (served) · versions in [`models/`](models) |

## Project description

**Problem.** My [Intro to ML summative](https://github.com/Shumbusho43/SummativeML) predicted diabetes risk from a
cheap self-reported questionnaire (CDC BRFSS 2015, 21 features; best test ROC-AUC 0.817), because lab screening is
scarce in sub-Saharan Africa. This project is the **next step for the same patients**. Once someone is known to have
diabetes they need regular eye checks, because diabetic retinopathy is a leading cause of preventable blindness and
affects roughly a third of people with diabetes in Africa. Eye specialists who can grade retina photos are very scarce.
A model that flags DR on a photo taken by a nurse lets one specialist serve many more patients.

**Data.** [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection): 3,662 fundus
photographs from Aravind Eye Hospital (India), graded 0–4 by clinicians. We use the 224×224
[Hugging Face mirror](https://huggingface.co/datasets/bumbledeep/aptos) (MIT licence, no login needed). Grade 0 is
**No_DR**; grades 1–4 (mild, moderate, severe, proliferative) are **DR**.

APTOS has no patient IDs but contains **duplicate photos**, sometimes with different grades. `src/data_acquisition.py`
removes 128 byte-identical copies and groups 12 sets of re-saved copies by comparing the fine vessel pattern (unique
to an eye) and a colour thumbnail, so no copy of a training photo can reach the test set. Groups are then split,
stratified by class:

| Split | Share | No_DR | DR | Use |
|---|---:|---:|---:|---|
| train | 70% | 1,258 | 1,212 | training (10% held out for validation) |
| test | 20% | 359 | 347 | final evaluation only |
| incoming | 10% | 179 | 175 | simulated *new screening data* for the upload and retraining demo |

**Model.** MobileNetV2 pre-trained on ImageNet + GlobalAvgPool → Dropout(0.3) → Dense(1, sigmoid) = P(DR), input
160×160 RGB. Augmentation (flips, ±180° rotation, ±10% zoom, ±20% contrast) and scaling to [-1, 1] are layers inside
the model, so the API sends raw pixels. Training has two stages: the head on a frozen backbone (lr 1e-3), then
fine-tuning of the top 40 backbone layers with BatchNorm frozen (lr 1e-4). Both stages use early stopping and
ReduceLROnPlateau. A compact CNN trained from scratch was tried first and abandoned: 2,200 photos are too few
(49% validation accuracy after its first epoch, against 94% for the pre-trained backbone).

### Results on the duplicate-free test set (706 photos)

| Model | Accuracy | Precision | Recall (sensitivity) | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression on 8 hand-crafted features | 0.8782 | 0.8676 | 0.8876 | 0.8691 | 0.8775 | 0.9507 |
| MobileNetV2, frozen backbone (stage 1 only) | 0.9405 | 0.9552 | 0.9222 | 0.9582 | 0.9384 | 0.9851 |
| **MobileNetV2 fine-tuned, v1 (notebook training)** | **0.9688** | **0.9710** | **0.9654** | **0.9721** | **0.9682** | **0.9944** |
| MobileNetV2 v2 (retrained on 200 incoming photos, served) | 0.9618 | 0.9706 | 0.9510 | 0.9721 | 0.9607 | 0.9930 |

**Recall per DR grade (v1):** severe 100%, moderate 98.3%, proliferative 96.7%, mild 90.5%. 7 of the 12 missed DR
photos are mild, the least urgent grade, and only 2.8% of healthy eyes would be referred unnecessarily. Lowering the
threshold to 0.3 cuts missed DR from 12 to 8 at the cost of 19 instead of 10 unneeded referrals. The notebook also has
the confusion matrix, ROC and PR curves, training curves and misclassified examples.

v2 was promoted although it scores 0.7 points lower than v1, because the promotion gate allows a 1-point tolerance so
that new field data can be absorbed. Inference takes **~58 ms per photo on one CPU core** (~110 ms in a 1-CPU container
including HTTP).

### What the data says (feature interpretations)

1. **Class balance and grades.** After de-duplication the classes are balanced (49% DR), so accuracy is a fair
   headline metric. Moderate DR dominates; **mild DR** (9%) is rare and the subtlest grade.
2. **Bright lesions (the clinical signal).** The share of retina pixels at least 45% brighter than their surroundings
   (optic disc excluded) is a proxy for hard exudates. 17% of healthy photos show any, against 50% of DR photos, and
   the rate climbs from 28% (mild) to 56% (moderate) and 70% (severe). Mild DR shows tiny dark microaneurysms instead,
   which is why a single rule stops at AUC ≈ 0.76 and a CNN is needed.
3. **Colour.** The green channel carries the vessel and lesion contrast. DR photos are darker in green (median 71 vs
   83), partly from haemorrhages and partly from camera exposure. The overlap is large, so colour is a weak cue.
4. **Capture differences, a shortcut to avoid.** In 63% of healthy photos the retina is cropped at the frame's sides,
   against 25% of DR photos, and healthy photos are sharper. The two groups were photographed differently. Rotation and
   zoom augmentation and retraining on new clinics' photos keep the model from relying on framing.

## Pipeline

```
data_acquisition ─▶ preprocessing ─▶ model (train / evaluate / register) ─▶ FastAPI ─▶ dashboard UI
        ▲                                         ▲                            │
        └──────────── uploads (data/uploads) ─────┴──── retrain trigger ◀──────┘
```

| Stage | Code |
|---|---|
| Data acquisition (download, duplicate detection, split, demo samples) | [`src/data_acquisition.py`](src/data_acquisition.py) |
| Data processing (decode, resize, tf.data, feature extraction, dashboard stats) | [`src/preprocessing.py`](src/preprocessing.py) |
| Model creation, training, evaluation, versioning, **retraining** | [`src/model.py`](src/model.py) |
| Prediction (hot-reloading predictor, referral advice) | [`src/prediction.py`](src/prediction.py) |
| API + retrain triggers + monitoring store | [`api/main.py`](api/main.py), [`api/storage.py`](api/storage.py) |
| UI | [`api/static/`](api/static) |
| Load test | [`locust/`](locust) |

### Retraining and its triggers

`POST /upload` saves labelled photos (many files, or a `.zip` with `DR/` and `No_DR/` folders; `no dr`, `no-dr` etc.
also work) to `data/uploads/`. Retraining then:

1. combines the uploads with a **replay sample of 800 old training photos** so the model doesn't forget;
2. **fine-tunes the current model** at lr 2e-5 (5× below the fine-tuning stage) with early stopping;
3. evaluates the current model and the candidate on the same test set;
4. **promotes the candidate only if accuracy drops by no more than 1 point.** Every version is saved as
   `models/retina_cnn_vN.h5` and logged in `models/model_registry.json`;
5. moves the uploads into `data/train` (promoted) or `data/archive` (rejected).

Retraining can be triggered in three ways:

* **Manual:** the *Retrain model now* button, or `POST /retrain`.
* **Volume:** starts automatically when ≥ `AUTO_RETRAIN_THRESHOLD` (default 250) new photos are waiting.
* **Performance drift:** starts automatically when accuracy on the last 50 predictions that users confirmed falls
  below 85% (`POST /predict/{id}/feedback`).

Every API container hot-reloads the promoted model, and a file lock ensures only one retrain runs at a time.

### UI (served at `/`)

* **Overview:** live uptime counter, `/health` checks every 5 s with response times, model version, test accuracy,
  traffic per minute and per container, p50/p95 latency, live accuracy from confirmed labels, model version history.
* **Predict:** drag-and-drop one photo or click a sample the model has never seen; shows DR probability and a
  referral recommendation, and you can confirm the true label.
* **Data insights:** the four feature visualisations above with their interpretations, plus mean photos per class.
* **Upload & retrain:** bulk upload (images or zip), queue size vs. auto-trigger threshold, retrain button with live
  progress, retraining history (accuracy before → after, promoted/rejected).
* **Evaluate:** scores the live model on the held-out test set (confusion matrix, accuracy, precision, recall,
  specificity, F1, ROC-AUC, log loss) and charts the evaluation history across model versions.

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, uptime, model version, request counters |
| POST | `/predict` | one photo → label, probabilities, referral advice |
| POST | `/predict/{id}/feedback` | confirmed label (live accuracy and drift trigger) |
| POST | `/upload` | bulk upload of labelled photos / zip |
| POST | `/retrain` · GET `/retrain/status` · GET `/retrain/history` | retraining |
| POST | `/evaluate` · GET `/evaluate/history` | evaluation in production |
| GET | `/metrics/production` · `/model` · `/stats` | monitoring, versions, visualisation data |

## Flood request simulation (Locust)

[`locust/locustfile.py`](locust/locustfile.py) simulates clinic cameras. Each user posts a real fundus photo to
`/predict` (weight 10) and occasionally calls `/health` (weight 1), waiting 0.5–1.5 s between requests. The API ran in
Docker with **1 CPU per container** behind an nginx round-robin load balancer, on a MacBook Air M3 (8 cores given to
Docker; Locust ran on the same machine). Each run lasted 60 s.

Results for `/predict`:

| Containers | Users | Requests | Failures | Req/s | Avg (ms) | Median (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 1326 | 0 | 22.4 | 217 | 210 | 370 | 460 | 845 |
| 2 | 30 | 1521 | 0 | 25.7 | 73 | 58 | 140 | 210 | 435 |
| 4 | 30 | 1511 | 0 | 25.5 | 64 | 51 | 110 | 310 | 500 |
| 1 | 60 | 1270 | 0 | 21.5 | 1616 | 1600 | 2200 | 2300 | 2598 |
| 2 | 60 | 1385 | 0 | 23.4 | 1398 | 1400 | 2200 | 3000 | 3176 |
| 4 | 60 | 2126 | 0 | 36.0 | 535 | 470 | 1200 | 1600 | 1896 |
| 1 | 100 | 1266 | 0 | 21.4 | 3207 | 3400 | 3800 | 3800 | 3890 |
| 2 | 100 | 1769 | 0 | 29.9 | 2057 | 2100 | 3100 | 3400 | 3504 |
| 4 | 100 | 1994 | 0 | 33.7 | 1725 | 1800 | 2900 | 3200 | 3416 |

![latency vs containers](locust/results/latency.png)

**Interpretation.**

* **Every run completed with zero failures.** Requests queue instead of being dropped.
* **One container serves about 22 predictions/s** (one inference takes ~43 ms). At 30 users (~25 req/s offered) it is
  just over capacity: the median is 210 ms. **A second container absorbs the load**, cutting the median to 58 ms and
  p95 from 370 to 140 ms. A fourth adds little at this load because demand is already met.
* **At 60 users, four containers cut the median from 1.6 s to 0.47 s** and raise throughput from 21.5 to 36 req/s.
  At 100 users, throughput still rises (21 → 34 req/s) but every setup is saturated and queues of 2–3 s form.
* **Why four containers don't give 4 × 22 req/s here:** the containers all sit at 100% of their CPU quota but share one
  fanless laptop with 4 performance and 4 efficiency cores, which also runs Locust. Measured directly, four busy
  containers deliver ~12 req/s each instead of 22. On separate machines or cloud instances, capacity grows in proportion
  to the replica count: plan **one CPU per ~20 predictions/s** of peak traffic.

Two fixes came out of this test and are now in the code:

* **One TensorFlow thread per container** (`TF_NUM_INTRAOP_THREADS=1` in `docker-compose.yml`). TensorFlow started one
  thread per *host* core inside a 1-CPU container and was throttled for seconds at a time.
* **One inference at a time per process** (a lock in `Predictor`). Concurrent TensorFlow calls on one CPU collapsed
  throughput from 23.5 to 7.5 req/s with 16 clients; queued, it stays at 23 req/s.

nginx is also configured not to evict a replica that is merely slow (`max_fails=0`), and the benchmark script waits
until every replica is healthy before starting.

Reproduce: `bash locust/run_benchmark.sh 60 60s`. Interactive mode: `locust -f locust/locustfile.py --host http://localhost:8080`, then open http://localhost:8089.

## Setup

### 1. Local (Python 3.12)

```bash
git clone https://github.com/Shumbusho43/MachineLearningPipeLineSummative.git
cd MachineLearningPipeLineSummative
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

```bash
python -m src.data_acquisition          # downloads APTOS 2019 (250 MB) and builds the duplicate-aware split
```

```bash
uvicorn api.main:app --port 8000        # UI at http://localhost:8000, Swagger at /docs
```

The trained model is already in `models/`. To retrain from scratch, run the notebook or `python -m src.model`.
Run the tests with `pytest -q`.

### 2. Docker, several containers behind a load balancer

Docker Compose shares `data/` and `models/` with every replica, so download the data first (step 1).

```bash
docker compose up -d --build --scale api=3
```

```bash
docker compose restart lb               # nginx picks up the new replicas; UI at http://localhost:8080
```

### 3. Cloud deployment (Microsoft Azure)

**Live app: <http://4.222.217.124/>** (API docs: <http://4.222.217.124/docs>)

The app runs on an Azure virtual machine with the **same `docker compose` stack** as above: nginx in front of two API
replicas. Because data, models and the monitoring database sit on the VM's disk, retrained models and the evaluation
history survive restarts.

1. **Push this repository to GitHub.** The VM clones it from there; `models/` and `data/samples/` must be committed.
2. **Create the VM** (Azure Portal → *Virtual machines → Create*, Dev/Test): resource group `retina-rg`, image
   **Ubuntu Server 24.04 LTS (x64)**, size **Standard_B2s** (2 vCPU, 4 GB), SSH public key for user `azureuser`,
   inbound ports **SSH (22)** and **HTTP (80)**.
3. **Run the setup script on the VM:**

   ```bash
   ssh -i retina-vm_key.pem azureuser@<vm-ip>
   ```

   ```bash
   curl -fsSL https://raw.githubusercontent.com/Shumbusho43/MachineLearningPipeLineSummative/main/deploy/digitalocean_setup.sh -o setup.sh && sudo bash setup.sh
   ```

   [`deploy/digitalocean_setup.sh`](deploy/digitalocean_setup.sh) installs Docker, adds a 2 GB swap file, opens only
   SSH and HTTP in the firewall, clones the repo to `/opt/retina`, builds the image, downloads the dataset and builds
   the same split *inside* the container, starts 2 API replicas behind nginx on port 80, waits until every replica is
   healthy and prints the URL. The first run takes about 10 minutes. The same script also works on a DigitalOcean
   droplet or any other Ubuntu 24.04 server.
4. **Open `http://<vm-ip>/`.**

**Updating after a new commit:** run `sudo bash setup.sh` on the VM again. It pulls, rebuilds and restarts; the data
isn't downloaded again. **Scaling:** `sudo REPLICAS=3 bash setup.sh` (keep one replica per vCPU).
**Logs:** `cd /opt/retina && sudo docker compose logs -f api`. **When grading is over**, stop or delete the VM so it
stops using credit.

To demonstrate evaluation in production, open the **Evaluate** tab on the deployed URL and run an evaluation. Then
upload `data/samples/bulk_upload_demo.zip` (160 photos) in **Upload & retrain**, press **Retrain**, and evaluate again:
the evaluation log compares both versions.

Other hosts: the `Dockerfile` is self-contained (it downloads the data at build time), so it also runs on Google Cloud
Run or Azure Container Apps, and [`render.yaml`](render.yaml) deploys it on Render (needs a plan with ≥ 2 GB RAM).
Hugging Face Docker Spaces now require a paid plan.

## Limitations

APTOS photos come from one Indian hospital network. The data shows the two classes were photographed differently, and
African patients' retinas (more pigmented fundi) and local cameras will look different again. The model must be
validated on local photos before clinical use. The upload and retraining loop exists for exactly that.

## Repository layout

```
├── README.md
├── notebook/retina_pipeline.ipynb      # acquisition, EDA, preprocessing, training, evaluation, prediction, retraining (executed)
├── src/
│   ├── config.py  data_acquisition.py  preprocessing.py  model.py  prediction.py
├── api/
│   ├── main.py  storage.py  static/ (index.html, app.js, style.css)
├── data/
│   ├── train/  test/  incoming/         # created by src/data_acquisition.py (not committed)
│   └── samples/                         # demo photos + bulk_upload_demo.zip (committed)
├── models/
│   ├── retina_cnn.h5                    # served model
│   ├── retina_cnn_v1.h5  retina_cnn_v2.h5  model_registry.json
├── reports/dataset_stats.json           # data for the visualisations
├── locust/                              # locustfile, benchmark script, results
├── tests/test_api.py
├── deploy/digitalocean_setup.sh       # one-command server setup / update (Azure VM, DigitalOcean)
├── Dockerfile  docker-compose.yml  docker/nginx.conf  render.yaml
```
