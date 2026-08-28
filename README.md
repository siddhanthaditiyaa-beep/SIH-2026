# NetForecast — SIH26153: AI-Based Network Attack Forecasting

A working prototype: real, multi-day CICIDS2017 traffic data, a trained
multi-class forecasting model that predicts WHICH attack type is coming
(not just yes/no), a FastAPI backend serving live predictions over
WebSocket, and a dashboard with explainability, a traditional-IDS
comparison, and alert flash/sound.

## What this actually does

Given a short window of recent traffic statistics, the model predicts
**which attack type (if any) is likely in the next window** — not whether
one is happening right now. That's the forecasting angle behind SIH26153.

## Data: real, chronologically-ordered, multi-day CICIDS2017 traffic

Trained across three real captures from CICIDS2017 (Canadian Institute for
Cybersecurity, UNB):

| Capture | Attack types |
|---|---|
| Wednesday-workingHours | DoS Hulk, DoS GoldenEye, DoS Slowloris, DoS Slowhttptest |
| Friday-Afternoon-PortScan | Port Scan (reconnaissance) |
| Friday-Afternoon-DDos | DDoS flood |

**Important nuance, worth knowing if judges ask**: the public
"MachineLearningCSV" release of CICIDS2017 strips out Flow ID, source/dest
IP, and timestamp columns (privacy reasons) — no explicit timestamp column.
*However*, we verified row order in each file is genuinely chronological:
attack labels appear in clean, growing/shrinking blocks (not scattered
randomly) — exactly what you'd expect from CICFlowMeter processing a single
continuous capture in order. We checked this on the actual label
distribution before trusting it (see `data/build_multiday.py` docstring),
not assumed it.

**A real discovery worth highlighting to judges**: in the Wednesday
capture, the slow-rate attacks (Slowloris, Slowhttptest) genuinely occur
*before* the massive Hulk flood in the actual timeline — a real documented
attack progression, not something we constructed. That's the basis for our
live demo replay.

Each file is windowed independently (chronology never crosses file
boundaries) with a strict **time-based split per file** (train = earliest
70%, val = next 15%) before combining across files — never random-shuffled,
since that would leak future information into training.

## Model: multi-class attack-type forecaster

One XGBoost model predicts one of 7 classes per window: `BENIGN`, `DDoS`,
`PortScan`, `DoS Hulk`, `DoS GoldenEye`, `DoS slowloris`, `DoS Slowhttptest`.
The displayed "risk score" is `1 − P(BENIGN)`.

**Same-day held-out validation** (classes with held-out examples —
BENIGN/DDoS/PortScan; see honest caveat below):
- Accuracy: 99.0%, Precision: 99.0%, Recall: 99.0%

**Honest caveat**: Wednesday's chronological split placed almost all of its
DoS Hulk/GoldenEye/Slowloris/Slowhttptest examples in the *training*
portion of that file (they're concentrated early in the capture), so those
four classes have zero held-out validation examples in this particular
split. We didn't paper over this — `model/multiclass_metrics.json` states
it explicitly, and it's why we ran a separate, harder test:

**Cross-day generalization check** (train on Wednesday's DoS attacks ONLY,
test on Friday's PortScan/DDoS — attack types the model never saw in
training):
- Precision: 87.7%, Recall: 73.6%, ROC-AUC: 0.919

This is a genuinely strong result *because* it's hard — it's evidence the
model learned real "something bad is building up" signal, not just
memorized one attack's specific byte pattern. Both numbers are shown
separately (not blended) in the dashboard's metrics bar and are worth
explaining this way if judges ask about validation methodology — it shows
rigor, not just a cherry-picked headline number.

## Earlier iterations — kept for reference

Two earlier attempts are still in the repo as a record of the process:

1. **NSL-KDD** (`data/build_dataset.py`, `build_scenarios.py`,
   `model/train_model.py`): NSL-KDD has no usable temporal ordering at all
   (row-order-as-time scored ~0.52 AUC, random). Worked around by
   constructing realistic attack *scenarios* from real feature
   distributions.
2. **Single-file CICIDS2017** (`data/build_cicids.py`,
   `model/train_cicids_model.py`): first real chronological data, binary
   attack/no-attack only, single file (Friday PortScan). Superseded by the
   multi-day, multi-class pipeline described above.

If asked, this progression ("we validated the approach, then strengthened
the data, then strengthened the model") is a good story, not something to
hide.

## Project structure

```
data/
  build_multiday.py        CURRENT pipeline: multi-file, multi-class windows + cross-day split
  multi_train_windows.csv / multi_val_windows.csv   combined training data (3 captures)
  crossday_train_wed.csv / crossday_test_fri.csv    cross-day generalization check data
  demo_windows.csv          live demo replay (Wednesday's calm→Slowloris→Hulk story)
  build_cicids.py, build_dataset.py, build_scenarios.py   earlier iterations (see above)

model/
  train_multiday_model.py  trains the CURRENT multi-class model
  crossday_check.py        runs the cross-day generalization check
  multiclass_model.json    trained model (native XGBoost format — portable across versions/OSes)
  multiclass_features.json, multiclass_labels.json, multiclass_baseline.json
  multiclass_metrics.json, crossday_metrics.json
  train_model.py, train_cicids_model.py   earlier iterations (see above)

backend/
  main.py                  FastAPI app: /health, /metrics, /ws/replay (WebSocket)
  requirements.txt

frontend/
  index.html                dashboard (vanilla JS + Chart.js, no build step, works offline)
  chart.umd.js               vendored Chart.js
```

## Dashboard features

- **Alert History (scrollable, click-to-expand)**: every distinct threat detected during
  the replay is logged as a collapsed row (time, attack type, risk %) in a running list,
  newest on top. A new row is added when an alert starts, or when the predicted attack
  type changes mid-alert (e.g. Slowloris → Slowhttptest → Hulk are logged as 3 separate
  entries, matching the real attack progression) — not one row per window, which would
  create hundreds of duplicate entries during a sustained attack. Click any row to expand
  it in place and see the full confidence, recommended action, and explainability reasons
  for that specific alert — solves the demo problem where only the single latest alert
  was visible and older ones scrolled past unseen.
- **Multi-attack-type alerts**: real ML predictions (Port Scan, DDoS, DoS
  Hulk, DoS GoldenEye, Slowloris, Slowhttptest), each with its own specific
  recommended mitigation.
- **Explainability**: every alert shows the top 2-3 traffic signals that
  actually drove that specific prediction (XGBoost's native per-prediction
  contribution scores, not a generic global importance list), each with
  the current value vs. what's normal for calm traffic.
- **Traditional-IDS comparison line**: a second, dashed line on the chart
  shows when a detect-only system would fire (only once the window is
  already majority-attack — zero lead time by construction) right next to
  our forecast line, so the lead-time advantage is visible, not just
  asserted. In the live demo (Wednesday's Slowloris buildup), you can see
  our orange line rise and fall several seconds before the dashed line —
  a real, measured lead, tracked live in the "Our Lead vs Traditional IDS"
  stat.
- **Alert flash + sound**: the dashboard border flashes red and plays a
  short tone (toggleable) when a new alert fires.
- **Network path visualization**: External Traffic → NetForecast Guard →
  Protected Network diagram that lights up red with an animated pulse
  during a forecast alert.

## How to run it

### 1. Backend

```bash
cd backend
pip install -r requirements.txt
python3 -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Verify: `http://localhost:8000/health` should show `{"status":"ok",...}`.

### 2. Frontend

```bash
cd frontend
python3 -m http.server 5500
```

Open `http://localhost:5500/index.html`, pick a replay speed, click
**Start Replay**. Watch for the Slowloris/Slowhttptest alerts (~window
1000-1200) before the sustained Hulk flood takes over — that's the real
precursor pattern from the actual capture.

## Troubleshooting

**`XGBoostError: input stream corrupted` when starting the backend**
Model saved with `joblib`/pickle and loaded with a different `xgboost`
version than trained with. Fixed here: model is saved in XGBoost's own
native format and loaded via `XGBClassifier().load_model(...)`.

**`pip`/`python3` not recognized on Windows**
Use `py -m pip ...` and `py -m uvicorn ...` — Windows often only registers
the `py` launcher.

**Python version too new and a package fails to install**
Very new Python releases sometimes lack prebuilt wheels for libraries like
`xgboost`. Add `--pre` to the pip install, or use Python 3.11/3.12 instead.

## Regenerating everything from scratch

You'll need the three raw CICIDS2017 files (from the `MachineLearningCSV`
download at https://www.unb.ca/cic/datasets/ids-2017.html) placed wherever
`DATA_ROOT` in `data/build_multiday.py` points.

```bash
cd data && python3 build_multiday.py
cd ../model && python3 train_multiday_model.py && python3 crossday_check.py
```

## Where to take this next (good talking points for judges)

- **More days/attack types**: Monday, Tuesday, and Thursday captures
  (brute force, web attacks, infiltration) aren't used yet — same pipeline
  would extend directly.
- **LSTM/GRU model**: current model is XGBoost on aggregate window features
  (fast, explainable, easy to defend in Q&A). A sequence model could
  capture longer-range buildup patterns.
- **Live packet capture**: replace the replay script with a real
  NetFlow/sFlow or `tshark` feed — feature-extraction and model-serving
  code wouldn't need to change, only the data source.
- **Full cross-day matrix**: we tested Wednesday→Friday; testing every
  day-pair combination would give a fuller generalization picture.
