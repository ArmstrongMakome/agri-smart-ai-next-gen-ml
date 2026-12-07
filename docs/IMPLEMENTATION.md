# Setup and implementation notes

The repository contains a browser interface, a FastAPI service and Python scripts for data preparation, training and evaluation. The service runs the demonstration without TensorFlow. Real predictions require the ML dependencies and trained model files.

## Local setup

Use Python 3.11 or 3.12. Run commands from the project root, alongside `requirements.txt`.

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Ctrl+C stops the server. The following training commands use `python` for readability; on Windows, use `.\.venv\Scripts\python.exe`, or activate the environment first.

## Prepare the images

Read the [data card](../DATA_CARD.md) before collecting or relabelling images. The four required folders inside `curated/` are:

| Folder | Label |
| --- | --- |
| `healthy/` | 0 |
| `common_rust/` | 1 |
| `northern_leaf_blight/` | 2 |
| `grey_leaf_spot/` | 3 |

Prepare a `groups.csv` file with one row per image. Related images share a group ID:

```csv
relative_path,group_id
healthy/photo-a.jpg,plant-a
healthy/photo-b.jpg,plant-a
common_rust/photo-c.jpg,plant-b
```

These rows show the format only. Replace them with the real paths and reviewed group IDs. Grouping should account for the same source photograph, leaf, plant or visit as appropriate. Exact-image hashes alone do not detect all related images.

Install the ML dependencies and prepare the custom split:

```bash
python -m pip install -r requirements-ml.txt
python -m ml.prepare_data --input curated --output data --groups groups.csv
```

The script checks supported images, removes exact pixel duplicates and rejects identical images with conflicting labels. It creates `train.csv`, `val.csv`, `test.csv` and `data_report.json`, aiming for approximately 70%/15%/15% while keeping groups separate. Each split must contain every class. Ten unique images per class is the code's minimum for a technical run, not an adequate research sample target.

Use a fresh output path for each prepared version. The script will not overwrite an existing data directory. For an upstream benchmark comparison, preserve its test set separately; this custom splitter does not retain upstream split membership automatically.

## Train and evaluate

Once the data and label mappings have been reviewed:

```bash
python -m ml.train --data data --output models --epochs 8 --fine-tune-epochs 5
```

The first run downloads ImageNet weights. Image decoding is shared with the API. The saved model accepts raw RGB values from 0 to 255 and includes the MobileNet rescaling, so the API must not normalise the image again.

The validation set selects the training stage. The selected model is then evaluated on the test set. The output directory contains:

| Output | Contents |
| --- | --- |
| `maize.keras` | Selected model with preprocessing |
| `metadata.json` | Class order, model version, artifact hash and split hashes |
| `metrics.json` | Accuracy, macro F1, class metrics, confusion matrix and accepted-prediction coverage |
| `history.json` | Training and validation history |
| `test_predictions.csv` | Per-image test predictions and scores |

Keep these files with the run record and update the [model card](../MODEL_CARD.md) with the results. Training has not yet been completed for this project version.

## Connect the model

Place `maize.keras` and `metadata.json` in `models/`, install `requirements-ml.txt` in the service environment and restart Uvicorn. Alternatively, set `AGRI_MODEL_DIR` to the artifact directory. A compatible model makes `/api/health` report `model_ready: true`.

If the API is hosted separately, allow the exact frontend origin through `AGRI_ALLOWED_ORIGINS`. In the app, open **The project → Developer setup**, enter the trusted HTTPS service origin, then test the connection. The app requests consent before each photo upload. Running the API and frontend together locally avoids cross-origin setup.

The development command binds to localhost. Authentication, rate limits and hosting/logging review are still needed for a public service.

## API contract

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Service identity, model availability, version and class order |
| `GET /api/conditions` | Condition descriptions and follow-up guidance |
| `POST /api/predict` | Check a photo using the connected model |

Prediction requests contain raw JPEG, PNG or WebP bytes, with the matching `Content-Type` and `X-Maize-Confirmed: true` headers. They are not multipart requests. The service limits image content to 10 MB and accepts still images up to 25 megapixels.

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H 'Content-Type: image/jpeg' \
  -H 'X-Maize-Confirmed: true' \
  --data-binary @leaf.jpg
```

The service returns `prediction`, `uncertain` or `retake`. A missing model returns HTTP 503. The app validates the response before displaying a condition. Model scores and rejection thresholds are described in the model card.

## Run the software checks

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
node --test tests/frontend.test.mjs
```

Use Node 20 or later for the JavaScript tests. These tests do not require TensorFlow.

To rebuild the source download used by the app, run `python scripts/package_source.py`. It includes the code and cards, excluding datasets, weights, local environments and the archive itself.
