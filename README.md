# Agri-Smart AI

A maize leaf screening and agricultural advisory prototype for smallholder farmers in South Africa.

**Team:** Next Gen-ML — Armstrong Makome and Precious  
**Institution:** University of Mpumalanga, Pretoria Cohort  
**Project:** AI Research Foundations Capstone, 2026

## About the project

Smallholder farmers may struggle to identify crop diseases early or get advice from an extension officer when they need it. Agri-Smart AI explores a simple first step: photograph a maize leaf, receive preliminary information and use it to decide what to discuss with an adviser.

The proposed classifier covers four conditions: healthy-looking leaves, common rust, northern leaf blight and grey leaf spot. The current version demonstrates the user journey. Model training and evaluation are still pending, so the sample results are fixed examples rather than predictions from a trained model.

## Project files

| File or folder | Purpose |
| --- | --- |
| [DATA_CARD.md](DATA_CARD.md) | Data sources, label coverage, preparation and limitations |
| [MODEL_CARD.md](MODEL_CARD.md) | Model design, evaluation plan and current status |
| [ml/prepare_data.py](ml/prepare_data.py) | Validate images and prepare grouped data splits |
| [ml/train.py](ml/train.py) | Train MobileNetV2 and evaluate the selected model |
| [ml/evaluate.py](ml/evaluate.py) | Calculate classification metrics and prediction coverage |
| [backend/app.py](backend/app.py) | Serve the app and prediction API |
| [dist/index.html](dist/index.html) | Web interface |
| [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) | Full setup and training instructions |
| [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) | Software checks and remaining testing |

## Run locally

Use Python 3.11 or 3.12. Open PowerShell in this folder and run each command separately:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Keep PowerShell open while using the app; press **Ctrl+C** to stop the server. Instructions for macOS and Linux are in the [implementation notes](docs/IMPLEMENTATION.md).

## What the prototype does

- Accepts photos from a device, by drag and drop, or through the camera where supported.
- Checks file type, size, dimensions and basic brightness.
- Demonstrates the four supported conditions and an uncertain result.
- Provides general follow-up guidance and links to extension resources.
- Saves or downloads text summaries without storing the photo or location.
- Connects to a compatible prediction service once trained weights are available.

To try it, choose **Common rust** under the sample leaves and select **Explore this sample**. You can then save the summary and reopen it under **Saved checks**. Uploading your own image currently checks photo readiness; classification becomes available after a trained model is connected.

## Work still needed

The main task is to prepare a suitable four-class dataset. PlantDoc is close to the intended disease coverage, but its published maize classes lack healthy examples and its broader blight/rust labels need review. KaraAgro's main categories differ from the proposed disease scope. The [data card](DATA_CARD.md) records these gaps.

After resolving them, the next steps are to train MobileNetV2, report held-out results and test the system on local field photographs. The proposal's macro-F1 target is **at least 0.80**; it has not yet been measured. We also plan to review the guidance with agricultural experts and gather feedback from 5–10 farmers or advisers.

The tool provides preliminary information. It does not confirm a diagnosis, prescribe pesticides or make treatment decisions for a farmer. English is implemented; local-language support remains future work.

The package contains Python scripts, documentation and educational illustrations. Training images, trained weights and the Python environment are not included. See [SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md) for publishing the repository.
