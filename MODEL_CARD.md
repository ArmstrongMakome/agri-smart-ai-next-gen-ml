# Model card

**Project:** Agri-Smart AI  
**Team:** Next Gen-ML, University of Mpumalanga  
**Updated:** 7 December 2026

## Current status and intended use

The prototype and model-development code are implemented. We have not yet trained or evaluated the maize disease classifier, and no trained weights are included. The sample leaves in the app produce fixed, labelled demonstration results.

The intended task is preliminary screening of a single maize leaf photograph for healthy-looking condition, common rust, northern leaf blight or grey leaf spot. Results should help farmers and extension officers discuss a possible problem. The system is not intended for definitive diagnosis, pesticide prescriptions, yield forecasting or autonomous treatment decisions.

## Model design

The planned classifier uses MobileNetV2 with ImageNet transfer learning. This follows the proposal's aim of using a lightweight model and a relatively small labelled dataset. The architecture and training procedure are implemented in `ml/train.py`.

| Component | Setting |
| --- | --- |
| Backbone | MobileNetV2, initialized with ImageNet weights when training starts |
| Classification head | Global average pooling, dropout 0.25 and a four-class softmax layer |
| Input | One RGB image, 224 × 224 pixels, float32 values from 0 to 255 |
| Preprocessing | Correct EXIF orientation, convert to RGB and resize with bilinear interpolation |
| Normalisation | Rescale to −1…1 inside the model |
| Output order | `healthy`, `common_rust`, `northern_leaf_blight`, `grey_leaf_spot` |
| Initial training | Frozen backbone; default maximum of 8 epochs; Adam learning rate 0.001 |
| Optional fine tuning | Final backbone layers; default maximum of 5 epochs; learning rate 0.00001; batch-normalisation layers stay frozen |
| Reproducibility | Default seed 42, batch size 16, model and split-manifest hashes |

The API expects `models/maize.keras` and `models/metadata.json`. It checks the metadata, class order and model shapes. If a compatible model is missing, the API reports that it is unavailable and returns no disease label.

## Data and model selection

The [data card](DATA_CARD.md) explains the proposed sources and unresolved class coverage. A reviewed four-class corpus must be prepared before training.

The code groups related images before making custom data splits. Augmentation is used only in training. Early stopping uses validation loss, and a validation-loss comparison selects between the frozen and fine-tuned stages. The test set is evaluated after that selection; it is not used for fitting or choosing thresholds.

When reporting an upstream benchmark result, its original test set must be preserved. The custom splitting script does not do that automatically.

## Prediction handling

The API accepts a condition label when the highest softmax score is at least **0.70** and its margin over the second score is at least **0.15**. Lower-scoring results return `uncertain` without a disease label. Basic size or brightness failures return `retake`.

These thresholds are initial settings, not validated confidence limits. A softmax score does not establish the probability of a correct diagnosis. The four-class model could still confidently misclassify another crop, an unsupported disease, mixed infection or non-disease stress. The user's maize confirmation is not an automated crop check.

## Evaluation

| Evidence | Status |
| --- | --- |
| Held-out accuracy, per-class precision/recall/F1, macro F1 and confusion matrix | Not yet measured on disease data |
| Proposed success target | Macro F1 of at least 0.80 |
| Prediction coverage, calibration and unsupported-input performance | Not yet evaluated |
| South African field validation | Pending |
| Farmer/adviser feedback | Planned with 5–10 participants |

The preparation, metrics and API components have been checked with software tests: 17 Python tests and 7 JavaScript tests passed. Those tests use synthetic images and a fixed test runtime. They do not measure disease-classification performance. The training script has been syntax checked, but the full TensorFlow training run has not been carried out.

After training, the evaluation record should include `metrics.json`, `test_predictions.csv`, training history and the model/split hashes. Both overall scores and accepted-prediction coverage should be reported, alongside per-class errors and any target that was missed.

## Guidance, privacy and follow-up

The app provides general follow-up information and encourages extension assessment when symptoms are unclear, persistent or spreading. Symptom descriptions link to University of Minnesota Extension. Their applicability needs review by South African agricultural experts before field use.

Demo photos stay in the browser. Real uploads require consent and are processed in memory by the supplied API. Saved summaries contain text rather than photos or location. The feedback function downloads a report; a team-reviewed reporting channel still needs to be established.

The next model review should follow dataset curation and the first held-out evaluation. Local field testing, accessibility checks and adviser review are needed before a farmer pilot.

## References

- Next Gen-ML (2026), *Agri-Smart AI: Smart Crop Disease Detection and Agricultural Advisory System*, project proposal, 5 December.
- [TensorFlow: Transfer learning and fine-tuning](https://www.tensorflow.org/tutorials/images/transfer_learning).
- [Keras: MobileNet applications](https://keras.io/api/applications/mobilenet/).
