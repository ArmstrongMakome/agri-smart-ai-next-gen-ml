# Verification record

## Software checks

The recorded test run passed **17 Python tests and 7 JavaScript tests**. Python/JavaScript syntax checks, SVG parsing, local resource links and ZIP integrity were also checked.

| Area | Checks covered |
| --- | --- |
| Images | Supported bytes and formats, dimensions, brightness, EXIF orientation and animation rejection |
| API | Missing model, crop confirmation, upload limit, photo readiness and response handling |
| Predictions | Class mapping, invalid scores and uncertain results without a disease label |
| Data preparation | Group separation, copied files and class coverage in each split |
| Evaluation | Classification metrics and accepted-prediction coverage |
| Frontend contracts | Service origins, response validation and text-only saved summaries |

The tests use synthetic colour images and a fixed test runtime. They verify software behaviour rather than crop-disease accuracy. See [the implementation notes](IMPLEMENTATION.md) for the commands.

## Manual check

The prototype was run locally on Windows and its interface was shown in a screenshot. A complete browser-flow test and checks on target phones have not been completed.

## Remaining validation

The TensorFlow training run and evaluation on real disease photographs are pending. Local field performance, low-connectivity use and usability with farmers or advisers have not been assessed. Agricultural experts also need to review the guidance before a pilot.

The intended data and model evaluation are described in [DATA_CARD.md](../DATA_CARD.md) and [MODEL_CARD.md](../MODEL_CARD.md).
