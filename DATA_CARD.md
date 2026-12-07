# Data card

**Project:** Agri-Smart AI  
**Team:** Next Gen-ML, University of Mpumalanga  
**Updated:** 7 December 2026

## Purpose and current status

We plan to use labelled maize leaf photographs to train a classifier for healthy-looking leaves, common rust, northern leaf blight and grey leaf spot. The intended users are smallholder farmers and agricultural extension officers in South Africa.

Data acquisition and curation are not yet complete. No real maize disease images have been used for training in this implementation, and no training, validation or test manifests have been produced. The proposal aims for approximately **700 labelled images in total**. The final count and class balance will be recorded after the files have been acquired and checked.

The four SVG leaves in the app are illustrations for the demonstration. The software tests use synthetic colour images to check image processing and API behaviour. Neither is disease-training data.

## Dataset sources under consideration

| Source | Relevant coverage | Gap for this project |
| --- | --- | --- |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | Corn blight, corn grey leaf spot and corn rust | The published class list lacks healthy maize. The blight and rust labels need review before mapping to the specific diseases in our schema. |
| [KaraAgro AI Maize](https://datasetninja.com/kara-agro-ai-maize) | Healthy maize, maize streak disease and fall armyworm-related categories, with bounding boxes | Its disease categories do not match the three diseases proposed for this classifier. |

The PlantDoc paper reports 2,598 original images across 13 plant species. Its repository identifies the available classification data as Cropped-PlantDoc. Original image totals and cropped-leaf counts must be recorded separately. These published figures are not counts of images selected for this project.

PlantDoc's repository states **CC BY 4.0**. Dataset Ninja lists **CC0 1.0** for KaraAgro and links to the [original release](https://doi.org/10.7910/DVN/CXUMDS). The exact release, file terms and attribution requirements will be checked when data is acquired. No acquired version or archive checksum is recorded yet.

## Label schema

The training code and API use this fixed order:

| ID | Class | Review needed |
| --- | --- | --- |
| 0 | `healthy` | Obtain suitable healthy examples and define the inclusion criteria. |
| 1 | `common_rust` | Confirm that source rust labels refer to common rust. |
| 2 | `northern_leaf_blight` | Confirm the blight subtype before assigning this label. |
| 3 | `grey_leaf_spot` | Review the source labels and image quality. |

Uncertain labels, mixed infections, other crops and unsupported conditions need a documented exclusion or separate evaluation policy. A broad source folder name is not enough to establish a narrower disease label.

Using healthy leaves from one dataset and diseased leaves from another could introduce a source bias: the classifier might learn background or camera differences. The selected data should include comparable conditions across classes, with results also examined by source.

## Preparation and splitting

The planned preparation process is to:

1. Verify the download, record its source/version and checksum, and inspect the files and labels.
2. Review unclear examples and keep a record of exclusions or corrected labels.
3. Identify duplicates and group related images, including images of the same leaf, plant, original photograph or field visit.
4. Create and freeze the training, validation and test manifests before training.

`ml/prepare_data.py` checks supported formats, dimensions and basic brightness. It removes exact pixel duplicates and rejects identical images with conflicting labels. It cannot establish disease correctness or find every near-duplicate, so a reviewed `groups.csv` is needed.

The custom splitter aims for approximately 70% training, 15% validation and 15% test, depending on group sizes. Related groups remain in one split. If reporting performance against an existing benchmark, its original test set must remain untouched; this script does not preserve upstream split membership automatically. Augmentation is applied during training only.

## Representation and privacy

The available source descriptions do not establish coverage of South African maize varieties, local disease patterns, early symptoms, mixed conditions or common field-photography conditions. Independent local images will be needed to assess that gap.

No personal farmer information or precise farm locations are included in this repository. Newly collected photos will need appropriate permission, and personal identifiers should be kept out of public filenames and manifests.

In demo mode, photos stay in the browser. A real check requires consent before a resized JPEG is sent to a configured prediction service. The supplied API processes image bytes in memory without saving them. Hosting and logging settings will need a separate review before field deployment.

## Records to add after curation

This card will be updated with the selected dataset version, checksum, class counts, exclusions, label review, grouping decisions and split hashes. These records will distinguish the data actually used from the sources' published totals.

## References

- Singh et al. (2020), [PlantDoc: A Dataset for Visual Plant Disease Detection](https://arxiv.org/abs/1911.10317).
- [PlantDoc repository and licence](https://github.com/pratikkayal/PlantDoc-Dataset).
- [KaraAgro AI Maize listing](https://datasetninja.com/kara-agro-ai-maize) and [original dataset reference](https://doi.org/10.7910/DVN/CXUMDS).

Source descriptions reviewed 7 December 2026.
