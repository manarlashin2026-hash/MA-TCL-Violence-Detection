# Experiment protocol, fixed on 23 December 2026 before any run

Paper: Access-2026-52758, "Explicit Temporal Contact Modeling for Violence Detection in Surveillance Video"

## Questions and which reviewer comment each answers

| # | Question | Experiment | Comment |
|---|---|---|---|
| 1 | Do the results hold when the test set plays no part in training? | Validation clips taken from the 1,594 training clips, grouped by source video. The epoch is chosen on validation macro-F1. The test set is read once, after training. | R1-1, R2 |
| 2 | Is p_t proximity? | People are detected (YOLO11x-pose) and the gap between them is measured in body heights. Compared with the paper's p_t and with motion alone. 150 random frames are also judged blind by a person. | R1-2 |
| 3 | Does attention do anything? | Segment fusion: 8 temporal tokens per stream, so weights differ from one. Compared with the submitted single-token fusion. | R1-3 |
| 4 | Is the effect larger than seed noise? | 10 seeds for each of 7 models, paired by seed. | R1-4, R2 |
| 5 | Are results reported consistently? | One rule everywhere: the epoch chosen on validation. SC-Fight-300 uses 5-fold cross-validation, so all 300 clips are tested instead of 60. Last-epoch accuracy is listed beside it. | R1-7 |
| 6 | Do the hand-set weights and thresholds matter? | w_e, w_v, w_h, tau_p, tau_m and the contact threshold varied by 25% and 50%. | R1-5, R1-8 |
| 7 | What does it cost? | Milliseconds per clip for each part. | Limitations section |

## Models

| Name | Fusion | Descriptor |
|---|---|---|
| P-none | single token | zeros (backbone only) |
| P-orig | single token | paper's TCL (the submitted model) |
| P-motion | single token | paper's TCL with the proximity term removed |
| P-contact | single token | TCL with person-based contact |
| S-none | 8 segments | zeros |
| S-motion | 8 segments | motion only |
| S-contact | 8 segments | person-based contact (proposed revision) |

The training recipe is the submitted one: AdamW 5e-5, weight decay 0.03, cosine restarts (12 epochs), class weights 1.5/1.0, label smoothing 0.2, batch 4, at most 40 epochs, patience 10, last 3 encoder blocks trained. The output of the 9 frozen blocks is computed once and stored; the code checks that this leaves the backbone output unchanged.

## Decisions fixed in advance

- **Primary outcome:** test macro-F1, S-contact minus S-none, 10 paired seeds.
- **Secondary comparisons** (Holm-corrected): S-contact vs S-motion, S-contact vs P-none, P-contact vs P-none, P-contact vs P-motion, P-orig vs P-none, P-orig vs P-motion, S-none vs P-none.
- **Also reported:** specificity, false alarms, recall, ROC-AUC, false-positive rate at 85% recall. Confidence intervals resample seeds and test source videos together.
- **Contact definition:** six candidates (box gap, key-point gap, or box gap held for one sampled frame because grappling people are often detected as one; each with whole-frame or local motion) are compared on training clips only, by grouped 5-fold cross-validation of a linear classifier. The best one is locked before training starts.
- **Contact threshold:** a gap below 0.4 body heights, about an arm's length. Set in advance, not tuned.
- **Training clips that are exact copies of test clips are removed.** The test set is left complete, and results without near-duplicates are listed beside the main ones.
- All seeds and all models are reported, whatever the outcome. Runs are not stopped or extended because of a result.

## To state openly in the paper

- The old RWF-2000 logs and descriptor scores, test clips included, were examined on 23 December 2026 before this protocol was written. That examination motivated the new design. The person-based contact scores were not computed on the full dataset at that point; the code was tried on about 50 clips only.
- YOLO11 is released under AGPL-3.0, which matters if its code or weights are redistributed.
