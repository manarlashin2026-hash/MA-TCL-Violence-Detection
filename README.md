# MA-TCL: Explicit Temporal Contact Modeling for Violence Detection in Surveillance Video

Code, protocols, predictions, and ratings for the article *Explicit Temporal Contact Modeling for Violence Detection in Surveillance Video* (M. Lashin, O. Zahra, A. T. Elgammal), revised version prepared for IEEE Access.

Temporal Contact Length (TCL) describes three factors together: how close two people are, how fast they move, and for how long both conditions hold. MA-TCL uses TCL in two ways: fused into a VideoMAE network, and as a separate check on the decisions of a video network that does not use it. Fusion does not significantly change accuracy. The contribution is interpretability.

## Contents

| Folder | Content |
|---|---|
| `protocols/` | Evaluation protocols, written before the corresponding runs or analyses, unchanged. In them, "round 1" is Protocol A and the SC-Fight-300 cross-validation of the article; "round 2" is Protocols B and C; "paper" or "orig" is the image-structure proxy of the first version; "contact" is the person-based descriptor. |
| `experiments/` | Feature extraction, training, and paired statistics |
| `analysis/` | Scripts that reproduce the tables and figures from the stored data; no GPU is needed |
| `analysis_data/` | Frame scores and descriptors of all clips, and the ratings of the 150 frames (`r1`, `r2`; code 1 = at least two people touching or within arm's reach) |
| `predictions/` | Predicted probabilities of all 200 trained networks: `runs.npz` (Protocol A, SC-Fight-300) and `runs2.npz` (Protocols B and C). Arrays are named `<network>/<quantity>`, and clip numbers refer to the rows of `analysis_data/clips.npz` |
| `results/` | Result files written by the experiment scripts |
| `figures/` | Figures drawn by the analysis scripts |
| `first_version/` | Code and logs of the first version of the article, kept for the record |
| `reference/` | Frame scores of the first version, used to identify each clip by its content |

## Reproducing the tables and figures

```
pip install -r requirements.txt
python analysis/table3_rating.py
```

| In the article | Script |
|---|---|
| Table 3, Section V-A | `analysis/table3_rating.py` |
| Fig. 3, Section V-B (shares, duration) | `analysis/fig3_joint_evidence.py` |
| Section V-B (logistic models) | `analysis/proximity_motion_duration_models.py` |
| Table 4, Section V-C | `analysis/table4_sensitivity.py`; upper part of the table: `results/03_descriptor_screening.json` |
| Tables 5 to 7, Section VI-C | `analysis/tables5_6_7_networks.py`; paired tests: `results/05_rwf_comparisons.csv`, `results/round2/*_comparisons.csv` |
| Table 8, Fig. 4, Section VI-D | `analysis/table8_fig4_check.py` |
| Fig. 1 | `analysis/fig1_architecture.py` |
| Figs. 2 and 5 | `analysis/fig2_fig5_examples.py` (needs the RWF-2000 clips, see below) |
| Processing times, Section VII-D | `results/07_cost.json`, `experiments/s7_cost.py` |

## Repeating the experiments

The datasets are public and are not redistributed here: RWF-2000 (Cheng et al., ICPR 2020) and the Surveillance Camera Fight Dataset (Akti et al., IPTA 2019). Expected layout:

```
data/RWF-2000/train/Fight/*.avi        data/RWF-2000/val/Fight/*.avi
data/RWF-2000/train/NonFight/*.avi     data/RWF-2000/val/NonFight/*.avi
data/SC-Fight-300/fight/*.mp4          data/SC-Fight-300/noFight/*.mp4
```

The environment variable `EXP_DATA` names another data folder, and `EXP_ROOT` another output folder (default `work/`).

```
python experiments/run_all.py     # features, Protocol A, SC-Fight-300, statistics
python experiments/r2_run.py      # Protocols B and C, statistics
```

Both scripts continue where they stopped when they are started again. The networks were trained on one NVIDIA RTX 5060 with 8 GB of memory. `experiments/r2_check_original.py` tests the checkpoints of the first version, which are not included because of their size; its result is `results/round2/A_original_models.json`. Trained weights are not included.

## Change to the first version

In the first version, the projection of the TCL key in the attention module was created with new random values at every forward pass and was not trained. It had no effect on the results, because with one token per stream every attention weight equals one. The network in `experiments/r2_train.py` uses eight temporal segments and a trained key encoder.

## Licenses of third-party software

People are detected with Ultralytics YOLO11x-pose, which is released under AGPL-3.0. Its weights are downloaded on first use and are not part of this repository.
