# Round 2 protocol, fixed on 24 December 2026 after round 1 and before any round 2 run

## Why a second round
Round 1 kept the submitted training recipe and found no effect of TCL. Its trained networks ignored the descriptor. Two features of the design may have caused that:
1. The TCL branch starts from random weights and was trained at the same small rate as the pretrained video blocks (submitted recipe).
2. The epoch was chosen on 208 validation clips, usually around epoch 6, which may stop before the TCL branch learns (round 1 choice). At the last epoch of round 1, P-contact was 0.82 points above P-none (p = 0.036) and S-contact 1.40 above S-none (p = 0.062). These were 2 of 9 uncorrected comparisons made after seeing the results, so they are a reason to test again, not a finding.

## Part A: the original models
The checkpoints trained for the submitted paper are tested unchanged. If shuffling TCL between clips does not change their decisions, the published result did not come from TCL, whatever the design of round 1 or 2.

## Part B: a fair chance for TCL
Applied equally to every model, including the one without TCL:
- New layers learn at 5e-4, pretrained blocks at 5e-5.
- Fixed schedule of 12 epochs with cosine decay. The last epoch is used, so no epoch is selected and no validation set is needed.
- Descriptors are standardised using the training clips of that run. The TCL branch has light dropout, an auxiliary loss (weight 0.3) and a direct path to the output.
- One set of settings, chosen in advance. No tuning.

| Model | TCL input |
|---|---|
| none | zeros |
| motion | motion values |
| orig | submitted TCL |
| contact | motion values plus person-based contact values |

## Evaluation
- **Main:** 5-fold cross-validation, grouped by source video, over 1,987 RWF-2000 clips, 3 repeats. This tests about 5 times more clips than the official test set, so smaller effects can be seen.
- **Also:** the official split, 5 seeds, for comparison with published work. The round 1 results on this test set were already known.
- **Primary comparison:** contact minus none, macro-F1, cross-validation.
- **Secondary:** contact minus motion, motion minus none, orig minus none, contact minus orig. p-values are uncorrected and must be corrected before publication.

## Limits to state in the paper
- The contact definition (key points, local motion) was chosen in round 1 on 1,379 clips that also appear in these folds. Thresholds and scaling are recomputed inside each fold.
- Both rounds are reported, whatever round 2 shows.

# Addendum: contact as an independent verifier
Written on 24 December 2026, about 08:00 Cairo time, while round 2 was running and before any of its test scores were read.

## Idea
TCL was never used when fused inside the network. Here it stays outside. The video model decides, and person-based contact evidence checks that decision. A disagreement marks the clip for review by an operator.

## What was seen first (exploratory)
Round 1, P-none, 10 models, 608 validation and test clips. Intervals resample source videos.

| Measure | Result |
|---|---|
| False share among alarms: no contact evidence vs some | 15.7% vs 6.9%, gap 8.8 points [0.7, 20.4] |
| Missed violence among silent clips: contact in at least 25% of frames vs less | 25.7% vs 7.1%, gap 18.6 points [7.3, 29.4] |
| AUC for finding the model's errors: contact / model confidence / motion only | 0.728 / 0.656 / 0.667 |
| Contact minus confidence; contact minus motion | +0.072 [-0.044, +0.177]; +0.062 [-0.021, +0.142] |
| Disagreement with the other 9 models, same task | 0.772 alone, 0.814 with contact, difference +0.042 [-0.037, +0.114] |

The two gaps exclude zero. The advantages of contact over confidence, motion or an ensemble do not.

## Confirmation test
- **Data:** the 1,379 round 1 training clips, using out-of-fold predictions of the round 2 "none" model (3 repeats). No out-of-sample video-model decision on these clips has been examined before.
- **Contact evidence, fixed:** share of the 16 frames with contact score above 0.6 and local motion above 0.0869. "No contact" means a share of 0. "Contact" for silent clips means a share of at least 0.25.
- **Primary (both must hold):** the false-alarm gap and the miss gap are above zero, 97.5% intervals, resampling source videos.
- **Secondary:** in finding the model's errors, contact plus confidence vs confidence alone, and contact vs motion only. Descriptor classifiers are fitted without the clip being scored.
- **Decision rule:** if the primary test fails, the verifier claim is not made.

## Known limits
- These 1,379 clips were used in round 1 to choose the contact definition and its motion threshold from clip labels, so the test is independent of the video model's errors but not of that choice.
- Clip-level labels do not show whether the detected contact is the violent act. The blind check of 150 frames is needed for that.

# Technical note, 24 December 2026, about 18:00
The computer froze during run 53 of 80 (cv_none_rep2_fold1). The 52 finished runs are kept and that run starts again from the beginning. The cause was not recorded. The code now clears video memory every 100 steps and after every epoch, uses at most 70% of the card, reads the token file without mapping it into memory, pauses briefly at each step, runs at lower priority, and ends a run that hangs. Memory use is logged every epoch in logs/memory_log.csv.

Data order, seeds, model, schedule and evaluation are unchanged. Three sample runs on CPU gave identical predictions with the old and new code. No test score was read before this change.

# Addendum 2: the verifier on a second dataset
Written on 25 December 2026, before any SC-Fight decision was compared with contact evidence. No new training: the predictions were saved in round 1.

- **Primary data:** SC-Fight-300, model P-none trained on SC-Fight, 5-fold cross-validation, 2 repeats. Every clip is judged by a model that did not see it.
- **Second look:** the 10 RWF-trained P-none models applied to SC-Fight, without the 17 clips that also occur in the RWF training data.
- **Contact evidence:** unchanged, with the same thresholds and cut-offs as in the first addendum. They were chosen on RWF-2000 only.
- **Primary test:** as before, both gaps above zero, 97.5% intervals, resampling source videos.
- **Power:** about 37 errors are expected per repeat, so a failure to exclude zero would not show that the effect is absent.
- **Proximity or only presence?** On both datasets, a descriptor of contact with local motion is compared with the same descriptor in which contact is replaced by "two or more people detected". Outcome: AUC for finding the model's errors. Classifiers are fitted without the clip being scored.

# Addendum 3: proximity and motion together
Written on 25 December 2026, about 07:00, before computing. No new training.

**Why.** The claim of the paper is a conjunction: risk accumulates only when proximity AND motion are high together, for some duration. The "contact versus two people visible" comparison of Addendum 2 does not test this. It also favoured the second arm, because local motion was measured on the closest and most active pair, so that arm already contained proximity.

**Features per clip** (16 frames). P: mean person-based proximity and share of frames above 0.6. M: mean motion and share above threshold. Joint: share of frames where both are high, mean of the product, and longest run of joint frames.

**Motion.** Main: whole-frame motion as in the paper (threshold 0.15), which knows nothing about people. Second: motion around the pair.

**Sets.** P; M; P+M (separate); P+M+joint; and the same with "two or more people detected" in place of P.

**Fitting and data.** Logistic regression fitted on the 1,379 RWF training clips, then applied unchanged to 608 RWF clips and 283 SC-Fight clips that played no part in choosing the definition.

**Outcomes.** (a) violent or not; (b) whether the video model without TCL is wrong.

**Questions, AUC differences with 95% intervals over source videos.**
1. Are both needed? P+M+joint minus P, and minus M, both above zero.
2. Does "together" add to "separately"? P+M+joint minus P+M.
3. Does proximity add to presence, with a motion measure that contains no proximity?

## Addendum 3b: duration, added before it was analysed
The author's full claim has three parts: proximity, motion, and how long both last. The two-by-two tables of proximity and motion were computed after Addendum 3 and are exploratory.
- **Duration:** longest unbroken run of frames in which proximity and motion are both high, out of 16.
- **Shown:** share of violent clips for runs of 0, 1-2, 3-5 and 6 or more frames, beside the same for proximity alone.
- **Tested:** full set (P, M, joint share, longest joint run) against the set without P, without M, and without duration. Fitted on the 1,379 RWF training clips, applied to 608 RWF and 283 SC-Fight clips. AUC differences, 95% intervals over source videos.
- **Strict question on duration:** does the longest run add to the total number of joint frames?
