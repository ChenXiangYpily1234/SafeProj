# SafeProj

**Gated Projection for Knowledge Distillation When Teacher Verdicts Conflict with Rule Checks**

A teacher can approve a math solution while flagging a step as wrong. Which signal should a smaller model learn? SafeProj separates two decisions. It reconciles the conflicting scores for each example, then uses validation data to decide how much of the correction to teach.

<p align="center">
  <img src="figures/motivation.png" width="610" alt="Examples of conflicting teacher verdicts and rule checks in meme classification, ad moderation and math verification.">
</p>

## Method

[Joint projection](safeproj/core.py) adjusts the verdict and the checks together. A [gate](safeproj/targets.py) selects the original verdict, the corrected verdict or their average before training. The student needs **one forward pass and no rule queries** at inference.

![SafeProj training pipeline with offline rule checks, gated targets and single-pass inference.](figures/pipeline.png)

## Main results

We evaluated three tasks across four test splits with three random seeds. Compared with verdict-only distillation, SafeProj reduced mean test Brier by **5.75%** and improved mean AUROC by **2.17 points** across Hateful Memes seen, EVADE-Bench and ProcessBench 512/512.

![Main results for Direct-KD across four test splits. Higher AUROC, accuracy and macro-F1 are better. Lower Brier is better.](tables/main.png)

[Source code](safeproj/) · [Tests](tests/) · [Command-line interface](safeproj/__main__.py)
