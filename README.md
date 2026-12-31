<h1 align="center">SafeProj</h1>

<p align="center">
  <strong>Gated Projection for Knowledge Distillation<br>
  When Teacher Verdicts Conflict with Rule Checks</strong>
</p>

<p align="center">
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#main-results">Main results</a> &nbsp;·&nbsp;
  <a href="#why-gate-the-correction">Motivation</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="experiments/">Experiments</a>
</p>

**Which score should a student learn?** A teacher gives a math solution a **94.2%** chance of being correct, yet gives step five only **72.5%**. Every step has to hold.

SafeProj reconciles the teacher’s verdict with its own checks, then uses validation data to choose the original verdict, the corrected verdict or their midpoint.

<p align="center">
  <strong>5.75% lower Brier</strong> &nbsp;·&nbsp; <strong>+2.17 AUROC points</strong> &nbsp;·&nbsp; <strong>Zero rule queries at inference</strong>
</p>

## Method

[![SafeProj projects conflicting scores offline, selects a correction strength and trains a single-pass student.](figures/pipeline.png)](figures/pipeline.png?raw=true)

1. **Reconcile each example.** [SAIP](safeproj/core.py) jointly adjusts the verdict and the checks that constrain it. In the single-rule example above, 0.80 and 0.28 meet at **0.36**.
2. **Choose how much to teach.** The [gate](safeproj/targets.py) picks one strength per teacher, task and reasoning budget. At half strength, the target is **0.58**, midway between 0.80 and 0.36.
3. **Train the student.** [Direct-KD](safeproj/train.py) and [online OPCD](safeproj/opcd.py) use the fixed targets. At inference the student gives a verdict in **one forward pass**.

## Main results

Compared with verdict-only distillation (Raw KD), SafeProj lowered mean Brier from **0.1999 to 0.1884** and raised mean AUROC from **74.62 to 76.79**. The average gives equal weight to Hateful Memes seen, EVADE-Bench and ProcessBench 512/512.

**Table 2. Direct-KD** &nbsp; · &nbsp; **Best** &nbsp; / &nbsp; <ins>Second best</ins> &nbsp; · &nbsp; [Enlarge table](tables/main.png?raw=true)

[![Direct-KD results across four test splits. SafeProj ties for best on all eight Hateful Memes metrics and leads macro-F1 on EVADE-Bench and ProcessBench.](tables/main.png)](tables/main.png?raw=true)

Higher is better for AUC, accuracy and macro-F1. Lower is better for Brier. Rankings exclude the gray reference rows and use three-seed means. Tied rounded scores share a rank.

## Why gate the correction?

**A better target can still hurt the student.** If a teacher is overconfident in a wrong answer, a less confident student partly offsets the mistake. Closer imitation can erase that advantage.

<p align="center">
  <a href="figures/motivation.png?raw=true"><img src="figures/motivation.png" width="600" alt="Conflicting verdicts and checks for memes, ads and math solutions. Which signal wins depends on the task and reasoning budget."></a>
</p>

On ProcessBench, full correction gave the lowest mean Brier at 128 tokens per judgment. At 512 tokens, the midpoint performed best, though its lead over Raw KD was statistically uncertain.

## Quick start

Try the projection on CPU with Python 3.10 or later. No model weights or datasets are needed for this example.

```bash
git clone https://github.com/ChenXiangYpily1234/SafeProj.git
cd SafeProj
python -m pip install -e .
```

```python
from math import log
from safeproj import fixed_target, joint_projection

q1, _ = joint_projection(log(4), [log(0.28 / 0.72)], 1.0, 0.85, "SINGLE")
target = fixed_target(0.80, q1, 0.5)
print(round(q1, 2), round(float(target), 2))  # 0.36 0.58
```

<details>
<summary><strong>Experiment plans and tests</strong></summary>

Preview the math comparison and the 16 validation settings without running training.

```bash
python -m pip install -e '.[eval,test]'
python -m safeproj suite --task math --preset paper --plan
python -m experiments.dev_gates --plan
python -m pytest -q tests/test_core.py
```

For the full test suite, install a compatible PyTorch and torchvision pair, then run the following commands.

```bash
python -m pip install -e '.[train,prep,plots,test]'
python -m pytest -q
```

The [research scripts](research/) preserve the original experiment workflows. Some expect local data and caches or run on import. Use the [CLI](safeproj/__main__.py) for new runs.

</details>

<p align="center">
  <a href="safeproj/">Source code</a> &nbsp;·&nbsp;
  <a href="experiments/main_tables.py">Table generation</a> &nbsp;·&nbsp;
  <a href="tests/">Tests</a>
</p>
