# structured-latent-dynamics

A pre-registered study of one question: does an explicit dynamical prior in the latent
predictor of a JEPA world model buy rollout stability? It runs in two campaigns.

**Campaign 1 (July–August 2026)** measures the answer on the one system where a
Koopman-style prior is exactly correct by construction, and in this setting the answer
is no: the structured arm costs accuracy on two backbones, on every seed. The study then isolates
why, and an oracle experiment declared before its runs confirms the mechanism and bounds
it.

**Phase F (November 2026)** widens the question to *which structure suits which
dynamics*. It puts the Koopman blocks against a Hamiltonian flow, with and without
learned friction, on linear and nonlinear systems, conservative and damped. The
question came from LeHami (Yalovetzky, Balestriero and LeCun,
[arXiv:2610.15267](https://arxiv.org/abs/2610.15267), October 2026). LeHami and campaign 1
explore the same idea in parallel, a structured latent predictor for long rollouts, with
different structures (a Hamiltonian flow there, Koopman blocks here) and different
settings (pixels and a learned encoder there, true states here). LeHami reports its
structured predictor as the most accurate of three at long horizons on most of its
environments, where campaign 1 measured a cost. Phase F tests that kind of structure in
code written here, together with a learned dissipation term, which LeHami leaves to
future work (its Appendix C.4); campaign 1 predates that paper.

This is original research, not a reproduction of a paper: the question, the design, the
measurement contract and the diagnosis are the project. It is small by design: every
run fits on a laptop CPU.

## Why this project exists

I wanted to do one piece of research end to end with the discipline I admire in good
experimental work: freeze the thresholds before the runs, publish the negatives with
the same weight as the positives, and leave an audit trail someone else could attack.
Concurrent work (*Koopman Dreamer*, [arXiv:2607.19719](https://arxiv.org/abs/2607.19719))
reports a gain for this kind of structured predictor. Instead
of reproducing that result, I built the cleanest test of it I could: a system whose
true generator lies inside the structured family, so that a negative answer would
mean something.

A sibling project, `constrained-trace-ebm`, studies the other half of the same
world-model question: there the dynamics are exact and only the cost is learned;
here the cost is fixed and the dynamics model is the object of study.

## The question and the design

A JEPA world model encodes observations into a latent state `z` and moves `z`
forward in time with a predictor that never decodes back. Generic predictors (an
MLP, a small causal transformer, a Mamba-style selective SSM) can fit the one-step
loss well and still drift once rolled out freely, because nothing constrains the
composition of many steps. The structured alternative routes the transition through
2×2 rotation-scaling blocks under exact zero-order-hold discretization: the natural
linear family for oscillatory dynamics, in the spirit of Koopman-style lifted models.

```
backbone ∈ {mlp, transformer, ssm}   ×   structure ∈ {off, on}

paired within backbone: same seed, same data, same learning rate,
same parameter budget (±5%)
```

All comparisons of campaign 1 run on coupled linear oscillators, whose generator
belongs to the structured family by construction. The prior has every advantage there,
so a negative result is informative rather than trivial. The primary statistic is
`e_H`, the free-rollout error at horizon 25 in true-state coordinates, read under rules
committed before the runs.

The paired contrast shares everything except the structure, with one difference found
later and then measured: the VICReg terms of the loss act on the structured arm's
learned lift and not on the unstructured arm's frozen one. Phase F re-ran the structured
arm without them; the contrast keeps its sign on both backbones (PROTOCOL 29.11.7).

## What is measured

Both halves are published with the same weight.

**The optimum is inside the class, and the right tool finds it.** A planted
structured operator is recovered exactly (`1.9e-15`), and ordinary least squares
recovers it from the training data to `2.11e-08`. Gradient descent under the actual
training objective stops at a spectral error of about `0.11` and an action error of
about `0.20`: 110 to 200 times above the pre-registered `1e-3` threshold, and about
5×10^6 above least squares on the spectral error. The theory is
not the failure; reachability is.

**And yet the structured arm loses.** The paired on−off contrast on `e_H` is
`+0.1451 ± 0.0351` on the MLP backbone and `+0.2484 ± 0.0670` on the transformer,
positive on every seed in both; positive means structure costs. The ssm column is
reported and not counted: its mean is set by a single seed and its two arms fail
an arm-neutral baseline (on 5/5 and 3/5 seeds), a risk declared in writing before the runs.

**The diagnosis: the prior is a statement about a basis, not about coordinates.**
Where the declared misspecification axis reads "the prior is exact", the true
generator still sits 36 % of its own norm away from the model class in the identity
basis, and at machine precision (`1.97e-15`) in its own real Jordan basis. Imposing
the family in an arbitrary basis is not imposing the prior.

**An oracle experiment confirms the mechanism, and bounds it.** Handing the
structured arm the true basis (`ψ` frozen at the closed-form real Jordan transform)
removes most of the penalty on every seed and returns the arm to a positive control
that the learned-basis arm fails 5/5. It does not put the structured class ahead of
the unstructured one. The pre-registered reading: the coupling is a contributing
mechanism; it is not sufficient to reverse the sign.

**Phase F: in these runs, no arm that has to learn its structure beat the free MLP at long horizons.**
Four cells (oscillators and pendulum, each without and with damping), six arms, five
seeds, free rollouts of three slow periods (300 to 350 steps). Of five predictions
written before the runs, one is supported, one is contradicted and three are
indeterminate (PF5 corrected from "contradicted" on 2026-11-30, PROTOCOL 29.13). The only arm that beats the free MLP anywhere is the Koopman arm handed
the true basis, on the undamped oscillators. Among the structured arms, a structure
whose assumption is broken does clearly worse: where the dynamics lose volume, the two arms that
cannot (a pure Hamiltonian flow, Koopman blocks of radius one) are the worst; learned
friction repairs the Hamiltonian arm on every seed and recovers the true friction
coefficient of the oscillators to within about 5 % (0.095 to 0.104 against a true 0.1);
on the nonlinear pendulum, the Hamiltonian arm that matches the physics (the plain step
without damping, the friction version with it) beats both learned Koopman arms on every
seed. The converse does not hold: on the undamped oscillators the arms whose assumption is
exact are not the best structured ones. The
free MLP does not contract at long horizons in any cell here. LeHami's Table 1 reports
contraction for free predictors in its pixel setting; the two settings differ (no encoder
here), so this is an observation still to be understood, not a disagreement.

## How the study is run

- Thresholds, predictions and reading rules are committed before the runs they
  govern; every later change is a dated amendment committed before the execution it
  authorizes. [`PROTOCOL.md`](PROTOCOL.md) (29 sections, 19 amendments, a reading
  map at the top) is that audit trail.
- Three conclusions withdrawn after measurement stay published, and an eligibility
  rule found defective after scoring was left standing and documented rather than
  repaired: a rule moved with the numbers in hand is not a rule.
- 1 199 tests run beside the code, including mutation tests and a two-check rule:
  every mathematical object carries a positive and a negative test against an
  independent reference.
- The figures of the primary factorial, the oracle root and Phase F trace back to a
  committed CSV with its hash; runs are deterministic end to end on one platform.

[`FINDINGS.md`](FINDINGS.md) is the study in a few pages: question, design, results,
diagnosis, Phase F, and an explicit list of what it does not show.

## Corrections (2026-11-27)

A repository audit on 2026-11-26 found sentences in this README and in FINDINGS that
their sources do not support. They are corrected above and in FINDINGS, and each
correction is written with its source in [`PROTOCOL.md` §29.12](PROTOCOL.md):
"200× away" from least squares was 110 to 200× above the threshold (about 5×10^6
from least squares); "no confound" now carries the VICReg measurement; the protocol has 29 sections
and 19 amendments; three conclusions were withdrawn, not two; only some figures carry a
CSV; the test count is the one measured on 2026-11-27.

Corrections of 2026-12-02 ([`PROTOCOL.md` §29.14](PROTOCOL.md)): the test count is now 1 199
(five tests of the Phase F reading script added on 2026-11-30, one on the ±5 % budget band on 2026-12-02); FINDINGS' summary counted
194 and 209 cells where the corrected roots give 201 and 216; the sentences about LeHami
were reworded to say only what that paper states; and "each structure wins where its assumption
holds" was replaced by what the per-seed numbers support (a broken assumption costs; on the damped
pendulum only the friction version of the Hamiltonian arm beats both Koopman arms).

## Repository structure

```text
src/sld/
  systems/        ground-truth dynamics (damped pendulum, coupled oscillators)
  data/           data regimes (OU, action-conditioned), dataset generation, evaluation sets
  predictors/     the backbones, the structured wrapper (2×2 blocks, ψ/π lifts),
                  and the Hamiltonian arms (leapfrog, learned friction)
  objectives/     the JEPA loss (EMA target, stop-gradient)
  training/       trainer and parameter-budget matching (±5%)
  experiments/    factorial orchestrator, gates, protocol constants
  audit/, viz/    diagnostics (collapse ratios, symplectic reference) and figures

notebooks/        a seven-notebook course (in French), 00 → 06
assets/           published figures, with CSV sidecars and hashes where listed above
FINDINGS.md       the study in a few pages
PROTOCOL.md       the measurement contract and audit trail
```

## The notebooks

Seven notebooks form a course, in French, meant to be read in order: `00` the
problem and the instrument, `01` from the neuron to the operator, `02` the factorial
arms and budget fairness, `03` training and measurement, `04` what the grid said,
`05` the oracle experiment, `06` the figures. They rebuild the project's reasoning
rather than paraphrasing the code, and they verify the package against the course
with `np.allclose` parity cells. They cover campaign 1; Phase F is in FINDINGS and
PROTOCOL.

## Quick start

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q                                     # 1 199 tests
uv run --with jupyter jupyter lab notebooks/  # the course
```

Result roots (`results_*/`) are gitignored and stay local: the published numbers
live in `PROTOCOL.md`, `FINDINGS.md` and the hashed sidecars in `assets/`. The few
notebook cells that read result roots say so, and fail with a clear message on a
fresh clone.

## Status

The two campaigns documented here are finished; the project is not. They leave the next
questions open: what accounts for the part of the penalty the basis does
not explain, whether a jointly learned representation (the setting where concurrent
work reports a gain) changes the picture, and whether the Hamiltonian arms' ordering
survives a learned encoder. Any further cycle follows the same discipline: contract
first, then runs.

## Limitations

- Campaign 1 rests on one system family (coupled linear oscillators). The pendulum
  enters it only as a positive control under a pretrained encoder, which mostly fails
  and is reported as such. Phase F uses the pendulum with the identity representation,
  as a test of predictors only.
- One model size (~10k predictor parameters) and one shared representation (the
  identity map): the published contrasts score the predictor, not a learned encoder.
  Nothing here is a claim about pixels or about LeHami's image setting.
- Not a claim about structured world models in general. Concurrent work reports a gain
  with the same parametrisation under a jointly learned representation; the study
  names that difference as a candidate explanation and does not settle it.
- Small scale by design: five seeds per cell, CPU only. "Indeterminate" means the five
  seeds do not decide, not that two arms are equal.

## AI use statement

AI coding assistants were used throughout this project: for much of the code and the tests, for
independent reviews, and for drafting and checking text. I chose the questions, made the decisions recorded in the protocol,
and take full responsibility for the scientific claims and all written content.

## License

MIT, see [LICENSE](LICENSE).
