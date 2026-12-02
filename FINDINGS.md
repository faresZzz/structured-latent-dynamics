# Structured latent dynamics in JEPA world models

**A pre-registered factorial study, and a negative result with a diagnosis.**

Farès Zaghouane · August 2026; Phase F, November 2026; corrections dated 2026-11-27 (listed at the end)
<br>Full audit trail: [`PROTOCOL.md`](PROTOCOL.md) · Code and artifacts: this repository

---

## Summary

In a JEPA-style world model the encoder learns *what* to represent; the predictor, which moves latent states forward in time, is usually a generic network with no transition structure. A natural conjecture is that giving it an explicit dynamical structure — the Koopman-style family of 2×2 rotation-scaling blocks under exact zero-order-hold discretization — should improve long-horizon rollout stability.

This study tests that conjecture on the system where it is *most* favourable: coupled linear oscillators, whose generator lies in the structured family by construction. **The conjecture fails there.** Across 201 cells and seven independent result roots — 216 and eight counting the oracle root below — the structured arm is worse at every sample size, every level of prior misspecification, both training horizons measured, and on two backbones independently — in a design where the structured and unstructured arms of a backbone share rate, dataset, seed and budget. (One difference found later, VICReg acting only on the structured arm's learned lift, was measured in Phase F and does not explain the penalty: §10.) That eighth root, 15 cells, then hands the structured arm the true basis as a frozen oracle: most of the penalty disappears on every seed, without putting the structured arm ahead of the unstructured one (§9).

The study then identifies why, and the reason is not that the prior is wrong. The optimum sits inside the model class and ordinary least squares recovers it from data to `2.1e-08`; gradient descent stops 110 to 200 times above the pre-registered threshold, and about 5×10^6 above least squares. Elimination rules out the data, the architecture, the budget and over-parameterisation, and leaves the training regime as a whole; the closed 25-step rollout inside it is the leading candidate, not a demonstrated cause. And a closed-form measurement shows that the declared misspecification axis had been moving one of *two* misspecifications: at the configuration where the spectral axis reads "the prior is exact", the true generator is still `36 %` of its own norm away from the model class **in the identity basis**, and at machine precision from it in its own real Jordan basis.

**A structural prior of the Koopman family is a statement about a basis, not about coordinates.** Imposing the family in an arbitrary basis is not imposing the prior.

**Phase F (§10) asks which structure suits which dynamics.** The question came from LeHami (Yalovetzky, Balestriero and LeCun, October 2026), which explores the same idea in parallel with a Hamiltonian structure, from pixels, and reports its structured predictor as the most accurate of three at long horizons on most of its environments. On four cells (oscillators and pendulum, without and with damping), no arm that has to learn its structure beats the free MLP at three slow periods; the only arm that does is the Koopman arm handed the true basis, on the undamped oscillators. Among structured arms, a structure whose assumption is broken does clearly worse, and a Hamiltonian arm with learned friction recovers the true friction of the oscillators to within about 5 %.

---

## 1. The question, and why it is not obvious

Generic predictors — an MLP, a causal transformer, a selective SSM — can fit a one-step prediction loss well and still drift catastrophically once they are rolled out freely, because nothing constrains the composition of many steps. Structured predictors impose an explicit transition law on the latent state. The 2×2 rotation-scaling block is the natural minimal choice: with

```
G = αI + ωJ,    J² = −I,    exp(ΔG) = e^{Δα} R(Δω)
```

the discrete transition has spectral radius `r = e^{Δα}` exactly, so stability is a property of one scalar per block rather than an emergent accident. Block-diagonalising `r` such blocks gives the real Jordan form of any generator with `2r` distinct complex eigenvalues — the family is not arbitrary, it is *the* linear family for oscillatory dynamics.

The cost is expressivity. So the question is a trade, and the trade is empirical:

> Does explicit dynamical structure in a JEPA predictor buy rollout stability, at equal compute budget, and if so where?

The reason to expect *yes* is strong enough that concurrent work reaches for the same parametrisation and reports a gain ([`PROTOCOL.md` §25.4](PROTOCOL.md)). The reason this study still matters is that the published setting differs from this one in a specific way, named in §7 below, which turns out to be the whole story.

---

## 2. Design: making the question answerable

Three design decisions do most of the work, and each was fixed before the runs it governs.

**The system is chosen so that a negative is strong.** All measurements are on `CoupledOscillators`, a four-dimensional linear system whose generator is

```
A = [[0, I], [−K, −cI]],    K = [[1.5, −0.5], [−0.5, 2.0]],    c = 0.10
```

Its eigenvalues are two conjugate pairs, so **the rotation-scaling prior is exactly correct** — the model class contains the truth. A negative result on a system where the prior is wrong would say nothing; a negative result *here* is informative, because the prior has every advantage.

**Structure is architectural, never a penalty.** The factor is `off` / `on`: whether the backbone runs its structured variant. It is never a numeric regularisation weight. An earlier design encoded structure as a calibrated Jacobian penalty; that design failed its own calibration, and the failure and its consequences are on the record rather than deleted ([§11](PROTOCOL.md)). Making the axis architectural is what removed the last free parameter from the comparison.

**Comparisons are paired within backbone.** Each backbone's `off` and `on` arms share learning rate, dataset build, seed and parameter budget (target 10 000, parity verified 6/6 within ±5 %). The *within-backbone* contrast is therefore free of the confounds the design listed; one it did not list, VICReg acting only on the structured arm's learned lift, was found later and measured, and it does not explain the penalty (§10). The *across-backbone* ordering is not — the three families enter at the rate under which each is already known to train on this system (`1e-3` for MLP and transformer, `3e-4` for the SSM family), and that confound is named in the protocol twice, once for what it spares and once for what it costs ([§27.2](PROTOCOL.md)). Every ordering claim in this document carries it; the structure contrast does not.

The shared representation is the identity map, so the measurement scores the predictor rather than a learned readout (`e_recon = 1.87e-08`). Budget, optimizer, loss and the 8000-update schedule are common to all arms.

---

## 3. Result 1 — the optimum is inside the class, and least squares finds it

Before asking whether training reaches a good structured predictor, the study asks whether one exists and whether it is identifiable at all ([§20](PROTOCOL.md)).

| what | value |
|---|---|
| planted operator, recovered exactly | `1.9e-15` |
| same operator, recovered from data by ordinary least squares | `2.11e-08` |
| same operator, reached by gradient descent under the training objective | spectral error **`0.112`** (median of 10 runs): ~110× above the `1e-3` threshold, ~5×10^6 above least squares |

The first two lines say the theory is sound: the target is representable in the class, and it is recoverable from the observations the model actually receives. The third line says the problem is elsewhere. This distinction — *expressible* versus *reachable* — organises everything that follows, and it is the reason the negative result below is not a refutation of the prior.

---

## 4. Result 2 — and yet the structured arm loses

The primary factorial ([§27](PROTOCOL.md)) crosses three backbones with structure on/off, five seeds each: 30 cells, all complete, zero divergence. Primary statistic is `e_H`, the free-rollout error at horizon 25 in true-state coordinates; **lower is better**.

The paired within-backbone contrast, the one comparison certified free of confounds:

| backbone | contrast `on − off` | SE | seeds with a positive contrast |
|---|---|---|---|
| `mlp` | **+0.1451** | 0.0351 | **5 / 5** |
| `transformer` | **+0.2484** | 0.0670 | **5 / 5** |
| `ssm` | +0.2836 | 0.2379 | 3 / 5 |

Positive means structure *costs*. It costs on the MLP backbone and on the transformer backbone, carried by every seed in both.

**The `ssm` column is reported and not counted.** Its mean is set by a single seed contributing `+1.2141` against a median of `+0.0016`; two of its five differences sit within `1e-3` of zero. Both of its arms fail the arm-neutral lower bound — `ssm_k` on 5/5 seeds, `min_ssm` on 3/5 — so the column compares two arms neither of which reliably left the trivial baseline. The protocol declared this risk in writing *before* the runs ([§27.6](PROTOCOL.md)) and the outcome is published as measured ([§27.9](PROTOCOL.md)). **What this root establishes is that the negative generalizes across two backbones; the third is uninformative for a pre-declared reason.**

This is not an isolated measurement. Six earlier roots, 171 further completed cells (184 launched, 13 diverged), put the same sign under variation:

- **sample size** — structure loses at `n = 8`, `32` and `256` ([§23.5](PROTOCOL.md));
- **prior misspecification** — it loses at every level of a closed-form spectral axis `δ(c)` from `0.000` to `1.029` ([§23.7](PROTOCOL.md));
- **training horizon** — the sign is unchanged between `h_fr = 5` and `h_fr = 25` ([§25.8](PROTOCOL.md)), so it is not an artifact of that choice within the pair.

---

## 5. Result 3 — the mechanism, narrowed by elimination

Knowing *that* structure costs is worth little without knowing *why*. The study eliminates candidates rather than proposing one ([§20.1](PROTOCOL.md)). Four checks, each with its own measurement:

- **not the data**: least squares on the same training split recovers the operator to `2.11e-08`;
- **not the architecture**: the planted operator reproduces the exact solution at `1.9e-15`;
- **not the budget at any proportionate scale**: closing the gap at the terminal rate of the validation curve would take 50 000 to 100 000 further updates, 7 to 13 times the budget;
- **not over-parameterised state-dependence**: forcing the operator to be constant makes both bounds worse.

What remains is the declared training regime as a whole: AdamW at `1e-3`, 8000 updates, and the latent loss folded through a closed 25-step rollout. That closed rollout is the leading candidate inside it, and notebook 04 illustrates it on a toy model; **it is not demonstrated here**. (Corrected 2026-11-27: an earlier version said the rollout *alone* had been isolated, with a gap of order `1.8e13`, and that Adam reaches `1e-16` on the one-step objective. Those numbers come from illustrative notebook cells whose outputs are not stored, not from §20.1; [PROTOCOL §29.12](PROTOCOL.md) item 2.)

A second structural finding came from the same family of measurements. A decomposition arm that keeps the structured transition but removes the lift/projection pair (`ψ`, `π`) landed **above both** the structured and unstructured arms — 3.1× worse at `n = 8`, 13.1× at `n = 256` — which the pre-registered reading rule had predicted would sit *between* them. That prediction was withdrawn, and the reason turned out to be structural rather than empirical, which is §7.

---

## 6. What the study says about its own instruments

Three findings concern the measurement rather than the model, and they are reported because omitting them would make the rest less trustworthy.

**A gauge degeneracy of the lift.** The triple `(ψ, Ā, π)` is invariant under `(cψ, Ā, π/c)` and under `(Rψ, Ā, πRᵀ)`, giving `2r` exactly flat directions in the loss. The obvious fix — constraining `π = ψ⁺` — removes **neither** gauge: `(cP)⁺ = P⁺/c` keeps the scale orbit inside the constrained set, and `(RP)⁺ = P⁺Rᵀ` keeps the rotation orbit inside it too, so the constraint ties `π` to `ψ` without picking a representative of either orbit. Both survivals are demonstrated numerically in the accompanying notebooks. This is a full refutation of a repair the author had proposed. (An earlier version of this paragraph claimed the constraint removes the rotation gauge; the notebook's own computation contradicts that, and the sentence was corrected on 2026-08-18.)

**A stability guarantee that did not hold.** A symplectic-Euler discretisation was proposed on the grounds that `det(M) = αβ` exactly, and therefore that the spectral radius would be bounded. Sweeping 200 000 draws showed a maximum radius of **368** — the determinant identity holds, but `|λ| = √(αβ)` only in the oscillatory regime, and the analytic supremum is `e⁶ ≈ 403` (derived in notebook 01). The guarantee was withdrawn and replaced by a reparametrisation that is unconditional: `α = log σ(ρ)/Δ` gives `r = σ(ρ) ∈ (0,1)` for every `ρ`, verified over 400 001 values at both float32 and float64 with zero radii above 1 ([§23.1](PROTOCOL.md)).

**An eligibility rule that was wrong, and was left standing.** The primary factorial's pre-registered eligibility clause required 5/5 seeds to pass a two-sided positive control; 20 of 30 runs did not. Under that rule the confirmatory verdict is one relation contradicted, eight indeterminate, one untested. The rule conflates *"the run produced a valid measurement"* — which all 30 did — with *"the run passed the positive control"*. Repairing it after scoring would have turned one decided relation into nine, all nine contradicted, i.e. all against the pre-registered ordering. (Corrected 2026-11-27: an earlier version said "one supported relation"; the one decided relation is contradicted.) **It was not repaired.** The defect is recorded, the exploratory reading is published beside the confirmatory one and promoted to nothing, and the distinction between a defect visible *before* data (repaired, [§27.7](PROTOCOL.md)) and one visible only *after* scoring (recorded, [§27.8.5](PROTOCOL.md)) is stated explicitly. A rule moved with the numbers in hand is not a rule.

---

## 7. The diagnosis

The misspecification axis of §4 measures a *spectral* distance: how far the true eigenvalues sit from any achievable rotation-scaling spectrum. At `c = 0.10` that distance is exactly `0.000` — the axis reads "the prior is exact".

A closed-form computation of the *other* distance ([§26.0](PROTOCOL.md)) gives:

| basis | Frobenius distance from `A` to the block rotation-scaling class | relative to `‖A‖_F = 2.9614` |
|---|---|---|
| identity | **1.0654** | **36 %** |
| the real Jordan basis of `A` | `1.97e-15` | ~0 |

The two 2×2 blocks recovered in that basis are `(−0.05, ±1.5187)` and `(−0.05, ±1.0902)` — the exact modal decomposition of the system. So at the configuration the protocol called "the prior is exact", the prior is exact **in a basis**, and that basis is not the identity. Every structured arm carrying a learned lift had to discover that change of basis by gradient descent, jointly with the operator, from a loss folded through twenty-five steps, the very composition §5 names as the leading candidate.

This also explains the decomposition result of §5 without any new experiment: the arm without a lift is *forced* into the identity basis and therefore faces a misspecification of `1.0654` where the lifted arm faces `0`. It could not have landed between the two arms. The pre-registered prediction was refuted for a structural reason, not an empirical one.

**The bounded conclusion.** `ψ` and `π` are not an overhead sitting on top of the structured transition — they *are* the change of basis the structure requires. A structural prior of the Koopman family is a claim about a basis, not about coordinates, and the declared misspecification axis had been varying one of two misspecifications while holding the other fixed at 36 %.

---

## 8. What this does not show

Stated at the same volume as the results, because a scope claim that is easy to miss is a scope claim that will be misused.

- **Campaign 1 does not reach the pendulum.** On `DampedPendulum` under the pretrained encoder, seven of eight positive-control cells do not pass ([§21.4](PROTOCOL.md)). No statement of §3–§9 extends to that system. Phase F (§10) uses the pendulum with the identity representation, as a test of predictors only.
- **It is one system, one representation, one optimizer, one rate list.** Coupled oscillators, an identity shared representation, Adam, and a rate list whose argmin sat at its edge. Every claim inherits those.
- **It is not a claim about structured world models in general.** Concurrent work — *Koopman Dreamer*, arXiv:2607.19719, 22 July 2026 — uses the *same* 2×2 parametrisation and reports a gain, under a **jointly learned** representation ([§25.4](PROTOCOL.md)). This repository's rotation-scaling block predates that paper: it is committed at `96dc699`, 2026-07-16, six days earlier. §7 measures the difference that most plausibly separates the two settings and names it a candidate, not an established cause.
- **The across-backbone ordering is confounded** with rate suitability, and the one confirmatory verdict the primary factorial produced (`transformer` worse than `mlp`, `+0.0496 ± 0.0097`) carries that confound. The unconfounded result is the paired contrast, which is descriptive.
- **The `ssm` family is largely broken at this sample size**, as §4 records and as the protocol predicted it might.
- **The oracle arm of §9 is a ceiling, not a competitor.** Its basis is computed from the true generator, which no other arm may see. §9 measures what the structured class reaches when the basis is *given*; it says nothing about what it reaches when the basis must be learned, which is the setting every practical model is in.

---

## 9. The experiment this diagnosis demands

If the penalty is the *joint* discovery of basis and operator, then handing the basis over should remove it. That test was pre-registered in [`PROTOCOL.md` §28](PROTOCOL.md) — three arms on one backbone (`off`, `on-learned`, and an **oracle** arm whose `ψ` is frozen at the closed-form real Jordan transform with zero trainable parameters), five seeds each, in the stratum of §4, with three predicted signs, a control prediction whose failure voids the root, and a falsification clause binding the reporting of all four outcomes before any cell executed. **It ran on 2026-08-19, and the outcome is the one §28.4 had named in advance as most likely ([§28.7](PROTOCOL.md)):**

**The coupling is a contributing mechanism; it is not sufficient to reverse the sign.** Handing the basis over helps on every seed (`on-oracle − on-learned` = `−0.1302 ± 0.0340`, 0/5 seeds positive) and returns the structured arm to the positive-control gate that the learned-basis arm fails 5/5 (`on-oracle` passes 5/5); it does not put the structured arm ahead of the unstructured one (`on-oracle − off` = `+0.0149 ± 0.0189`, 3/5 seeds positive — indeterminate). The control contrast replicates §4's `mlp` column exactly (`+0.1451 ± 0.0351`, 5/5) — a determinism check on the pipeline, not an independent draw. The claim stays bounded by the word *oracle*: one system, one backbone, one stratum, basis given rather than learned.

Opening it required overriding a ceiling that a previous section had declared final. That override is argued in the first line of §28.0 where a reader can reject it, and the ceiling is restored afterwards at a higher bar: a third lift requires a written external objection, not the author's signature.

---

## 10. Phase F — which structure for which dynamics?

**Why a second campaign.** On 2026-10-11, Yalovetzky, Balestriero and LeCun published LeHami (arXiv:2610.15267), which explores the same idea in parallel, with a different structure and setting: a separable Hamiltonian flow integrated by an exactly symplectic leapfrog step, learned from pixels. It reports its structured predictor as the most accurate of three at long horizons, in position on four of its five environments. A Hamiltonian step keeps volume exactly; it cannot follow a system that loses volume to friction, a limitation LeHami states, and its authors leave a learned dissipation term to future work (their Appendix C.4). Koopman blocks of radius below one can represent that loss; on a nonlinear system they are only an approximation. So the question this opens is not "structure or not" but **which structure suits which dynamics**. Phase F was declared in [PROTOCOL §29](PROTOCOL.md), with its five predictions and the sentence each outcome must carry, before any of its cells ran. Lifting the previous section's ceiling for it was the author's decision, against the bar that ceiling set, and §29.0 says so in its first line.

**Design.** Identity representation (the predictor sees the true state), MLP backbone, 10 000 parameters, 8000 updates, five seeds, the trainer and loss of §4 unchanged. Four cells: coupled oscillators without and with damping (`c = 0`, `0.1`), the pendulum without and with damping (`ζ = 0`, `0.1`). Six arms: the free MLP (`off`); Koopman blocks with radius at most one (`koop-bounded`, §4's structured arm) and exactly one (`koop-unit`); the Koopman arm with the true basis given (`koop-oracle`, oscillators only); a Hamiltonian flow `H = T(p) + V(q, u)` with one leapfrog step per time step (`ham`); the same with learned friction `D = L Lᵀ`, applied as exact half-steps on either side of the leapfrog step (`ham-D`), whose determinant `exp(−Δ tr D)` loses volume at one learned rate. The primary statistic is the free-rollout error at three periods of the slowest mode (346 steps on the oscillators, 301 on the pendulum), scored on 100 fresh evaluation episodes per cell.

**What it returned** ([§29.11](PROTOCOL.md)), mean error at the long horizon over five seeds, lower is better:

| arm | oscillators `c = 0` | oscillators `c = 0.1` | pendulum `ζ = 0` | pendulum `ζ = 0.1` |
|---|---|---|---|---|
| `off` (free MLP) | 0.225 | **0.122** | 1.858 | **0.633** |
| `koop-bounded` | 1.052 | 0.679 | 3.562 | 1.168 |
| `koop-unit` | 1.488 | 1.785 | 6.408 | 3.837 |
| `koop-oracle` (basis given) | **0.060** | 0.223 | — | — |
| `ham` | 1.357 | 2.178 | **1.522** | 4.132 |
| `ham-D` | 1.182 | 0.253 | **1.522** | 0.724 |

| prediction (written before the runs) | verdict |
|---|---|
| PF1: on undamped oscillators, `ham` and `koop-unit` beat `off` | **contradicted**: `off` beats both on 5/5 seeds |
| PF2: on damped oscillators, `koop-bounded` beats `ham` and `koop-unit`, `ham-D` beats `ham`, and `ham` gains energy the truth loses | **supported**, 5/5 seeds on every contrast |
| PF3: on the undamped pendulum, `ham` beats `koop-bounded`, `koop-unit` and `off` | **indeterminate**: it beats both Koopman arms 5/5, and is better than `off` on 3 seeds, worse on 2 |
| PF4: on the damped pendulum, `ham-D` beats every other arm | **indeterminate**: it beats `ham`, `koop-bounded` and `koop-unit` 5/5, and is better than `off` on 3 seeds, worse on 2 |
| PF5: `off` contracts in every cell, `ham` in none | **indeterminate**: `off` contracts in no cell, but drifts in none either (ratios 0.94 to 1.04); `ham` contracts in none (corrected 2026-11-30, was printed "contradicted") |

The sentence PF4's outcome must carry, as §29.5 wrote it: *learned friction did not make the Hamiltonian arm the best predictor on the damped pendulum.*

**Three readings, in order of strength.**

1. **No structure that has to be learned beats the free MLP at the long horizon, in any of the four cells.** The one arm that does is the Koopman arm whose basis is computed from the true generator, on the undamped oscillators (`−0.165 ± 0.012` against `off`, 5/5 seeds). This is campaign 1's lesson again, on more systems and against a second kind of structure.
2. **Among the structured arms, a structure whose assumption is broken does clearly worse.** Where the dynamics lose volume, the two arms that cannot lose it (`ham`, `koop-unit`) are the worst and drift away; learned friction repairs `ham` on every seed of both damped cells. On the nonlinear pendulum, where Koopman blocks are only an approximation, the Hamiltonian arm that matches the physics (plain `ham` without damping, `ham-D` with it) beats both learned Koopman arms on every seed; plain `ham` on the damped pendulum does not (it loses to `koop-bounded` on 5/5 seeds and to `koop-unit` on 4/5). The converse does not hold: on the undamped oscillators, where their assumption is exact, `koop-unit` and `ham` are the two weakest learned structured arms, which is PF1's contradiction.
3. **Observed, not predicted: the friction arm finds the true friction.** The eigenvalues of the learned `D` on the damped oscillators lie between 0.095 and 0.104 on all five seeds, against a true value of 0.1; on the undamped cells they are near zero. On the damped pendulum (true value 0.626), three seeds find 0.58 to 0.60, and the two that find 0.40 and 0.23 are the two where `ham-D` loses to `off`.

**The VICReg control.** The trainer's VICReg terms push on the structured arm's learned lift and not on the free arm's frozen one, a difference §4's design did not list. Re-running the structured arm without them, the on−off penalty keeps its sign: `+0.119 ± 0.046` (4/5 seeds) on the MLP backbone, `+0.173 ± 0.013` (5/5) on the transformer. The headline of §4 stands.

**What Phase F does not show.** No images and no learned encoder, so nothing here bears on LeHami's pixel setting; one model size, one backbone, 26 training episodes. The oscillator cells were trained on one rented Linux machine, the pendulum cells on one Mac, and every contrast stays within one machine: re-running §4's cells on the rented machine matched them within `1.65e-3` relative, just above the `1e-3` the protocol set for calling two platforms equivalent, so that gap is printed beside every oscillator verdict. One step the protocol asked for was not run as a separate step (a one-seed gate check on the pendulum before its grid); §29.11.2 records it and what it would have shown.

---

## 11. How this repository is meant to be read

Four layers, deliberately.

- **`README.md`** — the project and its result in ninety seconds.
- **This document** — the study, its scope and its limits, in the order a reader wants them.
- **`notebooks/`** — the course: `00` through `06`, from the problem and the instrument to the figures. It is meant to be worked through in order, not queried.
- **`PROTOCOL.md`** — the audit trail: 29 sections, 19 dated amendments, every pre-registration committed before the runs it authorises. It is long because it is complete, and it is not meant to be read front to back. Its reading map is at the top.

Three conclusions in this repository were withdrawn after measurement, and one prediction known in advance to fail was published unmodified rather than quietly replaced. **A withdrawn result is not a falsified one**; both are on the record, dated, beside the measurement they revise. That convention, and the rule that the contract precedes the run, are what the section numbering exists to enforce.

## 12. Reproducing

```bash
make setup                 # uv sync + editable install
make test                  # 1 199 tests
make figures               # figA-figG from their result roots
make fig1 fig2 fig3        # the primary-factorial trio (PROTOCOL 27.4), standalone
uv run sld-factorial --config src/sld/experiments/configs/primary_factorial.yaml --dry-run
```

The figures of the primary factorial (`fig1`–`fig3`), the oracle root (`figH`) and Phase F regenerate from committed sidecar CSVs with their hashes; `figA`–`figG` are rebuilt from their result roots and carry no sidecar. A figure that does not reproduce the table it cites does not ship. Result roots are gitignored by convention — the scientific content lives in `PROTOCOL.md` and in the figure sidecars, both versioned.

## Corrections (2026-11-27)

A repository audit on 2026-11-26 checked every sentence of this document against its source. These sentences were corrected, each with its source in [PROTOCOL §29.12](PROTOCOL.md): gradient descent's distance from least squares (§3, Summary: about 5×10^6, not 200×; 110 to 200× is the distance to the threshold); the mechanism of §5 (a candidate, not an isolated cause; the `1e-16` and `1.8e13` figures removed); "one supported relation" (§6: the one decided relation is contradicted); the counts of sections, amendments, withdrawn conclusions and tests (§11, §12); which figures carry a CSV (§12); and "no confound" (Summary), which now carries the VICReg measurement of §10.

## Corrections (2026-11-30)

A second audit on 2026-11-30 recomputed every verdict from the result files (`scripts/verify_verdicts.py`, 363 checks,
all in agreement on the files) and found four points of text, dated in [PROTOCOL §29.13](PROTOCOL.md):

- **The earlier roots count 171 completed cells, not 164** (§4). 164 is the cells launched in the five `mlp` roots;
  the six roots launched 184 cells, of which 171 completed and 13 diverged.
- **PF5 is indeterminate, not contradicted** (§10). The aggregation rule of §29.11, written after the numbers, calls a
  prediction contradicted only when a contrast returns the opposite word. `off` reads "neither" in every cell
  (distance ratios 0.94 to 1.04), which is not "drifts". Phase F is therefore 1 supported, 1 contradicted,
  3 indeterminate. The aggregation rule itself was written after the numbers; every contrast is printed so another
  rule can be applied.
- **Two commit titles say more than the data.** Commit 38829d1 ("30/30") means 30 cells completed with zero
  divergence; 20 of those 30 runs do not pass the gate's positive control (§6). Commit ae87b14 ("P1 répliqué") is the
  same computation re-run on the same checkpoints (per-seed differences equal to 5e-5): a determinism check, not an
  independent replication.
- **The result files are now checkable from a clone.** The 208 files that carry the verdicts, apart from model
  weights, are in `evidence/` (list in `evidence/verdict_files.txt`; the 28 weights needed for the platform rule and
  the VICReg control are kept off-machine); `scripts/verify_verdicts.py --root evidence/files` recomputes
  them in a few seconds and exits non-zero on any mismatch. The Phase F reading script has tests in both directions
  (`tests/test_phaseF_read.py`).

## Corrections (2026-12-02)

A reading of this document against its sources on 2026-12-02 found four points, dated in [PROTOCOL §29.14](PROTOCOL.md):

- **The summary counted 194 and 209 cells; the corrected roots give 201 and 216.** The six earlier roots hold 171
  completed cells (§4, corrected on 2026-11-30), plus the 30 of the primary factorial, plus the 15 of the oracle root.
  The summary had kept the totals computed with 164.
- **The test suite holds 1 199 tests**, not 1 193: five tests of the Phase F reading script were added on 2026-11-30, and one on 2026-12-02 (the ±5 % parameter-budget band is now tested at its edge: a tolerance widened by mistake passed the earlier tests).
- **Reading 2 of §10 said more than the per-seed numbers.** "Each wins where its assumption holds" and "on the pendulum the Hamiltonian arms beat both learned Koopman arms on every seed" are replaced: on the damped pendulum plain `ham` loses to `koop-bounded` on 5/5 seeds and to `koop-unit` on 4/5 (only `ham-D` beats both on 5/5), and on the undamped oscillators the two arms whose assumption is exact are the weakest learned structured arms (`assets/figPF1_long_horizon.csv`).
- **The sentences about LeHami say only what that paper states.** "Found the opposite sign" is replaced by what the
  paper reports (most accurate of three predictors at long horizons, in position on four of five environments, from
  pixels); "propose learned friction as future work without testing it" by "leave a learned dissipation term to
  future work (Appendix C.4)".
