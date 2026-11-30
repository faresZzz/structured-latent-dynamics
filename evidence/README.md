# Evidence in git

`results_*` roots (about 1 GB) stay out of git. The 236 files that carry the published verdicts (1.4 MB) are copied
here, under `files/`, at their original paths, except the 28 model weights (`*.pt`: 25 checkpoints and 3 frozen
representations), which the publication gate keeps out of git and which live only in the off-machine copy; `verdict_files.txt` lists them and `files_manifest.sha256` gives each
SHA-256. A copy also sits off this machine (30 November 2026).

Recompute every verdict of §27 (primary factorial), §28.7 (basis root, P1-P3) and §29.11 (Phase F, PF1-PF5, platform
rule, VICReg control) from these files alone, in a few seconds on CPU:

    .venv/bin/python scripts/verify_verdicts.py --root evidence/files --strict

It prints each recomputed value beside the published one and exits non-zero on any mismatch. From a clone (no weights),
348 checks run and the platform rule and VICReg control are shown as SKIP; with the weights restored, all 363 run. Checked both ways on
30 November 2026: 363 checks agree on these files; with one run's `e_h_gate` changed, 14 checks fail and it exits 1.
