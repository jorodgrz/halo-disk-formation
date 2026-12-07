# CLAUDE.md: Disk formation in an isolated Milky-Way-mass halo (N-body + SPH)

This project simulates, with SWIFT, how the hot gas in a Milky-Way-mass dark-matter (DM) halo cools, settles
and forms a rotationally supported disk. It also renders that simulation. Rigor outranks aesthetics. Every
number on screen must trace to an equation, and every equation to a verified source.

The semi-analytic model (SAM, formerly `halo_baryons/` and `scripts/run_model.py` etc.) was retired and deleted
on 2026-12-05. The few functions the N-body code needed (ICs, NFW/c(M), cosmology, fits, SHMR) were moved
unchanged into `nbody/nbcore/`. Regenerated ICs are byte-identical to those from the old package.

## 1. Non-negotiable rules of evidence

1. **No unsourced physics.** Every equation, coefficient and default parameter in `nbody/` (code and
   `params_template.yml`) must cite its source in the docstring or comment: author, year, equation or table
   number. The source must be listed in `literature.md`.
2. **Verify before you cite.** A reference enters `literature.md` only after its bibliographic data (authors,
   title, journal, volume, page, DOI or arXiv ID) has been checked against a primary index: the arXiv API,
   Crossref or ADS. A coefficient is used only after it has been read in the paper's own text (`pdftotext` of the
   arXiv PDF). Recollection, a model's memory or a secondary summary is not verification. Mark anything not yet
   checked `UNVERIFIED`. Do not use it in code until it is checked.
3. **State the regime of validity.** Each fitting formula has a calibrated range: mass, redshift, cosmology and
   mass definition. Code must not silently extrapolate. Either assert the range or warn and record the warning.
4. **One mass definition, stated everywhere.** The canonical halo definition is **M200c** (mean density =
   200 ρ_crit(z)). When a source uses another definition, convert it explicitly or write down the resulting
   systematic in `literature.md §Caveats`.
5. **Units are explicit.** Analysis units are M☉, kpc, Gyr and km/s, with G = 4.30091e-6 kpc (km/s)² M☉⁻¹.
   SWIFT internal units are 1e10 M☉, kpc, km/s (time unit 0.97779 Gyr). Convert factors of h explicitly: Dutton &
   Macciò (2014) masses are in h⁻¹ M☉, Moster et al. (2013) masses are in M☉.
6. **IMF.** EAGLE (and so the run) uses the Chabrier (2003) IMF. Compare stellar masses only with
   Chabrier-based targets (Moster+13 is Chabrier).
7. **Cosmology is fixed** to Planck 2018 (`astropy.cosmology.Planck18`), with f_b = Ω_b/Ω_m.

## 2. Scope: what this is and is not

- This is a real **N-body + SPH simulation** run with SWIFT (Schaller+2024), using SPHENIX hydro and the EAGLE
  subgrid model (Schaye+2015). It is an isolated MW-mass halo, not a cosmological simulation. A live
  NFW DM halo (Eddington DF, Kazantzidis+04) holds a rotating, hydrostatic hot gas halo (Kaufmann+07) that
  cools, forms a disk and stars, and drives feedback. Figure captions must say "isolated halo, not cosmological".
- **Time, not redshift.** t is the time since the hot halo starts to cool. The run has no cosmic clock (z = 0 halo,
  z = 0 cooling tables), so no redshift is shown anywhere (user decision, 2026-12-05). Do not add a nominal z.
- The movie shows only the time t and a 10 kpc scale bar per panel (user request, 2026-12-05). Its full caption is
  in `outputs/nbody/nbody_disk_<res>_caption.md` and `outputs/run_metadata.json`.
- Every SWIFT parameter is in `nbody/params_template.yml` with its source. Values taken from papers are
  checked by `literature/claims.json` (`YML(...)`). `[num]` marks numerical choices (SWIFT defaults).
- Resolutions follow Schaye+15 Table 2 exactly: Ref (m_g = 1.81e6) and Recal (m_g = 2.26e5). The subgrid
  parameters match the resolution (Table 3). Comparing Ref with Recal is the convergence test ("weak
  convergence" in the EAGLE sense). Report it; do not tune.
- Diagnostics in `nbody/analyze.py` are measured from particles. V_c is a direct sum of softened forces and is
  not trusted inside ~4ε.
- Images are projected baryonic surface density, each particle smoothed with the projected Wendland C2 kernel
  at its SWIFT smoothing length. Movie frames between 25-Myr snapshots are cubic Hermite interpolations of the
  simulated positions and velocities (a display interpolation). Say so in the caption.
- Not modeled: cosmological accretion and mergers, AGN feedback, an evolving UV background, enriched initial
  gas (see `literature.md` caveats 11-18).

## 3. Verification protocol (run before any result is shown)

- `pytest` must pass. Tests check:
  - ρ_crit,0, Dutton & Macciò c(M), NFW mass normalization M(<R200) = M200, the Moster+13 SHMR at M = M1, and the
    R_d fit on an exact exponential (`tests/test_nbody_core.py`).
  - The ICs against analytic expectations: Eddington DF positive and reproducing ρ, hydrostatic equilibrium with
    rotation, sampled mass profile, spin normalization, softened mass (`tests/test_nbody_ics.py`).
  - Every literature claim, found in both PDF and HTML and checked against the code (`scripts/verify_literature.py`).
- **IC equilibrium:** `nbody/run_swift.py --adiabatic` followed by `nbody/check_equilibrium.py` must show the
  ICs stay in equilibrium (see `outputs/nbody/equilibrium_summary.md`).
- **Validation against observations** (never calibrated, reported with tolerances in
  `outputs/nbody/validation_nbody.md`): the Milky Way from Bland-Hawthorn & Gerhard (2016): Θ0 = 238 ± 15 km/s
  at R0 = 8.2 kpc, thin-disk R_d = 2.6 ± 0.5 kpc, M★ = 5 ± 1 × 10¹⁰ M☉, scale heights. Also Kravtsov (2013)
  r_1/2 ≈ 0.015 R200 and the Moster+13 SHMR at z = 0. Report misses honestly. Do not tune away a miss.
- Convergence and robustness: the controlled experiment below (`nbody/robustness.py`).

## 3b. Research goal: controlled numerical experiment (user decision, 2026-12-05)

Question: how does a cooling hot halo build a disc under EAGLE physics, and which disc properties are robust
rather than numerical artefacts? Matching the MW is not the goal. Misses are findings, reported untuned.

| Run (`nbody/run/<name>`) | Change from `ref` | Measures |
|---|---|---|
| `ref` | baseline: EAGLE Ref, IC seed 1 | n/a |
| `ref_s2`, `ref_s3` | IC seeds 2, 3 | stochastic scatter σ_seed |
| `ref_dm4` | DM supersampled ×4 (`make_ics.py --dm-supersample 4`; COLIBRE, Schaye+26) | spurious heating of stars by DM particles (Ludlow+21) |
| `recal` | EAGLE Recal (S15 Tables 2 and 3); 100-Myr snapshots, `analyze.py --vc-every 2` | weak convergence |

The rules were fixed in advance in the `nbody/robustness.py` docstring:
- Every run is compared on a common t = 9-10 Gyr grid.
- A variant is "consistent" if |Δ| ≤ 2 σ_seed √(4/3).
- Each quantity is classed robust, heating-sensitive, resolution-dependent or unresolved.
- Do not change the rules after seeing the results. If a rule must change, record why.

Outputs: `outputs/nbody/robustness.md` and `fig_n6_robustness`. Run `robustness.py` after `make_nbody_figures.py`
(which rewrites `figure_captions.md`).

## 4. Workflow conventions

- Python 3 in `.venv/` (numpy, scipy, astropy, matplotlib, h5py). Run everything as `.venv/bin/python <script>` from the
  project root. Rendering MP4s needs ffmpeg.
- Layout:
  - `nbody/nbcore/` is the physics package: `params.py`, `cosmology.py`, `halo.py`, `isolated.py` (ICs), `fits.py`.
  - `nbody/*.py` are the drivers: ICs, SWIFT run, analysis, figures, movie. `nbody/params_template.yml` holds
    the SWIFT parameters.
  - `scripts/` holds the literature tools (`fetch_literature.py`, `verify_literature.py`).
  - `tests/` holds the tests. `tests/conftest.py` puts `nbody/` on the path.
  - `outputs/nbody/` holds generated figures, the movie and reports. `outputs/run_metadata.json` holds the
    movie settings. These files are reproducible, so they are never edited by hand.
- Figures follow MNRAS conventions (`nbody/mnras_style.py`): 84/174 mm widths at final size, serif + STIX math,
  inward ticks on all sides with minor ticks, no in-figure titles, panel labels (a), (b), etc., Okabe & Ito palette with
  line-style redundancy, PDF + 300-dpi PNG. Captions are generated into `outputs/nbody/figure_captions.md`.
  Show per-snapshot data (thin) with any smoothing stated (running median), give uncertainties (bootstrap
  16-84% or last-1-Gyr scatter, labeled as such), mask fits that hit their bounds, and shade unresolved regimes
  (R < 4ε for V_c, h < ε for scale heights).
- When adding physics, first add the verified reference to `literature.md`, then add the code with citations,
  then add a claim and a test.
- **Literature archive.** Every paper whose equations are used is listed in `literature/manifest.json`.
  `scripts/fetch_literature.py` downloads its arXiv PDF and HTML and extracts the text into
  `literature/{pdf,html,text}/`. These are kept for private research use. Never redistribute them, and never
  commit them to a public repo. (SAM-only papers are still archived but no longer used.)
- **Claim registry.** Every equation and value in the code has an entry in `literature/claims.json`. Each entry
  gives the paper, location, tokens that must appear in both the PDF text and the HTML text, and a `code`
  expression that checks the implementation. `scripts/verify_literature.py` writes `literature/verification.md`,
  and pytest fails if any claim fails. A new equation needs a claim before it is merged.

## 4b. Version control, GitHub and writing style

`.gitignore` decides what goes to GitHub. Last checked on 2026-12-06, without git, by copying exactly the files it
lets through into a clean folder: 1770 files (~21 MB, largest < 1 MB), no file containing `$HOME` or the user name,
a fresh `.venv` from `requirements.txt`, pytest 26 passed and 2 skipped (both need `literature/text/`), and
`robustness.py` and `make_ics.py --res ref` reproducing `robustness.md` and `ics.hdf5` byte for byte.
- Tracked: all code (`nbody/`, `scripts/`, `tests/`), `README.md` (public overview in plain language; keep its numbers
  in step with `robustness.md`), `LICENSE` (MIT), `CLAUDE.md`, `nbody/build.md` (SWIFT commit pin and SHA-256 sums of
  the EAGLE table archives), `params_template.yml`, `pytest.ini`, `requirements.txt` (exact `pip freeze` of `.venv`,
  Python 3.14.4), `literature/{manifest,claims,fetch_report}.json`, the `outputs/` figures, the reports
  `robustness.md`, `validation_nbody.md`, `figure_captions.md` and `equilibrium_summary.md`,
  `nbody/run/robustness_summary.json`, and for the 5 production runs (`ref`, `ref_s2`, `ref_s3`, `ref_dm4`, `recal`)
  `ics_metadata.json` + `full/reduced/q_*.npz` (per-snapshot diagnostics, ~14 MB). These are enough to rerun
  `robustness.py` without the snapshots.
- Kept local only (user decision, 2026-12-06): `literature.md`, `literature/verification.md` (quotes paper excerpts
  and is rewritten by every pytest run), the raw tables `outputs/nbody/equilibrium_{ref,ref_adiabatic_nodiff,recal}.md`
  (summarized in `equilibrium_summary.md` and `fig_n0`) and `outputs/nbody/nbody_disk_ref_caption.md`. They stay on
  disk and keep their roles in this file. Tracked files must not point readers to them (no "literature.md caveat N"
  in code comments or generated reports).
- Never tracked: `literature/{pdf,html,text}/` (copyright; private use only), `nbody/codes/` (SWIFT is its own git
  repo), `nbody/tables/`, all other files under `nbody/run/` (snapshots, restarts, maps, logs; SWIFT's `params.yml`,
  `used_parameters.yml` and `command.txt` embed absolute local paths), `*.hdf5`, `*.mp4` (the 67 MB movie exceeds
  GitHub's 50 MB warning; attach it to a GitHub release instead), `.venv/`, caches, `.DS_Store`,
  `.claude/settings.local.json`.
- Do not force-add (`git add -f`) an ignored file. To change what is tracked, edit `.gitignore` and repeat the checks
  below. If the venv changes, regenerate `requirements.txt` with `.venv/bin/python -m pip freeze > requirements.txt`.
- Never run git commands (init, add, commit, push, gh) yourself: write them out for the user (user decision,
  2026-12-06). The literature archive must never reach a public repo.
- Writing style for every tracked file, including strings that generate reports and captions (user decision,
  2026-12-06): no em or en dashes (use a hyphen, "to", or rewrite), no arrows, no "..." ellipses, no all-caps
  emphasis (acronyms, constants and PASS/FAIL status labels are fine), no bold lead-ins in prose, and no filler such
  as "In short". Lower-case file names, except `README.md`, `LICENSE` and `CLAUDE.md`, which tools look up by name.
  Math minus signs (−) and symbols such as ±, ×, σ and ☉ are notation and stay.

Before every commit, run these checks from the project root:
```
.venv/bin/python -m pytest -q                          # must pass
git add -A && git status --short | head -50             # review what is staged
git grep --cached -l "$HOME"                           # must print nothing (no local paths)
git ls-files -z | xargs -0 du -k | sort -n | tail -3   # no file near 50 MB
git check-ignore -q literature/pdf/x && echo "literature archive ignored: OK"
```

One-time setup:
```
git init -b main
git add -A
git commit -m "Initial commit: isolated MW-mass halo disc formation (SWIFT N-body + SPH)"
gh auth status                                          # must show the logged-in GitHub account
gh repo create <repo-name> --private --source=. --remote=origin --push
#   without gh: create an empty repo (no README/licence) on github.com, then
#   git remote add origin git@github.com:<user>/<repo-name>.git && git push -u origin main
```
Day-to-day: `git status`, `git add <files>`, `git commit -m "<message>"`, `git push`. Movie as a release asset:
`gh release create v<date> outputs/nbody/nbody_disk_ref.mp4 --title "<title>" --notes "<notes>"`.

Reproducing from a fresh clone (needs `brew install poppler ffmpeg` plus the SWIFT prerequisites in `nbody/build.md`):
```
git clone git@github.com:<user>/<repo-name>.git && cd <repo-name>
python3.14 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -I scripts/fetch_literature.py && .venv/bin/python -m pytest -q
.venv/bin/python nbody/robustness.py                    # works from the tracked q_*.npz alone
# Full rerun: build SWIFT + tables (nbody/build.md), then follow §5 (make_ics, run_swift, analyze, figures, movie).
```

## 5. How to run and current status

SWIFT must be built once; see `nbody/build.md`.
```
.venv/bin/python -I scripts/fetch_literature.py   # archive papers (PDF + HTML + text)
.venv/bin/python scripts/verify_literature.py     # 57 claims vs PDF & HTML & code
.venv/bin/python -m pytest -q                     # tests (+ literature verification)
.venv/bin/python nbody/make_ics.py --res ref            # or recal (EAGLE Table 2 resolutions)
.venv/bin/python nbody/run_swift.py --res ref --adiabatic --t-end-gyr 2   # IC equilibrium test (no cooling)
.venv/bin/python nbody/check_equilibrium.py ref [adiabatic_nodiff]   # report + fig_n0 (diagnostic: run_swift.py --adiabatic --no-conduction --tag _nodiff)
.venv/bin/python nbody/run_swift.py --res ref --t-end-gyr 10 --threads 8  # full EAGLE physics (~35 min Ref; dumps restarts)
.venv/bin/python nbody/analyze.py --res ref [--watch --keep-every 1]      # diagnostics + maps (movie needs EVERY snapshot)
.venv/bin/python nbody/make_nbody_figures.py      # outputs/nbody/fig_n1 to n5 (.pdf/.png), figure_captions.md, validation_nbody.md
.venv/bin/python nbody/make_nbody_movie.py        # 4K, face-on + edge-on, t stamp + 10 kpc scale bar (~5 min)
.venv/bin/python nbody/robustness.py            # controlled experiment: robustness.md + fig_n6 (after the figures script)
```
Disk budget: a Ref snapshot is ~7.5 MB (401 snapshots for 10 Gyr ≈ 3 GB); a Recal snapshot is ~60 MB. Snapshots,
tables and the SWIFT checkout live under `nbody/` and are not to be committed.

Current runs: `nbody/run/ref/full`: Ref, 0-10 Gyr, 401 snapshots, restart files, 10 Mpc box, ICs regenerated
2026-12-05 and byte-reproducible. The superseded run `ref_oldics` (old ICs, 1.2 Mpc box, 24% of baryons lost) and the
batch logs in `nbody/run/queue/` were deleted on 2026-12-06 (user decision). IC equilibrium was re-tested on the production ICs (2026-12-05;
`nbody/run/ref/adiabatic` and `adiabatic_nodiff`). Both fail the stated criterion only at r ≲ 5 kpc. Conduction off stays
within ≈1.5σ Poisson, so the ICs are fine and the core drain is SPHENIX conduction (caveat 17). An unexplained ≈1.5% gas loss
across R200 appears in both (see `outputs/nbody/equilibrium_summary.md`).

Known misses (Ref, IC seeds 1-3, mean ± σ_seed over t = 9-10 Gyr; `outputs/nbody/validation_nbody.md`, recorded
2026-12-05, **not tuned**; Δ = (value − target)/√(σ_target² + σ_seed²)):
- M★ = 2.09 ± 0.11e10 M☉: −2.9σ vs the MW (5 ± 1e10), 0.57× the Moster+13 SHMR (isolated halo, primordial gas, no
  accretion). Resolution-dependent: Recal gives 1.5e10.
- V_c(R0) = 142 ± 5 km/s vs 238 ± 15 (−6.1σ); robust. The halo's own V200 is 147 km/s, and the baryons are too few and
  too extended to raise V_c at R0 as in the MW.
- Stellar R_d = 3.96 ± 0.44 kpc (+2.0σ vs 2.6 ± 0.5; robust) and r_1/2 = 7.39 ± 0.62 kpc (+1.7σ in 0.2-dex units vs
  Kravtsov; heating-sensitive, borderline). The disc keeps growing after ~3 Gyr. Seed 1 alone (R_d 4.4) was the high draw.
- h_thin = 277 pc is below ε = 700 pc: unresolved, not compared. h_thick = 1.75 ± 0.08 kpc is +4.3σ but heating-sensitive
  (DM×4: 1.18 kpc). σ_z of stars older than 2 Gyr at R0 is 51 ± 2 km/s (MW thick disc 50 ± 5, old thin disc 25 ± 5).
- The figures show the seed mean with the seed range shaded; fig_n3(a), fig_n5 and the movie show seed 1 only.
- SPHENIX artificial conduction drains gas from the hot core (caveat 17).
- Controlled experiment complete (2026-12-05; `outputs/nbody/robustness.md`, t = 9-10 Gyr means). Robust: R_d = 3.96 ± 0.44 kpc
  (seed mean; the single-run 4.4 above was the high draw), V_c(R0) = 142 ± 5, σ_z(R0) = 48 ± 2, M_hot. Resolution-dependent:
  M★ (Recal 1.5e10 vs 2.09 ± 0.11e10, z = −4.5), SFR (z = −2.01, borderline). Heating-sensitive (DM×4): h_thick
  (1.18 vs 1.75 kpc, z = −6.3), r_1/2 (z = −2.006, borderline), M_cold (z = +2.4). h_thin unresolved.
  Open: Recal (m_DM 8× lighter) barely lowers h_thick (z = −1.4), unlike DM×4. Pure m_DM-driven heating would predict
  a larger drop, but Recal also changes subgrid parameters and ε, and is one realization. Unexplained; do not over-claim.
