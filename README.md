# Growing a disc galaxy in a Milky-Way-sized halo

I put a ball of hot gas inside a Milky-Way-sized dark-matter halo (1.1 × 10¹² M☉), let it cool for 10 Gyr, and
watched it form a spinning disc with stars. The simulation runs in [SWIFT](https://github.com/SWIFTSIM/SWIFT),
using SPH for the gas and the EAGLE recipes for cooling, star formation and supernova feedback.

It's one isolated halo, not a cosmological simulation. Nothing falls in from outside, there are no mergers or
black holes, and the gas starts out metal-free. Time t counts from when the gas starts cooling.

![The disc face-on and edge-on at t = 10 Gyr (isolated halo, not cosmological)](outputs/nbody/nbody_disk_still_ref_t10.0.png)

## What I wanted to know

Which features of the disc are real, and which are artefacts of the simulation? To find out, I ran the same
setup 5 ways and compared them between t = 9 and 10 Gyr:

- 3 runs that differ only in their random seed (`ref`, `ref_s2`, `ref_s3`), to see how much results scatter by chance.
- 1 run with 4 times as many, lighter dark-matter particles (`ref_dm4`), to see if heavy DM particles heat the stars.
- 1 run at 8 times finer mass resolution (`recal`), to see if the answer depends on resolution.

I decided how to judge each run before looking at the results, and I didn't tune anything to match the Milky Way.

## What I found

| | This disc (mean ± scatter of 3 seeds) | Milky Way | Holds up? |
|---|---|---|---|
| Stellar mass | 2.1 ± 0.1 × 10¹⁰ M☉ | 5 ± 1 × 10¹⁰ M☉ | Depends on resolution (1.5 × 10¹⁰ at finer resolution) |
| Rotation speed at 8.2 kpc | 142 ± 5 km/s | 238 ± 15 km/s | Yes |
| Disc scale length | 4.0 ± 0.4 kpc | 2.6 ± 0.5 kpc | Yes |
| Half-mass radius of stars | 7.4 ± 0.6 kpc | not compared | Partly, it shrinks to 5.9 kpc with more DM particles |
| Thick-disc height | 1.75 ± 0.08 kpc | not compared | No, it drops to 1.18 kpc with more DM particles |
| Thin-disc height | 277 pc | not compared | Too thin to resolve (gravity is smoothed over 700 pc) |
| Vertical star velocity at 8.2 kpc | 48 ± 2 km/s | not compared | Yes |

Compared with the Milky Way, the disc has too few stars, is too spread out and spins too slowly. Those results
hold up across the runs. The thick disc is a different story: it is puffed up by numerical heating.

More detail is in [`robustness.md`](outputs/nbody/robustness.md), [`validation_nbody.md`](outputs/nbody/validation_nbody.md)
and the figures in [`outputs/nbody/`](outputs/nbody/), with captions in [`figure_captions.md`](outputs/nbody/figure_captions.md).

## What's where

| Path | What it is |
|---|---|
| `nbody/nbcore/` | The physics: cosmology, halo profile, initial conditions |
| `nbody/*.py` | The pipeline, in order: make ICs, run SWIFT, analyze, figures, movie, compare runs |
| `nbody/params_template.yml` | Every SWIFT setting, each with the paper it comes from |
| `nbody/run/*/full/reduced/` | Measurements from every snapshot of the 5 runs |
| `literature/` | The papers used, plus checks that every equation in the code matches its paper |
| `tests/` | Tests for the physics and the initial conditions |

## Run it

You need Python 3.14.

```
python3.14 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q             # run the tests
.venv/bin/python nbody/robustness.py      # redo the run comparison from the saved measurements
```

To rerun the simulations from scratch, first build SWIFT and download its tables ([`nbody/build.md`](nbody/build.md)).
Each Ref run takes about 35 min on 8 threads and writes about 3 GB. The Recal run is much bigger.

```
# initial conditions
.venv/bin/python nbody/make_ics.py --res ref
.venv/bin/python nbody/make_ics.py --res ref --seed 2 --name ref_s2
.venv/bin/python nbody/make_ics.py --res ref --seed 3 --name ref_s3
.venv/bin/python nbody/make_ics.py --res ref --dm-supersample 4 --name ref_dm4
.venv/bin/python nbody/make_ics.py --res recal

# simulations
.venv/bin/python nbody/run_swift.py --res ref --t-end-gyr 10 --threads 8
.venv/bin/python nbody/run_swift.py --res ref --name ref_s2 --t-end-gyr 10 --threads 8
.venv/bin/python nbody/run_swift.py --res ref --name ref_s3 --t-end-gyr 10 --threads 8
.venv/bin/python nbody/run_swift.py --res ref --name ref_dm4 --t-end-gyr 10 --threads 8
.venv/bin/python nbody/run_swift.py --res recal --t-end-gyr 10 --dt-snap-myr 100 --threads 8

# measurements
.venv/bin/python nbody/analyze.py --res ref
.venv/bin/python nbody/analyze.py --res ref_s2
.venv/bin/python nbody/analyze.py --res ref_s3
.venv/bin/python nbody/analyze.py --res ref_dm4
.venv/bin/python nbody/analyze.py --res recal --vc-every 2

# figures, movie (needs ffmpeg) and the run comparison
.venv/bin/python nbody/make_nbody_figures.py
.venv/bin/python nbody/make_nbody_movie.py
.venv/bin/python nbody/robustness.py
```

## License

The code is under the MIT License (see [`LICENSE`](LICENSE)).
