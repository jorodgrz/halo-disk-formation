# IC equilibrium: diagnosis (Ref resolution, 2 Gyr adiabatic runs)

The criterion was fixed in advance: |ΔM_DM|, |ΔM_gas| < 5% and |ΔT| < 10% for 4ε < r < R200. Inner bins
(r ≲ 3.5 kpc) contain about 370 to 500 particles, so their Poisson noise is 4.5 to 5.2% and the 5% threshold cannot
be tested there.

| Run | ICs | SPHENIX conduction | gas ΔM(<r) at 2.8 / 4.0 / 4.8 / 6.9 kpc | verdict |
|---|---|---|---|---|
| ref/adiabatic (first) | Kaufmann Eq. 1, no rotation term | on | (at 0.9 Gyr: whole halo −1 to −2%, 3 to 5σ) | gas over-supported by rotation; fixed |
| ref/adiabatic | + shell-averaged rotation term | on | −34.6 / −15.1 / −9.1 / −3.9% | central drift remains |
| ref_soft/adiabatic | + SWIFT softened gravity (Schaller+24) | on | −33.8 / −14.9 / −8.3 / −3.7% | softening is not the cause |
| ref_soft/adiabatic_nodiff | same | off (diagnostic) | −6.2 / +0.1 / +1.8 / +0.1% | equilibrium within ≈1.2σ Poisson |

These four runs used the earlier ICs and a 1.2 Mpc box (2026-12-04). Their raw data were deleted on 2026-12-05,
so the numbers above are the record.

DM is in equilibrium in every run. The Lagrangian radii r10, r50 and r90 hold to < 1% over 2 Gyr.

Conclusion: the ICs are in equilibrium. The central gas drift comes from SPHENIX artificial conduction
(Borrow+22) acting on the IC's radial temperature gradient (T rises from about 6e5 K at 3 kpc to about 9e5 K at
17 kpc). Production runs keep the published scheme unchanged: conduction on, as in Borrow+22 and the EAGLE-type
SWIFT runs. With cooling on, the central cooling time is far shorter than this Gyr-scale drift, so the effect
should be minor there. That has not been measured yet.

## Re-test on the production ICs (2026-12-05: regenerated ICs, 10 Mpc box)

Runs `nbody/run/ref/adiabatic` (conduction on, as in production) and `nbody/run/ref/adiabatic_nodiff`
(`run_swift.py --no-conduction`, a diagnostic only), 2 Gyr each. Figures: `fig_n0_equilibrium_ref` and
`fig_n0_equilibrium_ref_adiabatic_nodiff`. Both fail the criterion as stated, and in both the failure is confined
to r ≲ 5 kpc.

| r [kpc] | N_gas | Poisson 1/√N | gas ΔM(<r), conduction on | gas ΔM(<r), conduction off | DM ΔM(<r) (on / off) |
|---|---|---|---|---|---|
| 2.8 (4ε) | 370 | 5.2% | −31.9% | −7.8% | −6.1 / −6.4% |
| 4.0 | 672 | 3.9% | −16.2% | +0.9% | −3.3 / −0.1% |
| 4.8 | 927 | 3.3% | −7.4% | +1.8% | −2.6 / +1.8% |
| 6.9 | 1821 | 2.3% | −3.6% | −0.7% | −3.2 / −0.9% |
| 10 to 100 | ≥ 3306 | ≤ 1.7% | within ±0.7% | within ±2.7% | within ±1.2% |
| R200 = 218 | 96201 | 0.3% | −1.4% | −1.6% | 0.0 / 0.0% |

ΔM values are at t = 2 Gyr. The gas temperature changes by at most 5.4% (on) and 3.4% (off), which passes the 10%
criterion. The DM Lagrangian radii r10, r50 and r90 go from 19.9 to 20.1, 83.4 to 83.3 and 183.5 to 183.2 kpc
(< 1%).

The diagnosis above holds on the production ICs:
- With conduction off, the gas is in equilibrium within ≈1.5σ Poisson at every radius from 2.8 to 100 kpc.
- With conduction on, gas drains from the core (−32% inside 4ε, −16% inside 4 kpc). This is numerical heat
  transport by the artificial conduction.
- The innermost DM bin (−6%, ≈1.2σ) is consistent with noise, and the DM Lagrangian radii hold to < 1%.

One new effect is small and unexplained. Both runs lose 1.4 to 1.6% of the gas inside R200, which is ≈5σ given the
0.3% Poisson noise. About 1,300 to 1,500 gas particles cross R200 outward. Gas beyond 300 kpc moves outward at a
median 7.5 km/s, and the IC gas extends to 538 kpc with no confining medium outside it. The outer boundary
relaxing is a likely cause, but this has not been checked. The production run's hot halo is affected at about the
1.5% level.

## Recal ICs (2026-12-05; `nbody/run/recal/adiabatic`, conduction on, 2 Gyr, 100-Myr snapshots)

Figure: `fig_n0_equilibrium_recal`. This run also fails the criterion as stated, for the same reason as Ref, but
the effect is smaller and confined to smaller radii:

| r [kpc] | N_gas | Poisson | gas ΔM(<r) Recal | gas ΔM(<r) Ref | DM ΔM(<r) Recal |
|---|---|---|---|---|---|
| 1.4 (4ε) | 755 | 3.6% | −27.4% | (−47%, inside Ref 4ε) | −6.2% |
| 2.8 | 2863 | 1.9% | −7.5% | −31.9% | −6.8% |
| 4.0 | 5518 | 1.3% | −2.0% | −16.2% | −3.0% |
| 6.9 | 14629 | 0.8% | −0.6% | −3.6% | −1.0% |
| 10 to 100 | ≥ 26817 | ≤ 0.6% | within ±0.7% | within ±0.7% | within ±0.4% |
| R200 | 769764 | 0.1% | −0.7% | −1.4% | 0.0% |

Max |ΔT/T| (4ε < r < R200) = 4.3% (passes). The core gas drain shrinks with resolution, as expected for numerical
conduction acting over the smoothing length. Two details are recorded but not explained:
(i) at Recal the DM inside 3 kpc drops by 3 to 7%, which is 2 to 4σ above Poisson, possibly the DM responding to
the gas drained from the core; (ii) the gas loss across R200 is smaller at Recal (−0.7%) than at Ref (−1.4%), but
still significant. The Recal 10 Gyr run uses the published scheme (conduction on), as Ref did.
