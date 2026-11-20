# CERIDWEN — gotchas & user-error guide

A practical guide to the ways CERIDWEN can be *mis-used* and what happens
when you do. The main hazard is **silent wrong results**: the dict-valued
`theta` plus JAX's clamp/NaN semantics can let bad input through and return a
plausible-looking number. CERIDWEN turns these into **loud errors or
warnings** (see `tests/regression/misuse_report.py` for a live status figure).
Every guard lives in non-jitted construction/setup code or runs only at JIT
*trace* time, so the compiled hot path carries no extra cost.

Run `python tests/regression/misuse_report.py` to regenerate
`tests/regression/figures/misuse_report.png` (a green/red status board).

---

## 1. Metallicity is SOLAR-RELATIVE — and Z_sun is per grid

`theta["logzsol"]` (constant) and `theta["logzsol_bins"]` (one per SFH bin) are
**`log10(Z / Z_sun)`**, with the Z_sun **of the SSP grid you loaded**. `0.0` is solar on
every grid. The keys `theta["Z"]` / `theta["zh"]` (`log10` of the *absolute* metallicity)
raise a `ValueError` that prints the converted value.

- Z_sun is never guessed from `isoc_type`: FSPS changed MIST's `zsol` from 0.0142 to 0.0191
  to 0.0185 (commits `0498750`, `c8752a1`, `1c9d876`) under the same name, so two grids
  labelled `mist` can differ by 0.11 dex. It is resolved at load, in this order:
  an explicit `SSPData.load(..., zsun=)`, the file's own `log10_zsun` provenance, or
  `ceridwen.ssps.grid_metadata.CHASH_TABLE` keyed by the grid's content hash. If none
  applies, loading **raises**; sources that disagree also raise.
- `log10 Z_sun` is the grid's own solar node, so `logzsol = 0` is exactly a grid point.
  `csp.zmet` is the axis in logzsol, `csp.zmet_native` the native axis, and
  `csp.zsun_nominal` / `csp.zsun_source` say what was resolved and from where.
- **Grid ranges** (logzsol): BPASS `[-2.30, +0.30]` (Z_sun = 0.020), MIST/aMIST
  `[-2.50, +0.50]` (Z_sun = 0.0185; 0.0142 for grids built with python-fsps <= 0.4.7).
- **On MIST and aMIST grids `logzsol` is `[Fe/H]`**, not the total metallicity: FSPS loads
  each node from `isoc_feh_<tag>_afe_<a>`, so every `[alpha/Fe]` plane shares one `[Fe/H]`
  axis. The *native* values there are FSPS labels `log10(Z_sun 10^[Fe/H])`, not MIST's
  physical initial Z (which is 0.0164 at `[Fe/H] = 0`, Dotter+2026 Table 1). On an alpha
  grid the total metallicity is the derived `logzsol_total`
  = `[Z/H]` = `logzsol + log10(1 - x + x 10^[alpha/Fe])`, `x = 0.687490`
  (`ceridwen.ssps.grid_metadata.logzsol_total`).
- The **gas** metallicity `theta["gas_logz"]` is solar-relative too:
  `log10(Z_gas / Z_sun,neb)` on the CLOUDY axis (Byler+2017), which spans `[-1.98, +0.20]`
  for the MIST/Padova/PARSEC grids and `[-1.3, +0.3]` for BPASS. `CSPBasis(gas_tied=True)`
  ties it to the stars, `gas_logz := logzsol` (Prospector's convention); `gas_logz` is then
  not a parameter, and giving one anyway raises. The tie sets the same *number* on two axes
  with different solar references (the SSP grid's Z_sun, the CLOUDY grid's); that is the
  FSPS/Prospector meaning of "gas metallicity = stellar metallicity", not equal absolute Z.
- **Guards:** out-of-grid values warn at construction and name the grid's Z_sun; a value or
  prior that lies entirely below `logzsol = -1.2` warns that it looks like an absolute
  `log10 Z`; a *bounded* prior wider than the grid raises, and so does a constant transform
  outside it. The one route that cannot be checked at construction is a transform whose value
  depends on sampled parameters: it is not checked (no warning), and the forward model clamps at the
  grid edge (`csp.check_param_ranges(theta)` on your own draws is the check).
- The FSPS manual (`$SPS_HOME/doc/sps.tex`) still prints `Z_sun = 0.0191` for MIST, which
  contradicts its own source (0.0185). CERIDWEN follows the source and the grid axis.

## 2. `theta` is a dict — typos are silently ignored

A mistyped key (`logmas` for `logmass`, `gas_logU` for `gas_logu`, `dust2` for
`diffuse_tau_kc`, …) is simply not read, so the parameter silently takes its
default. **Guard:** `predict()` / `get_spectrum_components()` emit a
`warning` listing unrecognized keys (computed from the dict *keys* at trace
time → zero hot-path cost). Direct `get_spectrum(theta)` calls bypass this —
prefer `predict`/`get_spectrum_components`.

## 3. Metallicity-mode ↔ key mismatch

- `zh_const=True` needs `theta["logzsol"]` (shape `(1,)`); `zh_const=False` needs
  `theta["logzsol_bins"]` (shape `(n_time-1,)`, one per SFH BIN, index 0 = youngest bin),
  constant within each bin. With `gas_tied=True` the gas follows `logzsol_bins[0]`.
- The per-node `theta["logzsol_hist"]` was removed: the model only used its bin means
  `0.5*(zh[k]+zh[k+1])`, so one alternating combination of the nodes (+a, -a, +a, ...)
  changed nothing and the sampler drifted along it. It raises wherever it appears and prints
  the bin means, which give the same model. Priors set on nodes do not translate: give them
  per bin.
- A mismatch raises a clear `ValueError` at construction naming the fix, and supplying
  both `logzsol` and `logzsol_bins` raises as well.
- `theta["Z"]` / `theta["zh"]` raise wherever they appear — theta, `priors`,
  `free_param_init`, `transforms` — with the converted value in the message.

## 4. SFH pitfalls

- **NaN/Inf SFH** → **`ValueError` at construction.**
- **Negative SFR** (e.g. from an unconstrained sampler — sample `log SFR`!) is
  clipped to ≥0 internally → ~zero flux. **Warned at construction.**
- **`sfh` length.** `sfh_interp="step"` takes one SFR per bin, `(n_time-1,)`, as
  Prospector's FastStepBasis: `logsfr_ratios_to_sfh` with `n_time-2` ratios (adjacent bins)
  and `sfh_times_yr=csp.sfh_times`. A per-node `(n_time,)` SFR raises in step mode (it
  entered only through its bin means, so one combination of the nodes was invisible and a
  continuity prior on node ratios was not a prior on the bins); the error prints the bin
  means. `"linear"` takes `(n_time,)` (FSPS's tabular SFH), or `(n_time-1,)` mapped to
  nodes. An `sfh` transform of the wrong length is refused when the `SedModel` is built;
  other lengths raise an `AssertionError`.
- **Metallicity & SFR units are identical across all four
  `calculate_ssp_weights_*` calculations.** Metallicity (`theta["logzsol"]` for
  constant-Z, `theta["logzsol_bins"]` for time-varying) is `log10(Z/Z_sun)` on the
  `self.zmet` logzsol axis in **every** variant; the
  SFR history `theta["sfh"]` is a linear rate floored identically at `1e-30`
  everywhere, so `const_zh == var_zh` for a constant metallicity history, also
  for (near-)zero SFR nodes (regression-tested in `test_misuse.py`).
- `lookback_time` fixes the number of nodes and the bin structure at
  construction and is not a free parameter, but a `theta['lookback_time']`
  supplied at predict time (a registered `lookback_time` transform, in Gyr)
  overrides the construction grid for that evaluation, and with
  `track_zred_age=True` the grid is rescaled to `age(zred)`. Its *length* can
  never change after construction.
- **What `logmass` means is fixed by the construction grid.** The SSP weights
  sum to the integral of `theta['sfh']` over `csp.sfh_times` (or a predict-time
  `theta['lookback_time']`). The `track_zred_age` rescaling keeps that mass: the
  SFR is scaled by `T_grid / age(zred)` as the grid is stretched. So normalise
  the SFH on the construction grid, `logsfr_ratios_to_sfh(...,
  sfh_times_yr=csp.sfh_times)`, for a fixed or a free redshift, and `logmass` is
  the formed mass (`PostProcess` `mass_formed = 10**logmass`, test
  `tests/csp/test_sfh_mass_normalisation.py`). A directly sampled `sfh` that does
  not integrate to 1 M_sun makes `logmass` a scale, not a mass.

## 5. Observations must be set up before `predict`

- Call `obs.setup_for_model(wave_model[, …])` once before the first
  `predict`/JIT trace. **Guard:** `Spectrum.predict` / `Lines.predict` raise
  a clear `RuntimeError` instead of a cryptic `AttributeError`.
- `Photometry.predict` before `setup_for_model` raises `RuntimeError` (no
  rest-frame fallback).
- **All-zero uncertainties** → `ValueError` at construction.
- **Non-finite flux or non-finite / non-positive uncertainties** are masked at
  construction, with a warning when your mask did not already exclude them; the
  likelihood never sees them (not in the value, not in the gradient).
- **Unknown filter name** → `FileNotFoundError` listing every `.par` file tried.
  Lookup order: `Photometry(filter_directory=...)` alone when given (no
  fallback); otherwise `$CERIDWEN_FILTER_DIR`, then the bundled library.
- **A filter name in both `$CERIDWEN_FILTER_DIR` and the library** → the
  `$CERIDWEN_FILTER_DIR` file is used, with a `UserWarning` naming both paths.
  A stale variable in your shell changes every fit that uses that name.
- **`Filter` objects in `Photometry(filters=...)`** are reloaded by name. One
  built with `data=`, or read from a file other than the one its name resolves
  to, raises `ValueError` (it used to be replaced by the library file
  silently); pass the name and `filter_directory=` instead.
- `SedModel` calls `setup_for_model` for every observation at construction, so
  you never call it yourself there. If you replace `model.observations`
  afterwards, call `model.setup_observations()` (it also drops the cached
  jitted predictors); `fitSED(model, observations)` does this automatically. A
  `Spectrum` needs `wavelength=` at construction for this (flux may come later).
- `eline_scaling` is a **fraction / direct multiplier** on the model emission
  lines: `1.0` = no aperture loss, `0.65` = lines at 65%, `2.0` = lines doubled.
- `eline_scaling` vs `spectrum_scaling` — **two different calibrations, do not
  conflate.** `eline_scaling` scales the emission-**LINE** component only
  (the `Lines` observation). `spectrum_scaling` scales the whole **`Spectrum`**
  prediction onto the photometric flux scale. Neither touches the photometry,
  and the two are independent. The lines inside the `Spectrum` prediction are
  not scaled by `eline_scaling`: the spectrum is governed solely by
  `spectrum_scaling`, so a joint Spectrum + Lines fit that needs a free spectrum
  level must give `spectrum_scaling` a prior.
  Sampling `eline_scaling` in a model whose observations include no `Lines` raises at
  `SedModel` construction (it would be sampled without being used).
- `spectrum_scaling` acts on `Spectrum` **only** (a no-op for pure photometry/line
  fits). In the nebular-free `CSPBasis_afe` it is the *only* spectrum
  level knob (there are no lines, so `eline_scaling` is inert there).
- `spectrum_calib` is the wavelength-dependent companion of
  `spectrum_scaling`: Legendre coefficients `c_1..c_order` (shape `(order,)`)
  multiplying the `Spectrum` prediction by `1 + sum_k c_k P_k(x)`, `x` = observed
  pixel wavelength mapped onto [-1, 1] over **all** pixels of `obs.wavelength`
  (mask-independent, so the coefficients keep their meaning across runs). No
  `c_0` term: the level is `spectrum_scaling`. Photometry untouched. Fitting it
  without photometry in the likelihood leaves the continuum shape degenerate
  with dust and age — always keep the photometry in. Order too high eats real
  features; look at the recovered curve (`legendre_design_matrix` rebuilds it
  from the posterior).
- **One calibration per spectrum.** With several spectra use
  `spectrum_scaling_<obs.name>` / `spectrum_calib_<obs.name>`; the plain names then raise
  (ambiguous). With a single spectrum the plain names work.
- **Profiled polynomial.** `Spectrum(polynomial_order=M)` solves the calibration
  (Chebyshev c_0..c_M, level included) inside the likelihood instead of sampling it
  (Prospector's `PolyOptCal`, weights from the noise model). It cannot be combined with a
  sampled `spectrum_scaling` / `spectrum_calib` of the same spectrum (degenerate: refused),
  nor with `marginalize_elines` on that spectrum. `polynomial_order=0` is off (as in
  Prospector), not "a constant". The posterior is conditional on the best-fit polynomial:
  its uncertainty is not propagated, so do not use it where the calibration uncertainty
  matters (marginalise it, below, or sample `spectrum_calib` there).
- **Marginalised polynomial.** `Spectrum(polynomial_order=M, polynomial_mode="marginalize",
  polynomial_prior_sigma=s)` integrates the coefficients out analytically under
  `c_m ~ N(0, s_m^2)` (exact marginal likelihood; the calibration uncertainty reaches the
  posterior and the evidence). `s` is in units of the fractional response. `T_0` is a grey
  scale of prior width `s_0`, so without photometry the level is degenerate with the mass
  within `s_0`. `polynomial_regularization` is refused in this mode (use `s = 1/reg`),
  `polynomial_prior_sigma` is refused in the profile mode (it would be ignored), and a flat
  prior (`inf`) is refused. A sampled `spectrum_scaling` is allowed only with `T_0` pinned
  (`s_0 = 0`); `spectrum_calib`, the outlier mixture, upper limits, `logify_spectrum`, a GP
  `noise` and `marginalize_elines` on the same spectrum are refused. `PostProcess` reports the
  conditional-mean response per draw, not a sampled one.

## 6. Environment & data consistency (not auto-guarded — check yourself)

- **`SPS_HOME`** must point at an FSPS data checkout for the nebular model and
  dust emission (`CSPBasis`/`CSPBasis_afe` raise a `ValueError` at construction
  when `add_neb=True` or `add_dust_emission=True` and neither `sps_home=` nor
  `$SPS_HOME` is set), and at a full python-fsps install for
  `SSPBasis`/`FastStepBasis`.
- **SSP grid ↔ nebular library — auto-enforced.**
  CERIDWEN records the isochrone library in the SSP grid's provenance, and
  `CSPBasis` picks the matching CLOUDY nebular grid automatically; a conflicting
  `isoc_type` passed in `init_neb_params` **raises** rather than loading the
  wrong grid. (A grid without that provenance warns and falls back to
  `'mist'`.) You still must build the SSP grid from the *same* FSPS you
  directly compare against — a MILES grid (`ssp_data.h5`, 5994 λ-points) and a
  BPASS install (15000 points) differ in shape, so a raw ceridwen-vs-FSPS
  comparison would mismatch.
- **Only one `fsps.StellarPopulation` per process.** FSPS keeps global Fortran
  state; constructing a second `StellarPopulation` corrupts the first. CERIDWEN makes them
  only when it builds grids (`SSPData.from_fsps`, `SSPDataAfe`, `SSPBasis`, and the AGB-dust
  shell, which makes two); fitting reads grid *files*, and the nebular model reads files too.
- **Apple GPU = float32, automatically.** With jax-graft installed (part of `pip install
  ceridwen` on macOS 26 / Apple Silicon / Python >= 3.12) the Apple GPU is JAX's default
  backend and `import ceridwen` turns `jax_enable_x64` OFF for the process, with one warning.
  Everything then runs in float32: `ceridwen.precision.float_dtype()` is the dtype to use for
  device arrays, never a literal `jnp.float64`. The observation layer rescales each
  observation's data by a power of two so cgs fluxes (sigma ~ 1e-31) survive float32, and the
  reported ln L / ln Z have the constant added back (`likelihood.float32_rescaling`).
  `marginalize_elines=True` is refused in float32. `JAX_PLATFORMS=cpu` gives a float64 fit on
  the CPU; `CERIDWEN_X64=1` on the GPU is refused at import. See `docs/mac_gpu.md`.
- **Evidences are comparable only at equal precision and sampler settings.** A float32 fit's
  ln Z is 1-2 nats below the float64 value of the same data at the same settings, and doubling
  `num_inner_steps` moves it by as much (`docs/mac_gpu.md`, "Speed"). Compare ln Z, and form
  Bayes factors, only between fits with the same precision, `num_live`, `num_delete` and
  `num_inner_steps`; the result file records them (`config/precision`, the sampler attrs).
- **`jax>=0.9.0`** (as `pyproject.toml` pins it).
- **Two environment switches change the numerics of every fit** and warn at import:
  `CERIDWEN_X64=0` turns float64 off anywhere (the float32 mode of the bullet above, on a
  CPU or CUDA device: a test of that mode, not a precision to fit in when float64 is
  available), and `CERIDWEN_MATMUL_PRECISION=<value>` sets JAX's default matmul precision
  (e.g. `high`: TF32 on GPU). Check your shell does not carry them over.

## 7. Broadening: where the widths come from

- There are exactly three widths and each is set once: the galaxy's
  `sigma_gal` / `sigma_gas` in `Kinematics` (on `SedModel`), the instrument's
  LSF in `Instrument` (on each `Spectrum`), the library resolution in the SSP
  grid (read automatically). Nothing else broadens anything: `get_spectrum`
  applies no velocity broadening, and neither the CSP nor `Spectrum` takes a
  width argument of its own.
- `Kinematics(sigma_gal=...)` has no default; `SedModel` defaults to
  `DEFAULT_KINEMATICS = Kinematics(sigma_gal=300.0)` (stars and gas); `SedModel.summary()`
  and the `fitSED` banner show it. A float is fixed, a string is a theta key. **Guards:** a key missing from
  `theta` → `KeyError` (no prior → the usual warning); a fixed width that is
  *also* in `theta` → `ValueError`; a bounded prior reaching above `sigma_max`
  (2000 km/s) → `ValueError`; a sampled value above `sigma_max` is clipped
  (zero gradient there, so keep the prior inside).
- `Instrument` puts the unit *and* the R convention in the constructor name
  (`R_fwhm`, `R_sigma`, `fwhm_aa`, `sigma_aa`, `sigma_kms`, `fwhm_kms`); there
  is no plain `R`. Non-positive or non-finite widths, an array without `wave=`,
  or an array not covering the spectrum's pixels → `ValueError`.
- Library subtraction: instrument finer than the library at some pixels →
  warning with the pixel count and range; the continuum stays at library
  resolution there, which is the correct model for a grid coarser than the
  instrument (`C3K_lr` at 70 km/s, say). A whole-spectrum warning with a
  high-resolution grid means a wrong `Instrument` unit. `instrument=None`
  subtracts nothing.
- Photometry is computed from the `sigma_gal`-broadened spectrum by default
  (`SedModel(broaden_photometry=True)`); < 5e-4 mag for broad bands at
  300 km/s, per-cent level for a narrow band with a line on its edge. With
  `broaden_photometry=False` nothing in the photometry is broadened: the
  continuum enters the filters at model-grid resolution and the lines as delta
  lines, so `sigma_gas` plays no role there. A mock made
  with one setting must be fitted with the same setting
  (`examples/quickstart.py` sets it False for that reason).
- **Lines in the photometry are not painted.** Each line adds its observed flux
  times the filter's response to it (`ceridwen.observation.line_photometry`): a
  delta line, `T(lambda_obs)`, without `broaden_photometry` (Prospector's choice),
  and with it the exact integral of a Gaussian of `sigma_gas` against the filter,
  which keeps the smoothing of a filter edge (the two differ only for a line within a
  few sigma of an edge, by about sigma^2 T''/2). Both conserve the
  line flux for any width. At a fixed redshift and `sigma_gas` this is one exact
  matrix; at a sampled redshift or `sigma_gas` a table of the exact integral (exact
  for delta lines; a sampled width to <= 1.3e-5 of a band's response, for a line on a
  filter edge, 1e-7 typical). `csp._force_paint_lines = True` instead paints the lines on
  the model grid at the pixel floor (a reference path; on coarse infrared pixels it
  gets a line's flux to ~1e-4).
- **Photometry integrates the model pixels.** The filter integral is exact for a
  spectrum linear between the model pixels and a filter linear between its own points
  (`FilterSet.flux_weights`), so a feature narrower than the filter grid keeps its flux.
  Before 1.0.14 the spectrum was sampled at the filter grid: a line at the old pixel floor
  lost or gained 0.4 % of its flux through a band (median; up to 4.9 %), and continua were
  0.8-2.5e-4 high.
- **Line width floor.** On the model grid a line is at least `res_floor_fwhm_px`
  pixels wide as a FWHM (`NebularModel`, default 2, sigma = 2 px / 2.355, as FSPS).
  The old `res_floor_factor` (pixels per sigma) raises with the conversion
  (`res_floor_fwhm_px = res_floor_factor x 2.355`).
- `add_neb=False` + a `Lines` observation is refused at `predict` in every
  basis (`ValueError`), not answered with zeros.
- `Lines` (integrated fluxes) never see a width: they are read directly from
  the grid (blends summed).

## 8. `FastStepBasis` (FSPS-backed)

- It wraps FSPS Fortran and is **not** JIT-compatible (do not `jax.jit` it).
- `convert_sfh(agebins, mformed)` builds the FSPS tabular SFH from
  `agebins` (log10 yr) without validating the bin spacing; use increasing,
  non-overlapping bins or FSPS rejects the table ("Ages must be increasing").

## 9. Cosmology and distances

- `CSPBasis(cosmo=...)` is **required** (`TypeError` otherwise). Use the
  presets `Cosmology.planck18()`, `planck15()`, `wmap9()`, or
  `Cosmology.flat(H0, Om0)`, `from_name`, `from_astropy`. Ages come from the
  cosmology, `csp.age_at(z)` / `cosmo.age(z)`; a `tuniv=` argument is a `TypeError`.
- `SedModel` refuses a fixed-`zred` fit whose oldest SFH node is more than
  0.5 % older than the universe at that redshift; the message gives both
  numbers. `linspace(0, 13.8, n)` still passes at `z = 0` (13.787 Gyr under
  Planck18) but not at `z = 0.5` (8.59 Gyr). Not checked when the CSP
  rescales the grid itself (`track_zred_age=True`, which acts on a fixed
  non-zero `zred` as well) or a `lookback_time` transform supplies it.
- `SedModel(cosmo=...)` is accepted only when equal to `csp.cosmo`;
  different values raise, because the CSP is what evaluates distances and
  ages.
- `zred = 0` means **no flux factor** (predictions in `L_sun/Hz x
  10^logmass`), not "a source at 10 pc" and not physical maggies. For a
  nearby object pass `lumdist_mpc=` to `SedModel`; a negative (blueshifted) `zred` without
  `lumdist_mpc` raises. The summary and the
  `fitSED` log print which case is in force; check them. `lumdist_mpc`
  makes `SedModel` inject `zred` (even 0) into theta, so with
  `track_zred_age=True` the SFH grid is rescaled to `age(zred)` exactly as
  for any fixed non-zero redshift. The rescaling keeps the formed mass
  (section 4): `logmass` stays the formed mass at every `zred`.
- The cosmology is written to the HDF5 result (`cosmo_*` attrs).
  `ceridwen.result_cosmology(path)` reads it back; a file without them raises
  `KeyError`.
- `csp.cosmo` is read-only: assigning it after construction raises, because
  compiled predictions would keep the old one. Build a new basis.
- `CSPBasis`/`CSPBasis_afe` refuse unknown keyword arguments
  (`TypeError`): `tuniv=`, a misspelt `cosmolgy=`, or `add_neb=True` on
  `CSPBasis_afe`, which has no nebular module, all raise.
- Two warnings you will see and should read: `SedModel(zred=0)` with
  observations ("NO flux factor"), and `lumdist_mpc` together with
  `zred > 0` ("replaces D_L(zred)"). `Cosmology.flat(0.3, 0.7)` is a
  `ValueError` (H0 outside 10-1000 km/s/Mpc: the order is H0, Om0).
- With a redshift (or `lumdist_mpc`) in force the predictions are physical:
  `Photometry` in AB maggies, `Spectrum` in observed-frame F_nu
  [erg s^-1 cm^-2 Hz^-1] (cgs), `Lines` in erg s^-1 cm^-2. The flux factor is
  `ceridwen.cosmology.flux_factor_cgs` (`flux_factor_maggies` is an alias of
  the same function; despite its name it does not return maggies).

## 10. Nested-sampling weights are aligned with the samples

- `result.log_weights` of a BlackJAX NSS fit are computed by
  `ceridwen.sampler.ns_weights.nested_log_weights(logL, logL_birth)` in the
  order of `result.samples`, so `samples[p]` and `log_weights` zip directly
  (anesthetic's `logw()` sorts by likelihood and drops `logL <= logL_birth`,
  so its weights are not in sample order). `PostProcess` recomputes the
  weights from `log_likelihoods_birth` (stored in every NSS file) and warns
  when the stored ones differ.
- `result.log_evidence` and its error bar come from anesthetic's
  `NestedSamples.logZ()` when anesthetic is installed (it is a core
  dependency); without it, `log_evidence = logsumexp(log_weights)` and the
  error is NaN. Either way `log_weights` are the aligned per-point weights.
  anesthetic draws the error from numpy's global RNG; the adapter seeds it from `rng_key` and
  restores the global state afterwards, so the same key gives the same error bar.
- **Same `rng_key` reproduces a run byte for byte on CPU, not on GPU.** The default slice
  kernel is `"lanes"`; on CPU it gives exactly the dead points of `slice_kernel="stock"`
  (`blackjax.nss`). On a GPU, two runs with the same key, even with the same kernel on two
  GPUs of one node, differ in the last bits (already in setup-time reductions such as the filter
  effective wavelengths), and a late slice decision can then send the run along a different
  but statistically equivalent path (seen once in four `"lanes"` runs: ln Z changed by 2e-5,
  quoted error 0.24). Compare GPU runs by their posteriors and ln Z within errors, never with
  `tobytes()`.

## 11. Sampled redshift, noise terms and fit-time checks

- A sampled `zred` routes `Photometry` through the per-sample filter
  projection automatically, so the band projection and the flux factor move
  together. A `Spectrum` with a
  sampled `zred` uses a redshift-aware projector built for the prior's support
  (`Spectrum(zred_range=...)` when the prior is unbounded or `zred` is a
  transform): the model is read at `theta["zred"]` per call and the lines are
  painted at `lambda_rest (1+z)`; the library width of the fixed kernel is the
  one at the reference redshift (a warning above 10 % change over the range).
  Every parameter can therefore be sampled with every observation type.
- `Photometry.predict` before `setup_for_model` raises (no rest-frame fallback).
- `Lines(sigma_v=)` is a constructor argument.
- `fitSED` honours `noise_floor`, `sky`, `calibration` and `upper_limit` and logs
  them; `logify_spectrum` is refused (`NotImplementedError`) instead of ignored. A
  `GaussianProcess` noise model is part of the fit (section 20).
- Sampled noise terms are switched on by NAME, **per observation**:
  `log_err_scale` (sigma^2 x exp(2 log_err_scale), a common rescaling of the
  quoted errors), `log_jitter` (+ exp(log_jitter)^2, data units), `log_f_calib`
  (+ (exp(log_f_calib) |model|)^2) and `log_f_data` (+ (exp(log_f_data) |data|)^2) are
  named like the outlier mixture: `log_jitter_<kind>` for the single observation of a
  kind (kind = `phot` / `spec` / `lines`) or `log_jitter_<kind>_<obs.name>` for each of
  several. The plain shared names (`log_jitter` etc.) raise and print the per-observation
  names: one additive jitter shared between maggies and cgs F_nu would be dimensionally
  meaningless. A constant transform fixes a term.
  Give them a prior and a `free_param_init`. This is a `fitSED` feature: with
  `run_sampler` you build the `DiagonalNoiseModel(use_jitter=True,
  jitter_key="log_jitter_spec", ...)` yourself (the key defaults to
  `log_jitter`), otherwise the parameter is sampled from its prior and never enters the
  likelihood, with no warning. The outlier mixture (section 13) uses the same names.
- `SedModel` raises for a prior on a name that is not sampled and warns for
  sampled parameters without a prior; `free_param_init` is applied without
  transforms too; prior constructors reject unknown/missing arguments.
- `CSPBasis(verbose=False)` is silent; `SSPData.load(..., flux_dtype="float32")`
  halves the grid's host memory. `SSPData.ssp_flux` is a read-only host NumPy array (a JAX
  array passed in is copied to the host); the device holds only the CSP's float32 copy
  (`csp.flux`).
- `pp.figures(dir)` writes the summary / corner / diagnostics figures
  (`ceridwen.plotting`).

## 12. Emission-line marginalisation

`Spectrum(marginalize_elines=True)` integrates the line fluxes out analytically
(`docs/eline_marginalisation.md`).

- **Masking vs marginalising.** `mask_lines` throws away the line pixels and the
  stellar absorption under them. Marginalising keeps the pixels: the continuum
  must still fit them, and only what a line profile of the right width and
  position can absorb goes into the line. Prefer it when the lines sit on
  Balmer, Ca II or Mg b absorption.
- **Emission filling absorption.** A Balmer line of similar width to its
  absorption trough is partly degenerate with it. The marginalisation shows that
  as a wide line-flux posterior and a wider age posterior; that is the honest
  answer, not a bug. A Gaussian prior (`eline_prior_width=0.2`) narrows it by
  assuming the CLOUDY prediction is roughly right.
- **`gas_tied=True` is allowed** with `marginalize_elines`: a tied gas metallicity is not a
  free parameter, it follows `logzsol`, which the stellar continuum constrains. `gas_logu`
  still has to be fixed.
- **The nebular model must not be sampled** (`gas_logu`, `gas_logz`): with free
  line fluxes the lines cannot constrain it. CERIDWEN samples every CSP key
  unless it is fixed or a transform derives it, so fix them on the CSP,
  `CSPBasis(..., fixed={"gas_logu": -2.5, "gas_logz": -0.3})`, or with constant transforms
  (`transforms={"gas_logu": lambda th: jnp.array([-2.5]), ...}`); a sampled one
  raises at construction.
- **Line names** are FSPS's (`"[O III] 5007"`, `"Ba-alpha 6563"`); a near miss
  (`"[OIII] 5007"`) raises with the correct name suggested.
- **The width is `sigma_gas`**, a dispersion in km/s; `Spectrum(eline_sigma=...)`
  raises (there is no second line width).
- **Flat prior and many faint lines.** By default every covered grid line is
  fitted, including ones CLOUDY predicts at ~0. They cost nothing in bias but
  each adds an Occam factor to the evidence; restrict with `elines_to_fit` when
  you compare evidences between models.
- **Ly-α** always has a flat prior.
- **Evidence with a flat prior** is defined only up to the prior volume of every
  fitted line: never compare ln Z of a flat-prior marginalised fit with another model.
- **The 20 % prior assumes star-forming lines.** Its centre and width are the CLOUDY
  flux F_j(θ), so lines inform the SFH, and where the model predicts ~no line (old
  populations) the line is pinned at ~0. In quiescent galaxies use the flat prior.
- **Without a nebular model** (`add_neb=False`, or `CSPBasis_afe`) the lines come
  from FSPS's `emlines_info.dat` and the prior must be flat; `eline_prior_width > 0`,
  `elines_to_fix` and `Lines` observations are refused, `$SPS_HOME` must be set.
- `model.predict(theta)` still predicts the CLOUDY lines (the forward model);
  the fitted lines are in `/elines`, `PostProcess` `extras["elines"]` and its
  predictions.

## 13. Outlier mixture likelihood

`f_outlier_spec` / `f_outlier_phot` / `f_outlier_lines` (with `nsigma_outlier_*`, default 50)
switch on Prospector's outlier mixture for the `Spectrum` / `Photometry` / `Lines`
(`docs/outlier_model.md`).

- **All outlier fractions default to 0; switch the mixture on explicitly** (sample the
  fraction, or fix it non-zero). Prospector's template (spectrum free, init 0.01) is a
  reference, not CERIDWEN's default.
- **Keep `f_outlier_phot` at 0 for small photometric sets.** On a clean 8-band mock with it
  free, SFR_now widened to 0.592 [-0.344, 0.753] from 0.770 [0.580, 0.965] (Gaussian).
- **A lower prior bound of 0 is safe for gradients:** d ln L/df is computed exactly (custom
  JVP) and is finite at f = 0.

- **One fraction per observation.** With two spectra the names are
  `f_outlier_spec_<obs.name>`; the plain `f_outlier_spec` is then an error (ambiguous).
- **Prospector's f = 0 value is not a reference.** Its plain branch multiplies chi^2 by
  ln 2 pi and drops n ln 2 pi (`noise_model.py:90`); CERIDWEN equals Prospector's outlier
  branch for f > 0 and the correct Gaussian at f = 0.
- **Fixed means a constant transform**, `transforms={"f_outlier_phot": lambda th:
  jnp.array([0.05])}` (an observation-level name: `CSPBasis(fixed=)` takes only CSP
  parameters, section 28); a transform that depends on sampled parameters raises. Fixed at
  0.0 = off (the plain Gaussian).
- **Upper limits** keep the one-sided penalty; the mixture acts on the detections.
- **With `marginalize_elines`** the mixture is refused on the marginalised system (the
  marginalising spectrum, all photometry, all line fluxes) and allowed outside it.
- **Refused, loudly:** `nsigma_outlier_*` without its `f_outlier_*`; a name matching no
  observation; an unbounded prior on `f` or one outside [0, 1].
- `lnl_pointwise` holds the mixture terms; `chi` stays the inlier (y - mu)/sigma_eff. The
  per-datum outlier probability comes from `likelihood.outlier_probability(...)`.

## 14. Formed mass vs surviving mass

- `logmass` and `PostProcess` `mass_formed` are the mass **formed**; `ssfrW` divides by it.
  The Prospector-style stellar mass is `mass_surviving = mfrac * mass_formed` (stars +
  remnants), with `ssfrW_surviving`. Say which one you quote: they differ by 20-40 %.
- `mfrac` needs a grid with the surviving-mass table (SSP schema 3.0, `ssp_stellar_mass`).
  The published `mist_miles_chab` and `mist_bpass_v2` grids carry it and `SSPData.from_fsps`
  records it; the α grid `amist_c3k_hr_krou_afe` does not (fit it with
  `mfrac=False`). A grid without the table loads normally; `fitSED` then writes no
  `/derived` group (one log line) and `PostProcess` warns once and skips the block.
  `fetch_grid(<name>, force=True)` replaces a local copy of a published grid that lacks the
  table; a grid you built is rebuilt with `from_fsps`.
- `fitSED` writes `mfrac` of every sample to `/derived/mfrac` when the grid has the table
  (`fitSED(mfrac=False)` skips it), so `mfrac * 10**logmass` per sample is the surviving mass
  without post-processing. `PostProcess` given the file path uses that array and refuses it
  when its recorded `grid_chash` or `sfh_interp` differ from the model's; given a
  `SamplingResult` it recomputes from the table.
- The table is FSPS's `stellar_mass`, except on MIST below 10^6.45 yr. There FSPS's raw value
  reaches 4.6 M_sun per M_sun formed (10^5 yr): the pre-main-sequence isochrones start far
  above the IMF's 0.08 M_sun lower limit (2.68 M_sun at 10^5 yr), and FSPS (`imf_weight.f90`)
  counts every star below the first isochrone mass **at** that mass. `SSPData.from_fsps` (and
  `scripts/attach_stellar_mass.py`) count that lowest bin by its IMF mass instead
  (`ceridwen.ssps.stellar_mass`); the corrected MIST/MILES table lies in [0.97, 1.004] at those
  ages and equals FSPS bit for bit at every other age. BPASS (FSPS reads `bpass.mass`) is
  <= 1 and not corrected. A table above `STELLAR_MASS_MAX` (1.01) is refused: a constructor
  raises, and a file loads **without** its table, with one warning (mfrac unavailable,
  everything else unaffected). A `mist_miles_chab` file with sha256 `2f6777a8…` carries
  FSPS's raw table and is refused this way; `fetch_grid('mist_miles_chab', force=True)`
  fetches the corrected copy.
- CERIDWEN's composite `mfrac` uses its own SFH weights (the ones behind the spectrum), not
  FSPS's `csp_gen`. Versus python-fsps for 0.1-10 Gyr constant/rising SFHs: <= 4.2e-4 (step),
  <= 6.3e-3 (linear). Each SFH bin keeps its formed mass in both schemes. In the `"linear"`
  scheme a bin's mass is spread over the log-age tents of the SSP nodes inside the bin, so
  mass formed more recently than the youngest SSP node (10^5 yr MIST, 10^6 yr BPASS) goes to
  the whole youngest bin's nodes in proportion, not to the youngest node alone (2e-4 of the
  total weight for the SFH of that test, on BPASS). Apart from that, the weights match a brute-force
  quadrature of SFR(t) times the log-age tents to 1e-9, including bins older than the
  second-oldest SSP node (`tests/csp/test_sfh_mass_normalisation.py`).

## 15. IGM damping wing / DLA and attenuation-law names

- **`igm_factor` is not the neutral fraction.** It scales the Madau (1995) forest only.
  `MadauDampingDLA` reads its own theta keys `x_HI`, `logN_HI`, `z_dla` (constructor values
  are the defaults; a theta entry, fixed or sampled, overrides them). Prospector reads `x_HI`
  from `igm_factor` (`sedmodel.py:824`); CERIDWEN deliberately does not.
- **`Ob0` must be given** for the damping wing (`MadauDampingDLA(Ob0=...)`): the `Cosmology`
  carries no baryon density, so it is never guessed. Missing, it raises at construction
  (constructor `x_HI > 0`) or at trace time (a theta `x_HI`). `h`/`Om0` come from the CSP's
  cosmology; a model built with a different `cosmo=` raises in `CSPBasis`.
- **The wing is off for `zred <= zmin`** (default 5), as in Prospector, and there is no DLA
  when `z_dla > zred`. A foreground DLA sits at rest `1215.67 (1+z_dla)/(1+zred)` Å; Prospector
  divides the other way (`sedmodel.py:816`), which only agrees at `z_dla = zred`.
- **Attenuation-law parameter names are the function-signature names.** `Dust` passes a law
  only the names that are both in the signature and in its registry `params`; every
  built-in entry is tested for this (`tests/test_dust_laws.py`). `noll`'s bump
  is `Ebump`; `drude` takes Å; `smc` / `lmc`
  are Pei (1992), normalised at 5500 Å; the Gordon et al. (2003) SMC bar is
  `gordon03_smcbar`, and Reddy et al. (2015) is `reddy15` (its `tau_reddy` is FSPS's `dust2`,
  so tau(5500 Å) = 0.997 `tau_reddy`).

## 16. Priors ported from Prospector: `LogNormal` and `LogUniform`

- **`LogNormal(mode, sigma)` does not mean what Prospector's does.** Same class name, same
  argument names, different distribution for the same numbers:
  - CERIDWEN (`ceridwen/sampler/priors.py`, class `LogNormal`) builds
    `tfd.LogNormal(loc=mode, scale=sigma)`: `ln x ~ N(mode, sigma)`, so `mode` is the
    **mean (= median) of ln x**; the pdf in x peaks at `exp(mode - sigma**2)`.
  - Prospector (a78d153, `prospect/models/priors.py:442-480`) is
    `scipy.stats.lognorm(sigma, loc=0, scale=exp(mode + sigma**2))`:
    `ln x ~ N(mode + sigma**2, sigma)`, so its `mode` is **ln of the peak** of the pdf in x.
  - Conversion, same `sigma`: `mode_ceridwen = mode_prospector + sigma**2`
    (and `mode_prospector = mode_ceridwen - sigma**2`).
  - Checked (CPU): Prospector `LogNormal(mode=ln 2, sigma=0.5)` vs CERIDWEN
    `LogNormal(mode=ln 2 + 0.25, sigma=0.5)` on 20001 points in [0.05, 50]: max |d ln p| =
    1.07e-14; without the conversion 3.81. Prospector's pdf peaks at x = 2.000 = exp(mode);
    CERIDWEN's `LogNormal(mode=ln 2)` peaks at 1.558 = exp(mode - sigma**2).
  - `LogNormal.scale` returns Prospector's `exp(mode + sigma**2)`, which is not the
    scale of the distribution CERIDWEN samples; nothing in the package reads it.
- **`LogUniform(mini, maxi)`** is Prospector's `LogUniform` (`scipy.stats.reciprocal`):
  pdf `1 / (x ln(maxi/mini))` on `[mini, maxi]`, uniform in `log x`. It needs
  `0 < mini < maxi < inf` (raises at construction otherwise). The parameter `x` itself is
  sampled and stored in the result file (not `log10 x`, unlike the recipe
  `examples/recipes/loguniform_prior.py`); NUTS maps it to `(mini, maxi)` with the logit
  that `fitSED` builds from `_detect_bounds`, nested sampling draws it by its inverse CDF.
  Its log-density is `-inf` outside the support.

```python
import math
from ceridwen.priors import LogNormal, LogUniform

priors = {"diffuse_tau_kc": LogUniform(mini=1e-2, maxi=3.0)}
m_prosp, sigma = math.log(2.0), 0.5          # Prospector LogNormal(mode=ln 2, sigma=0.5)
same_as_prospector = LogNormal(mode=m_prosp + sigma**2, sigma=sigma)
```

---

## 17. Instrumental LSF scale

`Instrument.<unit>(..., scale=...)` multiplies the instrumental dispersion by `s`, in the
continuum kernel and in the line widths (`docs/conventions.md`).

- **`scale=1.0` is the default and changes nothing** (the unscaled code path, byte-identical).
  A fixed float is the same model as the Instrument built with the width times `s`.
- **Degenerate with `sigma_gal` in the continuum.** The continuum sees only
  `sigma_gal^2 + s^2 sigma_inst^2`, so with both free and no lines to separate them, `s` and
  `sigma_gal` trade along that circle: expect a curved, correlated posterior, and a
  `sigma_gal` that is only as good as the prior on `s`. The lines (`sigma_gas^2 +
  s^2 sigma_inst^2`) break it only when `sigma_gas` is fixed or resolved differently;
  with `sigma_gas` TIED the degeneracy is the same in both. Keep the prior on `s` as tight as
  your LSF calibration allows.
- **A sampled scale needs a finite range**: a bounded prior (`Uniform`, `ClippedNormal`,
  `LogUniform`) with a lower bound `> 0`, or `Instrument(..., scale_range=(lo, hi))`
  (required when the key is a transform). An unbounded prior, a bound `<= 0`, a prior reaching
  beyond an explicit `scale_range`, a missing key, or a non-positive fixed scale raise at
  construction. Sampled values outside the range are clipped (zero gradient there).
- **A sampled scale is not bitwise the fixed one.** The log grid of the projector is sized for
  the top of the range, so `theta["lsf_scale"] = 1.1` and a fixed `scale=1.1` sample the model
  on slightly different grids; on a coarse grid with pixels wider than the LSF this is a
  per-cent-level difference (the same happens between two fixed models whose `sigma_max`
  differ). Compare sampled with sampled.
- **Warning to read:** "the continuum kernel of N pixels crosses half a log-grid pixel":
  the instrument is close to the library resolution there, and the response switches between
  linear interpolation and a Gaussian inside the range, a small step in `s`. Harmless for
  nested sampling; for NUTS narrow the range or use a finer grid.
- Photometry and `Lines` never see the instrument; with `marginalize_elines` a sampled scale
  switches off the static precomputation (the per-call path is used).

### What is *not* guarded (and why)

Runtime, per-sample value checks (e.g. "this drawn `logzsol` is out of grid") are
deliberately **not** placed in the jitted hot path — doing so would either break
JIT or slow every evaluation. Use the non-jitted `csp.check_param_ranges(theta)`
on your priors/bounds once before sampling instead.

## 18. MAP optimisation (`map_fit`, `fitSED(optimize=True)`)

- **The MAP is the maximum of `ln L + ln prior` in the parameters you sample**, not of the
  density NUTS explores: NUTS adds the log-Jacobian of its logit map for bounded priors, whose
  maximum is elsewhere. `map_fit` optimises in the logit coordinates only as a change of
  variables, without the Jacobian. It is also not the maximum-likelihood point (the prior is
  included), and it depends on the parametrisation (a `LogUniform` on `x` and a `Uniform` on
  `log10 x` have different MAPs).
- **Nested sampling ignores it**: live points are prior draws. `fitSED(optimize=True,
  sampler="nested")` records `/map` and says so in the log.
- **Every free parameter needs a prior** (the starts are prior draws); a parameter at a bound
  of a `Uniform` stays strictly inside it (the logit map never reaches the edge).
- **NUTS runs one warmup for all chains**, from `theta_init` (or the MAP): without `vi` every
  chain starts from its end state, so the printed split R-hat (and the diagnostic figure's)
  measures mixing within that run and cannot see a warmup that settled in one of several
  modes; the log says so. To test for other modes, compare fits from different
  `free_param_init` / `rng_key`, or use nested sampling. The printed ESS is summed over chains.
- **Deterministic for a fixed `rng_key`** (checked byte for byte on CPU). The default key in
  `fitSED` is `fold_in(rng_key, 1)`, so switching `optimize` on does not change the sampler's
  own key. Several starts reaching the same `ln p` is the sign of a well-defined optimum; a
  spread in `MAPResult.lnp_starts` means local optima.

## 19. Result files: resuming nested sampling, rebuilding the model

- **`resume_from=` needs a periodic checkpoint**
  (`ns_checkpoint_<pid>.pkl`, which carries the live state, dead list, rng key and
  iteration). A rescue pickle (`ns_raw_dead_*`) holds only the finalised
  dead points: it loads with `load_checkpoint`, but resuming from it raises.
- **Resume with the same model, settings and `rng_key`.** `num_live`, `num_delete`,
  `num_inner_steps` and the parameter names/shapes must match, and the live points' saved
  `ln L` must equal this model's (rtol 1e-9); anything else raises before sampling. A resumed
  CPU run is byte-identical to the uninterrupted one. `logZ_tol` may differ (it is only the
  stopping rule), and so may `slice_kernel` (the kernels make the same moves; `"lanes"` agrees with
  `"stock"` bitwise on Apple-silicon CPUs and to the last bits on x86; with blackjax 1.6 `"lanes"` births a chain whose moves were all rejected at the
  contour, as blackjax 1.7 does, so those births differ from `"stock"`). The checkpoint file is named after the PID, so the resumed run writes a new one.
- **A result file stores transforms by name only** (`"sfh <- my_function"`), and not the CSP or
  the observation objects. `rebuild_model` therefore needs them from you, and checks what the
  file does record (priors, free parameters and shapes, transform names, zred, kinematics,
  cosmology, grid provenance, `csp_config`, `sfh_times_yr`, every observation's data and
  instrument). It cannot see a transform whose body changed under the same name, CSP options
  outside `csp_config`, or observation options not stored (photometric broadener settings,
  `Lines` `sigma_v` and components; noise floor, upper limits, calibration and sky are stored
  and compared): `ceridwen.resultfile.NOT_RECORDED` lists them.

## 20. Gaussian-process likelihood for a spectrum

`log_gp_amp_spec` (ln a) and `log_gp_length_spec` (ln l) switch on a squared-exponential GP on
the spectrum's whitened residuals, `K = I + a^2 exp(-dlambda^2 / 2 l^2) + 1e-6 I`
(`docs/gp_likelihood.md`). Off by default.

- **Natural logs, and units.** a is in units of sigma_eff (dimensionless). l is in
  **observed-frame** Angstrom, not rest-frame: the same galaxy at higher z needs a larger l
  for the same rest-frame correlation.
- **Both or neither.** Sample (or fix with constant transforms) both names; one alone
  raises. `Spectrum(noise=GaussianProcess(a, l))` fixes them instead. It takes a and l
  themselves, not logs. Giving the object and the names for one spectrum raises.
- **One GP per spectrum.** With several spectra use `log_gp_amp_spec_<obs.name>`; the plain
  name is then ambiguous and raises. Only spectra take a GP (`log_gp_amp_phot` raises).
- **Refused at setup:** the GP with the outlier mixture, upper limits, `marginalize_elines`,
  `logify_spectrum` or `polynomial_order > 0` on the same spectrum. The sampled
  `spectrum_scaling` / `spectrum_calib` and every diagonal noise term combine with it.
- **Cost is O(n^3) per call** (dense Cholesky) and 8 n^2 bytes per vmap lane; `fitSED` warns
  above `fit.GP_WARN_NPIX` pixels. Timings are in the docs.
- **chi^2 is diagonal.** `Spectrum.chi_sq` and the summary figure's chi^2/nu do not include
  the GP; `Spectrum.log_likelihood` and the sampled log-likelihoods do.

## 21. `frac_obrun`: which light escapes (`fesc_geometry`)

- **`runaway_bc` (default) acts on every age row, not only on young stars.** The fraction
  `frac_obrun` of each row skips that row's age-bin attenuation (not the diffuse dust). With the
  default single birth-cloud bin (ages < 10.7 Myr) this touches only young stars; with an
  age-binned `Dust` whose old bins are attenuated, `frac_obrun` brightens old stars too (old-only
  population, `tau_pow2 = 0.5`: x1.19 at 5500 A for `frac_obrun = 0.3`). Use `picket`, or a
  single attenuated bin, if the escape channel is meant for young stars only.
- **`picket` means "not attenuated by anything"** for a fraction `frac_obrun` of the ages of the
  nebular grid (to log age 7.3 = 20 Myr): no birth-cloud or diffuse dust, no nebular
  reprocessing, no dust-emission heating. It needs `add_neb=True` (it raises otherwise). The
  11-20 Myr ages are young for the picket but outside the default birth-cloud bin.
- `frac_obrun = 0` is exactly the model without the key (both geometries).

## 22. Nebular grid: `cloudy_dust` defaults to False

- The CLOUDY grids **without** dust in the H II region (`ZAU_ND`) are the default, as in FSPS,
  python-fsps and Prospector. `init_neb_params={"cloudy_dust": True}` gives the dusty grids
  (`ZAU_WD`): on MIST, H-alpha x0.78, Ly-alpha x0.17, [O III] 5007 x1.13 relative to ND (BPASS:
  x0.95, x0.40, x0.99). Compare with Prospector at the same setting.
- **`gas_logz` / `gas_logu` priors must stay on the CLOUDY axis** (`gas_logz` [-1.3, +0.3],
  `gas_logu` [-4, -1] on both grids). A bounded prior reaching outside, or a fixed value outside,
  raises when the `SedModel` is built; an unbounded prior warns.
- A result file without `csp_config['cloudy_dust']` is read as `cloudy_dust=True` (for a
  nebular model). To rebuild it, build the CSP with `init_neb_params={"cloudy_dust": True}`; the default CSP is
  reported as a different model.

## 23. Dust emission, and the IGM on lines and breaks

- **The dust-emission energy balance counts the lines.** The energy the dust absorbs from the
  nebular lines is re-emitted in the IR on every path, so `get_spectrum(include_lines=False)`
  (the continuum) already carries the re-emission of the lines; `include_lines` only adds the
  attenuated lines themselves. Fixed-z and free-z photometry give the same IR fluxes.
- **Line fluxes under the IGM** (`Lines`, and the lines a `Spectrum` paints) use the IGM
  transmission averaged over the line's profile on the model grid, the same as the painted
  path. At Ly-α the Madau forest starts inside the line, so its blue half is absorbed (the
  line keeps 0.79 of its flux at z = 3, 0.44 at z = 6 on the BPASS grid, with the 2 px
  FWHM floor; 0.81 and 0.49 with the pre-1.0.14 floor); the value depends on how finely the
  model grid samples the line. The photometry uses the same line fluxes.
- **The IGM acts after `σ_gal`** and before the instrument (`docs/conventions.md`,
  Broadening). A fixed `σ_gal = 0` keeps the IGM on the model grid.


## 24. `CSPBasis(wavelength_support=True)`: only the pixels the observations read

- **Off by default.** On, `predict` (and so every fit) synthesises only the contiguous range of
  model pixels the observations read: each Photometry's non-zero filter columns and its
  sigma_gal window, each Spectrum's projector window (the whole `zred_range` for a sampled
  redshift); `Lines` read none. The rest is zero, filled after the mass, flux-factor and IGM
  scaling. The IGM is still evaluated on the whole grid (Madau's optical depth is capped at its
  peak, a whole-grid maximum) and then cut to the range.
- **Not byte-identical to the default.** XLA's CPU reductions change their summation order
  with the array length, so a prediction differs in the last float32 bit (measured: up to
  1.6e-7 relative; the log-likelihood by about 1e-10 of its value). Compare fits made with
  the same setting. The result file records it (`csp_config['wavelength_support']`, present
  only when on), so `check_model_against_result` reports a rebuilt model with the other setting.
- **Silently the whole grid** (no warning, same numbers as off) for dust emission (the energy
  balance integrates over every pixel), lines painted on the model grid
  (`_force_paint_lines`), a Photometry at a
  sampled redshift, an observation class that declares no `model_support`, or a range that
  is the whole grid.
- `csp.get_spectrum(...)`, `get_spectrum_components`, `PostProcess` spectra and figures are
  always on the whole grid: only the observation predictions use the range.

## 25. AGN (`CSPBasis(agn=...)`, `docs/agn.md`)

- **No `agn=`, no AGN.** `theta["fagn"]` on a CSP built without `agn=` is an unknown key: a
  warning, and nothing else happens. Build the CSP with `agn=AGNConfig()` (or `agn=True`).
- **Three modes, one default.** `AGNConfig()` is `agn_mode="corrected"`. `"fsps"` and
  `"prospector"` reproduce those codes, defects included: use them to compare with an existing
  FSPS / Prospector fit, not for new science.
- **`agn_tau` outside [5, 150]** (the Nenkova+08 grid): clamped to the edge template in the fsps
  and corrected modes, so the likelihood is flat there and a prior wider than [5, 150] piles up
  posterior mass at the edge; extrapolated linearly in the prospector mode (the SED can go
  negative), as Prospector does. `check_param_ranges` warns. Use a prior inside [5, 150].
- **What `fagn` means.** `fagn` = L_torus / L_bol,\* with L_bol,\* the *dust-free stellar*
  luminosity integrated over the model grid, BEFORE any screen. In the corrected mode the
  torus carries exactly `fagn * L_bol,*` on any grid; the light the galaxy's dust absorbs from
  it (and from the disc and the AGN lines) is re-emitted by DL07 when
  `add_dust_emission=True`, and lost otherwise (as absorbed starlight is). L_bol,\* is not
  FSPS's isochrone `log_lbol`: on the MIST/MILES grid the two differ by -0.1 % to +2.1 %
  (`scripts/agn_lbol_check.py`), a definitional difference, so the same `fagn` is a slightly
  different torus in CERIDWEN and FSPS.
- **`fagn_bbb`** is F_nu,disc / F_nu,\* at rest 5500 A against the dust-free *stellar* young +
  old spectrum (Prospector's definition; Prospector's galaxy also holds FSPS's nebular
  continuum, small at 5500 A). It depends on the galaxy, so the disc moves when the stars do.
- **AGN lines vs `marginalize_elines`.** A Spectrum with `marginalize_elines=True` together
  with AGN lines is refused at setup (Prospector asserts the same): the marginalised fluxes would
  absorb the AGN lines. Marginalise with `AGNConfig(lines=False)`, or keep the AGN lines and fit
  the lines at their CLOUDY + AGN fluxes. In the reproduction modes the AGN lines are not
  instrument-broadened, dust- or IGM-attenuated (Prospector's convention) and need
  `add_neb=True`.
- **Sampling `agn_eline_sigma`.** It is the AGN narrow-line dispersion [km/s]: a prior,
  constant transform or fixed value must lie in (0, 2000] (raises at setup otherwise; broad-
  line-region widths need a BLR component that does not exist yet). Only a Spectrum that
  resolves the AGN lines constrains it: with no Spectrum, no unmasked pixel at an AGN line, or
  an instrumental sigma above 3x the prior's upper edge at every AGN line, `SedModel` warns and
  the posterior is the prior. A prism (R ~ 100, sigma_inst ~ 1270 km/s) with
  `Uniform(50, 500)` does NOT trigger the warning but still returns a prior-dominated
  posterior; fix it then (`transforms={"agn_eline_sigma": lambda th: jnp.array([100.0])}`).
  The widths do not separate AGN from star formation, the line ratios do (`docs/agn.md`,
  "Fitting the AGN line width").
- **PostProcess.** `spectra_model` / `spectra_observed` include the AGN continuum,
  `spectra_intrinsic` / `spectra_dustfree` do not: `A_V = 2.5 log10(dustfree / full)` and
  `LUV`/`MUV` contain the AGN. The AGN alone is `prediction["spectra_agn"]`; `extras["agn"]`
  holds `L_bol_star`, `L_absorbed`, and `mdust` with the energy balance.
- **Reproduction-mode IGM.** fsps: the AGN gets no IGM (FSPS adds the torus after
  `igm_absorb`); prospector: Prospector's own Madau (`fake_fsps.add_igm`, 1 % / 4 % off
  CERIDWEN's madau1995 blueward of Ly-alpha at z = 2 / 6). With a galaxy kernel (sigma_gal
  > 0) before the IGM, the AGN's IGM correction is added after the kernel, unsmoothed for
  photometry (a residual of <= 2e-3 of the AGN signal near Ly-alpha).
- **Prospector's double-counted torus** (python-fsps adds its own torus inside the galaxy
  spectrum and `AGNSSPBasis` adds another) is NOT reproduced: the prospector mode has the torus
  once. Real Prospector's AGN-only torus photometry is 1.39-1.90x CERIDWEN's prospector mode.
- **The torus templates** are read from `$SPS_HOME/dust/Nenkova08_y010_torusg_n10_q2.0.dat`
  (`python -m ceridwen.check` reports them); the result file records their sha256.
- **Copying a CSP with `agn=`.** The AGN wrapper is a BOUND METHOD (`CSPBasis._with_agn`
  returns `types.MethodType(...)`), so the shared-template recipe — `copy.copy`, re-bind every
  bound method stored on the instance to the copy, then `initialize_model_structure` with new
  age bins — gives a copy that evaluates its OWN stars and AGN
  (`tests/agn/test_copy_rebind.py`). A driver that copies a template must re-bind the bound
  methods stored on the instance (`get_spectrum`, `calculate_ssp_weights`, and `attenuate_dust`
  with dust); a plain
  `copy.copy` without re-binding still leaves the copy pointing at the template's kernels, as
  it does without `agn=`. Until 2026-10-09 the wrapper was a closure, which no re-binding can
  reach: such a copy silently returned the TEMPLATE's spectrum
  (`explorer/reports/AGN_COPY_BUG.md`).

## 26. AGN2: SKIRTOR, polar dust, Feltre+16 NLR, BLR (`docs/agn.md`, "AGN2")

- **`fagn` means two different things.** With `torus_model="skirtor16"` in `agn_mode="cigale"`,
  `fagn` is CIGALE's `fracAGN` = P / (P + L_dust,gal) (P = torus + polar-dust luminosity,
  L_dust,gal = what the galaxy's dust absorbs): it must stay below 1, and a prior reaching 1
  raises. In `"corrected"` it is P / L_bol,\*, can exceed 1, and is best sampled as `log_fagn`.
  The same number in the two modes is a different AGN; compare fits through
  `extras["agn"]["frac_agn_cigale"]`, which both modes report.
- **`skirtor_oa` is measured from the equator** (Stalevski+16): the dust-free cone half-angle is
  90 - oa, so a type-1 (unobscured) view needs `skirtor_i <= 90 - skirtor_oa`. Polar dust
  extinguishes the disc only for such a view; its re-emission is added at every inclination.
- **`blr_sigma` is a sigma, not a FWHM.** Papers quote broad-line FWHM: divide by 2.35482
  (FWHM 1650 km/s is sigma 700). Its support is [400, 5000] km/s (a warning outside). Only a
  resolved spectrum constrains it; fix it when fitting line fluxes or photometry.
- **The broad and narrow H alpha are not separated by fluxes.** Both carry H alpha / H beta
  ~ 2.85 (Case B), so with line FLUXES alone `blr_lum` trades with the nebular and NLR H alpha:
  a catalogue H alpha flux is the total (narrow + broad), and only the line profile in a
  spectrum splits it.
- **Tabulated axes are clamped, and priors beyond them raise.** `skirtor_*` and `nlr_*` are
  interpolated on their grids and clamped outside (flat likelihood). A fixed value outside warns
  at setup; a prior whose support leaves the grid raises (`SedModel`), as for `gas_logz`.
  `nlr_logz` is log10(Z / 0.01524) (Feltre+16's Z_sun), not the stellar grid's Z_sun.
- **The SKIRTOR and NLR tables are not shipped.** Build them once with the converters of the
  source repository into `$CERIDWEN_AGN_DATA` (default `~/.ceridwen/agn/`); without them the
  CSP raises at construction and their tests skip with "MISSING ...: did NOT run" (a run with
  those skips is not a pass).
- **Polar dust needs CIGALE's extinction curves, which are not shipped** (CeCILL-2.0). Fetch them
  once: `python -m ceridwen.agn.fetch --from /path/to/cigale` (no network) or
  `python -m ceridwen.agn.fetch --download`; or copy `extFun_{SMC,MRN,Gaskel04}.dat` from
  `pcigale/sed_modules/curves/` into `$CERIDWEN_AGN_DATA` yourself (`docs/agn.md`, "CIGALE
  extinction curves"). They are sha256-checked at construction.
- **Line profiles differ from CIGALE's at order sigma/c.** CERIDWEN paints every line as a
  Gaussian in ln lambda; CIGALE's AGN lines are Gaussian in lambda (4.7e-4 of the peak at FWHM
  800 km/s, 4.1e-3 at 7000 km/s; same area). `"cigale"` mode keeps CERIDWEN's painter.

## 27. AGN2: what is fixed by design (`docs/agn.md`, "Fixed by design")

- **`agn_elum` and `blr_lum` are luminosities per formed solar mass, and `fagn` does not scale
  them.** The three line sets return `agn_elum * ratio` / `blr_lum * ratio_halpha`
  (`ceridwen/agn/nlr.py:283`, `lines.py:154`, `blr.py:160`) and read no continuum quantity, so
  **broad lines without an AGN continuum are a legal model** (`fagn = fagn_bbb = 0`,
  `blr_lum > 0`). Only the lines constrain them WITHOUT the energy balance; with
  `agn_energy_balance=True` the line light the galaxy's dust absorbs joins DL07
  (`hook.py:293-304`, `blr_absorbed` at `hook.py:337-349`), so the IR constrains them too.
  Judge a prior against the galaxy's own
  nebular H beta, of order 1e-3 to 1 L_sun per M_sun formed: `agn_elum = 1` is an NLR H beta
  comparable with the whole galaxy's.
- **The NLR does not see the disc.** The ratios come from the tabulated Feltre+16 grid at its
  own axes; `nlr_alpha` is that grid's disc UV slope, a free key, not the model's disc (which
  has no slope: the Temple+21 disc's only parameter is `fagn_bbb`). Fitting `nlr_alpha` tells
  you which Feltre grid point fits the lines, not what the continuum in the same fit looks like.
- **The BLR is inclination-independent** — `blr_lum`, `blr_sigma`, and a polar-dust transmission
  that depends only on `polar_ebv` (`polar.py:195-199`). The disc gets the polar screen only for
  a type-1 view, the broad lines always: a type-2 geometry that should hide the broad lines is
  not represented, so express that in the prior on `blr_lum`, not in `skirtor_i`.
- **No X-ray or corona component** — nothing like CIGALE's `xray` module, nothing normalised
  through `alpha_ox`: expect neither an X-ray prediction nor an X-ray constraint from a
  CERIDWEN AGN fit. But do not read that as "nothing emits in the EUV": the Temple+21 disc
  template ends at 91 A and `"corrected"` zeroes it blueward (`disk.py:98-100`), while the
  SKIRTOR parametric disc is defined from 8 A (`skirtor.py:113-116`). What reaches a prediction
  is set by the model grid's blue end and the IGM, not by the AGN model.

## 28. Fixing CSP parameters: `CSPBasis(fixed=...)` or a constant transform

- **Two ways, one model.** `CSPBasis(..., fixed={"gas_logu": -2.5})` and
  `SedModel(..., transforms={"gas_logu": lambda th: jnp.array([-2.5])})` give the same model
  byte for byte: `SedModel` turns each fixed entry into that constant transform
  (`ceridwen.model.model.FixedValue`), so the range checks, `model.describe()` / `latex()`, the
  fit-time resolution and the result file see a constant transform. Give priors only for what
  you fit; a fixed name with a prior, a `free_param_init` entry or a transform raises.
- **What the CSP reports.** A fixed name is not in `csp.param_names` (nor
  `model.param_names`); its value is in `csp.theta_init` (so `csp.predict(csp.theta_init, ...)`
  uses it) and in `csp.fixed`. Rebuilding the structure (`initialize_model_structure`, the
  template-copy recipe of section 25) keeps the fixed values.
- **Only CSP parameters, of this configuration.** A name the CSP does not have raises and says
  which switch adds it (`gas_logu` needs `add_neb=True`, `duste_*` needs
  `add_dust_emission=True`, `diffuse_R_v_cal00` needs `diffuse_law='calzetti'`, the AGN keys
  need `agn=`, `afe` needs `CSPBasis_afe`). `gas_logz` with `gas_tied=True` raises (fix
  `logzsol`). Model-level names (`logmass`, `zred`, `eline_scaling`, `frac_obrun`,
  `spectrum_scaling`, the noise, outlier and GP terms) are refused: fix them with a constant
  transform. `igm_factor` has its own constructor argument, `CSPBasis(igm_factor=...)`; a
  transform or prior on `igm_factor` replaces that value per call.
- **Shapes.** A value must have the parameter's shape: a number for a `(1,)` parameter, an
  array of `(n_time - 1,)` for `logzsol_bins` or a per-bin `sfh` (every step SFH), of `(n_time,)` for a
  per-node (`"linear"`) `sfh`;
  anything else, or a non-finite value,
  raises.
- **Ranges.** A fixed value outside the logzsol grid, the CLOUDY `gas_logz` / `gas_logu` axes,
  the [alpha/Fe] axis or the AGN line-width range raises in `SedModel`, the same check as for a
  constant transform. The DL07 / THEMIS `duste_qpah` / `duste_umin` axes are NOT checked, for a
  fixed value, a constant transform or a prior alike: the dust-emission interpolation clamps to
  the template axes there.
- **Result files.** `fitSED` records the fixed values in `csp_config["fixed"]` and the
  transforms as `name <- CSPBasis(fixed=[...])`. `rebuild_model` takes those from the CSP you
  pass, which must fix the same names to the same values (anything else raises or is reported
  by `check_model_against_result`).
