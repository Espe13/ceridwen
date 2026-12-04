"""Posterior post-processing of a fit: parameters, SFH and its time averages,
UV and ionising-photon properties, posterior-predictive observations, model-grid
spectra, the best-fit point and user-defined derived quantities.

    pp  = PostProcess(model, result)                 # result: SamplingResult or .h5 path
    out = pp.run()                                   # nested dict of numpy arrays
    pp.save("post.npz")                              # flat .npz + json meta; load_postprocess()

    out["theta"]["logmass"]                          # (N,)  equal-weight posterior draws
    out["extras"]["sfh"]["sfr"]                      # (N, n_bins)   M_sun / yr per SFH bin
    out["extras"]["sfh"]["sfr10"]                    # (N,)  mean SFR over the last 10 Myr
    out["extras"]["sfh"]["ssfr10"]                   # (N,)  sfr10 / formed mass  [1/yr]
    out["extras"]["sfh"]["mfrac"]                    # (N,)  surviving / formed mass (grid with a mass table only)
    out["extras"]["sfh"]["mass_surviving"]           # (N,)  mfrac * mass_formed  [M_sun]
    out["extras"]["sfh"]["ssfr10_surviving"]         # (N,)  sfr10 / mass_surviving  [1/yr]
    out["extras"]["sfh"]["t50"]                     # (N,)  lookback time for 50% formed mass [Gyr]
    out["extras"]["sfh"]["z50"]                     # (N,)  redshift at t50
    out["extras"]["uv"]["MUV"]                       # (N,)  absolute AB mag at 1500 A (dust-attenuated)
    out["extras"]["ionizing"]["nion"]                # (N,)  Q(H) [s^-1] from the intrinsic spectrum
    out["extras"]["elines"]["mean"]                  # (N, m) posterior line fluxes [erg/s/cm^2] (Spectrum(marginalize_elines=True) only;
                                                     #        also "sd", "cloudy", "names", "wave_rest"; predictions then carry these lines)
    out["prediction"]["photometry"]["phot"]          # (N, n_bands) maggies
    out["prediction"]["calibration"]["spec"]         # (N, n_pix)   profiled response (Spectrum(polynomial_order > 0) only;
                                                     #        spectra["spec"] already includes it; marginalised
                                                     #        polynomial: the conditional-mean response)
    out["extras"]["calibration"]["spec"]["mean"]     # (N, k) conditional-mean coefficients (polynomial_mode="marginalize"
                                                     #        only; also "sd", "cov", "draws")
    out["prediction"]["spectra"]["spec"]             # (N, n_pix)   as the Spectrum observation
    out["prediction"]["spectra_model"]               # (N, n_wave)  rest-frame L_nu [L_sun/Hz] on wave_rest, model resolution (no kinematic broadening)
    out["prediction"]["spectra_observed"]            # (N, n_wave)  observed-frame f_nu [erg/s/cm^2/Hz, cgs] at (1+z) wave_rest
    pp.figures("post_figs/")                         # summary, corner and sampling-diagnostic figures
    out["bestfit"]["theta"]["logmass"]               # the highest-likelihood sample, with all of the above

Custom quantities are functions of one sample::

    def A_V(s):                                      # s: SpectrumSample
        i = s.index_of(5500.0)
        return 2.5 * np.log10(s.dustfree[i] / s.full[i])

    pp = PostProcess(model, result, derived={"A_V": A_V})
    out["derived"]["A_V"]                            # (N,)

Conventions
-----------
* Draws are resampled to equal weight (nested-sampling weights are recomputed
  from ``log_likelihoods`` / ``log_likelihoods_birth``); uniform-weight results
  are used as they are.
* ``logmass`` is the FORMED mass; the physical SFR is ``theta['sfh']`` times
  ``10**logmass`` (the shape alone when there is no ``logmass``), and on a
  ``track_zred_age`` grid also times ``T_grid / age(zred)``, the SFR the forward model
  forms (``CSPBasis._sfh_grids``), so ``mass_formed`` is the same at every redshift.  ``sfrW`` is the
  mean SFR over the last W Myr of lookback time on the ``sfh_interp`` piecewise
  function ("step" per bin, "linear" between nodes); ``ssfrW = sfrW / mass_formed``
  with no return fraction.
* ``mfrac`` = M_surviving / M_formed (stars + remnants) of each draw: the SSP grid's
  surviving-mass table (``ssp_stellar_mass``, SSP schema 3) weighted by the draw's SSP
  weights, the same weights as its spectrum.  ``mass_surviving = mfrac * mass_formed`` and
  ``ssfrW_surviving = sfrW / mass_surviving``.  A result file written by ``fitSED`` carries
  it as ``/derived/mfrac``, used as it is.  Without that array and without the table (a grid
  from before SSP schema 3.0) there is no ``mfrac`` block and one warning saying so
  (``mfrac=True`` raises).
* Model-grid spectra are rest-frame L_nu [L_sun/Hz] times ``10**logmass``, no
  distance, (1+z) or IGM.  ``spectra_model``: the fitted model; ``spectra_intrinsic``:
  stellar continuum only (ionising continuum included); ``spectra_dustfree``: stars
  plus nebular, no dust.  Per-observation predictions are in the observation's units.
* With ``CSPBasis(agn=...)``: ``spectra_model`` and ``spectra_observed`` include the AGN
  continuum (torus, disc, their re-emission; the AGN narrow lines reach only the
  per-observation predictions); ``spectra_intrinsic`` / ``spectra_dustfree`` do not.
  ``spectra_agn`` (and ``spectra_agn_observed``) is the AGN continuum alone, and
  ``extras["agn"]`` holds ``L_bol_star`` (the stellar L_bol the torus is scaled to),
  ``L_absorbed`` [L_sun] and, with the energy balance, ``mdust`` [M_sun], the dust mass the
  absorbed AGN light heats (the stellar dust mass is not reported).  With the SKIRTOR torus
  also ``L_skirtor_disk``, ``L_skirtor_dust``, ``L_polar_ir``, ``L_dust_gal`` (CIGALE's galaxy
  dust luminosity), CIGALE's ``agn.*`` infos as ``cigale_<name>`` [L_sun; L_sun/Hz for
  ``cigale_intrin_Lnu_2500A_30deg``] and ``frac_agn_cigale`` = P / (P + L_dust,gal), CIGALE's
  ``fracAGN`` in both modes (equal to ``fagn`` in ``agn_mode="cigale"``).  ``LUV``/``MUV``
  (from ``spectra_model``) include the AGN.
* ``LUV`` is the mean L_nu over 1450-1550 A rest [erg/s/Hz];
  ``MUV = -2.5 log10(LUV / (4 pi (10 pc)^2) / 3631 Jy)``; both from ``spectra_model``,
  ``*_intrinsic`` from ``spectra_intrinsic``.
* ``nion = Q(H) = (L_sun/h) int_{lambda<912 A} L_nu / lambda dlambda`` [s^-1] from the
  intrinsic spectrum; ``xion = nion / LUV_intrinsic`` [Hz/erg]; ``fesc`` is
  ``frac_obrun`` when the model has it.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import brentq

from .cosmology import age_gyr

_age_gyr_jit = partial(jax.jit, static_argnames=("cosmo",))(age_gyr)

__all__ = ["PostProcess", "SpectrumSample", "load_postprocess",
           "absolute_magnitudes", "colours", "cumulative_mass",
           "mass_weighted_age", "formation_time", "redshift_at_lookback"]

_LSUN_ERG_S = 3.839e33
_HPLANCK_ERG_S = 6.6261e-27
_LYMAN_LIMIT_AA = 912.0
_PC_CM = 3.0856775814913673e18
_AB_ZERO_FNU = 3.631e-20                      # erg s^-1 cm^-2 Hz^-1
_UV_WINDOW_AA = (1450.0, 1550.0)
_AGN_RATIOS = ("frac_agn_cigale",)            # extras["agn"] entries that are ratios (not x 10**logmass)

DEFAULT_WINDOWS_MYR = (3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0)

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


@dataclass
class SpectrumSample:
    """One posterior draw as handed to a ``derived`` function: rest-frame L_nu
    [L_sun/Hz] x 10**logmass on ``wave_rest`` [A]; ``theta`` after the model transforms."""
    wave_rest: np.ndarray
    full: np.ndarray
    intrinsic: np.ndarray
    dustfree: np.ndarray
    theta: dict
    zred: float
    logmass: Optional[float]
    sfr: np.ndarray
    lookback_gyr: np.ndarray
    cosmo: Any

    def index_of(self, wave_aa: float) -> int:
        """Index of the model pixel closest to ``wave_aa`` (rest frame)."""
        return int(np.argmin(np.abs(self.wave_rest - float(wave_aa))))

    def mean_lnu(self, spectrum: np.ndarray, lo_aa: float, hi_aa: float) -> float:
        """Wavelength-averaged L_nu of ``spectrum`` over [lo, hi] A (trapezoid)."""
        m = (self.wave_rest >= lo_aa) & (self.wave_rest <= hi_aa)
        if m.sum() < 2:
            raise ValueError(f"fewer than two model pixels in [{lo_aa}, {hi_aa}] A")
        w = self.wave_rest[m]
        return float(_trapz(spectrum[m], w) / (w[-1] - w[0]))

    def luminosity(self, spectrum: np.ndarray, lo_aa: float, hi_aa: float) -> float:
        """int L_nu dnu over [lo, hi] A of ``spectrum`` [erg/s]."""
        m = (self.wave_rest >= lo_aa) & (self.wave_rest <= hi_aa)
        if m.sum() < 2:
            raise ValueError(f"fewer than two model pixels in [{lo_aa}, {hi_aa}] A")
        nu = 2.99792458e18 / self.wave_rest[m]
        return float(-_trapz(spectrum[m], nu) * _LSUN_ERG_S)


def _per_bin_and_nodes(psi: np.ndarray, n_time: int):
    """(psi per bin, psi per node) from a per-node or per-bin SFH."""
    psi = np.atleast_1d(np.asarray(psi, dtype=float)).ravel()
    if psi.size == n_time - 1:
        bar = psi
        nodes = np.empty(n_time)
        nodes[0], nodes[-1] = psi[0], psi[-1]
        nodes[1:-1] = 0.5 * (psi[:-1] + psi[1:])
    elif psi.size == n_time:
        bar = 0.5 * (psi[:-1] + psi[1:])
        nodes = psi
    else:
        raise ValueError(f"sfh has {psi.size} values for a {n_time}-node grid")
    return bar, nodes


def _mean_sfr_window(T_yr: np.ndarray, bar: np.ndarray, nodes: np.ndarray,
                     w_yr: float, interp: str) -> float:
    """Mean SFR over lookback [0, w_yr]; zero beyond the oldest node."""
    if interp == "step":
        lo, hi = T_yr[:-1], T_yr[1:]
        overlap = np.clip(np.minimum(hi, w_yr) - np.maximum(lo, 0.0), 0.0, None)
        return float(np.sum(bar * overlap) / w_yr)
    t_end = min(w_yr, T_yr[-1])
    if t_end <= T_yr[0]:
        return 0.0
    grid = np.concatenate([T_yr[T_yr < t_end], [t_end]])
    vals = np.interp(grid, T_yr, nodes)
    return float(_trapz(vals, grid) / w_yr)


def _formed_mass(T_yr, bar, nodes, interp):
    if interp == "step":
        return float(np.sum(bar * np.diff(T_yr)))
    return float(_trapz(nodes, T_yr))


def _mass_before(T_yr, bar, nodes, t_yr, interp):
    if t_yr <= 0.0:
        return 0.0
    if t_yr >= T_yr[-1]:
        return _formed_mass(T_yr, bar, nodes, interp)
    return _mean_sfr_window(T_yr, bar, nodes, float(t_yr), interp) * float(t_yr)


def _sfh_arrays(s: SpectrumSample, interp: str):
    if interp not in ("step", "linear"):
        raise ValueError(f"interp must be 'step' or 'linear', got {interp!r}")
    T_yr = np.asarray(s.lookback_gyr, dtype=float) * 1e9
    if np.any(~np.isfinite(T_yr)) or np.any(np.diff(T_yr) <= 0.0):
        raise ValueError("lookback_gyr must be finite and strictly increasing")
    bar, nodes = _per_bin_and_nodes(s.sfr, T_yr.size)
    return T_yr, bar, nodes


def cumulative_mass(s: SpectrumSample, interp: str) -> np.ndarray:
    """Formed mass [M_sun] between observation and each lookback node."""
    T_yr, bar, nodes = _sfh_arrays(s, interp)
    return np.array([_mass_before(T_yr, bar, nodes, t, interp) for t in T_yr])


def mass_weighted_age(s: SpectrumSample, interp: str) -> float:
    """Mass-weighted stellar age [Gyr], using formed mass."""
    T_yr, bar, nodes = _sfh_arrays(s, interp)
    mass = _formed_mass(T_yr, bar, nodes, interp)
    if not mass > 0.0:
        return float("nan")
    edges = np.concatenate([[0.0], T_yr]) if T_yr[0] > 0.0 else T_yr
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        fa, fm, fb = (mass - _mass_before(T_yr, bar, nodes, t, interp)
                      for t in (a, 0.5 * (a + b), b))
        total += (b - a) / 6.0 * (fa + 4.0 * fm + fb)
    return float(total / mass / 1e9)


def _formation_time(T_yr, bar, nodes, frac, interp, xtol_yr):
    if (np.any(~np.isfinite(bar)) or np.any(~np.isfinite(nodes))
            or np.any(bar < 0.0) or np.any(nodes < 0.0)):
        return float("nan")
    mass = _formed_mass(T_yr, bar, nodes, interp)
    if not np.isfinite(mass) or not mass > 0.0:
        return float("nan")
    target = (1.0 - frac) * mass
    cumulative = np.array([_mass_before(T_yr, bar, nodes, t, interp) for t in T_yr])
    if target <= cumulative[0]:
        return float(T_yr[0] / 1e9)
    k = int(np.searchsorted(cumulative, target, side="left"))
    if cumulative[k] == target:
        return float(T_yr[k] / 1e9)
    lo, hi = T_yr[k - 1], T_yr[k]
    t = brentq(lambda x: _mass_before(T_yr, bar, nodes, x, interp) - target,
               lo, hi, xtol=xtol_yr, rtol=4 * np.finfo(float).eps, maxiter=200)
    return float(t / 1e9)


def formation_time(s: SpectrumSample, interp: str, frac: float = 0.5,
                   xtol_yr: float = 1e-6) -> float:
    """Lookback time [Gyr] by which ``frac`` of formed mass had formed."""
    if not 0.0 < frac < 1.0:
        raise ValueError("frac must be in (0, 1)")
    if not np.isfinite(xtol_yr) or xtol_yr <= 0.0:
        raise ValueError("xtol_yr must be finite and positive")
    T_yr, bar, nodes = _sfh_arrays(s, interp)
    return _formation_time(T_yr, bar, nodes, float(frac), interp, float(xtol_yr))


def redshift_at_lookback(lookback_gyr: float, *, z_obs: float, cosmo) -> float:
    """Convert lookback time [Gyr] from the observation epoch to redshift."""
    lookback_gyr, z_obs = float(lookback_gyr), float(z_obs)
    if not np.isfinite(z_obs) or z_obs < 0.0:
        raise ValueError("z_obs must be finite and non-negative")
    if np.isnan(lookback_gyr):
        return float("nan")
    if not np.isfinite(lookback_gyr) or lookback_gyr < 0.0:
        raise ValueError("lookback_gyr must be finite and non-negative")
    if lookback_gyr == 0.0:
        return z_obs
    age = lambda z: float(np.asarray(_age_gyr_jit(z, cosmo=cosmo)))
    age_obs = age(z_obs)
    target_age = age_obs - lookback_gyr
    if target_age < 0.0:
        raise ValueError("lookback_gyr extends before the Big Bang")
    if target_age == 0.0:
        return float("inf")

    def residual(z):
        return age(z) - target_age

    high = max(z_obs + 1.0, 1.0)
    while residual(high) > 0.0:
        high = 2.0 * high + 1.0
    return float(brentq(residual, z_obs, high, xtol=1e-10,
                        rtol=4 * np.finfo(float).eps))


def model_theta(model, free_theta):
    """Transformed theta for one draw with the model's fixed zred / lumdist injected."""
    t = model.apply_transforms(free_theta)
    if t is free_theta:
        t = dict(t)
    if model._zred_fixed is not None and "zred" not in t:
        t["zred"] = model._zred_fixed
    if getattr(model, "_lumdist_fixed", None) is not None and "lumdist_mpc" not in t:
        t["lumdist_mpc"] = model._lumdist_fixed
    return t


def surviving_mass_fractions(model, samples, *, chunk: int = 1024) -> np.ndarray:
    """mfrac of every draw in ``samples`` ({param: (n, ...)}), shape (n,): the CSP's
    ``surviving_mass_fraction`` (SFH weights and the grid's mass table, no spectrum) at the
    transformed theta, under ``jax.vmap`` in chunks.  ValueError when the grid has no table."""
    csp = model.csp
    if getattr(csp, "ssp_stellar_mass", None) is None:
        from .ssps.ssp_data import missing_stellar_mass_message
        raise ValueError(missing_stellar_mass_message(
            "the model's SSP grid", chash=getattr(csp, "grid_chash", None),
            refused=getattr(csp, "stellar_mass_refused", None)))
    names = list(model.param_names)
    n = int(np.asarray(samples[names[0]]).shape[0])
    theta = {p: jnp.asarray(np.asarray(samples[p]).reshape(
        (n,) + tuple(np.shape(model.theta_init[p])))) for p in names}
    f = jax.jit(jax.vmap(lambda th: csp.surviving_mass_fraction(model_theta(model, th))))
    parts = [np.asarray(f({p: v[i:i + chunk] for p, v in theta.items()}))
             for i in range(0, n, chunk)]
    return np.concatenate(parts).astype(np.float64).reshape(n)


def mfrac_attrs(csp) -> dict:
    """Attributes recorded with a stored mfrac: which table and SFH scheme produced it."""
    return {"stellar_mass_source": str(getattr(csp, "stellar_mass_source", None)
                                       or "not recorded"),
            "grid_chash": str(getattr(csp, "grid_chash", None)),
            "sfh_interp": str(getattr(csp, "sfh_interp", None)),
            "units": "M_surviving / M_formed (stars + remnants), dimensionless"}


def absolute_magnitudes(s: SpectrumSample, filters, *, spectrum: str = "full") -> np.ndarray:
    """Rest-frame absolute AB magnitudes through CERIDWEN filters."""
    from .observation.filters import Filter, FilterSet

    if spectrum not in ("full", "intrinsic", "dustfree"):
        raise ValueError("spectrum must be 'full', 'intrinsic', or 'dustfree'")
    wave = np.asarray(s.wave_rest, dtype=float)
    lnu = np.asarray(getattr(s, spectrum), dtype=float)
    fnu = lnu * _LSUN_ERG_S / (4.0 * np.pi * (10.0 * _PC_CM) ** 2)
    flam = fnu * Filter.lightspeed / wave ** 2

    if isinstance(filters, FilterSet):
        maggies = np.asarray(filters.get_sed_maggies(flam, sourcewave=wave), dtype=float).reshape(-1)
        with np.errstate(divide="ignore"):
            return -2.5 * np.log10(maggies)
    native = [filters] if isinstance(filters, Filter) else list(filters)
    return np.array([f.ab_mag(wave, flam) for f in native], dtype=float)


def colours(s: SpectrumSample, filters, colour_pairs, *, spectrum: str = "full") -> np.ndarray:
    """Rest-frame colour indices, ``m[i] - m[j]`` for ordered ``(i, j)`` pairs."""
    magnitudes = absolute_magnitudes(s, filters, spectrum=spectrum)
    return np.array([magnitudes[i] - magnitudes[j] for i, j in colour_pairs], dtype=float)


class PostProcess:
    """Posterior post-processing of a fit.

    Parameters
    ----------
    model : SedModel -- the model the samples were drawn with; parameter names must match the result's
    result : SamplingResult or path -- sampler output or the HDF5 file it was written to
    n_samples : int, optional -- equal-weight draws (default 2000 for weighted results, all for uniform)
    windows_myr : sequence of float, Myr -- averaging windows W for ``sfrW`` / ``ssfrW``
    derived : dict[str, callable] -- ``name -> f(SpectrumSample) -> float or 1-D array``, evaluated per draw
    batch_size : int -- draws per compiled batch through the forward model
    mfrac : bool or None -- surviving-mass block (``mfrac``, ``mass_surviving``,
        ``ssfrW_surviving``): None reports it when it is available and warns when it is not;
        True requires it (ValueError otherwise); False skips it.  It is read from the result
        file's ``/derived/mfrac`` (written by ``fitSED``) when there is one, which is refused
        when its ``grid_chash`` or ``sfh_interp`` differ from the model's; otherwise it is
        computed from the grid's surviving-mass table
    """

    def __init__(self, model, result, *, n_samples: Optional[int] = None,
                 seed: int = 0, windows_myr: Sequence[float] = DEFAULT_WINDOWS_MYR,
                 sfr: bool = True, ssfr: bool = True, uv: bool = True,
                 ionizing: bool = True, predictions: bool = True,
                 derived: Optional[dict] = None, batch_size: int = 256,
                 mfrac: Optional[bool] = None):
        self.model = model
        self.csp = model.csp
        self.result = self._load_result(result)
        self.seed = int(seed)
        self.windows_myr = tuple(float(w) for w in windows_myr)
        if any(w <= 0 for w in self.windows_myr):
            raise ValueError("windows_myr must be positive")
        self.want = dict(sfr=bool(sfr), ssfr=bool(ssfr), uv=bool(uv),
                         ionizing=bool(ionizing), predictions=bool(predictions))
        if self.want["ssfr"] and not self.want["sfr"]:
            raise ValueError("ssfr=True needs sfr=True")
        self.want["mfrac"] = self._resolve_mfrac(mfrac)
        self.derived = dict(derived or {})
        for k, f in self.derived.items():
            if not callable(f):
                raise TypeError(f"derived[{k!r}] is not callable")
            if k in ("sfh", "uv", "ionizing"):
                raise ValueError(f"derived name {k!r} collides with a built-in block")
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._samples_np = {k: np.asarray(v, dtype=float) for k, v in self.result.samples.items()}
        self._logl_np = np.asarray(self.result.log_likelihoods, dtype=float)
        self._check_names()
        self.log_weights = self._log_weights()
        self.n_samples = n_samples
        self.output: Optional[dict] = None

    def _resolve_mfrac(self, mfrac) -> bool:
        """Whether to report the surviving-mass block (see the ``mfrac`` parameter): from the
        result file's ``/derived/mfrac`` when it has one, else computed from the grid's table."""
        if mfrac is not None and not isinstance(mfrac, bool):
            raise TypeError(f"mfrac must be None, True or False, got {mfrac!r}")
        self._mfrac_stored = None
        if mfrac is False:
            return False
        if self._file_mfrac is not None:
            self._mfrac_stored = self._checked_stored_mfrac(*self._file_mfrac)
            return True
        if getattr(self.csp, "ssp_stellar_mass", None) is not None:
            return True
        if mfrac:
            from .ssps.ssp_data import missing_stellar_mass_message
            raise ValueError(missing_stellar_mass_message(
                "the model's SSP grid", chash=getattr(self.csp, "grid_chash", None),
                refused=getattr(self.csp, "stellar_mass_refused", None)))
        if self.want["sfr"]:
            warnings.warn("mfrac unavailable: the model's SSP grid has no surviving-mass table, "
                          "so PostProcess reports mass_formed only (mfrac=False silences "
                          "this).", UserWarning, stacklevel=3)
        return False

    def _checked_stored_mfrac(self, values, attrs) -> np.ndarray:
        """The file's mfrac, refused when it was computed on another grid or SFH scheme."""
        csp = self.csp
        for key, mine in (("grid_chash", getattr(csp, "grid_chash", None)),
                          ("sfh_interp", getattr(csp, "sfh_interp", None))):
            if key in attrs and str(attrs[key]) != str(mine):
                raise ValueError(
                    f"the result file's /derived/mfrac was computed with {key} = "
                    f"{attrs[key]} but the model has {mine}: it does not describe this model.  "
                    "Rebuild the model with the grid and SFH scheme of the fit, or pass "
                    "mfrac=False.")
        n = int(np.asarray(self.result.log_likelihoods).shape[0])
        if values.shape != (n,):
            raise ValueError(f"/derived/mfrac has shape {values.shape}, the file has {n} samples")
        return values

    def _load_result(self, result):
        self._file_mfrac = None
        if isinstance(result, (str, Path)):
            from .fit import load_result_h5, read_derived_h5
            self._check_file_against_model(result)
            d = read_derived_h5(result)
            if "mfrac" in d:
                self._file_mfrac = (np.asarray(d["mfrac"], dtype=np.float64),
                                    d.get("mfrac_attrs", {}))
            return load_result_h5(result)
        for attr in ("samples", "log_weights", "log_likelihoods", "param_names"):
            if not hasattr(result, attr):
                raise TypeError(f"result lacks '{attr}': pass a SamplingResult or an HDF5 path")
        return result

    def _check_file_against_model(self, path):
        """Refuse a file whose recorded zred / lumdist / cosmology differ from the model's."""
        import h5py
        from .cosmology import Cosmology
        m = self.model
        with h5py.File(Path(path), "r") as f:
            a = dict(f["model"].attrs)
        if "zred" in a and abs(float(a["zred"]) - float(m.zred)) > 1e-12:
            raise ValueError(f"the result was fitted at zred = {float(a['zred']):g} but the "
                             f"model has zred = {float(m.zred):g}")
        ld_file = a.get("lumdist_mpc", None)
        ld_model = getattr(m, "lumdist_mpc", None)
        if (ld_file is None) != (ld_model is None) or (
                ld_file is not None and abs(float(ld_file) - float(ld_model)) > 1e-9):
            raise ValueError(f"the result was fitted with lumdist_mpc = {ld_file} but the "
                             f"model has lumdist_mpc = {ld_model}")
        if any(k.startswith("cosmo_") for k in a):
            c_file = Cosmology.from_dict(a)
            if c_file != self.csp.cosmo:
                raise ValueError("the result was fitted with a different cosmology:\n"
                                 f"  file : {c_file.describe()}\n"
                                 f"  model: {self.csp.cosmo.describe()}")
        else:
            warnings.warn(f"{path}: no cosmology recorded in the file (written before it was "
                          "stored); cannot verify it against the model")
        csp = self.csp
        if hasattr(csp, "log10_zsun"):
            f_l0 = a.get("log10_zsun", None)
            if f_l0 is not None and float(f_l0) != float(csp.log10_zsun):
                raise ValueError(
                    f"the result was fitted on a grid with log10 Z_sun = {float(f_l0)!r} but "
                    f"the model's grid has {float(csp.log10_zsun)!r}: its logzsol samples mean "
                    "a different metallicity.  Rebuild the model with the grid of that fit.")
            f_ch = a.get("grid_chash", None)
            if f_ch is not None and str(f_ch) != str(getattr(csp, "grid_chash", "")):
                warnings.warn(
                    f"{path}: fitted with SSP grid {str(f_ch)} but the model uses "
                    f"{getattr(csp, 'grid_chash', None)}; Z_sun agrees, the grids differ "
                    "otherwise (library, IMF or ages).")
        kin = getattr(m, "kinematics", None)
        if kin is not None and "kinematics_sigma_gal" in a:
            got = (str(a["kinematics_sigma_gal"]), str(a["kinematics_sigma_gas"]),
                   bool(a.get("broaden_photometry", True)))
            want = (str(kin.sigma_gal), str(kin.effective_sigma_gas), bool(m.broaden_photometry))
            if got != want:
                raise ValueError("the result was fitted with different kinematics:\n"
                                 f"  file : sigma_gal={got[0]}, sigma_gas={got[1]}, "
                                 f"broaden_photometry={got[2]}\n"
                                 f"  model: sigma_gal={want[0]}, sigma_gas={want[1]}, "
                                 f"broaden_photometry={want[2]}")

    def _log_weights(self) -> np.ndarray:
        """Posterior log-weights aligned with the samples (recomputed from logL, logL_birth when available)."""
        stored = np.asarray(self.result.log_weights, dtype=float)
        births = getattr(self.result, "log_likelihoods_birth", None)
        if births is None:
            self._weights_source = "stored"
            return stored
        from .sampler.ns_weights import nested_log_weights
        lw = nested_log_weights(self._logl_np, np.asarray(births))
        self._weights_source = "recomputed from logL and logL_birth"
        fin = np.isfinite(lw) & np.isfinite(stored)
        if fin.any():
            a = lw[fin] - np.max(lw[fin]); b = stored[fin] - np.max(stored[fin])
            a -= np.log(np.sum(np.exp(a))); b -= np.log(np.sum(np.exp(b)))
            if np.max(np.abs(np.exp(a) - np.exp(b))) > 1e-6:
                warnings.warn("the stored log_weights differ from the weights recomputed from "
                              "(logL, logL_birth); the recomputed ones are used.  Stored weights "
                              "sorted by likelihood are misaligned with the samples for the "
                              "final live points.")
        return lw

    def _check_names(self):
        have = set(self.result.param_names)
        need = set(self.model.param_names)
        if have != need:
            raise ValueError(
                "the result and the model do not describe the same parameters:\n"
                f"  only in result: {sorted(have - need)}\n"
                f"  only in model : {sorted(need - have)}\n"
                "Rebuild the SedModel exactly as it was for the fit (same "
                "transforms and free_param_init).")
        for name in self.model.param_names:
            s = self._samples_np[name]
            want = int(np.size(self.model.theta_init[name]))
            got = 1 if s.ndim == 1 else int(np.prod(s.shape[1:]))
            if got != want:
                raise ValueError(f"samples['{name}'] has {got} values per draw; the model "
                                 f"expects {want}")
        n = {self._samples_np[k].shape[0] for k in self.model.param_names}
        if len(n) != 1:
            raise ValueError(f"inconsistent sample counts across parameters: {n}")
        self.n_raw = n.pop()
        if self._logl_np.shape[0] != self.n_raw:
            raise ValueError("log_likelihoods length does not match the samples")
        if np.asarray(self.result.log_weights).shape[0] != self.n_raw:
            raise ValueError("log_weights length does not match the samples")

    def _uniform_weights(self) -> bool:
        lw = self.log_weights
        finite = np.isfinite(lw)
        if not finite.any():
            raise ValueError("no finite log_weights in the result")
        return bool(np.allclose(lw[finite], lw[finite][0]))

    def _draw_indices(self) -> np.ndarray:
        lw = self.log_weights
        finite = np.isfinite(lw)
        uniform = self._uniform_weights()
        rng = np.random.default_rng(self.seed)
        if uniform:
            idx = np.flatnonzero(finite)
            if self.n_samples is not None and self.n_samples < idx.size:
                idx = np.sort(rng.choice(idx, size=self.n_samples, replace=False))
            return idx
        n = 2000 if self.n_samples is None else int(self.n_samples)
        w = np.where(finite, lw, -np.inf)
        w = np.exp(w - np.max(w[finite]))
        w /= w.sum()
        return rng.choice(self.n_raw, size=n, replace=True, p=w)

    def _theta_batch(self, idx: np.ndarray) -> dict:
        """Free-parameter dict with a leading draw axis."""
        out = {}
        for name in self.model.param_names:
            arr = self._samples_np[name][idx]
            shape = np.shape(self.model.theta_init[name])
            out[name] = jnp.asarray(arr.reshape((arr.shape[0],) + tuple(shape)))
        return out

    def _model_theta(self, free_theta):
        """Transformed theta for one draw with fixed zred / lumdist injected."""
        return model_theta(self.model, free_theta)

    def _spectra_one(self, free_theta):
        """(full, intrinsic, dustfree) rest-frame L_nu x 10**logmass for one draw."""
        csp = self.csp
        t = self._model_theta(free_theta)
        full = csp.get_spectrum(t, include_lines=True)
        intrinsic = csp.get_spectrum_nodattn_nodem_noneb(t)
        if getattr(csp, "neb", None) is not None:
            dustfree = csp.get_spectrum_nodattn_nodem_neb(t, include_lines=True)
        else:
            dustfree = intrinsic
        out = {}
        if "zred" in t:
            out["observed"] = csp._apply_mass_redshift_igm(full, full, t)[0]     # cgs f_nu at (1+z) wave
            out["zred"] = jnp.ravel(t["zred"])[0]
        if "logmass" in t:
            scale = 10.0 ** jnp.ravel(t["logmass"])[0]
            full, intrinsic, dustfree = full * scale, intrinsic * scale, dustfree * scale
        if getattr(csp, "_agn", None) is not None:           # CSPBasis(agn=...)
            parts = csp._agn_parts(t)
            agn = parts.pop("agn")
            if "zred" in t:      # the AGN alone gets its own IGM in the reproduction modes
                out["agn_observed"] = csp._apply_mass_redshift_igm(agn, agn, t)[0]
            scale = 10.0 ** jnp.ravel(t["logmass"])[0] if "logmass" in t else 1.0
            out["agn"] = agn * scale
            out.update({f"agnx_{k}": v * (1.0 if k in _AGN_RATIOS else scale)   # flat: batches
                        for k, v in parts.items()})                              # concat
        out.update({"full": full, "intrinsic": intrinsic, "dustfree": dustfree})
        return out

    def _sfh_one(self, free_theta):
        """(lookback_yr (n_time,), the grid whose formed mass the SFH keeps, sfh shape) for one
        draw (``CSPBasis._sfh_grids``)."""
        csp = self.csp
        t = self._model_theta(free_theta)
        T, T_ref = csp._sfh_grids(t)
        out = {"T_yr": T, "T_ref_yr": T if T_ref is None else T_ref,
               "sfh": jnp.ravel(jnp.asarray(t["sfh"], dtype=float))}
        if self.want["mfrac"] and self._mfrac_stored is None:
            out["mfrac"] = csp.surviving_mass_fraction(t)
        return out

    def _with_stored_mfrac(self, raw: dict, idx) -> dict:
        """``raw`` with the file's mfrac of draws ``idx`` in place of a recomputation."""
        if self.want["mfrac"] and self._mfrac_stored is not None:
            raw["sfh"]["mfrac"] = self._mfrac_stored[np.asarray(idx)]
        return raw

    def _compile(self):
        if getattr(self, "_f_spectra", None) is None:
            self._f_spectra = jax.jit(jax.vmap(self._spectra_one))
            self._f_sfh = jax.jit(jax.vmap(self._sfh_one))

    def _poly_likelihoods(self) -> dict:
        """{obs name: likelihood} of the spectra with a profiled or marginalised calibration
        polynomial."""
        if getattr(self, "_poly_lh", None) is None:
            from .fit import _likelihood_for
            model = self.model
            self._poly_lh = {}
            for o in model.observations:
                if int(getattr(o, "polynomial_order", 0) or 0) > 0:
                    self._poly_lh[o.name] = _likelihood_for(o, model.param_names, model=model)
        return self._poly_lh

    def _apply_poly(self, pred: dict, th) -> dict:
        """``pred`` with each profiled spectrum times its response at ``th`` (solved exactly as
        in the likelihood, on the model times any fixed ``calibration`` vector), plus
        ``__calib_<name>`` = the response.  A marginalised polynomial uses the conditional
        mean of its coefficients (``__calcoef_mean_<name>``, covariance ``__calcoef_cov_<name>``)."""
        from .likelihood.likelihood import observation_data, float32_rescaling, rescaled_params
        out = dict(pred)
        for name, lh in self._poly_likelihoods().items():
            obs = self.model.obs_dict[name]
            y, sig, mask, calib, _ul = observation_data(obs)
            th = rescaled_params(th, float32_rescaling(obs, lh))     # float32 mode only
            mu = pred[name] if calib is None else pred[name] * calib
            if getattr(lh, "poly_marginal", None) is not None:
                # marginalised polynomial: the conditional-mean response of this draw
                c_mean, c_cov, resp = lh.conditional(y, mu, sig, mask, th)
                out[f"__calcoef_mean_{name}"] = c_mean
                out[f"__calcoef_cov_{name}"] = c_cov
            else:
                nout = lh.noise_model.compute(sig, mu, mask, th, data=y)
                _c, resp = lh.poly_calibration.solve(y, mu, nout.inv_var, mask)
            out[name] = pred[name] * resp.astype(pred[name].dtype)
            out[f"__calib_{name}"] = resp
        return out

    def _predictor(self):
        """Batched posterior-predictive observations: ``model.predict_vmap``, or, when a
        Spectrum marginalises the emission lines, the predictions with each draw's
        posterior-mean line fluxes (the likelihood fitSED builds) plus the line posteriors.
        Spectra with a profiled calibration polynomial carry each draw's response."""
        es = getattr(self.model, "_eline_system", None)
        if es is None:
            if not self._poly_likelihoods():
                return self.model.predict_vmap
            if getattr(self, "_f_poly", None) is None:
                model = self.model
                self._f_poly = jax.jit(jax.vmap(
                    lambda th: self._apply_poly(model.predict(th), th)))
            return self._f_poly
        if getattr(self, "_f_elines", None) is None:
            from .fit import _likelihood_for
            from .likelihood.likelihood import MultiObservationLikelihood
            from .likelihood.eline_marginal import eline_line_fluxes
            model = self.model
            lh = MultiObservationLikelihood(
                keys=tuple(model.obs_dict),
                likelihoods=tuple(_likelihood_for(o, model.param_names, model=model)
                                  for o in model.observations))

            def one(th):
                pred, aux = model.predict_with_elines(th)
                post = eline_line_fluxes(model, th, lh)
                out = dict(pred)
                for k, A in aux["cols"].items():
                    out[k] = pred[k] + (A @ post["mean"]).astype(pred[k].dtype)
                out = self._apply_poly(out, th)
                out["__elines_mean"] = post["mean"]
                out["__elines_sd"] = post["sd"]
                out["__elines_cloudy"] = post["cloudy"]
                return out
            self._f_elines = jax.jit(jax.vmap(one))
        return self._f_elines

    def _run_batches(self, theta_batch: dict) -> dict:
        n = next(iter(theta_batch.values())).shape[0]
        want_pred = self.want["predictions"] and self.model.observations
        spec, sfh, pred = [], [], []
        pending = None
        for a in range(0, n, self.batch_size):
            b = min(a + self.batch_size, n)
            tb = {k: v[a:b] for k, v in theta_batch.items()}
            current = (self._f_spectra(tb), self._f_sfh(tb),
                       self._predictor()(tb) if want_pred else None)
            if pending is not None:
                self._collect(pending, spec, sfh, pred)
            pending = current
        self._collect(pending, spec, sfh, pred)
        cat = lambda parts: {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in parts[0]}
        return {"spectra": cat(spec), "sfh": cat(sfh), "pred": cat(pred) if pred else {}}

    @staticmethod
    def _collect(batch, spec, sfh, pred):
        s, f, p = jax.device_get(batch)
        spec.append(s)
        sfh.append(f)
        if p is not None:
            pred.append(p)

    def _derive(self, theta_batch: dict, raw: dict) -> dict:
        """All output blocks except 'theta'."""
        m, csp = self.model, self.csp
        n = next(iter(theta_batch.values())).shape[0]
        wave = np.asarray(csp.wave, dtype=float)
        full, intr, dfree = (np.asarray(raw["spectra"][k], dtype=float) for k in ("full", "intrinsic", "dustfree"))
        T_yr = np.asarray(raw["sfh"]["T_yr"], dtype=float)
        sfh = np.asarray(raw["sfh"]["sfh"], dtype=float)              # (n, n_time) or (n, n_time-1)
        n_time = T_yr.shape[1]
        interp = csp.sfh_interp
        theta_np = {k: np.asarray(v) for k, v in theta_batch.items()}
        logmass = theta_np["logmass"].reshape(n) if "logmass" in theta_np else None
        mass_scale = 10.0 ** logmass if logmass is not None else np.ones(n)

        if "zred" in raw["spectra"]:
            zred = np.asarray(raw["spectra"]["zred"], dtype=float).reshape(n)
        else:
            zred = np.full(n, float(m.zred))

        out: dict = {"extras": {}, "prediction": {}, "derived": {}}

        bars = np.empty((n, n_time - 1)); nodes = np.empty((n, n_time))
        for i in range(n):
            bars[i], nodes[i] = _per_bin_and_nodes(sfh[i], n_time)
        bars *= mass_scale[:, None]; nodes *= mass_scale[:, None]
        T_ref = np.asarray(raw["sfh"]["T_ref_yr"], dtype=float)
        for i in range(n):
            if not np.array_equal(T_ref[i], T_yr[i]):   # zred-tracked grid: the SFR the forward model forms
                f = (_formed_mass(T_ref[i], bars[i], nodes[i], interp)
                     / _formed_mass(T_yr[i], bars[i], nodes[i], interp))
                bars[i] *= f; nodes[i] *= f
        mass_formed = np.array([_formed_mass(T_yr[i], bars[i], nodes[i], interp) for i in range(n)])
        t50 = np.full(n, np.nan)
        z50 = np.full(n, np.nan)
        for i in range(n):
            t50[i] = _formation_time(T_yr[i], bars[i], nodes[i], 0.5, interp, 1e-6)
            if np.isfinite(t50[i]) and t50[i] <= float(np.asarray(age_gyr(zred[i], cosmo=csp.cosmo))):
                z50[i] = redshift_at_lookback(t50[i], z_obs=zred[i], cosmo=csp.cosmo)
        sfr_native = (nodes if sfh.shape[1] == n_time else bars)
        blk = {"lookback_gyr": T_yr / 1e9, "sfr": sfr_native, "sfr_per_bin": bars,
               "mass_formed": mass_formed, "sfh_interp": interp, "t50": t50, "z50": z50}
        if self.want["sfr"]:
            for w in self.windows_myr:
                key = f"sfr{w:g}"
                blk[key] = np.array([_mean_sfr_window(T_yr[i], bars[i], nodes[i], w * 1e6, interp)
                                     for i in range(n)])
                if self.want["ssfr"]:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        blk[f"ssfr{w:g}"] = blk[key] / mass_formed
        if self.want["mfrac"]:
            mfrac = np.asarray(raw["sfh"]["mfrac"], dtype=float).reshape(n)
            blk["mfrac"] = mfrac
            blk["mass_surviving"] = mfrac * mass_formed
            if self.want["sfr"] and self.want["ssfr"]:
                for w in self.windows_myr:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        blk[f"ssfr{w:g}_surviving"] = blk[f"sfr{w:g}"] / blk["mass_surviving"]
        out["extras"]["sfh"] = blk

        win = (wave >= _UV_WINDOW_AA[0]) & (wave <= _UV_WINDOW_AA[1])
        if self.want["uv"]:
            if win.sum() < 2:
                warnings.warn("model grid has fewer than two pixels in 1450-1550 A rest; UV block skipped")
            else:
                ww = wave[win]; span = ww[-1] - ww[0]
                def _luv(spec):
                    return _trapz(spec[:, win], ww, axis=1) / span * _LSUN_ERG_S
                def _muv(luv):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        return -2.5 * np.log10(luv / (4.0 * np.pi * (10.0 * _PC_CM) ** 2) / _AB_ZERO_FNU)
                luv, luv_i = _luv(full), _luv(intr)
                out["extras"]["uv"] = {"LUV": luv, "MUV": _muv(luv),
                                       "LUV_intrinsic": luv_i, "MUV_intrinsic": _muv(luv_i)}

        if self.want["ionizing"]:
            ion = wave < _LYMAN_LIMIT_AA
            if ion.sum() < 2:
                warnings.warn("model grid has fewer than two pixels below 912 A; ionizing block skipped")
            else:
                qq = _trapz(intr[:, ion] / wave[ion], wave[ion], axis=1)
                nion = qq * _LSUN_ERG_S / _HPLANCK_ERG_S
                blk = {"nion": nion}
                if "uv" in out["extras"]:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        blk["xion"] = nion / out["extras"]["uv"]["LUV_intrinsic"]
                mt = self._model_theta({k: v[0] for k, v in theta_batch.items()})
                if "frac_obrun" in theta_np:
                    blk["fesc"] = theta_np["frac_obrun"].reshape(n)
                elif "frac_obrun" in mt:
                    blk["fesc"] = np.full(n, float(np.ravel(np.asarray(mt["frac_obrun"]))[0]))
                out["extras"]["ionizing"] = blk

        pred = {"wave_rest": wave, "spectra_model": full.astype(np.float32),
                "spectra_intrinsic": intr.astype(np.float32),
                "spectra_dustfree": dfree.astype(np.float32),
                "photometry": {}, "spectra": {}, "lines": {}}
        if "observed" in raw["spectra"]:
            pred["spectra_observed"] = np.asarray(raw["spectra"]["observed"]).astype(np.float32)   # cgs f_nu
            pred["zred"] = np.asarray(raw["spectra"]["zred"], dtype=float).reshape(n)
        if "agn" in raw["spectra"]:                          # CSPBasis(agn=...): already in spectra_model
            pred["spectra_agn"] = np.asarray(raw["spectra"]["agn"]).astype(np.float32)
            if "agn_observed" in raw["spectra"]:
                pred["spectra_agn_observed"] = np.asarray(
                    raw["spectra"]["agn_observed"]).astype(np.float32)
            out["extras"]["agn"] = {k[5:]: np.asarray(v, dtype=float).reshape(n)
                                    for k, v in raw["spectra"].items() if k.startswith("agnx_")}
        if raw["pred"]:
            for obs in m.observations:
                kind = getattr(obs, "_kind", "observation")
                slot = {"photometry": "photometry", "spectrum": "spectra", "lines": "lines"}.get(kind)
                if slot is None:
                    continue
                pred[slot][obs.name] = np.asarray(raw["pred"][obs.name], dtype=float)
                ck = f"__calib_{obs.name}"
                if ck in raw["pred"]:
                    pred.setdefault("calibration", {})[obs.name] = np.asarray(raw["pred"][ck],
                                                                             dtype=float)
                mk = f"__calcoef_mean_{obs.name}"
                if mk in raw["pred"]:
                    out["extras"].setdefault("calibration", {})[obs.name] = \
                        _coefficient_block(np.asarray(raw["pred"][mk], dtype=float),
                                           np.asarray(raw["pred"][f"__calcoef_cov_{obs.name}"],
                                                      dtype=float), obs)
        out["prediction"] = pred
        es = getattr(m, "_eline_system", None)
        if es is not None and raw["pred"]:
            out["extras"]["elines"] = {
                "names": list(es.names), "wave_rest": np.asarray(es.wave_rest),
                "mean": np.asarray(raw["pred"]["__elines_mean"], dtype=float),
                "sd": np.asarray(raw["pred"]["__elines_sd"], dtype=float),
                "cloudy": np.asarray(raw["pred"]["__elines_cloudy"], dtype=float)}

        tot = self._logzsol_total_batch(theta_np, n)
        if tot is not None:
            out["extras"]["metallicity"] = {"logzsol_total": tot}

        if self.derived:
            samples = []
            for i in range(n):
                th = self._model_theta_np(theta_np, i)
                samples.append(SpectrumSample(
                    wave_rest=wave, full=full[i], intrinsic=intr[i], dustfree=dfree[i],
                    theta=th, zred=float(zred[i]),
                    logmass=(None if logmass is None else float(logmass[i])),
                    sfr=sfr_native[i], lookback_gyr=T_yr[i] / 1e9, cosmo=csp.cosmo))
            for name, fn in self.derived.items():
                vals = []
                for i, s in enumerate(samples):
                    v = np.asarray(fn(s), dtype=float)
                    if v.ndim > 1:
                        raise ValueError(f"derived[{name!r}] must return a scalar or 1-D array, got shape {v.shape}")
                    vals.append(v)
                shapes = {v.shape for v in vals}
                if len(shapes) != 1:
                    raise ValueError(f"derived[{name!r}] returned inconsistent shapes {shapes}")
                out["derived"][name] = np.stack(vals) if vals[0].ndim else np.array(vals)
        return out

    def _logzsol_total_batch(self, theta_np: dict, n: int):
        """[Z/H] = logzsol + f([alpha/Fe]) per draw on an alpha grid, else None."""
        csp = self.csp
        if not hasattr(csp, "logzsol_total") or int(getattr(csp, "_n_afe", 1)) == 1:
            return None
        vals = []
        for i in range(n):
            th = self._model_theta_np(theta_np, i)
            vals.append(np.asarray(csp.logzsol_total(th), dtype=float).reshape(-1))
        return np.stack(vals)

    def _model_theta_np(self, theta_np: dict, i: int) -> dict:
        if not self.model.transforms:
            one = {k: v[i] for k, v in theta_np.items()}
            return {k: np.asarray(v) for k, v in self._model_theta(one).items()}
        one = {k: jnp.asarray(v[i]) for k, v in theta_np.items()}
        return {k: np.asarray(v) for k, v in self._model_theta(one).items()}

    def run(self) -> dict:
        """Compute and return (and store in ``self.output``) the nested dict of the module docstring."""
        self._compile()
        idx = self._draw_indices()
        theta_batch = self._theta_batch(idx)
        raw = self._with_stored_mfrac(self._run_batches(theta_batch), idx)
        out = self._derive(theta_batch, raw)
        out["theta"] = {k: np.asarray(v).reshape((v.shape[0], -1)).squeeze(axis=-1)
                        if np.asarray(v).shape[1:] == (1,) else np.asarray(v)
                        for k, v in theta_batch.items()}
        out["draw_index"] = idx
        out["log_likelihood"] = np.asarray(self.result.log_likelihoods, dtype=float)[idx]

        ll = np.asarray(self.result.log_likelihoods, dtype=float)
        ibest = int(np.nanargmax(ll))
        tb = self._theta_batch(np.array([ibest]))
        rb = self._with_stored_mfrac(self._run_batches(tb), [ibest])
        best = self._derive(tb, rb)
        best["theta"] = {k: np.asarray(v)[0] for k, v in tb.items()}
        best["index"] = ibest
        best["log_likelihood"] = float(ll[ibest])
        best = _squeeze_leading(best)
        out["bestfit"] = best

        out["meta"] = {
            "n_samples": int(idx.size), "n_raw": int(self.n_raw), "seed": self.seed,
            "resampled": not self._uniform_weights(),
            "windows_myr": list(self.windows_myr), "param_names": list(self.model.param_names),
            "zred_fixed": float(self.model.zred), "cosmology": self.csp.cosmo.to_dict(),
            "sampler": getattr(self.result, "sampler_name", ""),
            "weights": self._weights_source,
            "log_evidence": float(getattr(self.result, "log_evidence", float("nan"))),
            "log_evidence_err": float(getattr(self.result, "log_evidence_err", float("nan"))),
            "observations": [(o.name, getattr(o, "_kind", "")) for o in self.model.observations],
            "sfh_interp": self.csp.sfh_interp, "sfh_per_bin": bool(getattr(self.csp, "sfh_per_bin", False)),
            "metallicity": self._metallicity_meta(),
            "mfrac": ("not computed" if not self.want["mfrac"]
                      else "read from the result file's /derived/mfrac"
                      if self._mfrac_stored is not None
                      else "computed from the SSP grid's surviving-mass table"),
        }
        self.output = out
        return out

    def _metallicity_meta(self) -> dict:
        """Convention and grid Z_sun behind every metallicity in this output."""
        csp = self.csp
        if not hasattr(csp, "log10_zsun"):
            return {}
        return {"convention": "logzsol = log10(Z/Z_sun)",
                "log10_zsun": float(csp.log10_zsun),
                "zsun_nominal": (float(csp.zsun_nominal)
                                 if getattr(csp, "zsun_nominal", None) is not None else None),
                "axis_meaning": getattr(csp, "axis_meaning", None),
                "zsun_source": getattr(csp, "zsun_source", None),
                "grid_chash": getattr(csp, "grid_chash", None),
                "gas_tied": bool(getattr(csp, "gas_tied", False))}

    def figures(self, outdir, *, prefix="", title=None, truths=None, fmt="pdf"):
        """Write the summary, corner and sampling-diagnostic figures
        (:mod:`ceridwen.plotting`) to ``outdir``; returns their paths.
        ``truths`` ({name: value}) marks injected values in mock tests."""
        from .plotting import make_figures
        if self.output is None:
            self.run()
        return make_figures(self.output, self.model, self.result, outdir,
                            prefix=prefix, title=title, truths=truths, fmt=fmt)

    def save(self, path) -> Path:
        """Write ``self.output`` (running first if needed) as a flat ``.npz`` with '/'-joined keys."""
        if self.output is None:
            self.run()
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        flat = {}
        _flatten(self.output, "", flat)
        np.savez_compressed(path, **flat)
        return path


def _squeeze_leading(d):
    if isinstance(d, dict):
        return {k: _squeeze_leading(v) for k, v in d.items()}
    a = np.asarray(d)
    return a[0] if a.ndim >= 1 and a.shape[0] == 1 and not isinstance(d, (str, float, int)) else d


def _coefficient_block(mean, cov, obs) -> dict:
    """``extras['calibration'][name]`` of a marginalised polynomial: per draw the conditional
    mean (N, k), sd (N, k) and covariance (N, k, k) of the coefficients, and one draw from each
    conditional Gaussian (N, k; ``default_rng(0)``, deterministic), which together sample the
    coefficients' marginal posterior."""
    n, k = mean.shape
    rng = np.random.default_rng(0)
    ev, V = np.linalg.eigh(cov)                   # PSD; a pinned coefficient (s = 0) has ev 0
    L = V * np.sqrt(np.maximum(ev, 0.0))[:, None, :]
    draws = mean + np.einsum("nij,nj->ni", L, rng.standard_normal((n, k)))
    return {"mean": mean, "sd": np.sqrt(np.diagonal(cov, axis1=1, axis2=2)), "cov": cov,
            "draws": draws, "order": int(k - 1),
            "prior_sigma": np.asarray(obs.polynomial_prior_sigma, dtype=float),
            "basis": "Chebyshev T_0..T_order over the unmasked wavelength range; response "
                     "1 + sum_m c_m T_m"}


def _flatten(d, prefix, flat):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            _flatten(v, key + "/", flat)
        elif isinstance(v, (str, bool, int, float)) or v is None or isinstance(v, (list, tuple)):
            flat[key] = np.array(json.dumps(v))
        else:
            flat[key] = np.asarray(v)


def load_postprocess(path) -> dict:
    """Rebuild the nested dict written by :meth:`PostProcess.save`."""
    out: dict = {}
    with np.load(path, allow_pickle=False) as f:
        for key in f.files:
            parts = key.split("/")
            d = out
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            v = f[key]
            if v.dtype.kind in ("U", "S"):
                try:
                    v = json.loads(str(v))
                except json.JSONDecodeError:
                    v = str(v)
            d[parts[-1]] = v
    return out
