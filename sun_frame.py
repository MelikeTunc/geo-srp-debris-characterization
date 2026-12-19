#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sun-referenced decomposition of the eccentricity vector.

This is the single source of truth for the representation introduced in
Section IV-B of

  "Physics-Informed Machine Learning for Geosynchronous Debris Attribution
   and Area-to-Mass Estimation"

Both `robustness_and_baselines.py` and `make_paper_figures.py` import from
here, so the definition cannot drift between scripts.

Physics (paper Eqs. 10-12)
--------------------------
Averaging Gauss's variational equations over one revolution of a near-circular
orbit, a perturbing acceleration a_p that is effectively constant over that
revolution gives

    <de/dt> ~= (3 / (2 n a)) * (a_p x H_hat)

so the eccentricity-vector derivative is PERPENDICULAR to the in-plane
projection of the acceleration, not parallel to it.  Substituting the
cannonball SRP acceleration and integrating over the apparent annual motion of
the Sun, the two rotations compose and the accumulated forced response is
approximately ALIGNED with the solar direction, with magnitude

    e_forced ~= 3 Cr(A/m) P_sun / (2 n a n_sun)

which evaluates to 1.12e-2 per unit of Cr(A/m) in m^2/kg at GEO.

The projection below is therefore a physically motivated approximation to the
forced response.  It is NOT an exact separation of forced and free
eccentricity, and e_perp is the orthogonal component of the eccentricity
vector rather than a strictly unforced residual.
"""
import numpy as np

DEG = np.pi / 180.0

# --- constants used by the analytical amplitude -------------------------------
MU_EARTH = 3.986004418e14      # m^3/s^2
A_GEO = 42164.0e3              # m, nominal geosynchronous semi-major axis
P_SUN = 4.56e-6                # N/m^2, solar radiation pressure at 1 AU
OBLIQUITY = np.deg2rad(23.439291)   # obliquity of the ecliptic at J2000.0

N_ORB = np.sqrt(MU_EARTH / A_GEO ** 3)       # rad/s
N_SUN = 2.0 * np.pi / (365.25 * 86400.0)     # rad/s

#: forced eccentricity per unit Cr(A/m) [m^2/kg]; paper Eq. (12)
FORCED_E_PER_AM = 1.5 * P_SUN / (N_ORB * A_GEO * N_SUN)


def sun_longitude(t_days):
    """Mean ecliptic longitude of the Sun [rad].

    `t_days` is days from J2000.0, which is exactly what the epoch column of
    the ESA Kelvins dataset contains (its range, -7305 to +3645 d, spans
    1980 to 2010).
    """
    return np.deg2rad((280.460 + 0.9856474 * t_days) % 360.0)


def sun_right_ascension(t_days):
    """Solar right ascension [rad], i.e. the solar direction expressed in the
    EQUATORIAL frame in which the orbital elements are defined.

    The elements of this dataset are equatorial (inclinations run from 6 to 19
    degrees, which is the signature of equatorial GEO inclination, not
    ecliptic).  Using the ecliptic longitude directly therefore ignores the
    obliquity; the displacement is at most 2.47 deg over the data span and
    changes the reported results by less than one part in a thousand.  Both
    forms are provided so that the reader can check this.
    """
    lam = sun_longitude(t_days)
    return np.arctan2(np.cos(OBLIQUITY) * np.sin(lam), np.cos(lam))


def ecc_vector(arr):
    """Non-singular eccentricity-vector components (h, k) = e*(cos, sin)(w+RAAN).

    These are a non-singular orbital-element representation.  They are NOT the
    Cartesian components of the three-dimensional eccentricity vector.
    """
    e = arr[:, 2]
    argp = arr[:, 5] * DEG
    raan = arr[:, 6] * DEG
    return e * np.cos(argp + raan), e * np.sin(argp + raan)


def sun_frame_components(arr, phase=0.0, frame="ecliptic"):
    """Per-epoch (e_parallel, e_perp); paper Eq. (13).

    `phase` (rad) offsets the assumed solar direction and is used only by the
    falsification controls of Fig. 4(b); it is zero in the model.
    `frame` selects the ecliptic longitude (default, as reported) or the
    equatorial right ascension (sensitivity check).
    """
    h, k = ecc_vector(arr)
    lam = (sun_longitude(arr[:, 0]) if frame == "ecliptic"
           else sun_right_ascension(arr[:, 0])) + phase
    e_par = h * np.cos(lam) + k * np.sin(lam)
    e_perp = -h * np.sin(lam) + k * np.cos(lam)
    return e_par, e_perp


def sun_frame_features(arr, phase=0.0, frame="ecliptic"):
    """The four descriptors appended to the A/m vector:
    [mean e_par, mean e_perp, sd e_par, sd e_perp]."""
    e_par, e_perp = sun_frame_components(arr, phase, frame)
    return np.array([e_par.mean(), e_perp.mean(), e_par.std(), e_perp.std()])


def inertial_matched_features(arr):
    """MATCHED control for the ablation: the same four statistics of the same
    vector, computed in the INERTIAL frame instead of the Sun frame."""
    h, k = ecc_vector(arr)
    return np.array([h.mean(), k.mean(), h.std(), k.std()])


def inertial_dispersion_features(arr):
    """Second control: dispersion of all four vectorial components, inertial."""
    h, k = ecc_vector(arr)
    inc = arr[:, 3] * DEG
    raan = arr[:, 6] * DEG
    p, q = np.sin(inc) * np.cos(raan), np.sin(inc) * np.sin(raan)
    return np.array([h.std(), k.std(), p.std(), q.std()])


def arc_span(arr):
    """Third control: the temporal extent of the arc, in days."""
    return np.array([arr[:, 0].max() - arr[:, 0].min()])


def analytical_am(arr, frame="ecliptic"):
    """Zero-parameter inversion of Eq. (12): Cr(A/m) ~= mean(e_par) / 1.12e-2.

    No training and no fitted coefficient; the constant is the theoretical one.
    """
    e_par, _ = sun_frame_components(arr, frame=frame)
    return e_par.mean() / FORCED_E_PER_AM


def am_features_full(arr, am_features_scalar, frame="ecliptic"):
    """The 14-component descriptor: 10 scalar temporal + 4 Sun-frame (Eq. 15).

    `am_features_scalar` is passed in rather than imported so that this module
    stays free of pipeline dependencies.
    """
    return np.concatenate([am_features_scalar(arr),
                           sun_frame_features(arr, frame=frame)])
