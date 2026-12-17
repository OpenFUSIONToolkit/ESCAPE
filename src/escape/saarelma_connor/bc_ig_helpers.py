"""n_e boundary conditions and initial guesses shared by both
Saarelma-Connor solvers (solve_uncoupled and solve_coupled).

Boundary-condition pathways (``ne_bc_loc``); the Dirichlet value is always
n_e(0) = ``state.ne_x0`` at the separatrix (x = 0):

``"inner"``
    Neumann dn_e/dx at x = x_inner (pedestal top): a BVP.
``"outer"``
    Neumann dn_e/dx at x = 0 (Saarelma et al. 2023 Sec. 2.3): an IVP
    integrated inward, with the inner boundary free.

Neumann value (``dne_method``):

``"input profiles"``
    ``dne_dx_bc`` if given, else read off the input n_e profile
    (``state.n_e_input``).
``"user"``
    ``dne_dx_bc`` (m^-4).
``"Saarelma2023"`` (``"outer"`` only)
    Saarelma et al. 2023 Eq. (20), dn_e/dx(0) = -n_e(0) / sqrt(D_SOL tau_par)
    with D_SOL = D_ped(0). It needs D_KBM, so resolve_ne_bcs leaves it
    pending and resolve_saarelma2023_neumann fills it in.

Saarelma's integration constant C = dn_e/dx(x=-inf) of the uncoupled model
is not a boundary condition and is resolved separately
(resolve_integration_constant). ESCAPE_solve fixes all of these values once
with resolve_fixed_ne_bcs and checks them after each solve with
check_fixed_ne_bcs. The exception is a "Saarelma2023" Neumann value: only its
inputs n_e(0) and tau_par are fixed, and the solver recomputes the gradient
from D_SOL in each solve.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import OptimizeResult

__all__ = [
    "NE_BC_LOCS",
    "NE_DNE_METHODS",
    "NeBCs",
    "check_ne_bc_loc",
    "check_dne_method",
    "resolve_ne_bcs",
    "resolve_saarelma2023_neumann",
    "build_ne_initial_guess",
    "resolve_integration_constant",
    "resolve_fixed_ne_bcs",
    "check_fixed_ne_bcs",
    "integrate_from_separatrix",
]

#: The supported n_e boundary-condition pathways.
NE_BC_LOCS = ("inner", "outer")

#: The supported ways of setting the Neumann value (``dne_method``).
NE_DNE_METHODS = ("input profiles", "user", "Saarelma2023")

#: Labels recorded in ``NeBCs.origin`` / ``NeBCs.ne_inner_origin``.
_STATE_NE_ORIGIN = "state.n_e profile"     # initial-guess density only
_USER_ORIGIN = "user-specified"
_INPUT_PROFILES_ORIGIN = "input profiles"
_SAARELMA_ORIGIN = "Saarelma 2023 Eq. (20)"

# |tanh argument| of the tanh initial guesses at the endpoint nearer the centre
_TANH_EDGE_ARG = 2.0

# Relative n_e(0) mismatch of the "state" guess (with a user ne_x0) that triggers a warning
_STATE_GUESS_RTOL = 1e-3


@dataclass
class NeBCs:
    """Resolved n_e boundary conditions (SI).

    Attributes
    ----------
    loc : {"inner", "outer"}
        Which pathway this is, i.e. where the Neumann condition sits.
    x_inner : float
        Inner-boundary position (m, < 0; the separatrix is x = 0).
    ne_outer : float
        Dirichlet value n_e(0) (m^-3).  Always at the separatrix.
    dne_dx : float or None
        Neumann value dn_e/dx (m^-4) at :attr:`x_neumann`.  None while a
        ``"Saarelma2023"`` value is still pending (see :attr:`pending`).
    ne_inner_guess : float
        Pedestal-top density (m^-3) for the initial guess only; not a
        boundary condition.
    origin : str
        Where ``dne_dx`` came from, for logging.
    ne_inner_origin : str
        Where ``ne_inner_guess`` came from, for logging.
    method : {"input profiles", "user", "Saarelma2023"}
        How ``dne_dx`` is set; see the module docstring.
    tau_par : float or None
        Parallel loss time (s) of the ``"Saarelma2023"`` method.
    D_sol : float or None
        D_SOL = D_ped(0) (m^2/s) of the ``"Saarelma2023"`` method.
    """

    loc: str
    x_inner: float
    ne_outer: float
    dne_dx: float
    ne_inner_guess: float
    origin: str = ""
    ne_inner_origin: str = ""
    method: str = "input profiles"
    tau_par: float = None
    D_sol: float = None

    @property
    def pending(self):
        """True until a ``"Saarelma2023"`` Neumann value has been filled in."""
        return self.dne_dx is None

    @property
    def x_neumann(self):
        """Position (m) at which ``dne_dx`` is imposed."""
        return self.x_inner if self.loc == "inner" else 0.0

    @property
    def dne_dx_inner(self):
        """Neumann value at the pedestal top, or None in ``"outer"`` mode."""
        return self.dne_dx if self.loc == "inner" else None

    @property
    def dne_dx_outer(self):
        """Neumann value at the separatrix, or None in ``"inner"`` mode."""
        return self.dne_dx if self.loc == "outer" else None

    def describe(self, prefix=""):
        """Multi-line summary of the boundary conditions, each line prefixed by ``prefix``."""
        where = "x_inner" if self.loc == "inner" else "x = 0"
        dne_dx = ("pending" if self.pending
                  else f"{self.dne_dx:.3e} m^-4")
        out = (
            f"{prefix}ne_bc_loc        = {self.loc!r}\n"
            f"{prefix}x_inner          = {self.x_inner:.4e} m\n"
            f"{prefix}n_e(0)           = {self.ne_outer:.3e} m^-3  (Dirichlet)\n"
            f"{prefix}dne/dx({where:>7}) = {dne_dx}  "
            f"(Neumann, {self.origin})\n"
        )
        if self.method == "Saarelma2023":
            D_sol = ("pending" if self.D_sol is None
                     else f"{self.D_sol:.3e} m^2/s")
            out += (f"{prefix}tau_par          = {self.tau_par:.3e} s\n"
                    f"{prefix}D_SOL = D_ped(0) = {D_sol}  "
                    f"(initial guess; solve_uncoupled refreshes it per Picard it)\n")
        return out + (
            f"{prefix}ne(x_inner)      = {self.ne_inner_guess:.3e} m^-3  "
            f"(initial guess only, {self.ne_inner_origin})"
        )


def check_picard_relax(picard_relax):
    """Validate the Picard relaxation factor or schedule.

    Parameters
    ----------
    picard_relax : float or list of (int, float)
        A relaxation in (0, 1] for every iteration, or a schedule
        ``[(it_start, relax), ...]`` that must start at iteration 1, e.g.
        ``[(1, 1.0), (11, 0.5)]`` (undamped for 10 iterations, then 0.5).

    Returns
    -------
    relax_at : callable
        relax_at(it) is the relaxation of Picard iteration ``it`` (1-based).
    spec : float or list
        JSON-friendly copy of the input, for kbm_info.
    """
    if np.isscalar(picard_relax):
        schedule = [(1, float(picard_relax))]
    else:
        try:
            schedule = sorted((int(s), float(r)) for s, r in picard_relax)
        except (TypeError, ValueError):
            raise ValueError(
                "picard_relax must be a float in (0, 1] or a list of "
                f"(it_start, relax) pairs, got {picard_relax!r}."
            ) from None
        if not schedule or schedule[0][0] != 1:
            raise ValueError(
                "a picard_relax schedule must start at iteration 1, got "
                f"{picard_relax!r}."
            )
        if len({s for s, _ in schedule}) != len(schedule):
            raise ValueError(
                "picard_relax schedule has duplicate start iterations: "
                f"{picard_relax!r}."
            )
    for _, r in schedule:
        if not (0.0 < r <= 1.0):
            raise ValueError(f"picard_relax must be in (0, 1], got {r}.")
    starts = np.array([s for s, _ in schedule])
    values = [r for _, r in schedule]

    def relax_at(it):
        return values[np.searchsorted(starts, it, side="right") - 1]

    spec = values[0] if len(schedule) == 1 else [list(e) for e in schedule]
    return relax_at, spec


def check_ne_bc_loc(ne_bc_loc):
    """Return ``ne_bc_loc`` lower-cased; raise ValueError unless it is "inner" or "outer"."""
    loc = str(ne_bc_loc).lower()
    if loc not in NE_BC_LOCS:
        raise ValueError(
            f"ne_bc_loc must be one of {NE_BC_LOCS}, got {ne_bc_loc!r}.  "
            "The supported pathways are 'inner' (Neumann dn_e/dx at "
            "x_inner, Dirichlet n_e at the separatrix) and 'outer' "
            "(Neumann dn_e/dx and Dirichlet n_e both at the separatrix); "
            "no other combination is available."
        )
    return loc


def check_dne_method(dne_method, ne_bc_loc, dne_dx_bc=None, tau_par=None):
    """Validate ``dne_method`` against the pathway and its inputs.

    Raises ValueError for an unknown method, 'Saarelma2023' with
    ne_bc_loc='inner' or without a positive ``tau_par``, 'user' without
    ``dne_dx_bc``, or ``dne_dx_bc`` / ``tau_par`` given to a method that
    does not use it.

    Returns
    -------
    str
        The method, spelled as in NE_DNE_METHODS.
    """
    lookup = {m.lower(): m for m in NE_DNE_METHODS}
    method = lookup.get(str(dne_method).lower())
    if method is None:
        raise ValueError(
            f"dne_method must be one of {NE_DNE_METHODS}, got "
            f"{dne_method!r}."
        )
    loc = check_ne_bc_loc(ne_bc_loc)

    if method == "Saarelma2023" and loc != "outer":
        raise ValueError(
            "dne_method='Saarelma2023' sets the separatrix gradient, so it "
            "requires ne_bc_loc='outer' (got 'inner')."
        )
    if method == "user" and dne_dx_bc is None:
        raise ValueError("dne_method='user' requires dne_dx_bc.")
    if method == "Saarelma2023" and dne_dx_bc is not None:
        raise ValueError(
            f"dne_dx_bc is only used by dne_method='user' or 'input profiles' "
            f"(got dne_method={method!r}); drop it or set dne_method='user'."
        )
    if method == "Saarelma2023":
        if tau_par is None or not float(tau_par) > 0.0:
            raise ValueError(
                "dne_method='Saarelma2023' requires a positive tau_par (s), "
                f"got {tau_par!r}."
            )
    elif tau_par is not None:
        raise ValueError(
            f"tau_par is only used by dne_method='Saarelma2023' (got "
            f"dne_method={method!r})."
        )
    return method


def _check_negative_slope(loc, dne_dx_val):
    """Raise ValueError unless the Neumann slope ``dne_dx_val`` is strictly negative."""
    if not dne_dx_val < 0.0:
        where = "x_inner" if loc == "inner" else "0"
        raise ValueError(
            f"dne/dx({where}) = {dne_dx_val:.3e} m^-4 must be strictly "
            "negative (density decreasing outward) for the Neumann "
            "boundary condition."
        )


def _ne_on_x_init(state):
    """The current ``state.n_e`` (m^-3) on psi_N_pres, i.e. on the x_init grid."""
    return interp1d(state.psi_ne_eval, state.n_e, kind="linear",
                    bounds_error=False,
                    fill_value="extrapolate")(state.psi_N_pres)


def _profile_gradient_at(state, x_at):
    """dn_e/dx (m^-4) read off ``state.n_e`` at SI ``x_at``."""
    dne_dx = np.gradient(_ne_on_x_init(state), state.x_init)
    return float(np.interp(x_at, state.x_init, dne_dx))


def _profile_ne_inner(state, x_inner):
    """n_e(x_inner) (m^-3) from the current ``state.n_e``; with a user ne_x0
    the profile is first shifted to meet it at the separatrix."""
    ne_prof = _ne_on_x_init(state)
    ne_inner_val = float(np.interp(x_inner, state.x_init, ne_prof))
    if getattr(state, "ne_x0_manual", False):
        ne_inner_val += (state.ne_x0
                         - float(np.interp(0.0, state.x_init, ne_prof)))
    return ne_inner_val


# psi_N tolerance on the input profile's range
_PSI_TOL = 1e-9


def _input_ne_profile(state):
    """The input n_e profile ``(psi_N, n_e)`` kept on the state at
    construction; raises ValueError if missing or malformed."""
    psi = getattr(state, "psi_ne_input", None)
    n_e = getattr(state, "n_e_input", None)
    if psi is None or n_e is None:
        raise ValueError(
            "the state holds no input n_e profile (state.n_e_input / "
            "state.psi_ne_input), so n_e boundary values cannot be read off it; "
            "give dne_dx_bc (dne_method='user') and dne_dx_neginf instead.")
    psi, n_e = np.asarray(psi, dtype=float), np.asarray(n_e, dtype=float)
    if psi.ndim != 1 or psi.shape != n_e.shape or psi.size < 3:
        raise ValueError("the input n_e profile must be 1D, at least 3 points, "
                         "on a psi_N grid of the same length.")
    if not np.all(np.diff(psi) > 0.0):
        raise ValueError("the input n_e profile's psi_N grid must be strictly "
                         "increasing.")
    return psi, n_e


def _check_in_input_range(state, name, psi):
    """Raise ValueError if psi_N = ``psi`` is outside the input n_e profile; ``name`` labels the error."""
    psi_ne, _ = _input_ne_profile(state)
    if not psi_ne[0] - _PSI_TOL <= psi <= psi_ne[-1] + _PSI_TOL:
        raise ValueError(
            f"{name} = {psi} lies outside the input n_e profile's psi_N range "
            f"[{psi_ne[0]}, {psi_ne[-1]}]; boundary values are not extrapolated.")


def _input_ne_at(state, psi):
    """n_e (m^-3) of the input profile at psi_N = ``psi``."""
    _check_in_input_range(state, "psi_N", psi)
    psi_ne, n_e = _input_ne_profile(state)
    return float(np.interp(psi, psi_ne, n_e))


def _input_gradient_at(state, psi, name="psi_N"):
    """dn_e/dx (m^-4) of the input profile at psi_N = ``psi``: dn_e/dpsi_N on
    its own points (edge_order=2) times dpsi_N/dx of x = r_psi - r_psi[-1]."""
    _check_in_input_range(state, name, psi)
    psi_ne, n_e = _input_ne_profile(state)
    dne_dpsi = np.gradient(n_e, psi_ne, edge_order=2)
    psi_pres = np.asarray(state.psi_N_pres, dtype=float)
    x = np.asarray(state.r_psi, dtype=float) - float(state.r_psi[-1])
    dx_dpsi = np.gradient(x, psi_pres, edge_order=2)
    return float(np.interp(psi, psi_ne, dne_dpsi)
                 / np.interp(psi, psi_pres, dx_dpsi))


def _psi_at_x(state, x):
    """psi_N at ``x`` (m) on the solver grid."""
    return float(np.interp(x, state.x_init, state.psi_N_pres))


def resolve_ne_bcs(state, ne_bc_loc, dne_method="input profiles", dne_dx_bc=None,
                   ne_inner=None, tau_par=None,
                   require_negative_slope=False):
    """Resolve the n_e boundary conditions for one solve.

    Only the Neumann value at the ``ne_bc_loc`` location is evaluated. With
    ``dne_method="Saarelma2023"`` the result is pending until
    resolve_saarelma2023_neumann is called. Also sets ``state.ne_inner`` and
    ``state.dne_dx_inner`` / ``dne_dx_neginf`` ("inner") or
    ``state.dne_dx_outer`` ("outer").

    Parameters
    ----------
    state : saarelma_connor
        Needs n_e_input, psi_ne_input, psi_N_pres, x_init, ne_x0 and x_inner (< 0).
    ne_bc_loc : {"inner", "outer"}
        Location of the Neumann condition.
    dne_method : {"input profiles", "user", "Saarelma2023"}
        How the Neumann value is set (see the module docstring).
    dne_dx_bc : float or None
        Neumann value dn_e/dx (m^-4); required by "user".
    ne_inner : float or None
        Pedestal-top density (m^-3) for the initial guess; None reads it off
        ``state.n_e`` at x_inner.
    tau_par : float or None
        Parallel loss time (s) for "Saarelma2023".
    require_negative_slope : bool
        Raise if the Neumann value is not strictly negative.

    Returns
    -------
    NeBCs
    """
    loc = check_ne_bc_loc(ne_bc_loc)
    method = check_dne_method(dne_method, loc, dne_dx_bc=dne_dx_bc,
                              tau_par=tau_par)

    x_inner = float(state.x_inner)
    if x_inner >= 0.0:
        raise ValueError(
            f"x_inner = {x_inner} must be strictly less than 0 (the "
            "separatrix)."
        )
    ne_outer = float(state.ne_x0)

    # Neumann value
    if method == "user":
        dne_dx_val = float(dne_dx_bc)
        origin = _USER_ORIGIN
    elif method == "input profiles":
        if dne_dx_bc is not None:
            dne_dx_val = float(dne_dx_bc)
        else:
            psi_neumann = _psi_at_x(state, x_inner) if loc == "inner" else 1.0
            dne_dx_val = _input_gradient_at(state, psi_neumann,
                                            "Neumann location psi_N")
        origin = _INPUT_PROFILES_ORIGIN
    else:  # "Saarelma2023": pending until the solver has D_KBM
        dne_dx_val = None
        origin = _SAARELMA_ORIGIN

    if require_negative_slope and dne_dx_val is not None:
        _check_negative_slope(loc, dne_dx_val)

    # Pedestal-top density, for the initial guess only
    if ne_inner is not None:
        ne_inner_guess = float(ne_inner)
        ne_inner_origin = _USER_ORIGIN
    else:
        ne_inner_guess = _profile_ne_inner(state, x_inner)
        ne_inner_origin = _STATE_NE_ORIGIN

    # Read off the state by callers after a solve
    state.ne_inner = ne_inner_guess
    if loc == "inner":
        state.dne_dx_inner = dne_dx_val
        state.dne_dx_neginf = dne_dx_val
    else:
        state.dne_dx_outer = dne_dx_val

    return NeBCs(loc=loc, x_inner=x_inner, ne_outer=ne_outer,
                 dne_dx=dne_dx_val, ne_inner_guess=ne_inner_guess,
                 origin=origin, ne_inner_origin=ne_inner_origin,
                 method=method,
                 tau_par=None if tau_par is None else float(tau_par))


def resolve_saarelma2023_neumann(state, bcs, x_D_KBM, D_KBM,
                                 require_negative_slope=False):
    """Set the "Saarelma2023" Neumann value, a no-op for other methods.

    Saarelma et al. 2023 Eq. (20): dn_e/dx(0) = -n_e(0) / sqrt(D_SOL tau_par),
    with D_SOL = D_NEO(0) + D_KBM(0) + C_ETG(0) / n_e(0). solve_uncoupled
    refreshes it every Picard iteration; solve_coupled computes it once from
    the initial-guess D_KBM. Also sets ``state.dne_dx_outer`` and ``state.D_sol``.

    Parameters
    ----------
    state : saarelma_connor
        Supplies ``D_NEO`` and ``C_ETG`` on ``state.x_init``.
    bcs : NeBCs
        From :func:`resolve_ne_bcs`; updated in place and returned.
    x_D_KBM : array_like
        Grid (m) of ``D_KBM``; need not be sorted.
    D_KBM : array_like
        KBM diffusivity (m^2/s) on ``x_D_KBM``.
    require_negative_slope : bool
        Raise if the value is not strictly negative.

    Returns
    -------
    NeBCs
        ``bcs``.
    """
    if bcs.method != "Saarelma2023":
        return bcs

    x_D_KBM = np.asarray(x_D_KBM, dtype=float)
    D_KBM = np.asarray(D_KBM, dtype=float)
    order = np.argsort(x_D_KBM)
    D_KBM_0 = float(np.interp(0.0, x_D_KBM[order], D_KBM[order]))
    x_init = np.asarray(state.x_init, dtype=float)
    D_NEO = np.broadcast_to(np.asarray(state.D_NEO, dtype=float),
                            x_init.shape)
    D_NEO_0 = float(np.interp(0.0, x_init, D_NEO))
    C_ETG_0 = float(np.interp(0.0, x_init, state.C_ETG))

    D_sol = D_NEO_0 + D_KBM_0 + C_ETG_0 / bcs.ne_outer
    if not (np.isfinite(D_sol) and D_sol > 0.0):
        raise ValueError(
            f"D_SOL = D_ped(0) = {D_sol!r} m^2/s (D_NEO = {D_NEO_0:.3e}, "
            f"D_KBM = {D_KBM_0:.3e}, C_ETG/n_e = "
            f"{C_ETG_0 / bcs.ne_outer:.3e}) is not positive; cannot form "
            "the Saarelma 2023 separatrix gradient."
        )

    dne_dx_val = -bcs.ne_outer / np.sqrt(D_sol * bcs.tau_par)
    if require_negative_slope:
        _check_negative_slope(bcs.loc, dne_dx_val)

    bcs.dne_dx = float(dne_dx_val)
    bcs.D_sol = float(D_sol)
    state.dne_dx_outer = bcs.dne_dx
    state.D_sol = bcs.D_sol
    return bcs


def build_ne_initial_guess(state, x_grid, initial_guess, bcs,
                           tanh_center=None, x_pwg=None):
    """Electron-density initial guess (m^-3) on ``x_grid``.

    "linear", "tanh" and "tanh_linear" run from ``bcs.ne_inner_guess`` at
    x_inner to ``bcs.ne_outer`` at the separatrix; "state" interpolates the
    current ``state.n_e`` as given, and warns if a user-set ne_x0 differs from
    its separatrix value by more than _STATE_GUESS_RTOL (relative).

    Parameters
    ----------
    state : saarelma_connor
        Used by "state" and "tanh_linear".
    x_grid : array_like
        Radial grid (m), 0 at the separatrix; need not be sorted.
    initial_guess : {"state", "linear", "tanh", "tanh_linear"}
        Shape of the guess.
    bcs : NeBCs
        From resolve_ne_bcs.
    tanh_center : float or None
        Centre (m, strictly inside (x_inner, 0)) of the "tanh" guess; None is
        the midpoint. Its half-width is the distance to the nearer endpoint
        divided by _TANH_EDGE_ARG, and it is rescaled to meet both end values.
    x_pwg : float or None
        Pedestal top (m, strictly inside (x_inner, 0)) of the "tanh_linear"
        guess: the line through ne_inner_guess with the state.n_e slope at
        x_inner, plus on [x_pwg, 0] a tanh step S scaled to reach ne_outer at
        0, with S and S' zero at x_pwg (n_e and dn_e/dx continuous).

    Returns
    -------
    ndarray
        n_e (m^-3) on ``x_grid``.
    """
    x_grid = np.asarray(x_grid, dtype=float)
    x_left = float(bcs.x_inner)
    x_right = 0.0
    ne_inner_val = float(bcs.ne_inner_guess)
    ne_outer_val = float(bcs.ne_outer)

    if initial_guess == "linear":
        xi = (x_grid - x_left) / (x_right - x_left)
        return ne_inner_val + (ne_outer_val - ne_inner_val) * xi

    if initial_guess == "state":
        psi_to_x = interp1d(state.psi_N_pres, state.x_init, kind='linear',bounds_error=False, fill_value='extrapolate')
        x_state = psi_to_x(state.psi_ne_eval)
        # The profile is used as given, so a user n_e(0) is not imposed on it
        if getattr(state, "ne_x0_manual", False):
            ne_guess_x0 = float(np.interp(0.0, x_state, state.n_e))
            if abs(ne_guess_x0 - ne_outer_val) > _STATE_GUESS_RTOL * ne_outer_val:
                warnings.warn(
                    f"initial_guess='state' with a user-set ne_x0: the n_e guess "
                    f"(state.n_e) has n_e(0) = {ne_guess_x0:.4e} m^-3 at the "
                    f"separatrix, not consistent with the imposed n_e(0) = ne_x0 = "
                    f"{ne_outer_val:.4e} m^-3. The solution still meets ne_x0, but "
                    f"the first D_KBM / alpha_bar"
                    + (" / D_SOL" if bcs.method == "Saarelma2023" else "")
                    + " are computed from this guess. Use initial_guess='tanh' "
                    "(built from ne_x0) or leave ne_x0 unset to avoid the mismatch.",
                    stacklevel=2)
        return np.interp(x_grid, x_state, state.n_e)

    if initial_guess == "tanh":
        center = (0.5 * (x_left + x_right) if tanh_center is None
                  else float(tanh_center))
        if not (x_left < center < x_right):
            raise ValueError(
                f"tanh_center = {center} m must lie strictly inside "
                f"(x_inner, 0) = ({x_left}, {x_right}) m."
            )
        h = min(center - x_left, x_right - center) / _TANH_EDGE_ARG
        t = np.tanh((x_grid - center) / h)
        t_in = np.tanh((x_left - center) / h)
        t_out = np.tanh((x_right - center) / h)
        # s_ne = 1 at x_inner, 0 at the separatrix
        s_ne = (t_out - t) / (t_out - t_in)
        return ne_outer_val + (ne_inner_val - ne_outer_val) * s_ne

    if initial_guess == "tanh_linear":
        if x_pwg is None:
            raise ValueError('initial_guess="tanh_linear" needs x_pwg.')
        x_p = float(x_pwg)
        if not (x_left < x_p < x_right):
            raise ValueError(
                f"x_pwg = {x_p} m must lie strictly inside "
                f"(x_inner, 0) = ({x_left}, {x_right}) m."
            )
        # Linear piece through ne_inner with the profile slope at x_inner
        slope = _profile_gradient_at(state, x_left)
        line = ne_inner_val + slope * (x_grid - x_left)
        line_0 = ne_inner_val + slope * (x_right - x_left)
        # Step on [x_pwg, 0]: a tanh minus its tangent at x_pwg, rescaled to 1 at 0
        center = 0.5 * (x_p + x_right)
        h = (x_right - center) / _TANH_EDGE_ARG

        def _bump(xx):
            t_p = np.tanh((x_p - center) / h)
            dt_p = (1.0 - t_p ** 2) / h
            return np.tanh((xx - center) / h) - t_p - dt_p * (xx - x_p)

        step = np.where(x_grid >= x_p, _bump(x_grid) / _bump(x_right), 0.0)
        return line + (ne_outer_val - line_0) * step

    raise ValueError(
        f"Unknown initial_guess={initial_guess!r}."
    )



def build_neutral_initial_guess(state, x_grid, ne_init,
                                nFC_ic="solve", nCX_ic="solve"):
    """Neutral initial guesses for the coupled solver at a given n_e guess.

    Parameters
    ----------
    state : saarelma_connor
        Supplies the coefficient arrays on ``state.x_init`` and the
        separatrix values ``nFC_x0`` / ``nCX_x0``.
    x_grid : array_like
        Radial grid (m), 0 at the separatrix; need not be sorted.
    ne_init : array_like
        n_e guess (m^-3) on ``x_grid``.
    nFC_ic : {"solve", "state"}
        "solve" integrates Saarelma et al. 2023 Eq. 14, |V_FC| d(f_FC n_FC)/dx =
        n_e (S_i + S_CX) n_FC, in closed form from the separatrix; "state"
        interpolates the previous solution ``state.nFC``, floored at
        1e-15 nFC_x0.
    nCX_ic : {"solve", "scale nFC", "state"}
        "solve" integrates Eq. 10, |V_CX| d(f_CX g n_CX)/dx =
        n_e (S_i n_CX - S_CX n_FC / 2), with an integrating factor from
        the separatrix; "scale nFC" uses nFC_init nCX_x0 / nFC_x0; "state"
        interpolates ``state.nCX``, floored at 1e-15 nCX_x0.

    Returns
    -------
    nFC_init, nCX_init : ndarray
        Neutral densities (m^-3) in the order of ``x_grid``.
    """
    x_grid = np.asarray(x_grid, dtype=float)
    ne_init = np.asarray(ne_init, dtype=float)

    # Built in descending x (separatrix first), where the Dirichlet data are
    order_desc = np.argsort(x_grid)[::-1]
    x_desc = x_grid[order_desc]
    ne_desc = ne_init[order_desc]
    Si_desc = np.interp(x_desc, state.x_init, state.S_i_pres)
    Scx_desc = np.interp(x_desc, state.x_init, state.S_cx_pres)
    fFC_desc = np.interp(x_desc, state.x_init, state.fFC)
    fCX_desc = np.interp(x_desc, state.x_init, state.fCX)
    g_desc = np.interp(x_desc, state.x_init, state.gradr2_fsa)
    Vcx_desc = np.interp(x_desc, state.x_init, np.abs(state.V_cx_pres))

    def _state_on_desc(name, psi_name):
        """``state.<name>`` (on ``state.<psi_name>``) interpolated onto x_desc."""
        vals = np.asarray(getattr(state, name, []), dtype=float)
        psi_n = np.asarray(getattr(state, psi_name, []), dtype=float)
        if vals.size == 0 or vals.size != psi_n.size:
            raise ValueError(
                f"state.{name} (size {vals.size}) / state.{psi_name} "
                f"(size {psi_n.size}) are empty or mismatched; the 'state' "
                "neutral initial guess needs a previous Saarelma-Connor "
                "solve (see ESCAPE_solve)."
            )
        psi_to_x = interp1d(state.psi_N_pres, state.x_init, kind='linear',
                            bounds_error=False, fill_value='extrapolate')
        x_n = psi_to_x(psi_n)
        order = np.argsort(x_n)
        return np.interp(x_desc, x_n[order], vals[order])

    def _scatter(vals_desc):
        out = np.empty_like(x_grid)
        out[order_desc] = vals_desc
        return out

    # n_FC
    if nFC_ic == "solve":
        # Saarelma et al. 2023 Eq. 14 at frozen n_e:
        #   |V_FC| d/dx[f_FC n_FC] = n_e (S_i + S_CX) n_FC,
        # homogeneous in u = f_FC n_FC, so the integrating factor from
        # the separatrix gives n_FC in closed form.
        integrand_init = (
            ne_desc * (Si_desc + Scx_desc) / (fFC_desc * abs(state.V_FC))
        )
        cumint_desc = cumulative_trapezoid(integrand_init, x_desc, initial=0.0)
        nFC_on_desc = state.nFC_x0 * np.exp(cumint_desc)
    elif nFC_ic == "state":
        # Previous solutions can undershoot slightly below 0 in the core
        nFC_on_desc = np.clip(_state_on_desc('nFC', 'psi_nFC_eval'),
                              1e-15 * state.nFC_x0, None)
    else:
        raise ValueError(
            f"Unknown nFC_ic={nFC_ic!r}; expected 'solve' or "
            "'state'."
        )

    nFC_init = _scatter(nFC_on_desc)
    if np.any(nFC_init < 0):
        raise ValueError(
            f"nFC_init = {nFC_init} is negative, which is not allowed."
        )

    # n_CX
    if nCX_ic == "solve":
        # Initial guess for nCX from the n_CX fluid governing equation
        # (Saarelma et al. 2023 Eq. 10):
        #
        #   |V_CX| d/dx[ f_CX g n_CX ] = n_e (n_CX S_i - (S_CX/2) n_FC)
        #
        # Let u = f_CX g n_CX and tau = -x (inward distance, >= 0). Then
        #   du/dtau = -P(tau) u + Q(tau)
        # with
        #   P = n_e S_i / (|V_CX| f_CX g)
        #   Q = n_e S_CX n_FC / (2 |V_CX|)   <-- Note: f_CX is no longer here!
        # Integrating factor nu(tau) = exp(int_0^tau P dtau') gives
        #   u(tau) = (u(0) + int_0^tau nu Q dtau') / nu(tau)
        # with u(0) = f_CX(0) * g(0) * nCX_x0.
        # Finally, n_CX = u / (f_CX g).
        tau_desc = -x_desc                              # >= 0, ascending from 0

        P_desc = ne_desc * Si_desc / (Vcx_desc * fCX_desc * g_desc)
        Q_desc = ne_desc * Scx_desc * nFC_on_desc / (2.0 * Vcx_desc)

        int_P = cumulative_trapezoid(P_desc, tau_desc, initial=0.0)
        nu_desc = np.exp(int_P)
        nu_Q_int = cumulative_trapezoid(nu_desc * Q_desc, tau_desc, initial=0.0)

        u_desc_0 = fCX_desc[0] * g_desc[0] * state.nCX_x0
        u_desc = (u_desc_0 + nu_Q_int) / nu_desc

        nCX_init = _scatter(u_desc / (fCX_desc * g_desc))
    elif nCX_ic == "scale nFC":
        nCX_init = nFC_init * state.nCX_x0 / state.nFC_x0
    elif nCX_ic == "state":
        nCX_init = _scatter(np.clip(_state_on_desc('nCX', 'psi_nCX_eval'),
                                    1e-15 * state.nCX_x0, None))
    else:
        raise ValueError(
            f"Unknown nCX_ic={nCX_ic!r}."
        )

    return nFC_init, nCX_init


def resolve_integration_constant(state, dne_dx_neginf=None):
    """Saarelma's integration constant C = dn_e/dx(x=-inf) (m^-4) of the uncoupled model.

    Not a boundary condition: it enters Saarelma et al. 2023 Eqs. 15/16 as (dn_e/dx - C), the
    source accumulated from deep inside, and is resolved for both pathways.
    Uses ``dne_dx_neginf`` if given, else the input n_e gradient at x_inner.

    Returns
    -------
    float
        C, also stored as ``state.dne_dx_neginf``.
    """
    if dne_dx_neginf is not None:
        val = float(dne_dx_neginf)
    else:
        val = _input_gradient_at(state, _psi_at_x(state, float(state.x_inner)),
                                 "x_inner psi_N")
    state.dne_dx_neginf = val
    return val


def resolve_fixed_ne_bcs(state, sc_params, model):
    """Resolve the n_e boundary values once, to be held fixed through the ESCAPE loop.

    n_e(0), the Neumann dn_e/dx and (uncoupled) dn_e/dx(x=-inf) are each the
    user's value if given, else read off the input n_e profile. With
    dne_method='Saarelma2023' (ne_grad_bc_loc='outer' only) the Neumann value
    is not fixed: it is left as None, and each solve sets it from D_SOL and
    the fixed n_e(0) and tau_par (resolve_saarelma2023_neumann). Sets
    ``state.ne_x0`` and ``state.ne_x0_manual``.

    Parameters
    ----------
    state : ESCAPE
        Holds the input n_e profile and the equilibrium.
    sc_params : dict
        Reads ``ne_grad_bc_loc``, ``psi_N_inner_boundary`` (required),
        ``dne_method`` ('input profiles', 'user' or 'Saarelma2023'),
        ``dne_dx_bc``, ``tau_par`` (Saarelma2023 only), ``dne_dx_neginf``; pops ``ne_x0`` (m^-3, default the profile at
        psi_N = 1) and ``psi_N_dne_dx_neginf`` (default psi_N_inner_boundary).
    model : {'uncoupled', 'coupled'}
        Normalised model name; 'coupled' has no dn_e/dx(x=-inf).

    Returns
    -------
    dict
        'loc', 'dne_method', 'ne_x0', 'dne_dx_bc', 'psi_N_bc',
        'dne_dx_neginf', 'psi_N_dne_dx_neginf' and the '*_source' of each
        value ('user' or 'input profiles'). For 'Saarelma2023', 'dne_method'
        and 'dne_dx_bc_source' are 'Saarelma2023', 'dne_dx_bc' is None and
        'tau_par' (s) is added.

    Raises
    ------
    ValueError
        For 'Saarelma2023' without ne_grad_bc_loc='outer' or a positive
        tau_par, tau_par with another method, conflicting or misplaced inputs, or a
        location outside the input profile's psi_N range.
    """
    loc = check_ne_bc_loc(sc_params.get('ne_grad_bc_loc', 'inner'))
    psi_C_user = sc_params.pop('psi_N_dne_dx_neginf', None)
    C_user = sc_params.get('dne_dx_neginf')

    # Reject options that would let a value move, or that conflict
    method_given = sc_params.get('dne_method') is not None
    method = str(sc_params.get('dne_method') or 'input profiles').lower()
    saarelma = method == 'saarelma2023'
    if saarelma:
        # dn_e/dx(0) follows D_SOL in each solve; n_e(0) and tau_par stay fixed.
        # Requires loc='outer', a positive tau_par and no dne_dx_bc.
        check_dne_method('Saarelma2023', loc, dne_dx_bc=sc_params.get('dne_dx_bc'),
                         tau_par=sc_params.get('tau_par'))
    else:
        if method not in ('user', 'input profiles'):
            check_dne_method(method, loc)
        if method == 'user' and sc_params.get('dne_dx_bc') is None:
            raise ValueError("dne_method='user' requires sc_params['dne_dx_bc'].")
        if method_given and method != 'user' and sc_params.get('dne_dx_bc') is not None:
            raise ValueError(
                f"sc_params['dne_dx_bc'] is a user value, but dne_method={method!r} "
                "takes it from the input profiles; set dne_method='user' (or leave "
                "dne_method out) to use it.")
        if sc_params.get('tau_par') is not None:
            raise ValueError("tau_par is only used by dne_method='Saarelma2023' "
                             f"(got dne_method={method!r}).")
    if C_user is not None and psi_C_user is not None:
        raise ValueError(
            "give either sc_params['dne_dx_neginf'] (the value) or "
            "sc_params['psi_N_dne_dx_neginf'] (where to read it off the given "
            "n_e profile), not both.")
    if model == 'coupled' and (C_user is not None or psi_C_user is not None):
        raise ValueError("dne_dx_neginf / psi_N_dne_dx_neginf only apply to "
                         "model='uncoupled'; the coupled model has no integration constant "
                         "dn_e/dx(x=-inf).")

    ne_x0 = sc_params.pop('ne_x0', None)
    if 'ne_x0' in (sc_params.get('free_params') or {}):
        raise ValueError(
            "n_e(x=0) is set once, before the loop, from sc_params['ne_x0'] (or "
            "the given profile); drop it from sc_params['free_params'], where it "
            "would reset it in each solve.")
    if ne_x0 is not None and not float(ne_x0) > 0.0:
        raise ValueError(f"ne_x0 = {ne_x0!r} m^-3 must be positive.")

    psi_in = sc_params.get('psi_N_inner_boundary')
    if psi_in is None:
        raise ValueError(
            "fixed n_e boundary conditions need a fixed "
            "sc_params['psi_N_inner_boundary'], so they stay at one location.")
    psi_in = float(psi_in)
    psi_C = psi_in if psi_C_user is None else float(psi_C_user)

    _check_in_input_range(state, 'psi_N_inner_boundary', psi_in)

    # n_e(x=0), Dirichlet
    if ne_x0 is not None:
        ne_x0, ne_x0_src = float(ne_x0), 'user'
    else:
        ne_x0, ne_x0_src = _input_ne_at(state, 1.0), 'input profiles'
    state.ne_x0 = ne_x0
    state.ne_x0_manual = ne_x0_src == 'user'

    # The Neumann value at the chosen location
    psi_bc = 1.0 if loc == 'outer' else psi_in
    tau_par = None
    if saarelma:
        # set by the solver from D_SOL (resolve_saarelma2023_neumann)
        dne_dx_bc, bc_src = None, 'Saarelma2023'
        tau_par = float(sc_params['tau_par'])
    elif sc_params.get('dne_dx_bc') is not None:
        dne_dx_bc, bc_src = float(sc_params['dne_dx_bc']), 'user'
    else:
        dne_dx_bc, bc_src = _input_gradient_at(state, psi_bc), 'input profiles'

    # dn_e/dx(x=-inf), uncoupled only
    if model != 'uncoupled':
        dne_dx_neginf, C_src, psi_C = None, None, None
    elif C_user is not None:
        dne_dx_neginf, C_src, psi_C = float(C_user), 'user', None
    elif loc == 'inner' and abs(psi_C - psi_in) <= _PSI_TOL:
        # same location as the inner Neumann value
        dne_dx_neginf, C_src = dne_dx_bc, bc_src
    else:
        dne_dx_neginf = _input_gradient_at(state, psi_C, 'psi_N_dne_dx_neginf')
        C_src = 'input profiles'

    fixed = {
        'loc': loc,
        'dne_method': bc_src,
        'ne_x0': ne_x0, 'ne_x0_source': ne_x0_src,
        'dne_dx_bc': dne_dx_bc, 'psi_N_bc': psi_bc, 'dne_dx_bc_source': bc_src,
        'dne_dx_neginf': dne_dx_neginf, 'psi_N_dne_dx_neginf': psi_C,
        'dne_dx_neginf_source': C_src,
    }
    if saarelma:
        fixed['tau_par'] = tau_par
    return fixed


def check_fixed_ne_bcs(state, fixed, model, ESCAPE_iter):
    """Raise RuntimeError if the last solve imposed n_e boundary values other
    than ``fixed`` (from resolve_fixed_ne_bcs); ``ESCAPE_iter`` labels the error.
    For 'Saarelma2023' the gradient is not compared (it follows D_SOL); tau_par
    is, and the gradient must be finite and negative."""
    imposed = {
        'ne_x0': float(state.ne_x0),
        'loc': state.ne_bcs.loc,
        'dne_method': state.ne_bcs.method,
    }
    saarelma = fixed['dne_method'] == 'Saarelma2023'
    if saarelma:
        # dn_e/dx(0) is recomputed from D_SOL in each solve; tau_par is fixed
        tau = state.ne_bcs.tau_par
        imposed['tau_par'] = None if tau is None else float(tau)
    else:
        imposed['dne_dx_bc'] = float(state.ne_bcs.dne_dx)
    if model == 'uncoupled':
        imposed['dne_dx_neginf'] = float(state.dne_dx_neginf)
    bad = [f"{k} = {v!r} (fixed {fixed[k]!r})" for k, v in imposed.items()
           if v != fixed[k]]
    if saarelma:
        g = state.ne_bcs.dne_dx
        if g is None or not (np.isfinite(g) and g < 0.0):
            bad.append(f"Saarelma2023 dne_dx_bc = {g!r} (must be finite and negative)")
    if bad:
        raise RuntimeError(
            f"ESCAPE iteration {ESCAPE_iter}: the Saarelma-Connor solve imposed "
            f"n_e boundary values that differ from the fixed ones: "
            f"{'; '.join(bad)}.")


def reject_legacy_ne_inner_bc(ne_inner_bc):
    """Raise ValueError unless ``ne_inner_bc`` is "neumann" (the removed
    Dirichlet inner boundary is rejected); returns it lower-cased."""
    val = str(ne_inner_bc).lower()
    if val != "neumann":
        raise ValueError(
            f"ne_inner_bc={ne_inner_bc!r} is no longer supported.  The only "
            f"two n_e boundary-condition pathways are ne_grad_bc_loc="
            f"'inner' (Neumann dn_e/dx at x_inner + Dirichlet n_e at the "
            f"separatrix) and 'outer' (Neumann dn_e/dx + Dirichlet n_e both "
            f"at the separatrix).  A Dirichlet condition at the inner "
            f"boundary is not one of them; drop ne_inner_bc and select the "
            f"pathway with ne_grad_bc_loc."
        )
    return val


def integrate_from_separatrix(fun, y0, x_grid, method="Radau",
                              rtol=1e-8, atol=1e-10, positive_index=0):
    """Solve the "outer" pathway as an IVP from the separatrix inward.

    Integrates Y' = fun(x, Y) with solve_ivp from Y(x_grid[-1]) = y0 to
    x_grid[0]; ``fun`` is vectorised as for solve_bvp. The solve fails if
    component ``positive_index`` (n_e) reaches zero.

    Returns
    -------
    OptimizeResult
        The solve_bvp fields the solvers read: ``x`` (ascending, x_grid plus
        the integrator steps), ``y``, ``sol``, ``success``, ``status``,
        ``message``, ``nfev``.
    """
    x_grid = np.asarray(x_grid, dtype=float)

    def _hit_zero(t, y):
        return y[positive_index]
    _hit_zero.terminal = True
    _hit_zero.direction = -1

    ivp = solve_ivp(fun, (x_grid[-1], x_grid[0]), np.asarray(y0, dtype=float),
                    method=method, rtol=rtol, atol=atol,
                    dense_output=True, vectorized=True, events=_hit_zero)

    if ivp.status == 0:
        x = np.union1d(x_grid, ivp.t)
        return OptimizeResult(x=x, y=ivp.sol(x), sol=ivp.sol, success=True,
                              status=0, message=ivp.message, nfev=ivp.nfev)

    if ivp.status == 1:
        msg = (f"n_e reached zero at x = {ivp.t_events[0][0]:.4e} "
               f"(solver units) while integrating from the separatrix "
               f"towards the inner boundary at x = {x_grid[0]:.4e}")
    else:
        msg = ivp.message
    return OptimizeResult(x=ivp.t[::-1], y=ivp.y[:, ::-1], sol=ivp.sol,
                          success=False, status=ivp.status, message=msg,
                          nfev=ivp.nfev)
