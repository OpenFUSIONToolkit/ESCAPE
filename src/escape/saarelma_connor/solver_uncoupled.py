"""Non-dimensional scipy solver for the original (uncoupled)
Saarelma-Connor pedestal model: n_e only, with the neutrals recovered from the
converged n_e.
"""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator, interp1d
from scipy.integrate import cumulative_trapezoid, solve_bvp

from escape.saarelma_connor import bc_ig_helpers as bcig
from escape.helpers.impurity_dilution import dilution_factor


# eV -> J
_EV2J = 1.60218e-19


class UncoupledSolverMixin:
    """Mixin adding the uncoupled n_e-only solver (solve_uncoupled) to
    saarelma_connor.
    """

    def _check_free_params_sc(self):
        """Backwards-compatible alias for check_free_params("uncoupled")."""
        self.check_free_params("uncoupled")

    def _ensure_sc_setup(self, x_res, free_params=None, force=False):
        """Apply free parameters, build the solver grids, form factors and
        C_ETG, locate the inner boundary, and set the non-dim scales.

        Sets
        ----
        x_inner (m), C_ETG, and the scales _L_sc = |x_inner|, _n0_sc = ne_x0,
        _S0_sc = S_i(0), _V0_sc = L n0 S0, _D0_sc = L^2 n0 S0.
        """
        if not hasattr(self, "_grid_cache"):
            self._grid_cache = {}

        self.apply_free_params(free_params, model="uncoupled")

        self._ensure_coefficient_grids(x_res, force=force)
        self.construct_C_ETG()

        if self.psi_N_inner_boundary is None:
            if not hasattr(self, "_D_KBM"):
                # find_inner_boundary needs a D_KBM; start with KBM off
                self._D_KBM = np.zeros_like(self.x_init)
            self.find_inner_boundary()
        else:
            self.x_inner = float(np.interp(
                self.psi_N_inner_boundary, self.psi_N_pres, self.x_init
            ))

        if float(self.x_inner) >= 0.0:
            raise ValueError(
                f"x_inner = {self.x_inner} must be strictly less than 0 "
                "(separatrix)."
            )

        # Reference scales
        self._L_sc = float(abs(self.x_inner))
        self._n0_sc = float(self.ne_x0)
        S0 = float(self.S_i_pres[-1])
        if not np.isfinite(S0) or S0 <= 0.0:
            raise RuntimeError(
                f"S_i(0) = {S0!r} m^3/s is not a usable separatrix "
                "ionisation rate; cannot non-dimensionalise."
            )
        self._S0_sc = S0
        self._V0_sc = self._L_sc * self._n0_sc * S0          # m/s
        self._D0_sc = (self._L_sc ** 2) * self._n0_sc * S0   # m^2/s

    def calc_D_KBM_average_sc(self, n_e_ped, x_ped, gate_mode="average"):
        """KBM diffusivity from the pedestal-averaged Connor-Hastie alpha (Saarelma et al. 2023 Eqs. 24-25).

        D_KBM = (alpha_bar - alpha_crit) C_KBM c_s rho_s^2 / a everywhere if
        alpha_bar > alpha_crit, else 0. 'average' averages alpha over all of
        ``x_ped``; 'steep_grad' over [psin* - (1 - psin*), 1], psin* the
        steepest pressure gradient in 0.85 <= psin <= 1. The ion pressure
        is diluted by ``self.impurity_dilution``.

        Parameters
        ----------
        n_e_ped : array
            n_e (m^-3) on ``x_ped``.
        x_ped : array
            Grid (m).
        gate_mode : {'average', 'steep_grad'}
            Averaging window of alpha.

        Returns
        -------
        ndarray
            D_KBM (m^2/s) on x_init, also stored as ``_D_KBM``. Also sets
            alpha_bar_ped, alpha_frac_above, kbm_gate_on, alpha_local_ped,
            pres_ped and psin_star ('steep_grad').
        """
        gate_mode = str(gate_mode).lower()
        if gate_mode not in ("average", "steep_grad"):
            raise ValueError(
                f"gate_mode must be 'average' or 'steep_grad', "
                f"got {gate_mode!r}."
            )
        x_ped = np.asarray(x_ped, dtype=float)
        n_e_ped = np.asarray(n_e_ped, dtype=float)

        T_e = np.interp(x_ped, self.x_init, self.T_e_pres)   # eV
        T_i = np.interp(x_ped, self.x_init, self.T_i_pres)   # eV
        alpha_nodp = np.interp(x_ped, self.x_init, self._alpha_nodp_xinit)

        # Neutral pressure neglected
        fd = dilution_factor(self.impurity_dilution, self.Z_eff, self.Z_i)
        _pres = n_e_ped * (T_e + fd*T_i) * _EV2J
        dpdx = np.gradient(_pres, x_ped) # Pa/m
        _alpha = alpha_nodp * dpdx # dimensionless

        if gate_mode == "steep_grad":
            psin = np.interp(x_ped, self.x_init, self.psi_N_pres)
            ped = (psin >= 0.85) & (psin <= 1.0)
            if not np.any(ped):
                raise ValueError(
                    "gate_mode='steep_grad' found no grid points with "
                    "0.85 <= psin <= 1.0."
                )
            i_star = np.flatnonzero(ped)[np.argmax(np.abs(dpdx[ped]))]
            psin_star = float(psin[i_star])
            psin_lo = psin_star - (1.0 - psin_star)
            window = (psin >= psin_lo) & (psin <= 1.0)
            # Warn if the grid's inner edge clips the search or the window
            psin_min = float(psin.min())
            if psin_min > 0.85:
                import warnings
                warnings.warn(
                    f"gate_mode='steep_grad': the grid starts at psin = "
                    f"{psin_min:.4f} > 0.85, so the steepest-gradient search "
                    f"only covers [{psin_min:.4f}, 1.0] (psin* = "
                    f"{psin_star:.4f})."
                )
            if psin_lo < psin_min - 1e-10:
                import warnings
                warnings.warn(
                    f"gate_mode='steep_grad': the alpha averaging window "
                    f"[{psin_lo:.4f}, 1.0] extends inside the grid's inner "
                    f"edge psin = {psin_min:.4f}; alpha_bar is averaged over "
                    f"[{psin_min:.4f}, 1.0] only."
                )
            self.psin_star = psin_star
            alpha_bar = float(np.mean(_alpha[window]))
        else:
            alpha_bar = float(np.mean(_alpha))
        gate = alpha_bar > self.alpha_crit
        self.alpha_bar_ped = alpha_bar
        self.alpha_frac_above = float(np.mean(_alpha > self.alpha_crit))
        self.kbm_gate_on = bool(gate)
        self.alpha_local_ped = _alpha
        self.pres_ped = _pres

        G_KBM_xinit = self.C_KBM * (self.c_s * self.rho_s ** 2) / self.a
        D_KBM_xinit = np.where(
            gate, (alpha_bar - self.alpha_crit) * G_KBM_xinit, 0.0
        )
        self._D_KBM = D_KBM_xinit
        return D_KBM_xinit

    def _exp_kernel_sc(self, n_e, x):
        """FC attenuation kernel E(x) = exp[int_0^x n_e (S_i + S_CX) / (f_FC |V_FC|) dx']
        (Saarelma et al. 2023 Eq. 11), so n_FC = nFC_x0 E, for ``n_e`` (m^-3) on ``x`` (m).
        """
        x = np.asarray(x, dtype=float)
        n_e = np.asarray(n_e, dtype=float)
        Si = np.interp(x, self.x_init, self.S_i_pres)
        Scx = np.interp(x, self.x_init, self.S_cx_pres)
        fFC = np.interp(x, self.x_init, self.fFC)
        integrand = n_e * (Si + Scx) / (fFC * abs(self.V_FC))

        # Integrate from the separatrix inward (descending x)
        order_desc = np.argsort(x)[::-1]
        cum_desc = cumulative_trapezoid(
            integrand[order_desc], x[order_desc], initial=0.0
        ) # results in a negative value for the sum, since integrand should be positive and integrating from 0 to x < 0
        integral_from_0 = np.empty_like(cum_desc)
        integral_from_0[order_desc] = cum_desc
        return np.exp(integral_from_0)

    def _C_cx_sc(self, x):
        """CX coefficient C_CX = 1 - (|V_FC| f_FC / (|V_CX| f_CX)) (S_i + S_CX/2) / (S_i + S_CX)
        of the Saarelma et al. 2023 Eq. 15 source, on ``x`` (m)."""
        x = np.asarray(x, dtype=float)
        Si = np.interp(x, self.x_init, self.S_i_pres)
        Scx = np.interp(x, self.x_init, self.S_cx_pres)
        Vcx = np.interp(x, self.x_init, np.abs(self.V_cx_pres))
        fFC = np.interp(x, self.x_init, self.fFC)
        fCX = np.interp(x, self.x_init, self.fCX)
        return 1.0 - (abs(self.V_FC) * fFC / (Vcx * fCX)) * (
            (Si + 0.5 * Scx) / (Si + Scx)
        )

    def _post_solve_neutrals_sc(self):
        """n_FC and n_CX (m^-3) on ``x_sol`` from the converged n_e (Saarelma et al. 2023 Eqs. 11-12).

        n_CX is floored at 0.

        Returns
        -------
        nFC, nCX : ndarray
        """
        x = np.asarray(self.x_sol, dtype=float)
        n_e = np.asarray(self.ne_sol, dtype=float)
        dne_dx = np.asarray(self.dne_dx_sol, dtype=float)

        nFC = self.nFC_x0 * self._exp_kernel_sc(n_e, x)

        g = np.interp(x, self.x_init, self.gradr2_fsa)
        D_ped = (np.interp(x, self.x_init, self.D_NEO + self._D_KBM)
                 + np.interp(x, self.x_init, self.C_ETG) / n_e)
        Vcx = np.interp(x, self.x_init, np.abs(self.V_cx_pres))
        fCX = np.interp(x, self.x_init, self.fCX)

        flux_term = -(g * D_ped / (Vcx * fCX)) * (dne_dx - self.dne_dx_neginf)
        fc_term = (self._C_cx_sc(x) - 1.0) * nFC
        nCX = np.maximum(flux_term + fc_term, 0.0)
        return nFC, nCX

    @staticmethod
    def _check_eq6_form_sc(eq6_form):
        """Return ``eq6_form`` lower-cased ('complete' or 'paper'); warns for 'paper'."""
        eq6_form = str(eq6_form).lower()
        if eq6_form not in ("complete", "paper"):
            raise ValueError(
                "eq6_form must be 'complete' (Saarelma et al. 2023 Eq. 16 "
                "with the shape factor 1 + S_CX/(2 S_i) kept) or 'paper' "
                f"(Saarelma et al. 2023 Eq. 16 as printed), got {eq6_form!r}."
            )
        if eq6_form == "paper":
            import warnings
            warnings.warn(
                "eq6_form='paper' is Saarelma et al. 2023 Eq. 16 "
                "as printed, which drops the shape factor "
                "1 + S_CX/(2 S_i) and cancels <|grad r|^2> against D_ped.  "
                "On the DIII-D 158091 case this makes it ~35x stiffer than "
                "the complete form "
                "and no implementation can solve it in double precision.  "
                "Use eq6_form='complete' instead.",
                RuntimeWarning, stacklevel=3
            )
        return eq6_form

    @staticmethod
    def _check_eq7_form_sc(eq7_form):
        """Return ``eq7_form`` lower-cased ('complete' or 'paper'); warns for 'paper'."""
        eq7_form = str(eq7_form).lower()
        if eq7_form not in ("complete", "paper"):
            raise ValueError(
                "eq7_form must be 'complete' (corrected Saarelma et al. 2023 Eq. 15) "
                "or 'paper' (Saarelma et al. 2023 Eq. 15 exactly as printed), got "
                f"{eq7_form!r}."
            )
        if eq7_form == "paper":
            import warnings
            warnings.warn(
                "eq7_form='paper' is Saarelma et al. 2023 Eq. 15 exactly as printed: "
                "-D_ped (n_e' - n_e'_in) in the bracket, i.e. D_ped instead "
                "of <|grad r|^2> D_ped / (|V_CX| f_CX).  It leaves "
                "1/<|grad r|^2> on the n_e (n_e' - n_e'_in) term and is "
                "dimensionally inconsistent (that coefficient is evaluated "
                "in SI, implicitly divided by 1 m/s), so expect it to be "
                "far stiffer than the complete form.",
                RuntimeWarning, stacklevel=3
            )
        return eq7_form

    @staticmethod
    def _check_first_step_sc(first_step):
        """Return ``first_step`` lower-cased ('auto', 'eq6' or 'skip')."""
        first_step = str(first_step).lower()
        if first_step not in ("auto", "eq6", "skip"):
            raise ValueError(
                "first_step must be 'auto', 'eq6', or 'skip', got "
                f"{first_step!r}."
            )
        return first_step

    def _first_step_failed_sc(self, tag, first_step, err):
        """Handle a failed first step (Saarelma et al. 2023 Eq. 16): raise RuntimeError if
        ``first_step='eq6'``, otherwise warn, record 'skip' and return False.
        """
        msg = (
            f"[{tag}] the first step (Saarelma et al. 2023 Eq. 16, eq6_form="
            f"{getattr(self, 'eq6_form', '?')!r}) has no usable solution "
            f"for this case: {err}.  Eq. 16 is a positive-feedback "
            "amplifier and admits no profile reaching n_e(0) = ne_x0 when "
            "the inner-boundary gradient, the pedestal width, or the "
            "D_ped shape make the amplification exp(int C_A6 N dxi) too "
            "large.  Remedies: first_step='skip' (start the Eq. 15 Picard "
            "loop from the initial guess, which is all Saarelma et al. 2023 "
            "use Eq. 16 for), a shallower dne_dx_bc, or an inner "
            "boundary closer to the separatrix."
        )
        if first_step == "eq6":
            raise RuntimeError(msg) from err
        import warnings
        warnings.warn(msg + "  Falling back to first_step='skip'.",
                      RuntimeWarning, stacklevel=3)
        self.first_step_used = "skip (Eq. 16 failed)"
        return False

    def _record_picard_sc(self, tag, converged, n_it, history,
                          picard_max_it, picard_relax, picard_rtol,
                          picard_gate_mode="average",
                          D_TG_treatment="implicit"):
        """Store ``picard_info`` and ``kbm_info``; raise RuntimeError (with a
        KBM-gate diagnosis) if the loop did not converge."""
        self.picard_info = {
            "converged": converged,
            "iterations": n_it,
            "gate_mode": picard_gate_mode,
            "D_TG_treatment": D_TG_treatment,
            "history": history,
        }
        self.kbm_info = {
            "treatment": "picard",
            "picard_gate_mode": picard_gate_mode,
            "D_TG_treatment": D_TG_treatment,
            "eq6_form": getattr(self, "eq6_form", None),
            "eq7_form": getattr(self, "eq7_form", None),
            "first_step": getattr(self, "first_step_used", None),
            "alpha_crit": float(self.alpha_crit),
            "picard_max_it": int(picard_max_it),
            "picard_rtol": float(picard_rtol),
            "picard_relax": (float(picard_relax) if np.isscalar(picard_relax)
                             else picard_relax),
            "picard_converged": converged,
            "picard_iterations": n_it,
        }
        if not converged:
            last = history[-1]["dne_rel"] if history else float("nan")
            msg = (
                f"[{tag}] Picard loop did not converge in {picard_max_it} "
                f"iterations (last |dne|_rel = {last:.3e})"
            )
            # KBM gate limit cycle: alpha_bar straddles alpha_crit
            gates = [h["kbm_gate_on"] for h in history[-6:]]
            if len(set(gates)) > 1:
                a_lo = min(h["alpha_bar"] for h in history[-6:])
                a_hi = max(h["alpha_bar"] for h in history[-6:])
                msg += (
                    f".  The KBM gate is flip-flopping: alpha_bar cycles "
                    f"over [{a_lo:.4f}, {a_hi:.4f}] across "
                    f"alpha_crit = {float(self.alpha_crit):.4f}, so the "
                    "frozen D_KBM alternates between its on and off "
                    "branches.  Damp it with picard_relax < 1 (e.g. 0.5), "
                    "or move alpha_crit away from alpha_bar"
                )
            else:
                msg += (
                    "; consider increasing picard_max_it or setting "
                    "picard_relax < 1"
                )
            raise RuntimeError(msg + ".")

    def solve_uncoupled(self,
                        x_res=40,
                        free_params=None,
                        ne_grad_bc_loc="inner",
                        dne_method="input profiles",
                        dne_dx_bc=None,
                        tau_par=None,
                        dne_dx_neginf=None,
                        initial_guess="tanh",
                        tanh_center=None,
                        x_pwg=None,
                        eq6_form="complete",
                        eq7_form="complete",
                        first_step="auto",
                        picard_max_it=50,
                        picard_rtol=1e-6,
                        picard_relax=1.0,
                        picard_gate_mode="average",
                        D_TG_treatment="implicit",
                        bvp_tol=1e-6,
                        bvp_max_nodes=5000,
                        ivp_method="Radau",
                        ivp_rtol=1e-8,
                        ivp_atol=1e-10,
                        reuse_setup=True,
                        verbose=None):
        """Solve the uncoupled (n_e only) Saarelma-Connor model in non-dimensional form.

        An optional first step solves Saarelma et al. 2023 Eq. 16 (no CX) for a
        starting profile; Picard iterations then solve the full Eq. 15 with the FC kernel E(x)
        and D_KBM frozen from the previous iterate, until the relative n_e
        change is below ``picard_rtol``. The neutrals are recovered from the
        converged n_e (_post_solve_neutrals_sc).

        Parameters
        ----------
        x_res : int
            Number of grid points on [x_inner, 0].
        free_params : dict or None
            Passed to apply_free_params.
        ne_grad_bc_loc : {"inner", "outer"}
            "inner" is a BVP (solve_bvp: ``bvp_tol``, ``bvp_max_nodes``);
            "outer" puts both conditions at the separatrix and integrates
            inward (solve_ivp: ``ivp_method``, ``ivp_rtol``, ``ivp_atol``).
        dne_method, dne_dx_bc, tau_par
            Neumann value, see bc_ig_helpers.resolve_ne_bcs ("Saarelma2023"
            is refreshed every Picard iteration).
        dne_dx_neginf : float or None
            Integration constant dn_e/dx(x=-inf) (m^-4), see
            bc_ig_helpers.resolve_integration_constant.
        initial_guess, tanh_center, x_pwg
            n_e initial guess, see bc_ig_helpers.build_ne_initial_guess.
        eq6_form, eq7_form : {'complete', 'paper'}
            'paper' uses Saarelma et al. 2023 Eqs. 16 / 15 as printed (much stiffer).
        first_step : {'auto', 'eq6', 'skip'}
            'auto' falls back to 'skip' if the Eq. 16 step fails; 'eq6' raises.
        picard_max_it, picard_rtol : int, float
            Picard iteration limit and tolerance.
        picard_relax : float or list
            Relaxation of E and D_KBM, see bc_ig_helpers.check_picard_relax.
        picard_gate_mode : {'average', 'steep_grad'}
            KBM gate window, see calc_D_KBM_average_sc.
        D_TG_treatment : {'implicit', 'picard'}
            'picard' also freezes D_TG = C_ETG / n_e from the previous
            iterate; 'implicit' keeps it inside the BVP/IVP.
        reuse_setup : bool
            False rebuilds the coefficient grids.
        verbose : bool or None
            None uses ``self.verbose``.

        Returns
        -------
        dict
            The common result dict (see _build_result_dict).

        Raises
        ------
        RuntimeError
            If a solve fails or the Picard loop does not converge.
        """
        v = self.verbose if verbose is None else bool(verbose)
        picard_gate_mode = str(picard_gate_mode).lower()
        relax_at, picard_relax = bcig.check_picard_relax(picard_relax)
        D_TG_treatment = str(D_TG_treatment).lower()
        if D_TG_treatment not in ("implicit", "picard"):
            raise ValueError(
                "D_TG_treatment must be 'implicit' or 'picard', got "
                f"{D_TG_treatment!r}."
            )
        self.D_TG_treatment = D_TG_treatment
        eq6_form = self._check_eq6_form_sc(eq6_form)
        self.eq6_form = eq6_form
        eq7_form = self._check_eq7_form_sc(eq7_form)
        self.eq7_form = eq7_form
        first_step = self._check_first_step_sc(first_step)
        self.first_step_used = first_step
        ne_grad_bc_loc = bcig.check_ne_bc_loc(ne_grad_bc_loc)
        self.ne_grad_bc_loc = ne_grad_bc_loc

        self._ensure_sc_setup(x_res, free_params=free_params,
                              force=not reuse_setup)
        L = self._L_sc
        n0 = self._n0_sc
        # Only the condition belonging to ne_grad_bc_loc and ne_x0 are looked up.
        nebcs = bcig.resolve_ne_bcs(
            self, ne_grad_bc_loc,
            dne_method=dne_method,
            dne_dx_bc=dne_dx_bc,
            tau_par=tau_par,
            require_negative_slope=True,
        )
        self.ne_bcs = nebcs
        # Integration constant C of the (N' - N'_in) source term (not a BC)
        dne_dx_C = bcig.resolve_integration_constant(
            self, dne_dx_neginf=dne_dx_neginf,
        )
        dN_in = (L / n0) * dne_dx_C

        # Equilibrium interpolators, functions of x (m)
        def _mk(arr):
            return interp1d(self.x_init, arr, kind='linear',
                            bounds_error=False, fill_value='extrapolate')

        g_x = _mk(self.gradr2_fsa)
        Si_x = _mk(self.S_i_pres)
        Scx_x = _mk(self.S_cx_pres)
        Vcx_x = _mk(np.abs(self.V_cx_pres))
        fFC_x = _mk(self.fFC)
        fCX_x = _mk(self.fCX)
        Vfc = abs(self.V_FC)

        # Non-dimensional grid and initial guess
        xi_grid = np.linspace(-1.0, 0.0, int(x_res))
        x_grid = L * xi_grid
        ne_init = bcig.build_ne_initial_guess(
            self, x_grid, initial_guess, nebcs,
            tanh_center=tanh_center,
            x_pwg=x_pwg,
        )
        self.ne_init = ne_init

        # D_KBM (and a "Saarelma2023" Neumann value) from the initial guess
        self.calc_D_KBM_average_sc(ne_init, x_grid,
                                   gate_mode=picard_gate_mode)
        D_KBM_frozen = self._D_KBM.copy()
        bcig.resolve_saarelma2023_neumann(self, nebcs, self.x_init,
                                          D_KBM_frozen,
                                          require_negative_slope=True)
        dN_bc = (L / n0) * nebcs.dne_dx

        if v:
            print(nebcs.describe(prefix="[sc scipy] "))
            print(f"[sc scipy] N'(bc)          = {dN_bc:.3e}")
            print(f"[sc scipy] N'_in (source C)= {dN_in:.3e}  "
                  f"(model constant, not a BC)")
            print(f"[sc scipy] scales: L = {L:.4e} m, n0 = {n0:.4e} m^-3, "
                  f"[D]_0 = {self._D0_sc:.4e} m^2/s")

        def _build_f_interp(D_KBM_xinit):
            """PCHIP interpolators of f0 = g (D_NEO + D_KBM) and f1 = g C_ETG
            and their x-derivatives."""
            f0_arr = self.gradr2_fsa * (self.D_NEO + D_KBM_xinit)
            f1_arr = self.gradr2_fsa * self.C_ETG
            f0_spl = PchipInterpolator(self.x_init, f0_arr, extrapolate=True)
            f1_spl = PchipInterpolator(self.x_init, f1_arr, extrapolate=True)
            return (f0_spl, f1_spl, f0_spl.derivative(),
                    f1_spl.derivative())

        def _frozen_tg(N_g, dN_g, f1_x, df1_x):
            """h = g D_TG = f1 / (n0 N) and dh/dx on x_grid, from (N, dN/dxi) on x_grid."""
            N_g = np.maximum(N_g, 1e-8)
            f1 = f1_x(x_grid)
            h = f1 / (n0 * N_g)
            dh = (df1_x(x_grid) / (n0 * N_g)
                  - f1 * dN_g / (L * n0 * N_g ** 2))
            return h, dh

        def _tg_interp(h, dh):
            """Cubic Hermite interpolant of h and its derivative, for _conductance."""
            h_spl = CubicHermiteSpline(x_grid, h, dh)
            return h_spl, h_spl.derivative()

        def _conductance(xi, N, f0_x, f1_x, df0_x, df1_x, tg=None):
            """Return x, F = g D_ped (m^2/s), C_K = L F'/F and C_N at (xi, N), with
            N floored at 1e-8. With ``tg`` (D_TG_treatment="picard") the ETG
            part is frozen, so F does not depend on N and C_N = 0.
            """
            x = L * xi
            if tg is not None:
                h_x, dh_x = tg
                F = f0_x(x) + h_x(x)
                C_K = (L / F) * (df0_x(x) + dh_x(x))
                return x, F, C_K, 0.0
            N_safe = np.maximum(N, 1e-8)
            f1 = f1_x(x)
            F = f0_x(x) + f1 / (n0 * N_safe)
            C_K = (L / F) * (df0_x(x) + df1_x(x) / (n0 * N_safe))
            C_N = f1 / (n0 * (N_safe ** 2) * F)
            return x, F, C_K, C_N

        def bc(Ya, Yb):
            return np.array([
                Ya[1] - dN_bc,   # Neumann at xi = -1 (inner)
                Yb[0] - 1.0,     # Dirichlet at xi = 0: N = ne_x0/n0 = 1
            ])

        def _solve(ode, Y_guess):
            """One solve: solve_bvp ("inner": N'(-1) = N'_bc, N(0) = 1) or, for
            "outer", an IVP from the separatrix with N(0) = 1, N'(0) = N'_bc."""
            if ne_grad_bc_loc == "inner":
                return solve_bvp(ode, bc, xi_grid, Y_guess,
                                 tol=bvp_tol, max_nodes=int(bvp_max_nodes),
                                 verbose=2 if v else 0)
            return bcig.integrate_from_separatrix(
                ode, [1.0, dN_bc], xi_grid, method=ivp_method,
                rtol=ivp_rtol, atol=ivp_atol,
            )

        # ---- Step 1: Saarelma et al. 2023 Eq. 16 (no CX), D_KBM from the initial guess
        f0_x, f1_x, df0_x, df1_x = _build_f_interp(D_KBM_frozen)

        dne_guess = np.gradient(ne_init, x_grid)
        Y_guess = np.vstack([ne_init / n0, dne_guess * (L / n0)])

        # D_TG_treatment="picard": D_TG frozen from the initial guess
        tg = None
        h_frozen = dh_frozen = None
        if D_TG_treatment == "picard":
            h_frozen, dh_frozen = _frozen_tg(Y_guess[0], Y_guess[1],
                                             f1_x, df1_x)
            tg = _tg_interp(h_frozen, dh_frozen)

        def ode_first(xi, Y):
            N, dN = Y
            x, _F, C_K, C_N = _conductance(
                xi, N, f0_x, f1_x, df0_x, df1_x, tg,
            )
            Si = Si_x(x)
            Scx = Scx_x(x)
            if eq6_form == "paper":
                # Saarelma et al. 2023 Eq. 16 as printed
                C_A6 = n0 * L * (Si + Scx) / (g_x(x) * Vfc)
            else:
                # Complete form, with the shape factor 1 + S_CX/(2 S_i)
                C_A6 = (n0 * L * (Si + Scx)
                        / ((1.0 + 0.5 * Scx / Si) * Vfc * fFC_x(x)))
            d2N = C_A6 * N * (dN - dN_in) - C_K * dN + C_N * dN ** 2
            return np.vstack([dN, d2N])

        sol = None
        if first_step != "skip":
            sol = _solve(ode_first, Y_guess)
            err = None
            if not sol.success:
                err = RuntimeError(sol.message)
            elif sol.y[0].min() <= 0.0:
                # A profile that crosses zero is not a usable start
                err = RuntimeError(
                    f"the solution is not positive (min n_e = "
                    f"{n0 * sol.y[0].min():.3e} m^-3)"
                )
            if err is not None:
                self._first_step_failed_sc("sc scipy", first_step, err)
                sol = None
            else:
                self.sol_first = sol
                if v:
                    print(f"[sc scipy] first step (Saarelma et al. 2023 Eq. 16) converged, "
                          f"alpha_bar(guess) = {self.alpha_bar_ped:.4f}, "
                          f"KBM {'ON' if self.kbm_gate_on else 'OFF'}")

        # Previous iterate on its own grid (the initial guess without step 1)
        if sol is None:
            x_prev = x_grid
            N_prev, dN_prev = Y_guess
            if v:
                print("[sc scipy] first step skipped; the Saarelma et al. 2023 Eq. 15 Picard loop "
                      f"starts from initial_guess={initial_guess!r}")
        else:
            x_prev = L * sol.x
            N_prev, dN_prev = sol.y[0], sol.y[1]

        # ---- Step 2: Picard iterations of Saarelma et al. 2023 Eq. 15
        picard_history = []
        picard_converged = False
        n_picard = 0
        E_frozen = None
        prev_gate = bool(self.kbm_gate_on)

        for it in range(1, int(picard_max_it) + 1):
            n_picard = it
            relax = relax_at(it)

            ne_prev = n0 * N_prev

            # Refreeze E(x) and D_KBM from the previous iterate, relaxed
            E_new = np.interp(
                x_grid, x_prev, self._exp_kernel_sc(ne_prev, x_prev)
            )
            if E_frozen is None:
                E_frozen = E_new
            else:
                E_frozen = (relax * E_new
                            + (1.0 - relax) * E_frozen)
            E_x = interp1d(x_grid, E_frozen, kind='linear',
                           bounds_error=False, fill_value='extrapolate')

            ne_prev_on_grid = np.interp(x_grid, x_prev, ne_prev)
            D_KBM_new = self.calc_D_KBM_average_sc(
                ne_prev_on_grid, x_grid,
                gate_mode=picard_gate_mode,
            )
            gate_now = bool(self.kbm_gate_on)
            D_KBM_frozen = (relax * D_KBM_new
                            + (1.0 - relax) * D_KBM_frozen)
            self._D_KBM = D_KBM_frozen
            f0_x, f1_x, df0_x, df1_x = _build_f_interp(D_KBM_frozen)

            # Previous iterate on x_grid: warm start, and D_TG source for "picard"
            N_guess = np.interp(x_grid, x_prev, N_prev)
            dN_guess = np.interp(x_grid, x_prev, dN_prev)
            if D_TG_treatment == "picard":
                h_new, dh_new = _frozen_tg(N_guess, dN_guess, f1_x, df1_x)
                h_frozen = (relax * h_new
                            + (1.0 - relax) * h_frozen)
                dh_frozen = (relax * dh_new
                             + (1.0 - relax) * dh_frozen)
                tg = _tg_interp(h_frozen, dh_frozen)

            # Refresh a "Saarelma2023" Neumann value with the new D_KBM
            bcig.resolve_saarelma2023_neumann(self, nebcs, self.x_init,
                                              D_KBM_frozen,
                                              require_negative_slope=True)
            dN_bc = (L / n0) * nebcs.dne_dx

            def ode_full(xi, Y):
                N, dN = Y
                x, F, C_K, C_N = _conductance(
                    xi, N, f0_x, f1_x, df0_x, df1_x, tg,
                )
                Si = Si_x(x)
                Scx = Scx_x(x)
                Vcx = Vcx_x(x)
                fCX = fCX_x(x)
                C_cx = 1.0 - (Vfc * fFC_x(x) / (Vcx * fCX)) * (
                    (Si + 0.5 * Scx) / (Si + Scx)
                )
                if eq7_form == "paper":
                    # Saarelma et al. 2023 Eq. 15 as printed (dimensionally inconsistent, evaluated in SI)
                    C_A = n0 * L * Si / g_x(x)
                else:
                    C_A = n0 * L * Si / (Vcx * fCX)
                C_E = (L ** 2) * Si * C_cx * self.nFC_x0 * E_x(x) / F
                d2N = (C_A * N * (dN - dN_in) - C_E * N
                       - C_K * dN + C_N * dN ** 2)
                return np.vstack([dN, d2N])

            sol = _solve(ode_full, np.vstack([N_guess, dN_guess]))
            if not sol.success:
                raise RuntimeError(
                    f"[sc scipy] Picard iteration {it} "
                    f"{'BVP' if ne_grad_bc_loc == 'inner' else 'IVP'} "
                    f"failed: {sol.message}"
                )
            x_prev = L * sol.x
            N_prev, dN_prev = sol.y[0], sol.y[1]

            ne_new_on_grid = n0 * np.interp(x_grid, x_prev, N_prev)
            dn_rel = np.max( abs(ne_new_on_grid - ne_prev_on_grid) / np.maximum(ne_new_on_grid, 1e-8) )

            picard_history.append({
                "iteration": it,
                "alpha_bar": float(self.alpha_bar_ped),
                "alpha_frac_above": float(self.alpha_frac_above),
                "kbm_gate_on": gate_now,
                "dne_rel": float(dn_rel),
                "picard_relax": float(relax),
                "D_sol": nebcs.D_sol,
                "dne_dx_bc": float(nebcs.dne_dx),
                # n_e input to (alpha_bar from it) and output of this iteration
                "x": x_grid.copy(),
                "ne_in": ne_prev_on_grid.copy(),
                "ne_out": ne_new_on_grid.copy(),
            })
            if v:
                d_sol_str = ("" if nebcs.D_sol is None
                             else f", D_SOL = {nebcs.D_sol:.4e}")
                print(
                    f"[sc scipy] picard it {it:3d}: |dne|_rel = {dn_rel:.3e}, "
                    f"relax = {relax:.2f}, "
                    f"alpha_bar = {self.alpha_bar_ped:.4f}, "
                    f"KBM {'ON' if gate_now else 'OFF'}{d_sol_str}"
                )
            # if dn_rel < float(picard_rtol) and gate_now == prev_gate:
            if dn_rel < float(picard_rtol):
                picard_converged = True
                break
            prev_gate = gate_now

        self._record_picard_sc("sc scipy", picard_converged, n_picard,
                               picard_history, picard_max_it, picard_relax,
                               picard_rtol,
                               picard_gate_mode,
                               D_TG_treatment=D_TG_treatment)

        # Store the solution
        self.hat_x_sol = sol.x.copy()
        self.hat_ne_sol = sol.y[0].copy()
        self.x_sol = L * sol.x
        self.ne_sol = n0 * sol.y[0]
        self.dne_dx_sol = (n0 / L) * sol.y[1]
        self.E_sol = np.interp(self.x_sol, x_grid, E_frozen)
        self.sol = sol
        # D_TG of the last solve on x_grid; None for "implicit"
        self.D_TG_frozen = (None if h_frozen is None
                            else h_frozen / g_x(x_grid))

        if v:
            print(f"[sc scipy] solved.  n_e in "
                  f"[{self.ne_sol.min():.3e}, {self.ne_sol.max():.3e}] m^-3")
        return self._build_result_dict('uncoupled')