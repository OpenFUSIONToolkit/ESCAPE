"""Non-dimensional scipy solver for the coupled three-equation
(n_e, n_FC, n_CX) Saarelma-Connor pedestal model.
"""

import warnings

import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import interp1d

from escape.saarelma_connor import bc_ig_helpers as bcig
from escape.helpers.impurity_dilution import dilution_factor


# eV -> J
_EV2J = 1.60218e-19


class CoupledSolverMixin:
    """Mixin adding the coupled three-equation solver (solve_coupled) to
    saarelma_connor.
    """

    def _set_nondim_scales(self, verbose=False):
        """Set the non-dimensional reference scales.

        L = |x_inner|, n0 = ne_x0, T0 = (T_e + T_i)(0) (J), S0 = S_i(0), and
        the derived tau = 1/(n0 S0), [V]_0 = L/tau, [D]_0 = L^2/tau.

        Sets
        ----
        _L_nd, _n0_nd, _T0_nd, _S0_nd, _tau_nd, _V0_nd, _D0_nd,
        _ETG_scale_nd (= n0 [D]_0), _KBMB_scale_nd (= L^3 S0 / T0).
        """
        if not hasattr(self, "x_inner") or self.x_inner is None:
            raise RuntimeError(
                "x_inner is not set.  Call setup_solver_grids and/or "
                "find_inner_boundary before _set_nondim_scales."
            )
        if not hasattr(self, "ne_x0"):
            raise RuntimeError("ne_x0 is not set on this instance.")

        self._L_nd  = float(abs(self.x_inner))
        self._n0_nd = float(self.ne_x0)

        # Separatrix is index -1 of the psi_N_pres arrays
        T_e0_eV = float(self.T_e_pres[-1])
        T_i0_eV = float(self.T_i_pres[-1])
        self._T0_nd = (T_e0_eV + T_i0_eV) * _EV2J  # in J

        S0 = float(self.S_i_pres[-1])
        if not np.isfinite(S0) or S0 <= 0.0:
            raise RuntimeError(
                f"S_i(0) = {S0!r} m^3/s is not a usable separatrix "
                "ionisation rate; cannot non-dimensionalise."
            )
        self._S0_nd = S0

        self._tau_nd = 1.0 / (self._n0_nd * self._S0_nd)
        self._V0_nd  = self._L_nd / self._tau_nd
        self._D0_nd  = (self._L_nd ** 2) / self._tau_nd

        self._ETG_scale_nd  = (self._L_nd ** 2) * (self._n0_nd ** 2) * self._S0_nd
        self._KBMB_scale_nd = (self._L_nd ** 3) * self._S0_nd / self._T0_nd

        if verbose:
            print(
                "[nondim] reference scales:\n"
                f"  L  = {self._L_nd:.4e} m\n"
                f"  n0 = {self._n0_nd:.4e} m^-3\n"
                f"  T0 = {self._T0_nd:.4e} J  ({(T_e0_eV + T_i0_eV):.3f} eV)\n"
                f"  S0 = {self._S0_nd:.4e} m^3/s\n"
                f"  tau    = {self._tau_nd:.4e} s\n"
                f"  [V]_0  = {self._V0_nd:.4e} m/s\n"
                f"  [D]_0  = {self._D0_nd:.4e} m^2/s"
            )

    def _to_hat_x(self, x_si):
        """Map an SI x array (m) onto hat_x = x / L."""
        return np.asarray(x_si) / self._L_nd

    def _from_hat_x(self, hat_x):
        """Map hat_x back to SI x = L * hat_x."""
        return np.asarray(hat_x) * self._L_nd

    def calc_pressure_quantities_nondim(self, hat_n_e, gate_mode,
                                        hat_x_dofs):
        """KBM diffusivity from the pedestal-averaged Connor-Hastie alpha (Saarelma et al. 2023 Eqs. 24-25).

        The whole grid is gated on alpha_bar > alpha_crit, with
        D_KBM = (alpha_bar - alpha_crit) C_KBM c_s rho_s^2 / a. 'average'
        averages alpha over the whole grid; 'steep_grad' over
        [psin* - (1 - psin*), 1], psin* the steepest pressure gradient in
        0.85 <= psin <= 1. The ion pressure is diluted by ``self.impurity_dilution``.

        Parameters
        ----------
        hat_n_e : array
            n_e / n0 on ``hat_x_dofs``.
        gate_mode : {'average', 'steep_grad'}
            Averaging window of alpha.
        hat_x_dofs : array
            x / L grid; need not be sorted.

        Sets
        ----
        _hat_D_KBM, D_KBM_si (m^2/s), _hat_A_KBM, _hat_B_KBM (diagnostics),
        alpha_bar_ped, alpha_frac_above, alpha_local_ped, kbm_gate_on,
        psin_star ('steep_grad'), T_e_xdofs, G_KBM, alpha_nodp, pres, all in
        the order of ``hat_x_dofs``.
        """
        hat_x_dofs = np.asarray(hat_x_dofs, dtype=float)
        sort_idx = np.argsort(hat_x_dofs)
        unsort_idx = np.argsort(sort_idx)
        hat_x = hat_x_dofs[sort_idx]
        hat_n_e_sorted = np.asarray(hat_n_e)[sort_idx]

        x_si = self._from_hat_x(hat_x) # m
        n_e_sorted = hat_n_e_sorted * self._n0_nd # m^-3
        T_e_eV = np.interp(x_si, self.x_init, self.T_e_pres) # eV
        T_i_eV = np.interp(x_si, self.x_init, self.T_i_pres) # eV
        self.T_e_xdofs = T_e_eV
        G_KBM_grid = self.C_KBM * (self.c_s * self.rho_s ** 2) / self.a
        G_KBM = np.interp(x_si, self.x_init, G_KBM_grid) # m^2/s
        alpha_nodp = np.interp(x_si, self.x_init, self._alpha_nodp_xinit)

        # Neutral pressure neglected
        fd = dilution_factor(self.impurity_dilution, self.Z_eff, self.Z_i)
        _pres = n_e_sorted * (T_e_eV + fd*T_i_eV) * _EV2J
        dpdx = np.gradient(_pres, x_si) # Pa/m
        _alpha = alpha_nodp * dpdx # dimensionless

        gate_mode = str(gate_mode).lower()
        if gate_mode not in ("average", "steep_grad"):
            raise ValueError(
                f"gate_mode must be 'average' or 'steep_grad', "
                f"got {gate_mode!r}."
            )

        if gate_mode == "steep_grad":
            # Average alpha over [psin* - (1 - psin*), 1], where psin* is the
            # steepest pressure gradient in the pedestal (0.85 <= psin <= 1).
            psin = np.interp(x_si, self.x_init, self.psi_N_pres)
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
                warnings.warn(
                    f"gate_mode='steep_grad': the grid starts at psin = "
                    f"{psin_min:.4f} > 0.85, so the steepest-gradient search "
                    f"only covers [{psin_min:.4f}, 1.0] (psin* = "
                    f"{psin_star:.4f})."
                )
            if psin_lo < psin_min - 1e-10:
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
        self.alpha_bar_ped = alpha_bar
        self.alpha_frac_above = float(np.mean(_alpha > self.alpha_crit))
        self.alpha_local_ped = _alpha[unsort_idx]

        # Saarelma et al. 2023 Eqs. 24-25: whole-grid gate on alpha_bar,
        # diffusivity locked to (alpha_bar - alpha_crit).  'steep_grad'
        # differs only in the window alpha_bar averages over.
        gate = alpha_bar > self.alpha_crit
        self.kbm_gate_on = bool(gate)
        D_KBM_si = np.where(gate, (alpha_bar - self.alpha_crit) * G_KBM, 0.0)
        # A/B kept as diagnostics only (the Picard loop freezes D_KBM).
        A_KBM_si = np.where(gate, -G_KBM * self.alpha_crit, 0.0)
        B_KBM_si = np.where(gate, G_KBM * alpha_nodp, 0.0)

        # Rescale to non-dimensional units:
        #   hat_A = A / [D]_0
        #   hat_B = B * T0 / (L^3 * S0) = B / KBMB_scale
        #   hat_D_KBM = D_KBM / [D]_0
        hat_A_KBM_sorted = A_KBM_si / self._D0_nd
        hat_B_KBM_sorted = B_KBM_si / self._KBMB_scale_nd
        hat_D_KBM_sorted = D_KBM_si / self._D0_nd
        self.D_KBM_si = D_KBM_si[unsort_idx]

        self._hat_A_KBM = hat_A_KBM_sorted[unsort_idx]
        self._hat_B_KBM = hat_B_KBM_sorted[unsort_idx]
        self._hat_D_KBM = hat_D_KBM_sorted[unsort_idx]

        self.G_KBM = G_KBM[unsort_idx]
        self.alpha_nodp = alpha_nodp[unsort_idx]
        self.pres = _pres[unsort_idx]

    def _scipy_coefficients_nondim(self):
        """Non-dimensional coefficients as linear interpolants of hat_x.

        Returns
        -------
        dict
            Callables 'g', 'Si', 'Scx', 'Vcx', 'fFC', 'fCX', 'D_NEO', 'C_ETG'
            of hat_x, and the scalar 'VFC'.
        """
        def _mk(arr, scale=1.0):
            f = interp1d(self.x_init, np.asarray(arr, dtype=float) * scale,
                         kind='linear', bounds_error=False,
                         fill_value='extrapolate')
            return lambda hat_x: f(self._from_hat_x(hat_x))

        return {
            'g':      _mk(self.gradr2_fsa),
            'Si':     _mk(self.S_i_pres,  1.0 / self._S0_nd),
            'Scx':    _mk(self.S_cx_pres, 1.0 / self._S0_nd),
            'Vcx':    _mk(np.abs(self.V_cx_pres), 1.0 / self._V0_nd),
            'fFC':    _mk(self.fFC),
            'fCX':    _mk(self.fCX),
            'D_NEO':  _mk(self.D_NEO,  1.0 / self._D0_nd),
            'C_ETG':  _mk(self.C_ETG,  1.0 / self._ETG_scale_nd),
            'VFC':    abs(self.V_FC) / self._V0_nd,
        }

    def solve_coupled(self,
                      x_res=40,
                      free_params=None,
                      ne_grad_bc_loc="inner",
                      ne_inner=None,
                      dne_method="input profiles",
                      dne_dx_bc=None,
                      tau_par=None,
                      initial_guess="tanh",
                      tanh_center=None,
                      x_pwg=None,
                      nFC_ic="solve",
                      nCX_ic="solve",
                      picard_gate_mode="average",
                      picard_max_it=50,
                      picard_rtol=1e-8,
                      picard_relax=1.0,
                      bvp_tol=1e-6,
                      bvp_max_nodes=50000,
                      ivp_method="Radau",
                      ivp_rtol=1e-10,
                      ivp_atol=1e-10,
                      reuse_setup=True,
                      ne_floor=1e-8,
                      verbose=None):
        """Solve the coupled (n_e, n_FC, n_CX) model in non-dimensional form.

        The unknowns are Y = [N, Phi, U, W]: N = n_e/n0, the flux
        Phi = f dN/dx with conductance f = g (D_NEO + D_KBM) + g C_ETG / N,
        U = f_FC g n_FC/n0 and W = V_CX f_CX g n_CX/n0. D_KBM is frozen per
        Picard iteration and refreshed from the new n_e until the relative
        n_e change is below ``picard_rtol`` and the KBM gate is unchanged.

        Parameters
        ----------
        x_res : int
            Number of grid points on [x_inner, 0].
        free_params : dict or None
            Passed to apply_free_params (needs ncx_x0_ratio too).
        ne_grad_bc_loc : {"inner", "outer"}
            "inner" is a BVP (solve_bvp: ``bvp_tol``, ``bvp_max_nodes``);
            "outer" puts all conditions at the separatrix and integrates
            inward (solve_ivp: ``ivp_method``, ``ivp_rtol``, ``ivp_atol``).
        ne_inner, dne_method, dne_dx_bc, tau_par
            n_e boundary inputs, see bc_ig_helpers.resolve_ne_bcs.
        initial_guess, tanh_center, x_pwg
            n_e initial guess, see bc_ig_helpers.build_ne_initial_guess.
        nFC_ic, nCX_ic : str
            Neutral initial guesses, see bc_ig_helpers.build_neutral_initial_guess.
        picard_gate_mode : {'average', 'steep_grad'}
            KBM gate window, see calc_pressure_quantities_nondim.
        picard_max_it, picard_rtol : int, float
            Picard iteration limit and tolerance.
        picard_relax : float or list
            Relaxation of D_KBM, see bc_ig_helpers.check_picard_relax.
        reuse_setup : bool
            False rebuilds the coefficient grids.
        ne_floor : float
            Floor on N where it appears in a denominator.
        verbose : bool or None
            None uses ``self.verbose``.

        Returns
        -------
        dict
            The common result dict (see _build_result_dict), in SI.

        Raises
        ------
        RuntimeError
            If a solve fails or the Picard loop does not converge.
        """
        # Grids, form factors and C_ETG are always rebuilt
        self._grid_cache = {}

        v = self.verbose if verbose is None else bool(verbose)
        force_setup = not reuse_setup

        ne_grad_bc_loc = bcig.check_ne_bc_loc(ne_grad_bc_loc)
        self.ne_grad_bc_loc = ne_grad_bc_loc
        picard_gate_mode = str(picard_gate_mode).lower()
        if picard_gate_mode not in ("average", "steep_grad"):
            raise ValueError(
                "picard_gate_mode must be 'average' or 'steep_grad' "
                f"(got {picard_gate_mode!r})."
            )
        relax_at, picard_relax = bcig.check_picard_relax(picard_relax)

        # Free parameters first: construct_C_ETG uses De_chie_etg
        self.apply_free_params(free_params, model="coupled")
        self._ensure_coefficient_grids(x_res, force=force_setup)
        self.construct_C_ETG()

        self.x_inner = np.interp(self.psi_N_inner_boundary, self.psi_N_pres, self.x_init)

        # Only the condition belonging to ne_grad_bc_loc and ne_x0 are looked up.
        nebcs = bcig.resolve_ne_bcs(
            self, ne_grad_bc_loc,
            dne_method=dne_method,
            dne_dx_bc=dne_dx_bc,
            ne_inner=ne_inner,
            tau_par=tau_par,
        )
        self.ne_bcs = nebcs

        self._set_nondim_scales(verbose=v)
        L, n0 = self._L_nd, self._n0_nd

        # Non-dim separatrix values
        hat_ne_x0     = nebcs.ne_outer / n0
        hat_nFC_x0    = self.nFC_x0 / n0
        hat_nCX_x0    = self.nCX_x0 / n0

        # Grid hat_x in [-1, 0]
        hat_x = np.linspace(-1.0, 0.0, int(x_res))
        x_si = self._from_hat_x(hat_x)
        c = self._scipy_coefficients_nondim()
        VFC = c['VFC']
        ne_floor = float(ne_floor)

        # ---- Initial guess
        ne_init = bcig.build_ne_initial_guess(
            self, x_si, initial_guess, nebcs,
            tanh_center=tanh_center,
            x_pwg=x_pwg,
        )
        self.ne_init = ne_init
        N_g = np.clip(ne_init / n0, ne_floor, None)

        # D_KBM from the initial guess
        self.calc_pressure_quantities_nondim(N_g, gate_mode=picard_gate_mode,
                                             hat_x_dofs=hat_x)
        hat_D_KBM = self._hat_D_KBM.copy()

        # "Saarelma2023" Neumann value; refreshed each Picard iteration
        bcig.resolve_saarelma2023_neumann(self, nebcs, x_si, self.D_KBM_si)
        hat_dne_dx_bc = L * nebcs.dne_dx / n0

        if v:
            print(nebcs.describe(prefix="[nondim scipy] "))
            print(f"[nondim scipy] hat_nFC(0)       = {hat_nFC_x0:.3e}")
            print(f"[nondim scipy] hat_nCX(0)       = {hat_nCX_x0:.3e}")

        def conductance(hat_x_q, N_q, D_KBM_q):
            """Non-dim conductance hat_f = g (D_NEO + D_KBM) + g C_ETG / N."""
            g_q = c['g'](hat_x_q)
            return g_q * (c['D_NEO'](hat_x_q) + D_KBM_q) + g_q * c['C_ETG'](hat_x_q) / N_q

        # Neutral guesses, converted to U and W
        nFC_init, nCX_init = bcig.build_neutral_initial_guess(
            self, x_si, ne_init, nFC_ic=nFC_ic, nCX_ic=nCX_ic,
        )
        self.nFC_init = nFC_init
        self.nCX_init = nCX_init

        g_q, fFC_q, fCX_q = c['g'](hat_x), c['fFC'](hat_x), c['fCX'](hat_x)
        Vcx_q = c['Vcx'](hat_x)
        U_g = (nFC_init / n0) * fFC_q * g_q
        W_g = (nCX_init / n0) * Vcx_q * fCX_q * g_q
        Phi_g = conductance(hat_x, N_g, hat_D_KBM) * np.gradient(N_g, hat_x)
        Y_guess = np.vstack([N_g, Phi_g, U_g, W_g])

        # ---- ODE and boundary conditions (D_KBM_x is rebuilt each Picard iteration)
        D_KBM_x = interp1d(hat_x, hat_D_KBM, kind='linear',
                           bounds_error=False, fill_value='extrapolate')

        def ode(xq, Y):
            N, Phi, U, W = Y
            N_s = np.clip(N, ne_floor, None)
            g_q = c['g'](xq)
            fFC_q, fCX_q, Vcx_q = c['fFC'](xq), c['fCX'](xq), c['Vcx'](xq)
            Si_q, Scx_q = c['Si'](xq), c['Scx'](xq)
            f_q = g_q * (c['D_NEO'](xq) + D_KBM_x(xq)) + g_q * c['C_ETG'](xq) / N_s
            nFC = U / (fFC_q * g_q)
            nCX = W / (Vcx_q * fCX_q * g_q)
            return np.vstack([
                Phi / f_q,
                -N * Si_q * (nFC + nCX),
                N * (Si_q + Scx_q) * nFC / VFC,
                N * (Si_q * nCX - 0.5 * Scx_q * nFC),
            ])

        # Separatrix values of U and W
        g0, fFC0, fCX0, Vcx0 = (float(c['g'](0.0)), float(c['fFC'](0.0)),
                                float(c['fCX'](0.0)), float(c['Vcx'](0.0)))
        U_x0 = hat_nFC_x0 * fFC0 * g0
        W_x0 = hat_nCX_x0 * Vcx0 * fCX0 * g0

        def bc(Ya, Yb):
            # "inner" pathway: Ya at hat_x = -1, Yb at the separatrix
            fin = conductance(-1.0, max(Ya[0], ne_floor), float(D_KBM_x(-1.0)))
            return np.array([
                Yb[0] - hat_ne_x0,              # n_e(0)   = ne_x0
                Yb[2] - U_x0,                   # n_FC(0)  = nFC_x0
                Yb[3] - W_x0,                   # n_CX(0)  = nCX_x0
                Ya[1] - fin * hat_dne_dx_bc,    # Neumann at the inner end
            ])

        def _solve(Y_start):
            """One solve: solve_bvp ("inner") or, for "outer", an IVP from the
            separatrix with Phi(0) = hat_f(0) hat_dne_dx_bc."""
            if ne_grad_bc_loc == "inner":
                return solve_bvp(ode, bc, hat_x, Y_start,
                                 tol=bvp_tol, max_nodes=int(bvp_max_nodes),
                                 verbose=0)
            f0 = conductance(0.0, max(hat_ne_x0, ne_floor), float(D_KBM_x(0.0)))
            Y0 = [hat_ne_x0, f0 * hat_dne_dx_bc, U_x0, W_x0]
            return bcig.integrate_from_separatrix(
                ode, Y0, hat_x, method=ivp_method,
                rtol=ivp_rtol, atol=ivp_atol,
            )

        # ---- Picard loop on D_KBM
        picard_history = []
        picard_converged = False
        n_picard = 0
        prev_gate = bool(self.kbm_gate_on)
        x_prev, Y_prev = hat_x, Y_guess
        sol = None

        for it in range(1, int(picard_max_it) + 1):
            n_picard = it
            D_KBM_x = interp1d(hat_x, hat_D_KBM, kind='linear',
                               bounds_error=False, fill_value='extrapolate')

            # Refresh a "Saarelma2023" Neumann value with this solve's D_KBM
            bcig.resolve_saarelma2023_neumann(self, nebcs, x_si,
                                              hat_D_KBM * self._D0_nd)
            hat_dne_dx_bc = L * nebcs.dne_dx / n0

            # Warm start (used by solve_bvp only; the IVP needs no guess).
            Y_start = np.vstack([np.interp(hat_x, x_prev, Y_prev[k])
                                 for k in range(4)])
            sol = _solve(Y_start)
            if not sol.success:
                raise RuntimeError(
                    f"[nondim scipy] Picard iteration {it} "
                    f"{'BVP' if ne_grad_bc_loc == 'inner' else 'IVP'} "
                    f"failed: {sol.message}"
                )

            N_new = np.interp(hat_x, sol.x, sol.y[0])
            dn_rel = (np.max(np.abs(N_new - np.interp(hat_x, x_prev, Y_prev[0])))
                      / max(np.max(np.abs(N_new)), 1e-300))
            x_prev, Y_prev = sol.x, sol.y

            # New D_KBM from the new profile, relaxed
            self.calc_pressure_quantities_nondim(
                np.clip(N_new, ne_floor, None), gate_mode=picard_gate_mode,
                hat_x_dofs=hat_x,
            )
            gate_now = bool(self.kbm_gate_on)
            relax = relax_at(it)
            hat_D_KBM = (relax * self._hat_D_KBM
                         + (1.0 - relax) * hat_D_KBM)

            picard_history.append({
                "iteration":        it,
                "alpha_bar":        float(self.alpha_bar_ped),
                "alpha_frac_above": float(self.alpha_frac_above),
                "kbm_gate_on":      gate_now,
                "dne_rel":          float(dn_rel),
                "picard_relax":     float(relax),
                "D_sol":            nebcs.D_sol,
                "dne_dx_bc":        float(nebcs.dne_dx),
            })
            if v:
                d_sol_str = ("" if nebcs.D_sol is None
                             else f", D_SOL = {nebcs.D_sol:.4e}")
                print(f"[nondim scipy] picard it {it:3d}: "
                      f"|dne|_rel = {dn_rel:.3e}, "
                      f"alpha_bar = {self.alpha_bar_ped:.4f}, "
                      f"KBM {'ON' if gate_now else 'OFF'}{d_sol_str}")
            if dn_rel < float(picard_rtol) and gate_now == prev_gate:
                picard_converged = True
                break
            prev_gate = gate_now

        self.picard_info = {
            "converged":  picard_converged,
            "iterations": n_picard,
            "gate_mode":  picard_gate_mode,
            "history":    picard_history,
        }
        self.kbm_info = {
            "treatment":  "picard",
            "alpha_crit": float(self.alpha_crit),
            "picard_gate_mode": picard_gate_mode,
            "picard_converged": picard_converged,
            "picard_iterations": n_picard,
            "picard_relax": picard_relax,
        }
        if not picard_converged:
            raise RuntimeError(
                f"[nondim scipy] Picard loop did not converge in "
                f"{picard_max_it} iterations "
                f"(last |dne|_rel = {picard_history[-1]['dne_rel']:.3e}); "
                "consider increasing picard_max_it or setting "
                "picard_relax < 1."
            )

        # ---- Store the solution (SI and non-dim)
        hat_x_sol = sol.x
        N_sol, Phi_sol, U_sol, W_sol = sol.y
        g_s, fFC_s, fCX_s = (c['g'](hat_x_sol), c['fFC'](hat_x_sol),
                             c['fCX'](hat_x_sol))
        Vcx_s = c['Vcx'](hat_x_sol)
        nFC_sol = U_sol / (fFC_s * g_s)
        nCX_sol = W_sol / (Vcx_s * fCX_s * g_s)
        f_sol = conductance(hat_x_sol, np.clip(N_sol, ne_floor, None),
                            D_KBM_x(hat_x_sol))

        self.hat_x_sol   = hat_x_sol
        self.hat_ne_sol  = N_sol
        self.hat_nFC_sol = nFC_sol
        self.hat_nCX_sol = nCX_sol

        self.x_sol   = hat_x_sol * L
        self.ne_sol  = N_sol   * n0
        self.nFC_sol = nFC_sol * n0
        self.nCX_sol = nCX_sol * n0
        self.dne_dx_sol = (Phi_sol / f_sol) * (n0 / L)     # SI m^-4
        self.sol = sol

        if v:
            print(
                f"[nondim scipy] solved on {hat_x_sol.size} collocation nodes.\n"
                f"  n_e  in [{self.ne_sol.min():.3e}, {self.ne_sol.max():.3e}] m^-3\n"
                f"  n_FC in [{self.nFC_sol.min():.3e}, {self.nFC_sol.max():.3e}] m^-3\n"
                f"  n_CX in [{self.nCX_sol.min():.3e}, {self.nCX_sol.max():.3e}] m^-3"
            )

        return self._build_result_dict('coupled')