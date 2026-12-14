import inspect
import numpy as np
from scipy.interpolate import RectBivariateSpline, interp1d
from scipy.integrate import simpson, cumulative_trapezoid
from scipy import constants
import matplotlib.pyplot as plt
from escape.adas.adas_ionisation import scd_adas
from escape.adas.adas_cx import scx_adas
from escape.radas.radas_rates import scd_radas, scx_radas
from escape.ESCAPE.ESCAPE_state import ESCAPE_state


class SaarelmaConnorBase:
    """Setup, helpers and solver dispatch of the Saarelma-Connor pedestal
    model (S. Saarelma et al 2024 Nucl. Fusion 64 076025), mixed into the
    ESCAPE state. Uses the COCOS 7 convention (as TokaMaker).
    """
    def init_saarelmaconnor(
        self,
        params,
    ):
        """Prepare the Saarelma-Connor coefficients from the current state profiles.

        Computes thermal and neutral speeds, atomic rates, c_s, rho_s, D_NEO
        and the ETG factor D_ETG_x, interpolates the profiles onto psi_N_pres,
        and builds the solver grids (setup_solver_grids).

        Parameters
        ----------
        params : dict
            ``psi_N_inner_boundary`` (fixed inner boundary, or None to place it
            from ``nFC_threshold`` / ``nCX_threshold``, both then required),
            ``initial_guess`` (n_e guess, see build_ne_initial_guess) and
            ``x_method`` ('adas' or 'radas' rates).

        Sets
        ----
        initial_guess, psi_N_inner_boundary, nFC_threshold, nCX_threshold,
        V_th_i and V_cx (on psi_Ti_eval), V_th_e (on psi_Te_eval) and V_FC
        (m/s); S_i, S_cx (on psi_Te_eval);
        c_s (m/s) and rho_s (m) on psi_N_pres; T_e_pres, T_i_pres (eV),
        n_e_pres, n_i_pres (m^-3); D_ETG_x; D_NEO (m^2/s); and the
        setup_solver_grids attributes.
        """

        psi_N_inner_boundary = params['psi_N_inner_boundary']
        nFC_threshold = params['nFC_threshold']
        nCX_threshold = params['nCX_threshold']
        initial_guess = params['initial_guess']
        x_method = params['x_method']

        self.initial_guess = initial_guess

        # Inner boundary
        if psi_N_inner_boundary is not None:
            self.psi_N_inner_boundary = float(psi_N_inner_boundary)
            self.nFC_threshold = None
            self.nCX_threshold = None
        else:
            if nFC_threshold is not None:
                self.nFC_threshold = nFC_threshold
            else: 
                raise NotImplementedError("nFC_threshold must be specified")
            if nCX_threshold is not None:
                self.nCX_threshold = nCX_threshold
            else:
                raise NotImplementedError("nCX_threshold must be specified")

        # Speeds (m/s), currently not on pres grid
        self.V_th_i = np.sqrt(2*self.k_B*self.T_i_K/(self.M_i*self.M_eff))
        self.V_th_e = np.sqrt(2*self.k_B*self.T_e_K/self.M_e)
        self.V_FC = np.sqrt(8*self.E_FC/((np.pi**2) * self.M_i*self.M_eff))
        self.V_cx = np.sqrt(2*self.k_B*self.T_i_K/(np.pi * self.M_i*self.M_eff))

        self.cross_section_rates(species=self.species,x_method=x_method)

        # c_s = (e T_e / m_i)^1/2 (W. Guttenfelder et al 2021 Nucl. Fusion 61
        # 056005); rho_s without the sqrt(2) velocity prefactor, to match
        # Saarelma et al. 2023, flux-surface averaged and NaNs interpolated over
        self.c_s = (self.e_i * self.T_e * 1e3 / (self.M_i * self.M_eff)) ** 0.5
        V_th_i_rz = self.psi_rz_expand(self.V_th_i, psi_N_A='T_i')
        self.rho_s = V_th_i_rz*self.M_i*self.M_eff / (self.e_i * self.B) # m, known on each RZ grid point
        self.rho_s = self.rho_s * (1/np.sqrt(2)) # remove velocity prefactor to match Saarelma et al. 2023 implementation
        self.rho_s = self.fsa(self.rho_s,flux_surfaces='T_e') # m, known on each flux surface, outputs nan for psi_N < 0.01 or psi_N > 0.99
        valid = ~np.isnan(self.rho_s)
        self.rho_s = interp1d(self.psi_Te_eval[valid], self.rho_s[valid], kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_Te_eval) # removes nan values from rho_s

        # Onto the psi_N_pres grid
        T_e_pres = interp1d(self.psi_Te_eval, self.T_e, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.T_e_pres = T_e_pres * (1e3) # eV, on psi_N_pres grid
        self.T_i_pres = interp1d(self.psi_Ti_eval, self.T_i, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres) * (1e3)  # eV
        self.n_e_pres = interp1d(self.psi_ne_eval, self.n_e, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.n_i_pres = interp1d(self.psi_ni_eval, self.n_i, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.c_s = interp1d(self.psi_Te_eval, self.c_s, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.rho_s = interp1d(self.psi_Te_eval, self.rho_s, kind='linear',bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)

        grad_Te = np.gradient(self.T_e_pres * (1.60218e-19), self.r_psi) # gradient in J/m, T_e_pres is in eV
        self.D_ETG_x = self.P_tot_e / (self.S_plasma * abs(grad_Te)) # evaluated at each psi_N_pres, not including free parameter De_chie_etg and n_e
        self.D_NEO = 0.05 * (self.c_s * self.rho_s**2) / self.a

        self.setup_solver_grids()


    def calc_pressure_quantities_sc(self,n_e,x):
        """Local KBM diffusivity on psi_N_pres from the local Connor-Hastie alpha.

        Parameters
        ----------
        n_e : array
            Electron density (m^-3) on ``x``.
        x : array
            Abscissa of ``n_e``; it is evaluated at the psi_N_pres values.

        Sets
        ----
        _D_KBM : ndarray
            C_KBM (alpha - alpha_crit) c_s rho_s^2 / a where alpha > alpha_crit,
            else 0 (m^2/s).
        """
        n_e = interp1d(x, n_e, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        _pres = n_e * self.T_e_pres * 1.60218e-19 # Pa
        _alpha = (
            -(2 * np.gradient(self.V_plasma, self.psi_pres) / ((2 * np.pi) ** 2))
            * self.mu0
            * np.gradient(_pres, self.psi_pres)
            * np.sqrt(self.V_plasma / (2 * self.Rmajor * np.pi ** 2))
        )
        self._D_KBM = np.where(
            _alpha > self.alpha_crit,
            self.C_KBM*(_alpha-self.alpha_crit)*(self.c_s*self.rho_s**2)/self.a,
            0)

    def update_free_params(self, alpha_crit=None, C_KBM=None, De_chie_etg=None, nFC_x0=None,
                           nFC_threshold=None, nCX_threshold=None,
                           psi_N_inner_boundary=None,
                           ncx_x0_ratio=None,
                           ne_inner=None, dne_dx_inner=None, ne_x0=None,
                           clear_solution=False):
        """Update the free parameters and related settings; None keeps a value.

        Also clears the solver-grid cache.

        Parameters
        ----------
        alpha_crit : float
            Critical Connor-Hastie alpha of the KBM gate.
        C_KBM : float
            KBM diffusivity coefficient.
        De_chie_etg : float
            ETG D_e / chi_e ratio.
        nFC_x0 : float
            Separatrix Franck-Condon neutral density (m^-3).
        nFC_threshold, nCX_threshold : float or None
            Neutral thresholds for find_inner_boundary.
        psi_N_inner_boundary : float or None
            Fixed inner boundary; if given, both thresholds are set to None.
        ncx_x0_ratio : float or None
            nCX_x0 / nFC_x0 (coupled model); sets nCX_x0.
        ne_inner : float or None
            n_e at the inner boundary (m^-3).
        dne_dx_inner : float or None
            dn_e/dx at the inner boundary (m^-4).
        ne_x0 : float or None
            Separatrix n_e (m^-3).
        clear_solution : bool
            If True, delete the solution attributes of a previous solve.
        """

        if alpha_crit is not None:
            self.alpha_crit = alpha_crit
        if C_KBM is not None: 
            self.C_KBM = C_KBM
        if De_chie_etg is not None:
            self.De_chie_etg = De_chie_etg
        if nFC_x0 is not None:
            self.nFC_x0 = nFC_x0
        if ncx_x0_ratio is not None:
            self.ncx_x0_ratio = ncx_x0_ratio
            self.nCX_x0 = self.ncx_x0_ratio * self.nFC_x0

        if psi_N_inner_boundary is not None:
            self.psi_N_inner_boundary = float(psi_N_inner_boundary)
            self.nFC_threshold = None
            self.nCX_threshold = None
        else:
            if nFC_threshold is not None:
                self.nFC_threshold = nFC_threshold
            if nCX_threshold is not None:
                self.nCX_threshold = nCX_threshold

        if ne_inner is not None:
            self.ne_inner = ne_inner
        if dne_dx_inner is not None:
            self.dne_dx_inner = dne_dx_inner
        if ne_x0 is not None:
            self.ne_x0 = ne_x0

        if clear_solution:
            for _attr in ('sol', 'sol_first', 'x_sol', 'ne_sol', 'dne_dx_sol',
                          'exp_term_arr', 'nFC_sol', 'integral_from_0'):
                if hasattr(self, _attr):
                    delattr(self, _attr)

        self.invalidate_grid_cache()


    def check_free_params(self, model):
        """Raise ValueError if a free parameter of ``model`` is unset.

        Both models need alpha_crit, De_chie_etg, C_KBM and nFC_x0; the
        coupled model also needs ncx_x0_ratio.

        Parameters
        ----------
        model : {'uncoupled', 'coupled'}
            Which solver's free-parameter set to validate.
        """
        if model == 'coupled':
            FREE_PARAM_NAMES = ("alpha_crit", "De_chie_etg", "C_KBM", "nFC_x0", "ncx_x0_ratio")
        elif model == "uncoupled":
            FREE_PARAM_NAMES = ("alpha_crit", "De_chie_etg", "C_KBM", "nFC_x0")
        else:
            raise ValueError(
                f"Unknown model {model!r}; expected 'uncoupled' or 'coupled'."
            )

        missing = [n for n in FREE_PARAM_NAMES
                   if getattr(self, n, None) is None]
        if missing:
            raise ValueError(
                f"The Saarelma-Connor {model} model needs all "
                f"{len(FREE_PARAM_NAMES)} free parameters "
                f"({', '.join(FREE_PARAM_NAMES)}); "
                f"missing: {', '.join(missing)}.  Set them on the "
                "constructor, with update_free_params(), or pass them in "
                "free_params={...} to the solver."
            )

    def apply_free_params(self, free_params=None, model=None):
        """Apply ``free_params`` through update_free_params, then check_free_params.

        Parameters
        ----------
        free_params : dict or None
            Any keywords of update_free_params; omitted entries keep their
            value. None only validates.
        model : {'uncoupled', 'coupled'}
            Free-parameter set to validate.
        """
        if free_params is not None:
            fp = dict(free_params)
            self.update_free_params(
                fp.pop("alpha_crit", self.alpha_crit),
                fp.pop("C_KBM", self.C_KBM),
                fp.pop("De_chie_etg", self.De_chie_etg),
                fp.pop("nFC_x0", self.nFC_x0),
                **fp,
            )
        self.check_free_params(model)


    def inner_boundary_limits(self, outer_threshold=None, safety_margin=0.01,
                              x_res=100, psi_N_default=0.85):
        """Valid range of psi_N_inner_boundary for the current parameters.

        The outer limit is where find_inner_boundary places the boundary from
        the neutral thresholds (the state is restored afterwards). The inner
        limit is the first point, scanning inward from the separatrix, where
        dn_e/dx >= safety_margin * min(dn_e/dx).

        Parameters
        ----------
        outer_threshold : float or None
            Used for both nFC_threshold and nCX_threshold; None keeps them.
        safety_margin : float
            Fraction of the most negative dn_e/dx used as the inner cutoff.
        x_res : int
            Unused.
        psi_N_default : float
            Inner limit used when no point meets the cutoff.

        Returns
        -------
        psi_N_inner, psi_N_outer : float
            The limits, ordered so that psi_N_inner <= psi_N_outer.
        """
        if not hasattr(self, 'fFC'):
            self.form_factor(type='FC')
        if not hasattr(self, 'fCX'):
            self.form_factor(type='cx')
        if not hasattr(self, 'x_init') or not hasattr(self, 'S_i_pres'):
            self.setup_solver_grids()

        # ---- OUTER limit ----------------------------------------------------
        saved_thr_fc = self.nFC_threshold
        saved_thr_cx = self.nCX_threshold
        saved_psi    = self.psi_N_inner_boundary
        saved_x_in   = self.x_inner

        if outer_threshold is not None:
            self.nFC_threshold = float(outer_threshold)
            self.nCX_threshold = float(outer_threshold)

        self.find_inner_boundary()
        psi_N_outer = float(self.psi_N_inner_boundary)

        # Restore
        self.nFC_threshold = saved_thr_fc
        self.nCX_threshold = saved_thr_cx
        self.psi_N_inner_boundary = saved_psi
        self.x_inner = saved_x_in

        # ---- INNER limit ----------------------------------------------------
        dne_dx = np.gradient(self.n_e_pres, self.x_init)
        slope_cut = float(safety_margin) * float(np.min(dne_dx))
        psi_N_inner = None
        for i in range(len(dne_dx)):
            j = len(dne_dx) - i - 1
            if dne_dx[j] >= slope_cut:
                psi_N_inner = float(self.psi_N_pres[j])
                break
        if psi_N_inner is None:
            if self.verbose:
                print(
                    "No valid inner boundary found, defaulting to psi_N=0.85 "
                    "for inner boundary"
                )
            psi_N_inner = psi_N_default

        if psi_N_inner > psi_N_outer:
            psi_N_inner, psi_N_outer = psi_N_outer, psi_N_inner

        return psi_N_inner, psi_N_outer

    def cross_section_rates(self,species='D',x_method='radas'):
        """Ionization and charge-exchange rate coefficients on psi_Te_eval.

        'adas' evaluates the bundled ADAS tables (D only) at the mean n_e;
        'radas' evaluates the RADAS ADF11 SCD/CCD tables at the local n_e,
        averaging the D and T rates for 'D-T'.

        Parameters
        ----------
        species : {'D', 'D-T'}
            Main-ion species.
        x_method : {'radas', 'adas'}
            Rate source.

        Sets
        ----
        S_i, S_cx : ndarray
            Ionization and CX rate coefficients (m^3/s) on psi_Te_eval.
        """

        if x_method == 'adas':
            if species == 'D':
                
                # charge-exchange cross-section
                '''sigma_cx_perE = np.array([3.81*10**(-18), 3.85*10**(-18), 3.44*10**(-18), 2.71*10**(-18), 1.74*10**(-18), 8.10*10**(-20), 9.56*10**(-22), 1.46*10**(-23)]) # m^2
                E = np.array([3.23*10**(-16), 9.68*10**(-16), 3.23*10**(-15), 6.45*10**(-15), 9.68*10**(-15), 3.23*10**(-14), 9.68*10**(-14), 2.26*10**(-13)]) # J
                sigma_cx_interp = interp1d(E, sigma_cx_perE, kind='linear',fill_value='extrapolate',bounds_error=False)
                self.sigma_cx = sigma_cx_interp(0.5 * (self.M_i*self.M_eff) * self.V_cx**2) # m^2, charge-exchange cross-section'''

                # CX rates: ADAS ADF11 https://open.adas.ac.uk/detail/adf11/ccd96/ccd96_d.dat
                n_e_at_Te = interp1d(self.psi_ne_eval, self.n_e, kind='linear',
                                    bounds_error=False, fill_value='extrapolate')(self.psi_Te_eval)
                n_e_input = np.mean(n_e_at_Te)
                T_e_eV = self.T_e * 1e3 # keV -> eV
                self.S_i = np.array([
                    # scd_adas(n_e_at_Te[i], T_e_eV[i]) for i in range(len(self.psi_Te_eval))
                    scd_adas(n_e_input, T_e_eV[i]) for i in range(len(self.psi_Te_eval))
                ]) # m^3/s, on psi_Te_eval
                self.S_cx = scx_adas(np.ones_like(T_e_eV) * n_e_input, T_e_eV)

            else:
                assert False, 'species not supported for x_method=adas (use D)'
        elif x_method == 'radas':
            # RADAS ADF11 SCD (effective ionisation) and CCD (CX cross-coupling),
            # evaluated at the local n_e and T_e
            n_e_at_Te = interp1d(self.psi_ne_eval, self.n_e, kind='linear',
                                bounds_error=False, fill_value='extrapolate')(self.psi_Te_eval)
            ne_arr = n_e_at_Te
            # n_e_input = float(np.mean(n_e_at_Te))
            # ne_arr = np.ones_like(T_e_eV) * n_e_input
            T_e_eV = self.T_e * 1e3  # keV -> eV

            if species == 'D':
                self.S_i = np.asarray(scd_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
                self.S_cx = np.asarray(scx_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
            elif species == 'D-T':
                S_i_D = np.asarray(scd_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
                S_i_T = np.asarray(scd_radas(ne_arr, T_e_eV, isotope='T'), dtype=float)
                S_cx_D = np.asarray(scx_radas(ne_arr, T_e_eV, isotope='D'), dtype=float)
                S_cx_T = np.asarray(scx_radas(ne_arr, T_e_eV, isotope='T'), dtype=float)
                self.S_i = 0.5 * (S_i_D + S_i_T)
                self.S_cx = 0.5 * (S_cx_D + S_cx_T)
            else:
                assert False, "species must be 'D' or 'D-T' for x_method=radas"
                            
        else:
            assert False, f"x_method must be 'radas' or 'adas', got {x_method!r}"


    def form_factor(self,x,type = 'ex'):
        """Poloidal-asymmetry form factor of the FC or CX neutrals, currently 1.

        Parameters
        ----------
        x : array
            Radial grid (m) on which to set the form factor.
        type : {'FC', 'cx'}
            Which form factor to set.

        Sets
        ----
        fFC or fCX : ndarray
            Ones, shaped like ``x``.
        """
        assert type != 'FC' or type != 'cx', 'form factor must be for FC or cx'

        if type == 'FC':
            self.fFC = np.ones_like(x)
        elif type == 'cx':
            self.fCX = np.ones_like(x)


    def setup_solver_grids(self):
        """Build the solver radial grid and the rate and speed profiles on it.

        Sets
        ----
        x_init, x_prev : ndarray
            Outboard-midplane radius minus its separatrix value (m, 0 at the
            separatrix, < 0 inside), one point per psi_N_pres surface.
        S_i_pres, S_cx_pres : ndarray
            Ionization and CX rate coefficients (m^3/s) on psi_N_pres.
        V_cx_pres : ndarray
            |V_cx|, the CX neutral speed (m/s), on psi_N_pres.
        x_inner : float
            x (m) of psi_N_inner_boundary.
        _alpha_nodp_xinit : ndarray
            Equilibrium factor of the Connor-Hastie alpha in its dp/dx form,
            alpha = _alpha_nodp_xinit * dp/dx, on x_init.
        """

        self.x_init = self.r_psi - self.r_psi[-1] # m
        self.x_prev = self.x_init.copy() # m

        # interpolate quantities on Te grid to psi_N_pres grid
        self.S_i_pres = interp1d(self.psi_Te_eval, self.S_i, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.S_cx_pres = interp1d(self.psi_Te_eval, self.S_cx, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)
        self.V_cx_pres = interp1d(self.psi_Te_eval, np.abs(self.V_cx), kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_pres)

        self.x_inner = interp1d(self.psi_N_pres, self.x_prev, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_inner_boundary)

        # Connor-Hastie alpha in dp/dx form: the chain rule absorbs dx/dpsi
        _dxdpsi_xinit = np.gradient(self.x_init, self.psi_pres)
        _dVdpsi_xinit = np.gradient(self.V_plasma, self.psi_pres)
        self._alpha_nodp_xinit = (
            -(2 * _dVdpsi_xinit / ((2 * np.pi) ** 2))
            * self.mu0
            * np.sqrt(self.V_plasma / (2 * self.Rmajor * np.pi ** 2))
            * _dxdpsi_xinit
        )

    def find_inner_boundary(self):
        """Place the inner boundary where the estimated neutral densities fall
        below the thresholds.

        From n_e_pres, n_FC is estimated by its attenuation integral
        (Saarelma et al. 2023 Eq. 11) and n_CX by the algebraic closure (Eq. 12), with the
        innermost dn_e/dx as dn_e/dx(x=-inf). The boundary goes at the point
        nearest the separatrix where every active threshold (n_FC / n_FC(0)
        < nFC_threshold, n_CX / max n_CX < nCX_threshold) holds. With no
        thresholds set, x_inner is set from psi_N_inner_boundary; if no point
        qualifies, a warning is issued and nothing changes.

        Sets
        ----
        psi_N_inner_boundary : float
            Inner boundary (psi_N).
        x_inner : float
            Inner boundary x (m).
        """
        if self.nFC_threshold is None and self.nCX_threshold is None:
            self.x_inner = interp1d(self.psi_N_pres, self.x_init, kind='linear', bounds_error=False, fill_value='extrapolate')(self.psi_N_inner_boundary)
            return

        ne   = self.n_e_pres
        Si   = self.S_i_pres
        Scx  = self.S_cx_pres
        Dped = self.D_NEO + self._D_KBM + (self.D_ETG_x / ne)
        gr2  = self.gradr2_fsa
        Vcx  = self.V_cx_pres
        Vfc  = abs(self.V_FC)
        fFC  = self.fFC
        fCX  = self.fCX
        x    = self.x_init

        # nFC(x) / nFC_x0 = exp(int_0^x ne (Si + Scx) / (fFC Vfc) dx'), integrated
        # from the separatrix inward
        order_desc = np.argsort(x)[::-1]
        x_desc     = x[order_desc]
        integrand  = (ne * (Si + Scx)) / (fFC * Vfc)
        cumint     = cumulative_trapezoid(integrand[order_desc], x_desc, initial=0.0)
        nFC_ratio_desc = np.exp(cumint)

        nFC_ratio = np.empty_like(nFC_ratio_desc)
        nFC_ratio[order_desc] = nFC_ratio_desc

        # nCX = -(gr2 Dped / (Vcx fCX)) (dne/dx - dne_dx_inner)
        #       - (Vfc fFC / (Vcx fCX)) ((Si + Scx/2) / (Si + Scx)) nFC
        dne_dx = np.gradient(ne, x)
        # Use the innermost gradient as the dne_dx_neginf proxy
        dne_dx_inner_est = dne_dx[np.argmin(x)]

        f_arr     = gr2 * Dped
        flux_term = -(f_arr / (Vcx * fCX)) * (dne_dx - dne_dx_inner_est)
        fc_term   = -(Vfc * fFC / (Vcx * fCX)) * ((Si + Scx / 2) / (Si + Scx)) * (self.nFC_x0 * nFC_ratio)
        nCX_est   = flux_term + fc_term
        nCX_est   = np.maximum(nCX_est, 0.0)

        nCX_peak  = np.max(nCX_est)
        nCX_ratio = nCX_est / nCX_peak if nCX_peak > 0 else np.zeros_like(nCX_est)

        # Outermost x where all active thresholds hold (ascending x)
        asc      = np.argsort(x)
        x_asc    = x[asc]
        psi_asc  = self.psi_N_pres[asc]

        mask = np.ones(len(x), dtype=bool)
        if self.nFC_threshold is not None:
            mask &= nFC_ratio[asc] < self.nFC_threshold
        if self.nCX_threshold is not None:
            mask &= nCX_ratio[asc] < self.nCX_threshold

        crossing = np.where(mask)[0]

        if len(crossing) == 0:
            import warnings
            warnings.warn(
                f"Neutral densities never fall below the requested thresholds "
                f"(nFC_threshold={self.nFC_threshold}, nCX_threshold={self.nCX_threshold}) "
                f"across the available domain.  Keeping the fixed inner boundary "
                f"at psi_N = {self.psi_N_inner_boundary:.3f}.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        idx       = crossing[-1]
        x_new     = float(x_asc[idx])
        psi_new   = float(psi_asc[idx])

        self.psi_N_inner_boundary = psi_new
        print(f"psi_N_inner_boundary: {self.psi_N_inner_boundary:.4f}")
        self.x_inner = x_new
        print(f"x_inner: {self.x_inner:.4f} m")

    def non_dimensionalize(self, x, y, L=None, n0=None):
        """Non-dimensionalize the BVP variables as xi = x / L and N = n_e / n0.

        Parameters
        ----------
        x : ndarray
            Physical radial grid (m).
        y : ndarray, shape (2, n_points)
            [ne, dne/dx] guess in physical units.
        L : float, optional
            Length scale (m).  Default ``|x_inner|``.
        n0 : float, optional
            Density scale (m^-3).  Default ``ne_x0``.

        Sets
        ----
        _L, _n0 : float
            The scales.
        xi : ndarray
            Normalized grid.
        N_guess : ndarray, shape (2, n_points)
            [N, dN/dxi].
        dNdxi_neginf : float
            Normalized dne_dx_neginf.
        """
        if L is None:
            L = abs(self.x_inner)
        if n0 is None:
            n0 = self.ne_x0
        self._L = L
        self._n0 = n0

        self.xi = x / L
        N = y[0] / n0
        dNdxi = y[1] * (L / n0)   # dne/dx = (n0/L)*dN/dxi  =>  dN/dxi = (L/n0)*dne/dx
        self.N_guess = np.vstack([N, dNdxi])

        self.dNdxi_neginf = self.dne_dx_neginf * (L / n0)
    
    def compute_post_solve_SC_neutrals(self):
        """FC and CX neutral densities from a solved n_e (Saarelma et al. 2023 Eqs. 11-12).

        Older variant of the uncoupled solver's _post_solve_neutrals_sc,
        which is what the result dictionary uses: this one assumes D_ETG_x is
        defined on x_prev and omits De_chie_etg.

        Returns
        -------
        nFC, nCX : ndarray
            Neutral densities (m^-3) on ``x_sol``.
        """
        x = self.x_sol
        dne_dx = self.dne_dx_sol

        ne_x = interp1d(self.x_sol, self.ne_sol, kind='linear', bounds_error=False, fill_value='extrapolate')

        D_ped = self.D_NEO + self._D_KBM + (self.D_ETG_x / ne_x(self.x_prev))

        Si = interp1d(self.x_init, self.S_i_pres, kind='linear',
                      bounds_error=False, fill_value='extrapolate')(x)
        Scx = interp1d(self.x_init, self.S_cx_pres, kind='linear',
                       bounds_error=False, fill_value='extrapolate')(x)
        gr2 = interp1d(self.x_init, self.gradr2_fsa, kind='linear',
                       bounds_error=False, fill_value='extrapolate')(x)
        Dped = interp1d(self.x_prev, D_ped, kind='linear',
                        bounds_error=False, fill_value='extrapolate')(x)
        Vcx = interp1d(self.x_init, self.V_cx_pres, kind='linear',
                       bounds_error=False, fill_value='extrapolate')(x)

        Vfc = abs(self.V_FC)
        fFC = self.fFC
        fCX = self.fCX

        integrand = self.ne_sol * (Si + Scx) / (fFC * Vfc)
        order_desc = np.argsort(x)[::-1]
        x_desc = x[order_desc]
        cumint = cumulative_trapezoid(integrand[order_desc], x_desc, initial=0.0)
        integral_from_0 = np.empty_like(cumint)
        integral_from_0[order_desc] = cumint
        nFC = self.nFC_x0 * np.exp(integral_from_0)

        flux_term = -(gr2 * Dped / (Vcx * fCX)) * (dne_dx - self.dne_dx_neginf)
        fc_term = -(Vfc * fFC / (Vcx * fCX)) * ((Si + Scx / 2) / (Si + Scx)) * nFC
        nCX = np.maximum(flux_term + fc_term, 0.0)
        return nFC, nCX
    
    def invalidate_grid_cache(self):
        """Clear the solver-grid cache so _ensure_coefficient_grids rebuilds it."""
        self._grid_cache = {}

    def _ensure_coefficient_grids(self, x_res, force=False):
        """Run setup_solver_grids and form_factor unless already done for this
        ``x_res`` (or if ``force``)."""
        key = int(x_res)
        if force or self._grid_cache.get("x_res") != key:
            self.setup_solver_grids()
            self.form_factor(type='FC',x=self.x_init)
            self.form_factor(type='cx',x=self.x_init)
            self._grid_cache["x_res"] = key

    def construct_C_ETG(self):
        """ETG coefficient on x_init, C_ETG = De_chie_etg P_tot_e / (S_plasma |dT_e/dx|),
        so that D_ETG = C_ETG / n_e.

        Sets
        ----
        C_ETG : ndarray
            (m^-1 s^-1).
        """
        DeltaT_e = np.gradient(self.T_e_pres * (1.60218e-19), self.x_init)
        self.C_ETG = self.De_chie_etg * self.P_tot_e / (self.S_plasma * abs(DeltaT_e))

    def fsa(self,A,flux_surfaces='T_e'):
        """Flux-surface average <A> = int R^2 A dtheta / int R^2 dtheta
        (S. Saarelma et al 2023 Nucl. Fusion 63 052002).

        Parameters
        ----------
        A : array
            Values on the (Z, R) grid; non-finite values are treated as 0.
        flux_surfaces : {'T_e', 'psi_N_pres'}
            Average on the psi_Te_eval or psi_N_pres surfaces.

        Returns
        -------
        ndarray
            <A> per surface; NaN for psi_N <= 0.01, >= 0.99, or where no
            closed contour around the axis exists.
        """

        R_axis = self.eq['raxis']
        Z_axis = self.eq['zaxis']

        if flux_surfaces == 'T_e':
            psi_N_vals = self.psi_Te_eval
        elif flux_surfaces == 'psi_N_pres':
            psi_N_vals = self.psi_N_pres
        else:
            assert False, 'valid flux_surfaces method must be provided'

        A_clean = np.where(np.isfinite(A), A, 0.0)
        A_spl = RectBivariateSpline(self.zgrid, self.rgrid, A_clean)
        fsa_A = np.full(len(psi_N_vals), np.nan)

        fig, ax = plt.subplots()
        for i, psi_val in enumerate(psi_N_vals):
            if psi_val <= 0.01 or psi_val >= 0.99:
                continue

            ax.cla()
            cs = ax.contour(self.rgrid, self.zgrid, self.psi_RZ_N,
                            levels=[psi_val])

            segs = cs.allsegs[0]
            # Closed contour around the axis = the real flux surface
            # (not open SOL/divertor legs or islands).
            seg = ESCAPE_state._select_core_contour(segs, R_axis, Z_axis)
            if seg is None:
                continue
            R_c, Z_c = seg[:, 0], seg[:, 1]

            # R_c_ax = (((R_c - R_axis)**2) + ((Z_c - Z_axis)**2))**0.5
            # theta_c = np.arcsin( (Z_c - Z_axis) / R_c_ax )
            theta_c = np.arctan2(Z_c - Z_axis, R_c - R_axis)
            theta_c, R_c, Z_c = ESCAPE_state._sort_dedup_close_theta(theta_c, R_c, Z_c)

            A_c = A_spl(Z_c, R_c, grid=False)

            den = simpson(R_c**2, theta_c)
            if abs(den) < 1e-30:
                continue
            fsa_A[i] = simpson(R_c**2 * A_c, theta_c) / den

        plt.close(fig)

        return fsa_A

    def psi_rz_expand(self,A,psi_N_A='T_e'):
        """Map a 1D flux-surface profile onto the 2D (Z, R) grid via psi_RZ_N.

        Parameters
        ----------
        A : array
            Profile on the psi_N grid named by ``psi_N_A``.
        psi_N_A : {'T_e', 'T_i'}
            ``A`` is on psi_Te_eval or psi_Ti_eval.

        Returns
        -------
        ndarray
            ``A`` on the (Z, R) grid; NaN outside the profile's psi_N range.
        """

        if psi_N_A == 'T_e':
            psi_N_A = self.psi_Te_eval
        elif psi_N_A == 'T_i':
            psi_N_A = self.psi_Ti_eval
        else:
            assert False, 'valid psi_N_A method must be provided'

        A_interp = interp1d(psi_N_A, A, kind='linear',
                            bounds_error=False, fill_value=np.nan)
        return A_interp(self.psi_RZ_N)

    # ------------------------------------------------------------------
    # Unified Saarelma-Connor solver interface
    # ------------------------------------------------------------------

    #: Model name -> the solver entry point it dispatches to.
    _MODEL_ENTRY_POINTS = {
        'coupled': 'solve_coupled',      # coupled n_e / n_FC / n_CX
        'uncoupled': 'solve_uncoupled',  # original single-equation n_e model
    }

    #: Attributes copied into result['diagnostics'] (None if a solver never sets one).
    _RESULT_DIAGNOSTIC_ATTRS = (
        'picard_info', 'kbm_info', 'grad_bc_info',
        'alpha_bar_ped', 'kbm_gate_on', 'dne_dx_inner_solved',
        'dne_dx_neginf',
        'hat_x_sol', 'hat_ne_sol', 'hat_nFC_sol', 'hat_nCX_sol',
        'E_sol',
    )

    @classmethod
    def _normalise_model(cls, model):
        """Map a user-supplied model name onto ``'uncoupled'`` or ``'coupled'``."""
        key = str(model).strip().lower()
        if key not in cls._MODEL_ENTRY_POINTS:
            raise ValueError(
                f"model must be 'uncoupled' or 'coupled'; got {model!r}."
            )
        return key

    def _accepted_solve_kwargs(self, model):
        """Keyword names that the solver of `model` accepts."""
        method = getattr(self, self._MODEL_ENTRY_POINTS[model])
        return {name for name, param in inspect.signature(method).parameters.items()
                if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                  inspect.Parameter.KEYWORD_ONLY)}

    def _filter_solve_kwargs(self, model, kwargs):
        """Keep only the kwargs the solver of ``model`` accepts.

        Lets one dict (e.g. ``sc_params``) drive either solver. The dropped
        names are printed on the first call on this instance only.

        Returns
        -------
        dict
            The kwargs the chosen solver will actually use.
        """
        accepted = self._accepted_solve_kwargs(model)
        unused = sorted(set(kwargs) - accepted)
        if not unused:
            return dict(kwargs)

        other = 'uncoupled' if model == 'coupled' else 'coupled'
        other_accepted = self._accepted_solve_kwargs(other)

        if not getattr(self, '_unused_solve_kwargs_reported', False):
            detail = []
            for name in unused:
                if name in other_accepted:
                    detail.append(f"{name} (only for model={other!r})")
                else:
                    detail.append(f"{name} (not a solver argument)")
            print(f"solve_scmodel(model={model!r}): "
                  f"not using {', '.join(detail)}")
            self._unused_solve_kwargs_reported = True

        return {k: v for k, v in kwargs.items() if k in accepted}

    def solve_scmodel(self, model, **kwargs):
        """Solve the pedestal with the chosen Saarelma-Connor model.

        Parameters
        ----------
        model : {'uncoupled', 'coupled'}
            'uncoupled' runs solve_uncoupled (n_e only, neutrals recovered
            afterwards); 'coupled' runs solve_coupled (n_e, n_FC, n_CX).
        **kwargs
            Solver keywords; those the solver does not accept are dropped
            (see _filter_solve_kwargs). ``free_params`` (alpha_crit, C_KBM,
            De_chie_etg, nFC_x0, and ncx_x0_ratio for 'coupled') is first
            applied with update_free_params.

        Returns
        -------
        dict
            See :meth:`_build_result_dict`.
        """
        model = self._normalise_model(model)
        kwargs = dict(kwargs)

        # Initialise the free parameters here rather than in the solver's
        # apply_free_params, whose getattr defaults need them already set.
        free_params = kwargs.pop('free_params', None)
        if free_params is not None:
            self.update_free_params(**free_params)

        kwargs = self._filter_solve_kwargs(model, kwargs)
        solver = getattr(self, self._MODEL_ENTRY_POINTS[model])
        return solver(**kwargs)

    def _build_result_dict(self, model):
        """Result dictionary returned by both solvers (same keys for both).

        Parameters
        ----------
        model : {'uncoupled', 'coupled'}
            Which model produced the solution currently on the instance.

        Returns
        -------
        dict
            ``model`` : str

            ``x`` : ndarray
                Radial grid (m), zero at the separatrix.
            ``ne``, ``dne_dx`` : ndarray
                Electron density (m^-3) and its gradient (m^-4) on ``x``.
            ``nFC``, ``nCX`` : ndarray
                FC and CX neutral densities (m^-3) on ``x``: unknowns of the
                coupled model, recovered from n_e by the uncoupled model.
            ``T_e_pres``, ``psi_N_pres`` : ndarray
                T_e (eV) the solve used, on psi_N_pres.
            ``diagnostics`` : dict
                The _RESULT_DIAGNOSTIC_ATTRS values (None if unset).
        """
        x = np.asarray(self.x_sol, dtype=float)
        ne = np.asarray(self.ne_sol, dtype=float)

        # Branch on `model`: attributes from an earlier solve of the other model may exist
        if model == 'coupled':
            nFC = np.asarray(self.nFC_sol, dtype=float)
            nCX = np.asarray(self.nCX_sol, dtype=float)
            dne_dx = np.gradient(ne, x)
        else:
            nFC, nCX = self._post_solve_neutrals_sc()
            nFC = np.asarray(nFC, dtype=float)
            nCX = np.asarray(nCX, dtype=float)
            dne_dx = np.asarray(self.dne_dx_sol, dtype=float)

        diagnostics = {name: getattr(self, name, None)
                       for name in self._RESULT_DIAGNOSTIC_ATTRS}

        self.result = {
            'model': model,
            'x': x,
            'ne': ne,
            'dne_dx': dne_dx,
            'nFC': nFC,
            'nCX': nCX,
            'T_e_pres': np.asarray(self.T_e_pres, dtype=float),
            'psi_N_pres': np.asarray(self.psi_N_pres, dtype=float),
            'diagnostics': diagnostics,
        }
        return self.result