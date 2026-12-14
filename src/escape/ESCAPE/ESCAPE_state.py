import numpy as np
from scipy import constants
from scipy.interpolate import RectBivariateSpline, interp1d
from scipy.integrate import simpson
import matplotlib.pyplot as plt
from matplotlib.path import Path as _MplPath

from escape.helpers.impurity_dilution import dilution_factor


class ESCAPE_state:
    """Equilibrium, kinetic profiles, constants and flags of an ESCAPE run.

    On construction the equilibrium geometry, flux-surface volumes/areas,
    |B| on the R-Z grid and <|grad r|> quantities are computed, and the input
    n_e profile is kept unchanged as ``n_e_input`` / ``psi_ne_input``.

    Parameters
    ----------
    Z_i : int
        Main-ion charge.
    Z_eff : float
        Effective charge.
    impurity_dilution : str or None
        'carbon' (C6+) or None (no impurities); sets the ion pressure
        n_i T_i -> fd n_e T_i with fd from helpers.impurity_dilution.dilution_factor.
    P_tot_e : float
        Heating power to the electrons (W); about half the total heating
        power (S. Saarelma et al 2023 Nucl. Fusion 63 052002).
    ne_x0 : float or None
        Separatrix n_e (m^-3); None takes the last point of the n_e profile.
    equil_params : dict
        Equilibrium dictionary from read_eqdsk (see set_equil_params).
    kprof_params : dict
        Kinetic profiles (see set_kprof_params).
    quasineutral_flag : bool
        True sets n_i = n_e when n_i is not given.
    T_rat_flag : bool
        True sets T_i = T_rat T_e when T_i is not given; False requires T_i.
    T_rat : float
        T_i / T_e, used when T_rat_flag is True.
    pol_norm : bool
        True if the poloidal flux is not divided by 2 pi; COCOS 7 is False.
    species : {'D', 'D-T'}
        Main-ion species (effective mass 2.0 or 2.5).
    regime_flag : str
        Plasma regime, e.g. 'PT H-mode'.
    verbose : bool
        Verbose output.
    """
    def __init__(
        self,
        Z_i = 1,
        Z_eff = 1,
        impurity_dilution = None,
        P_tot_e = None,
        ne_x0 = None,
        equil_params = None,
        kprof_params = None,
        quasineutral_flag = True,
        T_rat_flag = True,
        T_rat = 1,
        pol_norm = False,
        species = 'D',
        regime_flag = 'PT H-mode',
        verbose = False,
    ):

        # User-specified flags
        self.regime_flag = regime_flag
        self.T_rat_flag = T_rat_flag
        self.T_rat = T_rat
        self.verbose = verbose
        self.pol_norm = pol_norm
        self.species = species
        self.quasineutral_flag = quasineutral_flag

        # Constants (SI). E_FC: Franck-Condon neutral energy, 3 eV (Mahdavi et
        # al 2003 Phys. Plasmas 10 3984); M_i: hydrogen mass
        self.E_FC = 3 * 1.60218e-19
        self.mu0 = 4 * np.pi * 10**-7
        self.P_tot_e = P_tot_e
        self.M_e = 9.109e-31 # kg, mass of electron
        self.M_i = 1.673e-27 # kg, mass of hydrogen nuclei
        if species == 'D':
            self.M_eff = 2.0
        elif species == 'D-T':
            self.M_eff = 2.5
        else:
            assert False, 'species must be D or D-T'

        self.set_equil_params(eq=equil_params)
        self.set_kprof_params(kprof_params=kprof_params)
        # Unchanged copy of the input n_e: n_e boundary values are read off it
        # (bc_ig_helpers), never off the n_e that ESCAPE_solve writes back
        if hasattr(self, 'n_e'):
            self.n_e_input = np.array(self.n_e, dtype=float)
            self.psi_ne_input = np.array(self.psi_ne_eval, dtype=float)

        R_grid, Z_grid = np.meshgrid(self.rgrid, self.zgrid)
        self.B, _ = self.calc_B(R_grid, Z_grid)

        self.calc_gradr()

        self.Z_i = Z_i
        self.Z_eff = Z_eff
        self.impurity_dilution = impurity_dilution
        dilution_factor(impurity_dilution, Z_eff, Z_i) # fail now on a bad impurity_dilution or Z_eff
        self.e_i = Z_i * constants.e # C
        self.k_B = 1.38064852e-23 # J/K, Boltzmann constant

        # Separatrix (Dirichlet) n_e
        if ne_x0 is None:
            self.ne_x0 = self.n_e[-1]
            self.ne_x0_manual = False
        else:
            self.ne_x0 = ne_x0
            self.ne_x0_manual = True


    def find_boundary_points(self,eq):
        """Find the top, bottom, outboard and inboard extrema of the separatrix.

        Uses ``eq['rzout']`` if present, otherwise the psi = psibry contour of
        ``eq['psirz']``.

        Parameters
        ----------
        eq : dict
            Equilibrium dictionary from read_eqdsk (``psirz``, ``psibry``, and
            ``nr``, ``nz``, ``rleft``, ``rdim``, ``zmid``, ``zdim`` when there
            is no ``rzout``).

        Returns
        -------
        dict
            ``'top'``, ``'bottom'``, ``'outboard'``, ``'inboard'``: (R, Z) in m.
        """

        psi = eq['psirz']
        psibry = eq['psibry']

        if 'rzout' in eq and eq['rzout'] is not None and len(eq['rzout']) > 0:
            bdy = eq['rzout']
        else:
            nr = eq['nr']
            nz = eq['nz']
            r = np.linspace(eq['rleft'], eq['rleft'] + eq['rdim'], nr)
            z = np.linspace(eq['zmid'] - eq['zdim']/2, eq['zmid'] + eq['zdim']/2, nz)
            import matplotlib
            matplotlib.use('Agg')
            fig, ax = plt.subplots()
            cs = ax.contour(r, z, psi, levels=[psibry])
            bdy = np.vstack(cs.allsegs[0])
            plt.close(fig)
        itop = np.argmax(bdy[:, 1])
        ibot = np.argmin(bdy[:, 1])
        iout = np.argmax(bdy[:, 0])
        iin  = np.argmin(bdy[:, 0])
        top      = (bdy[itop, 0], bdy[itop, 1])
        bottom   = (bdy[ibot, 0], bdy[ibot, 1])
        outboard = (bdy[iout, 0], bdy[iout, 1])
        inboard  = (bdy[iin,  0], bdy[iin,  1])

        return {
            'top': top,
            'bottom': bottom,
            'outboard': outboard,
            'inboard': inboard,
        }

    @staticmethod
    def _select_core_contour(segs, R_axis, Z_axis, closure_tol=0.05):
        """Pick the longest closed contour segment that encloses the magnetic axis.

        On diverted or double-null equilibria a psi level also gives open SOL,
        divertor-leg or private-flux segments, which must not be averaged over.

        Parameters
        ----------
        segs : list of (N, 2) ndarray
            Contour segments (R, Z) for one psi level.
        R_axis, Z_axis : float
            Magnetic axis position (m).
        closure_tol : float
            A segment is closed if its endpoint gap is below
            ``closure_tol`` times its perimeter.

        Returns
        -------
        ndarray or None
            The selected segment, or None if no segment qualifies.
        """
        candidates = []
        for s in segs:
            if len(s) < 4:
                continue
            perim = np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])).sum()
            if perim <= 0.0:
                continue
            gap = np.hypot(s[0, 0] - s[-1, 0], s[0, 1] - s[-1, 1])
            if gap > closure_tol * perim:
                continue  # open contour
            if not _MplPath(s).contains_point((R_axis, Z_axis)):
                continue  # closed but not around the axis
            candidates.append(s)
        if not candidates:
            return None
        return max(candidates, key=lambda s: len(s))

    @staticmethod
    def _sort_dedup_close_theta(theta_c, R_c, Z_c, min_dtheta=1e-12):
        """Sort contour points by poloidal angle, drop near-duplicate angles,
        and close the contour over 2 pi.

        Near-duplicate angles make Simpson's nonuniform weights blow up, so
        they are removed before integrating.

        Parameters
        ----------
        theta_c, R_c, Z_c : ndarray
            Poloidal angle (rad) and contour coordinates (m), unsorted.
        min_dtheta : float
            Minimum angular spacing kept between consecutive points.

        Returns
        -------
        theta_c, R_c, Z_c : ndarray
            Sorted, deduplicated arrays with the closing point
            (theta[0] + 2 pi, R[0], Z[0]) appended.
        """
        idx = np.argsort(theta_c)
        theta_c, R_c, Z_c = theta_c[idx], R_c[idx], Z_c[idx]

        keep = np.concatenate(([True], np.diff(theta_c) > min_dtheta))
        theta_c, R_c, Z_c = theta_c[keep], R_c[keep], Z_c[keep]

        # Drop the last point if it would duplicate the closing point
        if theta_c[0] + 2 * np.pi - theta_c[-1] <= min_dtheta:
            theta_c, R_c, Z_c = theta_c[:-1], R_c[:-1], Z_c[:-1]
        theta_c = np.append(theta_c, theta_c[0] + 2 * np.pi)
        R_c = np.append(R_c, R_c[0])
        Z_c = np.append(Z_c, Z_c[0])
        return theta_c, R_c, Z_c

    def calc_gradr(self):
        """Compute the minor radii, <|grad r|>, <|grad r|^2> and B_unit on psi_N_pres.

        r is the outboard-midplane minor radius of each flux surface, so
        |grad r| = |dr/dpsi| |grad psi|, flux-surface averaged as
        <A> = int R^2 A dtheta / int R^2 dtheta. Surfaces with no closed
        contour are filled by linear extrapolation from valid neighbours.

        Sets
        ----
        r_psi : ndarray
            Outboard-midplane minor radius of each flux surface (m).
        r_miller : ndarray
            Miller minor radius (R_out - R_in)/2 at the axis height (m).
        gradr_fsa, gradr2_fsa : ndarray
            <|grad r|> and <|grad r|^2>.
        B_unit : ndarray
            B_unit = (q/r) dpsi/dr with r = r_miller and psi per radian (T)
            (Waltz and Miller 1999 Phys. Plasmas 6 4265).
        """
        R_axis = self.eq['raxis']
        Z_axis = self.eq['zaxis']

        psi_spl = RectBivariateSpline(self.zgrid, self.rgrid, self.psi_RZ)
        n_psi = len(self.psi_N_pres)

        # r(psi): outboard midplane crossing of each flux surface
        R_out = np.linspace(R_axis, self.rgrid[-1], 500)
        Z_mid = np.full_like(R_out, Z_axis)
        psi_mid = psi_spl(Z_mid, R_out, grid=False)
        sort_idx = np.argsort(psi_mid)
        psi_to_R = interp1d(psi_mid[sort_idx], R_out[sort_idx], kind='linear',
                            bounds_error=False, fill_value=np.nan)

        self.r_psi = np.zeros(n_psi)
        for i, psi_val in enumerate(self.psi_pres):
            self.r_psi[i] = psi_to_R(psi_val) - R_axis

        # Inboard midplane crossing, walking from the axis and stopping just
        # outside the LCFS
        R_in = np.linspace(R_axis, self.rgrid[0], 500)
        psi_in = psi_spl(np.full_like(R_in, Z_axis), R_in, grid=False)
        psiN_in = (psi_in - self.eq['psimag']) / (self.eq['psibry'] - self.eq['psimag'])
        stop = int(np.argmax(psiN_in > 1.05)) or len(R_in)
        sort_in = np.argsort(psi_in[:stop])
        psi_to_R_in = interp1d(psi_in[:stop][sort_in], R_in[:stop][sort_in], kind='linear',
                               bounds_error=False, fill_value=np.nan)
        self.r_miller = 0.5 * (self.r_psi + R_axis - psi_to_R_in(self.psi_pres)) # m

        dr_dpsi = np.gradient(self.r_psi, self.psi_N_pres) # (m) / (dimensionless)

        self.gradr_fsa = np.zeros(n_psi)
        self.gradr2_fsa = np.zeros(n_psi)
        fig, ax = plt.subplots()
        for i, psi_val in enumerate(self.psi_pres):
            ax.cla()
            cs = ax.contour(self.rgrid, self.zgrid, self.psi_RZ,
                            levels=[psi_val])
            segs = cs.allsegs[0]
            seg = self._select_core_contour(segs, R_axis, Z_axis)
            if seg is None:
                # filled from valid neighbours below
                self.gradr_fsa[i] = np.nan
                self.gradr2_fsa[i] = np.nan
                continue
            R_c, Z_c = seg[:, 0], seg[:, 1]

            theta_c = np.arctan2(Z_c - Z_axis, R_c - R_axis)
            theta_c, R_c, Z_c = self._sort_dedup_close_theta(theta_c, R_c, Z_c)

            dpsi_dR = psi_spl(Z_c, R_c, dx=0, dy=1, grid=False)
            dpsi_dZ = psi_spl(Z_c, R_c, dx=1, dy=0, grid=False)
            grad_psi_mag = np.sqrt(dpsi_dR**2 + dpsi_dZ**2)

            gradr_c = np.abs(dr_dpsi[i]) * grad_psi_mag

            den = simpson(R_c**2, theta_c)
            self.gradr_fsa[i] = simpson(R_c**2 * gradr_c, theta_c) / den
            self.gradr2_fsa[i] = simpson(R_c**2 * gradr_c**2, theta_c) / den
        plt.close(fig)

        # Fill NaN/zero entries (near the axis or separatrix) from valid neighbours
        for arr in (self.r_psi, self.r_miller, self.gradr_fsa, self.gradr2_fsa):
            valid = np.isfinite(arr) & (arr != 0)
            if valid.any() and not valid.all():
                arr[:] = interp1d(self.psi_N_pres[valid], arr[valid],
                                  kind='linear', bounds_error=False,
                                  fill_value='extrapolate')(self.psi_N_pres)

        # B_unit (W. Guttenfelder et al 2021 Nucl. Fusion 61 056005 Sec. 3);
        # qpsi shares the pres grid, [1:] drops the axis as psi_pres does
        psi_per_rad = self.psi_pres / (2 * np.pi) ** (1 if self.pol_norm else 0) # Wb/rad
        q = np.abs(np.asarray(self.eq['qpsi'], dtype=float)[1:]) # [1:] drops the axis as psi_pres does
        self.B_unit = np.abs(q / self.r_miller * np.gradient(psi_per_rad, self.r_miller)) # T

    def plasma_surface_area_and_volume(self):
        """Compute the surface area and enclosed volume of each flux surface on psi_pres.

        The area is the surface of revolution of the closed contour (Pappus);
        the volume is the exact revolution integral of pi R^2 dZ over its
        piecewise-linear segments. Surfaces with no closed contour around the
        axis are filled by linear extrapolation from valid neighbours.

        Sets
        ----
        S_plasma : ndarray
            Flux-surface area (m^2).
        V_plasma : ndarray
            Enclosed volume (m^3).
        """

        n_psi = len(self.psi_pres)

        self.S_plasma = np.zeros(n_psi)
        self.V_plasma = np.zeros(n_psi)

        R_axis = self.eq['raxis']
        Z_axis = self.eq['zaxis']

        fig, ax = plt.subplots()
        for i in range(n_psi):
            ax.cla()
            cs = ax.contour(self.rgrid, self.zgrid, self.psi_RZ,
                            levels=[self.psi_pres[i]])

            segs = cs.allsegs[0]
            seg = self._select_core_contour(segs, R_axis, Z_axis)
            if seg is None:
                # filled from valid neighbours below
                self.S_plasma[i] = np.nan
                self.V_plasma[i] = np.nan
                continue

            R = seg[:, 0]
            Z = seg[:, 1]

            # Close the contour
            if not (np.isclose(R[0], R[-1]) and np.isclose(Z[0], Z[-1])):
                R = np.append(R, R[0])
                Z = np.append(Z, Z[0])

            dZ = np.diff(Z)
            dR = np.diff(R)
            R_i  = R[:-1]
            R_ip = R[1:]

            # V = (pi/3) |sum dZ (R_i^2 + R_i R_{i+1} + R_{i+1}^2)|
            self.V_plasma[i] = (np.pi / 3.0) * abs(np.sum(dZ * (R_i**2 + R_i * R_ip + R_ip**2))) # m^3

            # S = 2 pi sum R_mid dl, general to any polygon (Pappus' theorem)
            dl = np.sqrt(dR**2 + dZ**2)
            self.S_plasma[i] = 2.0 * np.pi * np.sum(0.5 * (R_i + R_ip) * dl) # m^2

        plt.close(fig)

        for arr in (self.S_plasma, self.V_plasma):
            valid = np.isfinite(arr)
            if valid.any() and not valid.all():
                arr[:] = interp1d(self.psi_N_pres[valid], arr[valid],
                                  kind='linear', bounds_error=False,
                                  fill_value='extrapolate')(self.psi_N_pres)

    def calc_B(self,R_eval,Z_eval):
        """Magnetic field at given (R, Z) points from the equilibrium.

        Uses the COCOS (R, phi, Z) convention with sigma_Bp = 1; the poloidal
        field is divided by 2 pi when ``pol_norm`` is True.

        Parameters
        ----------
        R_eval, Z_eval : float or array
            Points at which to evaluate the field (m).

        Returns
        -------
        B : ndarray
            |B| (T).
        [B_R, B_Z, B_phi] : list of ndarray
            Field components (T).
        """

        F = self.eq['fpol']
        psi_F = np.linspace(self.eq['psimag'], self.eq['psibry'], len(F))

        e_Bp = 1 if self.pol_norm else 0

        r = self.rgrid
        z = self.zgrid
        spl = RectBivariateSpline(z, r, self.eq['psirz'])

        R_eval_arr = np.atleast_1d(R_eval)
        Z_eval_arr = np.atleast_1d(Z_eval)

        psi = spl(Z_eval_arr, R_eval_arr, grid=False)
        dpsi_dR = spl(Z_eval_arr, R_eval_arr, dx=0, dy=1, grid=False)
        dpsi_dZ = spl(Z_eval_arr, R_eval_arr, dx=1, dy=0, grid=False)
        F_interp = interp1d(psi_F, F, kind='linear', bounds_error=False, fill_value="extrapolate")
        B_R = (1 / ((2*np.pi)**e_Bp)) * dpsi_dZ / R_eval_arr
        B_Z = (1 / ((2*np.pi)**e_Bp)) * -dpsi_dR / R_eval_arr
        B_phi = (F_interp(psi) / R_eval_arr)

        B = np.sqrt(B_R**2 + B_Z**2 + B_phi**2) # T
        return B, [B_R, B_Z, B_phi]

    def set_equil_params(self,eq,mode='psin2D'):
        """Store the equilibrium and derive geometry, flux grids and volumes.

        Parameters
        ----------
        eq : dict
            Equilibrium. For ``mode='psin2D'`` the read_eqdsk dictionary
            (psirz, psimag, psibry, raxis, zaxis, ip in A, pres, grid sizes, ...);
            for ``mode='direct'`` precomputed R_geo, r_minor, delta_upper,
            delta_lower, delta_average, kappa, ip (MA), psimag, psibry, pres.
        mode : {'psin2D', 'direct'}
            How the geometry is obtained.

        Sets
        ----
        eq, Rmajor, a (m), delta, kappa, Ip (MA), psi_pres, psi_N_pres (the
        pres grid without the axis), and for 'psin2D' also Raxis, rgrid,
        zgrid, psi_RZ, psi_RZ_N; then S_plasma and V_plasma.
        """
        self.eq = eq

        if mode=='psin2D':
            bdry = self.find_boundary_points(eq=eq)

            rmax_top = bdry['top'][0]
            rmax_bottom = bdry['bottom'][0]
            zmax_top = bdry['top'][1]
            zmax_bottom = bdry['bottom'][1]
            rmax_outboard = bdry['outboard'][0]
            rmax_inboard = bdry['inboard'][0]
            z_outboard = bdry['outboard'][1]
            # zmax_inboard = bdry['inboard'][1]

            # Geometry
            self.Raxis = self.eq['raxis'] # m, location of magnetic axis relative to device rotational line of toroidal symmetry
            self.Rmajor = (rmax_outboard + rmax_inboard) / 2 # m
            self.a = (rmax_outboard - rmax_inboard) / 2 # m; minor radius
            delta_u = (self.Rmajor - rmax_top) / self.a
            delta_l = (self.Rmajor - rmax_bottom) / self.a
            self.delta = (delta_u + delta_l) / 2 # dimensionless, total triangularity
            self.kappa = (zmax_top - zmax_bottom) / (2*self.a) # dimensionless, elongation

            # Flux grid (the magnetic axis is skipped: zero-area surface)
            self.Ip = self.eq['ip'] / 1e6 # MA
            self.psi_pres = np.linspace(self.eq['psimag'], self.eq['psibry'], len(self.eq['pres']))[1:]
            self.psi_N_pres = (self.psi_pres - self.eq['psimag']) / (self.eq['psibry'] - self.eq['psimag'])
            # self.pres_gfile = self.eq['pres'][1:] # pressure is NOT an input to this model but using this for plotting - want to use pfile pressure instead

            # R-Z grids
            self.rgrid = np.linspace(self.eq['rleft'],self.eq['rleft']+self.eq['rdim'],self.eq['nr'])
            self.zgrid = np.linspace(self.eq['zmid']-self.eq['zdim']/2,self.eq['zmid']+self.eq['zdim']/2,self.eq['nz'])
            self.psi_RZ = self.eq['psirz']
            self.psi_RZ_N = (self.psi_RZ - self.eq['psimag']) / (self.eq['psibry'] - self.eq['psimag'])
            # self.rsep_mid = (((rmax_outboard - self.Raxis)**2) + ((z_outboard - self.eq['zaxis'])**2))**5 # separatrix radius at midplane

        elif mode=='direct':
            # Geometry
            self.Rmajor = self.eq['R_geo']
            self.a = self.eq['r_minor']
            delta_u = self.eq['delta_upper']
            delta_l = self.eq['delta_lower']
            self.delta = (delta_u + delta_l) / 2 # dimensionless, total triangularity
            if abs(self.delta - self.eq['delta_average']) > 1e-5:
                raise ValueError("something is wrong with the triangularity input")
            self.kappa = self.eq['kappa']

            # Flux grid (the magnetic axis is skipped)
            self.Ip = self.eq['ip'] # MA
            self.psi_pres = np.linspace(self.eq['psimag'], self.eq['psibry'], len(self.eq['pres']))[1:]
            self.psi_N_pres = (self.psi_pres - self.eq['psimag']) / (self.eq['psibry'] - self.eq['psimag'])
            # self.pres_gfile = self.eq['pres'][1:] # pressure is NOT an input to this model - use pfile pressure instead

        self.plasma_surface_area_and_volume()

    def set_kprof_params(self,kprof_params):
        """Set the kinetic profiles given in ``kprof_params``.

        Called at construction and whenever the profiles change (e.g. each
        ESCAPE iteration). Profiles not given keep their values, except that
        T_i follows T_e (T_rat_flag) and n_i follows n_e (quasineutral_flag)
        unless given explicitly. Neutral profiles start empty if never given.

        Parameters
        ----------
        kprof_params : dict
            Any of the pairs 'T_e'/'psin_Te' (keV), 'n_e'/'psin_ne' (m^-3),
            'T_i'/'psin_Ti' (keV), 'n_i'/'psin_ni' (m^-3), 'nFC'/'psin_nFC'
            and 'nCX'/'psin_nCX' (m^-3), each profile on its psi_N grid.

        Sets
        ----
        T_e, psi_Te_eval, T_e_K (K), n_e, psi_ne_eval, T_i, psi_Ti_eval,
        T_i_K, n_i, psi_ni_eval, nFC, psi_nFC_eval, nCX, psi_nCX_eval.
        """

        #-------- electron information (required) --------#
        if 'T_e' in kprof_params and 'psin_Te' in kprof_params:
            self.T_e = kprof_params['T_e'] # keV
            self.psi_Te_eval = kprof_params['psin_Te'] # psi_N values at which T_e is evaluated
            self.T_e_K = self.T_e * 1e3 * 11604.52 # T_e values (K) evaluated at psi_Te_eval
        if 'n_e' in kprof_params and 'psin_ne' in kprof_params:
            self.n_e = kprof_params['n_e'] # m^(-3)
            self.psi_ne_eval = kprof_params['psin_ne'] # psi_N values at which n_e is evaluated


        # Ion temperature
        if 'T_i' in kprof_params and 'psin_Ti' in kprof_params:
            self.T_i = kprof_params['T_i'] # keV
            self.psi_Ti_eval = kprof_params['psin_Ti']
            self.T_i_K = self.T_i * 1e3 * 11604.52 # K
        elif self.T_rat_flag:
            self.T_i = self.T_e * self.T_rat # keV
            self.psi_Ti_eval = self.psi_Te_eval
            self.T_i_K = self.T_i * 1e3 * 11604.52 # K
        elif not hasattr(self, 'T_i'):
            raise NotImplementedError("if T_i is not provided, must specify T_rat_flag")

        # Ion density
        if 'n_i' in kprof_params and 'psin_ni' in kprof_params:
            self.n_i = kprof_params['n_i'] # m^(-3)
            self.psi_ni_eval = kprof_params['psin_ni']
        elif self.quasineutral_flag:
            self.n_i = self.n_e # m^(-3)
            self.psi_ni_eval = self.psi_ne_eval
        elif not hasattr(self, 'n_i'):
            raise NotImplementedError("if n_i is not provided, must use quasi-neutrality")


        #-------- neutral information (only required for 3D SC solver) --------#
        if 'nFC' in kprof_params and 'psin_nFC' in kprof_params:
            self.nFC = kprof_params['nFC'] # m^(-3)
            self.psi_nFC_eval = kprof_params['psin_nFC']
        elif not hasattr(self, 'nFC'): # initialize
            self.nFC = np.array([])
            self.psi_nFC_eval = np.array([])
        if 'nCX' in kprof_params and 'psin_nCX' in kprof_params:
            self.nCX = kprof_params['nCX'] # m^(-3)
            self.psi_nCX_eval = kprof_params['psin_nCX']
        elif not hasattr(self, 'nCX'): # initialize
            self.nCX = np.array([])
            self.psi_nCX_eval = np.array([])