"""The Saarelma-Connor model class, assembled from three modules:

    saarelma_connor_base.SaarelmaConnorBase
        setup (init_saarelmaconnor), geometry and atomic-rate helpers, free
        parameters, and the solve_scmodel() dispatcher
    solver_coupled.CoupledSolverMixin
        the coupled three-equation (n_e, n_FC, n_CX) model
    solver_uncoupled.UncoupledSolverMixin
        the original single-equation (n_e only) model

The class has no constructor of its own: it is used through
escape.ESCAPE.ESCAPE_api.ESCAPE, whose state (ESCAPE_state) holds the
equilibrium and profiles. The model is chosen per solve::

    state.init_saarelmaconnor(params)
    res = state.solve_scmodel(model='uncoupled', x_res=40, ...)

Both models return the same result dictionary (see
SaarelmaConnorBase._build_result_dict).
"""

from escape.saarelma_connor.saarelma_connor_base import SaarelmaConnorBase
from escape.saarelma_connor.solver_coupled import CoupledSolverMixin
from escape.saarelma_connor.solver_uncoupled import UncoupledSolverMixin


class saarelma_connor(UncoupledSolverMixin, CoupledSolverMixin, SaarelmaConnorBase):
    """Saarelma-Connor setup plus the uncoupled and coupled solvers; the
    model is selected per call of
    :meth:`~escape.saarelma_connor.saarelma_connor_base.SaarelmaConnorBase.solve_scmodel`.
    """


__all__ = ['saarelma_connor']
