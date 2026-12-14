"""Public entry point: the ESCAPE class (Saarelma-Connor + EPEDNN).
"""

from escape.saarelma_connor.saarelma_connor_api import saarelma_connor
from escape.epednn.epednn_call import epednn_class
from escape.ESCAPE.ESCAPE_state import ESCAPE_state


class ESCAPE(ESCAPE_state, saarelma_connor, epednn_class):
    """ESCAPE state with the Saarelma-Connor solvers and the EPEDNN interface.

    Constructed through :class:`~escape.ESCAPE.ESCAPE_state.ESCAPE_state`'s
    ``__init__`` (equilibrium, profiles and flags); the Saarelma-Connor and
    EPEDNN mixins add methods only and have no constructor of their own.
    """

__all__ = ['ESCAPE']