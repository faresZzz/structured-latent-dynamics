"""Training objectives: JEPA prediction, VICReg anti-collapse, the common
constraint factor (total-Jacobian penalty, retired with PROTOCOL 11, kept for
the run identities it enters).
"""

from sld.objectives.jac_reg import TotalJacobianPenalty
from sld.objectives.jepa import EMATarget, JEPALoss
from sld.objectives.vicreg import covariance_loss, variance_loss

__all__ = [
    "EMATarget",
    "JEPALoss",
    "TotalJacobianPenalty",
    "covariance_loss",
    "variance_loss",
]
