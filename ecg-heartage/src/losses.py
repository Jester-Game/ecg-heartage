"""Multi-task loss for the joint age + sex heads.

The problem this solves: age loss is an L1 in YEARS (starts ~15-20), sex loss is a BCE in nats
(starts ~0.69, never exceeds ~1). A naive sum lets age dominate by more than an order of
magnitude and the sex head barely trains.

Three strategies are implemented so the choice stays explicit and swappable:

  "normalize"   (DEFAULT) divide age loss by the training-fold age std (~16.8 yrs). Both terms
                become dimensionless, so a 1:1 sum is meaningful rather than arbitrary. Chosen as
                default because the weighting constant is *derived from the data* rather than
                guessed, which is the easiest choice to defend to a reviewer.

  "fixed"       age_loss + w * sex_loss with a hand-set w. Simple and predictable, but w is a
                magic number you have to justify.

  "uncertainty" Kendall & Gal style homoscedastic uncertainty weighting: learn a log-variance per
                task and let the optimiser balance them. Elegant, adds 2 parameters, harder to
                explain on a poster.

Reference for "uncertainty": Kendall, Gal & Cipolla, "Multi-Task Learning Using Uncertainty to
Weigh Losses for Scene Geometry and Semantics", CVPR 2018.
"""
from __future__ import annotations

import torch
import torch.nn as nn

STRATEGIES = ("normalize", "fixed", "uncertainty")


class MultiTaskLoss(nn.Module):
    """Combines an age regression loss and a sex classification loss into one scalar.

    Args:
        strategy: one of STRATEGIES.
        age_scale: divisor for the age loss under "normalize". Pass the TRAIN-fold age std.
                   Using the full-dataset std would leak test statistics into training.
        fixed_w:   multiplier on the sex loss under "fixed".
    """

    def __init__(self, strategy: str = "normalize", age_scale: float = 1.0, fixed_w: float = 20.0):
        super().__init__()
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        self.strategy = strategy
        self.fixed_w = float(fixed_w)

        if strategy == "normalize" and age_scale <= 0:
            raise ValueError("age_scale must be > 0 for the 'normalize' strategy")
        self.register_buffer("age_scale", torch.tensor(float(age_scale)))

        if strategy == "uncertainty":
            # log(sigma^2) per task, initialised at 0 => sigma^2 = 1 => equal weighting at step 0.
            self.log_var_age = nn.Parameter(torch.zeros(()))
            self.log_var_sex = nn.Parameter(torch.zeros(()))

    def forward(self, age_loss: torch.Tensor, sex_loss: torch.Tensor) -> torch.Tensor:
        if self.strategy == "normalize":
            return age_loss / self.age_scale + sex_loss

        if self.strategy == "fixed":
            return age_loss + self.fixed_w * sex_loss

        # uncertainty: L = sum_i ( exp(-s_i) * L_i + s_i / 2 ), s_i = log(sigma_i^2)
        # The +s/2 term stops the optimiser from driving every weight to zero.
        a = torch.exp(-self.log_var_age) * age_loss + 0.5 * self.log_var_age
        s = torch.exp(-self.log_var_sex) * sex_loss + 0.5 * self.log_var_sex
        return a + s

    def weights(self) -> dict[str, float]:
        """Effective relative weights, for logging."""
        if self.strategy == "normalize":
            return {"age": 1.0 / float(self.age_scale), "sex": 1.0}
        if self.strategy == "fixed":
            return {"age": 1.0, "sex": self.fixed_w}
        return {
            "age": float(torch.exp(-self.log_var_age).detach()),
            "sex": float(torch.exp(-self.log_var_sex).detach()),
        }

    def extra_repr(self) -> str:
        return f"strategy={self.strategy}, age_scale={float(self.age_scale):.3f}"
