"""
Gaussian Process Regression model, as specified in Sec. 2.3 (Eq. 3-4).

Kernel: Rational Quadratic (RQ) + WhiteKernel noise term.
Hyperparameters optimized by maximizing the log marginal likelihood with
5 random restarts (n_restarts_optimizer=5) to reduce the risk of local optima.
normalize_y=True so the GP prior mean equals the empirical mean of the
training targets.
"""
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel

from . import config as cfg


def new_gpr(seed):
    kernel = (
        RationalQuadratic(length_scale=1.0, alpha=1.0,
                           length_scale_bounds=cfg.RQ_LENGTH_SCALE_BOUNDS,
                           alpha_bounds=cfg.RQ_ALPHA_BOUNDS)
        + WhiteKernel(noise_level=0.5, noise_level_bounds=cfg.WHITE_NOISE_BOUNDS)
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=cfg.N_RESTARTS_OPTIMIZER,
        random_state=seed,
    )
