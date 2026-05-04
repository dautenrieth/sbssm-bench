"""
Project: Toward Standardized Benchmarking of Search-Based Scenario Selection Methods in Autonomous System Validation
Version: 1.0.0

Description:
    Implements the Gaussian Process STL (GP-STL) selector. An initial Latin
    Hypercube sample seeds a Gaussian Process Regressor (Matérn-5/2 kernel with
    white noise). Each iteration evaluates an Upper Confidence Bound (UCB)
    acquisition function over a random candidate pool, queries the top-k
    candidates, and refits the GP — concentrating samples in high-uncertainty
    and high-value regions until the budget is exhausted.

    - key role: Active-learning surrogate that focuses queries on extremal and
                uncertain regions for extremum-search metric evaluation.
    - dependency: numpy, scipy (qmc, norm), sklearn (GaussianProcessRegressor),
                  matplotlib, base.BaseSelector
    - output: List of selected scenario-point tuples stored in space.selected_points.

    Reference
    ---------
    This implementation is inspired by the methodology proposed in:

        Torben, Tobias Rye, et al.
        "Automatic Simulation-Based Testing of Autonomous Ships Using Gaussian
        Processes and Temporal Logic."
        Proceedings of the Institution of Mechanical Engineers, Part O:
        Journal of Risk and Reliability, vol. 237, no. 2, 2023, pp. 293–313.
        https://doi.org/10.1177/1748006X231167156

    The code follows the core concepts of simulation-based verification using
    Gaussian Process Regression (GPR) to model STL robustness measures, combined
    with active sampling strategies. STL spaces are replaced by generalised
    criticality spaces. Adaptations and simplifications have been made where
    appropriate for integration in the benchmark framework.

Usage:
    from selector_gpr import GPSTLSelector
    selector = GPSTLSelector(space, n_select=100)
    selector.select()
"""


import numpy as np
import matplotlib.pyplot as plt
from base import BaseSelector
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C
from scipy.stats import norm

import warnings
warnings.filterwarnings("ignore")

class GPSTLSelector(BaseSelector):
    """
    Gaussian Process STL selector with Upper Confidence Bound acquisition.

    Fits a Matérn-5/2 GP to an initial LHS seed, then iteratively queries the
    candidate point with the highest UCB score (mean + kappa * std) until the
    sample budget is reached.
    """

    def __init__(
        self,
        space,
        n_select: int,
        n_initial: int = None,
        candidate_pool_size: int = 100,
        n_select_iteration: int = 5,
        confidence_level: float = 0.997,
        kappa: float = 2.0,
        noise_variance: float = 1e-4,
        vis: bool = True,
    ):
        """
        Parameters
        ----------
        space : Space
            The criticality space to query.
        n_select : int
            Total number of scenario points to select.
        n_initial : int, optional
            Number of initial LHS seed samples. Defaults to ``n_select // 5``.
        candidate_pool_size : int, optional
            Size of the random candidate pool evaluated each iteration (default 100).
        n_select_iteration : int, optional
            Number of top-UCB candidates queried per iteration (default 5).
        confidence_level : float, optional
            Confidence level used for the verification bound, e.g. 0.997 for
            ~99.7 % (default 0.997).
        kappa : float, optional
            Exploration–exploitation trade-off in the UCB acquisition function
            (default 2.0).
        noise_variance : float, optional
            Observation noise variance (alpha) passed to the GP (default 1e-4).
        vis : bool, optional
            If True, render a GP prediction surface after selection (default False).
        """
        super().__init__(space, n_select)
        if n_initial is None:
            self.n_initial = int(n_select / 5)
        else:
            self.n_initial = n_initial
        self.candidate_pool_size = candidate_pool_size
        self.n_select_iteration = n_select_iteration
        self.confidence_level = confidence_level  # e.g. 0.997 for ~99.7 % confidence
        self.kappa = kappa          # exploration–exploitation balance
        self.noise_variance = noise_variance  # σε²
        self.vis = vis

        # Confidence multiplier derived from the normal quantile
        self.n_conf = norm.ppf(1 - (1 - confidence_level) / 2)

    def plot_gp_3Dprediction(self, gp, known_X, known_y, bounds):
        """
        Visualise the fitted GP mean over the input space.

        Renders a line plot with confidence band for 1-D inputs, or a 3-D
        surface with observed-point scatter for 2-D inputs. Higher dimensions
        are silently skipped.

        Parameters
        ----------
        gp : GaussianProcessRegressor
            Fitted GP model.
        known_X : np.ndarray, shape (n, d)
            Training inputs.
        known_y : np.ndarray, shape (n,)
            Training targets.
        bounds : list of tuple
            Per-dimension ``(lower, upper)`` bounds of the space.
        """
        d = known_X.shape[1]
        plt.ion()

        if d == 1:
            # 1-D: line plot with confidence interval
            X_plot = np.linspace(bounds[0][0], bounds[0][1], 500).reshape(-1, 1)
            mean, std = gp.predict(X_plot, return_std=True)

            _, ax = plt.subplots(figsize=(8, 5))
            ax.plot(X_plot, mean, "b-", label="GP mean")
            ax.fill_between(
                X_plot.ravel(),
                mean - self.n_conf * std,
                mean + self.n_conf * std,
                alpha=0.3,
                color="blue",
                label=f"{int(self.confidence_level * 100)}% Confidence",
            )
            ax.scatter(known_X, known_y, color="red")
            ax.set_title("GP Prediction of STL Robustness")
            ax.set_xlabel("Input parameter")
            ax.set_ylabel("Robustness")
            ax.grid(True)
            plt.draw()
            plt.pause(0.001)

        elif d == 2:
            # 2-D: 3-D surface of GP mean with observed points
            x1 = np.linspace(bounds[0][0], bounds[0][1], 100)
            x2 = np.linspace(bounds[1][0], bounds[1][1], 100)
            X1, X2 = np.meshgrid(x1, x2)
            X_grid = np.column_stack([X1.ravel(), X2.ravel()])

            mean, _ = gp.predict(X_grid, return_std=True)
            Z_mean = mean.reshape(X1.shape)

            fig3d = plt.figure(figsize=(10, 7))
            ax3d = fig3d.add_subplot(111, projection="3d")
            ax3d.plot_surface(X1, X2, Z_mean, cmap="viridis", edgecolor="none", alpha=0.8)
            ax3d.scatter(
                known_X[:, 0], known_X[:, 1], known_y,
                color="red", s=20, label="Observed points",
            )
            ax3d.set_xlabel("Dimension 1")
            ax3d.set_ylabel("Dimension 2")
            ax3d.set_zlabel("Predicted Criticality")
            ax3d.xaxis.label.set_color('#2a3f5f')
            ax3d.yaxis.label.set_color('#2a3f5f')
            ax3d.zaxis.label.set_color('#2a3f5f')
            ax3d.view_init(elev=45, azim=315)

            pane_color = (229/255, 236/255, 246/255, 1.0)  # rgba(229, 236, 246)
            for axis in [ax3d.xaxis, ax3d.yaxis, ax3d.zaxis]:
                axis.pane.fill = True
                axis.pane.set_facecolor(pane_color)
                axis.pane.set_alpha(1.0)
                axis.pane.set_edgecolor(pane_color)
                axis._axinfo['grid']['color'] = (1.0, 1.0, 1.0, 1.0)
                axis.line.set_color(pane_color)
            for axis in [ax3d.xaxis, ax3d.yaxis, ax3d.zaxis]:
                axis._axinfo['tick']['inward_factor'] = 0.0
                axis._axinfo['tick']['outward_factor'] = 0.0
                for label in axis.get_ticklabels():
                    label.set_color('#2a3f5f')
            fig3d.patch.set_facecolor('white')

            plt.draw()
            plt.pause(0.001)

        else:
            print(f"GP plot not implemented for dimension d = {d}.")


    def _build_gp(self, X, y):
        """
        Fit a Matérn-5/2 GP with white-noise kernel to the given training data.

        Parameters
        ----------
        X : np.ndarray, shape (n, d)
            Training inputs.
        y : np.ndarray, shape (n,)
            Training targets.

        Returns
        -------
        GaussianProcessRegressor
            Fitted GP model.
        """
        kernel = (
            C(1.0, (1e-3, 1e3))
            * (
                Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=2.5)
                + WhiteKernel(noise_level=1e-3)
            )
        )
        gp = GaussianProcessRegressor(kernel=kernel, alpha=self.noise_variance, normalize_y=True)
        gp.fit(X, y)
        return gp

    def _acquisition(self, X, gp):
        """
        Evaluate the UCB acquisition function at candidate points.

        Parameters
        ----------
        X : np.ndarray, shape (n, d)
            Candidate points.
        gp : GaussianProcessRegressor
            Fitted GP model.

        Returns
        -------
        np.ndarray, shape (n,)
            UCB scores ``mean + kappa * std`` for each candidate.
        """
        mean, std = gp.predict(X, return_std=True)
        return mean + self.kappa * std

    def select(self) -> list[tuple]:
        """
        Run the GP-STL active sampling loop and store results in the space.

        Seeds with an LHS sample, then iteratively fits a GP, evaluates UCB
        scores over a random candidate pool, and queries the top-k candidates
        until the total budget is reached.

        Returns
        -------
        list of tuple
            Up to ``n_select`` selected scenario parameter points.
        """
        bounds = self.space.dimensions
        d = len(bounds)
        total_budget = self.n_select

        # Initial seed samples via Latin Hypercube
        sampler = qmc.LatinHypercube(d, seed=42)
        lhs_samples = sampler.random(n=self.n_initial)
        lhs_samples = qmc.scale(lhs_samples, [b[0] for b in bounds], [b[1] for b in bounds])
        initial_values = self.space.get_values_for_points(lhs_samples, save_points=True)

        known_X = lhs_samples
        known_y = np.array(initial_values)
        n_added = 0
        remaining = total_budget - self.n_initial

        while n_added < remaining:
            gp = self._build_gp(known_X, known_y)

            # Sample random candidate pool and compute verification bound
            grid = np.random.uniform(
                low=[b[0] for b in bounds],
                high=[b[1] for b in bounds],
                size=(self.candidate_pool_size, d),
            )
            mean, std = gp.predict(grid, return_std=True)
            lower_bound = mean - self.n_conf * std  # noqa: F841  (used as verification criterion)

            # Optional early termination: uncomment to stop when all candidates
            # are verified safe (min lower confidence bound > 0).
            # if np.min(lower_bound) > 0:
            #     print("Verification succeeded: min(ρ̄ - nσ) > 0")
            #     break

            # Select top-k candidates by UCB score
            acq_scores = self._acquisition(grid, gp)
            idx_topk = np.argsort(acq_scores)[-self.n_select_iteration:]
            selected = grid[idx_topk]

            new_values = self.space.get_values_for_points(selected, save_points=True)
            known_X = np.vstack([known_X, selected])
            known_y = np.concatenate([known_y, new_values])
            n_added += self.n_select_iteration

            # Optional early termination: uncomment to stop upon falsification.
            # if np.any(new_values > 0.9):
            #     print("Falsification detected.")
            #     break

        selected_points = [
            tuple(np.round(p, self.space.decimal_precision))
            for p in known_X
        ]

        if self.vis:
            self.plot_gp_3Dprediction(gp, known_X, known_y, bounds)

        return selected_points
