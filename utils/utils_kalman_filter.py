import numpy as np
import pandas as pd
from pykalman import KalmanFilter


def get_kf_with_estimated_params(pair_y: pd.Series, pair_x: pd.Series) -> KalmanFilter:
    x_array = pair_x.to_numpy()
    y_array = pair_y.to_numpy()
    obs_matr = np.expand_dims(np.column_stack([x_array, np.ones_like(x_array)]), 1)

    kf = KalmanFilter(
        em_vars=[
            "transition_matrices",
            "transition_covariance",
            "observation_covariance",
            "initial_state_mean",
            "initial_state_covariance",
        ],
        n_dim_state=2,
        n_dim_obs=1,
        observation_matrices=obs_matr,
    )
    kf = kf.em(y_array)

    return kf


def get_kalman_results(
    kf: KalmanFilter,
    prev_mean: np.ndarray,
    prev_cov: np.ndarray,
    close_price_y: float,
    close_price_x: float,
) -> tuple[np.ndarray, np.ndarray]:
    obs_matr = np.array([[close_price_x, 1.0]])
    mean, cov = kf.filter_update(
        prev_mean, prev_cov, observation=close_price_y, observation_matrix=obs_matr
    )
    return mean, cov
