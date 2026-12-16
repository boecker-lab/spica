# SPICA: deconvolution of chimeric DI-MS/MS spectra
# Copyright (C) 2026 the SPICA authors (see README.md)
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU Affero General Public License as published by the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See
# the GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License along with this
# program.  If not, see <https://www.gnu.org/licenses/>.

"""Settings shared by eval_clusterLabel.py and eval_metrics.py, and the folders
that the table and plot scripts read from and write to.

Change method settings only here, so the scripts cannot drift apart.
"""
import numpy as np

# Results (labels, metrics, runtimes, SIRIUS input) for the tables and figures
results_dir = 'results/'
# Figures made by the eval0_* to eval5_* scripts
plots_dir = 'plots/'

# Preprocessing (must be identical when labels are generated and evaluated)
dev = 3
noiseLevel1 = 0.001
noiseLevel2 = 0.003
selectedScan2 = [i for i in range(1, 71)]
selectedScan1 = [i for i in range(30, 40)]
keepRest = True

# For simplicity, we keep the hyperparameters of all methods here
params = {
    'alpha': 0.7, # lassoRegression (optimal alpha by mean MCC, after unassigning all-zero fragments)
    'min_cluster': 3, # kmeans, kmedoids
    'min_cluster_size': [2],  # HDBSCAN
    'eps': [round(0.5*i, 1) for i in range(1, 21)], # DBSCAN and HDBSCAN
    'min_samples': [1, 2, 3], # HDBSCAN and DBSCAN
    'tol': 1e-6, # kmeans, kernel k-means, GMM
    'max_iter': 300, # kmeans, kernel k-means, kmedoids, GMM
    'cosine': {}, # kmeans + cosine kernel
    'rbf': {'gamma': [1/10**i for i in range(10)]}, # kmeans + rbf kernel
    'laplacian': {'gamma': [1/10**i for i in range(10)]}, # kmeans + laplacian kernel,
    'poly': {'degree': [2, 3], 'gamma': [1/10**i for i in range(10)], 'coef0': [1]} # kmeans + polynomial kernel
}

# assign_rest="centroid" only works for kmeans, kmedoids, HDBSCAN and GMM
settings = {
        'correlation': {'sample_weight': False,
                        'internal_score': None,
                        'assign_precursor': None,
                        'assign_rest': None},
        'linearRegression': {'sample_weight': False,
                             'internal_score': None,
                             'assign_precursor': None,
                             'assign_rest': None},
        'lassoRegression': {'sample_weight': False,
                            'internal_score': None,
                            'assign_precursor': None,
                            'assign_rest': None},
        'kmeans': {'sample_weight': False,
                   'internal_score': 'silhouette',
                   'assign_precursor': 'centroid',
                   'assign_rest': 'centroid'},
        #  the setting of SPICA
        'kmeans_sw_wDist': {'sample_weight': True,
                            'internal_score': 'silhouette',
                            'assign_precursor': 'weighted_mean_dist',
                            'assign_rest': 'weighted_mean_dist'},
        'kmedoids': {'sample_weight': False,
                     'internal_score': 'silhouette',
                     'assign_precursor': 'centroid',
                     'assign_rest': 'centroid'},
        'DBSCAN': {'sample_weight': True,
                   'internal_score': 'silhouette',
                   'assign_precursor': 'weighted_mean_dist',
                   'assign_rest': 'weighted_mean_dist'},
        'HDBSCAN': {'sample_weight': False,
                    'internal_score': 'silhouette',
                    'assign_precursor': 'centroid',
                    'assign_rest': 'centroid'},
        'GMM': {'sample_weight': False,
                'internal_score': 'silhouette',
                'assign_precursor': 'centroid',
                'assign_rest': 'centroid'},
        'kernel_kmeans_cosine': {'sample_weight': True,
                                'internal_score': 'silhouette',
                                'assign_precursor': 'weighted_mean_dist',
                                'assign_rest': 'weighted_mean_dist'},
        'kernel_kmeans_rbf': {'sample_weight': True,
                             'internal_score': 'silhouette',
                             'assign_precursor': 'weighted_mean_dist',
                             'assign_rest': 'weighted_mean_dist'},
        'kernel_kmeans_laplacian': {'sample_weight': True,
                                   'internal_score': 'silhouette',
                                   'assign_precursor': 'weighted_mean_dist',
                                   'assign_rest': 'weighted_mean_dist'},
        'kernel_kmeans_poly': {'sample_weight': True,
                              'internal_score': 'silhouette',
                              'assign_precursor': 'weighted_mean_dist',
                              'assign_rest': 'weighted_mean_dist'}
}

# Keep the seeds for reproducibility
# (generated once by np.random.randint(1000, size=(eval_round, 10), dtype='int32'))
RANDOM_STATES = np.array([[ 81, 624, 810, 438, 381, 762, 219, 280, 287, 614],
                          [351, 704, 108, 481, 726, 720, 197,  77, 957, 689],
                          [ 20, 153, 762, 401, 300, 453, 877, 301, 774, 875],
                          [776, 858, 698, 805, 609, 550, 327, 609, 303, 444],
                          [152, 474, 429, 784, 142, 618, 379, 922, 953, 109],
                          [936, 998, 573, 262, 998, 280, 461, 894, 494, 198],
                          [968, 719, 624, 448, 632, 108, 166, 371,  41, 925],
                          [894, 504, 423, 944, 901, 168, 147, 858, 766, 515],
                          [200, 802, 945, 237, 201, 117, 926, 583, 438, 368],
                          [652, 526, 823, 803, 281, 401, 203, 611, 700, 841]])


def rounds_and_seeds(method):
    '''Number of evaluation rounds and the seeds (one row per round) for a method.
    Randomized methods (k-means, kernel k-means, k-medoids, GMM) run 10 seeded rounds,
    deterministic ones run once.'''
    if method not in settings:
        raise ValueError("Unknown method name.")
    if 'kmeans' in method or 'kmedoids' in method or method == 'GMM':
        return RANDOM_STATES.shape[0], RANDOM_STATES
    return 1, None
