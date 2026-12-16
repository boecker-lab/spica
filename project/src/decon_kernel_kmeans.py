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

import numpy as np
import warnings
import random
from itertools import product
from sklearn.metrics import silhouette_score
from tslearn.clustering import KernelKMeans
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.model_selection import ParameterGrid


class Decon_kernelKmeans:
    '''Deconvolution based on kernel k-means (see tslearn package).
    Parameters:
        int_matrix (numpy array of float): an intensity matrix with one column
            per peak (scans x peaks); it is transposed here, so the kernel is
            calculated between peaks.
        min_cluster (int): the minimum number of clusters.
        max_cluster (int): the maximum number of clusters (an exclusive upper
            bound: range(min_cluster, max_cluster) is tried; Workflow passes the
            inclusive max_cluster of deconvolute() + 1).
        sample_weight (numpy array of float or None): sample weights (relative
            intensities) of peaks; None for no weights.  Must be a numpy array
            for 'silhouette_weighted'.
        tol (float): inertia variation threshold. If at some point, inertia
            varies less than this threshold between two consecutive iterations,
            the model is considered to have converged and the algorithm stops.
            Also the tolerance for small negative values in getKernelDist(...)
            (default: 1e-06).
        max_iter (int): maximum number of iterations of the k-means algorithm
            for a single run (default: 300).
    '''
    
    def __init__(self, int_matrix, min_cluster, max_cluster, sample_weight, tol=1e-06, max_iter=300):
       self.int_matrix = int_matrix.transpose()
       self.min_cluster = min_cluster
       self.max_cluster = max_cluster
       self.sampleWeight = sample_weight
       self.tol = tol
       self.max_iter = max_iter
       
    def getKernel(self, metric, param=None):
        '''Calculate kernel.
        Parameters:
            metric (str): type of kernel (see scikit-learn package).
            param (dict): hyperparameters of kernel (default: None, i.e. the
                scikit-learn defaults of the kernel; an empty dict does the same).
        Returns:
            K (numpy array of float): kernel matrix.
        '''
        if param is None or len(param)==0:
            K = pairwise_kernels(self.int_matrix, metric=metric)
        else:
            K = pairwise_kernels(self.int_matrix, metric=metric, **param)
        return K

    def getKernelDist(self, K):
        '''Transform kernel to kernel distance matrix:
        d(i, j) = sqrt(K[i, i] + K[j, j] - 2 K[i, j]), the distance in the feature
        space of the kernel.  Negative values above -tol (rounding) are set to 0,
        otherwise an exception is raised.
        Parameters:
            K (numpy array of float): kernel matrix.
        Returns:
            K_dist (numpy array of float): kernel distance matrix.
        '''
        n_frag = K.shape[0]
        K_dist = np.copy(K)
        for i in range(n_frag):
            for j in range(n_frag):
                diff = K[i, i] + K[j, j] - 2*K[i, j] 
                if diff < 0:
                    if -diff < self.tol:
                        diff = 0
                    else:
                        raise Exception(f"Error: K[i,i]={K[i, i]}, K[j,j]={K[j, j]}, 2*K[i,j]={2*K[i, j]}")
                K_dist[i, j] = np.sqrt(diff)
        return K_dist 

    def _weighted_silhouette(self, dist_m, predict, sample_weight):
        '''Weighted silhouette using peak intensities as sample weights.
        Parameters:
            dist_m (numpy array of float): a distance matrix between peaks.
            predict (numpy array of int): assignments of peaks.
            sample_weight (numpy array of float): relative intensities of peaks.
        Returns:
            (float): weighted silhouette score.
        '''
        # divide indices according to labels
        if sample_weight is None or len(sample_weight) == 0:
            raise ValueError("Sample_weight cannot be None or empty.")
        labels = np.unique(predict)
        label_dict = {l:[] for l in labels}
        for i in range(predict.size):
            label_dict[predict[i]].append(i)
        # multiply the sample weights into dist_m
        dist_sw = dist_m * sample_weight[:, np.newaxis]
        frag_num = dist_m.shape[0]
        silhouette = np.zeros(frag_num)
        for j in range(frag_num):
            cluster = label_dict[predict[j]].copy()
            if len(cluster) > 1:
                # a = avg. intra-cluster distance, b = min. avg. inter-cluster distance
                a, b = 0, float('inf')
                cluster.remove(j)
                a = np.sum(dist_sw[cluster, j])/np.sum(sample_weight[cluster])
                for l in labels:
                    if l != predict[j]:
                        cluster = label_dict[l]
                        inter_dist = np.sum(dist_sw[cluster, j])/np.sum(sample_weight[cluster])
                        if inter_dist < b:
                            b = inter_dist
                # calculate silhouette score for each data point
                silhouette[j] = (b-a)/max(a, b)
        return np.mean(silhouette)

    def _check_seeds_and_runs(self, random_states, n_runs):
        '''Check the setting of random_states and number of internal runs.
        Parameters:
            random_states (int, list of int, or None): random states used for initialization
                of clustering algorithms.  If None, n_runs distinct random states are drawn.
            n_runs (int): number of internal runs of clustering. If
                random_states is not None, this parameter will be ignored.
        Returns:
            o (list of int): a list of random states.
        '''
        o = []
        if isinstance(random_states, (int, np.integer)):
            o.append(random_states)  
        elif random_states is None:
            if isinstance(n_runs, int) and n_runs > 0:
                o = np.array(random.sample(range(2**31 - 1), n_runs))
            else:
                raise ValueError("n_runs must be an integer greater than 0.")
        else:
            for s in random_states:
                if not isinstance(s, (int, np.integer)):
                    raise ValueError("The values in the random_states must be integers.")
            o = random_states
        return o
    
    def deconvolute_kernel_kmeans(self, kernel, params, scoreType='silhouette',
                                  random_states=None, n_runs=10):
        '''Deconvolution using weighted kernel k-means (see tslearn package).
        Parameters:
            kernel (str): name of kernel, see scikit-learn package.
            params (list of dict): combinations of hyperparameters of the kernel
                (output of getParamGrid(...)); all are tried.
            scoreType (str): an internal score evaluating the clustering, either
                'silhouette' or 'silhouette_weighted', both calculated on the
                kernel distance matrix (default: 'silhouette').
            random_states (int, list of int, or None): random states (default:
                None, i.e. n_runs random states are drawn).
            n_runs (int): the number of internal runs of clustering (default:
                10).
        Returns:
            predict (numpy array of int): assignments of peaks.
            best_param (dict): {'n_cluster', 'kernel', 'kernel_param'}: the number
                of clusters and the kernel hyperparameters of the clustering that
                reached the highest internal score.
        '''
        max_score = float('-inf')
        predict = []
        best_param = None
        seeds = self._check_seeds_and_runs(random_states, n_runs)
        n_clusters = [n for n in range(self.min_cluster, self.max_cluster)]
        for p in range(len(params)):
            K = self.getKernel(kernel, params[p])
            K_dist = self.getKernelDist(K)
            for param_kkmeans in list(product(n_clusters, seeds)):
                kkmeans = KernelKMeans(n_clusters=param_kkmeans[0],
                                       kernel='precomputed',
                                       n_init=1,
                                       random_state=param_kkmeans[1],
                                       tol=self.tol,
                                       max_iter=self.max_iter,
                                       n_jobs=-1)
                # Ignore the warning: This fit function uses pairwise_kernels() in sklearn, which accepts "precomputed" kernel.
                # One can also input the kernel name and the corresponding parameters in the KernelMeans() function,
                # but this will increase the running time of this function.
                # (only during the fit; a global filter would hide all later warnings of the process)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    kkmeans.fit(K, sample_weight=self.sampleWeight)
                predict_tmp = kkmeans.labels_
                # If all attempts run into an empty cluster, tslearn <= 0.10 keeps the labels of the last
                # (interrupted) attempt, which have fewer than k clusters; later versions set labels_ to None
                # (tslearn #788/#790). Skip such fits.
                if predict_tmp is None:
                    continue
                clusterNum = len(set(predict_tmp))
                if clusterNum != param_kkmeans[0]:
                    continue
                if clusterNum>1 and clusterNum<self.max_cluster:
                    score = None
                    if scoreType == 'silhouette_weighted':
                        score = self._weighted_silhouette(K_dist, predict_tmp, self.sampleWeight)
                    elif scoreType == 'silhouette':
                        score = silhouette_score(K_dist, labels=predict_tmp, metric='precomputed')
                    if score > max_score:
                        max_score = score
                        predict = predict_tmp
                        best_param = {'n_cluster': param_kkmeans[0], 'kernel':kernel, 'kernel_param':params[p]}
        if len(predict) == 0:
            # same error as in Workflow.deconvolute(), which needs best_param right after this function
            raise ValueError("No valid clustering was found for the given range of clusters.")
        predict = self.simplify_labels(predict)
        return predict, best_param
    
    def simplify_labels(self, predict):
        '''Simplify the clustering labels so that they are consecutive natural
        numbers (0, 1, 2, ...).
        Parameters:
            predict (numpy array of int): assignments of peaks.
        Returns:
            o_predict (numpy array of int): simplified assignments of peaks.
        '''
        if len(predict) == 0:
            # no valid clustering; deconvolute() raises the error
            return predict
        unique_labels = np.unique(predict)
        unique_labels.sort()
        cluster_num = unique_labels.size
        new_labels = [i for i in range(cluster_num)]
        mapping = {unique_labels[j]:new_labels[j] for j in range(cluster_num)}
        o_predict = np.zeros(predict.size, dtype='int')
        for k in range(predict.size):
            o_predict[k] = mapping[predict[k]]
        return o_predict

    def getParamGrid(self, kernel, kernel_param):
        '''Get combinations of hyperparameters according to the kernel types.
        Parameters:
            kernel (str): kernel name.
            kernel_param (dict): candidate values of the hyperparameters, e.g.
                {'gamma': [1, 0.1]}; only 'gamma', 'coef0' and 'degree' are used,
                depending on the kernel.
        Returns:
            (list of dict): all combinations of hyperparameters, e.g.
                [{'gamma': 1}, {'gamma': 0.1}].
        '''
        param_all = {}
        if len(kernel_param)>0:
            if kernel in ['chi2', 'rbf', 'laplacian', 'poly', 'sigmoid'] and 'gamma' in kernel_param:
                param_all['gamma'] = kernel_param['gamma']
            if kernel in ['poly', 'sigmoid'] and 'coef0' in kernel_param:
                param_all['coef0'] = kernel_param['coef0']
            if kernel == 'poly' and 'degree' in kernel_param:
                param_all['degree'] = kernel_param['degree']
        return list(ParameterGrid(param_all))
