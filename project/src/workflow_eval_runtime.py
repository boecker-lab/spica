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
import preprocessing as pre
import utils
import math
import msExperiment as cms 
import warnings
import random
import itertools
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import linear_sum_assignment
import scipy.stats as ss
import kmedoids
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from decon_kernel_kmeans import Decon_kernelKmeans
from timeit import default_timer as timer


class Workflow:
    '''A workflow for deconvolving chimeric MS2 according to known precursors
    Parameters:
        path_sw (str of mzML path): path of a mzML file of chimeric input runs.
        scanNum_sw (list of int): scan number of chimeric scans used for
            deconvolution. If it is not set, use all MS2 scans (default: []).
        blank_sw (str): path of a blank spectrum file (tab-separated m/z and intensity), one
            single or merged blank for shifting window spectra.
            e.g., It has 3 Da isolation window, if the shifting window spectra have 1 Da.
            If None, blank removal for template chimeric spectrum will be skipped
            (default: None).
        path_ms1 (str of mzML path): path of a mzML file of MS1 spectra
            (default: None, i.e. the precursors are only searched in the MS2 spectra).
        scanNum_ms1 (list of int): scan number of MS1 spectrum. If there are 
            multiple, they will be merged into one using mass deviation dev
            (default: [], i.e. all MS1 scans).
        dev (int): mass deviation (ppm) for merging spectra and deconvolution.
            It should be at least the mass accuracy of the instrument; precursors
            closer than dev are merged into one peak, so it should stay below the
            m/z distance of the closest precursors to be separated (default: 3).
        noiseLevel1 (float): relative intensity threshold used for filtering
            noise in MS1 spectra (default: 0.001).
        noiseLevel2 (float): relative intensity threshold used for filtering
            noise in chimeric spectra (default: 0.001).
        mergeMaskWidth (int): the number of left and right neighboring chimeric
            spectra used to build profile spectrum (default: 5, [left 5
            spectra] + [spectrum with the highest TIC] + [right 5 spectra]
            => merge 11 scans).
    '''
    MASS_PROTON = 1.00727645209054
    # Settings of SPICA, used by deconvolute('SPICA'): weighted k-means (relative intensities as
    # sample weights), number of clusters chosen by the silhouette score, precursors and
    # low-intensity peaks assigned by the weighted mean distance to the clusters.  The same as
    # 'kmeans_sw_wDist' in eval/method_settings.py.
    SPICA_SETTINGS = {'sample_weight': True,
                      'internal_score': 'silhouette',
                      'assign_precursor': 'weighted_mean_dist',
                      'assign_rest': 'weighted_mean_dist',
                      'params': {'tol': 1e-6, 'max_iter': 300}}

    def __init__(self, path_sw, scanNum_sw=[], blank_sw=None, 
                 path_ms1=None, scanNum_ms1=[], dev=3,
                 noiseLevel1=0.001, noiseLevel2=0.001, mergeMaskWidth=5):
        # Load shifting window MS2 and do primary check
        self.exp2 = cms.MSExperiment() 
        self.exp2.readMzMLScan(path_sw)
        self.ms2Scans = self.exp2.getMs2Scans() if len(scanNum_sw)==0 else {n: self.exp2.scans[n] for n in scanNum_sw}
        self.scanNum2 = list(self.ms2Scans.keys()) 
        if not self.allCentroided(self.exp2, self.scanNum2):
            raise Exception('The mzML data of Shifting window spectra is not (fully) centroided!')
        self.NCE = self.uniqueCollisionEnergy()
        if self.NCE == -1:
            raise ValueError("The applied collision energies of shifting window data are not unique. Please check you data again.")
        self.ms2 = self.exp2.getPeakLists(self.scanNum2)
        
        # Load MS1
        self.exp1 = None
        self.ms1Scans = None
        self.scanNum1 = []
        self.ms1 = []
        if path_ms1 is not None:
            self.exp1 = cms.MSExperiment()
            self.exp1.readMzMLScan(path_ms1)
            self.ms1Scans = self.exp1.getMs1Scans() if len(scanNum_ms1)==0 else {n: self.exp1.scans[n] for n in scanNum_ms1}
            self.scanNum1 = list(self.ms1Scans.keys())
            self.ms1 = self.exp1.getPeakLists(self.scanNum1)
        if not self.allCentroided(self.exp1, self.scanNum1):
            raise Exception('The mzML data of MS1 is not (fully) centroided!')
        
        # loadtxt output an empty array and a warning, if the file is empty.
        # None=I don't have blank, []=I have an empty blank.
        self.blank_sw = self.loadBlank(blank_sw) if blank_sw is not None else None
        
        self.noiseLevel1 = noiseLevel1
        self.noiseLevel2 = noiseLevel2
        self.template_int_thres = noiseLevel2 # relative intensity threshold used for deconvolution

        self.dev = dev
        self.isoRange = None
        # precursor mz values found in the isolation range in MS1 and MS2, only used to find the maximum number of precursors
        self.precursors = [] 
        
        self.ms1Template = None
        self.chimera_ori = None # the original average chimeric spectrum
        self.chimera_processed = None # the chimeric spectrum filtered by MS2 noise level
        # the chimeric template spectrum for deconvolution, which can be
        # filtered by another intensity threshold set in deconvolute()
        self.chimera_decon = None
        self.chimera_rest = None # the low-intensity peaks which were not used in the clustering
       
        # indices of noise peaks in chimera_ori
        self.noise_ori_id = []
        # indices of signal peaks in chimera_ori
        self.signal_ori_id = []
        # peak indices in chimera_processed, which taken into the template for deconvolution
        self.template_processed_id = []
        # peak indices in chimera_processed, which were filtered by the intensity threshold for deconvolution
        self.rest_processed_id = []

        self.mergeMaskWidth = mergeMaskWidth
        self.precur_pos_processed = [] # precursor positions in self.chimera_processed
        self.FPboundary_processed = -1 # boundary between fragments and precursors in the processed spectrum
        self.FPboundary_decon = -1 # boundary between fragments and precursors in the deconvolution template spectrum
        self.FPboundary_rest = -1 # boundary between fragments and precursors in the rest spectrum
        self.maxInt_chi = None # the highest intensity in the profile spectrum
        self.recon = dict() # reconstructed spectra
        self.min_cluster = 2
        self.max_cluster = None
        self.int_m_frag = np.array([], dtype='float') # intensity matrix of fragments
        self.dist_m_frag = np.array([], dtype='float') # distance matrix of fragments
    
    @staticmethod
    def loadBlank(path):
        '''Load a blank file.
        Parameters:
            path (str): a path of a text file.
        Returns:
            o (numpy array of float): blank spectrum.
        '''
        o = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o = np.loadtxt(path, delimiter='\t', ndmin=2)
        return o

    @staticmethod
    def allCentroided(msExperiment, scanNum):
        '''Check, whether all given scans in the MSExperiment are centroided.
        Parameters:
            msExperiment (msExperiment.MSExperiment): a MSExperiment object loaded with mzML file
            scanNum (list of int): a list of scan numbers
        Returns:
            True/False
        '''
        return all([msExperiment.centroided(n)==True for n in scanNum])

    def uniqueCollisionEnergy(self):
        '''Check, whether all scans have the same collision energy.
            If yes, return this energy, if not, return -1.
        Returns:
            ce (float): the unique collision energy or -1
        '''
        ce = self.exp2.getCollisionEnergy(self.scanNum2[0])
        for i in range(1, len(self.scanNum2)):
            if ce != self.exp2.getCollisionEnergy(self.scanNum2[i]):
                return -1
        return ce
   
    def preprocessTemplate(self):
        '''Build the profile spectrum, as a template of chimeric spectrum for deconvolution.
        '''
        if len(self.scanNum2) < self.mergeMaskWidth*2+1:
            raise ValueError("The number of MS2 for merging is greater than the total number of MS2 spectra.")
        tic_max, tic_max_n = float('-inf'), -1
        for n in self.scanNum2:
            tic = self.exp2.getTotalIonCurrent(n)
            if tic > tic_max:
                tic_max = tic
                tic_max_n = n
        assert tic_max_n > 0, "Scan with highest TIC is not found."
        maxScanNum = max(self.scanNum2)
        minScanNum = min(self.scanNum2)
        merge_range = [i for i in range(tic_max_n-self.mergeMaskWidth, tic_max_n+self.mergeMaskWidth+1)]
        # Move the merging mask, if it is out of the boundary of profile 
        if tic_max_n+self.mergeMaskWidth > maxScanNum:
            merge_range = [i for i in range(maxScanNum-self.mergeMaskWidth*2, maxScanNum+1)]
        if tic_max_n-self.mergeMaskWidth < minScanNum:
            merge_range = [i for i in range(minScanNum, minScanNum+self.mergeMaskWidth*2+1)]
        self.isoRange = self.exp2.getTheoIsoWinRange(merge_range) 
        toMerge = [self.ms2[n] for n in merge_range]
        self.chimera_ori = pre.averageSpectra(toMerge, self.dev)
        # find base peak which sould not be present in the blank
        chimera_int_sorted = self.chimera_ori[self.chimera_ori[:, 1].argsort(), :]
        chi_ori_size = self.chimera_ori.shape[0]
        if self.blank_sw is not None:
            for j in range(chi_ori_size-1, -1, -1):
                pos = utils.findPeaks(self.blank_sw, [chimera_int_sorted[j, 0]], self.dev)[0]
                if pos == -1:
                    self.maxInt_chi = chimera_int_sorted[j, 1]
                    break
        else:
            self.maxInt_chi = chimera_int_sorted[chi_ori_size-1, 1]
        assert self.maxInt_chi is not None, "The base peak, which does not exist in blank spectrum, was not found!"
        # decide signal, noise, and peaks in the chimeric template
        for p in range(chi_ori_size):
            normalized_int = self.chimera_ori[p, 1]/self.maxInt_chi
            if normalized_int >= self.noiseLevel2:
                self.signal_ori_id.append(p)
            else:
                self.noise_ori_id.append(p)
        self.chimera_processed = self.chimera_ori[self.signal_ori_id, :]
    
    def getDeconTemplate(self):
        '''Build the profile spectrum used in clustering.
            If template_int_thres > noiseLevel2: only peaks with intensities above template_int_thres will be used in the clustering.
            If template_int_thres == noiseLevel2: use the whole profile spectrum in the clustering.
        '''
        if self.template_int_thres > self.noiseLevel2:
            for p in range(self.chimera_processed.shape[0]):
                if self.chimera_processed[p, 1]/self.maxInt_chi >= self.template_int_thres:
                    self.template_processed_id.append(p)
                else:
                    self.rest_processed_id.append(p)
            self.chimera_decon = self.chimera_processed[self.template_processed_id, :]
            if len(self.rest_processed_id) > 0:
                self.chimera_rest = self.chimera_processed[self.rest_processed_id, :]
        elif self.template_int_thres == self.noiseLevel2:
            self.template_processed_id = [i for i in range(self.chimera_processed.shape[0])]
            self.chimera_decon = np.copy(self.chimera_processed)

    def getPrecursorsFromMS1(self):
        '''Get Precursors from MS1 spectrum.'''
        toMerge = [self.ms1[n] for n in self.scanNum1]
        tmp = pre.averageSpectra(toMerge, self.dev)
        self.ms1Template = pre.removeGroundNoise_notNorm(tmp, np.max(tmp[:, 1]), self.noiseLevel1)
        _, self.precursors = self.getPrecursorsFromIsoRange(self.ms1Template)

    def getPrecursorsFromIsoRange(self, spectrum):
        '''Get Precursors from a spectrum (the averaged MS1 or the profile spectrum) using the
        theoretical range of isolation centers.
        Parameters:
            spectrum (numpy array of float): the averaged MS1 or the profile spectrum.
        Returns:
            positions (list of int): index of precursors.
            mzs (list of float): m/z values of precursors.
        '''
        positions, mzs = [], [] 
        for i in range(spectrum.shape[0]-1, -1, -1):
            mz = spectrum[i, 0]
            if self.inRange(mz, self.isoRange, self.dev):
                positions.append(i)
                mzs.append(mz)
            elif mz < self.isoRange[0] and not utils.inErrorWindow(self.isoRange[0], mz, self.dev):
                break
        positions.sort()
        mzs.sort()
        return positions, mzs

    @staticmethod
    def inRange(mz, ran, dev):
        '''Check if a peak is in the m/z range.
        Parameters:
            mz (float): the m/z value of the peak.
            ran (tuple of float): a m/z value range.
            dev (int): mass deviation (ppm)
        Returns:
            True/False
        '''
        if ((mz >= ran[0] and mz <= ran[1])
                or utils.inErrorWindow(ran[0], mz, dev)
                or utils.inErrorWindow(ran[1], mz, dev)):
            return True
        else:
            return False

    def extendedIsoRange(self):
        '''Extend the theoretical isolation range based on the peaks in profile spectrum.
        Peaks above the range extend it to the right.  Peaks less than one proton mass below the
        lowest precursor extend it to the left; as the lowest precursor is updated in the loop,
        such peaks can form a chain.  A warning is raised if the range ends up more than one
        proton mass below the lowest precursor found before the extension.
        '''
        length = self.chimera_processed.shape[0]
        left, right = self.isoRange[0], self.isoRange[1]
        # lowest precursor before the extension, to detect a chain of peaks on the left
        low0 = min(self.precursors) if len(self.precursors) > 0 else None
        for i in range(length-1, -1, -1):
            mz = self.chimera_processed[i, 0]
            if not self.inRange(mz, self.isoRange, self.dev):
                if mz > right:
                    # warnings.warn(f"Peak {mz} is bigger than the current right boundary. It'll be considered as a precursor.", stacklevel=2)
                    right = mz
                    self.precursors.append(mz)
                elif (len(self.precursors)!=0 and
                    self.inRange(mz, (min(self.precursors)-Workflow.MASS_PROTON, left), self.dev)):
                    # warnings.warn(f"Peak {mz} stays in the interval [mz(1st precursor)-mass(proton), mz(1st precursor)] {(min(self.precursors)-Workflow.MASS_PROTON, self.isoRange[0])}. The left boundary will be extended.", stacklevel=2)
                    left = mz
                    self.precursors.append(mz)
            elif not any(utils.inErrorWindow(p, mz, self.dev) for p in self.precursors):
                self.precursors.append(mz)
        self.precursors.sort()
        if low0 is not None and left < low0 - Workflow.MASS_PROTON:
            warnings.warn(f"The isolation range was extended to the left down to m/z {left:.4f}, more "
                          f"than one proton mass below the lowest precursor (m/z {low0:.4f}). Some of "
                          "these peaks may be fragments; please check the noise threshold (noiseLevel2).",
                          stacklevel=2)
        self.isoRange = (left, right)
    

    def _getFragPrecurBoundary(self):
        '''Find the boundary between fragments and precursors: the index of the smallest
        precursor in the processed profile spectrum (self.FPboundary_processed), otherwise -1.
        The same boundary is also set for the template spectrum used in the clustering
        (self.FPboundary_decon) and the rest spectrum (self.FPboundary_rest); each is -1 if this
        spectrum contains no precursor.
        '''
        # find precursors in the processed chimeric spectrum
        if len(self.precursors) > 0:
            self.extendedIsoRange()
            # precursors = all peaks inside the (extended) isolation window
            self.precur_pos_processed = [i for i in range(self.chimera_processed.shape[0])
                                         if self.inRange(self.chimera_processed[i, 0], self.isoRange, self.dev)]
        else:
            self.precur_pos_processed, self.precursors = self.getPrecursorsFromIsoRange(self.chimera_processed)
        self.precur_pos_processed.sort()
        # find fragment-precursor-boundary in the processed, template and rest spectra
        if len(self.precur_pos_processed) > 0:
            fb = self.FPboundary_processed = self.precur_pos_processed[0]
            n_frag_decon = sum(i < fb for i in self.template_processed_id)
            n_frag_rest = sum(i < fb for i in self.rest_processed_id)
            self.FPboundary_decon = n_frag_decon if n_frag_decon < len(self.template_processed_id) else -1
            self.FPboundary_rest = n_frag_rest if n_frag_rest < len(self.rest_processed_id) else -1

    def preprocess(self, template_int_thres=None, dev_blankRemoval=5):
        '''Preprocess the MS1, MS2, and blank spectra.
        Parameters:
            template_int_thres (float): A relative intensity threshold to build the chimeric template spectrum. Peaks greater
                than or equal to this threshold will be used in clustering-based deconvolution methods.
                If None, it will be equal to self.noiseLevel2. This argument is ignored for methods 'correlation',
                'linearRegression', and 'lassoRegression' (default: None).
            dev_blankRemoval (int): mass deviation (ppm) for blank removal (default: 5).
        '''
        if template_int_thres is not None:
            if template_int_thres < self.noiseLevel2:
                raise ValueError("The template intensity threshold should be greater than the MS2 noise level," \
                                 " which is currently equal to "+str(self.noiseLevel2)+".")
            else:
                self.template_int_thres = template_int_thres
        self.preprocessTemplate()
        if self.blank_sw is not None:
            self.chimera_processed = pre.removeBlank(self.chimera_processed, self.blank_sw, dev_blankRemoval)
        if len(self.scanNum1)>0:
            self.getPrecursorsFromMS1()
        self.getDeconTemplate()
        self._getFragPrecurBoundary()
        self.chimera_processed[:, 1] = self.chimera_processed[:, 1]/self.maxInt_chi
        self.chimera_decon[:, 1] = self.chimera_decon[:, 1]/self.maxInt_chi
        if len(self.rest_processed_id)>0:
            self.chimera_rest[:, 1] = self.chimera_rest[:, 1]/self.maxInt_chi

    def getIntensityFromScans(self, mzs, mode='int'):
        '''Find peak intensities in all MS2 scans (self.ms2, scans in self.scanNum2).
        Parameters:
            mzs (list of float): m/z values (can be None)
            mode (str): Output intensity matrix ('int') or mz matrix ('mz', just for test)
                (default: 'int').
        Returns:
            ints (numpy array of float): intensities (or mz) in all scans, one row per scan
                and one column per m/z value.
        '''
        ints = []
        for mz in mzs:
            tmp = []
            if mz == None:
                tmp = np.zeros(len(self.scanNum2))
            else:
                for id in self.scanNum2:
                    spectrum = self.ms2[id]
                    matched = utils.findPeaks(spectrum, [mz], self.dev, 'maxInt')
                    if matched[0] == -1:
                        tmp.append(0)
                    else:
                        if mode == 'int':
                            tmp.append(float(spectrum[matched[0], 1]))
                        elif mode == 'mz':
                            tmp.append(float(spectrum[matched[0], 0])) # just used for checking mass accuracy
            if len(ints) == 0:
                ints = np.array(tmp).reshape(len(self.scanNum2),1)
            else:
                ints = np.c_[ints, np.array(tmp).reshape(len(self.scanNum2),1)]
        return ints
   
    @staticmethod
    def standardize(int_m):
        '''Standardize the intensity matrix: each column (peak) is scaled to mean 0 and standard
        deviation 1.
        Parameters:
            int_m (numpy array of float): an intensity matrix.
        Returns:
            o_matrix (numpy array of float): a standardized intensity matrix.
        '''
        means = np.mean(int_m, axis=0)
        stds = np.std(int_m, axis=0)
        o_matrix = np.copy(int_m)
        for col in range(o_matrix.shape[1]):
            o_matrix[:, col] = (o_matrix[:, col]-means[col])/(stds[col]+np.finfo(np.float64).eps)
            if stds[col] == 0.0 :
                warnings.warn("std. is zero!")
        return o_matrix

    def _corr_precur(self, int_m_frag, int_m_precur):
        '''Correlation-based deconvolution.
        Parameters:
            int_m_frag (numpy array of float): an intensity matrix of fragments.
            int_m_precur (numpy array of float): an intensity matrix of precursors.
        Returns:
            (list of int): the assignments of peaks, using the indices of precursors as labels.
        '''
        def mapMatrix(X, type):
            '''Center each column (peak) of an intensity matrix and divide it by its norm, so
            that the product of two mapped columns is their correlation coefficient.
            Parameters:
                X (numpy array of float): intensity matrix (scans x peaks).
                type (str): 'pearson', or 'spearman' (Pearson on the ranks of each column).
            Returns:
                mapped_X (numpy array of float): the mapped matrix, same shape as X ([] if X
                    is empty).
            '''
            def pearsonCorr_map(v):
                '''Center a vector and divide it by its norm (all zeros for a constant vector).'''
                diff = v - np.mean(v)
                denominator = np.sum(diff*diff)
                if denominator == 0:
                    return np.zeros(len(v))
                else:
                    return diff/np.sqrt(denominator)

            mapped_X = []
            if len(X) > 0:
                shape_X = np.shape(X)
                for j in range(shape_X[1]):
                    tmp = []
                    if type == "pearson":
                        tmp = pearsonCorr_map(X[:,j])
                    elif type == "spearman":
                        tmp = pearsonCorr_map(ss.rankdata(X[:,j]))
                    if len(mapped_X) == 0:
                        mapped_X = tmp.reshape(shape_X[0],1)
                    else:
                        mapped_X = np.c_[mapped_X, tmp.reshape(shape_X[0],1)]
            return mapped_X
        
        def corrMatrix(X, Y, type):
            '''Calculate the complete correlation matrix
            Parameters:
                X (numpy array of float): An intensity matrix of some peaks (scans x peaks)
                Y (numpy array of float): An intensity matrix of some peaks (scans x peaks)
                type (str): type of correlation (pearson/spearman)
            Returns:
                A correlation matrix (numpy array), one row per peak in X and one column per
                peak in Y
            '''
            m = np.matmul(mapMatrix(X, type).transpose(), mapMatrix(Y, type))
            # Because of Floating point precision artifacts, the correlation values could be slightly larger than 1 or lower than -1 (like -1.000000004)
            # similar to https://dev.heuristiclab.com/trac.fcgi/ticket/2453
            m[m>1] = 1
            m[m<-1] = -1
            return m
    
        def assign_maxCorr(corrMatrix):
            '''Assign precursors to each peak based on the highest correlation.  Fragments
            whose correlations with all precursors are <= 0 get -1.
            Parameters:
                corrMatrix (numpy array of float): a correlation matrix
                between fragments and precursors.
            Returns:
                (list of int): the assignments of fragments, using the indices
                of precursors as labels (-1: not assigned).
            '''
            colNum = np.shape(corrMatrix)[1]
            max_assign = []
            for j in range(colNum):
                col = corrMatrix[:,j]
                if np.max(col) <= 0:
                    max_assign.append(-1)
                else:
                    max_assign.append(np.argmax(col))
            return np.array(max_assign)
    
        matrix = corrMatrix(int_m_precur, int_m_frag, "pearson")
        precur_mz = self.chimera_processed[self.FPboundary_processed:, 0]
        assignment = assign_maxCorr(matrix)
        assign_precur = [ j for j in range(len(precur_mz))]
        return np.concatenate((assignment,  assign_precur))
    
    def _linearRegression_precur(self, int_m_precur, int_m_frag):
        '''Linear regression-based deconvolution.
        Parameters:
            int_m_precur (numpy array of float): an intensity matrix of precursors.
            int_m_frag (numpy array of float): an intensity matrix of fragments.
        Returns:
            predict (list of int): the assignments of peaks.
        '''
        ml = LinearRegression(positive=True).fit(int_m_precur, int_m_frag)
        precur_labels = np.arange(0, self.chimera_processed.shape[0]-self.FPboundary_processed, 1, dtype=int)
        coef = ml.coef_
        # Fragments with all-zero coefficients go to the "unassigned" group (-1), as in _corr_precur
        frag_labels = coef.argmax(axis=1)
        frag_labels[np.all(coef == 0, axis=1)] = -1
        predict = np.concatenate((frag_labels, precur_labels))
        # coef_sum = np.sum(coef, axis=1).reshape(coef.shape[0], 1) + np.finfo(np.float64).eps
        # proba = coef/coef_sum
        return predict
    
    def _lassoRegression_precur(self, int_m_precur, int_m_frag, alpha):
        '''Lasso regression-based deconvolution.
        Parameters:
            int_m_precur (numpy array of float): an intensity matrix of precursors.
            int_m_frag (numpy array of float): an intensity matrix of fragments.
            alpha (float): Constant that multiplies the L1 term, controlling
            regularization strength, see scikit-learn.
        Returns:
            predict (list of int): the assignments of peaks.
        '''
        ml = Lasso(alpha=alpha, positive=True).fit(int_m_precur, int_m_frag)
        precur_labels = np.arange(0, self.chimera_processed.shape[0]-self.FPboundary_processed, 1, dtype=int)
        coef = ml.coef_
        # Fragments with all-zero coefficients (max. Pearson correlation <= alpha after standardization)
        # go to the "unassigned" group (-1), as in _corr_precur
        frag_labels = coef.argmax(axis=1)
        frag_labels[np.all(coef == 0, axis=1)] = -1
        predict = np.concatenate((frag_labels, precur_labels))
        # coef_sum = np.sum(coef, axis=1).reshape(coef.shape[0], 1) + np.finfo(np.float64).eps
        # proba = coef/coef_sum
        return predict
            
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

    def _kmedoids(self, random_states=None, scoreType='silhouette',
                  n_runs=10, max_iter=300):
        '''Deconvolution using k-medoids (see kmedoids package).
        Parameters:
            random_states (list of int): a list of random_states (default:
                None, i.e. n_runs random states are drawn).
            scoreType (str): an internal score evaluating the clustering
                (default: 'silhouette', see _internal_score(...)).
            n_runs (int): the number of internal runs of clustering (default:
                10).
            max_iter (int): the maximum number of iterations when fitting
                (default: 300).
        Returns:
            predict (list of int): assignments of peaks.
            (numpy array of float): the intensity profiles of the medoids (one row
                per cluster).
        '''
        max_score = float('-inf')
        predict, medoids = [], []
        seeds = self._check_seeds_and_runs(random_states, n_runs)
        n_clusters = [n for n in range(self.min_cluster, self.max_cluster)]
        for param in list(itertools.product(n_clusters, seeds)):
            km = kmedoids.KMedoids(param[0],
                                   method='fasterpam',
                                   random_state=param[1],
                                   max_iter=max_iter
                 ).fit(self.dist_m_frag)
            predict_tmp = km.labels_
            clusterNum = len(set(predict_tmp))
            if (clusterNum>1 and clusterNum<self.max_cluster):
                score = self._internal_score(scoreType, predict_tmp)
                if (score > max_score):
                    max_score = score
                    predict = predict_tmp
                    medoids = km.medoid_indices_
        return predict, self.int_m_frag[medoids, :]

    def _internal_score(self, scoreType, predict, sampleWeight=None):
        '''The internal score evaluating the clustering results.
        Parameters:
            scoreType (str): the name of the scores (silhouette,
                silhouette_weighted, calinski_harabasz, davies_bouldin).
            predict (list of int): assignments of peaks.
            sampleWeight (list of float): sample weights of peaks (relative
                intensities). It cannot be None, when 'silhouette_weighted'
                was chosen (default: None).
        Returns:
            score (float): the value of the score.
        '''
        if self.int_m_frag.size == 0 or self.dist_m_frag.size == 0:
            raise ValueError("The intensity matrix or the distance matrix is empty.")
        score = float('-inf')
        if scoreType == 'silhouette':
            score = silhouette_score(self.dist_m_frag, labels=predict, metric='precomputed')
        elif scoreType == 'silhouette_weighted':
            if sampleWeight is not None:
                score = self._weighted_silhouette(self.dist_m_frag, predict, sampleWeight)
            else:
                raise ValueError("To calculate the weighted silhouette score, the sampleWeight should not be empty.")
        elif scoreType == 'calinski_harabasz':
            score = calinski_harabasz_score(self.int_m_frag, predict)
        elif scoreType == 'davies_bouldin':
            score = davies_bouldin_score(self.int_m_frag, predict) * -1
        else:
            raise ValueError("Unknown internal score for evaluating clusters.") 
        return score

    def _kmeans(self, random_states=None, sampleWeight=None,
                      scoreType='silhouette', n_runs=10, tol=1e-6, max_iter=300):
        '''Deconvolution using k-means (see scikit-learn package).
        Parameters:
            random_states (list of int): a list of random_states (default:
                None, i.e. n_runs random states are drawn).
            sampleWeight (list of float): a list of sample weights for peaks
                (relative intensities) (default: None).
            scoreType (str): an internal score evaluating the clustering
                (default: 'silhouette', see _internal_score(...)).
            n_runs (int): the number of internal runs of clustering (default:
                10).
            tol (float): relative tolerance with regards to Frobenius norm of
                the difference in the cluster centers of two consecutive
                iterations to declare convergence (default: 1e-6).
            max_iter (int): the maximum number of iterations when fitting
                (default: 300).
        Returns:
            predict (list of int): assignments of peaks.
            centers (numpy array of float): the cluster centers (means).
            max_score (float): the internal evaluation score of the output
                clustering.
        '''
        max_score = float('-inf')
        predict, centers = [], []
        seeds = self._check_seeds_and_runs(random_states, n_runs)
        n_clusters = [n for n in range(self.min_cluster, self.max_cluster)]
        for param in list(itertools.product(n_clusters, seeds)):
            kmeans = KMeans(n_clusters=param[0],
                            init='k-means++',
                            tol=tol,
                            max_iter=max_iter,
                            random_state=param[1]
                     ).fit(self.int_m_frag, sample_weight=sampleWeight)
            predict_tmp = kmeans.labels_
            clusterNum = len(set(predict_tmp))
            if clusterNum>1 and clusterNum<self.max_cluster:
                score = self._internal_score(scoreType, predict_tmp, sampleWeight)
                if score > max_score:
                    max_score = score
                    predict = predict_tmp
                    centers = kmeans.cluster_centers_
        return predict, centers, max_score
    
    def _gmm(self, random_states=None, scoreType='silhouette', n_runs=10,
             tol=1e-6, max_iter=300):
        '''Deconvolution using Gaussian Mixture Model (see scikit-learn package).
        Parameters:
            random_states (list of int): a list of random_states (default:
                None, i.e. n_runs random states are drawn).
            scoreType (str): an internal score evaluating the clustering
                (default: 'silhouette', see _internal_score(...)).
                'silhouette_weighted' is not possible here, because this method uses
                no sample weights.
            n_runs (int): the number of internal runs of clustering (default:
                10).
            tol (float): the convergence threshold: the EM iterations stop when
                the gain in the lower bound of the average log-likelihood is
                below this threshold (see scikit-learn) (default: 1e-6).
            max_iter (int): the maximum number of iterations when fitting
                (default: 300).
        Returns:
            predict (list of int): assignments of peaks.
            centers (numpy array of float): the centers of clusters.
        '''
        max_score = float('-inf')
        predict, centers = [], []
        # proba = []
        seeds = self._check_seeds_and_runs(random_states, n_runs)
        n_clusters = [n for n in range(self.min_cluster, self.max_cluster)]
        for param in list(itertools.product(n_clusters, seeds)):
            gmm = GaussianMixture(n_components=param[0],
                                  covariance_type="full",
                                  init_params='k-means++',
                                  random_state=param[1],
                                  tol=tol,
                                  max_iter=max_iter
                  ).fit(self.int_m_frag)
            predict_tmp = gmm.predict(self.int_m_frag)
            # proba_tmp = gmm.predict_proba(self.int_m_frag)
            clusterNum = len(set(predict_tmp))
            if clusterNum>1 and clusterNum<self.max_cluster:
                score = self._internal_score(scoreType, predict_tmp)
                if score > max_score:
                    max_score = score
                    predict = predict_tmp
                    centers = gmm.means_
                    # proba = proba_tmp
            elif len(set(predict_tmp))==1 and math.isinf(max_score):
                predict = np.zeros(len(predict_tmp), dtype='int')
        return predict, centers
  
    def _minusOne_newCluster(self, predict):
        '''Replace -1 with the label of an additional cluster.
        Parameters:
            predict (numpy array of int): assignments of peaks.
        Returns:
            o (numpy array of int): assignments of peaks.
        '''
        o = np.copy(predict)
        if predict.size > 0:
            label_max = np.max(predict)
            for p in range(predict.size):
                if predict[p] == -1:
                    o[p] = label_max + 1
        return o

    def _dbscan(self, eps, min_samples, sampleWeight=None, scoreType='silhouette'):
        '''Deconvolution using DBSCAN (see scikit-learn package).  All
        combinations of the given eps and min_samples values are tried; the
        clustering with the highest internal score is kept.
        Parameters:
            eps (list of float): values of eps, the maximum distance between two
                samples for one to be considered as in the neighborhood of the
                other.
            min_samples (list of int): values of min_samples, the number of
                samples (or total weight) in a
                neighborhood for a point to be considered as a core point.
                This includes the point itself.
            sampleWeight (list of float): a list of sample weights for peaks
                (relative intensities) (default: None).
            scoreType (str): an internal score evaluating the clustering
                (default: 'silhouette', see _internal_score(...)).
        Returns:
            predict (list of int): assignments of peaks.
        '''
        max_score = float('-inf')
        predict = []
        for param in list(itertools.product(eps, min_samples)):
            db = DBSCAN(eps=param[0], min_samples=param[1], metric='precomputed')
            predict_tmp = db.fit_predict(self.dist_m_frag, sample_weight=sampleWeight)
            clusterNum = len(set(predict_tmp))
            if (clusterNum>1 and clusterNum<self.max_cluster):
                score = self._internal_score(scoreType, predict_tmp, sampleWeight)
                if (score > max_score):
                    max_score = score
                    predict = predict_tmp
            elif len(set(predict_tmp))==1 and math.isinf(max_score):
                predict = np.zeros(len(predict_tmp), dtype='int')
        if len(predict) == 0:
            raise ValueError("No valid clustering was found for the given range of clusters.")
        else:
            predict = self._minusOne_newCluster(predict)
        return predict

    def _hdbscan(self, min_cluster_size, eps, min_samples, scoreType='silhouette'):
        '''Deconvolution using HDBSCAN (see scikit-learn package).  All
        combinations of the given min_cluster_size, min_samples and eps values
        are tried; the clustering with the highest internal score is kept.
        Parameters:
            min_cluster_size (list of int): values of the minimum number of samples in a group
                for that group to be considered a cluster; groupings smaller
                than this size will be left as noise. 
            eps (list of float): values of a distance threshold. Clusters below this value
                will be merged (cluster_selection_epsilon in HDBSCAN). 
            min_samples (list of int): values of the parameter k used to calculate the distance
                between a point x_p and its k-th nearest neighbor. When None,
                defaults to min_cluster_size. 
            scoreType (str): an internal score evaluating the clustering
                (default: 'silhouette', see _internal_score(...)).
                'silhouette_weighted' is not possible here, because this method uses
                no sample weights.
        Returns:
            predict (list of int): assignments of peaks.
            centroids (numpy array of float): centroids of clusters.
        '''
        max_score = float('-inf')
        predict, centroids = [], []
        for param in list(itertools.product(min_cluster_size, min_samples, eps)):
            clusterer = HDBSCAN(min_cluster_size=param[0],
                                min_samples=param[1],
                                store_centers="centroid",
                                cluster_selection_epsilon=param[2]
                        ).fit(self.int_m_frag)
            predict_tmp = clusterer.labels_
            clusterNum = len(set(predict_tmp))
            if (clusterNum>1 and clusterNum<self.max_cluster):
                score = self._internal_score(scoreType, predict_tmp)
                if (score > max_score):
                    max_score = score
                    predict = predict_tmp
                    # proba = clusterer.probabilities_
                    centroids = clusterer.centroids_
            elif all([i==-1 for i in predict_tmp]) and math.isinf(max_score):
                predict = predict_tmp
                # proba = clusterer.probabilities_
                centroids = clusterer.centroids_
        if len(predict) == 0:
            raise ValueError("No valid clustering was found for the given range of clusters.")
        else:
            predict = self._minusOne_newCluster(predict)
        return predict, centroids
    
    def _getSampleWeight(self):
        '''Use peak intensities as sample weights.
        Returns:
            sw (list of float): sample weights.
        '''
        sw = []
        if (self.FPboundary_decon != -1):
            sw = self.chimera_decon[:self.FPboundary_decon, 1]
        else:
            sw = self.chimera_decon[:, 1]
        return sw      

    def _dist_cluster_peak(self, dist_frag_peak, pred_frag, sample_weight=None):
        '''Calculate the (weighted) average distance between each cluster of
        fragments and each new peak.
        Parameters:
            dist_frag_peak (numpy array of float): distance matrix between
                fragments and new peaks. (The new peaks should be all
                concatenated at the end, not mixed with fragments.)
            pred_frag (list of int): clustering of fragments
            sample_weight (list of float): sample weights of fragments
                (default: None, i.e. unweighted mean).
        Returns:
            dist (numpy array of float): distances matrix between cluster and
                new peaks. column: new peaks, row: clusters
        '''
        cluster_num = len(set(pred_frag))
        peak_num = dist_frag_peak.shape[1]
        dist = np.zeros((cluster_num, peak_num), dtype='float')
        for j in range(peak_num):
            weight_cluster = np.zeros(cluster_num)
            for i in range(len(pred_frag)):
                if sample_weight is None:
                    dist[pred_frag[i], j] += dist_frag_peak[i, j]
                    weight_cluster[pred_frag[i]] += 1
                else:
                    dist[pred_frag[i], j] += sample_weight[i]*dist_frag_peak[i, j]
                    weight_cluster[pred_frag[i]] += sample_weight[i]
            dist[:, j] = dist[:, j]/weight_cluster
        return dist

    def _dist_center_peak(self, centroids, int_m_peak):
        '''Calculate the distances between centroids and new peaks.
        Parameters:
            centroids (numpy array of float): centroids of clusters, one column per
                cluster.
            int_m_peak (numpy array of float): intensity matrix of new peaks.
        Returns:
            dist (numpy array of float): distances matrix between centroids,
                and new peaks. column: new peaks, row: clusters
        '''
        cluster_num = centroids.shape[1]
        x = np.c_[centroids, int_m_peak]
        dist = squareform(pdist(x.T, metric='euclidean'))[:cluster_num, cluster_num:]
        return dist

    def _assign_precursor_maxMatching(self, dist_cluster_precur):
        '''Assign precursors to the existing clustering. Each cluster can
            maximally be assigned by one precursor. The rest precursors will
            stay in their singleton clusters.
        Parameters:
            dist_cluster_precur (numpy array of float): distance matrix
                between clusters and precursors.
        Returns:
            predict (list of int): assignment of precursors.
        '''
        row_ind, col_ind = linear_sum_assignment(dist_cluster_precur)
        assign = {col_ind[i]:row_ind[i] for i in range(len(col_ind))}
        precursors = [i for i in range(dist_cluster_precur.shape[1])]
        predict = []
        for k in precursors:
            if k in col_ind:
                predict.append(assign[k])
            else:
                predict.append(-1)
        # give unassigned precursors new labels
        for j in range(len(predict)):
            if predict[j] == -1:
                predict[j] = np.max(predict) + 1
        return predict

    def _assign_peak_minDist(self, int_m_rest, int_m_frag, pred_frag, sample_weight=None):
        '''Assign new peaks to the existing clusters based on the minimum
            (weighted) averaged distance to all fragments in each cluster.
        Parameters:
            int_m_rest (numpy array of float): intensity matrix of rest
                peaks.
            int_m_frag (numpy array of float): intensity matrix of fragments.
            pred_frag (list of int): clustering of fragments.
            sample_weight (list of float): sample weights of fragments
                (default: None, i.e. unweighted mean).
        Returns:
            predict (list of int): assignment of new peaks.
        '''
        int_rest_template = np.concatenate((int_m_rest, int_m_frag), axis=1)
        dist_restTemplate_square = squareform(pdist(int_rest_template.T, metric='euclidean'))
        rest_template_boundary = int_m_rest.shape[1]
        dist_frag_rest = dist_restTemplate_square[rest_template_boundary:, :rest_template_boundary]
        dist_cluster_rest = self._dist_cluster_peak(dist_frag_rest, pred_frag, sample_weight)
        predict_rest = [np.argmin(dist_cluster_rest[:, j]) for j in range(dist_cluster_rest.shape[1])]
        return predict_rest
    
    def _assign_peak_center(self, int_m_rest, centers):
        '''Assign new peaks to the existing clusters based on the minimum
            distance to the center of cluster.
        Parameters:
            int_m_rest (numpy array of float): intensity matrix of rest
                peaks.
            centers (numpy array of float): centers (centroids/medoids) of all
                clusters.
        Returns:
            predict (list of int): assignment of new peaks
        '''
        dist_cluster_rest = self._dist_center_peak(centers, int_m_rest)
        predict_rest = [np.argmin(dist_cluster_rest[:, j]) for j in range(dist_cluster_rest.shape[1])]
        return predict_rest

    def reconstruct(self, predict, template):
        '''Group the peaks of a spectrum by their labels.
        Parameters:
            predict (list of int): the label of each peak.
            template (numpy array of float): the spectrum (m/z, intensity), one row per
                peak in the order of predict.
        Returns:
            reconstructed (dict): {label: numpy array of the peaks with this label}.
        '''
        reconstructed = {i: [] for i in set(predict)}
        for i in range(len(predict)):
            if len(reconstructed[predict[i]]) == 0:
                reconstructed[predict[i]] = template[i, :].reshape(1, 2)
            else:
                reconstructed[predict[i]] = np.concatenate((reconstructed[predict[i]], template[i, :].reshape(1, 2)), axis=0)
        return reconstructed
    
    def deconvolute(self, method, max_cluster=None, min_cluster=2,
                    sample_weight=False, assign_precursor='weighted_mean_dist',
                    assign_rest='weighted_mean_dist', internal_score='silhouette',
                    random_states=None, params=None,
                    keepRest=False):
        '''The general deconvolution function.
        Parameters:
            method (str): 'SPICA', or one of the methods in ['correlation', 'linearRegression',
                'lassoRegression', 'GMM', 'DBSCAN', 'HDBSCAN', 'kmedoids', 'kmeans', 'kmeans_sw_wDist',
                'kernel_kmeans_cosine', 'kernel_kmeans_laplacian', 'kernel_kmeans_rbf',
                'kernel_kmeans_poly'].  'SPICA' is 'kmeans_sw_wDist' with the settings in
                Workflow.SPICA_SETTINGS: sample_weight, internal_score, assign_precursor and
                assign_rest are taken from there, and params too if it is None.
            max_cluster (int): The maximum number of clusters (an inclusive upper bound). If it is greater than the number
                of fragments, the fragment number - 1 will be the upper
                bound. If None, this upper bound will be estimated
                from both MS1 and MS2 spectra: the number of precursors + 1 (one cluster per precursor
                plus one noise cluster), at most the fragment number - 1. If MS1 was not given, only the
                precursors in the MS2 spectrum falling in the theoretical isolation range are counted
                (not always correct). 
                This argument is ignored for 'correlation', 'linearRegression', and 'lassoRegression'
                (default: None).
            min_cluster (int): The minimum number of clusters (default: 2).
            sample_weight (boolean): If True, the relative intensity (normalized by base peak) of peaks will be used
                as sample weight (default: False).  
            assign_precursor (str): method for assigning precursors. Choose
                one in ['centroid', 'weighted_mean_dist', 'mean_dist'] (default: 'weighted_mean_dist').
                'mean_dist' is like 'weighted_mean_dist', but without sample weights.
                This parameter will not be used for methods 'correlation', 'linearRegression', and 'lassoRegression'.
                'centroid' only works for methods with centroids (GMM, HDBSCAN, k-medoids and k-means), not
                for DBSCAN and kernel k-means.
            assign_rest (str): method for assigning low-intensity peaks.
                Choose one in ['centroid', 'weighted_mean_dist'] (default: 'weighted_mean_dist').
                This parameter will not be used for methods 'correlation', 'linearRegression', and 'lassoRegression'.
                'centroid' can only be used with the method names 'GMM', 'kmedoids', 'kmeans' and
                'HDBSCAN' (e.g. not with 'kmeans_sw_wDist').
            internal_score (str): Internal evaluation score for clustering
                (default: 'silhouette', see _internal_score(...)).
            random_states (list of int): random seeds used for randomized algorithms, except for 'DBSCAN', 'HDBSCAN', 
                'correlation', 'linearRegression', 'lassoRegression' (default: None, i.e. random
                states are drawn, see _check_seeds_and_runs(...)).
            params (dict): parameters of the methods, with the keys of method_settings.params
                (e.g. 'tol', 'max_iter', 'alpha', 'eps').  Required for all methods except
                'correlation' and 'linearRegression' (default: None).
            keepRest (boolean): Peaks filtered by 'template_int_thres' that was set in preprocess() will be first excluded
                from the clustering, and then assigned to the existing clusters later. This parameter will not be used,
                if template_int_thres is None or equal to noiseLevel2. In correlation and regression based methods, this
                parameter will be ignored and the preprocessed chimeric spectrum will be used (default: False).
        Returns:
            predict (list of int): cluster label of each peak in the processed chimeric spectrum,
                sorted by m/z (only the template peaks, if keepRest is False).
            self.recon (dict): reconstructed spectra, {cluster label: numpy array with columns m/z, intensity}.
            duration (float): running time of the deconvolution in seconds (without preprocessing and
                without the final check of the labels).
        '''
        
        def check_max_min_cluster(max_cluster, min_cluster, frag_num):
            '''Check the settings of max_cluster and min_cluster.
            Parameters:
                max_cluster (int): maximum number of clusters.
                min_cluster (int): minimum number of clusters.
                frag_num (int): number of fragments.
            '''
            if min_cluster is None or not isinstance(min_cluster, int):
                raise ValueError("The argument min_cluster should not be None and be an integer.")
            if min_cluster <= 1:
                raise ValueError("The argument min_cluster should be greater than 1.")
            if max_cluster is not None:
                if not isinstance(max_cluster, int):
                    raise ValueError("The argument max_cluster should be an integer.") 
                if max_cluster < min_cluster:
                    raise ValueError("The argument max_cluster should be greater than or equal to min_cluster (default: 2).")
            if frag_num <= min_cluster:
                raise ValueError("The fragment number in the chimeric (template) spectrum is less or equal to the minimum cluster" \
                    " number " + str(min_cluster) + ". Please reset either the intensity threshold for" \
                    " deconvolution or the minimum cluster number.")
                
        if method == 'SPICA':
            # SPICA = weighted k-means with the settings of the paper (Workflow.SPICA_SETTINGS)
            method = 'kmeans_sw_wDist'
            sample_weight = Workflow.SPICA_SETTINGS['sample_weight']
            internal_score = Workflow.SPICA_SETTINGS['internal_score']
            assign_precursor = Workflow.SPICA_SETTINGS['assign_precursor']
            assign_rest = Workflow.SPICA_SETTINGS['assign_rest']
            if params is None:
                params = Workflow.SPICA_SETTINGS['params']
        # Note: The preprocessing step runs outside of this function
        frag_num = 0
        # Checking settings for clustering-based methods
        if method not in ['linearRegression', 'lassoRegression', 'correlation']:
            # check the setting of assign_precursor and assign_rest
            if assign_rest == 'centroid' and method not in ['HDBSCAN', 'GMM', 'kmeans', 'kmedoids']:
                raise ValueError("Current method cannot use centroid to assign precursor and low-intensity peaks.")
            
            if self.FPboundary_decon != -1:
                frag_num = self.FPboundary_decon
            else:
                frag_num = self.chimera_decon.shape[0]
            
            # set min. and max. number of clusters
            check_max_min_cluster(max_cluster, min_cluster, frag_num)
            self.min_cluster = min_cluster
            if max_cluster is not None:
                # exclusive upper bound for range()
                self.max_cluster = min(max_cluster + 1, frag_num)
            else:
                # max number of clusters = number of precursors in MS1 + noise
                self.max_cluster = len(self.precursors)+2 if len(self.precursors)+2 <= frag_num else frag_num
            if self.max_cluster <= self.min_cluster:
                raise ValueError(f"No number of clusters to try: min_cluster is {self.min_cluster}, but at most "
                    f"{self.max_cluster - 1} clusters are allowed ({len(self.precursors)} precursors found, "
                    f"{frag_num} fragments). Please reset max_cluster and min_cluster, or use MS1 spectra to estimate" \
                    " the max_cluster, if they were not given.")

        self.recon = dict()
        predict = []
        duration = 0
        for h in range(1):
            start = timer()
            if method in ['linearRegression', 'lassoRegression', 'correlation']:
                if self.FPboundary_processed == -1 or self.chimera_processed.shape[0]-self.FPboundary_processed < 2:
                    raise Exception("Less than two precursors are found in the MS2. The correltion- and regression-based algorithms" \
                            "cannot be applied here.")
                int_m = self.standardize(self.getIntensityFromScans(self.chimera_processed[:, 0]))
                int_m_precur = int_m[:, self.FPboundary_processed:]
                int_m_frag = int_m[:, :self.FPboundary_processed]
                if method == 'linearRegression':
                    predict = self._linearRegression_precur(int_m_precur, int_m_frag)
                elif method == 'lassoRegression':
                    predict = self._lassoRegression_precur(int_m_precur, int_m_frag, params['alpha'])
                elif method == 'correlation':
                    predict = self._corr_precur(int_m_frag, int_m_precur)
                self.recon = self.reconstruct(predict, self.chimera_processed)
            else:
                # Preparing intensity, distance matrices
                int_m = self.standardize(self.getIntensityFromScans(self.chimera_processed[:, 0]))
                int_m_precur, int_m_fragInRest = [], []
                dist_m, dist_frag_precur, dist_frag_rest = [], [], []
                int_m_template = int_m[:, self.template_processed_id]
                if self.FPboundary_decon != -1:
                    self.int_m_frag = int_m_template[:, :self.FPboundary_decon].T
                else:
                    self.int_m_frag = int_m_template.T
                if 'kernel_kmeans' not in method:
                    dist_m = squareform(pdist(int_m.T, metric='euclidean'))
                    dist_m_template = dist_m[self.template_processed_id, :][:, self.template_processed_id]
                    if self.FPboundary_decon != -1:
                        self.dist_m_frag = dist_m_template[:self.FPboundary_decon, :self.FPboundary_decon]
                    else:
                        self.dist_m_frag = dist_m_template
                    if keepRest and self.template_int_thres > self.noiseLevel2:
                        int_m_rest = int_m[:, self.rest_processed_id] if len(self.rest_processed_id)>0 else []
                        if self.FPboundary_processed != -1:
                            if assign_precursor == 'centroid':
                                int_m_precur = int_m[:, self.FPboundary_processed:]
                            if self.FPboundary_decon != -1:
                                dist_frag_precur = dist_m[self.template_processed_id, :][:self.FPboundary_decon, :][:, self.FPboundary_processed:]
                            else:
                                dist_frag_precur = dist_m[self.template_processed_id, :][:, self.FPboundary_processed:]
                        if self.FPboundary_rest != -1:
                            int_m_fragInRest = int_m_rest[:, :self.FPboundary_rest]
                        else:
                            int_m_fragInRest = int_m_rest
                    elif self.FPboundary_decon != -1:
                        if assign_precursor == 'centroid':
                            int_m_precur = int_m_template[:, self.FPboundary_decon:]
                        dist_frag_precur = dist_m_template[:self.FPboundary_decon, self.FPboundary_decon:]

                centroids = []
                best_param = None            
                # sample weight
                sw = self._getSampleWeight() if sample_weight is True else None

                if 'kmeans' in method:
                    if 'kernel_kmeans' in method:
                        kernel = method.split('_')[2]
                        decon_kk = Decon_kernelKmeans(self.int_m_frag.T, self.min_cluster, self.max_cluster, sw, tol=params['tol'], max_iter=params['max_iter'])
                        paramGrid = decon_kk.getParamGrid(kernel, params[kernel])
                        predict, best_param = decon_kk.deconvolute_kernel_kmeans(kernel, paramGrid, internal_score, random_states)
                        # generate kernel dist. matrix between fragment and precursor and calculate weighted dist. between precursors and clusters
                        decon_kk2 = Decon_kernelKmeans(int_m, self.min_cluster, self.max_cluster, sw)
                        K2 = decon_kk2.getKernel(kernel, best_param['kernel_param'])
                        dist_frag = decon_kk2.getKernelDist(K2)[self.template_processed_id, :]
                        if self.FPboundary_decon != -1:
                            dist_frag = dist_frag[:self.FPboundary_decon, :]
                        if keepRest and self.template_int_thres > self.noiseLevel2:
                            if self.FPboundary_processed != -1:
                                dist_frag_precur = dist_frag[:, self.FPboundary_processed:]
                            if len(self.rest_processed_id) > 0:
                                if self.FPboundary_rest != -1:
                                    dist_frag_rest = dist_frag[:, self.rest_processed_id][:, :self.FPboundary_rest]
                                else:
                                    dist_frag_rest = dist_frag[:, self.rest_processed_id]
                        elif self.FPboundary_decon != -1:
                            dist_frag_precur = dist_frag[:, self.template_processed_id][:, self.FPboundary_decon:]
                    else:
                        predict, centroids, _ = self._kmeans(random_states, sw, internal_score, tol=params['tol'], max_iter=params['max_iter'])
                elif 'kmedoids' in method:
                    predict, centroids = self._kmedoids(random_states, scoreType=internal_score, max_iter=params['max_iter'])
                elif method == 'DBSCAN':
                    predict = self._dbscan(params['eps'], params['min_samples'], scoreType=internal_score)
                elif method == 'HDBSCAN':
                    predict, centroids = self._hdbscan(params['min_cluster_size'], params['eps'], params['min_samples'], internal_score)
                elif method == 'GMM':
                    predict, centroids = self._gmm(random_states, internal_score, tol=params['tol'], max_iter=params['max_iter'])
                else:
                    raise ValueError('The deconvolution method is not found.')
            
                if len(predict) == 0:
                    raise ValueError("No valid clustering was found for the given range of clusters.")
            
                # assign rest peaks to the existing clusters
                predict_rest_frag = []
                # print(f"int_m_fragInRest={int_m_fragInRest.shape}, FPboundary_rest={self.FPboundary_rest}, all_rest={int_m_rest.shape}, all={int_m.shape}")
                if len(int_m_fragInRest) > 0:
                    if assign_rest == "weighted_mean_dist":
                        predict_rest_frag = self._assign_peak_minDist(int_m_fragInRest, self.int_m_frag.T, predict, sw)
                    elif assign_rest == "centroid":
                        num_labels = len(set(predict))
                        if num_labels > 1:
                            predict_rest_frag = self._assign_peak_center(int_m_fragInRest, centroids.T)
                        elif num_labels == 1:
                            predict_rest_frag = [predict[0]] * int_m_fragInRest.shape[1]
                    else:
                        raise ValueError('Unknown method for assigning low-intensity peaks.')
                elif len(dist_frag_rest) > 0:
                    # kernel kmeans
                    dist_cluster_rest = self._dist_cluster_peak(dist_frag_rest, predict, sw)
                    predict_rest_frag = [np.argmin(dist_cluster_rest[:, j]) for j in range(dist_cluster_rest.shape[1])]
            
                # assign precursors to the existing clusters (not including rest peaks)
                predict_precur = []
                if len(dist_frag_precur) > 0:
                    dist_cluster_precur = []
                    if assign_precursor == 'weighted_mean_dist':
                        dist_cluster_precur = self._dist_cluster_peak(dist_frag_precur, predict, sw)
                    elif assign_precursor == 'mean_dist':
                        dist_cluster_precur = self._dist_cluster_peak(dist_frag_precur, predict)
                    elif assign_precursor == 'centroid':
                        dist_cluster_precur = self._dist_center_peak(centroids.T, int_m_precur)
                    else:
                        raise ValueError('Unknown method for precursor assignment.')
                    predict_precur = self._assign_precursor_maxMatching(dist_cluster_precur)
                # combine the template and the rest peaks, if keepRest is True
                recon_fragTemp, recon_precur, recon_rest = dict(), dict(), dict()
                if self.FPboundary_decon != -1:
                    recon_fragTemp = self.reconstruct(predict, self.chimera_decon[:self.FPboundary_decon, :])
                else:
                    recon_fragTemp = self.reconstruct(predict, self.chimera_decon)
                if keepRest:
                    if self.FPboundary_processed != -1:
                        recon_precur = self.reconstruct(predict_precur, self.chimera_processed[self.FPboundary_processed:, :])
                    if self.FPboundary_rest != -1:
                        recon_rest = self.reconstruct(predict_rest_frag, self.chimera_rest[:self.FPboundary_rest, :])
                    else:
                        recon_rest = self.reconstruct(predict_rest_frag, self.chimera_rest)
                elif self.FPboundary_decon != -1:
                    recon_precur = self.reconstruct(predict_precur, self.chimera_decon[self.FPboundary_decon:, :])
            
                # reconstruct individual spectra
                fragTemp_labels = list(recon_fragTemp.keys())
                rest_labels = list(recon_rest.keys()) if recon_rest else []
                precur_labels = list(recon_precur.keys()) if recon_precur else []
                cluster_labels = list(set(fragTemp_labels).union(set(precur_labels)))
                temp = []
                for l in cluster_labels:
                    tmp = []
                    if l in fragTemp_labels:
                        tmp = np.copy(recon_fragTemp[l])
                        if l in rest_labels:
                            tmp = np.concatenate((tmp, recon_rest[l]), axis=0)
                        if l in precur_labels:
                            tmp = np.concatenate((tmp, recon_precur[l]), axis=0)
                    else:
                        tmp = np.copy(recon_precur[l])
                    self.recon[l] = tmp[tmp[:, 0].argsort(), :]
                    label_col = np.repeat([l], self.recon[l].shape[0])[:, np.newaxis]
                    if len(temp) == 0:
                        temp = np.concatenate((self.recon[l], label_col), axis=1)
                    else:
                        tmp = np.concatenate((self.recon[l], label_col), axis=1)
                        temp = np.concatenate((temp, tmp), axis=0)
                temp = temp[temp[:, 0].argsort()]
                predict = list(temp[:, 2].astype(int))
            end = timer()
            duration = end - start
            # every peak must get exactly one label, otherwise labels shift in the evaluation (checked outside the timing)
            if method not in ['linearRegression', 'lassoRegression', 'correlation']:
                n_expected = self.chimera_processed.shape[0] if keepRest else self.chimera_decon.shape[0]
                if len(predict) != n_expected:
                    raise ValueError(f"{n_expected - len(predict)} peak(s) lost when combining clusters.")
        return predict, self.recon, duration

# if __name__ == '__main__':
