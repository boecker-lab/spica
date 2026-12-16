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
import utils


def mergeSmallNeighbor(pl, dev):
    '''Merge neighboring peaks of one spectrum.  Starting with the most intense peak, all
    peaks within dev of it are merged into it: it keeps its m/z, the intensities are
    summed.  Used for the reference spectra (ref_preprocessing/mapRefWithAnnotation.py).
    Parameters:
        pl (numpy array of float): a spectrum (m/z, intensity), sorted by m/z (the indices
            of utils.matchedRange(...) are taken from pl and used for the sorted copy).
        dev (float): mass deviation (ppm) for merging.
    Returns:
        (numpy array of float): the merged spectrum, sorted by m/z.
    '''
    merged = np.array([], float)
    sortedMz = utils.sortTable(pl, 0)
    status = [False] * np.shape(pl)[0]
    sortedInt = sorted(((intensity, i) for i, intensity in enumerate(sortedMz[:, 1])), reverse=True)
    for current in sortedInt:
        if not status[current[1]]:
            ran = utils.matchedRange(pl, current[1], dev)
            mergedInt = 0
            for j in range(ran[0],ran[1]):
                if not status[j]:
                    mergedInt = mergedInt + sortedMz[j,1]
                    status[j] = True
            if np.shape(merged)[0] > 0:
                merged = np.r_[merged, [[sortedMz[current[1],0], mergedInt]]]
            else:
                merged = [[sortedMz[current[1],0], mergedInt]]
    if len(merged) > 1:
        merged = utils.sortTable(merged, col=0)
    return np.array(merged)

def removeGroundNoise_notNorm(spectrum, maxInt, threshold):
    '''Remove peaks whose intensity relative to maxInt is below threshold; the
    intensities themselves are not normalized.
    Parameters:
        spectrum (numpy array of float): a spectrum (m/z, intensity).
        maxInt (float): the reference intensity, e.g. the base peak or the TIC.
        threshold (float): relative intensity threshold, e.g. 0.003.
    Returns:
        (numpy array of float): the peaks with intensity/maxInt >= threshold.
    '''
    return spectrum[np.where(spectrum[:,1]/maxInt>=threshold)[0],:]

def mergeSpectra(spectra, dev):
    '''Merge spectra into one.  The peaks of all spectra are pooled; starting with the most
    intense peak, all peaks within dev of it are merged into it (it keeps its m/z, the
    intensities are summed).
    NOTE: Peaks closer than dev are merged also within one spectrum, so two real precursors
    closer than dev become one peak.
    Parameters:
        spectra (list of numpy array of float): spectra (m/z, intensity).
        dev (float): mass deviation (ppm) for merging.
    Returns:
        filtered (numpy array of float): the merged spectrum (summed intensities), sorted
            by m/z.
    '''
    mergedMS2 = np.array([])
    for spectrum in spectra:
        if len(mergedMS2) == 0:
            mergedMS2 = spectrum
        else:
            mergedMS2 = np.vstack((mergedMS2, spectrum))
    size = np.shape(mergedMS2)[0]
    sortedMS2_int = mergedMS2[mergedMS2[:,1].argsort()[::-1]]
    sortedMS2_int = np.c_[np.array(range(0, size, 1), dtype='int').reshape(size, 1), sortedMS2_int]
    sortedMS2_mz = sortedMS2_int[sortedMS2_int[:,1].argsort()]
    sortedMS2_int = np.c_[sortedMS2_int, np.zeros(size).reshape(size, 1)]
    # 4th column: 0="not checked", -1="deleted", 1="kept"
    for i in range(size):
        if sortedMS2_int[i, 3] == 0:
            allMatched = utils.findPeaks(sortedMS2_mz[:,1:3], [sortedMS2_int[i, 1]], dev, 'all')[0]
            iInSortInt = np.int_(sortedMS2_mz[allMatched, 0])
            for j in iInSortInt:
                if i != j and sortedMS2_int[j, 2] != 0:
                    sortedMS2_int[j, 3] = -1
                    sortedMS2_int[i, 2] = sortedMS2_int[i, 2] + sortedMS2_int[j, 2]
                    sortedMS2_int[j, 2] = 0 # To avoid, that one intensity is used twice.
            sortedMS2_int[i, 3] = 1
    filtered = sortedMS2_int[sortedMS2_int[:,3]==1, :][:,1:3]
    filtered = filtered[filtered[:,0].argsort()]
    # utils.mirrorPlot(mergedMS2, filtered, 'blue', 'orange', 'stacked', 'merged')
    return filtered 

def averageSpectra(spectra, dev):
    '''Average spectra: merge them with mergeSpectra(...) and divide the summed
    intensities by the number of spectra.
    Parameters:
        spectra (list of numpy array of float): spectra (m/z, intensity).
        dev (float): mass deviation (ppm) for merging.
    Returns:
        merged (numpy array of float): the averaged spectrum, sorted by m/z.
    '''
    merged = mergeSpectra(spectra, dev)
    merged[:,1] = merged[:,1]/len(spectra)
    return merged

def removeBlank(spectrum, blank, dev):
    '''Remove blank peaks from a spectrum: every peak within dev of a blank peak is removed.
    Parameters:
        spectrum (numpy array of float): a spectrum (m/z, intensity), sorted by m/z.
        blank (numpy array of float): the (averaged) blank spectrum (m/z, intensity).
        dev (float): mass deviation (ppm).
    Returns:
        (numpy array of float): the spectrum without the blank peaks (unchanged if the
            blank or the spectrum is empty).
    '''
    if len(blank)>0 and len(spectrum)>0:
        blank_pos = utils.findPeaks(spectrum, list(blank[:,0]), dev, 'all')
        toDelete = set()
        for i in range(len(blank_pos)):
            if blank_pos[i][0] != -1:
                toDelete = toDelete.union(set(blank_pos[i]))
        toDelete = sorted(list(toDelete), reverse=True)
        return np.delete(spectrum, toDelete, axis=0)
    else:
        return spectrum
