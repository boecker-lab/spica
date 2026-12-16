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

"""Map the merged reference spectra at NCE 35 and 65 to the annotated peaks of the fragmentation
trees, and mark the annotated peaks that are also in the blank.

usage (in project/ref_preprocessing/; step 4 of getAnnoRef_workflow.md):
    python3 mapRefWithAnnotation.py sirius_merged_ref.csv mergedSpecFromTree_ref.csv <output file>

Input:
    sirius_merged_ref.csv (output of siriusMsToList.py): reference spectrum of each compound at
        each NCE, merged by SIRIUS
    mergedSpecFromTree_ref.csv (output of specJson.py): annotated peaks of each fragmentation tree
        (theo. m/z, rel. intensity, molecular formula, ionization)
    blank files named in source/MTBLS13066/testIsobars_pos.csv (read by cms_data.loadRef_blanks)
Output: one block per reference spectrum of the compounds used in the mixtures (see UNUSED),
    starting with its ID (e.g. 194A_35), then one line per annotated peak found in the reference
    spectrum:
    theo. m/z, ref. intensity, molecular formula, ionization, blank m/z (0: not in the blank)
    To remove a peak by hand, add "N" as 6th column (see cms_data.loadAnnoRef).
"""
import csv
import os
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).parent.parent))
from src import utils
from src import preprocessing as pre
from src import cms_data as CMSdata

DEV = 10  # ppm, see utils.massDeviation_modified
# Compounds in sirius_merged_ref.csv that are in no mixture of
# source/MTBLS13066/mix_pos_selected.csv
# (342D also has no fragmentation tree)
UNUSED = ['194E', '302A', '302F', '342D']


def loadMergedSpectra(i_path):
    """Load the merged reference spectra (output of siriusMsToList.py).
    Parameters:
        i_path (str): path of sirius_merged_ref.csv.
    Returns:
        (dict): {'194A_35': numpy array of (m/z, intensity), ...}.
    """
    d = dict()
    name = None
    with open(i_path, 'r') as csv_file:
        for l in csv.reader(csv_file, delimiter='\t'):
            if len(l) == 2:
                d[name].append([float(l[0]), float(l[1])])
            elif len(l) == 1:
                name = l[0]
                d[name] = []
    return {k: np.array(v) for k, v in d.items()}


def loadAnnotatedTrees(i_path):
    """Load the annotated peaks of the fragmentation trees (output of specJson.py).
    Parameters:
        i_path (str): path of mergedSpecFromTree_ref.csv.
    Returns:
        (dict): {'194A': {'spectrum': numpy array of (theo. m/z, rel. intensity),
            'annotation': [formula, ...], 'ionization': [ion, ...]}, ...}.
    """
    d = dict()
    name = None
    with open(i_path, 'r') as csv_file:
        for l in csv.reader(csv_file, delimiter='\t'):
            if len(l) >= 4:
                d[name]['spectrum'].append([float(l[0]), float(l[1])])
                d[name]['annotation'].append(l[2])
                d[name]['ionization'].append(l[3])
            elif len(l) == 1:
                name = l[0]
                d[name] = {'spectrum': [], 'annotation': [], 'ionization': []}
    for k in d:
        d[k]['spectrum'] = np.array(d[k]['spectrum'])
    return d


def loadBlank(path):
    """Load a blank spectrum written by blank_processing.py.
    Parameters:
        path (str): path of the blank file.
    Returns:
        (numpy array of float): blank peaks (m/z, intensity), sorted by m/z; empty if the file
            is empty (342 at NCE 65).
    """
    if os.path.getsize(path) == 0:
        return np.zeros((0, 2))
    return np.genfromtxt(path, delimiter='\t').reshape(-1, 2)


merged = loadMergedSpectra(sys.argv[1])
trees = loadAnnotatedTrees(sys.argv[2])
data = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, DEV)
data.loadRef_blanks()

with open(sys.argv[3], 'w') as o_file:
    for ID in sorted(merged):
        if ID[:4] in UNUSED:
            continue
        tree = trees[ID[:4]]
        # Merge peaks within 10 ppm (intensities are summed) and normalize to the base peak
        ref = pre.mergeSmallNeighbor(merged[ID], DEV)
        ref[:, 1] = ref[:, 1]/np.max(ref[:, 1])
        # Annotated peaks found in the reference spectrum at this NCE (one-to-one matching)
        i_tree, i_ref = utils.spectrumAlignment(tree['spectrum'], ref, DEV,
                                                            'sumIntDev', 'index')
        matched = np.c_[tree['spectrum'][i_tree, 0], ref[i_ref, 1]]  # theo. m/z, ref. intensity
        # Blank m/z of the matched peaks (0: not in the blank)
        blank_mz = np.zeros(len(i_tree))
        blank = loadBlank(data.blankRef[ID[:3]][ID[-2:]])
        if len(blank) > 0:
            i_matched, i_blank = utils.spectrumAlignment(matched, blank, DEV,
                                                                     'sumIntDev', 'index')
            blank_mz[i_matched] = blank[i_blank, 0]
        o_file.write(ID+"\n")
        for n, i in enumerate(i_tree):
            o_file.write("\t".join([str(matched[n, 0]), str(matched[n, 1]), tree['annotation'][i],
                                    tree['ionization'][i], str(blank_mz[n])])+"\n")
