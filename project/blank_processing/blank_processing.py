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

# Averaged blank spectra (Orbitrap Elite): average the MS2 scans of a blank measurement at each
# NCE and keep the peaks above a noise level relative to the mean TIC; see README.md in this
# folder.  The blank files used in the paper are in Data/avg_blanks/orbi_elite/.  We chose the
# noise level of each blank manually from plots of its scans with different thresholds
# (plotSpectraWithHline); the chosen levels are written in blank_info.csv (0.3 % for all blanks).
# Set i_file, mass, target_dir and ms2NoiseLevel (one value per NCE) at the end of the script;
# the paths there are examples.
# Writes: <target_dir>blank_<mass>_<NCE>.csv (m/z, absolute intensity; tab-separated) and shows
#   a plot of each averaged blank.
# example: python3 blank_processing.py
import numpy as np
import sys
import matplotlib.colors as mcolors
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import msExperiment as cms
from src import preprocessing as pre
from src import utils


def getAvgBlank(mzML, MSLevel, int_thres, dev, o_file, nce=None, scanNum=None):
    '''Average the scans of a blank measurement and keep the peaks with an intensity of at least
    int_thres times the mean TIC of these scans (step 2 of README.md); show the result (relative
    to the TIC) and save it.
    Parameters:
        mzML (str): path of the blank mzML file.
        MSLevel (int): 1 or 2, the scans to average if scanNum is None.
        int_thres (float): noise level relative to the mean TIC, e.g. 0.003.
        dev (float): mass deviation (ppm) for averaging (see preprocessing.averageSpectra).
        o_file (str): output path: m/z and absolute intensity, tab-separated, no header.
        nce (float): collision energy of the MS2 scans to average; required for MS2 scans
            (default: None).
        scanNum (list of int): scans to use (default: None, i.e. all scans of MSLevel).
    Raises a ValueError if the NCE is missing for MS2 scans or if no scan is left.
    '''
    exp = cms.MSExperiment()
    exp.readMzMLScan(mzML)
    if (scanNum is None): 
        if (MSLevel==1):
            scanNum = list(exp.getMs1Scans().keys())
        elif (MSLevel==2):
            scanNum = list(exp.getMs2Scans().keys())
    picked_num = []
    for k in scanNum:
        if (exp.getMSLevel(k)==2 and nce is None):
            raise ValueError("Please specify the NCE, when you want to merge the MS2 spectra. ")
        if (exp.getMSLevel(k)==1 or exp.getCollisionEnergy(k)==nce):
            picked_num.append(k)
    if len(picked_num)==0:
        raise ValueError("No spectra will be averaged. Please check the input, e.g., NCE, again.")
    spectra = pre.averageSpectra(list(exp.getPeakLists(picked_num).values()), dev)
    # keep peaks >= int_thres of the mean TIC of the averaged scans (as in the saved blank files)
    tic = np.mean([exp.getTotalIonCurrent(k) for k in picked_num])
    o_blank = pre.removeGroundNoise_notNorm(spectra, tic, int_thres)
    # plot relative to the TIC (as the threshold); automatic y ticks
    utils.plotSpectrum(np.c_[o_blank[:, 0], o_blank[:, 1]/tic], 'original', width=15, height=7.5,
                       yticks_percent=False)
    np.savetxt(o_file, o_blank, delimiter='\t')


def plotSpectraWithHline(mzML, MSLevel, NCEs, hlines, colors, o_dir, ylim=None):
    '''Plot each scan of a blank measurement relative to its TIC, with horizontal lines at
    candidate noise levels, to choose the noise level (step 1 of README.md).  MS1: the MS1 scans
    among scans 30 to 39; MS2: all MS2 scans at the given NCEs.
    Parameters:
        mzML (str): path of the blank mzML file.
        MSLevel (int): 1 or 2.
        NCEs (list of float): collision energies of the MS2 scans to plot.
        hlines (list of float): heights of the horizontal lines (relative to the TIC).
        colors (list of str): colors of the lines.
        o_dir (str): output folder (ends with /); files ms<level>_<scan>[_<NCE>].png.
        ylim (tuple of float): limits of the y-axis (default: None, i.e. from 0 to the highest
            relative intensity of the first plotted scan, then kept for all scans).
    '''
    exp = cms.MSExperiment()
    exp.readMzMLScan(mzML)
    scanNum = []
    if (MSLevel==1):
        # only MS1 scans (in blank files with both levels, MS1 and MS2 scans alternate)
        scanNum = [k for k in range(30, 40) if exp.getMSLevel(k) == 1]
    elif (MSLevel==2):
        scanNum = list(exp.getMs2Scans().keys())
    for k in scanNum:
        if (MSLevel==2 and exp.getCollisionEnergy(k) in NCEs) or MSLevel==1:
            spectrum = exp.getPeakList(k)
            spectrum[:, 1] = spectrum[:, 1]/exp.getTotalIonCurrent(k)
            filename = "ms"+str(MSLevel)+"_"+str(k)
            if (MSLevel==2):
                filename = filename + "_" + str(exp.getCollisionEnergy(k))
            if (ylim is None):
                ylim = (0, np.max(spectrum[:, 1]))
            utils.plotSpectrum(spectrum, 'original', ylim=ylim, hline=hlines, color=colors,
                    width=15, height=7.5, title='MS '+str(MSLevel), o_file=o_dir+filename+".png",
                    yticks_percent=False)
    

# Visualize all blank spectra with different relative intensity thresholds and decide the
# suitable one

# Example code:
target_dir = "/home/witta/forClaude/project/blank_processing/test/"
hlines = [round(i*0.001, 4) for i in range(2, 7)]
colors = list(mcolors.TABLEAU_COLORS.values())

# Output averaged blank files
i_file = "/home/witta/forClaude/Data/mix/pos/orbi_elite/single_nce/194/194_blank1.mzML"
mass = '194'

dev = 3
NCEs = [35, 65]

# For visualization
# plotSpectraWithHline(i_file, 2,  NCEs, hlines, colors, target_dir, ylim=[0,
#                                                                         0.1])
# Noise level per NCE, chosen manually from the plots of plotSpectraWithHline above; the levels
# of all blanks are written in blank_info.csv
ms2NoiseLevel = [0.003, 0.003]

# MS2
for i in range(len(NCEs)):
    getAvgBlank(i_file, 2, ms2NoiseLevel[i], dev,
                target_dir+"blank_"+mass+"_"+str(NCEs[i])+".csv", nce=NCEs[i])

