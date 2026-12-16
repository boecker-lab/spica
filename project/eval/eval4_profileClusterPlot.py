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

# Intensity profiles of the peaks colored by cluster, one plot per mixture (SI, from the first
# row = first repetition of each mixture in the label file).
# Reads: a label file of eval_clusterLabel.py, the measurements and the reference spectra.
# Writes: <results folder of the label file>/profileCluster_<label file name>/.
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval4_profileClusterPlot.py [i_path]
# [i_path]: e.g., results/elite/int_thres_0_008/decon/DBSCAN_elite.csv
import numpy as np
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import utils
from src import cms_data as CMSdata
from src.workflow import Workflow
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib as mpl
import csv


def plotRatioProfile(matrix, chimera, solution, predict, labels, title, o_path=None):
    '''Plot the intensity profiles of the peaks of a profile spectrum (each normalized to its
    maximum) twice: colored by the ground truth (upper panel) and by the predicted cluster (lower
    panel).  The transparency of each line follows the relative intensity of the peak in the
    profile spectrum (color bar).
    Parameters:
        matrix (numpy array of float): intensity matrix (scans x peaks).
        chimera (numpy array of float): the profile spectrum (m/z, relative intensity), one row
            per column of matrix.
        solution (list of int): ground truth per peak, index into labels: 0 unknown, 1 and 2
            the two compounds, -1 shared.
        predict (list of int): predicted cluster per peak ([] gives one 'unknown' color).
        labels (list of str): ['unknown', compound A, compound B, 'shared'].
        title (str): title of the figure.
        o_path (str): output path (default: None, i.e. show the plot).
    '''
    fig, (ax1, ax2) = plt.subplots(2, figsize=(17, 12))
    x = [i for i in range(matrix.shape[0])]
    tableau_colors = mcolors.TABLEAU_COLORS
    colors = [tableau_colors[c] for c in ["tab:orange", "tab:blue", "tab:green", "tab:purple", "tab:brown", "tab:gray", "tab:olive", "tab:pink", "tab:cyan", "tab:red"]]
    colors_ref = [mcolors.BASE_COLORS['k']] + [tableau_colors[c] for c in ["tab:blue", "tab:orange", "tab:red"]]
    for i in range(matrix.shape[1]):
        tmp = matrix[:, i]
        intensities = list(tmp)
        ax1.plot(x, intensities/max(intensities), color=colors_ref[solution[i]], label=labels[solution[i]], linewidth=2)
        if len(predict)>0:
            ax2.plot(x, intensities/max(intensities), color=colors[predict[i]], label="cluster "+str(predict[i]), linewidth=2)
        else:
            ax2.plot(x, intensities/max(intensities), color='black', label="unknown", linewidth=2)
    # labels for solution
    label_uni_sol = set(solution[:matrix.shape[1]])
    handles_old, labels_old = ax1.get_legend_handles_labels()
    pos = [list(solution).index(l) for l in label_uni_sol]
    labels_new = [labels_old[p] for p in pos]
    handles_new = [handles_old[p] for p in pos]
    ax1.legend(handles_new, labels_new, loc='upper left', ncol=1, fontsize=18, bbox_to_anchor=(1, 1))
    ax1.tick_params(labelsize=18)
    ax1.set_yticks([1, 0.8, 0.6, 0.4, 0.2, 0], labels=["100", "80", "60", "40", "20", "0"])
    ax1.set_title("Ground truth", fontsize=18)
    ax1.set_xlabel("MS/MS scan", fontsize=18)
    ax1.set_ylabel("Normalized intensity", fontsize=18)
    # labels for prediction
    if len(predict)>0:
        label_uni_pred = set(predict)
        handles_old, labels_old = ax2.get_legend_handles_labels()
        pos = [list(predict).index(l) for l in label_uni_pred]
        labels_new = [labels_old[p] for p in pos]
        handles_new = [handles_old[p] for p in pos]
        ax2.legend(handles_new, labels_new, loc='upper left', ncol=1, fontsize=18, bbox_to_anchor=(1, 1))
    else:
        handles_old, _ = ax2.get_legend_handles_labels()
        ax2.legend([handles_old[0]], ['unknown'], loc='upper left', fontsize=18)
    ax2.set_yticks([1, 0.8, 0.6, 0.4, 0.2, 0], labels=["100", "80", "60", "40", "20", "0"])
    ax2.tick_params(labelsize=18)
    ax2.set_title("Prediction", fontsize=18)
    ax2.set_xlabel("MS/MS scan", fontsize=18)
    ax2.set_ylabel("Normalized intensity", fontsize=18)
    
    # set line alpha
    lh1, _ = ax1.get_legend_handles_labels()
    lh2, _ = ax2.get_legend_handles_labels()
    for h in range(len(predict)):
        alpha = 0.05
        chimera_int = chimera[h, 1]
        if chimera_int >= 0.008 and chimera_int <= 0.01:
            alpha = 0.15
        elif chimera_int > 0.01 and chimera_int <= 0.05:
            alpha = 0.3
        elif chimera_int > 0.05 and chimera_int <= 0.1:
            alpha = 0.5
        elif chimera_int > 0.1 and chimera_int <= 0.5:
            alpha = 0.7
        elif chimera_int > 0.5:
            alpha = 1
        lh1[h].set_alpha(alpha)
        lh2[h].set_alpha(alpha)

    cax = fig.add_axes([0.88, 0.56, 0.01, 0.25])
    cmap = mpl.colors.ListedColormap(['0.95', '0.85', '0.7', '0.5', '0.3', '0'])
    bounds = [0.3, 0.8, 1, 5, 10, 50, 100]
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    cb3 = mpl.colorbar.ColorbarBase(cax, cmap=cmap,
                                    norm=norm,
                                    boundaries=bounds,
                                    ticks=bounds,
                                    spacing='uniform',
                                    orientation='vertical')
    cb3.set_ticklabels(["0.3", "0.8", "1", "5", "10", "50", "100"])
    cb3.ax.tick_params(labelsize=14)
    cb3.set_label('Relative intensity', fontsize=18, labelpad=19, rotation=270)
    plt.suptitle(title, fontsize=20)
    plt.subplots_adjust(left=0.06, right=0.86, top=0.97, bottom=0.06, hspace=0.25)
    if o_path is None:
        plt.show()
    else:
        plt.savefig(o_path)
    plt.close()


##############################################################################
i_path = sys.argv[1]
# e.g., results/elite/int_thres_0_008/profileCluster_kmeans_sw_wDist_elite/
o_dir = str(Path(i_path).parent.parent / ("profileCluster_" + Path(i_path).stem)) + "/"
Path(o_dir).mkdir(parents=True, exist_ok=True)

# default settings
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2

# Load data
d = None
# check "elite2Precur" first, since it also contains "elite"
if "elite2Precur" in i_path:
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite_w2Precursors, dev)
elif "elite" in i_path:
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadShiftWin_blanks()
d.loadRecalibrationParameters()

########################## load deconvolution results ########################
with open(i_path, 'r') as i_file:
    csvFile = csv.reader(i_file, delimiter='\t')
    chimeraID_tmp = ''
    for l in csvFile:
        chimeraID = l[0]
        # decode ID
        ID = chimeraID[:chimeraID.rfind('_')]
        mass  = re.search(r"^[0-9]+", chimeraID).group(0)
        compoundID = list(re.search(r"[A-Z]+_", chimeraID).group(0)[:-1])
        labels = [mass + c for c in compoundID]
        nce = chimeraID[chimeraID.rfind('_')+1:]
        labelA = labels[0]+'_'+nce
        labelB = labels[1]+'_'+nce
        
        # load prediction label
        predict = [int(n) for n in l[1].split(',')]

        if chimeraID != chimeraID_tmp:
            chimeraID_tmp = chimeraID 
            expPathes = d.shiftWinPath[ID]
            test = Workflow(expPathes[nce]['MS2'],
                            scanNum_sw=selectedScan2,
                            blank_sw=expPathes[nce]['blank_MS2'],
                            path_ms1=expPathes['MS1'],
                            scanNum_ms1=selectedScan1,
                            noiseLevel1=noiseLevel1,
                            noiseLevel2=noiseLevel2)
            test.preprocess()
            chimera = test.chimera_processed
            fragPrecurBoundary = test.FPboundary_processed
            int_m = test.getIntensityFromScans(chimera[:, 0])
            
            # Get reference spectra
            refA = d.refPath[labelA]
            refB = d.refPath[labelB]
            # Recalibrate reference spectra
            refA_recal = d.recalibrateSpectrum(refA, chimeraID)
            refB_recal = d.recalibrateSpectrum(refB, chimeraID)

            ######################## Find solution ##############################
            ### Note: the number of common fragments is not simply the union of two references,
            ### because they could be absent in the chimeric MS2.
            alignChiA_chi, _ = utils.spectrumAlignment(chimera, refA_recal, dev, 'sumIntDev', 'index')
            alignChiB_chi, _ = utils.spectrumAlignment(chimera, refB_recal, dev, 'sumIntDev', 'index')
            chimeraSize = chimera.shape[0]
            solution = np.zeros(chimeraSize, dtype='int')
            for i in range(chimeraSize):
                if i in alignChiA_chi:
                    solution[i] += 1
                if i in alignChiB_chi:
                    solution[i] += 2
                if solution[i] == 3:
                    solution[i] = -1
            # Gives unknown precursors different labels, zero means unknown fragments.
            if fragPrecurBoundary != -1:
                for i in range(chimeraSize-1, fragPrecurBoundary-1, -1):
                    if solution[i] == 0:
                        solution[i] = np.max(solution)+1
            
            # NOTE: precursors are excluded from the plots
            solution_plot = solution
            predict_plot = predict
            if fragPrecurBoundary != -1:
                solution_plot = solution[:fragPrecurBoundary]
                predict_plot = predict[:fragPrecurBoundary]
                int_m = int_m[:, 0:fragPrecurBoundary]
            plotRatioProfile(int_m, chimera, solution_plot, predict_plot, ['unknown', labels[0], labels[1], 'shared'], "", o_dir+chimeraID+".jpg")

