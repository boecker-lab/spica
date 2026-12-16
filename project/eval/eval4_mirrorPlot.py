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

# Mirror plots of the reconstructed vs. the reference spectra, one per mixture (SI, from the first
# row = first repetition of each mixture in the label file).
# Reads: a label file of eval_clusterLabel.py, the measurements and the reference spectra.
# Writes: <results folder of the label file>/mirror_<label file name>[_vertical]/<measurement>_mirror.jpg.
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval4_mirrorPlot.py [i_path] [layout]
# [i_path]: e.g., results/elite/int_thres_0_008/decon/DBSCAN_elite.csv
# [layout]: horizontal (default; SI-4, e.g. .../int_thres_0_008/mirror_kmeans_sw_wDist_elite/)
#           or vertical (e.g. .../int_thres_0_008/mirror_kmeans_sw_wDist_elite_vertical/)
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
from matplotlib.lines import Line2D
import pandas as pd
import csv


def mirrorPlot_multi(specList1, specList2, colList1, colList2, labelList1, labelList2,
        axes, normalization=True, title=None, xlim=None, legend_loc='best',
        topLabels=None, labelTitle_size=18, topLabel_size=14, layout='horizontal'):
    '''Mirror plot of two groups of spectra into the given axes: the spectra of specList1 point
    up, those of specList2 point down; the most intense peaks of each side get m/z labels (as
    utils.mirrorPlot_multi, but for one panel of a larger figure).
    Parameters:
        specList1, specList2 (list of numpy array of float): spectra (m/z, intensity).
        colList1, colList2 (list of str): one color per spectrum.
        labelList1, labelList2 (list of str): legend labels, one per spectrum.
        axes (matplotlib Axes): axes to draw into.
        normalization (bool): divide each spectrum by its maximum (default: True).
        title (str): title of the panel (default: None).
        xlim (tuple of float): limits of the x-axis (default: None, i.e. automatic).
        legend_loc (str): position of the legend, only for layout 'vertical' (default: 'best').
        topLabels (int): number of m/z labels per side (default: None, i.e. 5).
        labelTitle_size (int): font size of the axis labels and the title (default: 18).
        topLabel_size (int): font size of the m/z labels, ticks and legend (default: 14).
        layout (str): 'horizontal' or 'vertical', the arrangement of the panels; sets the
            position of the legend and the title (default: 'horizontal').
    '''
    # normalize all spectra
    specLists = [specList1, specList2]
    dfs = [None, None]
    for l in range(2):
        for i in range(len(specLists[l])):
            spec = specLists[l][i].copy()
            if len(spec)!=0:
                if normalization:
                    spec[:,1] = spec[:,1]/np.max(spec[:,1])
                if dfs[l] is None:
                    dfs[l] = pd.DataFrame({'mz': list(spec[:,0]), 'int': list(spec[:,1]), 'specNum': i})
                else:
                    tmp = pd.DataFrame({'mz': list(spec[:,0]), 'int': list(spec[:,1]), 'specNum': i})
                    dfs[l] = pd.concat([dfs[l], tmp], ignore_index=True)
            else:
                if dfs[l] is None:
                    dfs[l] = pd.DataFrame({'mz': [], 'int': [], 'specNum': i})
    # spectra
    if xlim is not None: axes.set_xlim(xlim[0], xlim[1])
    colorSwitch = lambda upOrDown, specNum: colList1[specNum] if upOrDown==0 else colList2[specNum]
    for p in range(2):
        for i in range(dfs[p].shape[0]):
            x = [dfs[p].at[i, 'mz']] * 2
            if p == 0:
                y = [0, dfs[p].at[i, 'int']]
            else:
                y = [0, dfs[p].at[i, 'int']*-1]
            specNum = dfs[p].at[i, 'specNum']
            axes.plot(x, y, color=colorSwitch(p, specNum), linewidth=2)
    # one legend entry per spectrum, also for empty spectra (otherwise the labels shift)
    legend_lines = [Line2D([0], [0], color=c, linewidth=2) for c in colList1+colList2]
    axes.axhline(y=0, color='black', linewidth=1, linestyle='-')

    # m/z labels (default: 5)
    labelNum = []
    switchLabelNum = lambda setting, df: setting if df.shape[0]>=setting else df.shape[0]
    if topLabels is not None:
        labelNum = [switchLabelNum(topLabels, dfs[0]), switchLabelNum(topLabels, dfs[1])]
    else:
        labelNum = [switchLabelNum(5, dfs[0]), switchLabelNum(5, dfs[1])]
    for j in range(2):
        sorted_df = None
        sorted_df = dfs[j].sort_values(by='int', ascending=False)
        top = sorted_df[:labelNum[j]]
        for n in range(labelNum[j]):
            if j == 0:
                axes.text(top.at[top.index[n],'mz'], top.at[top.index[n],'int'], "{:.3f}".format(top.at[top.index[n],'mz']), fontsize=topLabel_size-1.5, rotation=15)
            else:
                axes.text(top.at[top.index[n],'mz'], top.at[top.index[n],'int']*(-1)-0.02, "{:.3f}".format(top.at[top.index[n],'mz']), fontsize=topLabel_size-1.5, rotation=15)
    axes.ticklabel_format(useOffset=False)
    # horizontal layout
    if layout == 'horizontal':
        axes.legend(legend_lines, labelList1+labelList2, fontsize=topLabel_size, loc='upper right', bbox_to_anchor=(1.1, 1.1), ncol=2, framealpha=0.5)
    elif layout == 'vertical':
        axes.legend(legend_lines, labelList1+labelList2, fontsize=topLabel_size, loc=legend_loc, framealpha=0.5)
    axes.set_xlabel("m/z", fontsize=labelTitle_size)
    axes.set_ylabel("Relative intensity", fontsize=labelTitle_size)
    axes.set_yticks([1, 0.75, 0.5, 0.25, 0, -0.25, -0.5, -0.75, -1], labels=["100", "75", "50", "25", "0", "25", "50", "75", "100"])
    axes.tick_params(labelsize=topLabel_size)
    axes.spines['top'].set_visible(False)
    axes.spines['right'].set_visible(False)
    if title is not None:
        if layout == 'horizontal':
            axes.set_title(title, fontsize=labelTitle_size, pad=32, loc="right")
        elif layout == 'vertical':
            axes.set_title(title, fontsize=labelTitle_size, pad=15, loc="right")


i_path = sys.argv[1]
layout = sys.argv[2] if len(sys.argv) > 2 else 'horizontal'
assert layout in ('horizontal', 'vertical'), layout
o_dir = str(Path(i_path).parent.parent / ("mirror_" + Path(i_path).stem))
o_dir += "_vertical/" if layout == 'vertical' else "/"
Path(o_dir).mkdir(parents=True, exist_ok=True)

# default settings
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2
labelTitle_size, topLabel_size = 18, 14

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
        if chimeraID != chimeraID_tmp:
            chimeraID_tmp = chimeraID 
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
            
            # Get reference spectra
            refA = d.refPath[labelA]
            refB = d.refPath[labelB]
            # Recalibrate reference spectra
            refA_recal = d.recalibrateSpectrum(refA, chimeraID)
            refB_recal = d.recalibrateSpectrum(refB, chimeraID)
            
            refA_recal_sqrt = np.copy(refA_recal)
            refB_recal_sqrt = np.copy(refB_recal)
            refA_recal_sqrt[:, 1] = np.sqrt(refA_recal_sqrt[:, 1])
            refB_recal_sqrt[:, 1] = np.sqrt(refB_recal_sqrt[:, 1])
            
            reconstructed = test.reconstruct(predict, chimera)

            ### Compare reconstructed and reference spectra
            dpA, dpB = {k: 0.0 for k in predict}, {k: 0.0 for k in predict}
            # Align reconstructed spectrum with reference
            predict_labels = [k for k in set(predict) if k != -1]
            for k in predict_labels:
                recon = np.copy(reconstructed[k])
                recon[:, 1] = np.sqrt(recon[:, 1])
                if refA_recal.shape[0] > 0:
                    dpA[k] = utils.spectrumAlignment(recon, refA_recal_sqrt, dev, 'sumIntDev', 'dotProduct')
                if refB_recal.shape[0] > 0:
                    dpB[k] = utils.spectrumAlignment(recon, refB_recal_sqrt, dev, 'sumIntDev', 'dotProduct')
            # same matching as in eval_metrics.py
            predictA, predictB = -1, -1
            dpA_v = [dpA[k] for k in predict_labels]
            dpB_v = [dpB[k] for k in predict_labels]
            if not all([s==0 for s in dpA_v]):
                predictA = predict_labels[dpA_v.index(max(dpA_v))]
            if not all([s==0 for s in dpB_v]):
                predictB = predict_labels[dpB_v.index(max(dpB_v))]
            if predictA == predictB and predictA != -1:
                if dpA[predictA] > dpB[predictB]:
                    others = [k for k in predict_labels if k != predictB and dpB[k] > 0]
                    predictB = max(others, key=lambda k: dpB[k]) if others else -1
                else:
                    others = [k for k in predict_labels if k != predictA and dpA[k] > 0]
                    predictA = max(others, key=lambda k: dpA[k]) if others else -1
            cosineA = dpA[predictA] if predictA != -1 else 0
            cosineB = dpB[predictB] if predictB != -1 else 0

            # plot
            fig, ax1, ax2, ax3 = None, None, None, None
            if layout == 'horizontal':
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 6.5))
            elif layout == 'vertical':
                fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(6.5, 13.5))
            reconA = reconstructed[predictA] if predictA != -1 else np.array([])
            reconB = reconstructed[predictB] if predictB != -1 else np.array([])
            # plot the profile spectrum
            min_x = np.min(chimera[:, 0])-5
            max_x = np.max(chimera[:, 0])+5
            tab_col = mcolors.TABLEAU_COLORS
            utils.plotSpectrum(chimera, 'original', xlim=(min_x, max_x), ax=ax1, labelNum=5, labelTitle_size=labelTitle_size, topLabel_size=topLabel_size)
            mirrorPlot_multi([reconA], [refA_recal], [tab_col['tab:blue']], [tab_col['tab:green']], ['reconstructed'],
                             ["ref. "+labels[0]+" (NCE "+nce+")"], ax2, normalization=True,
                             xlim=(min_x, max_x), legend_loc='lower left', topLabels=3,
                             labelTitle_size=labelTitle_size, topLabel_size=topLabel_size,
                             title="cosine similarity: "+"{:.3f}".format(cosineA), layout=layout)
            mirrorPlot_multi([reconB], [refB_recal], [tab_col['tab:orange']], [tab_col['tab:green']], ['reconstructed'],
                             ["ref. "+labels[1]+" (NCE "+nce+")"], ax3, normalization=True,
                             xlim=(min_x, max_x), legend_loc='lower right', topLabels=3,
                             labelTitle_size=labelTitle_size, topLabel_size=topLabel_size,
                             title="cosine similarity: "+"{:.3f}".format(cosineB), layout=layout)
            if layout == 'horizontal':
                plt.subplots_adjust(left=0.05, right=0.96, top=0.88, bottom=0.1, wspace=0.25)
                ax2.set_ylabel("")
                ax3.set_ylabel("")
            elif layout == 'vertical':
                plt.subplots_adjust(left=0.12, right=0.91, top=0.98, bottom=0.05, hspace=0.3)
            plt.savefig(o_dir+chimeraID+"_mirror.jpg")
            plt.close()

