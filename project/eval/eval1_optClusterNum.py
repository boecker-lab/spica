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

# Number of fragment clusters predicted by the clustering algorithms (Figure 4A: part 1,
# Figure 4B: part 2).
# Reads: results/elite/int_thres_0_008/decon/<method>_elite.csv and the measurements.
# Writes: plots/optClusterNum_<part>.jpg; the counts shown (mixtures per number of fragment
#   clusters) to stdout (eval_all.sh: plots/eval1_optClusterNum_<part>.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval1_optClusterNum.py [1 or 2]
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import cms_data as CMSdata
from src.workflow import Workflow
import csv


part = int(sys.argv[1])
# default settings
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2, results_dir, plots_dir
template_int_thres = 0.008
i_path = results_dir + "elite/int_thres_0_008/decon/"
o_path = plots_dir

methods, legends, colors = [], [], []
if part == 1:
    methods = ['GMM', 'DBSCAN', 'HDBSCAN', 'kmedoids', 'kmeans']
    legends = ['GMM', 'DBSCAN', 'HDBSCAN', r'$k$-medoids', r'$k$-means']
    colors = list(mcolors.TABLEAU_COLORS.values())[:5]
elif part == 2: 
    methods = ['kmeans_sw_wDist', 'kernel_kmeans_cosine',
               'kernel_kmeans_rbf', 'kernel_kmeans_laplacian', 'kernel_kmeans_poly']
    legends = [r'Weighted $k$-means', r'Kernel $k$-means (cosine)', 
               r'Kernel $k$-means (RBF)', r'Kernel $k$-means (Laplacian)', r'Kernel $k$-means (polynomial)']
    colors = list(mcolors.TABLEAU_COLORS.values())[5:]

# Load data
d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadShiftWin_blanks()

pathes = [i_path+m+"_elite.csv" for m in methods]
fig, ax = plt.subplots(figsize=(7.5, 6))
x = [i for i in range(10)]

# Plot, and print the counts shown: mixtures per number of fragment clusters (DBSCAN and
# HDBSCAN: one run; the others: mean over the 10 repetitions)
print('method\t' + '\t'.join(str(n) for n in x))
for k in range(len(methods)):
    y = np.zeros((10, 10), dtype=np.int_)
    mean_y = []
    std_y = []
    with open(pathes[k], 'r') as i_file:
        csvFile = csv.reader(i_file, delimiter='\t')
        chimeraID = ''
        FPboundary_processed = -1
        repeat = 0
        for l in csvFile:
            if chimeraID != l[0]:
                chimeraID = l[0]
                repeat = 0
                ID = chimeraID[:chimeraID.rfind('_')]
                nce = chimeraID[chimeraID.rfind('_')+1:]
                # preprocessing
                expPathes = d.shiftWinPath[ID]
                test = Workflow(expPathes[nce]['MS2'],
                                scanNum_sw=selectedScan2,
                                blank_sw=expPathes[nce]['blank_MS2'],
                                path_ms1=expPathes['MS1'],
                                scanNum_ms1=selectedScan1,
                                noiseLevel1=noiseLevel1,
                                noiseLevel2=noiseLevel2)
                test.preprocess(template_int_thres)
                FPboundary_processed = test.FPboundary_processed
            else:
                repeat += 1
            predict = [int(n) for n in l[1].split(',')]
            if FPboundary_processed != -1:
                y[repeat, len(set(predict[:FPboundary_processed]))] += 1
            else:
                y[repeat, len(set(predict))] += 1
    if methods[k] in ['DBSCAN', 'HDBSCAN']:
        ax.plot(x, list(y[0, :]), color=colors[k], linestyle='solid', marker='o', label=legends[k])
    else:
        mean_y = np.mean(y, axis=0)
        std_y = np.std(y, axis=0)
        ax.errorbar(x, mean_y, std_y, color=colors[k], linestyle='solid', marker='o', label=legends[k])
    counts = y[0, :] if methods[k] in ['DBSCAN', 'HDBSCAN'] else np.mean(y, axis=0)
    print(methods[k] + '\t' + '\t'.join('%g' % c for c in counts))
ax.set_xlabel("Number of predicted fragment clusters", fontsize=18)
ax.set_ylabel("Count", fontsize=18)
ax.set_yticks(np.arange(0, 91, 10))
ax.set_xticks(np.arange(0, 11, 1))
ax.tick_params(axis='both', labelsize=16)
ax.grid(True)
plt.subplots_adjust(left=0.09, right=0.98, top=0.98, bottom=0.11)
plt.legend(fontsize=16, loc="upper right")
fig.savefig(o_path+"optClusterNum_"+str(part)+".jpg")
