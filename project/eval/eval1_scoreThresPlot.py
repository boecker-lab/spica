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

# Mean MCC and cos. recoverable of the best clustering methods for the noise thresholds 0.3 to
# 0.8 % used in clustering (Figure 4C, Figure S7).
# Reads: results/elite/int_thres_0_00<t>/metrics/<method>_elite.csv.
# Writes: plots/noiseThres_{mcc,cos_rec}{,2}.jpg; the means to stdout (eval_all.sh:
#   plots/eval1_scoreThresPlot.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval1_scoreThresPlot.py
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd


from method_settings import results_dir, plots_dir
i_path = results_dir + "elite/"
o_path = plots_dir

scoreTypes = ['MCC_int_recon', 'cosine(recoverable)']
yLabels = ['Average MCC', 'Average cosine (recoverable)']
o_names = ['mcc', 'cos_rec']
methods = ['kernel_kmeans_laplacian', 'kmeans_sw_wDist', 'kmedoids', 'kmeans']
legends = [r'Kernel $k$-means (Laplacian)', r'Weighted $k$-means', r'$k$-medoids', r'$k$-means']
# Figure 4C: the three best methods (noiseThres_<score>.jpg); Figure S7: also k-means
# without sample weights for comparison (noiseThres_<score>2.jpg)
variants = [(3, ''), (4, '2')]  # (number of methods, suffix of the file name)

int_thres = [str(n) for n in range(3, 9, 1)]
colors = list(mcolors.TABLEAU_COLORS.values())
color3 = [colors[8], colors[5], colors[3], colors[4]]

for s in range(len(scoreTypes)):
    avg_score = []
    for m in methods:
        avgs = []
        for int_t in int_thres:
            path = i_path+"int_thres_0_00"+int_t+"/metrics/"+m+"_elite.csv"
            df = pd.read_csv(path, delimiter='\t')
            score = df[scoreTypes[s]]
            avgs.append(score.mean())
        avg_score.append(avgs)

    # means shown in the figures
    print(scoreTypes[s] + '\t' + '\t'.join('0.' + t + '%' for t in int_thres))
    for j in range(len(methods)):
        print(methods[j] + '\t' + '\t'.join('%.3f' % v for v in avg_score[j]))
    x = [0.1*i for i in range(3, 9, 1)] # in %
    for n, suffix in variants:
        fig, ax = plt.subplots(figsize=(7.5,6))
        for j in range(n):
            ax.plot(x, avg_score[j], color=color3[j], linestyle='solid', marker='o', label=legends[j])
        ax.set_xlabel("Intensity threshold for deconvolution", fontsize=18)
        ax.set_ylabel(yLabels[s], fontsize=18)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:.1f}%" for v in x])
        ax.tick_params(axis='both', labelsize=16)
        ax.grid(True)
        plt.subplots_adjust(left=0.14, right=0.98, top=0.98, bottom=0.11)
        plt.legend(fontsize=16, loc="best", framealpha=0.5)
        fig.savefig(o_path+"noiseThres_"+o_names[s]+suffix+".jpg")

