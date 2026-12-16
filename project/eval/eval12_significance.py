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

# One-sided Wilcoxon signed-rank tests on the per-mixture mean MCC (row method better than
# column method): heatmaps for the clustering methods (Figure S10) and the two-precursor set
# (Figure S11); the one- and no-precursor sets give the p-values in the text.
# Reads: results/<dataset>/.../metrics/ (elite1Precur, elite0Precur: per-set files written by
#   eval2_performTable.py).
# Writes: plots/<dataset>_sig.jpg; the p-value matrix to stdout (eval_all.sh:
#   plots/eval12_significance_<dataset>.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval12_significance.py [elite, elite2Precur, elite1Precur or elite0Precur]
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from scipy.stats import wilcoxon
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def fmt_p(p):
    '''Format a p-value for the heatmap and the text output: '–' for NaN (the diagonal),
    '<0.001', or three decimals.'''
    if np.isnan(p): return '–'
    return '<0.001' if p < 0.001 else f'{p:.3f}'

def plot_pmatrix(m_p, labels, ax, fontsize=9):
    '''Draw a matrix of p-values as a heatmap (logarithmic color scale; p below 1e-4 gets the
    darkest color) and write the values into the cells.
    Parameters:
        m_p (list of list of float): p-values, hypothesis: row method better than column method
            (NaN on the diagonal).
        labels (list of str): method names for both axes.
        ax (matplotlib Axes): axes to draw into.
        fontsize (int): font size of the cell values; labels are larger (default: 9).
    Returns:
        ax (matplotlib Axes): the axes.
    '''
    m = np.array(m_p, dtype=float) 
    norm = LogNorm(vmin=1e-4, vmax=1)       # p below 1e-4 get the darkest colour
    cmap = plt.get_cmap('Blues_r').copy()
    cmap.set_bad('white')
    im = ax.imshow(np.ma.masked_invalid(np.clip(m, 1e-4, 1)), cmap=cmap, norm=norm)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(label='Raw p-value', fontsize=fontsize+3)
    cbar.set_ticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    n = m.shape[0]
    for i in range(n):
        for j in range(n):
            p = m[i, j]
            ax.text(j, i, fmt_p(p), ha='center', va='center', fontsize=fontsize,
                    color='white' if (not np.isnan(p) and p < 0.01) else 'black')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', rotation_mode='anchor', fontsize=fontsize + 1)
    ax.set_yticklabels(labels, fontsize=fontsize + 1)
    ax.set_xlabel('Column method', fontsize=fontsize + 3)
    ax.set_ylabel('Row method (hypothesis: row better)', fontsize=fontsize + 3)
    return ax

dataset = sys.argv[1]
from method_settings import results_dir, plots_dir
o_dir = plots_dir
bigDir, f_end = None, None
methods, xy_labels = [], []
fontsize = 9
if dataset == "elite":
    bigDir = results_dir + 'elite/int_thres_0_008/metrics/'
    methods = ['GMM', 'DBSCAN', 'HDBSCAN', 'kmedoids', 'kmeans', 'kernel_kmeans_cosine', 'kernel_kmeans_rbf', 'kernel_kmeans_poly', 'kernel_kmeans_laplacian', 'kmeans_sw_wDist']
    f_end = "_elite.csv"
    xy_labels = ['GMM', 'DBSCAN', 'HDBSCAN', r'$k$-medoids', r'$k$-means', r'Kernel $k$-means'+'\n(cosine)', r'Kernel $k$-means'+'\n(RBF)', r'Kernel $k$-means'+'\n(poly)', r'Kernel $k$-means'+'\n(Laplacian)', 'SPICA: weighted\n'+r'$k$-means'] 
elif dataset == "elite2Precur":
    bigDir = results_dir + 'elite2Precur/metrics/'
    methods = ['correlation_elite2Precur', 'linearRegression_elite2Precur', 'lassoRegression_elite2Precur_0_7', 'kernel_kmeans_laplacian_elite2Precur', 'kmeans_sw_wDist_elite2Precur'] 
    f_end = ".csv"
    xy_labels = ['Correlation', 'Linear regression', 'Lasso regression', r'Kernel $k$-means'+'\n(Laplacian)', 'SPICA: weighted\n'+r'$k$-means'] 
    fontsize = 10
elif dataset in ("elite1Precur", "elite0Precur"):
    bigDir = results_dir + dataset + '/metrics/'
    methods = ['kernel_kmeans_laplacian', 'kmeans_sw_wDist']
    f_end = '_' + dataset + '.csv'
    xy_labels = [r'Kernel $k$-means'+'\n(Laplacian)', 'SPICA: weighted\n'+r'$k$-means']
    fontsize = 10
    
num_methods = len(methods)
metric = 'MCC_int_recon'

m_p = np.zeros((num_methods, num_methods))

for i in range(num_methods):
    for j in range(num_methods):
        if i != j:
            df0 = pd.read_csv(bigDir+methods[i]+f_end, delimiter='\t')
            df1 = pd.read_csv(bigDir+methods[j]+f_end, delimiter='\t')
            mean0 = df0.groupby("chimeraID")[metric].mean()
            mean1 = df1.groupby("chimeraID")[metric].mean()
            
            paired = pd.concat({methods[i]: mean0, methods[j]: mean1}, axis=1, join="inner")
            assert len(paired) == mean0.size == mean1.size, "The mixture number of both performance tables are different."

            # Wilcoxon signed-rank test
            res = wilcoxon(paired[methods[i]], paired[methods[j]], alternative="greater")
            p = res.pvalue
            m_p[i, j] = p
        else:
            m_p[i, j] = None

# p-values as text (row better than column), as in the heatmap
print('row > column\t' + '\t'.join(methods))
for i in range(num_methods):
    print(methods[i] + '\t' + '\t'.join(fmt_p(p) for p in m_p[i]))

fig, ax0 = plt.subplots(figsize=(9, 7.5))
plot_pmatrix(m_p, xy_labels, ax0, fontsize=fontsize)
plt.subplots_adjust(left=0.18, right=0.99, top=0.98, bottom=0.18, wspace=0.25)
fig.savefig(o_dir+dataset+"_sig.jpg", bbox_inches='tight')


