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

# Performance of the clustering algorithms (Table 1, Table S5), the share of reconstructed spectra
# with cosine >= 0.7, and the number of empty reconstructed spectra per run.
# Reads: results/elite/int_thres_0_008/metrics/<method>_elite.csv.
# Writes: to stdout (eval_all.sh: plots/eval1_performTable.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval1_performTable.py
import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))


### Plot: Performance table for benchmarking different clustering methods
from method_settings import results_dir
bigDir = results_dir + 'elite/int_thres_0_008/metrics/'
methods = ["GMM",
           "DBSCAN",
           "HDBSCAN",
           "kmedoids",
           "kmeans",
           "kernel_kmeans_cosine",
           "kernel_kmeans_rbf",
           "kernel_kmeans_poly",
           "kmeans_sw_wDist",
           "kernel_kmeans_laplacian"]
dfs = []
for m in methods:
    dfs.append(pd.read_csv(bigDir+m+'_elite.csv', delimiter='\t'))

### Output performance table
# column name of input files
col_names = ['cosine',
             'cosine(recoverable)',
             'impossible_int_ref',
             'recovered_int_ref',
             'precision',
             'recall',
             'F1',
             'MCC_int_recon']
# column name of performance table
labels = ['cosine',
          'cosine(recoverable)',
          'irrecoverable',
          'recovered',
          'precision',
          'recall',
          'F1',
          'MCC']
          

method_names = ["GMM",
                "DBSCAN",
                "HDBSCAN",
                "K-medoids",
                "K-means",                  
                "Kernel k-means (cosine)",
                "Kernel k-means (RBF)",
                "Kernel k-means (polynomial)",
                "Weighted k-means",
                "Kernel k-means (laplacian)"]

print('method\t'+'\t'.join(labels))
pm = u'±'
for j in range(len(dfs)):
    nrow, ncol = dfs[j].shape
    tmp = dfs[j][col_names]
    tmp = tmp.astype({'cosine': 'float64'})
    mean = tmp.mean(numeric_only=True, skipna=True)
    std = tmp.std(numeric_only=True, skipna=True)
    for k in range(len(labels)):
        if k == 0:
            print(method_names[j], end='\t')
        if labels[k] == "irrecoverable":
            print("%.3f" % (mean.iloc[k]*100) + "%" + pm + "%.2f" % (std.iloc[k]*100) + "%", end='\t')
        elif labels[k] == "recovered":
            print("%.1f" % (mean.iloc[k]*100) + "%" + pm + "%.1f" % (std.iloc[k]*100) + "%", end='\t')
        elif k == len(labels)-1:
            print("%.3f" % mean.iloc[k] + pm + "%.3f" % std.iloc[k], end='\n')
        else:
            print("%.3f" % mean.iloc[k] + pm + "%.3f" % std.iloc[k], end='\t')

# Share of reconstructed spectra with a cosine similarity of at least 0.7 (a common threshold for
# spectral library matches), and empty reconstructed spectra (no cluster matches the reference:
# cosine 0) per run of all mixtures
print('\nmethod\tcosine>=0.7\tempty per run')
for j in range(len(dfs)):
    cosine = dfs[j]['cosine'].astype('float64')
    runs = len(dfs[j]) / (2*dfs[j]['chimeraID'].nunique())
    print(method_names[j], "%.1f%%" % ((cosine >= 0.7).mean()*100), "%.2f" % ((cosine == 0).sum()/runs), sep='\t')
