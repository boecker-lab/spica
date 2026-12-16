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

# Performance of correlation, linear and Lasso regression, SPICA and kernel k-means (Laplacian) on
# the sets with two, one and no authentic precursors (Table 2, Table S6), Lasso for all alpha,
# and the number of empty reconstructed spectra per run.
# Reads: results/elite2Precur/metrics/, results/elite/int_thres_0_008/metrics/ and
#   source/MTBLS13066/mix_w{0,1,2}Precur.csv.
# Writes: the rows of the three sets for SPICA and kernel k-means (Laplacian) to
#   results/elite{0,1,2}Precur/metrics/ (read by eval12_significance.py); the tables to stdout
#   (eval_all.sh: plots/eval2_performTable.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval2_performTable.py
import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))


from method_settings import results_dir as bigDir, dev
from src import cms_data as CMSdata
# the tables of the three sets: in the folder of the table of the measurements (source/MTBLS13066/)
data = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite_w2Precursors, dev)
tableDir = str(Path(data.SOURCE_DIR + data.shiftWinTable).parent) + '/'
# get performances of dataset with zero or one precursors from full tables
d_names = ['0Precur', '1Precur', '2Precur']
for d in d_names:
    df = pd.read_csv(tableDir+"mix_w"+d+".csv", delimiter='\t')
    n_mix = len(df['ID'])
    IDs = []
    for n in range(n_mix):
        nce = df['NCE'][n]
        if nce != '/':
            IDs.append(df['ID'][n]+'_'+nce)

    for m in ["kmeans_sw_wDist", "kernel_kmeans_laplacian"]:
        perform = pd.read_csv(bigDir+"elite/int_thres_0_008/metrics/"+m+"_elite.csv", delimiter='\t')
        matched = perform[perform['chimeraID'].isin(IDs)]
        matched.to_csv(bigDir+"elite"+d+"/metrics/"+m+"_elite"+d+".csv", index=False, sep='\t')


# column name of input files
col_names = ['cosine', 'cosine(recoverable)', 'impossible_int_ref', 'recovered_int_ref', 'precision', 'recall', 'F1', 'MCC_int_recon']
# column name for output
labels = ['cosine', 'cosine(recoverable)', 'irrecoverable', 'recovered', 'precision', 'recall', 'F1', 'MCC']
pm = u'±'

# Lasso regression: choose the best result
th = [f"0_{i}" for i in range(1, 10)] + ['1_0']
df_lasso = dict()
for t in th:
    df_lasso[t] = pd.read_csv(bigDir+"elite2Precur/metrics/lassoRegression_elite2Precur_"+t+".csv", delimiter='\t')
mcc_max, best_alpha = float("-inf"), -1
# output results with all alphas
print('Lasso Regression:\nalpha\t'+'\t'.join(labels))
for t in th:
    nrow, ncol = df_lasso[t].shape
    tmp = df_lasso[t][col_names]
    tmp = tmp.astype({'cosine': 'float64'})
    mean = tmp.mean(numeric_only=True, skipna=True)
    std = tmp.std(numeric_only=True, skipna=True)
    if mean['MCC_int_recon'] > mcc_max:
        mcc_max = mean['MCC_int_recon']
        best_alpha = t
    for k in range(len(labels)):
        if k == 0:
            print(t, end='\t')
        if labels[k] == "irrecoverable":
            print("%.3f" % (mean.iloc[k]*100) + "%" + pm + "%.2f" % (std.iloc[k]*100) + "%", end='\t')
        elif labels[k] == "recovered":
            print("%.1f" % (mean.iloc[k]*100) + "%" + pm + "%.1f" % (std.iloc[k]*100) + "%", end='\t')
        elif k == len(labels)-1:
            print("%.3f" % mean.iloc[k] + pm + "%.3f" % std.iloc[k], end='\n')
        else:
            print("%.3f" % mean.iloc[k] + pm + "%.3f" % std.iloc[k], end='\t')
print("Best alpha:", best_alpha, '\n')

### Load all data
methods = ["correlation",
          "linearRegression",
          "lassoRegression",
          "kmeans_sw_wDist",
          "kernel_kmeans_laplacian"]
dfs = {'2Precur': [], '1Precur': [], '0Precur': []}
names = {'2Precur': [], '1Precur': [], '0Precur': []}
for i in range(len(methods)):
    if methods[i] == "lassoRegression":
        dfs['2Precur'].append(df_lasso[best_alpha])
        names['2Precur'].append(methods[i]+"_"+best_alpha)
    else:
        dfs['2Precur'].append(pd.read_csv(bigDir+'elite2Precur/metrics/'+methods[i]+"_elite2Precur.csv", delimiter='\t'))
        names['2Precur'].append(methods[i])
        if i > 2:
            dfs['1Precur'].append(pd.read_csv(bigDir+'elite1Precur/metrics/'+methods[i]+'_elite1Precur.csv', delimiter='\t'))
            dfs['0Precur'].append(pd.read_csv(bigDir+'elite0Precur/metrics/'+methods[i]+'_elite0Precur.csv', delimiter='\t'))
            names['1Precur'].append(methods[i])
            names['0Precur'].append(methods[i])


print('method\t'+'\t'.join(labels))
for d in list(dfs.keys()):
    print(d)
    for j in range(len(dfs[d])):
        nrow, ncol = dfs[d][j].shape
        tmp = dfs[d][j][col_names]
        tmp = tmp.astype({'cosine': 'float64'})
        mean = tmp.mean(numeric_only=True, skipna=True)
        std = tmp.std(numeric_only=True, skipna=True)
        for k in range(len(labels)):
            if k == 0:
                print(names[d][j], end='\t')
            if labels[k] == "irrecoverable":
                print("%.3f" % (mean.iloc[k]*100) + "%" + pm + "%.2f" % (std.iloc[k]*100) + "%", end='\t')
            elif labels[k] == "recovered":
                print("%.1f" % (mean.iloc[k]*100) + "%" + pm + "%.1f" % (std.iloc[k]*100) + "%", end='\t')
            elif k == len(labels)-1:
                print("%.3f" % mean.iloc[k] + pm + "%.3f" % std.iloc[k], end='\n')
            else:
                print("%.3f" % mean.iloc[k] + pm + "%.3f" % std.iloc[k], end='\t')
    print("***")

# Empty reconstructed spectra (no cluster matches the reference: cosine 0) per run of all mixtures
print('\nset\tmethod\tempty per run')
for d in list(dfs.keys()):
    for j in range(len(dfs[d])):
        runs = len(dfs[d][j]) / (2*dfs[d][j]['chimeraID'].nunique())
        print(d, names[d][j], "%.2f" % ((dfs[d][j]['cosine'].astype('float64') == 0).sum()/runs), sep='\t')
