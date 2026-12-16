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

# Mean MCC and cos. recoverable of Lasso regression for alpha 0.1 to 1.0 (Figure S8).
# Reads: results/elite2Precur/metrics/lassoRegression_elite2Precur_<alpha>.csv.
# Writes: plots/alphaLasso.jpg.
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval5_alphaLassoPlot.py
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd


from method_settings import results_dir, plots_dir
i_path = results_dir + "elite2Precur/"
o_path = plots_dir

scoreTypes = ['MCC_int_recon', 'cosine(recoverable)']
method = 'lassoRegression'
legends = ['Average MCC', 'Average cosine (recoverable)']

int_thres = ["0_"+str(n) for n in range(1, 10, 1)] + ["1_0"]
col = [mcolors.CSS4_COLORS['lightseagreen'], mcolors.CSS4_COLORS['goldenrod']]
x = [0.1*i for i in range(1, 10, 1)]+[1.0]

fig, ax = plt.subplots(figsize=(7.5,6))
all_avgs = []
for s in range(len(scoreTypes)):
    avgs = []
    for int_t in int_thres:
        path = i_path+"/metrics/"+method+"_elite2Precur_"+ int_t +".csv"
        df = pd.read_csv(path, delimiter='\t')
        score = df[scoreTypes[s]]
        avgs.append(score.mean())
    all_avgs.append(avgs)
    ax.plot(x, all_avgs[s], color=col[s], linestyle='solid', marker='o', label=legends[s])

ax.set_xlabel("Alpha", fontsize=18)
ax.set_ylabel("Score", fontsize=18)
ax.set_xticks(x)
ax.set_ylim([0.3, 1.0])
ax.tick_params(axis='both', labelsize=16)
ax.grid(True)
plt.subplots_adjust(left=0.14, right=0.98, top=0.98, bottom=0.11)
plt.legend(fontsize=16, loc="lower left", framealpha=0.5)
fig.savefig(o_path+"alphaLasso.jpg")

