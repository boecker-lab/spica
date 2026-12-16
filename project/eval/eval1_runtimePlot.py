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

# Running time of k-medoids, weighted k-means (SPICA) and weighted kernel k-means (Laplacian)
# for the 111 mixtures (Figure 4D).
# Reads: results/elite/runtime/<method>_elite_0_008.csv (written by eval_runtime.py).
# Writes: plots/runtime.jpg; the mean time per mixture to stdout (eval_all.sh:
#   plots/eval1_runtimePlot.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval1_runtimePlot.py
import numpy as np
import matplotlib.pyplot as plt


# default settings
from method_settings import results_dir, plots_dir
i_path = results_dir + 'elite/runtime/'
o_path = plots_dir

methods = ['kmedoids', 'kmeans_sw_wDist', 'kernel_kmeans_laplacian']
pathes = [i_path+m+"_elite_0_008.csv" for m in methods]

fig, ax = plt.subplots(figsize=(7.5,6))
labels = [r'$k$-medoids', 'Weighted\n'+r'$k$-means', r'Kernel $k$-means'+'\n(Laplacian)']

# Calculate the average running time of 111 mixtures
runtime = []
print("method\tavg. time/mixture")
for i in range(len(methods)):
    with open(pathes[i], 'r') as i_file:
        data = np.genfromtxt(i_file, delimiter='\t')[:, 1:]
        sumOfMix = np.sum(data, axis=0)/60 # => minutes
        runtime.append(sumOfMix)
        avg = data.mean() # seconds per mixture and round
        print(f"{methods[i]}\t{avg:.3f}")
ax.boxplot(runtime, labels=labels)
ax.set_ylabel('Running time for the entire dataset (min)', fontsize=17)
ax.set_ylim(0, 4)
ax.set_yticks(np.arange(0, 5, 1))
ax.tick_params(axis='both', labelsize=16)
plt.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.10)
fig.savefig(o_path+"runtime.jpg")

