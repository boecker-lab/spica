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

# Lengths of the profile spectra with the noise thresholds 0.3 % and 0.8 % (Figure 3), and the
# estimated maximum number of clusters vs. the peaks after the fragment-precursor boundary
# (Figure S4).
# Reads: the measurements of the 111 mixtures.
# Writes: plots/spectrumLength_processed_decon.jpg, plots/precurNum_upperBound.jpg; the length
#   ranges to stdout (eval_all.sh: plots/eval0_profileSpecLength_PrecurNum.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval0_profileSpecLength_PrecurNum.py
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src.workflow import Workflow
from src import cms_data as CMSdata
import matplotlib.colors as mcolors


from method_settings import dev, selectedScan1, selectedScan2, noiseLevel1, noiseLevel2, plots_dir
template_int_thres = 0.008
o_path = plots_dir

d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadShiftWin_blanks()
d.loadTheoMz()
d.loadRecalibrationParameters()
IDs = list(d.shiftWinPath.keys())
NCEs = d.info['NCE']

len_chi, len_decon = [], []
cluster_num, precur_ms2 = [], []

for ID in IDs:
    for nce in NCEs:
        if nce in list(d.shiftWinPath[ID]):
            expPathes = d.shiftWinPath[ID]
            test = Workflow(expPathes[nce]['MS2'],
                            scanNum_sw=selectedScan2,
                            blank_sw=expPathes[nce]['blank_MS2'],
                            path_ms1=expPathes['MS1'],
                            scanNum_ms1=selectedScan1,
                            noiseLevel1=noiseLevel1,
                            noiseLevel2=noiseLevel2)
            test.preprocess(template_int_thres)
            len_chi.append(test.chimera_processed.shape[0])
            len_decon.append(test.chimera_decon.shape[0])
            
            frag_num = test.FPboundary_decon if test.FPboundary_decon != -1 else test.chimera_decon.shape[0]
            # inclusive upperbound, same as self.max_cluster-1 in deconvolute()
            max_cluster = min(len(test.precursors)+1, frag_num-1)
            cluster_num.append(max_cluster)
            precur_num = 0 if test.FPboundary_processed == -1 else test.chimera_processed.shape[0]-test.FPboundary_processed
            precur_ms2.append(precur_num)
            
# The range of spectrum lengths with noise threshold 0.3% and 0.8%
print(f"The length range of processed chimeric spectra (0.3%): [{min(len_chi)}, {max(len_chi)}]")
print(f"The length range of chimeric spectra used in clustering (0.8%): [{min(len_decon)}, {max(len_decon)}]")

# Plot: Lengths of profile spectra filtered by rel. intensity 0.3% and 0.8%
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.hist([len_chi, len_decon], bins=30, label=['Profile spectra', 'Profile spectra filtered by\nrel. intensity 0.8%'])
ax.legend(fontsize=16)
ax.set_xlabel("Spectrum length", fontsize=18)
ax.set_ylabel("Count", fontsize=18)
ax.tick_params(axis="both", labelsize=16)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.subplots_adjust(left=0.1, right=0.98, top=0.98, bottom=0.12)
fig.savefig(o_path+"spectrumLength_processed_decon.jpg")

# Plot: Precursors in MS2 and estimated max. number of precursors 
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.hist([cluster_num, precur_ms2], bins=np.arange(-0.25, max(cluster_num+precur_ms2)+1.25, 1), color=[mcolors.CSS4_COLORS['lime'], mcolors.CSS4_COLORS['cornflowerblue']], label=['Max. number of clusters', '#peaks after fragment-precursor\nboundary in the profile spectrum'])
ax.legend(fontsize=16)
ax.set_xlabel("Number of peaks", fontsize=18)
ax.set_ylabel("Count", fontsize=18)
ax.set_xticks(np.arange(0,max(cluster_num)+1,5))
ax.tick_params(axis="x", labelsize=16)
ax.tick_params(axis="y", labelsize=16)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.subplots_adjust(left=0.10, right=0.98, top=0.98, bottom=0.13)
fig.savefig(o_path+"precurNum_upperBound.jpg")

