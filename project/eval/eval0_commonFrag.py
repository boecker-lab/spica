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

# Number of fragments in each profile spectrum that match both reference spectra (shared
# fragments; Figure S3).
# Reads: the measurements of the 111 mixtures and the reference spectra.
# Writes: plots/numOfsharedFrag.jpg.
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval0_commonFrag.py
import numpy as np
import matplotlib.pyplot as plt
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import utils
from src import cms_data as CMSdata
from src.workflow import Workflow



################################## Evaluation #################################
# default settings
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2, plots_dir
template_int_thres = 0.008
o_path = plots_dir

# Load data
d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadTheoMz()
d.loadShiftWin_blanks()
d.loadRecalibrationParameters()
IDs = list(d.shiftWinPath.keys())
NCEs = d.info['NCE']

commons = []
for ID in IDs:
    for nce in NCEs:
        if nce not in list(d.shiftWinPath[ID]):
            continue 
        mass = re.search(r"^[0-9]+", ID).group(0)
        compoundID = list(re.search(r"[A-Z]+_", ID).group(0)[:-1])
        labels = [mass + c for c in compoundID]
        labelA = labels[0]+'_'+str(nce)
        labelB = labels[1]+'_'+str(nce)
        chimeraID = ID + '_' + nce

        expPathes = d.shiftWinPath[ID]
        test = Workflow(expPathes[nce]['MS2'],
                        scanNum_sw=selectedScan2,
                        blank_sw=expPathes[nce]['blank_MS2'],
                        path_ms1=expPathes['MS1'],
                        scanNum_ms1=selectedScan1,
                        noiseLevel1=noiseLevel1,
                        noiseLevel2=noiseLevel2)
        test.preprocess(template_int_thres)
        chimera = test.chimera_processed
        refA, refB = d.refPath[labelA], d.refPath[labelB]
        refA_recal = d.recalibrateSpectrum(refA, chimeraID)
        refB_recal = d.recalibrateSpectrum(refB, chimeraID)
                
        # check the number of common fragments
        alignChiA_chi, _ = utils.spectrumAlignment(chimera, refA_recal, dev, 'sumIntDev', 'index')
        alignChiB_chi, _ = utils.spectrumAlignment(chimera, refB_recal, dev, 'sumIntDev', 'index')
        chimeraSize = chimera.shape[0]
        solution = np.zeros(chimeraSize, dtype='int')
        common_index = []
        for i in range(chimeraSize):
            if i in alignChiA_chi:
                solution[i] += 1
            if i in alignChiB_chi:
                solution[i] += 2
            if solution[i] == 3:
                solution[i] = -1
                common_index.append(i)
        commons.append(len(common_index))
        
max_common, min_common = max(commons), min(commons)
n_bin = max_common - min_common + 1
fig, ax = plt.subplots(figsize=(6,4.5))
style = {'facecolor': 'none', 'edgecolor': 'black', 'linewidth': 2.5}
values, bins, bars = ax.hist(commons, bins=n_bin, range=(min_common, max_common+1), align='left', **style)
ax.set_xlabel("Number of shared fragments", fontsize=16)
ax.set_ylabel("Number of profile spectra", fontsize=16)
ax.bar_label(bars, labels=[int(v) if v else '' for v in values], fontsize=13)
plt.subplots_adjust(left=0.12, right=0.98, top=0.98, bottom=0.13)
ax.set_xticks(np.arange(min_common, max_common+1, 1))
ax.tick_params(axis="x", labelsize=13)
ax.tick_params(axis="y", labelsize=13)
# Hide specific spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.savefig(o_path+"numOfsharedFrag.jpg")
