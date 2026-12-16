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

# Mass deviations between the profile spectra and the reference spectra before and after the
# recalibration (Figure S2).
# Reads: the measurements, the reference spectra and source/recalibration_decision.csv.
# Writes: plots/recal_result.jpg; details per measurement to stdout (eval_all.sh:
#   plots/eval0_recalibrate.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval0_recalibrate.py
import numpy as np
import matplotlib.pyplot as plt
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import msExperiment as cms
from src import utils
from src import preprocessing as pre
from src import cms_data as CMSdata


def matchingToMzPpm(matching):
    '''Keeps the mz values at the 1st column in the matching information and calculates mass deviation between 1st and 3rd columns (also mz values from another spectrum).
    '''
    delete = []
    for j in range(np.shape(matching)[0]):
        if matching[j, 0]==0 or matching[j, 2]==0:
            delete.append(j)
        else:
            # matching[j, 1] = matching[j, 1] + matching[j, 3]
            # matching[j, 3] = (matching[j, 0]-matching[j, 2])
            if matching[j, 2] >= 200:
                matching[j, 3] = (matching[j, 0]-matching[j, 2])/matching[j, 2]*(10**6)
            else:
                matching[j, 3] = (matching[j, 0]-matching[j, 2])/200*(10**6)
    matching = np.delete(matching, delete, 0)
    # matching = matching[:, 0:3]
    return matching

############################### Basic settings ################################
from method_settings import dev, noiseLevel2, plots_dir
dev_blankRemoval = 10
dev_align = 10
mergeMaskWidth = 5  # as in recalibration_decision.py and Workflow
work_dir = plots_dir

################################# Load data ####################################
d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadShiftWin_blanks()
selected = list(d.shiftWinPath.keys())
d.loadRecalibrationParameters()
ori_dev, center_dev, scale_dev = [], [], []

############################### recalibration ###################################
for l in selected:
    for nce in ['35', '65']:
        SCALE = False
        if (nce in list(d.shiftWinPath[l].keys())):
            ID = l
            print("=================== Pair:", ID, "NCE:", nce, "======================")
            mass = re.search(r"^[0-9]+", ID).group(0)
            compoundID = list(re.search(r"[A-Z]+_", ID).group(0)[:-1])
            labels = [mass + c for c in compoundID]
            labelA = labels[0]+'_'+str(nce)
            labelB = labels[1]+'_'+str(nce)
            # Load annotated references
            refA, refB = d.refPath[labelA], d.refPath[labelB]
            recal_parameters = d.recalPara[ID+'_'+nce]
            if (len(recal_parameters)==1):
                SCALE = False
                print('centering')
            else:
                SCALE = True
                print('centering+scaling')
            
            # recalibrate the references
            refA_recal = d.recalibrateSpectrum(refA, ID+'_'+nce)
            refB_recal = d.recalibrateSpectrum(refB, ID+'_'+nce)
            
            # Load shifting window spectra
            exp = cms.MSExperiment()
            exp.readMzMLScan(d.shiftWinPath[ID][nce]['MS2'])
            selectedMS2 = d.shiftWinPath[ID][nce]['selectedScans_MS2']
            ms2Num = [i for i in range(selectedMS2[0], selectedMS2[1]+1)]
            ms2Spec = exp.getPeakLists(ms2Num)
            blank = np.loadtxt(d.shiftWinPath[ID][nce]['blank_MS2'], delimiter='\t', ndmin=2)

            # Build the profile spectrum as in recalibration_decision.py and Workflow:
            # the scan with the highest TIC and the five scans before and after it
            TICs = {n: exp.getTotalIonCurrent(n) for n in ms2Num}
            tic_max_n = max(TICs, key=TICs.get)
            maxScanNum, minScanNum = max(ms2Num), min(ms2Num)
            merge_range = [i for i in range(tic_max_n-mergeMaskWidth, tic_max_n+mergeMaskWidth+1)]
            if tic_max_n+mergeMaskWidth > maxScanNum:
                merge_range = [i for i in range(maxScanNum-mergeMaskWidth*2, maxScanNum+1)]
            if tic_max_n-mergeMaskWidth < minScanNum:
                merge_range = [i for i in range(minScanNum, minScanNum+mergeMaskWidth*2+1)]
            merged = pre.averageSpectra([ms2Spec[n] for n in merge_range], dev)
            # noise threshold relative to the base peak that is not in the blank
            merged_sorted = merged[merged[:, 1].argsort(), :]
            maxInt = merged_sorted[-1, 1]
            if len(blank) > 0:
                for j in range(merged_sorted.shape[0]-1, -1, -1):
                    if utils.findPeaks(blank, [merged_sorted[j, 0]], dev)[0] == -1:
                        maxInt = merged_sorted[j, 1]
                        break
            merged = pre.removeGroundNoise_notNorm(merged, maxInt, noiseLevel2)
            if (len(blank)!=0 and len(merged)!=0):
                merged = pre.removeBlank(merged, blank, dev_blankRemoval)
            
            # Align reference and merged chimeric MS2
            align_A_recal = utils.spectrumAlignment(merged, refA_recal, dev_align, 'sumIntDev', 'alignment')
            align_B_recal = utils.spectrumAlignment(merged, refB_recal, dev_align, 'sumIntDev', 'alignment')
            align_A_ref = utils.spectrumAlignment(merged, refA, dev_align, 'sumIntDev', 'alignment')
            align_B_ref = utils.spectrumAlignment(merged, refB, dev_align, 'sumIntDev', 'alignment')
            
            alignDev_A_recal = matchingToMzPpm(align_A_recal)
            alignDev_A_ref = matchingToMzPpm(align_A_ref)
            alignDev_B_recal = matchingToMzPpm(align_B_recal)
            alignDev_B_ref = matchingToMzPpm(align_B_ref)
            if (np.max(np.abs(alignDev_A_recal[:,3])) > 3):
                print(alignDev_A_recal)
                print(alignDev_A_ref)
            if (np.max(np.abs(alignDev_B_recal[:,3])) > 3):
                print(alignDev_B_recal)
                print(alignDev_B_ref)
            ori_dev += list(alignDev_A_ref[:,3])
            ori_dev += list(alignDev_B_ref[:,3])
            if (SCALE):
                scale_dev += list(alignDev_A_recal[:,3])
                scale_dev += list(alignDev_B_recal[:,3])
            else:
                center_dev += list(alignDev_A_recal[:,3])
                center_dev += list(alignDev_B_recal[:,3])

fig, ax0 = plt.subplots(figsize=(9,6))
ax0.hist([ori_dev, center_dev, scale_dev], 30, label=['original', 'recalibrated: centering', 'recalibrated: centering+scaling'])
ax0.legend(fontsize=15, frameon=False)
ax0.set_xlabel("mass deviation (ppm)", fontsize=15)
ax0.set_ylabel("Count", fontsize=15)
plt.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.1)
fig.savefig(work_dir+"recal_result.jpg")
plt.close()
