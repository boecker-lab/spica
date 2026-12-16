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

# Statistics of the clusters that are not selected as reconstructed spectra (SI-3), and the
# discarded clusters with more than 20 peaks.
# Reads: a label file of eval_clusterLabel.py, the measurements and the reference spectra.
# Writes: the statistics to stdout (eval_all.sh saves them as plots/check_discarded.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 check_discarded.py results/elite/int_thres_0_008/decon/kmeans_sw_wDist_elite.csv
import numpy as np
from statistics import mean, median
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import utils
from src import cms_data as CMSdata
from src.workflow import Workflow
import csv


path = sys.argv[1]

# default settings
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2

# Load data
d = None
if "elite2Precur" in path:
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite_w2Precursors, dev)
elif "elite" in path:
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadShiftWin_blanks()
d.loadRecalibrationParameters()

intDis_profile, numDis, intDis_noRef_profile = [], [], []
count_5 = 0
num_discarded = 0
num_singlePreur, num_singlePrecur_real = 0, 0
num_disPrecur, num_disPrecur_real = 0, 0
################################## Start ######################################
print("ID\tcluster\tlength\t(inChimera)%\t(notRef)%\tin A\tin B")

########################## load deconvolution results ########################
with open(path, 'r') as i_file:
    csvFile = csv.reader(i_file, delimiter='\t')
    chimeraID_tmp = ''
    for l in csvFile:
        chimeraID = l[0]
        # decode ID
        ID = chimeraID[:chimeraID.rfind('_')]
        mass  = re.search(r"^[0-9]+", chimeraID).group(0)
        compoundID = list(re.search(r"[A-Z]+_", chimeraID).group(0)[:-1])
        labels = [mass + c for c in compoundID]
        nce = chimeraID[chimeraID.rfind('_')+1:]
        labelA = labels[0]+'_'+nce
        labelB = labels[1]+'_'+nce
        
        # load prediction label
        predict = [int(n) for n in l[1].split(',')]

        if chimeraID != chimeraID_tmp:
            chimeraID_tmp = chimeraID 
            expPathes = d.shiftWinPath[ID]
            test = Workflow(expPathes[nce]['MS2'],
                            scanNum_sw=selectedScan2,
                            blank_sw=expPathes[nce]['blank_MS2'],
                            path_ms1=expPathes['MS1'],
                            scanNum_ms1=selectedScan1,
                            noiseLevel1=noiseLevel1,
                            noiseLevel2=noiseLevel2)
            test.preprocess()
            chimera = test.chimera_processed
            fragPrecurBoundary = test.FPboundary_processed

            # Get reference spectra
            refA = d.refPath[labelA]
            refB = d.refPath[labelB]
            # Recalibrate reference spectra
            refA_recal = d.recalibrateSpectrum(refA, chimeraID)
            refB_recal = d.recalibrateSpectrum(refB, chimeraID)
            refA_recal_sqrt = np.copy(refA_recal)
            refB_recal_sqrt = np.copy(refB_recal)
            refA_recal_sqrt[:, 1] = np.sqrt(refA_recal_sqrt[:, 1])
            refB_recal_sqrt[:, 1] = np.sqrt(refB_recal_sqrt[:, 1])
        reconstructed = test.reconstruct(predict, chimera)

        ### Compare reconstructed and reference spectra
        dpA, dpB = {k: 0.0 for k in predict}, {k: 0.0 for k in predict}
        # Align reconstructed spectrum with reference
        predict_labels = [k for k in set(predict) if k != -1]
        for k in predict_labels:
            recon = np.copy(reconstructed[k])
            recon[:, 1] = np.sqrt(recon[:, 1])
            if refA_recal.shape[0] > 0:
                dpA[k] = utils.spectrumAlignment(recon, refA_recal_sqrt, dev, 'sumIntDev', 'dotProduct')
            if refB_recal.shape[0] > 0:
                dpB[k] = utils.spectrumAlignment(recon, refB_recal_sqrt, dev, 'sumIntDev', 'dotProduct')
        predictA, predictB = -1, -1
        dpA_v = [dpA[k] for k in predict_labels]
        dpB_v = [dpB[k] for k in predict_labels]
        if not all([s==0 for s in dpA_v]):
            predictA = predict_labels[dpA_v.index(max(dpA_v))]
        if not all([s==0 for s in dpB_v]):
            predictB = predict_labels[dpB_v.index(max(dpB_v))]
        if predictA == predictB and predictA != -1:
            if dpA[predictA] > dpB[predictB]:
                others = [k for k in predict_labels if k != predictB and dpB[k] > 0]
                predictB = max(others, key=lambda k: dpB[k]) if others else -1
            else:
                others = [k for k in predict_labels if k != predictA and dpA[k] > 0]
                predictA = max(others, key=lambda k: dpA[k]) if others else -1
                
        ### Check discarded spectra
        discarded = reconstructed.copy()
        if predictA != -1:
            del discarded[predictA]
        if predictB != -1:
            del discarded[predictB]
        num_discarded += len(discarded)
        intDis, intDis_noRef = 0, 0
        precur1 = chimera[fragPrecurBoundary, 0]
        for k in list(discarded.keys()):
            # count discarded intensity 
            intDis += np.sum(discarded[k][:, 1])
            # count length of discarded spectra
            length = discarded[k].shape[0]
            numDis.append(length)
            if length > 5:
                count_5 += 1
            # find peaks not in both references
            alignDisA_dis, _ = utils.spectrumAlignment(discarded[k], refA_recal, dev, 'sumIntDev', 'index')
            alignDisB_dis, _ = utils.spectrumAlignment(discarded[k], refB_recal, dev, 'sumIntDev', 'index')
            dis_noRef = []
            for i in range(length):
                if i not in alignDisA_dis and i not in alignDisB_dis:
                    dis_noRef.append(i)
            intDis_noRef_k = np.sum(discarded[k][dis_noRef, 1])
            intDis_noRef += intDis_noRef_k
            if length > 20:
                # print("dpA:", dpA_v, predictA)
                # print("dpB:", dpB_v, predictB)
                print(chimeraID, end='\t')
                print(k, end='\t')
                print(length, end='\t')
                print("%.4f" % (np.sum(discarded[k][:, 1])/np.sum(chimera[:, 1])*100), end='\t')
                print("%.4f" % (intDis_noRef_k/np.sum(chimera[:, 1])*100), end='\t')
                print(len(alignDisA_dis), end=' ')
                if len(alignDisA_dis) > 0:
                    print("%.4f" % (np.sum(discarded[k][alignDisA_dis, 1])/np.sum(chimera[:, 1])*100), end='\t')
                else:
                    print()
                print(len(alignDisB_dis), end=' ')
                if len(alignDisB_dis) > 0:
                    print("%.4f" % (np.sum(discarded[k][alignDisB_dis, 1])/np.sum(chimera[:, 1])*100))
                else:
                    print()
            # find discarded spectra containing precursors and singleton cluster of unassigned precursors
            # (no putative precursor without a fragment-precursor boundary; chimera[-1] would be a fragment)
            if fragPrecurBoundary == -1:
                continue
            precurs = [p for p in range(length) if discarded[k][p, 0] >= precur1]
            if len(precurs) == 0:
                continue
            is_real = any(utils.findPeaks(refA_recal, [discarded[k][p, 0]], dev)[0] != -1 or
                          utils.findPeaks(refB_recal, [discarded[k][p, 0]], dev)[0] != -1 for p in precurs)
            if length == 1:
                num_singlePreur += 1
                if is_real:
                    num_singlePrecur_real += 1
            else:
                num_disPrecur += 1
                if is_real:
                    num_disPrecur_real += 1
        intDis_noRef_profile.append(intDis_noRef/np.sum(chimera[:, 1])) 
        intDis_profile.append(intDis/np.sum(chimera[:, 1]))
print("avg. fraction of discarded intensity in profile spectrum:", mean(intDis_profile)) 
print("avg. fraction of noise/unknown peaks in profile spectrum:", mean(intDis_noRef_profile))
print("share of these peaks in the discarded intensity:", mean(intDis_noRef_profile)/mean(intDis_profile))
print("max. number of peaks in discarded spectra:", "median=", median(numDis), "max=", max(numDis))
pct = lambda n: "%d (%.2f%%)" % (n, n/num_discarded*100)
print("#discarded clusters:", num_discarded)
print("#(discarded)>5:", pct(count_5))
print("#singleton=precursor:", pct(num_singlePreur), "of which real precur:", pct(num_singlePrecur_real))
print("#non-singleton contain precur:", pct(num_disPrecur), "#contain real precur:", pct(num_disPrecur_real),
      "#contain noise precur:", pct(num_disPrecur - num_disPrecur_real))
