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

# Metrics of the reconstructed spectra: for every line of a label file of eval_clusterLabel.py,
# one row per compound (cosine, cos. recoverable, irrecoverable and recovered intensity,
# precision, recall, F1, MCC; see utils_eval.compareRefRecon).  The dataset is taken from the
# file name ('elite2Precur' or 'elite').
# Reads: the label file, the measurements, the reference spectra and the recalibration.
# Writes: the table to stdout.
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval_metrics.py [label file] > [metrics file]
#   e.g. python3 eval_metrics.py results/elite/int_thres_0_008/decon/kmeans_sw_wDist_elite.csv > results/elite/int_thres_0_008/metrics/kmeans_sw_wDist_elite.csv
import numpy as np
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import utils
from src import cms_data as CMSdata
from src.workflow import Workflow
import utils_eval
import csv



path = sys.argv[1]

# shared settings: see method_settings.py
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2
# Load data
d = None
if "elite2Precur" in path:
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite_w2Precursors, dev)
elif "elite" in path:
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)

d.loadAnnoRef()
d.loadTheoMz()
d.loadShiftWin_blanks()
d.loadRecalibrationParameters()

# num = 0  # line number in the file
# total_num = 111  # total number of mixtures
################################## Start ######################################
print("chimeraID\tcosine\tcosine(recoverable)\timpossible_int_ref\trecovered_int_ref\tprecision\trecall\tF1\tMCC_int_recon")

########################## load deconvolution results ########################
with open(path, 'r') as i_file:
    csvFile = csv.reader(i_file, delimiter='\t')
    chimeraID_tmp = ''
    chimera = [] 
    refA, refB, refA_recal, refB_recal, refA_recal_sqrt, refB_recal_sqrt = [], [], [], [], [], []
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

        print(chimeraID, end='\t')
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

        ############################### Evaluation ####################################
        _, alignChiA_A = utils.spectrumAlignment(chimera, refA_recal, dev, 'sumIntDev', 'index')
        _, alignChiB_B = utils.spectrumAlignment(chimera, refB_recal, dev, 'sumIntDev', 'index')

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
        ### 6. Calculate scores 
        # Remove unrecoverable peaks from reference spectra
        refA_recal_sqrt_recover = refA_recal_sqrt[alignChiA_A, :]
        refB_recal_sqrt_recover = refB_recal_sqrt[alignChiB_B, :]
        
        if predictA == -1:
            print("0.\t0.", end='\t')
            utils_eval.compareRefRecon(refA_recal, np.array([]), chimera, dev)
        else:
            reconA = reconstructed[predictA]
            reconA_sqrt = np.copy(reconA)
            reconA_sqrt[:, 1] = np.sqrt(reconA_sqrt[:, 1])
            dp_recoverable = utils.spectrumAlignment(reconA_sqrt, refA_recal_sqrt_recover, dev, 'sumIntDev', 'dotProduct')
            print(f"{dpA[predictA]:.4f}\t{dp_recoverable:.4f}", end="\t")
            utils_eval.compareRefRecon(refA_recal, reconA, chimera, dev)
        if predictB == -1:
            print(f"{chimeraID}\t0.\t0.", end='\t')
            utils_eval.compareRefRecon(refB_recal, np.array([]), chimera, dev)
        else:
            reconB = reconstructed[predictB]
            reconB_sqrt = np.copy(reconB)
            reconB_sqrt[:, 1] = np.sqrt(reconB_sqrt[:, 1])
            dp_recoverable = utils.spectrumAlignment(reconB_sqrt, refB_recal_sqrt_recover, dev, 'sumIntDev', 'dotProduct')
            print(f"{chimeraID}\t{dpB[predictB]:.4f}\t{dp_recoverable:.4f}", end="\t")
            utils_eval.compareRefRecon(refB_recal, reconB, chimera, dev)
