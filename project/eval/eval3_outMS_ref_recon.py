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

# SIRIUS input files (.ms) of the spectra reconstructed by SPICA and of the reference spectra
# for the 60 measurements with two precursors (in silico annotation).
# Reads: results/elite/int_thres_0_008/decon/kmeans_sw_wDist_elite.csv, the measurements, the
#   mzML files of the single compounds and their molecular formulas (table
#   source/MTBLS13066/testIsobars_pos.csv) and source/MTBLS13066/mix_w2Precur.csv.
# Writes: results/elite2Precur/reconMS2_kmeans_sw_wDist/ and results/elite2Precur/ref_ms/.
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval3_outMS_ref_recon.py
import numpy as np
import re
import sys
import warnings
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import utils
from src import cms_data as CMSdata
from src import msExperiment as cms
from src.workflow import Workflow
import pandas as pd


def write_ms(recon, compoundname, formula, parentmass, nce, o_path):
    '''Write a spectrum as SIRIUS input file (.ms), with ionization [M+H]+ and one collision block.
    Parameters:
        recon (numpy array of float): spectrum (m/z, intensity).
        compoundname (str): compound name.
        formula (str): molecular formula.
        parentmass (str): precursor m/z.
        nce (str): collision energy.
        o_path (str): output path.
    '''
    with open(o_path, 'w') as o_file:
        o_file.write(">compound "+compoundname+"\n")
        o_file.write(">formula "+formula+"\n")
        o_file.write(">parentmass "+parentmass+"\n")
        o_file.write(">ionization [M+H]+\n\n")
        o_file.write(">collision "+nce+"\n")
        for k in range(recon.shape[0]):
            o_file.write(str(recon[k, 0])+" "+str(recon[k, 1])+"\n")

def correct_precursor(recon, chimera, recal_precur, FPboundary_processed, dev):
    '''Make sure that a reconstructed spectrum contains its own precursor (the precursor
    correction of the in silico section): if the recalibrated theoretical precursor m/z is not
    in recon, the peaks of recon at or above the fragment-precursor boundary are replaced by the
    matching peak of the chimeric spectrum.  Nothing is done if FPboundary_processed <= 0.
    Parameters:
        recon (numpy array of float): reconstructed spectrum (m/z, intensity), sorted by m/z.
        chimera (numpy array of float): the processed profile spectrum (m/z, intensity).
        recal_precur (float): recalibrated theoretical m/z of the precursor.
        FPboundary_processed (int): index of the first precursor in chimera.
        dev (float): mass deviation (ppm).
    Returns:
        recon (numpy array of float): the (corrected) reconstructed spectrum.
    Raises a ValueError if the precursor is not in the chimeric spectrum either.
    '''
    if FPboundary_processed > 0:
        if utils.findPeaks(recon, [recal_precur], dev)[0] == -1:
            print(f"Recalibrated theo. m/z: {recal_precur} ", end='')
            pos_chi = utils.findPeaks(chimera, [recal_precur], dev)[0]
            if pos_chi == -1:
                raise ValueError(f"{recal_precur} not found in the chimeric spectrum.")
            print(f"old m/z: {recon[-1, 0]} -> ", end='')
            while recon.shape[0] > 0 and recon[-1, 0] >= chimera[FPboundary_processed, 0]:
                recon = np.delete(recon, -1, 0)
            recon = np.concatenate((recon, chimera[pos_chi, :][np.newaxis, :]), axis=0)
            print(f"new m/z: {recon[-1, 0]}")
    return recon


# default settings
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2, results_dir
int_thres = 0.008
# used to find precursor in the reference spectra
dev_ref = 10 

o_recon_dir = results_dir + "elite2Precur/reconMS2_kmeans_sw_wDist/"
o_ref_dir = results_dir + "elite2Precur/ref_ms/"
Path(o_recon_dir).mkdir(parents=True, exist_ok=True)
Path(o_ref_dir).mkdir(parents=True, exist_ok=True)
w_formula = True
# Output original scan of the references {nce:scan, ...}
ref_scan = {35:72, 65:73}

d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite_w2Precursors, dev)
# Get IDs of mixtures containing two precursors (source/MTBLS13066/mix_w2Precur.csv)
df = pd.read_csv(d.SOURCE_DIR+d.shiftWinTable, delimiter='\t')
n_mix = len(df['ID'])
IDs = []
for n in range(n_mix):
    nce = df['NCE'][n]
    if nce != '/':
        IDs.append(df['ID'][n]+'_'+nce)

# Get clustering labels (only the first one of 10 repetitions) according to IDs
label_file = pd.read_csv(results_dir + "elite/int_thres_0_008/decon/kmeans_sw_wDist_elite.csv", header=None, delimiter='\t')
tmp_id = ''
deconLabels = dict()
for i in range(label_file.shape[0]):
    if label_file[0][i] != tmp_id and label_file[0][i] in IDs:
        tmp_id = label_file[0][i]
        deconLabels[tmp_id] = label_file[1][i]
    else:
        continue

# Load data
d.loadAnnoRef()
d.loadTheoMz()
d.loadShiftWin_blanks()
d.loadRecalibrationParameters()
# Load MF (column "molecular formula" of the compound table)
df_ref = pd.read_csv(d.SOURCE_DIR+d.refTable, delimiter='\t')
mf = dict()
for j in range(len(df_ref["ID"])):
    compoundID = str(df_ref.loc[j, "mass"]) + df_ref.loc[j, "ID"]
    mf[compoundID] = df_ref.loc[j, "molecular formula"]

# ############### Output references used in mixtures ##############
used_refs = set()
for chimeraID in IDs:
    mass = re.search(r"^[0-9]+", chimeraID).group(0)
    nce = chimeraID[chimeraID.rfind('_')+1:]
    for c in re.search(r"[A-Z]+_", chimeraID).group(0)[:-1]:
        used_refs.add(mass+c+'_'+nce)

print("Output references used in mixtures:")
df_ref = pd.read_csv(d.SOURCE_DIR+d.refTable, delimiter='\t')
for l in range(df_ref.shape[0]):
    if isinstance(df_ref.loc[l, "orbi_elite_path"], str):
        ID = str(df_ref.loc[l, 'mass']) + df_ref.loc[l, "ID"]
        if ID in list(mf.keys()):
            exp = cms.MSExperiment()
            exp.readMzMLScan(d.MAIN_DIR+df_ref.loc[l, "orbi_elite_path"])
            precurRef = d.theoMasses[ID]
            nces = list(ref_scan.keys())
            for j in range(len(nces)):
                nce = nces[j]
                s = ref_scan[nce]
                if int(exp.getCollisionEnergy(s)) == nce:
                    id_nce = ID+'_'+str(nce)
                    if id_nce in used_refs:
                        print(id_nce)
                        spec = exp.getPeakList(s)
                        precur_i = utils.findPeaks(spec, [precurRef], dev_ref)[0]
                        mz = -1
                        if precur_i != -1:
                            mz = str(spec[precur_i, 0]) 
                        else:
                            mz = str(precurRef)
                            warnings.warn(f"Added theo. m/z of precursor for reference {id_nce}, since the precursor was not found by mass accuracy {dev_ref} ppm.")
                        write_ms(spec, id_nce, mf[ID], mz, str(nce), o_ref_dir+id_nce+f"_scan{s}.ms")
                else:
                    raise Exception(f"The scan {s} is not fragmented by NCE {nce}, but {exp.getCollisionEnergy(s)}.")
  
            
# ############### Output reconstructed spectra ##############
print("Output reconstructed spectra:")
for chimeraID in IDs:
    clustering = deconLabels[chimeraID]
    # decode ID
    ID = chimeraID[:chimeraID.rfind('_')]
    mass  = re.search(r"^[0-9]+", chimeraID).group(0)
    compoundID = list(re.search(r"[A-Z]+_", chimeraID).group(0)[:-1])
    labels = [mass + c for c in compoundID]
    nce = chimeraID[chimeraID.rfind('_')+1:]
    labelA = labels[0]+'_'+nce
    labelB = labels[1]+'_'+nce
    
    # load prediction label
    predict = [int(n) for n in clustering.split(',')]
    
    expPathes = d.shiftWinPath[ID]
    test = Workflow(expPathes[nce]['MS2'],
                    scanNum_sw=selectedScan2,
                    blank_sw=expPathes[nce]['blank_MS2'],
                    path_ms1=expPathes['MS1'],
                    scanNum_ms1=selectedScan1,
                    noiseLevel1=noiseLevel1,
                    noiseLevel2=noiseLevel2)
    test.preprocess(int_thres)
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

    predictAB = [predictA, predictB]
    for j in range(len(predictAB)):
        if predictAB[j] != -1:
            print(f"Mixture {chimeraID}:")
            recon = reconstructed[predictAB[j]]
            recal_precur = d.recalibrateSpectrum(np.array([[d.theoMasses[labels[j]], 1.0]]), chimeraID)[0, 0]
            recon = correct_precursor(recon, chimera, recal_precur, test.FPboundary_processed, dev)
            formula = mf[labels[j]] if w_formula else ""
            write_ms(recon, chimeraID+'->'+labels[j], formula, str(np.max(recon[:, 0])), str(nce), o_recon_dir+chimeraID+"_"+labels[j]+".ms")
        else:
            print(f"Unsucessful reconstruction (both references matched the same cluster): {chimeraID} -> {labels[j]}")

