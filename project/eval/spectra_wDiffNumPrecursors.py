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

# Sorts the 111 measurements by the number of authentic precursors found in the profile spectrum.
# Reads: the measurements (source/MTBLS13066/mix_pos_selected.csv) and the exact masses of the
#   compounds.
# Writes: mix_w2Precur.csv, mix_w1Precur.csv, mix_w0Precur.csv (two, one, no precursors;
#   overwritten) into the folder of the table of the measurements (source/MTBLS13066/).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 spectra_wDiffNumPrecursors.py
import numpy as np
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import utils
from src import cms_data as CMSdata
from src.workflow import Workflow
import csv



from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2

# Load data
d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadTheoMz()
d.loadShiftWin_blanks()
d.loadRecalibrationParameters()
IDs = list(d.shiftWinPath.keys())
NCEs = d.info['NCE']
# table of the measurements and the folder of the output tables
i_table = d.SOURCE_DIR + d.shiftWinTable
o_dir = str(Path(i_table).parent) + '/'

# save the ID of chimeric spectra containing two precursors
precur2, precur1, precur0 = [], [], []
precur2_nce, precur1_nce, precur0_nce = [], [], []

for ID in IDs:
    for nce in NCEs:
        if nce not in list(d.shiftWinPath[ID]):
            continue 
############################### Decode label ##################################
        mass = re.search(r"^[0-9]+", ID).group(0)
        compoundID = list(re.search(r"[A-Z]+_", ID).group(0)[:-1])
        labels = [mass + c for c in compoundID]
        labelA = labels[0]+'_'+str(nce)
        labelB = labels[1]+'_'+str(nce)
        chimeraID = ID + '_' + nce

######################### Load Data and run workflow ##########################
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
        mzA, mzB = d.theoMasses[labels[0]], d.theoMasses[labels[1]]
        posA_chi,  posB_chi = -1, -1
        # check if chimeric MS2 contains two precursors
        targetA = d.recalibrateSpectrum(np.array([[mzA, 1.0]]), chimeraID)[0, 0]
        posA_chi = utils.findPeaks(chimera, [targetA], dev)[0]
        targetB = d.recalibrateSpectrum(np.array([[mzB, 1.0]]), chimeraID)[0, 0]
        posB_chi = utils.findPeaks(chimera, [targetB], dev)[0]
        if posA_chi != -1:
            if posB_chi != -1:
                precur2.append(ID)
                precur2_nce.append(chimeraID)
            else:
                precur1.append(ID)
                precur1_nce.append(chimeraID)
        else:
            if posB_chi != -1:
                precur1.append(ID)
                precur1_nce.append(chimeraID)
            else:
                precur0.append(ID)
                precur0_nce.append(chimeraID)

        
print("#(precursors=2):", len(precur2_nce), "#(precursors=1):", len(precur1_nce), "#(precursors=0):", len(precur0_nce))

# only save the source information for spectra containing two precursors
with open(o_dir+"mix_w2Precur.csv", "w") as o_file:
    with open(i_table, "r") as i_file:
        sourceReader = csv.reader(i_file, delimiter='\t')
        for l in sourceReader:
            if l[0] == 'ID':
                o_file.write('\t'.join(l)+"\n")
            elif l[1] == "/" and l[0] in precur2:
                o_file.write('\t'.join(l)+"\n")
            elif l[0]+"_"+l[1] in precur2_nce:
                o_file.write('\t'.join(l)+"\n")
with open(o_dir+"mix_w1Precur.csv", "w") as o_file:
    with open(i_table, "r") as i_file:
        sourceReader = csv.reader(i_file, delimiter='\t')
        for l in sourceReader:
            if l[0] == 'ID':
                o_file.write('\t'.join(l)+"\n")
            elif l[1] == "/" and l[0] in precur1:
                o_file.write('\t'.join(l)+"\n")
            elif l[0]+"_"+l[1] in precur1_nce:
                o_file.write('\t'.join(l)+"\n")
with open(o_dir+"mix_w0Precur.csv", "w") as o_file:
    with open(i_table, "r") as i_file:
        sourceReader = csv.reader(i_file, delimiter='\t')
        for l in sourceReader:
            if l[0] == 'ID':
                o_file.write('\t'.join(l)+"\n")
            elif l[1] == "/" and l[0] in precur0:
                o_file.write('\t'.join(l)+"\n")
            elif l[0]+"_"+l[1] in precur0_nce:
                o_file.write('\t'.join(l)+"\n")
