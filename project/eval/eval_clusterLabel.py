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

# Deconvolution labels: runs a method on every measurement of a dataset (10 seeded rounds for
# randomized methods, settings from method_settings.py).
# Reads: the measurements of the dataset (elite: 111, elite2Precur: 60).
# Writes: [output folder]<method>_<dataset>.csv (Lasso: <method>_<dataset>_<alpha>.csv), one line
#   per measurement and round: measurement ID, labels of the peaks of the processed profile
#   spectrum (comma-separated, sorted by m/z).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# examples ([output folder] ends with /):
#   clustering:                      python3 eval_clusterLabel.py [method] [dataset] [noise threshold for clustering] [output folder]
#   correlation, linearRegression:   python3 eval_clusterLabel.py [method] elite2Precur [output folder]
#   lassoRegression:                 python3 eval_clusterLabel.py lassoRegression elite2Precur [alpha] [output folder]
#   e.g. python3 eval_clusterLabel.py kmeans_sw_wDist elite 0.008 results/elite/int_thres_0_008/decon/
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import cms_data as CMSdata
from src.workflow import Workflow



# method name
m = sys.argv[1]

# shared settings: see method_settings.py
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2, keepRest, params, settings, rounds_and_seeds
template_int_thres = None
dirpath = ""
if m not in ['correlation', 'linearRegression', 'lassoRegression']:
    template_int_thres = float(sys.argv[3])
    dirpath = sys.argv[4]
elif m == "lassoRegression":
    params['alpha'] = float(sys.argv[3])
    dirpath =  sys.argv[4]
else:
    dirpath =  sys.argv[3]

# Load data
d = None 
if sys.argv[2] == "elite":
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
elif sys.argv[2] == "elite2Precur":
    d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite_w2Precursors, dev)
d.loadAnnoRef()
d.loadTheoMz()
d.loadShiftWin_blanks()
d.loadRecalibrationParameters()
IDs = list(d.shiftWinPath.keys())
NCEs = d.info['NCE']

eval_round, random_states = rounds_and_seeds(m)
################################## Start ######################################
o_file = m+"_"+sys.argv[2]+'_'+sys.argv[3].replace('.', '_') if m == "lassoRegression" else m+"_"+sys.argv[2]
o_file = o_file + ".csv"
print(o_file)
with open(dirpath+o_file, 'w') as file:
    for ID in IDs:
        for nce in NCEs:
            if nce in list(d.shiftWinPath[ID]):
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
                test.preprocess(template_int_thres)
                for r in range(eval_round):
                    seeds = None if random_states is None else random_states[r, :]
                    file.write(chimeraID+'\t')
                    predict, _ = test.deconvolute(m,
                                                # max_cluster=4,
                                                min_cluster=params['min_cluster'],
                                                assign_precursor=settings[m]['assign_precursor'],
                                                assign_rest=settings[m]['assign_rest'],
                                                sample_weight=settings[m]['sample_weight'],
                                                internal_score=settings[m]['internal_score'],
                                                params=params,
                                                random_states=seeds,
                                                keepRest=keepRest)
                    o = ','.join(map(str, predict))
                    file.write(o+'\n')

