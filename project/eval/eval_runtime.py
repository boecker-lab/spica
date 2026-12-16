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

# Running time of the deconvolution (without preprocessing) for every measurement of a dataset,
# in the same rounds as eval_clusterLabel.py, with the timing copy src/workflow_eval_runtime.py.
# Reads: the measurements of the dataset (elite or elite2Precur).
# Writes: to stdout, one line per measurement: ID and the time of each round (s).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval_runtime.py [method] [dataset] [noise threshold for clustering] > [output file]
#   e.g. python3 eval_runtime.py kmeans_sw_wDist elite 0.008 > results/elite/runtime/kmeans_sw_wDist_elite_0_008.csv
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import cms_data as CMSdata
from src.workflow_eval_runtime import Workflow



# Default settings
from method_settings import dev, noiseLevel1, noiseLevel2, selectedScan1, selectedScan2, keepRest, params, settings, rounds_and_seeds

# method method
m = sys.argv[1] 
template_int_thres = float(sys.argv[3])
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
            duration = [] 
            for r in range(eval_round):
                seeds = None if random_states is None else random_states[r, :]
                predict, reconstructed, time = test.deconvolute(m,
                                                   min_cluster=params['min_cluster'],
                                                   assign_precursor=settings[m]['assign_precursor'],
                                                   assign_rest=settings[m]['assign_rest'],
                                                   sample_weight=settings[m]['sample_weight'],
                                                   internal_score=settings[m]['internal_score'],
                                                   params=params,
                                                   random_states=seeds,
                                                   keepRest=keepRest)
                duration.append(str(time))
            print(chimeraID, *duration, sep='\t')                           
                            
                            
                            
                            
                            
                            
