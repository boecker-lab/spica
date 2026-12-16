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

# Recalibration decisions for the 111 measurements (SI-1, Figure S1 panels).  For each
# measurement, the profile spectrum is built as in Workflow (11 scans around the scan with the
# highest TIC within the used scan range, averaged with 3 ppm, peaks >= 0.3 % of the base peak,
# blank removed with 10 ppm) and matched with the reference spectra of both compounds (10 ppm,
# utils.spectrumAlignment).  From the signed mass deviations of the matched peaks:
#   centering: shift by the middle h of the smallest and largest deviation;
#   centering + scaling, if the deviations span 5 ppm or more, or if the deviations predicted
#   for the unmatched reference peaks (linear and logarithmic fit) leave +-2.5 ppm: the range is
#   also scaled to +-dev_scale (0.5 ppm) with factor s, and a ln(m/z) + b is fitted.
# Reads: the measurements (selected MS2 scan ranges in source/MTBLS13066/mix_pos_selected.csv), the
#   blanks and the reference spectra (cms_data.py).
# Writes: ../../source/recalibration_decision.csv (ID, NCE, center h[, scale s, a, b]; read by
#   cms_data.loadRecalibrationParameters), the plots recalibration/{centered,toScale,scaled}/
#   <measurement>.svg, and the numbers of centered and scaled spectra to stdout (SI-1: 84 / 27).
# Run from project/eval/ (as in eval_all.sh), so that the plots go to project/eval/recalibration/;
# ../../source/ is the same from both folders.
# example: python3 ../ref_preprocessing/recalibration_decision.py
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
from sklearn import linear_model
from scipy.optimize import curve_fit
import matplotlib.colors as mcolors
from matplotlib.legend_handler import HandlerTuple


def addDiffColumn(matching):
    '''Keep the matched pairs of an alignment and calculate the m/z difference of each pair.
    Parameters:
        matching (numpy array of float): alignment from utils.spectrumAlignment(...,
            'alignment'): m/z1, intensity1, m/z2, intensity2.
    Returns:
        (numpy array of float): one row per matched pair: m/z1, intensity1 + intensity2, m/z2,
            m/z1 - m/z2 (unmatched rows, with 0 as m/z, are removed).
    '''
    delete = []
    for j in range(np.shape(matching)[0]):
        if matching[j, 0]==0 or matching[j, 2]==0:
            delete.append(j)
        else:
            matching[j, 1] = matching[j, 1] + matching[j, 3]
            matching[j, 3] = matching[j, 0] - matching[j, 2]
    matching = np.delete(matching, delete, 0)
    # matching = matching[:, 0:3]
    return matching

def massDeviation_modified(referenceMz, measurementsMz):
    '''Signed mass deviation (ppm), relative to max(referenceMz, 200) (utils.massDeviation_modified
    gives the absolute value).'''
    if (referenceMz>=200):
        return (referenceMz-measurementsMz)/referenceMz*(10**6)
    else:
        return (referenceMz-measurementsMz)/200*(10**6)
    
def logarithm(x, a, b):
    '''a ln(x) + b, the function fitted to the m/z differences for scaling.'''
    return a * np.log(x) + b

def diffToModiDev(diff, refMz):
    '''Convert an m/z difference into a mass deviation (ppm), relative to max(refMz, 200).'''
    return  diff/refMz*(10**6) if refMz > 200 else diff/200*(10**6)

def modiDevToRecal(dev, refMz):
    '''Shift refMz by a mass deviation of dev ppm (relative to max(refMz, 200)).'''
    return refMz-dev*refMz/(10**6) if refMz > 200 else refMz-dev*200/(10**6)


############################### Basic settings ################################
dev = 3
dev_scale = 0.5
dev_align = 10 
dev_blankRemoval = 10
noiseLevel2 = 0.003
work_dir = "recalibration/"
for sub_dir in ["centered", "scaled", "toScale"]:
    Path(work_dir+sub_dir).mkdir(parents=True, exist_ok=True)
mergeMaskWidth = 5

################################# Load data ####################################
d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadShiftWin_blanks()
colors = list(mcolors.TABLEAU_COLORS.values())

################################ recalibration ################################
centered, scaled = 0, 0
decision_file = open("../../source/recalibration_decision.csv", "w")
decision_file.write("ID\tNCE\tcenter\tscale\ta\tb\n")
IDs = list(d.shiftWinPath.keys())
for ID in IDs:
    for nce in d.info['NCE']:
        if (nce in list(d.shiftWinPath[ID].keys())):
            print("=================== Pair:", ID, "NCE:", nce, "======================")
            mass = re.search(r"^[0-9]+", ID).group(0)
            compoundID = list(re.search(r"[A-Z]+_", ID).group(0)[:-1])
            labels = [mass + c for c in compoundID]
            label_nce = [l+'_'+str(nce) for l in labels]
            ID_nce = ID + "_" + str(nce)

            # Load annotated references
            refs = {l:d.refPath[l] for l in label_nce}

            # Load real chimeric MS2 (shifting window spectra)
            filename = d.shiftWinPath[ID][nce]['MS2']
            exp = cms.MSExperiment()
            exp.readMzMLScan(filename)
            selectedMS2 = d.shiftWinPath[ID][nce]['selectedScans_MS2']

            ms2Num = [i for i in range(selectedMS2[0], selectedMS2[1]+1)]
            ms2Spec = exp.getPeakLists(ms2Num)
            # TICs = [exp.getTotalIonCurrent(n) for n in ms2Num]
            blank = np.loadtxt(d.shiftWinPath[ID][nce]['blank_MS2'], delimiter='\t', ndmin=2)

            tic_max, tic_max_n = float('-inf'), -1
            for n in ms2Num:
                tic = exp.getTotalIonCurrent(n)
                if tic > tic_max:
                    tic_max = tic
                    tic_max_n = n
            assert tic_max_n > 0, "Scan with highest TIC is not found."
            maxScanNum = max(ms2Num)
            minScanNum = min(ms2Num)
            merge_range = [i for i in range(tic_max_n-mergeMaskWidth, tic_max_n+mergeMaskWidth+1)]
            # Move the merging mask, if it is out of the boundary of profile
            if tic_max_n+mergeMaskWidth > maxScanNum:
                merge_range = [i for i in range(maxScanNum-mergeMaskWidth*2, maxScanNum+1)]
            if tic_max_n-mergeMaskWidth < minScanNum:
                merge_range = [i for i in range(minScanNum, minScanNum+mergeMaskWidth*2+1)]

            merged = pre.averageSpectra([ms2Spec[n] for n in merge_range], dev)

            maxInt = 0
            # find base peak which sould not be present in the blank
            merged_int_sorted = merged[merged[:, 1].argsort(), :]
            merged_size = merged.shape[0]
            if len(blank) > 0:
                for j in range(merged_size-1, -1, -1):
                    pos = utils.findPeaks(blank, [merged_int_sorted[j, 0]], dev)[0]
                    if pos == -1:
                        maxInt = merged_int_sorted[j, 1]
                        break
            else:
                maxInt = merged_int_sorted[merged_size-1, 1]
            assert maxInt is not None, "The base peak, which does not exist in blank spectrum, was not found!"
            merged = pre.removeGroundNoise_notNorm(merged, maxInt, noiseLevel2)

            if (len(blank)!=0 and len(merged)!=0):
                # The blank files are already merged by 3 ppm
                # In LIT_Q, all reference peaks are already removed from blank using 10 ppm
                merged = pre.removeBlank(merged, blank, dev_blankRemoval)

            # Align reference and merged chimeric MS2
            alignment = []
            X_merged, X_theo, X_test = [], [], []
            for l in label_nce:
                alignment = utils.spectrumAlignment(merged, refs[l], dev_align, 'sumIntDev', 'alignment')
                alignedDev = addDiffColumn(alignment)
                # collect matched peak m/z in chimeric spectrum 
                X_merged = np.concatenate((X_merged, alignedDev[:,0]), axis=None)
                # collect matched peak m/z in reference spectra
                X_theo = np.concatenate((X_theo, alignedDev[:,2]), axis=None)
                # collect unmatched peak m/z in reference spectra
                aligned_index = utils.spectrumAlignment(merged, refs[l], dev_align, 'sumIntDev', 'index')
                unmatched_ref = []
                for i in range(refs[l].shape[0]):
                    if i not in aligned_index[1]:
                        tmp = refs[l][i, :].reshape(1, 2)
                        if len(unmatched_ref) == 0:
                            unmatched_ref = tmp
                        else:
                            unmatched_ref = np.r_[unmatched_ref, tmp]
                if len(unmatched_ref) > 0:
                    X_test = np.concatenate((X_test, unmatched_ref[:, 0]), axis=None)
            
            X_test = list(set(X_test))
            X_test.sort()
            # m/z difference between matched peaks in chimeric and ref. spectra
            diff = X_merged - X_theo
            
            # Calculate the modified mass deviation between merged and theoretical m/z
            dev_theo = [massDeviation_modified(X_merged[j], X_theo[j]) for j in range(len(X_merged))]
            # Transform this modified mass deviation to wanted (recalibrated)
            dev_min, dev_max = min(dev_theo), max(dev_theo)
            middle = (dev_max+dev_min)/2
            X_recal, dev_recal = [], []
            for i in range(len(X_merged)):
                dev_new = (dev_theo[i]-middle)
                X_recal.append(modiDevToRecal(dev_new, X_merged[i]))
                dev_recal.append(dev_new)
            diff_real = X_merged - X_recal
                 
############################## Curve fitting ##################################
            # logarithm(theo_mz, diff(merged_mz, recal_mz))
            popt, _ = curve_fit(logarithm, X_theo, diff_real, maxfev=1000)
            predLog_dev, predLog_train_dev = [], []
            if len(X_test) > 0:
                predLog_diff = logarithm(np.array(X_test), *popt).flatten()
                predLog_dev = [diffToModiDev(predLog_diff[i], X_test[i]) for i in range (len(X_test))]
            predLog_train_diff = logarithm(X_theo, *popt).flatten()
            predLog_train_dev = [diffToModiDev(predLog_train_diff[i], X_theo[i]) for i in range (len(X_theo))]
            
            # linear(theo_mz, diff(merged_mz, recal_mz))
            regr = linear_model.LinearRegression()
            regr.fit(np.array(X_theo).reshape(-1, 1), np.array(diff_real).reshape(-1, 1))
            predLin_dev, predLin_train_dev = [], []
            if len(X_test) > 0:
                predLin_diff = regr.predict(np.array(X_test).reshape(-1, 1)).flatten()
                predLin_dev = [diffToModiDev(predLin_diff[i], X_test[i]) for i in range (len(X_test))]
            predLin_train_diff = regr.predict(np.array(X_theo).reshape(-1, 1)).flatten()
            predLin_train_dev = [diffToModiDev(predLin_train_diff[i], X_theo[i]) for i in range (len(X_theo))]
            
            # Make decision between two variants (center or center+scale)
            predict_min = min(dev_recal)
            predict_max = max(dev_recal)
            if len(X_test) > 0:
                predict_min = min([min(predLog_dev), np.min(predLin_dev), min(dev_recal)])
                predict_max = max([max(predLog_dev), np.max(predLin_dev), max(dev_recal)])
            SCALE = 0
            if dev_max-dev_min<5:
                if len(X_test) == 0:
                    SCALE = 0
                elif predict_min > -2.5 and predict_max < 2.5:
                    SCALE = 0
                else:
                    SCALE = 1
            else:
                SCALE = 1
                
            if SCALE==1:
                scaled += 1
            else:
                centered += 1

############################### Plot: centered ################################
            fig, ax0 = plt.subplots(figsize=(7,6))
            scatter0 = ax0.scatter(X_theo, dev_theo, color=colors[0])
            scatter1 = ax0.scatter(X_theo, dev_recal, color='black')
            ax0.axhline(y=0, color='black')
            label_predict = ["linear regression", "logarithm"]
            curves = []
            D_dev = [predLin_dev, predLog_dev]
            D_all = [predLin_train_dev, predLog_train_dev]
            for k in range(len(label_predict)):
                mapping = np.concatenate((X_theo.reshape(-1, 1), np.array(D_all[k]).reshape(-1, 1)), axis=1)
                mapping = mapping[mapping[:, 0].argsort()]
                curve, = ax0.plot(mapping[:, 0], mapping[:, 1], '-', label=label_predict[k], linewidth=2, alpha=0.5, color=colors[k+1])
                curves.append(curve)
                if len(X_test) > 0:
                    scatter = ax0.scatter(X_test, D_dev[k], alpha=0.5, color=colors[k+1])
                    curves.append(scatter)
            ax0.set_xlabel("theoretical m/z", fontsize=15)
            ax0.set_ylabel("mass Deviation", fontsize=15)
            
            if len(X_test) > 0:
                handles = [(scatter0), (scatter1), (curves[0], curves[1]), (curves[2], curves[3])]
            else:
                handles = [(scatter0), (scatter1), (curves[0]), (curves[1])]
            ax0.legend(handles, ["dev(chimeric, theoretical m/z)", "dev(chimeric, recalibrated m/z)"]+label_predict, handler_map={tuple: HandlerTuple(ndivide=None)}, fontsize=15, frameon=False)

            plt.subplots_adjust(left=0.13, right=0.95, top=0.97, bottom=0.1)
            if (SCALE == 1):
                plt.savefig(work_dir+"toScale/"+ID_nce+".svg")
            else:
                plt.savefig(work_dir+"centered/"+ID_nce+".svg")
            plt.close()
           
############################# refit the log. function #########################
            r = dev_scale*2/(dev_max-dev_min)
            if (SCALE==1):
                X_recal, dev_recal = [], []
                for i in range(len(X_merged)):
                    dev_new = (dev_theo[i]-middle)*r
                    X_recal.append(modiDevToRecal(dev_new, X_merged[i]))
                    dev_recal.append(dev_new)
                diff_real = X_merged - X_recal
                
                popt, _ = curve_fit(logarithm, X_theo, diff_real, maxfev=1000)
                predLog_diff = logarithm(np.array(X_test), *popt).flatten()
                predLog_dev = [diffToModiDev(predLog_diff[i], X_test[i]) for i in range (len(X_test))]
                predLog_train_diff = logarithm(X_theo, *popt).flatten()
                predLog_train_dev = [diffToModiDev(predLog_train_diff[i], X_theo[i]) for i in range (len(X_theo))]
                
                decision_file.write(ID+'\t'+nce+'\t'+str(middle)+'\t'+str(r)+'\t'+'\t'.join([str(p) for p in popt])+'\n')
                
############################ Plot: centered and scaled ########################
                fig, ax0 = plt.subplots(figsize=(7,6))
                scatter0 = ax0.scatter(X_theo, dev_theo, color=colors[0])
                scatter1 = ax0.scatter(X_theo, dev_recal, color='black')
                ax0.axhline(y=0, color='black')
                mapping = np.concatenate((X_theo.reshape(-1, 1), np.array(predLog_train_dev).reshape(-1, 1)), axis=1)
                mapping = mapping[mapping[:, 0].argsort()]
                
                curve, = ax0.plot(mapping[:, 0], mapping[:, 1], '-', linewidth=2, alpha=0.5, color=colors[2])
                scatter2 = ax0.scatter(X_test, predLog_dev, alpha=0.5, color=colors[2])
                ax0.set_xlabel("theoretical m/z", fontsize=15)
                ax0.set_ylabel("mass Deviation", fontsize=15)
                
                if len(X_test) > 0:
                    handles = [(scatter0), (scatter1), (curve, scatter2)]
                else:
                    handles = [(scatter0), (scatter1), (curve)]
                ax0.legend(handles, ["dev(chimeric, theoretical m/z)", "dev(chimeric, recalibrated m/z)", "logarithm"], handler_map={tuple: HandlerTuple(ndivide=None)}, fontsize=15, frameon=False)
                
                plt.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.1)
                plt.savefig(work_dir+"scaled/"+ID_nce+".svg")
                plt.close()
            else:
                decision_file.write(ID+'\t'+nce+'\t'+str(middle)+'\n')       
        
print("centered:", str(centered), " scaled:", str(scaled))
decision_file.close()
