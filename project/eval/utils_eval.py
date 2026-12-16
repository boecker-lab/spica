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

"""Metrics comparing a reconstructed spectrum with its reference spectrum (used by
eval_metrics.py).  All counts are intensity-weighted: TP, FP, FN and TN
are sums of peak intensities in the chimeric spectrum, not numbers of peaks."""
import numpy as np
import math
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import utils


def MCC(tp, tn, fp, fn):
    """Matthews correlation coefficient; eps in the denominator avoids a division by zero.
    Parameters:
        tp, tn, fp, fn (float): true positives, true negatives, false positives and false
            negatives.
    Returns:
        (float): MCC, between -1 and 1.
    """
    return (tp*tn-fp*fn)/(math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)) + np.finfo(np.float64).eps)

def F1(tp, fn, fp):
    """F1 score, tp / (tp + (fn + fp)/2); eps avoids a division by zero.
    Parameters:
        tp, fn, fp (float): true positives, false negatives and false positives.
    Returns:
        (float): F1 score, between 0 and 1.
    """
    return tp/(tp+(fn+fp)/2 + np.finfo(np.float64).eps)

def precision(tp, fp):
    """Precision, tp / (tp + fp); eps avoids a division by zero.
    Parameters:
        tp, fp (float): true positives and false positives.
    Returns:
        (float): precision, between 0 and 1.
    """
    return tp/(tp+fp + np.finfo(np.float64).eps)

def recall(tp, fn):
    """Recall, tp / (tp + fn); eps avoids a division by zero.
    Parameters:
        tp, fn (float): true positives and false negatives.
    Returns:
        (float): recall, between 0 and 1.
    """
    return tp/(tp+fn + np.finfo(np.float64).eps)

def compareRefRecon(ref, recon, chimera, dev):
    """Compare a reconstructed spectrum with its reference spectrum and print six metrics,
    tab-separated with 4 decimals (no return value):
        irrecoverable: fraction of the reference intensity whose peaks are not found in the
            chimeric spectrum (column impossible_int_ref of eval_metrics.py);
        recovered: reference intensity matched in the reconstructed spectrum divided by the
            reference intensity matched in the chimeric spectrum (recovered_int_ref);
        precision, recall, F1, MCC: with intensity-weighted counts, where
            TP = intensity of the reconstructed peaks matched to the reference,
            FP = intensity of the reconstructed peaks not matched to the reference,
            FN = intensity of the chimeric peaks matched to the reference, minus TP,
            TN = total chimeric intensity - reconstructed intensity - FN.
    Peaks are matched one-to-one with utils.spectrumAlignment(...) (the same matching
    as for the cosine in eval_metrics.py).  An empty reconstructed
    spectrum gives 0 for recovered, precision, recall, F1 and MCC.
    Parameters:
        ref (numpy array of float): reference spectrum (m/z, intensity), recalibrated.
        recon (numpy array of float): reconstructed spectrum (m/z, intensity); np.array([])
            if no cluster was assigned to this reference.
        chimera (numpy array of float): the chimeric (profile) spectrum (m/z, intensity).
        dev (float): mass deviation (ppm) for matching peaks.
    """
    
    ref_num = ref.shape[0]
    recon_num = recon.shape[0]
    chimera_num = chimera.shape[0]
    if chimera_num > 0 and ref_num > 0:
        ref_int = np.sum(ref[:, 1])
        recon_int = np.sum(recon[:, 1]) if recon.size!=0 else 0
        chimera_int = np.sum(chimera[:, 1])
       
        # one-to-one matching of the peaks (utils.spectrumAlignment)
        i_chi, i_ref = utils.spectrumAlignment(chimera, ref, dev, 'sumIntDev', 'index')
        chiRef_sum_ref = float(np.sum(ref[i_ref, 1])) if len(i_ref) else 0
        chiRef_sum_chi = float(np.sum(chimera[i_chi, 1])) if len(i_chi) else 0
        reconRef_sum_ref, reconRef_sum_recon, fp = 0, 0, 0
        if recon_num != 0:
            i_recon, i_ref = utils.spectrumAlignment(recon, ref, dev, 'sumIntDev', 'index')
            reconRef_sum_ref = float(np.sum(ref[i_ref, 1])) if len(i_ref) else 0
            reconRef_sum_recon = float(np.sum(recon[i_recon, 1])) if len(i_recon) else 0
            # FP: intensity of the reconstructed peaks that are not matched to the reference
            unmatched = [k for k in range(recon_num) if k not in set(i_recon)]
            fp = float(np.sum(recon[unmatched, 1])) if unmatched else 0

        # irrecovered: based on peak number and intensity
        diff_int = ref_int - chiRef_sum_ref
        # handling floating point error
        if abs(round(diff_int, 10)) == 0.:
            diff_int = 0.
        irr_int = diff_int / ref_int
        
        # recovered in recoverable peaks: based on peak number and intensity
        recov_int = 0
        if recon_num != 0:
            recov_int = reconRef_sum_ref / chiRef_sum_ref
        tp = reconRef_sum_recon
        fn = chiRef_sum_chi - tp
        tn = chimera_int - recon_int - fn
        # handling floating point error (as for diff_int)
        if abs(round(fn, 10)) == 0.:
            fn = 0.
        if abs(round(tn, 10)) == 0.:
            tn = 0.
        prc, rec, f1, mcc = 0, 0, 0, 0
        if recon_num != 0:
            prc = precision(tp, fp)
            rec = recall(tp, fn)
            f1 = F1(tp, fn, fp)
            mcc = MCC(tp, tn, fp, fn)
        print('\t'.join([f"{s:.4f}" for s in [irr_int, recov_int, prc, rec, f1, mcc]]))
    else:
        if chimera_num == 0:
            raise Exception("Error: The chimeric spectrum is empty.")
        if ref_num == 0:
            raise Exception("Error: The reference spectrum is empty.")
