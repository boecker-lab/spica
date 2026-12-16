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

from math import ceil
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def massDeviation(referenceMz, measurementsMz):
    '''Mass deviation (ppm) of a measured m/z value from a reference m/z value.
    Parameters:
        referenceMz (float): reference m/z.
        measurementsMz (float): measured m/z.
    Returns:
        (float): |reference - measured| / reference * 10^6.
    '''
    return (abs(referenceMz-measurementsMz)/referenceMz)*(10**6)

def massDeviation_modified(referenceMz, measurementsMz):
    '''Mass deviation (ppm) as in massDeviation(...), but relative to m/z 200 for reference
    m/z values below 200, so that the error window does not get too narrow for small m/z
    (as in SIRIUS, see inErrorWindow(...)).
    Parameters:
        referenceMz (float): reference m/z.
        measurementsMz (float): measured m/z.
    Returns:
        (float): |reference - measured| / max(reference, 200) * 10^6.
    '''
    if referenceMz >= 200:
        return (abs(referenceMz-measurementsMz)/referenceMz)*(10**6)
    else:
        return (abs(referenceMz-measurementsMz)/200)*(10**6)

def modiDevToDiff(dev, refMz):
    '''Convert a mass deviation (ppm) into an m/z difference, relative to m/z 200 below
    m/z 200 (the inverse of massDeviation_modified(...)).
    Parameters:
        dev (float): mass deviation (ppm).
        refMz (float): reference m/z.
    Returns:
        (float): dev * max(refMz, 200) / 10^6.
    '''
    return dev*refMz/(10**6) if refMz > 200 else dev*200/(10**6)

def inErrorWindow(center, mz, dev, default=200):
    '''Test, whether a m/z value is in the error window of the center m/z.  The window is 
    dev ppm of the center m/z, but at least dev ppm of m/z default: for small m/z values
    the same m/z difference gives a higher mass deviation in ppm, so below m/z 200 the
    window keeps a fixed width.
    Parameters:
        center (float): center m/z value of the error window.
        mz (float): the m/z value to be tested.
        dev (float): mass deviation (ppm).
        default (float): m/z below which the window width stays fixed (default: 200).
    Returns:
        True/False
    '''
    factor = float(dev*(10**-6))
    return abs(center-mz) <= max(center*factor, default*factor)
#     return abs(center-mz) <= max(center*factor, min(center*factor*2, default*factor))

def binarySearch(l, mz, dev, start, end):
    '''Binary search for a value within the error window of mz (see inErrorWindow(...)) in
    the part [start, end) of a sorted list.  The first value found is returned, which is not
    necessarily the closest one; matchedRangeWithMass(...) then finds all of them.
    Parameters:
        l (list or numpy array of float): m/z values, sorted increasingly.
        mz (float): the m/z value to be found.
        dev (float): mass deviation (ppm).
        start (int): first index of the searched part.
        end (int): end of the searched part (exclusive).
    Returns:
        (int): index of a value within the error window, or None if there is none.
    '''
    if start != end:
        center = ceil((end-start)/2)+start
        # print("center", center)
        if center<len(l):
            if inErrorWindow(mz, l[center], dev):
                return center
            elif end-start != 1:
                if mz < l[center]:
                    # print("mz < center: => [", start, ",", center,"]")
                    return binarySearch(l, mz, dev, start, center)
                else:
                    # print("mz >= center: => [", center, ",", end,"]")
                    return binarySearch(l, mz, dev, center, end)
            else:
                if inErrorWindow(mz, l[start], dev):
                    return start
        elif center==len(l):
            if inErrorWindow(mz, l[center-1], dev):
                return center-1

def sortTable(table, col, decreasing=False):
    '''Sort the rows of a table by one column.
    Parameters:
        table (numpy array): a table, e.g. a spectrum (m/z, intensity).
        col (int): index of the column to sort by.
        decreasing (bool): sort decreasingly (default: False).
    Returns:
        (numpy array): the sorted table.
    '''
    if decreasing is False:
        return table[table[:,col].argsort(),:]
    else:
        return table[table[:,col].argsort()[::-1],:]

def matchedRange(pl, center, dev):
    '''Find the neighbors of the peak at index center that are within its error window
    (see inErrorWindow(...)).
    Parameters:
        pl (numpy array of float): a spectrum (m/z, intensity), sorted by m/z increasingly.
        center (int): index of the peak.
        dev (float): mass deviation (ppm).
    Returns:
        (tuple of int): index interval [first, last + 1) of the matched peaks, including
            the peak at center.
    '''
    l = center - 1
    if center > 0:
        while l>=0 and inErrorWindow(pl[center, 0], pl[l, 0], dev):
            l = l - 1  
    r = center + 1
    if center < np.shape(pl)[0]:
        while r<np.shape(pl)[0] and inErrorWindow(pl[center, 0], pl[r, 0], dev):
            r = r + 1
    return (l+1,r)

def matchedRangeWithMass(pl, center, mz, dev):
    '''Find all peaks within the error window of an m/z value (see inErrorWindow(...)),
    starting from the index of one such peak.
    Parameters:
        pl (numpy array of float): a spectrum (m/z, intensity), sorted by m/z increasingly.
        center (int): index of a peak within the error window of mz (e.g. from
            binarySearch(...)).
        mz (float): m/z value of the peak to be found.
        dev (float): mass deviation (ppm).
    Returns:
        (tuple of int): index interval [first, last + 1) of the matched peaks.
    '''
    l = center - 1
    if center > 0:
        while l>=0 and inErrorWindow(mz, pl[l, 0], dev):
            l = l - 1  
    r = center + 1
    if center < np.shape(pl)[0]:
        while r<np.shape(pl)[0] and inErrorWindow(mz, pl[r, 0], dev):
            r = r + 1
    return (l+1,r)

def findPeaks(spectrum, targets, dev, method='maxInt'):
    '''Find peaks in a spectrum, one result for each target m/z value.
    Note: the results are ordered like the targets sorted increasingly (the list targets
    itself is not changed).
    Parameters:
        spectrum (numpy array of float): a spectrum (m/z, intensity), sorted by m/z
            increasingly.
        targets (list of float): m/z values to be found.
        dev (float): mass deviation (ppm), see inErrorWindow(...).
        method (str): which peak(s) to return for each target (default: 'maxInt'):
            'maxInt': the peak with the highest intensity within the error window;
            'closest': the peak with the smallest mass deviation;
            'all': all peaks within the error window.
    Returns:
        index (list): for each target the index of the matched peak (a list of int for
            'all'); -1 if no peak is within the error window ([-1] for 'all').
    '''
    mzs = spectrum[:, 0]
    index = []
    reversed_targets = targets
    if len(targets) > 1:
        reversed_targets = sorted(targets, reverse=True)
    end = len(mzs)
    for p in reversed_targets:
        # print("target:", p)
        m = []
        # print("=> [", 0, ",", end,"]")
        center = binarySearch(mzs, p, dev, 0, end)
        # print("center", center)
        if center is not None:
            r = matchedRangeWithMass(spectrum, center, p, dev)
            # print(r)
            m = list(range(r[0],r[1],1))
            # print("m", [spectrum[i,:] for i in m])
            end = center + 1
        else:
            # print("Warning: Peak", p, "is not found!")
            m = [-1]
        
        if method == 'maxInt':
            if len(m) > 1:
                ints = spectrum[r[0]:r[1],1]
                # print("mzs", spectrum[r[0]:r[1],0])
                # print("ints", spectrum[r[0]:r[1],1])
                index.append(m[np.array(ints).argmax()])
            else:
                index.append(m[0])
        elif method == 'closest':
            if len(m) > 1:
                index.append(m[np.argmin([massDeviation_modified(p, spectrum[j, 0]) for j in m])])
            else:
                index.append(m[0])
        elif method == 'all':
            index.append(m)
        # print(index)
    if len(index) > 1:
        index.reverse()
    return index

def spectrumAlignment(pl1, pl2, allowedDev, scoreType, o_type='dotProduct'):
    '''Align two spectra: match their peaks (sorted by m/z) one-to-one without crossing, maximizing
    the total matching score, by dynamic programming as in the Needleman-Wunsch algorithm (no gap
    penalty; two peaks can only be matched within allowedDev).
    Parameters:
        pl1, pl2 (numpy array of float): spectra sorted by m/z values increasingly
        allowedDev (float): mass deviation (modified, see massDeviation_modified)
        scoreType (str): score of a matched pair, 'sumIntDev' (sum of intensities/mass deviation) or 'dotProduct' (product of intensities)
        o_type (str): output, 'dotProduct' (cosine of matched peaks), 'index' (matched indices) or 'alignment'
            (default: 'dotProduct').
    Returns:
        'dotProduct': (float) the sum of the products of matched intensities divided by the norms of both
            whole spectra (0 if no peak is matched);
        'index': (list of int, list of int) indices of the matched peaks in pl1 and pl2;
        'alignment': (numpy array of float) one row per matched pair (m/z1, intensity1, m/z2, intensity2).
    '''
    def score_sumOfInt_dev(int1, int2, matchDev, allowedDev, scoreType):
        '''Score of a pair of peaks: 0 if their mass deviation is above allowedDev.'''
        if matchDev > allowedDev:
            return 0.0
        elif scoreType == 'sumIntDev':
            # set minimum mass allowedDeviation to avoid division by zero
            return (int1+int2)/matchDev if matchDev > 0.001 else (int1+int2)/0.001
        elif scoreType == 'dotProduct':
            return int1*int2

    def buildAlignment(pl1, pl2, matched1, matched2):
        '''Rows (m/z1, intensity1, m/z2, intensity2) of the matched pairs.'''
        alignment = []
        for i in range(len(matched1)):
            tmp = np.c_[pl1[matched1[i], :].reshape(1, 2), pl2[matched2[i], :].reshape(1, 2)]
            if len(alignment) == 0:
                alignment = tmp
            else:
                alignment = np.r_[alignment, tmp]
        return alignment

    n1 = np.shape(pl1)[0]
    n2 = np.shape(pl2)[0]
    # matrix[i, j] = best total score using the first i peaks of pl1 and the first j peaks of pl2
    matrix = np.zeros((n1+1, n2+1), dtype='float')
    scores = np.zeros((n1, n2), dtype='float')
    for i in range(n1):
        for j in range(n2):
            matchDev = massDeviation_modified(pl1[i, 0], pl2[j, 0])
            scores[i, j] = score_sumOfInt_dev(pl1[i, 1], pl2[j, 1], matchDev, allowedDev, scoreType)
            matched = matrix[i, j] + scores[i, j] if scores[i, j] > 0 else float('-inf')
            matrix[i+1, j+1] = max(matrix[i, j+1], matrix[i+1, j], matched)
    # backtracing
    matched1, matched2 = [], []
    i, j = n1, n2
    while i > 0 and j > 0:
        if scores[i-1, j-1] > 0 and matrix[i, j] == matrix[i-1, j-1] + scores[i-1, j-1]:
            matched1.append(i-1)
            matched2.append(j-1)
            i -= 1
            j -= 1
        elif matrix[i, j] == matrix[i-1, j]:
            i -= 1
        else:
            j -= 1
    matched1.reverse()
    matched2.reverse()
    if o_type == 'dotProduct':
        if len(matched1) == 0:
            return 0
        elif scoreType == 'sumIntDev':
            return np.dot(pl1[matched1, 1], pl2[matched2, 1])/(np.sqrt(np.sum(pl1[:, 1]*pl1[:, 1]))*np.sqrt(np.sum(pl2[:, 1]*pl2[:, 1])))
        elif scoreType == 'dotProduct':
            return matrix[n1, n2]/(np.sqrt(np.sum(pl1[:, 1]*pl1[:, 1]))*np.sqrt(np.sum(pl2[:, 1]*pl2[:, 1])))
    elif o_type == 'index':
        return matched1, matched2
    elif o_type == 'alignment':
        return buildAlignment(pl1, pl2, matched1, matched2)

def plotSpectrum(spectrum, intType, xlim=None, ylim=None, title=None, width=None, height=None, ax=None, labelNum=None, hline=None, color=None, labelTitle_size=18, topLabel_size=14, o_file=None, yticks_percent=True):
    '''Plot a spectrum as sticks.  With ax=None, a new figure is created and saved to o_file (or
    shown); with a given ax, the caller's figure is left open.  yticks_percent=True labels the y-axis
    0-100 for intensities normalized to a maximum of 1; with False, matplotlib chooses the ticks.
    Parameters:
        spectrum (numpy array of float): a spectrum (m/z, intensity).
        intType (str): 'original' (intensities as given) or 'normalized' (divided by the
            maximum).
        xlim, ylim (tuple of float): axis limits (default: None, i.e. automatic).
        title (str): title of the plot (default: None).
        width, height (float): figure size in inches, only for a new figure (default: None).
        ax (matplotlib Axes): axes to plot into (default: None, i.e. a new figure).
        labelNum (int): number of the most intense peaks labelled with their m/z (default:
            None, i.e. no labels).
        hline (list of float): heights of horizontal lines, e.g. thresholds (default: None).
        color (list of str): colors of the horizontal lines (default: None).
        labelTitle_size (int): font size of the axis labels and the title (default: 18).
        topLabel_size (int): font size of the tick labels; the m/z labels are 1.5 smaller
            (default: 14).
        o_file (str): output path for a new figure (default: None, i.e. show the plot).
        yticks_percent (bool): see above (default: True).
    '''
    mzs = spectrum[:,0]
    intensity = []
    if intType == 'original':
        intensity = spectrum[:,1]
    elif intType == 'normalized':
        intensity = spectrum[:,1]/np.max(spectrum[:,1])
    own_figure = ax is None
    if own_figure:
        if width is not None and height is not None:
            fig, ax = plt.subplots(figsize=(width, height))
        else:
            fig, ax = plt.subplots()
    for i in range(len(mzs)):
        x = [mzs[i]] * 2
        y = [0, intensity[i]]
        ax.plot(x, y, color='black')
    ax.axhline(y=0, color='black', linewidth=1, linestyle='-')
    ax.set_xlabel("m/z", fontsize=labelTitle_size)
    ax.set_ylabel("Relative intensity", fontsize=labelTitle_size)
    if yticks_percent:
        ax.set_yticks([1, 0.75, 0.5, 0.25, 0], ["100", "75", "50", "25", "0"])
    ax.tick_params(labelsize=topLabel_size)
    # show m/z labels (default: 5)
    if labelNum is not None:
        sortByInt = spectrum[spectrum[:, 1].argsort()[::-1]]
        # tops = sortByInt[:, :labelNum]
        for n in range(labelNum):
            ax.text(sortByInt[n, 0], sortByInt[n, 1], "{:.3f}".format(sortByInt[n, 0]), fontsize=topLabel_size-1.5, rotation=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if xlim is not None: ax.set_xlim(xlim[0], xlim[1])
    if ylim is not None: ax.set_ylim(ylim[0], ylim[1])
    if title is not None:
        ax.set_title(title, fontsize=labelTitle_size, pad=20)
    if hline is not None and color is not None:
        for i in range(len(hline)):
            ax.axhline(y=hline[i], color=color[i], linestyle='-', label='threshold:'+str(hline[i]))
        ax.legend()
    if own_figure:
        plt.tight_layout()  # room for long tick labels and the axis labels
        if o_file is not None:
            plt.savefig(o_file)
        else:
            plt.show()
        plt.close()

def mirrorPlot_multi(specList1, specList2, colList1, colList2, labelList1, labelList2, normalization=True, title=None, xlim=None, width=None, height=None, topLabels=None, o_path=None, text=None):
    '''Mirror plot of two groups of spectra: the spectra of specList1 point up, those of
    specList2 point down; the most intense peaks of each side are labelled with their m/z.
    Parameters:
        specList1, specList2 (list of numpy array of float): spectra (m/z, intensity).
        colList1, colList2 (list of str): one color per spectrum.
        labelList1, labelList2 (list of str): legend labels, one per spectrum.
        normalization (bool): divide each spectrum by its maximum (default: True).
        title (str): title of the plot (default: None).
        xlim (tuple of float): limits of the x-axis (default: None, i.e. automatic).
        width, height (float): figure size in inches (default: None).
        topLabels (int): number of m/z labels per side (default: None, i.e. 5).
        o_path (str): output path (default: None, i.e. show the plot).
        text (str): text shown above the plot (default: None).
    '''
    # normalize all spectra
    specLists = [specList1, specList2]
    dfs = [None, None]
    for l in range(2):
        for i in range(len(specLists[l])):
            spec = specLists[l][i].copy()
            if len(spec)!=0:
                if normalization:
                    spec[:,1] = spec[:,1]/np.max(spec[:,1])
                if dfs[l] is None:
                    dfs[l] = pd.DataFrame({'mz': list(spec[:,0]), 'int': list(spec[:,1]), 'specNum': i})
                else:
                    tmp = pd.DataFrame({'mz': list(spec[:,0]), 'int': list(spec[:,1]), 'specNum': i})
                    dfs[l] = pd.concat([dfs[l], tmp], ignore_index=True)
            else:
                if dfs[l] is None:
                    dfs[l] = pd.DataFrame({'mz': [], 'int': [], 'specNum': i})
    # plot
    if width is not None and height is not None:
        fig, ax = plt.subplots(figsize=(width,height))
    else:
        fig, ax = plt.subplots()
    # spectra
    legend_lines = []
    colorSwitch = lambda upOrDown, specNum: colList1[specNum] if upOrDown==0 else colList2[specNum] 
    for p in range(2):
        lastSpecNum = -1
        for i in range(dfs[p].shape[0]):
            x = [dfs[p].at[i, 'mz']] * 2
            if p == 0:
                y = [0, dfs[p].at[i, 'int']]
            else:
                y = [0, dfs[p].at[i, 'int']*-1]
            specNum = dfs[p].at[i, 'specNum']
            line, = ax.plot(x, y, color=colorSwitch(p, specNum), linewidth=2)
            if lastSpecNum != specNum:
                lastSpecNum = specNum
                legend_lines.append(line)
    ax.axhline(y=0, color='black', linewidth=1, linestyle='-')
    if xlim is not None: ax.set_xlim(xlim[0], xlim[1])
    
    # m/z labels (default: 5)
    labelNum = []
    switchLabelNum = lambda setting, df: setting if df.shape[0]>=setting else df.shape[0]
    if topLabels is not None:
        labelNum = [switchLabelNum(topLabels, dfs[0]), switchLabelNum(topLabels, dfs[1])]
    else:
        labelNum = [switchLabelNum(5, dfs[0]), switchLabelNum(5, dfs[1])]
    for j in range(2):
        sorted_df = None
        sorted_df = dfs[j].sort_values(by='int', ascending=False)
        top = sorted_df[:labelNum[j]]
        for n in range(labelNum[j]):
            if j == 0:
                ax.text(top.at[top.index[n],'mz'], top.at[top.index[n],'int'], str(round(top.at[top.index[n],'mz'],4)), fontsize=12, rotation=20)
            else:
                ax.text(top.at[top.index[n],'mz'], top.at[top.index[n],'int']*(-1)-0.02, str(round(top.at[top.index[n],'mz'],4)), fontsize=12, rotation=20)
    ax.ticklabel_format(useOffset=False)
    ax.legend(legend_lines, labelList1+labelList2, fontsize=15, loc='upper left')
    ax.set_xlabel("m/z", fontsize=20)
    ax.set_ylabel("Relative intensity", fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    if text is not None:
        plt.text(x=0.1, y=0.87, fontsize=11, transform=fig.transFigure, s=text)
        if title is not None:
            plt.suptitle(title, fontsize=20)
        plt.subplots_adjust(left=0.1, right=0.95, top=0.85, bottom=0.1)
    else:
        plt.subplots_adjust(left=0.07, right=0.97, top=0.95, bottom=0.07)
        if title is not None:
            plt.title(title, fontsize=20)
    if o_path is not None:
        plt.savefig(o_path)
        plt.close()
    else:
        plt.show()

