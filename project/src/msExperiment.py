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

from pyteomics import mzml
import numpy as np
import matplotlib.pyplot as plt


class MSExperiment:
    '''The scans of one mzML file (read with pyteomics).
    Attributes:
        source (str): path of the mzML file.
        scans (dict): {scan number: scan (dict from pyteomics)}.
        count (int): number of scans in the file.
    '''
    def __init__(self):
        self.source = ""
        self.scans = dict() #key=index, value=all information about a scan
        self.count = 0

    def readMzMLScan(self, path):
        '''Load all scans of a mzML file into self.scans; the scan number is taken from the
        scan id ("... scan=n").  Raises FileNotFoundError if the file does not exist.
        Parameters:
            path (str): path of the mzML file.
        '''
        reader = mzml.PreIndexedMzML(path)
        self.source = path
        self.count = len(reader)
        # auxiliary.print_tree(next(reader))
        for i in range(self.count):
            current = next(reader)
            tmp_id = current['id']
            scan_index = int(tmp_id[tmp_id.rfind('=')+1:len(tmp_id)])
            self.scans[scan_index] = current

    def centroided(self, scanNum):
        '''Check, whether a scan is centroided.
        Parameters:
            scanNum (int): scan number.
        Returns:
            True/False
        '''
        return 'centroid spectrum' in self.scans[scanNum]
    
    def whichMode(self, scanNum):
        '''Get the ion mode of a scan.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (str): 'positive', 'negative', or None if not given.
        '''
        if 'positive scan' in self.scans[scanNum]:
            return 'positive'
        elif 'negative scan' in self.scans[scanNum]:
            return 'negative'
        else:
            return None

    def getTotalScan(self):
        '''Get the number of scans in the file.
        Returns:
            (int): number of scans.
        '''
        return self.count
    
    def getCollisionEnergy(self, scanNum):
        '''Get the collision energy of a MS2 scan; raise a ValueError for MS1 scans.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): collision energy.
        '''
        if self.getMSLevel(scanNum) == 1:
            raise ValueError("MS1 scan knows nothing about collision energy!")
        else:
            return self.scans[scanNum]['precursorList']['precursor'][0]['activation']['collision energy']
    
    def getMSLevel(self, scanNum):
        '''Get the MS level of a scan.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (int): MS level (1 or 2).
        '''
        return self.scans[scanNum]['ms level']
    
    def getTotalIonCurrent(self, scanNum):
        '''Get the total ion current (TIC) of a scan.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): total ion current.
        '''
        return self.scans[scanNum]['total ion current']

    def getIsolationCenter(self, scanNum):
        '''Get the center (target m/z) of the isolation window of a MS2 scan; raise a
        ValueError for MS1 scans.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): target m/z of the isolation window.
        '''
        if self.getMSLevel(scanNum) == 1:
            raise ValueError("MS1 scan does not have isolation center!")
        else:
            return self.scans[scanNum]['precursorList']['precursor'][0]['isolationWindow']['isolation window target m/z']
    
    def getLeftOffset(self, scanNum):
        '''Get the lower offset of the isolation window of a MS2 scan (center - left
        boundary); raise a ValueError for MS1 scans.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): lower offset (m/z).
        '''
        if self.getMSLevel(scanNum) == 1:
            raise ValueError("MS1 scan does not have isolation window width!")
        else:
            return float(self.scans[scanNum]['precursorList']['precursor'][0]['isolationWindow']['isolation window lower offset'])

    def getRightOffset(self, scanNum):
        '''Get the upper offset of the isolation window of a MS2 scan (right boundary -
        center); raise a ValueError for MS1 scans.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): upper offset (m/z).
        '''
        if self.getMSLevel(scanNum) == 1:
            raise ValueError("MS1 scan does not have isolation window width!")
        else:
            return float(self.scans[scanNum]['precursorList']['precursor'][0]['isolationWindow']['isolation window upper offset'])

    def getIsolationWindowWidth(self, scanNum):
        '''Get the width of the isolation window of a MS2 scan.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): lower offset + upper offset (m/z).
        '''
        return self.getLeftOffset(scanNum)+self.getRightOffset(scanNum)

    def getTheoIsoWinRange(self, scanNum):
        '''Get the theoretical isolation range of several MS2 scans: from the lowest left
        boundary to the highest right boundary of their isolation windows.
        Parameters:
            scanNum (list of int): scan numbers of MS2 scans.
        Returns:
            (tuple of float): (left boundary, right boundary).
        '''
        range_min, range_max = float('inf'), float('-inf')
        for s in scanNum:
            center = self.getIsolationCenter(s)
            tmp = center-self.getLeftOffset(s)
            if tmp < range_min: range_min =  tmp
            tmp = center+self.getRightOffset(s)
            if tmp > range_max: range_max = tmp
        return (range_min, range_max)

    def getRT(self, scanNum):
        '''Get the retention time (scan start time) of a scan.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): retention time, in the unit of the mzML file (usually minutes).
        '''
        return float(self.scans[scanNum]['scanList']['scan'][0]['scan start time'])

    def getBasePeakIntensity(self, scanNum):
        '''Get the base peak intensity of a scan.
        Parameters:
            scanNum (int): scan number.
        Returns:
            (float): base peak intensity.
        '''
        return float(self.scans[scanNum]['base peak intensity'])

    def getMs1Scans(self):
        '''Get all MS1 scans, sorted by scan number.
        Returns:
            ms1Scans (dict): {scan number: scan (dict from pyteomics)}.
        '''
        ms1Scans = dict()
        keys = sorted(self.scans.keys())
        for k in keys:
            if self.getMSLevel(k) == 1:
                ms1Scans[k] = self.scans[k]
        return ms1Scans

    def getMs2Scans(self):
        '''Get all MS2 scans, sorted by scan number.
        Returns:
            ms2Scans (dict): {scan number: scan (dict from pyteomics)}.
        '''
        ms2Scans = dict()
        keys = sorted(self.scans.keys())
        for k in keys:
            if self.getMSLevel(k) == 2:
                ms2Scans[k] = self.scans[k]
        return ms2Scans

    def getPeakList(self, scan):
        '''Get the peak list of a scan, given by its scan number or by the scan itself.
        Parameters:
            scan (int or dict): scan number, or the scan (dict from pyteomics).
        Returns:
            (numpy array of float): peak list (m/z, intensity).
        '''
        s = None
        if isinstance(scan, int):
            s = self.scans[scan]
        elif isinstance(scan, dict):
            s = scan
        if (s != None):
            return np.column_stack([s['m/z array'], s['intensity array']])
        else:
            raise TypeError("The input should either be a scan number or the scan (dict) itself.")
   
    def getPeakLists(self, scanVector):
        '''Get the peak lists of several scans.
        Parameters:
            scanVector (list of int): scan numbers.
        Returns:
            pl (dict): {scan number: peak list (numpy array of m/z, intensity)}.
        '''
        pl = dict()
        for i in scanVector:
            pl[i] = np.column_stack([self.scans[i]['m/z array'], self.scans[i]['intensity array']])
        return pl
    
    def basePeakChromatogram(self, o_path=None):
        '''Plot the base peak chromatogram of the MS2 scans (x: retention time).  The scans
        are assumed to be numbered 1 to self.count.
        Parameters:
            o_path (str): output path of the plot (default: None, i.e. show the plot).
        '''
        basePeak_int = []
        rt = []
        for i in range(1, self.count+1):
            if self.getMSLevel(i)==2:
                basePeak_int.append(self.getBasePeakIntensity(i))
                rt.append(self.getRT(i))
        plt.figure(figsize=(20,10))
        plt.plot(rt, basePeak_int)
        plt.title("Base peak chromatogram", fontsize=20)
        plt.xlabel("Retention time", fontsize=20)
        plt.ylabel("Base peak intensity", fontsize=20)
        plt.yticks(fontsize=15)
        plt.xticks(fontsize=15)
        if o_path is not None:
            plt.savefig(o_path)
        else:
            plt.show()

    def totalIonCurrentProfile(self, title=None, o_path=None):
        '''Plot the total ion current of the MS2 scans (x: scan number).
        Parameters:
            title (str): title of the plot (default: None, i.e. "Profile of total ion
                current").
            o_path (str): output path of the plot (default: None, i.e. show the plot).
        '''
        ms2Scans = list(self.getMs2Scans().keys())
        TIC = [self.getTotalIonCurrent(i) for i in ms2Scans]
        plt.figure(figsize=(20,10))
        plt.plot(ms2Scans, TIC)
        if title is not None:
            plt.title(title, fontsize=20)
        else:
            plt.title("Profile of total ion current", fontsize=20)
        plt.xlabel("Scans", fontsize=15)
        plt.ylabel("Absolute intensity", fontsize=15)
        plt.yticks(fontsize=15)
        plt.xticks(fontsize=15)
        if o_path is not None:
            plt.savefig(o_path)
        else:
            plt.show()
