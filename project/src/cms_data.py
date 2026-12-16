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

import numpy as np
import csv
import utils
from enum import Enum
import warnings
from pathlib import Path


# annoRef: made by ref_preprocessing/mapRefWithAnnotation.py (Dec 2026); recalPara: made by
# ref_preprocessing/recalibration_decision.py from this annoRef
# The mzML files of the mixtures and of the single compounds are those of MetaboLights
# (MTBLS13066), downloaded into Data/MTBLS13066/FILES/DERIVED_FILES/ (see README.md), and our
# re-measurement of 318AB_4 at NCE 35 in Data/remeasurement/; the tables with these paths are in
# source/MTBLS13066/.


class Instrument(Enum):
    '''Datasets used in the evaluation.
        OrbiElite: complete dataset containing 111 measurements of 63 mixtures.
        OrbiElite_w2Precursors: a subset of OrbiElite (60 measurements), in which the precursors
            of both authentic compounds are present in the chimeric spectra.
    Each value is a dict:
        mass (list of str): nominal masses of the compounds; reference spectra of other masses
            are dropped in DataForStatistics.loadAnnoRef().
        NCE (list of str): normalized collision energies.
        dataDir (str): folder of the mzML files, relative to MAIN_DIR.
        blankDir (str): folder of the averaged blank spectra, relative to MAIN_DIR.
        ref (str): table of the compounds in source/ (nominal mass, compound ID, exact mass, InChI,
            mzML file of the compound, blank files at NCE 35 and 65, molecular formula, compound
            name).
        annoRef (str): annotated reference spectra in source/.
        recalPara (str): recalibration parameters of each measurement in source/.
        shiftWin+blank (str): table of the measurements in source/ (mixture ID, NCE or '/' for
            MS1, mzML file, used scan range, averaged blank file).
    '''
    OrbiElite = {'mass': ['194', '280', '302', '318', '342'],
                 'NCE': ['35', '65'],
                 'dataDir': "Data/",
                 'blankDir': "Data/avg_blanks/orbi_elite/",
                 'ref': "MTBLS13066/testIsobars_pos.csv",
                 'annoRef': "annotatedRef_wBlank_10ppm.csv",
                 'recalPara': "recalibration_decision.csv",
                 'shiftWin+blank': "MTBLS13066/mix_pos_selected.csv"}
    
    OrbiElite_w2Precursors = {'mass': ['194', '280', '302', '318', '342'],
                 'NCE': ['35', '65'],
                 'dataDir': "Data/",
                 'blankDir': "Data/avg_blanks/orbi_elite/",
                 'ref': "MTBLS13066/testIsobars_pos.csv",
                 'annoRef': "annotatedRef_wBlank_10ppm.csv",
                 'recalPara': "recalibration_decision.csv",
                 'shiftWin+blank': "MTBLS13066/mix_w2Precur.csv"}

class DataForStatistics:
    '''A class loading information of the chimeric input run data: the files of the
    measurements and blanks, the reference spectra, the exact masses of the compounds and
    the recalibration parameters.  All paths are relative to MAIN_DIR (the folder that
    contains project/, source/ and Data/).
    Parameters:
        instrument (Instrument): the dataset; its value is stored in self.info.
        dev (int): mass deviation (ppm); only stored here (self.dev).
    '''
    MAIN_DIR = str(Path(__file__).resolve().parent.parent.parent)+'/'
    SOURCE_DIR = MAIN_DIR + 'source/'
    
    def __init__(self, instrument, dev):
        self.instrument = instrument
        self.info = instrument.value
        self.dev = dev
        self.dataDir = self.info['dataDir']
        self.shiftWinTable = self.info['shiftWin+blank']
        self.refTable = self.info['ref']
        self.blankDir = self.info['blankDir']
        self.refPath = dict() # {'194A_35': spectrum (np array), '194A_65': spectrum, ...}
        self.theoMasses = dict()
        self.shiftWinPath = dict() # {'194AB_1': {'35':{'MS2': PathToFile, 'blank_MS2':...}, '65':..., 'MS1':..., 'selectedScans_MS1':...}}
        self.blankRef = dict() # {'194': {'35': path, '65': path}}
        self.IDs = dict()
        self.selectedScans = dict() # {'194AB_1': {'MS1': '(1st scan, last scan)', 'MS2': '(1st scan, last scan)'},...}
        self.recalPara = dict()
    
    def loadAnnoRef(self):
        '''Load the annotated reference spectra (file info['annoRef']) into self.refPath,
        {'194A_35': numpy array (m/z, relative intensity), ...}, and their names into self.IDs.
        Each spectrum starts with a line holding its name (compound ID_NCE), followed by one
        line per peak.  Peaks found in the blank (5th column not 0) and peaks marked with N
        are left out; files without the blank column (4 columns) are read completely.
        Spectra whose nominal mass or NCE is not in info['mass'] / info['NCE'] are dropped.
        A reference loaded before is overwritten (with a warning).
        '''
        if len(self.refPath) != 0:
            warnings.warn("NOTE: The original reference data is not empty here. It'll be deleted!")
            self.refPath = dict()
        with open(self.SOURCE_DIR+self.info['annoRef'], 'r') as csv_file:
            csvReader = csv.reader(csv_file, delimiter='\t')
            name = None
            for l in csvReader:
                 # 1st column = theo. m/z, 2nd = rel. intensity, 
                 # 3rd = molecular formula, 4th = ionization
                 # 5th = blank m/z (0: not in the blank)
                 # then optional: blank intensity (older files) and N (manually removed peak)
                if len(l)>4 and float(l[4])==0.0 and 'N' not in l[5:]:
                    if len(self.refPath[name]) == 0:
                        self.refPath[name] = np.array([l[0], l[1]], dtype='float').reshape(1,2)
                    else:
                        spec = self.refPath[name]
                        self.refPath[name] = np.r_[spec, np.array([l[0], l[1]], dtype='float').reshape(1,2)]
                elif len(l) == 4: # For annotation file without blank mapping
                    if len(self.refPath[name]) == 0:
                        self.refPath[name] = np.array([l[0], l[1]], dtype='float').reshape(1,2)
                    else:
                        spec = self.refPath[name]
                        self.refPath[name] = np.r_[spec, np.array([l[0], l[1]], dtype='float').reshape(1,2)]
                elif len(l) == 1:
                    self.refPath[l[0]] = []
                    name = l[0]
        self.IDs = list(self.refPath.keys())
        for k in self.IDs:
            k_parts = k.split("_")
            if k_parts[0][:-1] not in self.info['mass'] or k_parts[1] not in self.info['NCE']:
                del self.refPath[k]
        self.IDs = list(self.refPath.keys())
    
    def loadTheoMz(self):
        '''Load the exact m/z values of the compounds from the table info['ref'] into
        self.theoMasses, {'194A': m/z, ...}.
        '''
        with open(self.SOURCE_DIR+self.refTable, 'r') as csv_file:
            csvReader = csv.reader(csv_file, delimiter='\t')
            next(csvReader, None)
            for l in csvReader:
                if len(l) > 4:
                    label = l[0]+l[1]
                    self.theoMasses[label] = float(l[2])

    def loadRef_blanks(self):
        '''Read the paths of the blank files from the table info['ref'] into self.blankRef,
        {'194': {'35': path, '65': path}, ...}.  For compounds with the same nominal mass, we
        use the same blank file.
        '''
        with open(self.SOURCE_DIR+self.refTable, 'r') as csv_file:
            csvReader = csv.reader(csv_file, delimiter='\t')
            next(csvReader, None)
            for l in csvReader:
                if len(l) >= 7:
                    mass = l[0]
                    if mass not in list(self.blankRef.keys()):
                        self.blankRef[mass] = {'35': self.MAIN_DIR+self.blankDir+l[5], '65': self.MAIN_DIR+self.blankDir+l[6]}


    def loadShiftWin_blanks(self):
        '''Load the paths of the measurements and their blanks from the table
        info['shiftWin+blank'] into self.shiftWinPath:
            {'194AB_1': {'35': {'MS2': path, 'selectedScans_MS2': (1st scan, last scan),
                                'blank_MS2': path},
                         '65': {...},
                         'MS1': path, 'selectedScans_MS1': (1st scan, last scan)}, ...}
        A row with NCE '/' holds the MS1 file of the mixture.  The MS2 scan ranges are used
        by the recalibration scripts (recalibration_decision.py, eval0_recalibrate.py); the
        deconvolution scripts set the scans themselves (method_settings.selectedScan1/2).
        '''
        def strToTuple(str):
            '''Convert "(1st scan, last scan)" to a tuple of int; "/" gives None.'''
            t = None
            try:
                if str != '/':
                    l = str[1:-1].split(',')
                    t = (int(l[0]), int(l[1]))
            except:
                raise Exception('The column of selected scans should be writen in format "(1st scan, last scan)" or "/"')
            return t 

        with open(self.SOURCE_DIR+self.shiftWinTable, 'r') as csv_file:
            csvReader = csv.reader(csv_file, delimiter='\t')
            next(csvReader, None)
            for l in csvReader:
                mixID, nce = l[0], l[1]
                if nce != '/':
                    if mixID not in list(self.shiftWinPath.keys()):
                        self.shiftWinPath[mixID] = {nce:{'MS2':self.MAIN_DIR+self.dataDir+l[2],
                                                         'selectedScans_MS2': strToTuple(l[3]),
                                                         'blank_MS2':None},
                                                         'MS1':None,
                                                         'selectedScans_MS1': None}
                    elif nce not in list(self.shiftWinPath[mixID].keys()):
                        self.shiftWinPath[mixID][nce] = {'MS2':self.MAIN_DIR+self.dataDir+l[2],
                                                         'selectedScans_MS2': strToTuple(l[3]),
                                                         'blank_MS2':None}
                    self.shiftWinPath[mixID][nce]['blank_MS2'] = self.MAIN_DIR+self.blankDir+l[4]
                else:
                    self.shiftWinPath[mixID]['MS1'] = self.MAIN_DIR+self.dataDir+l[2]
                    self.shiftWinPath[mixID]['selectedScans_MS1'] = strToTuple(l[3])

    def loadRecalibrationParameters(self):
        '''Load the recalibration parameters (file info['recalPara']) into self.recalPara,
        {'318AB_1_35': [h] or [h, s, a, b], ...}: h is the shift (ppm) for centering;
        s, a and b are only given if the spectrum is also scaled.
        '''
        if 'recalPara' in list(self.info):
            with open(self.SOURCE_DIR+self.info['recalPara'], "r") as recal_file:
                reader = csv.reader(recal_file, delimiter='\t')
                next(reader, None)
                for r in reader:
                    parameters = r[2:]
                    self.recalPara[r[0]+'_'+r[1]] = [float(n) for n in parameters]
    
    def recalibrateSpectrum(self, pl, ID):
        '''Recalibrate the m/z values of a spectrum (e.g. a reference spectrum) to a
        measurement, with the parameters loaded by loadRecalibrationParameters().
        Centering shifts every m/z value by h ppm (relative to m/z 200 below m/z 200, see
        utils.modiDevToDiff(...)); scaling adds (a ln(m/z) + b)(1/s - 1).
        Parameters:
            pl (numpy array of float): a spectrum (m/z, intensity).
            ID (str): the measurement, mixture ID and NCE (e.g. '318AB_1_35').
        Returns:
            recal (numpy array of float): the recalibrated spectrum (m/z, intensity).
        '''
        def logarithm(x, a, b):
            '''a ln(x) + b, the fitted scaling function of the recalibration.'''
            return a * np.log(x) + b
        parameters = self.recalPara[ID]
        recal = []
        if (len(parameters)==1): # centering ONLY
            h = parameters[0]
            recal = np.array([[utils.modiDevToDiff(h, mz)+mz for mz in pl[:, 0]], list(pl[:, 1])]).T
        else: # centering + scaling
            h, s, a, b = parameters[0], parameters[1], parameters[2], parameters[3]
            recal = np.array([[logarithm(mz, a, b)*(1/s-1)+mz+utils.modiDevToDiff(h, mz) for mz in pl[:, 0]], list(pl[:, 1])]).T
        return recal

