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

"""Read the SIRIUS fragmentation trees (JSON) and write their annotated peaks (step 3 of
getAnnoRef_workflow.md).

usage (in project/ref_preprocessing/): python3 specJson.py fragTree_ref/
    (the folder name ends with /)
Output: mergedSpecFromTree_ref.csv, appended (delete the file before a rerun): one block per
    tree, starting with the compound ID, then one line per fragment: theoretical m/z, relative
    intensity, molecular formula, ion.
"""
import json
import numpy as np
from os import listdir
import sys

    
class SpectrumJsonWriter:
    '''Write spectra (peak lists) in a JSON format with metadata fields (not used by the
    reference workflow).'''
    def __init__(self):
        self.data = dict()
        self.data["spectra"] = []
    
    def loadSpectrum(self, name, pl, metaData):
        '''Add a spectrum.
        Parameters:
            name (str): name of the spectrum.
            pl (list or numpy array of float): peak list (m/z, intensity).
            metaData: not used (the metadata field is written empty).
        '''
        spec = dict()
        spec["name"] = name
        spec["spectrumMetadata"] = {}
        spec["peaks"] = self.addPeak(pl) 
        self.data["spectra"].append(spec)

    def addPeak(self, pl):
        '''Convert a peak list into the list of peak dicts of the JSON format.
        Parameters:
            pl (list or numpy array of float): peak list (m/z, intensity).
        Returns:
            o (list of dict): one dict per peak.
        '''
        o = []
        pl = np.array(pl)
        if (np.shape(pl)[0]>0):
            for i in range(len(pl)):
                peak = dict()
                peak["mz"] = pl[i,0]
                peak["intensity"] = pl[i,1]
                peak["peakMetadata"] = {}
                peak["peakPairs"] = []
                peak["peakMatches"] = {}
                o.append(peak)
        return o

    def writeJson(self, path):
        '''Write all added spectra to a JSON file.
        Parameters:
            path (str): output path.
        '''
        with open(path, "w") as outfile:
            json.dump(self.data, outfile)


class JsonToSpectrum:
    '''Read the annotated peaks of a SIRIUS fragmentation tree (JSON).'''
    def __init__(self):
        self.source = None
        self.spectrum = []

    def getSpectrum(self, path):
        '''Load the fragments of a fragmentation tree into self.spectrum: one row per fragment,
        theoretical m/z (m/z minus the mass deviation in m/z given by SIRIUS), relative
        intensity, molecular formula and ion, sorted by m/z.
        Parameters:
            path (str): path of the JSON file of the tree.
        '''
        self.source = path
        in_file = open(path)
        lines = in_file.readlines()
        lines = ' '.join(lines)
        d = json.loads(lines)
        fragments = d['fragments']
        self.spectrum = []
        for frag in fragments:
            dev = frag['massDeviation']
            diff = float(dev[dev.find('(')+1 : dev.find('m/z')])
            mz = float(frag['mz'])-diff
            if (len(self.spectrum)==0):
                self.spectrum = np.array([mz, frag['relativeIntensity'], frag['molecularFormula'], frag['ion']]).reshape(1, 4)
            else:
                self.spectrum = np.r_[self.spectrum, [[mz, frag['relativeIntensity'], frag['molecularFormula'], frag['ion']]]]
        self.spectrum = self.spectrum[self.spectrum[:, 0].astype(float).argsort()]
        in_file.close()

    def writeSpectrum(self, path):
        '''Append the spectrum to a file: a line with the label (file name of the tree without
        .json), then one line per fragment.
        Parameters:
            path (str): the file path.
        '''
        label = self.source[self.source.rfind("/")+1 : self.source.find(".json")]
        with open(path, "a") as o_file:
            o_file.write(label+"\n")
            np.savetxt(o_file, self.spectrum, delimiter='\t', fmt="%s")


if __name__ == '__main__':
    ############################ Test for SpectrumJsonWriter #################### 
    # test = SpectrumJsonWriter()
    # test.loadSpectrum("Spec1", [[368.113616943359, 1.0],
    #                            [369.116424560547, 0.22293695825247925],
    #                            [370.118530273438, 0.0356188631288772],
    #                            [371.121459960938, 0.003988307568685688]], None)
    # test.loadSpectrum("Spec2", [[368.113616943359, 1.0],
    #                            [369.116424560547, 0.22293695825247925],
    #                            [370.118530273438, 0.0356188631288772]], None)
    # print(test.data)

    ############################ Test for JsonToSpectrum #######################
    # Load JSON of fragmentation trees
    reader = JsonToSpectrum()
    tree_dir = sys.argv[1]
    all_files = [f for f in listdir(tree_dir)]
    for f in all_files:
        reader.getSpectrum(tree_dir+f)
        spec = reader.spectrum[:,0:2].astype('float')
        index = np.array([i for i in range(np.shape(spec)[0])])
        alignment = np.c_[spec, index]
        alignment = alignment.astype(str)
        ionType = np.array([], dtype='U20')
        for r in range(np.shape(alignment)[0]):
            index = int(float(alignment[r, 2]))
            alignment[r, 2] = reader.spectrum[index, 2]
            ionType = np.append(ionType, reader.spectrum[index, 3])
        reader.spectrum = np.c_[alignment, ionType]
        reader.writeSpectrum("mergedSpecFromTree_ref.csv")
