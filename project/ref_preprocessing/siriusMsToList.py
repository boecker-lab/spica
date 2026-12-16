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

# Extract the merged reference spectra at NCE 35 and 65 from the SIRIUS input files (step 2 of
# getAnnoRef_workflow.md).  A spectrum starts at a line ">collision 35" or ">collision 65" and
# ends at the next empty line; the compound ID is the first 4 characters of the file name.
# Reads: [input folder]<compound>.ms (copied by renameMove.sh; the folder name ends with /).
# Writes: sirius_merged_ref.csv (overwritten): one block per spectrum, starting with
#   <compound>_<NCE>, then one line per peak: m/z, intensity.
# Run in project/ref_preprocessing/.
# example: python3 siriusMsToList.py ms_dir/
import os
import sys


i_dir = sys.argv[1]
o_file = "sirius_merged_ref.csv"
ms_path = os.listdir(i_dir)
with open(o_file, 'w') as o_file:
    for file in ms_path:
        print(file)
        ID = file[:4]
        reading = False
        with open(i_dir+file, 'r') as i_file:
            lines = i_file.readlines()
            for l in lines:
                if '>collision 35' in l or '>collision 65' in l: # <= TO change!
                    reading = True
                    spectrum = []
                    o_file.write(ID+'_'+l[11:13]+'\n')
                if (reading):
                    peak = l[:-1].split()
                    if (len(peak)==2):
                        # if (len(spectrum)!=0):
                        #     spectrum = np.r_[spectrum, [[float(peak[0]), float(peak[1])]]]
                        # else:
                        #     spectrum = [[float(peak[0]), float(peak[1])]]
                        o_file.write(peak[0]+'\t'+peak[1]+'\n')
                    elif (len(peak)==0):
                        reading = False
                        # spectrum[:,1] = spectrum[:,1]/np.max(spectrum[:,1])
                        # spectrum = pre.removeGroundNoise(spectrum, 0.001)                        

