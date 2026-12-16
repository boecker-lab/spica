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

# Size of the cleaned reference spectra used by the 111 mixtures (Data acquisition: "have between
# 4 and 53 peaks; the smallest peak has a relative intensity of 0.0007 %").  The reference file is
# set in cms_data.py (annoRef); loadAnnoRef removes the blank peaks and the peaks marked N.
# Relative intensity = fraction of the base peak before cleaning, as in Table S9.
# Writes: the statistics to stdout (eval_all.sh: plots/eval0_refSpectra.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval0_refSpectra.py
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from src import cms_data as CMSdata


from method_settings import dev

d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite, dev)
d.loadAnnoRef()
d.loadShiftWin_blanks()

# reference spectra of both compounds of each mixture (ID and NCE)
used, n_mix = set(), 0
for ID in d.shiftWinPath:
    mass = re.search(r"^[0-9]+", ID).group(0)
    compounds = re.search(r"[A-Z]+_", ID).group(0)[:-1]
    for nce in d.info['NCE']:
        if nce in d.shiftWinPath[ID]:
            used.update(mass + c + '_' + nce for c in compounds)
            n_mix += 1

sizes = {r: d.refPath[r].shape[0] for r in sorted(used)}
n_min, n_max = min(sizes.values()), max(sizes.values())
int_min, mz_min, ref_min = min((d.refPath[r][i, 1], d.refPath[r][i, 0], r)
                               for r in used for i in range(sizes[r]))
print(d.info['annoRef'] + ":", len(used), "reference spectra used by", n_mix, "mixtures")
print("number of peaks:", n_min, "to", n_max,
      "(min:", ', '.join(r for r in sizes if sizes[r] == n_min) + ";",
      "max:", ', '.join(r for r in sizes if sizes[r] == n_max) + ")")
print("smallest relative intensity: %.4f %%" % (int_min*100), "(%s, m/z %.4f)" % (ref_min, mz_min))
