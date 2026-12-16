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

from PIL import Image


pngs = ['eval1_horizontal.png']
# pngs = ['workflow_name.png',
#         'algo.png',
#         'eval_match.png',
#         'strucAnno_wKmeans_compound.png',
#         'eval1_horizontal.png',
#         '302EH_2_65_example.png',
#         'metrics.png']
for png in pngs:
    im = Image.open(png)
    rgb_im = im.convert('RGB')
    rgb_im.save(png[:-4]+'.jpg')
