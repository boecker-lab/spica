#!/bin/bash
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


# copy spectrum.ms from output of SIRIUS into a new directory
# (step 2 of getAnnoRef_workflow.md).  Every run folder <n>_<compound>_<...> of the SIRIUS
# project gives <output folder><compound>.ms ('-' removed from the name, e.g. 302-E => 302E);
# a later run of the same compound overwrites an earlier one.
# usage (in project/ref_preprocessing/; the input folder is relative and ends with /):
#   bash renameMove.sh sirius_project/ ms_dir/
# cd $1
content=$(ls $1)

IFS=$'\n':
for c in $content; do
	IFS="_"
    if [ -d "$1$c" ]; then
        read -a splitArray <<< "$c"
        # printf '%s\n' "${splitArray[@]}" # print everything in array
        newname="${splitArray[1]}.ms"
		newname="${newname//-}"
        if [[ ${2: ${#2}-1} == "/" ]]; then
            cp "$PWD/$1$c/spectrum.ms" "$2$newname"
        else
            cp "$PWD/$1$c/spectrum.ms" "$2/$newname"
        fi
    fi
done
