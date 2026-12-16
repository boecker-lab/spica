# Get annotated references (DI-MS/MS, Orbitrap Elite)

The annotated reference spectrum contains only the peaks explained by the SIRIUS fragmentation trees;
peaks found in the blank are removed.

Run all commands in this folder.

## 1. Run SIRIUS and save the JSON of each tree

- `sirius_project/`: SIRIUS project, one folder per compound and run
  (`<n>_<compound>_<...>_pos_<run>`), each with the merged input spectrum `spectrum.ms`.
- `fragTree_ref/`: fragmentation tree of each compound as JSON (`<compound>.json`).

> **Note:** For 194A and 194F, we used two older measurements
(`194A_150ppm_pos.mzML` and `194F_20ppm_pos.mzML`) in `Data/`.  The reference spectra made from
them are very close to the re-measurements on MetaboLights (`194A_10ppm_pos.mzML`,
`194F_5ppm_pos.mzML`; cosine 0.996–0.999 at NCE 35 and 65).  We keep them just for
reproducibility.

## 2. Get the merged reference spectrum at each NCE

```bash
# Copy spectrum.ms of each compound from the SIRIUS project => ms_dir/<compound>.ms
bash renameMove.sh sirius_project/ ms_dir/
# Get merged spectrum at NCE 35 and 65
python3 siriusMsToList.py ms_dir/   # => sirius_merged_ref.csv
```

## 3. Get the merged annotated spectrum from each tree

```bash
python3 specJson.py fragTree_ref/   # => mergedSpecFromTree_ref.csv
# (the script appends: delete the file before a rerun)
```

For each fragment: theoretical m/z (annotated by SIRIUS), relative intensity, molecular formula and ion.

## 4. Map both spectra and the blanks

```bash
python3 mapRefWithAnnotation.py sirius_merged_ref.csv mergedSpecFromTree_ref.csv annotatedRef_wBlank_10ppm.csv
```

Only the compounds used in the mixtures are written.  For each reference spectrum (compound and NCE):

1. Merge peaks within 10 ppm (intensities are summed) and normalize to the base peak.
2. Match the annotated peaks one-to-one with the reference peaks (10 ppm).  Keep
   the matched peaks with their theoretical m/z and the reference intensity.
3. Match these peaks with the blank of the same nominal mass and NCE (blank files named in
   `source/MTBLS13066/testIsobars_pos.csv`, 10 ppm).  Write the blank m/z, or 0 if the peak is not in the
   blank.

Then mark by hand with `N` (6th column) the peaks to remove: m/z 97.0073 (C8, [M + H]+) in
194D_35 and 194G_35 (at NCE 65 it is in the blank).  `src/cms_data.loadAnnoRef` keeps the peaks with blank m/z 0 and without `N`.

**Final output:** `source/annotatedRef_wBlank_10ppm.csv`:
46 spectra of the 23 compounds measured with NCE 35 and 65, 953 peaks after removing blank and `N` peaks. 

