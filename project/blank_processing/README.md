# Averaged blank spectra (Orbitrap Elite)

`blank_processing.py` averages the MS2 scans of a blank measurement at one NCE and keeps the
peaks above a noise level.  The output files are in `Data/avg_blanks/orbi_elite/`.  They are used
for the mixtures (column `avg_blank` of `source/MTBLS13066/mix_pos_selected.csv`) and for the
reference spectra (`source/MTBLS13066/testIsobars_pos.csv`, see
[getAnnoRef_workflow.md](../ref_preprocessing/getAnnoRef_workflow.md)).

## Steps

1. `plotSpectraWithHline`: plot each MS2 scan of the blank relative to its TIC, with horizontal
   lines at 0.2 % to 0.6 %, and choose the noise level.  We used 0.3 % for all blanks.
2. `getAvgBlank`: average all MS2 scans at the given NCE (peaks within 3 ppm are summed across
   the scans and divided by the number of scans, `pre.averageSpectra`), then keep the peaks with
   an intensity of at least the noise level times the mean TIC of these scans.
   Output: m/z and absolute intensity, tab-separated, no header.

Set `i_file`, `mass`, `target_dir` and `ms2NoiseLevel` (one value per NCE) in the script, then run

```bash
python3 blank_processing.py
```

`blank_info.csv` lists, for each blank, the raw file, the NCEs, the noise level, the number of
averaged scans and the output files.

## Notes

- With a noise level of 0.3 %, the script reproduces all 13 MS2 blank files in
  `Data/avg_blanks/orbi_elite/` exactly (checked on 2 Dec 2026).
- 342: the raw blank has about 850 to 900 peaks per scan.  The averaged blank keeps one peak at
  NCE 35 and none at NCE 65, so blank removal has no effect on the 342 mixtures.
- In the workflow, a peak of the profile spectrum within 5 ppm of a blank peak is removed
  (`Workflow.preprocess`, `dev_blankRemoval=5`).
