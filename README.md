# SPICA: deconvolution of chimeric DI-MS/MS spectra

SPICA (Spectral Profile Intensity Clustering-based Assignment) reconstructs the MS/MS spectra of
the compounds in a chimeric direct-infusion MS/MS (DI-MS/MS) spectrum.  We used the measurements
acquired by the *shifting window* strategy: the isolation window (1 Da wide) is moved in steps of
0.02 Da across the precursor range, so every fragment ion has an intensity profile across the
scans.  Other instrument settings could also work, as long as the intensity profiles of peaks are
distinguishable.  SPICA clusters these profiles with weighted *k*-means (peak intensities as sample
weights) and chooses the number of clusters with the silhouette score.  It needs neither a spectral
library nor the precursor ions in the MS/MS spectra.  The reconstructed spectra can be used for
spectral library search and for *in silico* annotation, e.g. with SIRIUS.

This repository contains the code of SPICA, the nine other clustering methods and three
correlation- and regression-based methods it was compared with, and all scripts to reproduce the
results of the paper.

## Citation

Wei Tang, Arina Ivanova, Kai Dührkop, Fleming Kretschmer, Carsten Simon, Gerd Gleixner, and
Sebastian Böcker.  Deconvolution of Direct Infusion Chimeric Tandem Mass Spectra by Clustering
Intensity Profiles.  *(journal and DOI will be added after publication)*

## Repository content

```
project/
  src/                 SPICA and the other methods (class Workflow in workflow.py)
  eval/                method settings, evaluation scripts: deconvolution labels, metrics, tables and figures of the paper
  ref_preprocessing/   annotated reference spectra and recalibration (getAnnoRef_workflow.md)
  blank_processing/    averaged blank spectra (README.md)
  tutorial.ipynb       tutorial: deconvolute one measurement
  requirements.txt     package versions used for the paper
source/                tables: compounds, reference spectra, recalibration, measurements
  MTBLS13066/          the measurements with their file names on MetaboLights (to download them, see Data)
Data/
  avg_blanks/          averaged blank spectra
  remeasurement/       318AB_4 at NCE 35 and its blank (test data of the tutorial)
  194A_150ppm_pos.mzML, 194F_20ppm_pos.mzML
                       original measurements behind the reference spectra of 194A and 194F
```

## Installation

The results of the paper were computed with Python 3.10 on Ubuntu 22.04 and the package versions
in `project/requirements.txt`:

```bash
pip install -r project/requirements.txt
```

Later versions of tslearn (> 0.10.0) handle failed kernel *k*-means fits differently (see the
comment in `requirements.txt`).  `requirements.txt` includes JupyterLab for the tutorial.

## Quick start

```python
import sys
sys.path.insert(0, 'project')   # run from the repository root
from src.workflow import Workflow

# 1. Read the measurement (MS/MS scans 1-70) and its averaged blank
# MS1 spectra (path_ms1, noiseLevel1) and the blank are optional
w = Workflow('Data/remeasurement/318AB_4_3ppm_35.mzML', # must be centroided
             scanNum_sw=[i for i in range(1, 71)],
             blank_sw='Data/avg_blanks/orbi_elite/blank_318AB_35_re.csv', # averaged blank spectrum
             dev=3, # mass deviation (ppm)
             noiseLevel2=0.003) # noise level of the profile spectrum (0.3 %)

# 2. Build the profile spectrum; peaks with at least 0.8 % of the base peak are clustered
w.preprocess(template_int_thres=0.008)

# 3. Deconvolute with SPICA (settings: Workflow.SPICA_SETTINGS)
predict, recon = w.deconvolute('SPICA', min_cluster=3, keepRest=True)
# predict: cluster label of each peak
# recon: reconstructed spectra {cluster: numpy array (m/z, relative intensity)}
```

Without `random_states`, `deconvolute` draws new random seeds in every run, so the result can
differ slightly; the tutorial uses the seeds of the paper.

For more details, see `project/tutorial.ipynb`: it runs SPICA on the measurement in
`Data/remeasurement/` (a mixture of the isobaric compounds 318A and 318B at NCE 35) and compares
the reconstructed spectra with the reference spectra.

## Data

The MS1 and MS/MS spectra of the mixtures, the individual standards and the blanks are in
MetaboLights under [MTBLS13066](https://www.ebi.ac.uk/metabolights/MTBLS13066).  The evaluation reads 173 of the 174 mzML files of the 111 measurements (63 mixtures) and the 23 mzML files of the individual standards.

To download them (about 420 MB) into `Data/MTBLS13066/FILES/DERIVED_FILES/`, run the following
command from the repository root; it takes the file names from the tables in `source/MTBLS13066/`:

```bash
{ cut -f3 source/MTBLS13066/mix_pos_selected.csv; cut -f5 source/MTBLS13066/testIsobars_pos.csv | sed 's|^Data/||'; } | grep '^MTBLS13066/' | sort -u | while read p; do wget -nc -x -nH --cut-dirs=5 -P Data/ "http://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/$p"; done
```

Three measurements are not taken from MetaboLights: for mixture 318AB_4 at NCE 35 we used a
re-measurement, which is included, with its blank, in `Data/remeasurement/`; and the reference
spectra of 194A and 194F were made from their original measurements, which are included as
`Data/194A_150ppm_pos.mzML` and `Data/194F_20ppm_pos.mzML` (see
`project/ref_preprocessing/getAnnoRef_workflow.md`).

Other input files in `source/`:

| File | Contents |
|---|---|
| `MTBLS13066/testIsobars_pos.csv` | the 23 compounds: nominal mass, ID, exact mass, InChIKey, mzML file, blank files, molecular formula, compound name |
| `annotatedRef_wBlank_10ppm.csv` | annotated reference spectra (see `project/ref_preprocessing/getAnnoRef_workflow.md`) |
| `recalibration_decision.csv` | recalibration of the reference spectra to each measurement |
| `MTBLS13066/mix_pos_selected.csv` | the 111 measurements: mzML file, scan range, blank |
| `MTBLS13066/mix_w{2,1,0}Precur.csv` | the measurements whose profile spectrum contains the precursors of two, one or no compounds |
| `ref2Precursors_smiles.csv` | names and 2D SMILES of the compounds used for checking structure candidates in SIRIUS |

## Reproducing the results of the paper

All evaluation scripts are run from `project/eval/`.  `eval_all.sh` runs the whole evaluation:
deconvolution labels (`eval_clusterLabel.py`), metrics (`eval_metrics.py`), running times, and the
tables and figures of the paper (`eval0_*` to `eval5_*`, `eval12_significance.py`).  The results are written to `project/eval/results/`, the figures and the printed numbers to `project/eval/plots/` (set in `method_settings.py`, which also holds all parameters and random seeds).  The running times were
measured with 4 threads (`OMP_NUM_THREADS=4`).

Download the data first (see Data); `eval_all.sh` overwrites the results and figures in `project/eval/results/` and `project/eval/plots/`.

```bash
cd project/eval
bash eval_all.sh
```

## License

SPICA is licensed under the GNU Affero General Public License, version 3 (AGPL-3.0); see `LICENSE`.

## Contact

Wei Tang, Chair for Bioinformatics, Friedrich Schiller University Jena
