#! /bin/bash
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

cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
# Output folders from method_settings.py (the table and plot scripts read the same ones)
res=$(python3 -c "from method_settings import results_dir; print(results_dir)")
plots=$(python3 -c "from method_settings import plots_dir; print(plots_dir)")
mkdir -p $plots

######################### Data preparation ##########################
# Recalibration
python3 ../ref_preprocessing/recalibration_decision.py
# Write source files for dataset with two, one, and zero precursors in the profile spectra
python3 spectra_wDiffNumPrecursors.py

########################## 1st evaluation ###########################
root=${res}elite
# All clustering algo. with noise threshold for deconvolution 0.008
methods_all="kmeans kmeans_sw_wDist kmedoids DBSCAN HDBSCAN GMM kernel_kmeans_cosine kernel_kmeans_rbf kernel_kmeans_poly kernel_kmeans_laplacian"
t=0.008; o_decon=$root/int_thres_${t/./_}/decon
mkdir -p $o_decon
printf '%s\n' $methods_all | xargs -P 8 -I{} sh -c "python3 eval_clusterLabel.py {} elite $t $o_decon/ 2> $o_decon/{}.err"

# Calcuate metrics
o_metr=$root/int_thres_${t/./_}/metrics
mkdir -p $o_metr
printf '%s\n' $methods_all | xargs -P 8 -I{} sh -c "python3 eval_metrics.py $o_decon/{}_elite.csv > $o_metr/{}_elite.csv 2> $o_metr/{}.err"

# Top methods with different noise thresholds for deconvolution
thres_all="003 004 005 006 007"
for th in $thres_all; do
    mkdir -p $root/int_thres_0_$th/decon $root/int_thres_0_$th/metrics
done
for m in kmeans_sw_wDist kmedoids kernel_kmeans_laplacian kmeans; do
    echo "${m}_elite.csv"
	printf '%s\n' $thres_all | xargs -P 8 -I{} sh -c "python3 eval_clusterLabel.py $m elite 0.{} $root/int_thres_0_{}/decon/ 2> $root/int_thres_0_{}/decon/${m}.err"
    printf '%s\n' $thres_all | xargs -P 8 -I{} sh -c "python3 eval_metrics.py $root/int_thres_0_{}/decon/${m}_elite.csv > $root/int_thres_0_{}/metrics/${m}_elite.csv 2> $root/int_thres_0_{}/metrics/${m}.err"
done

# Computing running time (runs alone, after all jobs above have finished)
o_time=$root/runtime
mkdir -p $o_time
python3 eval_runtime.py kmedoids elite 0.008 > $o_time/kmedoids_elite_0_008.csv
python3 eval_runtime.py kmeans_sw_wDist elite 0.008 > $o_time/kmeans_sw_wDist_elite_0_008.csv
python3 eval_runtime.py kernel_kmeans_laplacian elite 0.008 > $o_time/kernel_kmeans_laplacian_elite_0_008.csv

########################## 2nd evaluation ###########################
root=${res}elite2Precur
o_decon=$root/decon; o_metr=$root/metrics
mkdir -p $o_decon $o_metr
printf '%s\n' correlation linearRegression | xargs -P 8 -I{} sh -c "python3 eval_clusterLabel.py {} elite2Precur $o_decon/"
printf '%s\n' correlation linearRegression | xargs -P 8 -I{} sh -c "python3 eval_metrics.py $o_decon/{}_elite2Precur.csv > $o_metr/{}_elite2Precur.csv"
printf '%s\n' 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 | xargs -P 8 -I{} sh -c "python3 eval_clusterLabel.py lassoRegression elite2Precur {} $o_decon/"
printf '%s\n' 0_1 0_2 0_3 0_4 0_5 0_6 0_7 0_8 0_9 1_0 | xargs -P 8 -I{} sh -c "python3 eval_metrics.py $o_decon/lassoRegression_elite2Precur_{}.csv > $o_metr/lassoRegression_elite2Precur_{}.csv"

# Remove all emtpy error files, if they were output.
find $res -name '*.err' -empty -delete

#################### Output tables and plots ########################
# Preprocessing
## Check the lengths and intensities of references
python3 eval0_refSpectra.py > ${plots}eval0_refSpectra.txt
## Check the size of profile spectra with noise threshold 0.3% and 0.8%
python3 eval0_profileSpecLength_PrecurNum.py > ${plots}eval0_profileSpecLength_PrecurNum.txt
## Check the mass deviations after recalibration 
python3 eval0_recalibrate.py > ${plots}eval0_recalibrate.txt
## Check the number of shared fragments in profile spectra
python3 eval0_commonFrag.py

# 1st evaluation (benchmarking against other clustering algorithms)
## Output performance table
python3 eval1_performTable.py > ${plots}eval1_performTable.txt
## One-sided Wilcoxon test based on MCC scores
python3 eval12_significance.py elite > ${plots}eval12_significance_elite.txt
## Cluster number output from different algorithms
printf '%s\n' 1 2 | xargs -P 8 -I{} sh -c "python3 eval1_optClusterNum.py {} > ${plots}eval1_optClusterNum_{}.txt"
## Performance with varied intensity thresholds for deconvolution
python3 eval1_scoreThresPlot.py > ${plots}eval1_scoreThresPlot.txt
## Comparison of running time of k-medoids, weighted k-means, and weighted kernel k-means(Laplacian)
python3 eval1_runtimePlot.py > ${plots}eval1_runtimePlot.txt

# 2nd evaluation (benchmarking against correlation- and regression-based methods)
# (also writes the one- and no-precursor subsets of the 1st evaluation to elite1Precur/elite0Precur)
mkdir -p ${res}elite1Precur/metrics ${res}elite0Precur/metrics
## Output performance tables
python3 eval2_performTable.py > ${plots}eval2_performTable.txt
## One-sided Wilcoxon test based on MCC scores, calculated on dataset with two, one, and zero authentic precursors in the profile spectrum
printf '%s\n' elite2Precur elite1Precur elite0Precur | xargs -P 8 -I{} sh -c "python3 eval12_significance.py {} > ${plots}eval12_significance_{}.txt"
## Performance of Lasso regression-based method with varing alpha
python3 eval5_alphaLassoPlot.py

# 3rd evaluation (in silico search)
python3 eval3_outMS_ref_recon.py > ${plots}eval3_outMS_ref_recon.txt
## After annotation using SIRIUS
python3 eval3_sirius_scatter.py > ${plots}eval3_sirius_scatter.txt

# 4th evaluation (visualization)
python3 eval4_profileClusterPlot.py ${res}elite/int_thres_0_008/decon/kmeans_sw_wDist_elite.csv
python3 eval4_mirrorPlot.py ${res}elite/int_thres_0_008/decon/kmeans_sw_wDist_elite.csv

# 5th check discarded clusters
python3 check_discarded.py ${res}elite/int_thres_0_008/decon/kmeans_sw_wDist_elite.csv > ${plots}check_discarded.txt