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

# Ranks of the correct molecular formula and structure in the SIRIUS annotation of the
# reconstructed and the reference spectra (in silico section).
# Reads: results/elite2Precur/anno_wKmeans.csv (ranks collected from the SIRIUS results) and
#   the molecular formulas in the compound table (testIsobars_pos.csv, read with src/cms_data.py).
# Writes: plots/struc_anno_wKmeans.jpg; the top-1/2/3/10 rates to stdout (eval_all.sh:
#   plots/eval3_sirius_scatter.txt).
# Run from project/eval/ (results/ and plots/ are relative to it; see method_settings.py).
# example: python3 eval3_sirius_scatter.py
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import re
import sys
from pathlib import Path
from matplotlib.lines import Line2D
sys.path.append(str(Path(__file__).parent.parent))
from src import cms_data as CMSdata


def transformMFRank(l):
    '''Convert a molecular-formula rank of anno_wKmeans.csv to int; 'empty' (no annotation)
    gives infinity.'''
    return int(l) if l != "empty" else float('inf')
    
def transformStrucRank(l):
    '''Convert a structure rank of anno_wKmeans.csv to int; 'no' (not found) gives -1 and
    'not bio' gives None.'''
    if l != "not bio":
        return -1 if l == "no" else int(l)
    else:
        return None

def loadDF_recon(rank, compoundLabel, nce, comment, ranks_d, col):
    '''Add the structure rank of a reconstructed spectrum and its plot color to ranks_d (changed
    in place): col['notFound'] for rank -1, col['correctPrecur'] if the comment says "corrected
    precursor", otherwise col['default'].
    Parameters:
        rank (int): structure rank (see transformStrucRank).
        compoundLabel (str): compound, e.g. '318A'.
        nce (str): '35' or '65'.
        comment (str): comment of anno_wKmeans.csv (may be NaN).
        ranks_d (dict): {compound: {'35': {'rank': [...], 'col': [...]}, '65': {...}}}.
        col (dict of str): colors 'notFound', 'correctPrecur' and 'default'.
    '''
    if compoundLabel not in list(ranks_d.keys()):
        ranks_d[compoundLabel] = {'35': {'rank': [], 'col': []},
                                  '65': {'rank': [], 'col': []}}
    ranks_d[compoundLabel][nce]['rank'].append(rank)
    if rank == -1:
        ranks_d[compoundLabel][nce]['col'].append(col['notFound'])
    else:
        if isinstance(comment, str) and "corrected precursor" in comment:
            ranks_d[compoundLabel][nce]['col'].append(col['correctPrecur'])
        else:
            ranks_d[compoundLabel][nce]['col'].append(col['default'])


def loadDF_ref(rank, compoundLabel, nce, ranks_d):
    '''Add the structure rank of a reference spectrum (converted with transformStrucRank) to
    ranks_d, {compound: {'35': [...], '65': [...]}} (changed in place).
    Parameters:
        rank (str): structure rank as in anno_wKmeans.csv.
        compoundLabel (str): compound, e.g. '318A'.
        nce (str): '35' or '65'.
        ranks_d (dict): the ranks collected so far.
    '''
    if compoundLabel not in list(ranks_d.keys()):
        ranks_d[compoundLabel] = {'35': [], '65': []}
    ranks_d[compoundLabel][nce].append(transformStrucRank(rank))


def plt_1compound1nce(rank_ref, rank_recon, col_ref, col_decon, xlabel, ytick_max, step, ax):
    '''Draw the structure ranks of one compound at one NCE: the ranks of the reference spectra as
    horizontal lines, those of the reconstructed spectra as points (failed annotations, rank -1,
    below 0).
    Parameters:
        rank_ref (list of int): ranks of the reference spectra.
        rank_recon (list of int): ranks of the reconstructed spectra.
        col_ref (str): color of the reference lines.
        col_decon (str or list of str): color(s) of the points.
        xlabel (str): label of the x-axis.
        ytick_max (int): end of the y ticks (exclusive).
        step (int): distance of the y ticks.
        ax (matplotlib Axes): axes to draw into.
    '''
    # Failed annotations (rank -1) are drawn below 0. With large ranks, -1 would hide behind the line at 0.
    y_fail = -1 if step == 1 else -0.05*ytick_max
    for r in rank_ref:
        ax.axhline(y=r, color=col_ref, linewidth=3, zorder=-1)
    ax.scatter([0.2*i for i in range(len(rank_recon))], [y_fail if r == -1 else r for r in rank_recon], s=30, color=col_decon, zorder=1)
    ax.axhline(y=0, color='black', linewidth=3)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_xticks([])
    ax.tick_params(labelsize=13)
    yticks = [y_fail] + list(range(0, ytick_max, step))
    ax.set_yticks(yticks, [""]+[str(x) for x in range(0, ytick_max, step)])
    ax.set_xlim(-0.2, 0.2*len(rank_recon))
    ax.set_ylim(bottom=1.5*y_fail)

def countTopN(ranks):
    '''Print the fractions of ranks 1, <= 2, <= 3 and <= 10 (top-1/2/3/10 rates), tab-separated;
    ranks <= 0 and infinity count as not found.
    Parameters:
        ranks (list of int or float): ranks of the correct annotation.
    '''
    r_num = len(ranks)
    r1, r2, r3, r10 = 0, 0, 0, 0
    for r in ranks:
        if r > 0 and r <= 10:
            r10 += 1
            if r <= 3:
                r3 += 1
                if r <= 2:
                    r2 += 1
                    if r == 1:
                        r1 += 1
    print(f"{r1/r_num:.3f}\t{r2/r_num:.3f}\t{r3/r_num:.3f}\t{r10/r_num:.3f}")
    
##############################################################################
from method_settings import results_dir, plots_dir, dev
o_dir = plots_dir
# Load data
df = pd.read_csv(results_dir + "elite2Precur/anno_wKmeans.csv", delimiter='\t')
d = CMSdata.DataForStatistics(CMSdata.Instrument.OrbiElite_w2Precursors, dev)
df_ref = pd.read_csv(d.SOURCE_DIR+d.refTable, delimiter='\t')
mf = dict()
for j in range(len(df_ref["ID"])):
    ID = str(df_ref.loc[j, "mass"]) + df_ref.loc[j, "ID"]
    mf[ID] = ID + ": " + df_ref.loc[j, "molecular formula"]

# molecular formua ranks
ranks_mf_ref_uni = dict()
ranks_mf_recon = [transformMFRank(r) for r in list(df['recon_mf_1'])] + [transformMFRank(r) for r in list(df['recon_mf_2'])]
ranks_mf_ref_paired = [transformMFRank(r) for r in list(df['ref_mf_1'])] + [transformMFRank(r) for r in list(df['ref_mf_2'])]

# molecular structure ranks
ranksCol_struc_recon, ranksCol_struc_ref = dict(), dict() # for scatter plot
ranks_struc_recon, ranks_struc_ref_uni = [], []
# reference rank for each reconstructed spectrum (same n as ranks_struc_recon)
ranks_struc_ref_paired = []

col_recon_dots = {"default": mcolors.CSS4_COLORS["deepskyblue"],
                  "correctPrecur": mcolors.CSS4_COLORS["grey"],
                  "notFound": 'black'}
col_ref_line = mcolors.CSS4_COLORS["yellowgreen"]

IDs = df['ID'] # mixture ID
for i in range(len(IDs)):
    ID = IDs[i]
    mass = re.search(r"^[0-9]+", ID).group(0)
    compoundID = list(re.search(r"[A-Z]+_", ID).group(0)[:-1])
    labels = [mass + c for c in compoundID]
    nce = str(df['nce'][i])
    for j in range(len(labels)):
        l_nce = labels[j]+"_"+nce
        if l_nce not in list(ranks_mf_ref_uni.keys()):
            ranks_mf_ref_uni[l_nce] = transformMFRank(df['ref_mf_'+str(j+1)][i])
    r1 = transformStrucRank(df['recon_struc_1'][i])
    r2 = transformStrucRank(df['recon_struc_2'][i])
    if r1 is not None:
        l = labels[0]
        loadDF_recon(r1, l, nce, df['recon_comment_1'][i], ranksCol_struc_recon, col_recon_dots)
        loadDF_ref(df['ref_struc_1'][i], l, nce, ranksCol_struc_ref)
        if len(ranksCol_struc_ref[l][nce]) == 1:
            ranks_struc_ref_uni.append(int(df['ref_struc_1'][i]))
        ranks_struc_recon.append(r1)
        ranks_struc_ref_paired.append(int(df['ref_struc_1'][i]))
    if r2 is not None:
        l = labels[1]
        loadDF_recon(r2, l, nce, df['recon_comment_2'][i], ranksCol_struc_recon, col_recon_dots)
        loadDF_ref(df['ref_struc_2'][i], l, nce, ranksCol_struc_ref)
        if len(ranksCol_struc_ref[l][nce]) == 1:
            ranks_struc_ref_uni.append(int(df['ref_struc_2'][i]))
        ranks_struc_recon.append(r2)
        ranks_struc_ref_paired.append(int(df['ref_struc_2'][i]))

print("Molecular formula annotation:")
print("Spectra\tn\tTop 1\tTop 2\tTop 3\tTop 10")
ranks_mf_ref_uni_l = list(ranks_mf_ref_uni.values())
print(f"References (unique)\t{len(ranks_mf_ref_uni_l)}", end='\t')
countTopN(ranks_mf_ref_uni_l)
print(f"References (paired)\t{len(ranks_mf_ref_paired)}", end='\t')
countTopN(ranks_mf_ref_paired)
print(f"Reconstructed\t{len(ranks_mf_recon)}", end='\t')
countTopN(ranks_mf_recon)
print()
print("Molecular structure annotation:")
# Count for references
print("Spectra\tn\tTop 1\tTop 2\tTop 3\tTop 10")
print(f"References (unique)\t{len(ranks_struc_ref_uni)}", end='\t')
countTopN(ranks_struc_ref_uni)
print(f"References (paired)\t{len(ranks_struc_ref_paired)}", end='\t')
countTopN(ranks_struc_ref_paired)
# Count for reconstructed spectra
print(f"Reconstructed\t{len(ranks_struc_recon)}", end='\t')
countTopN(ranks_struc_recon)

##############################################################################

# Just change the order of subplots according to the ranking
compounds = list(ranksCol_struc_ref.keys())
compounds.sort()
compounds.remove("342B")
compounds.remove("194H")
compounds = compounds + ["342B", "194H"]

# Plot
n_col = 6
n_row = 3
fig, axs = plt.subplots(n_row, n_col, figsize=(13, 14), squeeze=False)
id_subplot = -1
compoundIDs = list(ranksCol_struc_ref.keys())
for c in range(len(compounds)):
    l = compounds[c]
    for nce in ['35', '65']:
        if l in compoundIDs and len(ranksCol_struc_ref[l][nce]) > 0:
            id_subplot += 1
            recon = ranksCol_struc_recon[l][nce]['rank']
            ref = ranksCol_struc_ref[l][nce]
            point_colors = ranksCol_struc_recon[l][nce]['col']
            # find max. rank for plots 
            maxRank = max(max(recon), max(ref)) if len(recon)>0 else max(ref)
            step = 1
            ytick_max = 7
            if maxRank > 5:
                step = 10
                ytick_max = maxRank + 1
            # plot
            plt_1compound1nce(ref, recon, col_ref_line, point_colors, mf[l]+"\nNCE: "+nce, ytick_max, step, axs[id_subplot//n_col, id_subplot%n_col])
for row in range(n_row):
    axs[row, 0].set_ylabel("Structure ranking", fontsize=15)
# customized legend
legend_elements = [Line2D([0], [0], color=col_ref_line, lw=2, label='Reference'),
                   Line2D([0], [0], marker='o', color='w', label='Reconstructed',
                          markerfacecolor=col_recon_dots['default'], markersize=10),
                   Line2D([0], [0], marker='o', color='w', label='Reconstructed\n(used corrected\nprecursor m/z)',
                          markerfacecolor=col_recon_dots['correctPrecur'], markersize=10),
                   Line2D([0], [0], marker='o', color='w', label='Reconstructed\n(not found\nstructure)',
                          markerfacecolor='k', markersize=10)]
axs[2, 5].legend(handles=legend_elements, loc="center", fontsize=12)
axs[2, 5].set_axis_off()
plt.subplots_adjust(left=0.05, bottom=0.05, right=0.96, top=0.98, wspace=0.35, hspace=0.7)
fig.savefig(o_dir+"struc_anno_wKmeans.jpg")
