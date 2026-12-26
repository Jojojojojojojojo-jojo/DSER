# DSER · Dual-Scale Extent Refinement

**Industrial defect segmentation with limited pixel-level supervision**  
[中文说明](README_CN.md) · [Model weights](checkpoints.csv) · [Results](main_MACRO.csv) · [Experiments](experiments.zip)

How much of a faint scratch should a segmentation mask retain? DSER ranks pixels proposed at two resolutions using a frozen DINOv2 encoder and product-specific correction heads. Each annotated mask teaches a regression model what fraction of each rank interval belongs to the defect. The estimated counts guide mask size selection, followed by spatial refinement.

![DSER architecture, correction heads and example outputs](Fig2_Architecture.png)

## Four annotated defects per category

Each category also uses 16 normal references and eight normal calibration images. Scores are mean Dice (%) on defective queries in the project splits, averaged over support sets and three seeds. The four datasets receive equal weight in the overall mean.

| Dataset | Categories | High-resolution branch | DSER |
| --- | ---: | ---: | ---: |
| MVTec AD | 4 | 54.21 | 62.32 |
| VisA | 5 | 36.42 | 44.23 |
| BTAD | 3 | 50.64 | 53.16 |
| MPDD | 6 | 52.76 | 58.80 |
| **Mean** | **18 total** | **48.51** | **54.63** |

With ranking and decision rules held fixed, learning interval fractions reduced candidate count MAE by 33.8% and increased Dice by 1.46 percentage points over probability summation. Across 17 additional categories with support set A, DSER improved Dice over the high-resolution branch in all 17. Against direct summation, recall improved in 14 and Dice in seven. [KolektorSDD2](ksdd2_MACRO.csv) was evaluated separately.

![Matched defect segmentation crops and full-image Dice scores](Fig7_Examples.png)

[Motivation](Fig1_Motivation.png) · [Interval learning](Fig3_Intervals.png) · [Refinement](Fig4_Refinement.png) · [Budgets](Fig5_Budgets.png) · [Count accuracy](Fig6_Counts.png) · [Defect sizes](Fig8_Size.png) · [Additional categories](Fig9_Transfer.png)

## Archive guide

Run `python verify.py` after downloading the repository. Run `python verify.py --extract` to restore the two experiment directories and the 312 bundled heads to a new local directory named `restored`. The 192 auxiliary heads in [heads_history.zip](heads_history.zip) are kept separate. [Checkpoint index](checkpoints.csv) lists all 504 files. These are paired HC/LC heads for MVTec AD, VisA and BTAD. MPDD and external runs include fitted metadata and scores only.

- [Candidate features](adaptive.py), [size selection](decision.py) and [spatial refinement](pipeline.py) are browsable source copies. Run the packaged versions with their original imports and locks. The final configuration is called `Cap3` in experiment files.
- [Main](main_fits.zip), [additional](extension_fits.zip) and [KSDD2](ksdd2_fits.zip) fit records accompany the CSV results. [Timing](main_SPEED.csv) covers input through binary mask on an RTX 3080 Ti.
- The original Linux project layout, datasets, split manifests, frozen backbones and dependencies are required for GPU reproduction. See [setup](README_CN.md). The archived launcher checks the original WRN file even for preflight.
- Private research snapshot. Source notices and third-party license files are preserved in the experiment archive. Check permissions for code and dataset examples before public redistribution.
