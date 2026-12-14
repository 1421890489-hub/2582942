# HTC Lab local demo

Open `../HTC_Demo.html` in a recent desktop Chrome or Edge browser. The page contains its model and all display code. It runs under `file://` with no web server or external requests. This model contains fitted parameters derived from the coursework workbook. Keep it in the permitted local environment. Do not publish the HTML, build cache, model or workbook.

## Purpose

The live view predicts the heat transfer coefficient for a selected fluid, paired saturation temperature and pressure, mass flux, heat flux, hydraulic diameter and vapour quality. The curve samples one variable while holding the others fixed. It describes one input combination. It is not an average over the population. The channel animation is schematic.

- Keys 1 through 3 select illustrative R134a scenarios. The first two differ in heat flux. The third changes vapour quality and compares its prediction with the second.
- Press 4 for the model comparison and permutation importance. Press 5 to inspect fluid errors starting with R290.
- F toggles full screen and R restores the reference. Leave numeric input fields with Enter before using shortcuts.

## Build from the supplied workbook

The optional build uses CPython 3.12.14 on Windows. Run these commands from this source directory with Python 3.12 installed. The supplied HTML does not require this setup. The build replaces the generated HTML and verification JSON.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_demo.py --book "..\..\kechengziyuan\boiling_data.xlsx"
```

- `build_demo.py` checks the workbook SHA-256, trains the models, assesses the portable forest and bundles the page. The checksum binds the report comparison to this workbook version.
- `interface.html`, `style.css` and `app.js` are source files for the page. The template needs the build step. Open the generated HTML during the presentation.
- `verification.json` contains the audit, scores of the three rebuilt estimators, per-fluid test results, permutation importance, versions and maximum test prediction discrepancy.
- The final HTML built twice with the same SHA-256 on the build machine. The reference digest is `24e1c9aeb8b39d29b6f85c11fc5cba979bf8d8f5acafec6679e455ece2741320`. Other Python builds can produce different compressed bytes.

## Data and evidence

The workbook's All_Data sheet uses row 2 as its header. The main sheet contains 16,440 rows before removing 18 complete duplicates. It has 14 distinct normalized fluid labels. The accompanying paper describes 13 fluids. The demo follows the workbook's main sheet and the coursework analysis. The separate summary sheets are excluded.

Using seed 42, split by fluid into 60% training and 40% remaining, then split the remaining rows equally by fluid. The three counts are 9,853, 3,284 and 3,285. Fit normalization and one-hot encoding on the training split. The model includes no source identifier, alternate labels or redundant unit conversions. Fluid-specific input ranges are marginal. The state menu pairs observed saturation values with at least five training occurrences. Single-input ranges cannot establish that a new joint combination is feasible.

The supplied coursework report and eight-slide presentation describe an analysis script that was absent from the source folder. This is a reconstruction for presentation. The forest settings of 300 trees and a minimum of two distinct samples per leaf were inferred by checking candidate settings against reported aggregate scores. The match does not establish identical original code or independent generalization. All test source labels appeared in training. Sixteen test cases also shared their seven inputs with at least one training case.

The comparison uses Table II of the MFE411TC coursework report. The training mean, Ridge with alpha 1 and Random Forest were refitted. Histogram gradient boosting and the neural network remain report-only results. Table III was checked against the recomputed per-fluid scores. The feature chart uses five test-set shuffles per variable, with all one-hot columns for fluid shuffled together. The increases in MAPE are percentage points. The design does not establish a causal effect or a dryout threshold.

## Verification

Chrome 159 was tested offline. The standalone page launched from disk. Changing all 14 fluids, both input endpoints for each slider, chart dragging, direct value entry, invalid-input handling, language switching, full screen, the five comparison metrics and the per-fluid detail controls were exercised. No page errors or external network requests were observed. The three illustrative predictions rounded to 6,204, 13,334 and 12,549 W/(m²·K).

A local check sent test inputs directly to the in-memory browser predictor and compared its output with the test measurements. The browser produced 9.04% MAPE, 1,590.1 RMSE, 777.9 MAE, R² of 0.944 and 95.5% within ±30%. RMSE and MAE are in W/(m²·K). The page itself does not contain a table of individual input and target pairs. The Python build replays the packed trees against every test input and stops on excessive conversion error.

The report and coursework instructions remain separate from this demo. Follow the module rules on data handling and disclosure of AI-assisted implementation. This source folder covers the demonstration and the three refits only.

