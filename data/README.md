# Data

The analysis uses the five-minute window file `Activity_Stress_data_N46.csv`
(47 frontline leaders; Kubios HRV indices, activity labels and questionnaire scores).

The file is **not included** in this repository. Access is available from the
corresponding author, subject to the study's consent and data-use terms.

Place the file here as:

    data/Activity_Stress_data_N46.csv

`src/cohort.py` (step `build_windows`) then applies the inclusion rules in `src/common.py`
(sedentary windows with a valid SNS stress label; group label filled within participant)
and writes `outputs/windows.csv` with 22,202 windows.
