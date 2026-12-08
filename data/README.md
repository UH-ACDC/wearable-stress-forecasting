# Data: `STREL_II_windows.csv`

De-identified, analysis-ready data for the paper. One row per five-minute window:
34,310 windows from 47 participants, 27 columns.

## Provenance

STREL II expands the STREL dataset from 24 to 47 frontline leaders (14 emergency health workers and
33 special police officers), recorded with the same protocol, devices and labelling methods:

> C. Rott et al., "STREL – Naturalistic Dataset and Methods for Studying Mental Stress and Relaxation
> Patterns in Critical Leading Roles," *IEEE Transactions on Affective Computing*, vol. 17, no. 1,
> pp. 334–347, 2026, doi:[10.1109/TAFFC.2025.3616270](https://doi.org/10.1109/TAFFC.2025.3616270).
> Original STREL data: [osf.io/qshv7](https://osf.io/qshv7/).

- **Physiology:** HRV indices computed by Kubios HRV for each five-minute window.
- **Stress label:** STREL's SNS-based method: a window is a stress window when its SNS index exceeds 1.0.
- **Activity label:** ground truth from the STREL protocol, assigned by the experimenter from daily
  debriefings and verified against GPS location and movement signals.
- **Traits:** demographics and Big Five personality scores from the study questionnaires.

**Ethics.** Approved by the Ethical Review Committee Inner City faculties (ERCIC), Maastricht University
(Application No. ERCIC_535_24_02_2024_Segers). All participants gave written informed consent.

## De-identification

1. **Variables:** only the 27 columns the analysis uses are included (of 49 in the study file). Other
   questionnaire items, such as recovery-experience scores and number of children, and labels the paper
   does not use are left out.
2. **Participants:** identified only by pseudonymous codes (T001–T048; T013 is not used), the same coding
   used in STREL. Names and other direct identifiers are not included.

## Columns

| Column | Description |
|---|---|
| `Participant` | Pseudonymous participant code (T001–T048) |
| `Date` | Recording day (m/d/yyyy) |
| `Time` | Window time stamp (m/d/yyyy h:mm). A few windows recorded after midnight carry the next day's date |
| `Day` | Study day: `WD1`, `WD2` ordinary working days; `CD` critical-mission day; `ND` non-working day |
| `Period` | Part of the day: `Morning` or `Afternoon` |
| `Profession` | `HP` emergency health worker; `SP` special police officer |
| `Age` | Age in years |
| `Gender` | `F` or `M` |
| `BMI` | Body-mass index (kg/m²) |
| `HR` | Mean heart rate in the window (bpm) |
| `RR` | Mean RR interval (s) |
| `Cadence` | Step cadence |
| `Speed` | Movement speed |
| `PNSindex` | Kubios parasympathetic (PNS) index |
| `SNSindex` | Kubios sympathetic (SNS) index; the signal the paper forecasts |
| `Stressindex` | Kubios (Baevsky) stress index |
| `HR_Baseline` | Participant's resting heart-rate baseline (bpm) |
| `HR_Normalized` | `HR` minus `HR_Baseline` (bpm) |
| `Activity_ML4` | Activity label: `Work`, `NonWork`, `Sleep`, `PA` (physical activity), `Driving`, `Unknown` |
| `PA_Activity` | Physical-activity level; `Sedentary` marks the windows used in the analysis |
| `SNS_Stress` | Stress label: `S` (SNS index > 1.0) or `NS` |
| `SNSindexThreshold` | SNS threshold used for `SNS_Stress` (1.0) |
| `Extraversion`, `Agreeableness`, `Conscientiousness`, `Neuroticism`, `Openness` | Big Five personality scores (range 2–10) |

Blank cells are missing values. Windows that are not sedentary-labelled have no `PA_Activity` or
`SNS_Stress` value and are excluded by the analysis; participant-level fields (profession, age, gender,
BMI, personality) are blank on some of these rows and are constant within a participant.

## How the analysis uses the file

`src/cohort.py` (step `build_windows`) applies the inclusion rules in `src/common.py`: sedentary windows
with a valid SNS stress label, and profession filled within participant. It writes `outputs/windows.csv`
with the 22,202 windows the paper analyses.

## License

The data are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the
paper and the STREL paper above when you use them.
