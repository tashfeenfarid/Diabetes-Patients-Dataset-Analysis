# Diabetes Dataset Analysis

A data visualization and exploratory analysis project on a 100,000-record diabetes dataset, examining how demographics, lifestyle factors, comorbidities, and clinical measurements relate to diabetes prevalence.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-data%20analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

This project explores a diabetes patient dataset to answer a set of analytical questions across four areas:

- **Demographics** — age, gender, and race patterns in diabetes prevalence
- **Lifestyle factors** — smoking history and its relationship to diabetes and heart disease
- **Medical conditions** — how hypertension and heart disease compound diabetes risk
- **Clinical measurements** — BMI, HbA1c, and blood glucose, including correlation analysis

The full write-up, all charts, and the final report are included in this repo.

## Dataset

| | |
|---|---|
| **Records** | 100,000 patients |
| **Target variable** | `diabetes` (0 = non-diabetic, 1 = diabetic) |
| **Class balance** | 8,500 diabetic (8.5%) / 91,500 non-diabetic (91.5%) |
| **Features** | age, gender, race (one-hot encoded), hypertension, heart disease, smoking history, BMI, HbA1c level, blood glucose level |

> The dataset is not included in this repository due to size. Place `diabetes_dataset.csv` in the project root before running the notebook.

## Repository Structure

```
diabetes-analysis/
├── diabetes_analysis.ipynb        # Main notebook — full analysis with code, notes, and charts
├── diabetes_analysis_report.pdf   # Written report covering all findings, chart-by-chart
├── screenshots/                   # All chart images (PNG), also embedded in the notebook/report
│   ├── 01_age_group_analysis.png
│   ├── 02_gender_analysis.png
│   ├── ...
│   └── 15_correlation_heatmap.png
└── README.md
```

## Key Findings

- **Blood glucose (r ≈ 0.42) and HbA1c (r ≈ 0.40)** are the strongest predictors of diabetes — unsurprising, since they're the clinical markers used to diagnose it. Both show a sharp separation at their standard diagnostic thresholds (126 mg/dL and 5.7%).
- **Age** is a strong secondary factor: diabetes prevalence rises from 0.5% (under 18) to 20% (61–80).
- **Comorbidities compound risk sharply** — patients with both hypertension and heart disease have a 39.1% diabetes rate, versus 6.1% with neither condition.
- **BMI** is higher on average among diabetic patients (32.0 vs. 26.9) but correlates only weakly with blood glucose directly (r ≈ 0.09).
- **Race** shows minimal variation in this dataset (8.2%–8.7% across all groups).
- **Smoking history** — particularly "former" smokers — is associated with higher diabetes and heart disease rates than "never" smokers.

<p align="center">
  <img src="screenshots/09_comorbidity_combos.png" width="500" alt="Diabetes rate by comorbidity combination">
</p>

<p align="center"><i>Diabetes prevalence roughly quadruples when both hypertension and heart disease are present.</i></p>

## Tech Stack

- **Python 3** — pandas, numpy
- **Visualization** — matplotlib, seaborn
- **Environment** — Jupyter Notebook

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/tashfeenfarid/diabetes-analysis.git
   cd diabetes-analysis
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn jupyter
   ```

3. Add the dataset (`diabetes_dataset.csv`) to the project root.

4. Launch the notebook:
   ```bash
   jupyter notebook diabetes_analysis.ipynb
   ```

## Report

The full report (`diabetes_analysis_report.pdf`) walks through every chart with commentary, and closes with a summary of the major risk factors and a practical recommendation based on the findings.

## Author

**Tashfeen Farid**
Full-Stack Software Engineer | AI & RAG Systems

- GitHub: [github.com/tashfeenfarid](https://github.com/tashfeenfarid)
- LinkedIn: [linkedin.com/in/tashfeenfarid](https://linkedin.com/in/tashfeenfarid)
- Portfolio: [my-portfolio-nu-five-n3tzsuldir.vercel.app](https://my-portfolio-nu-five-n3tzsuldir.vercel.app/)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
