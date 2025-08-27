# Banking Customer Churn Prediction (R)

This project uses machine learning techniques in R to predict which bank customers are likely to churn (leave the bank). Using a dataset of over 10,000 customer records, the models identify key demographic, behavioral, and financial factors that influence churn and help banks target retention strategies.

## Highlights
- Implemented multiple models: Logistic Regression, Linear Regression, CART, k-Nearest Neighbors (kNN), and Naive Bayes
- Achieved accuracy in the mid–high 80% range
- Found tenure, account balance, and customer activity level as the most important predictors
- Includes R script, PDF report, and supporting visuals

## Collaboration Note
This project was completed as part of a team. I contributed to all aspects of the work, including data preparation, exploratory data analysis, model development, evaluation, and report writing. This repository contains a version of the project prepared for my personal portfolio.

## Files in this Repository
- `Bank_Churn_Analysis.R` – R script containing the full analysis and model code
- `Customer Churn Analysis - Banking Sector.pdf` – Written report explaining methods, findings, and recommendations

## How to Run
1. Download or clone this repository.
2. Open `Bank_Churn_Analysis.R` in RStudio.
3. Install required packages in R:
   ```r
   install.packages(c(
     "tidyverse",   # Data wrangling and visualization
     "caret",       # Preprocessing and modeling
     "ggplot2",     # Visualization
     "patchwork",   # Combine ggplots
     "dplyr",       # Data manipulation
     "readr",       # CSV reading
     "e1071",       # Naive Bayes
     "pROC",        # ROC analysis
     "gains",       # Gains analysis
     "rpart",       # CART analysis
     "rpart.plot"   # CART visualization
   ))

Run the script to reproduce the analysis and to view 
relevant visualizations and analyses. 

## Results
Top-performing models: k-Nearest Neighbors (kNN) and CART each achieved over 85% accuracy with well-balanced AUC scores.

kNN demonstrated exceptional sensitivity (97.40%), making it highly effective at flagging likely churners — a key need for bank retention strategies.

Key predictors: tenure, account balance, and customer activity level were the most influential in churn prediction.

Simpler, interpretable models like decision trees and instance-based learning outperformed linear methods (Logistic Regression, Linear Regression, Naive Bayes) in capturing complex customer behavior patterns.

Findings align with prior research (Verbeke et al., 2012; Khandani et al., 2010) showing that incorporating dynamic engagement metrics alongside demographic data improves model performance.

## License
This repository is for personal portfolio purposes and is not licensed for commercial use.