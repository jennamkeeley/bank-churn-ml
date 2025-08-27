# CHANGE THE WORKING DIRECTORY TO LEAD TO WHERE THE DATASET IS STORED ON YOUR LOCAL MACHINE

#=============================================================================================#
#                                  LIBRARIES USED IN PROJECT                                  #
#=============================================================================================#
# Load necessary libraries
library(tidyverse)    # Data wrangling and visualization
library(caret)        # Preprocessing and modeling
library(ggplot2)      # Visualization
library(patchwork)    # For combining ggplots
library(dplyr)        # Data manipulation
library(readr)        # CSV reading
library(e1071)        # Naive Bayes
library(pROC)         # ROC analysis
library(gains)        # Gains analysis
library(rpart)        # CART analysis
library(rpart.plot)   # CART analysis


#=============================================================================================#
#                    BEGIN DATA PREPROCESSING AND FEATURE ENGINEERING                         #
#=============================================================================================#


# Set working directory
setwd("~/Desktop/IS 432")


# Load original dataset
bank.df <- read.csv("Customer-Churn-Records.csv")


# Step 1: Drop unnecessary columns
bank.df <- bank.df %>% select(-RowNumber, -CustomerId, -Surname)
C
# Step 2: Convert necessary variables to factors
bank.df$Gender <- as.factor(bank.df$Gender)
bank.df$Geography <- as.factor(bank.df$Geography)
bank.df$`Card.Type` <- as.factor(bank.df$`Card.Type`)
bank.df$Exited <- as.factor(bank.df$Exited)


# Step 3: Feature Engineering


# (1) Age Grouping
bank.df <- bank.df %>%
  mutate(AgeGroup = case_when(
    Age < 30 ~ "<30",
    Age >= 30 & Age < 46 ~ "30-45",
    Age >= 46 & Age < 61 ~ "46-60",
    Age >= 61 ~ "60+"
  ),
  AgeGroup = as.factor(AgeGroup))


# (2) Convert HasBalance to Binary 
bank.df <- bank.df %>%
  mutate(HasBalance = ifelse(Balance > 0, 1, 0))


# (3) Active Products & Credit_Age
bank.df <- bank.df %>%
  mutate(
    Credit_Age = CreditScore * Age,
    Active_Products = IsActiveMember * NumOfProducts
  )


# (4) High Risk Profile
bank.df <- bank.df %>%
  mutate(HighRiskProfile = ifelse(CreditScore < 600 & IsActiveMember == 0 & NumOfProducts >= 2, 1, 0))


# (5) Balance to Salary Ratio
bank.df <- bank.df %>%
  mutate(BalanceToSalary = ifelse(EstimatedSalary == 0, 0, Balance / EstimatedSalary))


# (6) Tenure Grouping
bank.df <- bank.df %>%
  mutate(TenureGroup = case_when(
    Tenure <= 2 ~ "New",
    Tenure <= 5 ~ "Mid-Term",
    Tenure > 5 ~ "Loyal"
  ),
  TenureGroup = as.factor(TenureGroup))


# (7) Loyalty Score
bank.df <- bank.df %>%
  mutate(LoyaltyScore = (Tenure * IsActiveMember) + (Satisfaction.Score * 2) - Complain)


#=============================================================================================#
#         END OF DATA PREPROCESSING AND FEATURE ENGINEERING                                   #
#=============================================================================================#


#=============================================================================================#
#       BEGIN DATA VALIDATION, NORMALIZATION, AND CROSS-VALIDATION SETUP                      #
#=============================================================================================#


# Step 4: Convert 'Exited' to "yes"/"no" format for caret
bank.df$Exited <- factor(ifelse(bank.df$Exited == 1, "yes", "no"))


# Step 5: Normalize numeric features
numeric_cols <- sapply(bank.df, is.numeric)
preproc <- preProcess(bank.df[, numeric_cols], method = c("center", "scale"))
bank_scaled <- predict(preproc, bank.df)


# Step 6: Save processed version (preserve original CSV)
write.csv(bank_scaled, "Bank_Churn_Processed.csv", row.names = FALSE)


# Step 7: Stratified 70/30 Train-Test Split
set.seed(123)
split_index <- createDataPartition(bank_scaled$Exited, p = 0.7, list = FALSE)
train.df <- bank_scaled[split_index, ]
holdout.df <- bank_scaled[-split_index, ]


# Step 8: Set up 10-Fold Cross-Validation
ctrl <- trainControl(
  method = "cv",
  number = 10,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = TRUE
)


# Optional: Check class balance
cat("Class Distribution in Full Data:\n")
print(prop.table(table(bank_scaled$Exited)))


#=============================================================================================#
#             END OF DATA VALIDATION, NORMALIZATION, AND CROSS-VALIDATION                     #
#=============================================================================================#


# Plot 1: Churn Class Distribution
p1 <- ggplot(bank_scaled, aes(x = Exited, fill = Exited)) +
  geom_bar() +
  scale_fill_manual(values = c("#00AFBB", "#FC4E07")) +
  labs(title = "Churn Class Distribution", x = "Exited", y = "Count") +
  theme_minimal()


# Plot 2: Loyalty Score Distribution by Churn
p2 <- ggplot(bank_scaled, aes(x = LoyaltyScore, fill = Exited)) +
  geom_density(alpha = 0.6) +
  labs(title = "Loyalty Score Distribution by Churn", x = "Loyalty Score", y = "Density") +
  theme_minimal()


# Plot 3: Balance to Salary Ratio by Churn Status
p3 <- ggplot(bank_scaled, aes(x = Exited, y = BalanceToSalary, fill = Exited)) +
  geom_boxplot() +
  labs(title = "Balance to Salary Ratio by Churn Status", x = "Exited", y = "BalanceToSalary Ratio") +
  theme_minimal()


# Plot 4: Proportion of Churn by Tenure Group
p4 <- ggplot(bank_scaled, aes(x = TenureGroup, fill = Exited)) +
  geom_bar(position = "fill") +
  labs(title = "Proportion of Churn by Tenure Group", y = "Proportion", x = "Tenure Group") +
  scale_fill_manual(values = c("#00AFBB", "#FC4E07")) +
  theme_minimal()


# Combine all plots into a dashboard layout (2x2 grid)
dashboard <- (p1 | p2) / (p3 | p4)


# Display the dashboard
dashboard


#=============================================================================================#
#                            BEGIN EXPLORING DIFFERENT MODELS                                 #
#=============================================================================================#
#=============================================================================================#
#                                 BEGIN Logistic Regression                                   #
#=============================================================================================#


# Subset the features for logistic regression from the existing train.df and holdout.df
logit_vars <- c("CreditScore", "Geography", "Gender", "Age", "Balance", 
                "EstimatedSalary", "Tenure", "IsActiveMember", "NumOfProducts", "Exited")


train_logit <- train.df[, logit_vars]
test_logit <- holdout.df[, logit_vars]


# Train logistic regression model
log_model <- glm(Exited ~ ., data = train_logit, family = "binomial")


# Predict on holdout set
prob_preds <- predict(log_model, newdata = test_logit, type = "response")
class_preds <- ifelse(prob_preds > 0.5, "yes", "no") %>% factor(levels = c("no", "yes"))


# Confusion matrix and performance metrics
cm <- confusionMatrix(class_preds, test_logit$Exited, positive = "yes")
acc <- cm$overall["Accuracy"]
kappa <- cm$overall["Kappa"]
sens <- cm$byClass["Sensitivity"]
spec <- cm$byClass["Specificity"]
roc_obj <- roc(test_logit$Exited, prob_preds)
auc_val <- auc(roc_obj)


# Display metrics
cat(sprintf("Accuracy: %.2f%%\n", acc * 100))
cat(sprintf("Kappa: %.4f\n", kappa))
cat(sprintf("Sensitivity (True Positive Rate): %.2f%%\n", sens * 100))
cat(sprintf("Specificity (True Negative Rate): %.2f%%\n", spec * 100))
cat(sprintf("AUC (Area Under the Curve): ~%.2f\n", auc_val))
cat("\nConfusion Matrix:\n")
print(cm$table)


# Feature importance via coefficients
coef_df <- summary(log_model)$coefficients
coef_df <- as.data.frame(coef_df)
coef_df$Feature <- rownames(coef_df)
rownames(coef_df) <- NULL


coef_df <- coef_df %>%
  select(Feature, Estimate = Estimate, `p-value` = `Pr(>|z|)`) %>%
  arrange(desc(abs(Estimate)))


# Plot coefficients
ggplot(coef_df[-1, ], aes(x = reorder(Feature, Estimate), y = Estimate)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  geom_hline(yintercept = 0, color = "red", linetype = "dashed") +
  coord_flip() +
  theme_minimal() +
  labs(title = "Logistic Regression Coefficients",
       x = "Feature", y = "Estimate")


#=============================================================================================#
#                                 END Logistic Regression                                     #
#=============================================================================================#
#=============================================================================================#
#                                 BEGIN Linear Regression                                     #
#=============================================================================================#


# Step 1: Copy preprocessed dataset for regression analysis
bank_lm <- bank.df  # Uses the feature-engineered but unscaled dataset


# Step 2: Stratified 60/40 Split (based on CreditScore)
set.seed(123)
idx <- createDataPartition(bank_lm$CreditScore, p = 0.6, list = FALSE)
train_lm <- bank_lm[idx, ]
holdout_lm <- bank_lm[-idx, ]


# Step 3: Train linear regression model
lm_model <- lm(CreditScore ~ Age + Gender + Geography + Balance + IsActiveMember +
                 LoyaltyScore + BalanceToSalary + TenureGroup + Active_Products,
               data = train_lm)


# Step 4: Model Summary
summary(lm_model)


# Step 5: Predict on holdout set
predictions <- predict(lm_model, newdata = holdout_lm)


# Step 6: Compare predicted vs actual (first 10 records)
comparison_df <- data.frame(
  Predicted = round(predictions[1:10], 2),
  Actual = holdout_lm$CreditScore[1:10],
  Residual = holdout_lm$CreditScore[1:10] - predictions[1:10]
)
print(comparison_df)


# Step 7: Model performance metrics
rmse <- sqrt(mean((holdout_lm$CreditScore - predictions)^2))
mae <- mean(abs(holdout_lm$CreditScore - predictions))
r2 <- summary(lm_model)$r.squared
actual_mean <- mean(holdout_lm$CreditScore)
pseudo_accuracy <- 100 - (rmse / actual_mean) * 100


cat("Holdout RMSE      :", round(rmse, 2), "\n")
cat("Holdout MAE       :", round(mae, 2), "\n")
cat("Training R²       :", round(r2, 4), "\n")
cat("Estimated Accuracy:", round(pseudo_accuracy, 2), "%\n")


# Step 8: Plots (for Appendix)


# (1) Credit Score Distribution
ggplot(bank_lm, aes(x = CreditScore)) +
  geom_histogram(binwidth = 20, fill = "steelblue", color = "black", alpha = 0.7) +
  labs(title = "Distribution of Credit Scores", x = "Credit Score", y = "Frequency") +
  theme_minimal()


# (2) Credit Score vs Age
ggplot(bank_lm, aes(x = Age, y = CreditScore)) +
  geom_point(alpha = 0.5, color = "darkblue") +
  geom_smooth(method = "lm", se = FALSE, color = "red") +
  labs(title = "Credit Score vs Age", x = "Age", y = "Credit Score") +
  theme_minimal()


#=============================================================================================#
#                                 END Linear Regression                                       #
#=============================================================================================#
#=============================================================================================#
#                                 BEGIN CART ANALYSIS.                                        #
#=============================================================================================#


# train.df (training set), holdout.df (test set)
# Target variable: Exited (0 = No, 1 = Yes, as a factor)


# Build the classification tree using selected predictors
cart_tree <- rpart(Exited ~ CreditScore + Age + Balance + NumOfProducts + IsActiveMember,
                   data = train.df, method = "class")


# Plot the tree
rpart.plot(cart_tree, extra = 1, fallen.leaves = FALSE, main = "CART Decision Tree")


# Predict on training data
train_preds <- predict(cart_tree, train.df, type = "class")
confusionMatrix(train_preds, train.df$Exited)


# Predict on holdout data
holdout_preds <- predict(cart_tree, holdout.df, type = "class")
confusionMatrix(holdout_preds, holdout.df$Exited)
#=============================================================================================#
#                                        END CART ANALYSIS                                    #
#=============================================================================================#


#=============================================================================================#
#                                        BEGIN   kNN                                          #
#=============================================================================================#


# Choose predictors and outcome
knn_vars <- c("Exited", "CreditScore", "Age", "Balance", "NumOfProducts", 
              "IsActiveMember", "EstimatedSalary", 
              "LoyaltyScore", "BalanceToSalary")


# Subset training and test sets for these variables
train_knn <- train.df[, knn_vars]
test_knn <- holdout.df[, knn_vars]


# Check for highly correlated variables / dimension reduction to reduce over-fitting
# May be able to remove this once PCA has been done and we know all  #highly-correlated variables
# Remove the outcome variable (Exited) before checking correlations
cor_matrix <- cor(train_knn[, -1])
high_cor <- findCorrelation(cor_matrix, cutoff = 0.9)
# Show which variables are too correlated
names(train_knn)[-1][high_cor]


# Train kNN model
set.seed(123)
model.knn <- train(Exited ~ ., data = train_knn,
                   method = "knn",
                   preProcess = c("center", "scale"), # normalize
                   trControl = ctrl, # 10-fold CV defined earlier
                   tuneGrid = expand.grid(k = 1:16),
                   metric = "ROC")


# View model performance
print(model.knn)
plot(model.knn)  # Accuracy or ROC vs. k


# Predict on test data
pred.knn <- predict(model.knn, newdata = test_knn)
confusionMatrix(pred.knn, test_knn$Exited)


# ROC curve on holdout set
prob.knn <- predict(model.knn, newdata = test_knn, type = "prob")
roc_obj <- roc(response = test_knn$Exited, predictor = prob.knn[,"yes"])
plot(roc_obj, main = "ROC Curve for kNN Model")
auc(roc_obj)


#=============================================================================================#
#                                        END OF kNN                                           #
#=============================================================================================#


#=============================================================================================#
#                                       NAIVE BAYES                                           #
#=============================================================================================#


# Train Naive Bayes on selected features
nb_model <- naiveBayes(Exited ~ Age +  NumOfProducts + 
                         IsActiveMember + EstimatedSalary +  Balance +  CreditScore +
                         BalanceToSalary + TenureGroup + LoyaltyScore, data = train.df)


# View model performance
print(nb_model)


# Predict on test set (holdout data)
nb_pred <- predict(nb_model, newdata = holdout.df)
nb_pred_prob <- predict(nb_model, newdata = holdout.df, type = "raw")


# Confusion Matrix and Accuracy
nb_conf_mat <- confusionMatrix(nb_pred, holdout.df$Exited)
print(nb_conf_mat)
accuracy <- nb_conf_mat$overall["Accuracy"]
cat("\nModel Accuracy:", round(accuracy, 4), "\n")


# Gains Chart - Enhanced Version
actual <- as.numeric(holdout.df$Exited == "yes")
gain <- gains(actual, nb_pred_prob[,"yes"], groups = 10)


ggplot() +
  # Model gain line
  geom_line(aes(x = gain$cume.obs, y = gain$cume.pct.of.total * sum(actual), color = "Naive Bayes Model"), linewidth = 1.2) +
  # Baseline (random) gain line
  geom_line(aes(x = c(0, max(gain$cume.obs)), y = c(0, sum(actual)), color = "Random Model"), linetype = "dashed", linewidth = 1) +
  scale_color_manual(values = c("Naive Bayes Model" = "#1f77b4", "Random Model" = "darkgrey")) +
  labs(
    title = "Gains Chart: Naive Bayes Model",
    subtitle = "Cumulative captured churners vs. total customers",
    x = "Number of Cases (Sorted by Predicted Churn Probability)",
    y = "Cumulative Churners Captured",
    color = "Legend"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold"),
    legend.position = "bottom"
  )


# ROC Curve
roc_obj <- roc(response = actual, predictor = nb_pred_prob[, "yes"], quiet = TRUE)
plot(roc_obj, col = "blue", main = "Naive Bayes ROC Curve")
abline(a = 0, b = 1, col = "gray", lty = 2)


# Confusion Matrix Heatmap
cm_df <- as.data.frame(nb_conf_mat$table)
colnames(cm_df) <- c("Predicted", "Actual", "Freq")
ggplot(cm_df, aes(Predicted, Actual, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), vjust = 0.5, size = 5, color = "white") +
  scale_fill_gradient(low = "#AED6F1", high = "#21618C") +
  labs(title = "Naive Bayes: Confusion Matrix Heatmap", x = "Predicted Churn", y = "Actual Churn") +
  theme_minimal()


#=============================================================================================#
#                                     END NAIVE BAYES                                         #
#=============================================================================================#
#=============================================================================================#
#                                          END PROJECT                                        #
#=============================================================================================#