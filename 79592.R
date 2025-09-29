#==============================================================#
#PART ONE:  MODEL TRAINING AND SELECTION PROCESS
#==============================================================#

#the necessary library
library(ISLR2)
library(tidyverse)
library(dplyr)

# Load the training dataset
train_data <- read.csv("train_data.csv")

# View the first few rows
head(train_data)

# Check the structure of the dataset
str(train_data)

# Summary statistics for numeric variables
summary(train_data)

# Check for missing values
colSums(is.na(train_data))

#### DATA CLEANING

#  convert V5 into numeric:
train_data$V5 <- as.numeric(gsub('"', '', train_data$V5))

# Identify columns with only one unique value
constant_cols <- sapply(train_data, function(col) length(unique(col)) == 1)

# Remove them
train_data <- train_data[, !constant_cols]

# Remove duplicated row
train_data <- distinct(train_data)

#remove duplicated cols
# Transpose the data to compare columns
transposed <- t(train_data)

# Find duplicated columns
dup_cols <- duplicated(transposed)

# Remove them
train_data <- train_data[, !dup_cols]


scale_stats <- train_data %>%
  summarise(across(
    where(is.numeric),
    list(
      min   = ~ min(. , na.rm=TRUE),
      max   = ~ max(. , na.rm=TRUE),
      mean  = ~ mean(. , na.rm=TRUE),
      sd    = ~ sd(  . , na.rm=TRUE)
    )
  )) %>%
  pivot_longer(
    everything(),
    names_to = c("variable","stat"),
    names_sep = "_"
  ) %>%
  pivot_wider(names_from = stat, values_from = value)

print(scale_stats)

winsorize01 <- function(x) {
  qs <- quantile(x, c(0.01, 0.99), na.rm = TRUE)
  pmin(pmax(x, qs[1]), qs[2])
}

# Apply to all numeric columns
train_data <- train_data %>%
  mutate(across(where(is.numeric), winsorize01))


#scale V1
# Calculate Q1, Q3, and IQR for V1
Q1 <- quantile(train_data$V1, 0.25, na.rm = TRUE)
Q3 <- quantile(train_data$V1, 0.75, na.rm = TRUE)
IQR_value <- Q3 - Q1

# Define lower and upper bounds
lower_bound <- Q1 - 1.5 * IQR_value
upper_bound <- Q3 + 1.5 * IQR_value

# Filter rows where V1 is within the bounds
train_data <- train_data %>%
  filter(V1 >= lower_bound & V1 <= upper_bound)


# Scale V1 using z-score normalization
train_data$V1 <- scale(train_data$V1)



str(train_data)
summary(train_data)
head(train_data)


library(dplyr)
library(caret)
library(nnet)
set.seed(123)

#### MULTINOMIAL LOGISTIC REGRESSION MODEL

###VALIDATION SET APPROACH

train_index <- sample(nrow(train_data), 0.8 * nrow(train_data))

#k fold cross validation
cv_control <- trainControl(method = "cv", number = 10)

# Split 80% train, 20% validation
train_set <- train_data[train_index, ]
val_set <- train_data[-train_index, ]

# Fit multinomial logistic regression on train set
model_val <- multinom(target ~ ., data = train_set %>% select(-ID))

# Predict on validation set
val_pred <- predict(model_val, newdata = val_set)

# Accuracy
val_acc <- mean(val_pred == val_set$target)
cat("Validation Set Accuracy:", val_acc, "\n")

###CROSS VALDIATION SET APPROACH

# Train model using caret
model_cv <- train(target ~ ., 
                  data = train_data %>% select(-ID), 
                  method = "multinom", 
                  trControl = cv_control,
                  trace = FALSE)

# CV Accuracy
cv_acc <- max(model_cv$results$Accuracy)  # best accuracy across tuning
cat("10-Fold CV Accuracy:", cv_acc, "\n")

####LINEAR DISCREMNANT ANALYSIS LDA
library(MASS)

###VALIDATION SET APPROACH 
library(dplyr)
library(MASS)


#  Remove ID column first (outside the model call)
detach("package:MASS", unload = TRUE)

train_set_clean <- select(train_set, -ID) 
train_set_clean <- dplyr::select(train_set, -ID)
train_set_clean <- train_set %>% select(-ID)
val_set_clean <- val_set %>% select(-ID)

#  Fit LDA model
library(MASS)
lda_model_val <- lda(target ~ ., data = train_set_clean)

#  Predict on validation set
lda_pred <- predict(lda_model_val, newdata = val_set_clean)

#  Accuracy
lda_acc_val <- mean(lda_pred$class == val_set_clean$target)
cat("LDA - Validation Set Accuracy:", lda_acc_val, "\n")

###10-FOLD CROSS-VALIARION USING CARET 

#  Remove ID column first (outside the model call)
detach("package:MASS", unload = TRUE)

lda_cv <- train(target ~ ., 
                data = train_data %>% select(-ID), 
                method = "lda",
                trControl = trainControl(method = "cv", number = 10))

lda_acc_cv <- max(lda_cv$results$Accuracy)
cat("LDA - 10-Fold CV Accuracy:", lda_acc_cv, "\n")

#### QUADRATIC DISCRIMNANT ANALYSIS QDA

###VALIDATION SET 

#  Remove ID column first
detach("package:MASS", unload = TRUE)

train_set_clean <- select(train_set, -ID) 
train_set_clean <- dplyr::select(train_set, -ID)
train_set_clean <- train_set %>% select(-ID)
val_set_clean <- val_set %>% select(-ID)

#  Fit QDA model
library(MASS)
qda_model_val <- qda(target ~ ., data = train_set_clean)

#  Predict on validation set
qda_pred <- predict(qda_model_val, newdata = val_set_clean)

#  Accuracy
qda_acc_val <- mean(qda_pred$class == val_set_clean$target)
cat("LDA - Validation Set Accuracy:", lda_acc_val, "\n")


### 10-FOLD CROSS-VALIDATION USING CARET

# Remove ID column first (outside the model call)
detach("package:MASS", unload = TRUE)

qda_cv <- train(target ~ ., 
                data = train_data %>% select(-ID), 
                method = "qda",
                trControl = trainControl(method = "cv", number = 10))

qda_acc_cv <- max(qda_cv$results$Accuracy)
cat("QDA - 10-Fold CV Accuracy:", qda_acc_cv, "\n")

####POLYNOMIALLOGISTIC REGRESSION  

###VALIDATION SET 

# Remove ID and target from features before scaling
features_to_scale <- train_data %>% select(-ID, -target)

# Preprocess (center + scale)
preproc <- preProcess(features_to_scale, method = c("center", "scale"))
scaled_features <- predict(preproc, features_to_scale)

# Add back ID and target
scaled_train_data <- cbind(ID = train_data$ID, scaled_features, target = train_data$target)

# Now create polynomial features (squared terms)
numeric_cols <- scaled_train_data %>%
  select(where(is.numeric), -ID, -target) %>%
  colnames()

train_data_poly <- scaled_train_data %>%
  mutate(across(all_of(numeric_cols), .fns = list(sq = ~ .^2)))


# Validation set split for poly data
train_poly <- train_data_poly[train_index, ]
val_poly <- train_data_poly[-train_index, ]

# Train multinomial logistic regression with poly features
poly_model_val <- multinom(target ~ ., data = train_poly %>% select(-ID))
poly_pred <- predict(poly_model_val, newdata = val_poly)
poly_acc_val <- mean(poly_pred == val_poly$target)
cat("Poly LogReg - Validation Set Accuracy:", poly_acc_val, "\n")

# 10-FOLD CV WITH POLYNOMIAL LOGISTIC REGRESSION
poly_cv <- train(target ~ ., 
                 data = train_data_poly %>% select(-ID), 
                 method = "multinom", 
                 trControl = trainControl(method = "cv", number = 10),
                 trace = FALSE)
poly_acc_cv <- max(poly_cv$results$Accuracy)
cat("Poly LogReg - 10-Fold CV Accuracy:", poly_acc_cv, "\n")



# Train model with 10-fold CV and save resampling results
poly_cv <- train(
  target ~ ., 
  data = train_data_poly %>% select(-ID), 
  method = "multinom", 
  trControl = trainControl(method = "cv", number = 10, returnResamp = "all"),
  trace = FALSE
)

# Extract per-fold accuracy
fold_accuracies <- poly_cv$resample$Accuracy

# Print accuracies for each fold
cat("Accuracy for each fold:\n")
print(fold_accuracies)

# Calculate and print average accuracy
avg_accuracy <- mean(fold_accuracies)
cat("Average Accuracy over 10 folds:", avg_accuracy, "\n")

####KNN MODEL

# Remove ID before modeling
preproc <- preProcess(train_data %>% select(-ID, -target), method = c("center", "scale"))
train_data_scaled <- predict(preproc, train_data %>% select(-ID, -target))
train_data_scaled$target <- train_data$target

#find the best k
set.seed(123)
knn_cv <- train(target ~ ., 
                data = train_data_scaled,
                method = "knn",
                tuneLength = 30,
                trControl = trainControl(method = "cv", number = 10))

best_k <- knn_cv$bestTune$k
cat("Best k from 10-fold CV:", best_k, "\n")

###VALIDATION SET
# Shuffle and split into 80% train, 20% validation
set.seed(123)
shuffled <- train_data[sample(nrow(train_data)), ]
split_index <- floor(0.8 * nrow(shuffled))
train_set <- shuffled[1:split_index, ]
val_set <- shuffled[(split_index + 1):nrow(shuffled), ]

# Scale separately for the split
preproc_split <- preProcess(train_set %>% select(-ID, -target), method = c("center", "scale"))
train_scaled <- predict(preproc_split, train_set %>% select(-ID, -target))
val_scaled <- predict(preproc_split, val_set %>% select(-ID, -target))

train_scaled$target <- train_set$target
val_scaled$target <- val_set$target

# Train KNN with best_k
knn_model_val <- train(target ~ ., 
                       data = train_scaled,
                       method = "knn",
                       tuneGrid = data.frame(k = best_k),
                       trControl = trainControl(method = "none"))

# Predict & evaluate
val_pred <- predict(knn_model_val, newdata = val_scaled)
knn_val_acc <- mean(val_pred == val_scaled$target)
cat("Validation Set Accuracy with k =", best_k, ":", knn_val_acc, "\n")


###CROSS VALIDATION  

# Reuse scaled full data from above
knn_cv <- train(target ~ ., 
                      data = train_data_scaled,
                      method = "knn",
                      tuneLength=30,
                      trControl = trainControl(method = "cv", number = 10))
best_k <- knn_cv$bestTune$k
knn_cv_acc <- max(knn_cv$results$Accuracy)
cat("10-Fold CV Accuracy with k =", best_k, ":", knn_cv_acc, "\n")

###NAIVE BAYES
###VALIDATION SET

if (!require("e1071")) install.packages("e1071")
library(e1071)

# Prepare data (remove ID column)
train_set_nb <- train_set %>% select(-ID)
val_set_nb <- val_set %>% select(-ID)

# Fit Naive Bayes model
nb_model_val <- naiveBayes(target ~ ., data = train_set_nb)

# Predict on validation set
nb_pred_val <- predict(nb_model_val, newdata = val_set_nb)

# Accuracy
nb_acc_val <- mean(nb_pred_val == val_set_nb$target)
cat("Naive Bayes - Validation Set Accuracy:", nb_acc_val, "\n")


#10K FOLD CROSS VALIDATION
# Reuse CV control
cv_control <- trainControl(method = "cv", number = 10)

# Train Naive Bayes model with cross-validation
nb_cv <- train(
  target ~ ., 
  data = train_data %>% select(-ID), 
  method = "naive_bayes",
  trControl = cv_control
)

# Cross-validation accuracy
nb_acc_cv <- max(nb_cv$results$Accuracy)
cat("Naive Bayes - 10-Fold CV Accuracy:", nb_acc_cv, "\n")


##### SUMMARY

## confidence interval of each mode's accuracy
# Function to compute 95% confidence interval
compute_ci <- function(acc_vector) {
  mean_acc <- mean(acc_vector)
  std_error <- sd(acc_vector) / sqrt(length(acc_vector))
  lower <- mean_acc - 1.96 * std_error
  upper <- mean_acc + 1.96 * std_error
  return(c(lower, upper))
}

# Logistic Regression
logreg_ci <- compute_ci(model_cv$resample$Accuracy)

# LDA
lda_ci <- compute_ci(lda_cv$resample$Accuracy)

# QDA
qda_ci <- compute_ci(qda_cv$resample$Accuracy)

# Polynomial Logistic Regression
poly_ci <- compute_ci(poly_cv$resample$Accuracy)

# KNN
knn_ci <- compute_ci(knn_cv$resample$Accuracy)

#Naive Bayes

nb_ci <- compute_ci(nb_cv$resample$Accuracy)

results_table <- data.frame(
  Model = c("LogReg", "LDA", "QDA", "Poly LogReg", "KNN", "Naive Bayes"),
  Validation_Accuracy = c(val_acc, lda_acc_val, qda_acc_val, poly_acc_val, knn_val_acc, nb_acc_val),
  CV_Accuracy = c(cv_acc, lda_acc_cv, qda_acc_cv, poly_acc_cv, knn_cv_acc, nb_acc_cv),
  CV_CI_Lower = round(c(logreg_ci[1], lda_ci[1], qda_ci[1], poly_ci[1], knn_ci[1], nb_ci[1]), 3),
  CV_CI_Upper = round(c(logreg_ci[2], lda_ci[2], qda_ci[2], poly_ci[2], knn_ci[2], nb_ci[2]), 3)
)


print(results_table)




# Model Selection Rationale:
# I evaluated several classification models (Logistic Regression, LDA, QDA, KNN, and Polynomial Logistic Regression)
# using both an 80/20 validation set approach and 10-fold cross-validation sampling technoques
# Polynomial logistic regression and knn achieved the highest accuracy on both the validation set and in cross-validation,consistently
# but I chose LDA because it shows consistency on both sampling techniques, and as its behaivior it is best for mutlitclass, and mid-sized dataset.




#==============================================================#
#PART TWO:  LOAD TEST FEATURES AND MAKE PREDICTIONS
#==============================================================#


# --- Training Data preprocessing ---

# Clean and scale
features_train <- train_data %>% select(-ID, -target)
preproc <- preProcess(features_train, method = c("center", "scale"))
scaled_train <- predict(preproc, features_train)

# Add back ID and target
scaled_train_data <- cbind(ID = train_data$ID, scaled_train, target = train_data$target)

# Remove ID column for LDA
lda_train <- scaled_train_data %>% select(-ID)


# Train LDA model
library(MASS)
final_model <- lda(target ~ ., data = lda_train)


# --- Test Data Cleaning ---

test_features <- read.csv("test_features.csv")



# Clean test data (same steps as train)
test_features$V5 <- as.numeric(gsub('"', '', test_features$V5))
constant_cols <- sapply(test_features, function(col) length(unique(col)) == 1)
test_features <- test_features[, !constant_cols]
test_features <- distinct(test_features)
transposed <- t(test_features)
dup_cols <- duplicated(transposed)
test_features <- test_features[, !dup_cols]

# Winsorize numeric columns
winsorize01 <- function(x) {
  qs <- quantile(x, c(0.01, 0.99), na.rm = TRUE)
  pmin(pmax(x, qs[1]), qs[2])
}
test_features <- test_features %>%
  mutate(across(where(is.numeric), winsorize01))

# Optionally filter V1 extremes
Q1 <- quantile(test_features$V1, 0.25, na.rm = TRUE)
Q3 <- quantile(test_features$V1, 0.75, na.rm = TRUE)
IQR_value <- Q3 - Q1
lower_bound <- Q1 - 1.5 * IQR_value
upper_bound <- Q3 + 1.5 * IQR_value
test_features <- test_features %>%
  filter(V1 >= lower_bound & V1 <= upper_bound)

# Extract ID
test_ID <- test_features$ID
test_data <- test_features %>% select(-ID)

# Scale test data using training scaler
scaled_test <- predict(preproc, test_data)

# --- Predict using LDA model ---

lda_pred <- predict(final_model, newdata = scaled_test)
test_pred <- lda_pred$class

# --- Prepare submission ---

submission <- data.frame(ID = test_ID, Prediction = test_pred)
write.csv(submission, file = "79592_predictions.csv", row.names = FALSE)



