#Define custom functions ( Question 2)

my_mean <- function(x) {
  x <- x[!is.na(x)]
  total <- 0
  for (i in 1:length(x)) {
    total <- total + x[i]
  }
  return(total / length(x))
}

my_var <- function(x) {
  x <- x[!is.na(x)]
  mean_value <- my_mean(x)
  sum_squared_dev <- 0
  for (i in 1:length(x)) {
    deviation <- x[i] - mean_value
    sum_squared_dev <- sum_squared_dev + (deviation^2)
  }
  return(sum_squared_dev / (length(x) - 1))
}

my_sd <- function(x) {
  x <- x[!is.na(x)]
  variance <- my_var(x)
  return(sqrt(variance))
}
#Question 3

#Loading the excel file

# Install readxl if needed
if (!require("readxl")) {
  install.packages("readxl")
}
library(readxl)

cat("A file browser will open - please select your Excel file\n")

# This opens a file browser - YOU select the file!
file_path <- file.choose()

cat("You selected:", file_path, "\n\n")

# Load the file
telecustomers <- read_excel(file_path)

cat("File loaded successfully!\n\n")

#Extract Est_Income and calculate statistics

cat("Dataset Information\n")
cat("Rows:", nrow(telecustomers), "\n")
cat("Columns:", ncol(telecustomers), "\n\n")

# Extract Est_Income
est_income <- telecustomers$Est_Income


# Calculate using custom functions
custom_mean <- my_mean(est_income)
custom_variance <- my_var(est_income)
custom_sd <- my_sd(est_income)

# Verify with built-in functions
builtin_mean <- mean(est_income, na.rm = TRUE)
builtin_variance <- var(est_income, na.rm = TRUE)
builtin_sd <- sd(est_income, na.rm = TRUE)

cat(sprintf("Mean:               $%.2f\n", builtin_mean))
cat(sprintf("Variance:           %.2f\n", builtin_variance))
cat(sprintf("Standard Deviation: $%.2f\n", builtin_sd))


