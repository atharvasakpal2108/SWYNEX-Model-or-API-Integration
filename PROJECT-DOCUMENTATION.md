# Project Documentation — SWYNEX Task 2

## 1. Project title
AI Student Performance Classification — Model Integration Prototype.

## 2. Objective
Integrate a machine-learning model into a small working Python terminal prototype. The user enters sample values and receives a predicted category.

## 3. Problem definition
This is a narrow classification demonstration. The inputs are daily study hours, attendance percentage, and previous exam marks. The output is `Good` or `Needs Improvement`. This is not a real judgement of student ability.

## 4. Model and libraries
- Pandas loads the CSV dataset.
- Scikit-learn splits the dataset, scales features, trains Logistic Regression, and calculates evaluation metrics.
- Rich provides formatted terminal panels, tables, prompts, and status messages.

The model is trained when the program starts and stays in memory while the application runs. No external API key is needed.

## 5. Dataset
`dataset.csv` contains synthetic demonstration records. It is not collected from real students and is not a public or institution-approved dataset. Input columns are `study_hours_per_day`, `attendance_percentage`, and `previous_exam_marks`; the target is `performance`.

## 6. Workflow
1. Load and validate the CSV.
2. Separate features and target.
3. Split records into 75% training and 25% testing data.
4. Create a pipeline with StandardScaler and Logistic Regression.
5. Train on the training set.
6. Evaluate on held-out test data.
7. Display accuracy, precision, recall, F1-score, and confusion matrix.
8. Ask the user for a new sample and display the model prediction.

## 7. Example input
Study hours: 5; attendance: 85%; previous marks: 75/100. The program calculates the output during execution. The exact predicted category and metrics must be taken from an actual run.

## 8. Constraints
- Dataset is synthetic and small.
- Labels are simplified and not verified against real academic outcomes.
- Only three input variables are used.
- A test score on synthetic data does not demonstrate real-world performance.
- A model probability is not a guarantee of correctness.
- Never use predictions for real grading or other high-impact decisions.

## 9. Evaluation
The program reports test accuracy, a classification report (precision, recall, F1-score), and a confusion matrix.

## 10. Installation and execution
```bash
pip install -r requirements.txt
python main.py
```
Python 3.10 or later is recommended.

## 11. Conclusion
The prototype demonstrates model integration by accepting user input, passing it to a trained Scikit-learn model, and displaying an inference result in a terminal dashboard.
