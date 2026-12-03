# Iris Flower Classification (Supervised Learning)

A basic machine learning project built in Python as part of my AI internship at **DecodeLabs**. It trains a classification model to predict the species of an iris flower from its measurements.

## Goal

Build a basic classification model using a small dataset:
- Load and understand the dataset
- Split data into training and testing sets
- Apply a simple classification algorithm

## Dataset

The **Iris dataset** (built into scikit-learn, no download needed):
- 150 samples, 3 classes (setosa, versicolor, virginica), 50 samples each
- 4 features: sepal length, sepal width, petal length, petal width (all in cm)
- No missing values

## Approach

1. **Load and explore:** inspect the shape, first rows, summary statistics, missing values and class balance with pandas.
2. **Split:** 80% training (120 samples) and 20% testing (30 samples), using `train_test_split` with `stratify` so each class is evenly represented in both sets.
3. **Train:** a **K-Nearest Neighbors** classifier (k = 5) learns from the training data.
4. **Evaluate:** predictions on the unseen test set, measured with accuracy, a classification report and a confusion matrix.
5. **Compare:** a Decision Tree is trained on the same split for comparison.
6. **Predict:** the trained model classifies a new flower from raw measurements.

## Results

| Model | Test accuracy |
|---|---|
| K-Nearest Neighbors (k = 5) | 100% |
| Decision Tree | 93.3% |

![Confusion Matrix](confusion_matrix.png)

> Note: Iris is a small, clean and easy dataset, so very high accuracy is expected. With only 30 test samples, results can change with a different random split. On real-world data, accuracy is usually lower and needs more careful validation.

## Requirements

- Python 3.8 or higher
- pandas, scikit-learn, matplotlib

```bash
pip install pandas scikit-learn matplotlib
```

## How to Run

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
python classifier.py
```

The script prints the dataset overview, split sizes, evaluation results and a sample prediction, and saves `confusion_matrix.png`.

## Project Structure

```
├── classifier.py          # full pipeline: load, split, train, evaluate, predict
├── confusion_matrix.png   # generated evaluation plot
└── README.md
```

## Skills Practiced

- Data handling with pandas
- Supervised learning basics (features, labels, classification)
- Train/test splitting and avoiding data leakage
- Model training and evaluation (accuracy, precision, recall, confusion matrix)

## Future Improvements

- Try other algorithms (Logistic Regression, Random Forest, SVM)
- Use cross-validation for a more reliable accuracy estimate
- Tune `k` with a grid search
- Test on a larger or messier dataset

## Author

Sarah Moazzam
AI Intern at DecodeLabs
[LinkedIn](www.linkedin.com/in/sarah-moazzam-04a953406) · [GitHub](https://github.com/Sarahcodes22)
