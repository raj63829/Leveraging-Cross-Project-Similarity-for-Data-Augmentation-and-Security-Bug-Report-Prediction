# Security Bug Report Prediction System
## College ML Major Project — Django Application

### Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Apply migrations
python manage.py migrate

# 3. Run the server
python manage.py runserver

# 4. Visit http://127.0.0.1:8000
```

### Workflow
1. **Home** — Overview of dataset and recent activity
2. **Train Models** — Train 5 ML classifiers on the 5,000-sample dataset
3. **Analytics** — Compare all models with charts and confusion matrices
4. **Predict Bug** — Enter a bug report; get Security/Non-Security classification
5. **History** — View all past predictions

### ML Models Included
- Logistic Regression
- Random Forest
- Naive Bayes (Multinomial)
- Linear SVM
- Gradient Boosting

### Dataset
`dataset/security_bug_report_prediction_dataset_5000.csv`
- 5,000 bug reports from 6 Apache projects
- Features: summary, description, priority, severity_score, project
- Labels: 1 = Security Bug, 0 = Non-Security Bug

### Architecture
```
securitybug_proj/
├── predictor/         ← Django app (views, models, URLs)
├── templates/         ← HTML templates
├── ml_model/          ← Training & prediction utilities
├── dataset/           ← CSV data
├── manage.py
└── requirements.txt
```
