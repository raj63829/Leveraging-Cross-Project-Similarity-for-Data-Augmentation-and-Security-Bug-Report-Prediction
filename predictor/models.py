from django.db import models
from django.utils import timezone


class TrainingResult(models.Model):
    model_name = models.CharField(max_length=100)
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    trained_at = models.DateTimeField(default=timezone.now)
    confusion_matrix_json = models.TextField(default='[]')

    @property
    def accuracy_percent(self):
        return self.accuracy * 100

    @property
    def precision_percent(self):
        return self.precision * 100

    @property
    def recall_percent(self):
        return self.recall * 100

    @property
    def f1_score_percent(self):
        return self.f1_score * 100

    def __str__(self):
        return f"{self.model_name} ({self.accuracy:.2%})"


class BugReport(models.Model):
    bug_id = models.CharField(max_length=100, unique=True, null=True, blank=True)
    project = models.CharField(max_length=100, null=True, blank=True)
    bug_type = models.CharField(max_length=100, null=True, blank=True)
    summary = models.TextField(null=True, blank=True)
    description = models.TextField(null=True, blank=True)
    priority = models.CharField(max_length=100, null=True, blank=True)
    status = models.CharField(max_length=100, null=True, blank=True)
    resolution = models.CharField(max_length=100, null=True, blank=True)
    component = models.CharField(max_length=100, null=True, blank=True)
    created_date = models.CharField(max_length=100, null=True, blank=True)
    reporter = models.CharField(max_length=100, null=True, blank=True)
    comments_count = models.IntegerField(default=0, null=True, blank=True)
    severity_score = models.FloatField(default=0.0, null=True, blank=True)
    label = models.IntegerField(default=0)
    uploaded_at = models.DateTimeField(default=timezone.now)

    def __str__(self):
        return f"{self.bug_id or 'Report'} - {self.summary[:30]}"


class Prediction(models.Model):
    input_summary = models.TextField()
    input_description = models.TextField(blank=True)
    predicted_label = models.CharField(max_length=50)
    confidence = models.FloatField(default=0.0)
    model_used = models.CharField(max_length=100, default='Logistic Regression')
    prediction_date = models.DateTimeField(default=timezone.now)

    def __str__(self):
        return f"{self.predicted_label} — {self.prediction_date:%Y-%m-%d %H:%M}"
