from django.contrib import admin
from .models import TrainingResult, Prediction, BugReport

@admin.register(TrainingResult)
class TrainingResultAdmin(admin.ModelAdmin):
    list_display = ('model_name', 'accuracy', 'precision', 'recall', 'f1_score', 'trained_at')
    list_filter = ('model_name', 'trained_at')
    search_fields = ('model_name',)

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('input_summary_short', 'predicted_label', 'confidence', 'model_used', 'prediction_date')
    list_filter = ('predicted_label', 'model_used', 'prediction_date')
    search_fields = ('input_summary', 'input_description')

    def input_summary_short(self, obj):
        return obj.input_summary[:50]
    input_summary_short.short_description = 'Summary'

@admin.register(BugReport)
class BugReportAdmin(admin.ModelAdmin):
    list_display = ('bug_id', 'project', 'bug_type', 'priority', 'severity_score', 'label', 'uploaded_at')
    list_filter = ('project', 'bug_type', 'priority', 'label', 'uploaded_at')
    search_fields = ('bug_id', 'summary', 'description', 'component')

