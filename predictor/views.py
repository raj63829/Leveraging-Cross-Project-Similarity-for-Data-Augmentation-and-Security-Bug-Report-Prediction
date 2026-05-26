import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth import login as auth_login, logout as auth_logout, authenticate
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.utils import timezone
import pandas as pd

from .models import TrainingResult, Prediction, BugReport
from ml_model.train_model import train_all_models, predict_text, get_dataset_stats

MODEL_CHOICES = [
    # ── Classical ML ───────────────────────────
    'Logistic Regression',
    'Random Forest',
    'Naive Bayes',
    'Linear SVM',
    'Gradient Boosting',
    # ── Deep Learning ──────────────────────────
    'LSTM Model',
    'CNN Model',
    'GRU Model',
    'Transformer Model',
    'BERT Model',
]

# Group labels for the predict page dropdown
MODEL_GROUPS = [
    ('Classical ML', [
        'Logistic Regression',
        'Random Forest',
        'Naive Bayes',
        'Linear SVM',
        'Gradient Boosting',
    ]),
    ('Deep Learning', [
        'LSTM Model',
        'CNN Model',
        'GRU Model',
        'Transformer Model',
        'BERT Model',
    ]),
]


# ─── Authentication Views ──────────────────────────────────────────────────────

def register_view(request):
    if request.user.is_authenticated:
        return redirect('index')
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            auth_login(request, user)
            messages.success(request, f'Welcome, {user.username}! Your account was created successfully.')
            return redirect('index')
        else:
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{field.capitalize()}: {error}")
    else:
        form = UserCreationForm()
    return render(request, 'predictor/register.html', {'form': form})


def login_view(request):
    if request.user.is_authenticated:
        return redirect('index')
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            username = form.cleaned_data.get('username')
            password = form.cleaned_data.get('password')
            user = authenticate(username=username, password=password)
            if user is not None:
                auth_login(request, user)
                messages.success(request, f'Hello, {username}! You have successfully logged in.')
                return redirect('index')
            else:
                messages.error(request, 'Invalid username or password.')
        else:
            messages.error(request, 'Invalid username or password.')
    else:
        form = AuthenticationForm()
    return render(request, 'predictor/login.html', {'form': form})


def logout_view(request):
    auth_logout(request)
    messages.success(request, 'You have successfully logged out.')
    return redirect('login')


# ─── Predictor Views ──────────────────────────────────────────────────────────

@login_required(login_url='login')
def index(request):
    stats = get_dataset_stats()
    latest_results = TrainingResult.objects.order_by('-trained_at')[:6]
    recent_preds = Prediction.objects.order_by('-prediction_date')[:5]
    context = {
        'stats': stats,
        'latest_results': latest_results,
        'recent_preds': recent_preds,
        'models_trained': TrainingResult.objects.exists(),
        'db_populated': BugReport.objects.exists(),
    }
    return render(request, 'predictor/index.html', context)


@login_required(login_url='login')
def train(request):
    if request.method == 'POST':
        try:
            TrainingResult.objects.all().delete()
            results = train_all_models()
            for r in results:
                TrainingResult.objects.create(
                    model_name=r['model_name'],
                    accuracy=r['accuracy'],
                    precision=r['precision'],
                    recall=r['recall'],
                    f1_score=r['f1_score'],
                    confusion_matrix_json=json.dumps(r['confusion_matrix']),
                )
            messages.success(request, f'Successfully trained {len(results)} models (Classical ML + CNN, GRU, LSTM, Transformer, BERT)!')
        except Exception as e:
            messages.error(request, f'Training failed: {e}')
        return redirect('dashboard')
    return render(request, 'predictor/train.html')


@login_required(login_url='login')
def dashboard(request):
    results = TrainingResult.objects.order_by('model_name')
    stats = get_dataset_stats()
    model_names = [r.model_name for r in results]
    accuracies = [round(r.accuracy * 100, 2) for r in results]
    precisions = [round(r.precision * 100, 2) for r in results]
    recalls = [round(r.recall * 100, 2) for r in results]
    f1s = [round(r.f1_score * 100, 2) for r in results]
    best = results.order_by('-f1_score').first()
    cm_data = json.loads(best.confusion_matrix_json) if best else [[0,0],[0,0]]
    context = {
        'results': results,
        'stats': stats,
        'chart_data': json.dumps({'models': model_names, 'accuracy': accuracies,
                                   'precision': precisions, 'recall': recalls, 'f1': f1s}),
        'cm_data': json.dumps(cm_data),
        'best_model': best,
        'projects': json.dumps(stats['projects']),
        'priority_dist': json.dumps(stats['priority_dist']),
    }
    return render(request, 'predictor/dashboard.html', context)


@login_required(login_url='login')
def predict_view(request):
    result = None
    if request.method == 'POST':
        summary = request.POST.get('summary', '').strip()
        description = request.POST.get('description', '').strip()
        model_name = request.POST.get('model_name', 'Logistic Regression')
        if not summary:
            messages.error(request, 'Please enter a bug summary.')
        else:
            full_text = summary + ' ' + description
            res = predict_text(full_text, model_name)
            if 'error' in res:
                messages.error(request, res['error'])
            else:
                result = res
                Prediction.objects.create(
                    input_summary=summary,
                    input_description=description,
                    predicted_label=res['label'],
                    confidence=res['confidence'] or 0.0,
                    model_used=model_name,
                )
    context = {
        'result': result,
        'model_choices': MODEL_CHOICES,
        'model_groups': MODEL_GROUPS,
        'models_trained': TrainingResult.objects.exists(),
    }
    return render(request, 'predictor/predict.html', context)


@login_required(login_url='login')
def model_detail(request, model_name):
    try:
        result = TrainingResult.objects.get(model_name=model_name)
    except TrainingResult.DoesNotExist:
        messages.error(request, f'Model not found. Please train first.')
        return redirect('dashboard')
    cm = json.loads(result.confusion_matrix_json)
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    context = {
        'result': result,
        'cm': cm,
        'cm_json': json.dumps(cm),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'metrics': json.dumps({
            'Accuracy': round(result.accuracy * 100, 2),
            'Precision': round(result.precision * 100, 2),
            'Recall': round(result.recall * 100, 2),
            'F1-Score': round(result.f1_score * 100, 2),
        }),
    }
    return render(request, 'predictor/model_detail.html', context)


@login_required(login_url='login')
def history(request):
    preds = Prediction.objects.order_by('-prediction_date')
    return render(request, 'predictor/history.html', {'preds': preds})


@login_required(login_url='login')
def upload_csv(request):
    if request.method == 'POST':
        csv_file = request.FILES.get('csv_file')
        clear_existing = request.POST.get('clear_existing') == 'on'

        if not csv_file:
            messages.error(request, 'Please select a CSV file to upload.')
            return redirect('upload')

        if not csv_file.name.endswith('.csv'):
            messages.error(request, 'Invalid file format. Please upload a .csv file.')
            return redirect('upload')

        try:
            df = pd.read_csv(csv_file)
            
            # Simple column normalization
            df.columns = [col.strip().lower() for col in df.columns]
            
            # Check basic requirements
            if 'summary' not in df.columns or 'label' not in df.columns:
                messages.error(request, "CSV must contain at least 'summary' and 'label' columns.")
                return redirect('upload')

            if clear_existing:
                BugReport.objects.all().delete()
                existing_bug_ids = set()
            else:
                existing_bug_ids = set(BugReport.objects.values_list('bug_id', flat=True))

            bug_reports = []
            for idx, row in df.iterrows():
                # Extract and map columns
                raw_bug_id = row.get('bug_id', f'BUG-{idx}')
                bug_id = str(raw_bug_id).strip() if pd.notnull(raw_bug_id) else f'BUG-{idx}'
                
                # Check for duplicates if not cleared
                if bug_id in existing_bug_ids:
                    continue

                project = str(row.get('project', 'General')).strip() if pd.notnull(row.get('project')) else 'General'
                bug_type = str(row.get('bug_type', 'Bug')).strip() if pd.notnull(row.get('bug_type')) else 'Bug'
                summary = str(row.get('summary', '')).strip()
                description = str(row.get('description', '')).strip() if pd.notnull(row.get('description')) else ''
                priority = str(row.get('priority', 'Medium')).strip() if pd.notnull(row.get('priority')) else 'Medium'
                status = str(row.get('status', 'Open')).strip() if pd.notnull(row.get('status')) else 'Open'
                resolution = str(row.get('resolution', 'Unresolved')).strip() if pd.notnull(row.get('resolution')) else 'Unresolved'
                component = str(row.get('component', 'General')).strip() if pd.notnull(row.get('component')) else 'General'
                created_date = str(row.get('created_date', '')).strip() if pd.notnull(row.get('created_date')) else ''
                reporter = str(row.get('reporter', 'Anonymous')).strip() if pd.notnull(row.get('reporter')) else 'Anonymous'
                
                comments_count = 0
                if 'comments_count' in df.columns and pd.notnull(row.get('comments_count')):
                    try:
                        comments_count = int(row.get('comments_count'))
                    except ValueError:
                        pass
                
                severity_score = 0.0
                if 'severity_score' in df.columns and pd.notnull(row.get('severity_score')):
                    try:
                        severity_score = float(row.get('severity_score'))
                    except ValueError:
                        pass
                
                try:
                    label = int(row.get('label', 0))
                except ValueError:
                    label = 0

                bug_reports.append(BugReport(
                    bug_id=bug_id,
                    project=project,
                    bug_type=bug_type,
                    summary=summary,
                    description=description,
                    priority=priority,
                    status=status,
                    resolution=resolution,
                    component=component,
                    created_date=created_date,
                    reporter=reporter,
                    comments_count=comments_count,
                    severity_score=severity_score,
                    label=label
                ))

            if bug_reports:
                BugReport.objects.bulk_create(bug_reports)
                messages.success(request, f"Successfully uploaded and saved {len(bug_reports)} bug reports to the database!")
            else:
                messages.warning(request, "No new bug reports were found in the uploaded file (all match existing Bug IDs).")

            return redirect('index')

        except Exception as e:
            messages.error(request, f"An error occurred while parsing the CSV file: {e}")
            return redirect('upload')

    return render(request, 'predictor/upload.html')

