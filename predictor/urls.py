from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('login/', views.login_view, name='login'),
    path('register/', views.register_view, name='register'),
    path('logout/', views.logout_view, name='logout'),
    path('upload/', views.upload_csv, name='upload'),
    path('train/', views.train, name='train'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('predict/', views.predict_view, name='predict'),
    path('history/', views.history, name='history'),
    path('model/<str:model_name>/', views.model_detail, name='model_detail'),
]
