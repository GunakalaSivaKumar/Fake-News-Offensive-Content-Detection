from django.urls import path
from . import views

urlpatterns = [
    # Home Page
    path('', views.index, name='index'),
    path('register/', views.register, name='register'),
    path('login/', views.user_login, name='login'),
    path('logout/', views.user_logout, name='logout'),
    path('userhome/', views.userhome, name='userhome'),
    path('profile/', views.profile, name='profile'),
    path('trainmodel/', views.trainmodel, name='trainmodel'),
    path('results/', views.view_results, name='results'),
    path('predict/', views.predict_text, name='predict'),
    
]