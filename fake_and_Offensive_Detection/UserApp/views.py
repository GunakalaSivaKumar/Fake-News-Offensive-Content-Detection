from django.shortcuts import render, redirect
from .models import UserRegister

import pandas as pd
from django.shortcuts import render, redirect
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pickle

from .models import ModelMetrics
from .models import PredictionResult

# Create your views here.

def index(request):
    return render(request, 'index.html')
    
# ---------------- REGISTER ----------------
def register(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        mobile = request.POST.get('mobile')
        password = request.POST.get('password')
        address = request.POST.get('address')

        # Save to database
        UserRegister.objects.create(
            username=username,
            email=email,
            mobile=mobile,
            password=password,
            address=address
        )

        return render(request, 'login.html', {'msg': 'Registered Successfully'})

    return render(request, 'register.html')


# ---------------- LOGIN ----------------
def user_login(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')

        try:
            user = UserRegister.objects.get(username=username, password=password)
            request.session['username'] = user.username

            return render(request, 'userhome.html', {'msg': 'Login Successful'})

        except:
            return render(request, 'login.html', {'msg': 'Invalid Username or Password'})

    return render(request, 'login.html')

# ---------------- PROFILE ----------------
def profile(request):
    if 'username' not in request.session:
        return redirect('login')

    user = UserRegister.objects.get(username=request.session['username'])

    return render(request, 'profile.html', {'user': user})
  
  
def userhome(request):
    return render(request, 'userhome.html')

# ---------------- LOGOUT ----------------
def user_logout(request):
    request.session.flush()
    return redirect('login')

def trainmodel(request):
    if 'username' not in request.session:
        return redirect('login')

    result = {}

    if request.method == 'POST':
        ModelMetrics.objects.all().delete()
        # Load dataset
        df = pd.read_csv('english_fake_offensive_dataset_10000.csv')

        # Features
        X = df['text']

        # Targets
        y_fake = df['news_label']        # fake/real
        y_offensive = df['content_label']  # offensive/normal

        # Vectorization
        vectorizer = TfidfVectorizer()
        X_vec = vectorizer.fit_transform(X)

        # Train-Test Split
        X_train, X_test, y_fake_train, y_fake_test = train_test_split(
            X_vec, y_fake, test_size=0.2, random_state=42
        )

        _, _, y_off_train, y_off_test = train_test_split(
            X_vec, y_offensive, test_size=0.2, random_state=42
        )

        models = {
            "SVM": SVC(),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(),
            "Decision Tree": DecisionTreeClassifier()
        }

        # Clear old data
        ModelMetrics.objects.all().delete()

        # ---------------- FAKE/REAL ----------------
        for name, model in models.items():

            model.fit(X_train, y_fake_train)
            pred = model.predict(X_test)

            acc = accuracy_score(y_fake_test, pred)
            pre = precision_score(y_fake_test, pred, average='weighted')
            rec = recall_score(y_fake_test, pred, average='weighted')
            f1 = f1_score(y_fake_test, pred, average='weighted')

            ModelMetrics.objects.create(
                model_name=name,
                task_type="Fake/Real",
                accuracy=round(acc * 100, 2),
                precision=round(pre * 100, 2),
                recall=round(rec * 100, 2),
                f1score=round(f1 * 100, 2)
            )

            result[f"{name}_fake"] = {
                'accuracy': round(acc * 100, 2),
                'precision': round(pre * 100, 2),
                'recall': round(rec * 100, 2),
                'f1': round(f1 * 100, 2),
            }

        # ---------------- OFFENSIVE ----------------
        for name, model in models.items():

            model.fit(X_train, y_off_train)
            pred = model.predict(X_test)

            acc = accuracy_score(y_off_test, pred)
            pre = precision_score(y_off_test, pred, average='weighted')
            rec = recall_score(y_off_test, pred, average='weighted')
            f1 = f1_score(y_off_test, pred, average='weighted')

            ModelMetrics.objects.create(
                model_name=name,
                task_type="Offensive/Normal",
                accuracy=round(acc * 100, 2),
                precision=round(pre * 100, 2),
                recall=round(rec * 100, 2),
                f1score=round(f1 * 100, 2)
            )

            result[f"{name}_offensive"] = {
                'accuracy': round(acc * 100, 2),
                'precision': round(pre * 100, 2),
                'recall': round(rec * 100, 2),
                'f1': round(f1 * 100, 2),
            }

    return render(request, 'trainmodel.html', {'result': result})

def view_results(request):
    if 'username' not in request.session:
        return redirect('login')

    data = ModelMetrics.objects.all()

    models = []
    accuracy = []
    precision = []
    recall = []
    f1score = []

    for d in data:
        models.append(d.model_name + " (" + d.task_type + ")")
        accuracy.append(d.accuracy)
        precision.append(d.precision)
        recall.append(d.recall)
        f1score.append(d.f1score)

    context = {
        'models': models,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1score': f1score,
    }

    return render(request, 'viewResults.html', context)

def predict_text(request):
    if 'username' not in request.session:
        return redirect('login')

    result = None

    if request.method == 'POST':
        text = request.POST.get('text')

        # Load models
        vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
        fake_model = pickle.load(open('rf_fake_model.pkl', 'rb'))
        off_model = pickle.load(open('rf_offensive_model.pkl', 'rb'))

        # Transform text
        text_vec = vectorizer.transform([text])

        # Predict separately
        fake_result = fake_model.predict(text_vec)[0]
        offensive_result = off_model.predict(text_vec)[0]

        # Save to DB
        PredictionResult.objects.create(
            text=text,
            fake_result=fake_result,
            offensive_result=offensive_result
        )

        result = {
            'fake': fake_result,
            'offensive': offensive_result
        }

    return render(request, 'predict.html', {'result': result})