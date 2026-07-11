from django.db import models

class UserRegister(models.Model):
    username = models.CharField(max_length=100)
    email = models.EmailField()
    mobile = models.CharField(max_length=15)
    password = models.CharField(max_length=100)
    address = models.TextField()

    def __str__(self):
        return self.username



class ModelMetrics(models.Model):
    model_name = models.CharField(max_length=50)
    task_type = models.CharField(max_length=50)  # Fake/Real or Offensive

    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1score = models.FloatField()

    def __str__(self):
        return f"{self.model_name} - {self.task_type}"

class PredictionResult(models.Model):
    text = models.TextField()
    fake_result = models.CharField(max_length=50)
    offensive_result = models.CharField(max_length=50)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.text[:50]