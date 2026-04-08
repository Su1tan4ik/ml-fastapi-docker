from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Загружаем модель
model = joblib.load('model.joblib')

app = FastAPI(title="ML API")


# Описываем формат входящих данных (4 параметра для датасета Iris)
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Эндпоинт 1: проверка работы
@app.get("/")
def read_root():
    return {"message": "ML API is running"}


# Эндпоинт 2: предсказание
@app.post("/predict")
def predict(features: IrisFeatures):
    # Преобразуем входящие данные в формат для scikit-learn
    data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])

    # Делаем предсказание
    prediction = model.predict(data)

    # Расшифровываем классы для понятности
    class_names = ["setosa", "versicolor", "virginica"]
    predicted_class = class_names[int(prediction[0])]

    return {"prediction": predicted_class}