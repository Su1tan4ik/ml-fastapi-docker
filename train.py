from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Загружаем данные
iris = load_iris()
X, y = iris.data, iris.target

# 2. Создаем и обучаем модель
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 3. Сохраняем модель
joblib.dump(model, 'model.joblib')
print("Model saved as 'model.joblib'")