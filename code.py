import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# === 1. Загрузка данных ===
df = pd.read_excel("Пример файла для кода по удовлетворенности.xlsx")

# === 2. Распознавание блоков ===
def detect_block(name):
    name = str(name).lower().strip()
    if "соответствует уровню образования" in name:
        return "IOE"
    elif "изменения наиболее влияют" in name:
        return "Wi"
    elif "ожидания работодателя" in name:
        return "ODR"
    elif "инвестирует в развитие" in name:
        return "EPI"
    elif "мотивационная программа" in name:
        return "MPI"
    else:
        return None

df["Показатель"] = df["Блок"].apply(detect_block)
df = df.dropna(subset=["Показатель"])

# === 3. Расчёт среднего по вопросам ===
q_cols = [col for col in df.columns if "Вопрос" in col]
df["Среднее"] = df[q_cols].mean(axis=1, skipna=True)

# === 4. Итоговые показатели по респонденту ===
summary = df.pivot_table(
    values="Среднее",
    index=["Пол", "Возраст", "Образование", "Работает?", "Кем работает", "Общий стаж работы"],
    columns="Показатель",
    aggfunc="mean"
).reset_index()

# Добавляем отсутствующие колонки
for col in ["IOE", "Wi", "ODR", "EPI", "MPI"]:
    if col not in summary.columns:
        summary[col] = 0

# === 5. Итоговая удовлетворённость S ===
alpha, beta, gamma, delta = 0.4, 0.1, 0.4, 0.1
summary["S"] = (
    alpha * summary["IOE"] +
    beta * (1 - summary["ODR"] / 5) +
    gamma * summary["EPI"] +
    delta * (1 - summary["MPI"] / 5)
)

# === 6. Классификация S на три уровня ===
def classify(s):
    if s < 3:
        return "Низкая"
    elif s < 4:
        return "Средняя"
    else:
        return "Высокая"

summary["Класс"] = summary["S"].apply(classify)

# === 7. Сохраняем итоговый Excel с исходными данными и расчетами ===
with pd.ExcelWriter("output_итог.xlsx") as writer:
    df.to_excel(writer, sheet_name="Исходные данные", index=False)
    df[["Образование", "Блок", "Показатель", "Среднее"]].to_excel(writer, sheet_name="Рассчитанные показатели", index=False)
    summary.to_excel(writer, sheet_name="Итог по образованию", index=False)

print("\n✅ Итоговый файл создан: output_итог.xlsx")

# === 8. Классификация запускается только если минимум 2 класса ===
if summary["Класс"].nunique() < 2:
    print("\n⚠️ Классификация не проводится: в данных только один класс.")
else:
    X = summary[["IOE", "Wi", "ODR", "EPI", "MPI"]]
    y = summary["Класс"]

    # Разделение с учетом классов
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # --- Логистическая регрессия ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=800)
    lr.fit(X_train_scaled, y_train)
    pred_lr = lr.predict(X_test_scaled)
    print("\n=== Логистическая регрессия ===")
    print(classification_report(y_test, pred_lr))

    # --- Случайный лес ---
    rf = RandomForestClassifier(n_estimators=250, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    print("\n=== Случайный лес ===")
    print(classification_report(y_test, pred_rf))

    # --- Взвешенное голосование ---
    weights = {"lr": 0.4, "rf": 0.6}
    final_pred = []
    for i in range(len(pred_lr)):
        if pred_lr[i] == pred_rf[i]:
            final_pred.append(pred_rf[i])
        else:
            final_pred.append(pred_rf[i] if weights["rf"] > weights["lr"] else pred_lr[i])

    print("\n=== Взвешенное голосование ===")
    print(classification_report(y_test, final_pred))