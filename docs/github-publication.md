# Публикация на GitHub

Название: `graduate-employment-salary-prediction`

Description: Machine learning research on graduate employment and median salary prediction using LightGBM, Optuna, SHAP and Flask.

Topics: `machine-learning`, `regression`, `lightgbm`, `optuna`, `shap`, `flask`, `python`, `data-science`, `graduate-employment`.

Перед публичной публикацией проверьте права на код, модели, справочники и изображения, а также условия использования данных. Лицензия не выбрана. Исходные parquet не включены. Проверьте отсутствие персональных сведений в ноутбуках и иллюстрациях. Сначала можно создать приватный репозиторий.

## Проверка на компьютере

Из корня проекта в PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
cd app
..\.venv\Scripts\python.exe main.py
```

Откройте http://127.0.0.1:5000 и проверьте прогноз. Остановите сервер Ctrl+C.

## Git

Создайте пустой приватный репозиторий на GitHub без README и лицензии. Из корня проекта:

```bash
git init
git add .
git status
git commit -m "Initial research project release"
git branch -M main
git remote add origin https://github.com/USERNAME/graduate-employment-salary-prediction.git
git push -u origin main
```

Замените USERNAME своим логином. Проверьте вкладку Actions после загрузки. Сделайте репозиторий публичным только после проверки прав и содержимого.
