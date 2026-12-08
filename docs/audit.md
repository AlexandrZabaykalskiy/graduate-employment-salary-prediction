# Аудит первой сборки

- `01_research_and_eda.ipynb`: сохранённые ошибки исходных ячеек: 12: ValueError: 
Image export using the "kaleido" engine requires the kaleido package,
which can be installed using pip:
    $ pip install -U kaleido
; 15: FileNotFoundError: [Errno 2] No such file or directory: 'logs_salary.txt'; 97: NameError: name 'predict_salary_real' is not defined
- `02_salary_comparison.ipynb`: сохранённые ошибки исходных ячеек: нет
- `03_employment_comparison.ipynb`: сохранённые ошибки исходных ячеек: нет
- `04_electre.ipynb`: сохранённые ошибки исходных ячеек: нет
- `05_lightgbm_optuna_shap.ipynb`: сохранённые ошибки исходных ячеек: нет
- `exploratory/normalization.ipynb`: сохранённые ошибки исходных ячеек: нет
- `exploratory/binary_classification.ipynb`: сохранённые ошибки исходных ячеек: нет

- Исходные ноутбуки содержат промежуточные эксперименты, Colab-команды, повторные определения и зависимости от порядка выполнения. Не заявляется воспроизводимость Run All.
- Отсутствуют logs_salary.txt и logs_employment.txt для графиков Optuna.
- Бинарная классификация использует отдельный CSV из Google Drive; оставлена как архив.
- Отдельный percent_employed.pkl сохранялся из Ridge; не включён. Старые model.pkl, scaler.pkl и columns.txt не используются активным inference.py и исключены.
- В CSV линейная модель называется ridge; в тексте ВКР встречается ElasticNet. Названия не унифицированы без повторной проверки экспериментов.
- Optuna использует 2023–2024 для подбора; это не независимый тест. Финальное обучение использует все годы.
- Инфляционная таблица заканчивается неполным 2026 годом; прогноз не гарантирует актуальную индексацию.
- Лицензия на код и данные не выбрана.
- Полное обучение и HTTP-сервис не запускались: отсутствуют pyarrow и Flask.

## Проверка инференса в среде сборки

```text
Traceback (most recent call last):
  File "app/scripts/test_inference.py", line 10, in <module>
    result = predict_all(data["numeric"], data["categorical"])
  File "app/inference.py", line 171, in predict_all
    validate_categorical(categorical)
    ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^
  File "app/inference.py", line 103, in validate_categorical
    raise ValueError(
        "Недопустимые категориальные значения: " + ", ".join(errors)
    )
ValueError: Недопустимые категориальные значения: specialty_code='44.02', university='Московский государственный университет'

```

Исходный пример запроса содержал два недопустимых значения. Они заменены допустимыми значениями справочника (пример технический, не подтверждает реальную комбинацию специальности и вуза). Повторный запуск scripts/test_inference.py успешен: salary=69438.44, employment=0.761185. HTTP не проверен.

## Версия 0.3

- Добавлены проверки инференса и Flask API, workflow GitHub Actions, валидация числовых полей и JSON.
- Локально: 3 теста прошли, 3 HTTP-теста пропущены (Flask отсутствует). Установка Flask и pyarrow недоступна в среде.
- Выделены две исходные функции предобработки; ноутбуки и модели не изменены.
- GitHub Actions ещё не запускался. Полное обучение не проверено.

- Добавлен CLI финального обучения с параметрами из ноутбука 05; исходные модели сохранены.

## Версия 0.5

- Добавлена серверная и клиентская проверка диапазонов, типов и обязательных полей; числовые и категориальные словари очищаются от лишних ключей.
- Кнопка блокируется до загрузки справочников и во время запроса. Уточнено название прогноза трудоустройства и описание индексации.
- 3 теста инференса прошли, 5 HTTP-тестов пропущены (Flask отсутствует); Python compileall и node --check прошли. Браузер и GitHub Actions не проверены. Модели и научные результаты не изменены.
