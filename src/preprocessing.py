"""Research helpers extracted from notebook 05; historical methodology."""
import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit


# ===== ЯЧЕЙКА 3. Подготовка единого датасета =====

def prepare_model_dataset(
    df,
    features,
    numeric_features,
    categorical_features,
    target_col,
    use_target_coef=True,
):
    """
    Готовит единый датасет для всех моделей.

    ВАЖНО:
    use_target_coef=True повторяет твою текущую логику.
    Но для строгой валидации лучше брать коэффициент не из target,
    а из внешней таблицы инфляции / дефлятора.
    """

    df_model = df[features + [target_col]].copy()

    for col in numeric_features:
        df_model[col] = pd.to_numeric(df_model[col], errors='coerce')

    for col in categorical_features:
        df_model[col] = (
            df_model[col]
            .astype('string')
            .fillna('unknown')
            .astype('category')
        )

    if use_target_coef:
        grouped_target = df_model.groupby('year')[target_col].mean().sort_index()
        #print(grouped_target)
        coeffs_years = grouped_target.iloc[-1] / grouped_target
        coeffs_years = coeffs_years.to_frame('coef_salary')

        df_model = df_model.merge(
            coeffs_years,
            left_on='year',
            right_index=True,
            how='left'
        )

        target_new_col = 'target_coef'
        df_model[target_new_col] = df_model[target_col] * df_model['coef_salary']

        return df_model.drop(columns=target_col), target_new_col

    return df_model, target_col

# ===== ЯЧЕЙКА 4. Split по годам + PredefinedSplit для GridSearchCV =====

def make_year_split(
    df,
    features,
    target,
    years_val=[2021, 2022],
    years_drop=[2023, 2024],
):
    df_work = df.copy()

    if years_drop:
        df_work = df_work.loc[~df_work['year'].isin(years_drop)]

    is_val = df_work['year'].isin(years_val)

    df_train = df_work.loc[~is_val]
    df_val = df_work.loc[is_val]

    X_train = df_train[features]
    y_train = df_train[target]

    X_val = df_val[features]
    y_val = df_val[target]

    X_all = pd.concat([X_train, X_val], axis=0)
    y_all = pd.concat([y_train, y_val], axis=0)

    # -1 = train, 0 = validation fold
    test_fold = np.array([-1] * len(X_train) + [0] * len(X_val))

    predefined_split = PredefinedSplit(test_fold)

    return X_train, X_val, y_train, y_val, X_all, y_all, predefined_split