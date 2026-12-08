"""Train final LightGBM models using the notebook's full-data methodology."""
import argparse
import json
import pickle
from pathlib import Path

from .preprocessing import prepare_model_dataset

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ['count_graduate', 'percent_combine_work_and_study', 'average_age', 'year']
CATEGORICAL = ['okato', 'gender', 'education_level', 'specialty_code', 'specialty_section', 'university']
PARAMS = json.loads(Path(__file__).with_name('model_params.json').read_text())


def train_models(df, output, targets, jobs=-1):
    from lightgbm import LGBMRegressor
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = df.dropna().copy()
    if df.empty:
        raise ValueError('No complete rows in input dataset')
    features = NUMERIC + CATEGORICAL
    for target in targets:
        data, adjusted = prepare_model_dataset(df, features, NUMERIC, CATEGORICAL, target, True)
        model = LGBMRegressor(objective='regression', random_state=42, n_jobs=jobs, verbose=-1, **PARAMS[target])
        model.fit(data[features], data[adjusted], categorical_feature=CATEGORICAL)
        with (output / f'{target}.pkl').open('wb') as f:
            pickle.dump(model, f)
        print(f'{target}: trained on {len(data)} rows')
    info = {c: {'unique_values': df[c].astype(str).unique().tolist(), 'most_frequent_value': str(df[c].astype(str).value_counts().idxmax())} for c in CATEGORICAL}
    (output / 'categorical_features_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/data_graduates_university_specialty_124_v20250709.parquet')
    parser.add_argument('--output', type=Path, default=ROOT / 'training_output')
    parser.add_argument('--target', choices=['all', *PARAMS], default='all')
    parser.add_argument('--jobs', type=int, default=-1)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f'Dataset not found: {args.data}')
    if args.output.resolve() == (ROOT / 'app/artifacts').resolve():
        parser.error('Choose a separate output directory to preserve original models')
    import pandas as pd
    train_models(pd.read_parquet(args.data), args.output, list(PARAMS) if args.target == 'all' else [args.target], args.jobs)


if __name__ == '__main__':
    main()
