import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from data import load_split
from model import CFG, build_model, mc_predict, sequences

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--drug", required=True, choices=sorted(CFG))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    np.random.seed(42)
    tf.random.set_seed(42)
    train, test = load_split(args.data, args.drug)

    cols = ["Year", "Month", "Weekday"]
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_train = x_scaler.fit_transform(train[cols])
    x_test = x_scaler.transform(test[cols])
    y_train = y_scaler.fit_transform(train[[args.drug]])
    y_test = y_scaler.transform(test[[args.drug]])

    steps, dropout, samples = CFG[args.drug]
    x_train, y_train = sequences(x_train, y_train, steps)
    x_test, y_test = sequences(x_test, y_test, steps)
    model = build_model(steps, dropout)
    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=32,
        validation_split=0.1,
        callbacks=[
            EarlyStopping(patience=10, restore_best_weights=True)
        ],
        verbose=1,
    )

    draws = mc_predict(model, x_test, samples)
    inverse = lambda z: y_scaler.inverse_transform(z.reshape(-1, 1)).ravel()
    actual = inverse(y_test)
    prediction = inverse(draws.mean(axis=0))
    lower = inverse(np.percentile(draws, 2.5, axis=0))
    upper = inverse(np.percentile(draws, 97.5, axis=0))
    mae = mean_absolute_error(actual, prediction)
    metrics = {"drug": args.drug, "mae": float(mae),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "relative_mae": float(mae / actual.mean()),
        "coverage_95": float(np.mean((actual >= lower) & (actual <= upper))),
        "time_steps": steps, "dropout": dropout, "mc_samples": samples}

    output = args.output_dir / args.drug
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": test["date"].iloc[steps:].reset_index(drop=True),
        "actual": actual, "prediction": prediction,
        "lower_95": lower, "upper_95": upper}).to_csv(
            output / "predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
