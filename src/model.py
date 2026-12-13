import numpy as np
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

CFG = {"N02BE": (30, 0.30, 150), "N02BA": (21, 0.35, 250), "N05B": (21, 0.30, 300)}


def sequences(features, target, steps):
    x = np.array(
        [features[i : i + steps] for i in range(len(features) - steps)],
        dtype=np.float32,
    )
    y = np.array(
        [target[i + steps] for i in range(len(target) - steps)],
        dtype=np.float32,
    )
    return x, y


def build_model(steps, dropout):
    model = Sequential(
        [
            LSTM(64, return_sequences=True, input_shape=(steps, 3)),
            Dropout(dropout),
            LSTM(32),
            Dropout(dropout),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(5e-4), loss="mse", metrics=["mae"])
    return model


def mc_predict(model, x, samples):
    return np.stack([model(x, training=True).numpy() for _ in range(samples)])
