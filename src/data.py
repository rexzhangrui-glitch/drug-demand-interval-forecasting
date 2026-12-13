import pandas as pd

WEEKDAYS = {
    "Sunday": 0,
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
}


def load_split(path, drug):
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["datum"], errors="coerce")
    frame["Weekday"] = frame["Weekday Name"].map(WEEKDAYS)
    frame = frame.dropna(
        subset=["date", "Year", "Month", "Weekday", drug]
    ).sort_values("date")
    train = frame[frame["Year"] <= 2018].reset_index(drop=True)
    test = frame[frame["Year"] == 2019].reset_index(drop=True)
    return train, test
