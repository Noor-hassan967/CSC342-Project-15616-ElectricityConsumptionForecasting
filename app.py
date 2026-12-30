# Electricity Consumption Forecasting - Streamlit app
# It loads the trained LSTM and forecasts the next 1 to 12 hours.

import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"      # hide extra TensorFlow messages

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Electricity Forecast", page_icon=":material/bolt:", layout="wide")

# Ready examples for the user: name -> (date, hour)
EXAMPLES = {
    "Summer": ("2018-07-10", 6),
    "Winter": ("2018-01-05", 16),
    "Holiday": ("2016-11-24", 16),
}


# ---------- Load the model and data (cached, so it happens only once) ----------

@st.cache_resource(show_spinner="Loading the trained model...")
def load_model():
    from tensorflow import keras
    model = keras.models.load_model(BASE / "models" / "trained_model.keras")
    scaler = joblib.load(BASE / "models" / "scaler.joblib")
    info = json.loads((BASE / "models" / "app_info.json").read_text())
    return model, scaler, info


@st.cache_data
def load_history():
    data = pd.read_csv(BASE / "dataset" / "app_history.csv", parse_dates=["Datetime"])
    return data.set_index("Datetime")["PJME_MW"]


# ---------- Prediction: the same steps as in the notebook ----------

def calendar_inputs(times):
    # Hour, day and month as points on a circle (sine and cosine)
    columns = []
    for number, total in [(times.hour, 24), (times.day_of_week, 7), (times.month - 1, 12)]:
        angle = 2 * np.pi * np.asarray(number) / total
        columns += [np.sin(angle), np.cos(angle)]
    return np.column_stack(columns)


def forecast(past, hours_ahead, model, scaler):
    # past = the last 24 hours. Each prediction becomes an input for the next hour.
    scaled = scaler.transform(past.to_numpy().reshape(-1, 1))
    window = np.hstack([scaled, calendar_inputs(past.index)]).astype("float32")
    future = pd.date_range(past.index[-1] + pd.Timedelta(hours=1), periods=hours_ahead, freq="h")
    future_calendar = calendar_inputs(future)

    predictions = []
    for step in range(hours_ahead):
        next_use = model.predict(window[None], verbose=0)[0, 0]
        predictions.append(next_use)
        new_hour = np.hstack([next_use, future_calendar[step]]).astype("float32")
        window = np.vstack([window[1:], new_hour])

    mw = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))[:, 0]
    return pd.Series(mw, index=future)


# ---------- Check uploaded files before using them ----------

def read_upload(file, window):
    # Returns (last 24 hours, error message). Only one of them is filled.
    try:
        data = pd.read_csv(file)
    except Exception:
        return None, "This file could not be read. Please upload a CSV file."

    if not {"Datetime", "PJME_MW"}.issubset(data.columns):
        return None, "The file must have two columns named Datetime and PJME_MW."

    data["Datetime"] = pd.to_datetime(data["Datetime"], errors="coerce")
    data["PJME_MW"] = pd.to_numeric(data["PJME_MW"], errors="coerce")
    bad_rows = int(data[["Datetime", "PJME_MW"]].isna().any(axis=1).sum())
    if bad_rows:
        return None, f"{bad_rows} row(s) have an empty or wrong date or number. Please fix them."

    series = data.groupby("Datetime")["PJME_MW"].mean().sort_index()
    if len(series) < window:
        return None, f"The model needs at least {window} hours. Your file has {len(series)}."

    last = series.iloc[-window:]
    if (last.index.to_series().diff().dropna() != pd.Timedelta(hours=1)).any():
        return None, f"The last {window} rows must be exactly 1 hour apart, with no missing hour."
    if (last <= 0).any():
        return None, "Electricity use must be greater than 0."
    return last, None


# ---------- Forecast chart ----------

COLORS = {"Last 24 hours": "#9aa7b5", "What really happened": "#338ced", "Forecast": "#f47230"}


def draw_chart(past, predicted=None, actual=None, usual_error=None):
    # Before the model runs, there is only the first line. After that, all lines are shown.
    start = past.iloc[-1:]          # the other lines start at the last known hour, so they connect
    lines = {"Last 24 hours": past}
    if actual is not None and len(actual):
        lines["What really happened"] = pd.concat([start, actual])
    if predicted is not None:
        lines["Forecast"] = pd.concat([start, predicted])
    data = pd.concat([pd.DataFrame({"Time": line.index, "MW": line.values, "Line": name})
                      for name, line in lines.items()])

    time_axis = alt.X("Time:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelAngle=0, tickCount=6))
    chart = alt.Chart(data).mark_line(point=True, strokeWidth=2.5).encode(
        x=time_axis,
        y=alt.Y("MW:Q", title="Electricity use (MW)", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")),
        color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(lines), range=[COLORS[name] for name in lines])),
        tooltip=[alt.Tooltip("Line:N"), alt.Tooltip("Time:T", format="%a %d %b %Y %H:%M"),
                 alt.Tooltip("MW:Q", format=",.0f")],
    )
    if predicted is not None:
        # Shaded area = forecast plus and minus the usual error
        band = pd.DataFrame({"Time": predicted.index, "Low": predicted.values - usual_error,
                             "High": predicted.values + usual_error})
        area = alt.Chart(band).mark_area(color=COLORS["Forecast"], opacity=0.2).encode(
            x=time_axis, y=alt.Y("Low:Q", scale=alt.Scale(zero=False)), y2="High:Q")
        chart = area + chart
    return chart.properties(height=360)


def use_example(name):
    # Runs when the user clicks an example button
    date, hour = EXAMPLES[name]
    st.session_state["day"] = pd.Timestamp(date).date()
    st.session_state["hour"] = hour


# ---------- Load everything ----------

try:
    model, scaler, info = load_model()
    history = load_history()
    test_scores = pd.read_csv(BASE / "results" / "test_scores.csv", index_col=0)
    experiments = pd.read_csv(BASE / "results" / "experiments.csv", index_col=0)
except Exception as problem:
    st.error("The model or data files could not be loaded. Please check the models, dataset and results folders.")
    st.exception(problem)
    st.stop()

WINDOW = info["window"]
MAX_HOURS = info["max_hours_ahead"]
final = test_scores.loc["Final model"]
simple_guess = test_scores.loc["Guess: same as last hour"]

st.session_state.setdefault("day", pd.Timestamp(EXAMPLES["Summer"][0]).date())
st.session_state.setdefault("hour", EXAMPLES["Summer"][1])


# ---------- Page header ----------

# Remove the large empty space above the title
st.markdown("<style>.block-container {padding-top: 2.5rem;}</style>", unsafe_allow_html=True)

st.title("Electricity Consumption Forecasting")
st.write("See how much electricity people will need in the next hours. The model reads the last 24 hours of use "
         "and forecasts up to 12 hours ahead, so power companies can plan how much to produce.")

tab_forecast, tab_results, tab_how = st.tabs([
    ":material/show_chart: Make a forecast",
    ":material/fact_check: How accurate is it?",
    ":material/info: How it works",
])


# ---------- Tab 1: make a forecast ----------

with tab_forecast:
    controls, output = st.columns([1, 2], gap="large")
    past, actual = None, None

    with controls:
        with st.container(border=True):
            st.markdown("#### 1. Choose your data")
            source = st.radio(
                "Data source", ["Real past data", "My own data"], label_visibility="collapsed",
                captions=["Pick a date from 2016 to 2018. Best for seeing how close the forecast is to reality.",
                          "Upload a CSV file. Best for making a forecast from your own numbers."])

        with st.container(border=True):
            if source == "Real past data":
                st.markdown("#### 2. Choose the start time")
                st.caption("Click an example, or set your own date and hour.")
                for column, name in zip(st.columns(len(EXAMPLES)), EXAMPLES):
                    column.button(name, on_click=use_example, args=(name,), width="stretch")

                st.caption("**Summer** and **Winter** are normal days. **Holiday** is Thanksgiving 2016, "
                           "where the model makes bigger mistakes.")

                first, last = history.index[WINDOW], history.index[-1]
                date_side, hour_side = st.columns(2)
                day = date_side.date_input("Date", key="day", min_value=first.date(), max_value=last.date())
                hour = hour_side.selectbox("Hour", range(24), key="hour", format_func=lambda h: f"{h:02d}:00")
                st.caption(f"Choose from {first:%d %b %Y} to {last:%d %b %Y}. The model reads the 24 hours before this time.")

                start = pd.Timestamp(day) + pd.Timedelta(hours=hour)
                if start < first or start > last:
                    st.error(f"Please choose a time between {first:%d %b %Y %H:%M} and {last:%d %b %Y %H:%M}.")
                else:
                    position = history.index.get_loc(start)
                    past = history.iloc[position - WINDOW : position]
            else:
                st.markdown("#### 2. Upload your file")
                st.caption(f"The file needs two columns, **Datetime** and **PJME_MW**, with at least {WINDOW} hours "
                           "in a row. The forecast starts right after your last hour.")
                file = st.file_uploader("CSV file", type="csv")
                st.download_button("Download an example file", history.iloc[-48:].to_csv().encode(),
                                   "example_input.csv", "text/csv", icon=":material/download:")
                st.caption("Not sure about the format? Download this file and copy its layout.")
                if file is not None:
                    past, message = read_upload(file, WINDOW)
                    if message:
                        st.error(message)
                    elif past.min() < info["training_min"] or past.max() > info["training_max"]:
                        st.warning(f"Some values are outside the range the model learned ({info['training_min']:,.0f} to "
                                   f"{info['training_max']:,.0f} MW), so this forecast may be unreliable.")

        with st.container(border=True):
            st.markdown("#### 3. Choose how far ahead")
            hours_ahead = st.slider("Hours to forecast", 1, MAX_HOURS, 6)
            st.caption("1 hour is the most accurate. More hours help with planning, but the error grows.")

        run = st.button("Run forecast", type="primary", icon=":material/play_arrow:", width="stretch",
                        disabled=past is None)
        st.caption("Sends your 24 hours to the LSTM model and shows its forecast on the right."
                   if past is not None else "Complete the steps above first, then you can run the model.")

    # The forecast is kept in memory together with the settings that made it.
    # If the user changes a setting, the old forecast no longer matches and is hidden.
    settings = None if past is None else (source, past.index[-1], float(past.sum()), hours_ahead)
    if run:
        with st.spinner("The model is running..."):
            st.session_state["result"] = (settings, forecast(past, hours_ahead, model, scaler))
    saved_settings, predicted = st.session_state.get("result", (None, None))

    with output:
        if past is None:
            st.info("Complete the steps on the left. Your data will appear here.", icon=":material/arrow_back:")

        elif settings != saved_settings:
            if saved_settings is None:
                st.info("Your data is ready. Click **Run forecast** to start the model.", icon=":material/play_arrow:")
            else:
                st.info("You changed the settings. Click **Run forecast** to get a new result.", icon=":material/refresh:")
            st.markdown("#### Your input")
            st.caption("These are the 24 hours that the model will read. Check them before you run it.")
            st.altair_chart(draw_chart(past), width="stretch")

        else:
            if source == "Real past data":
                actual = history.loc[predicted.index[0] : predicted.index[-1]]
            usual_error = np.array(info["error_by_step"][:hours_ahead])

            card1, card2, card3 = st.columns(3)
            with card1:
                st.metric(f"Next hour, {predicted.index[0]:%H:%M}", f"{predicted.iloc[0]:,.0f} MW", border=True)
                change = predicted.iloc[0] - past.iloc[-1]
                st.caption(f"{abs(change):,.0f} MW {'more' if change >= 0 else 'less'} than the hour before.")
            with card2:
                st.metric(f"Highest hour, {predicted.idxmax():%H:%M}", f"{predicted.max():,.0f} MW", border=True)
                st.caption("The most power needed in this forecast.")
            with card3:
                if actual is not None and len(actual):
                    real_error = (predicted.loc[actual.index] - actual).abs().mean()
                    st.metric("Error of this forecast", f"{real_error / actual.mean():.1%}", border=True)
                    st.caption(f"On average {real_error:,.0f} MW away from what really happened.")
                else:
                    st.metric("Usual error, next hour", f"± {usual_error[0]:,} MW", border=True)
                    st.caption("How far the model is usually away from reality.")

            st.markdown("#### Forecast chart")
            st.caption("Gray is what the model read. Orange is its forecast, and the shaded area is the usual error."
                       + (" Blue is what really happened." if actual is not None and len(actual) else "")
                       + " Move your mouse over a point to see its value.")
            st.altair_chart(draw_chart(past, predicted, actual, usual_error), width="stretch")

            st.markdown("#### Hour by hour")
            st.caption("The same forecast as numbers. The usual error grows, because each forecast is used to make the next one.")
            table = pd.DataFrame({
                "Time": predicted.index.strftime("%a %d %b %Y, %H:%M"),
                "Forecast (MW)": predicted.round(0).values,
                "Usual error (MW)": usual_error,
            })
            if actual is not None and len(actual):
                table["Really happened (MW)"] = actual.reindex(predicted.index).round(0).values
            numbers = {name: st.column_config.NumberColumn(format="localized") for name in table.columns[1:]}
            st.dataframe(table, hide_index=True, width="stretch", column_config=numbers)
            st.download_button("Download this forecast", table.to_csv(index=False).encode(), "forecast.csv", "text/csv",
                               icon=":material/download:")
            st.caption("Saves the table as a CSV file that you can open in Excel.")


# ---------- Tab 2: accuracy ----------

with tab_results:
    st.write("These scores come from data between 2016 and 2018 that the model never saw during training.")

    card1, card2, card3 = st.columns(3)
    with card1:
        st.metric("Average error", f"{final['MAE']:,.0f} MW", border=True)
        st.caption("How far a next-hour forecast is from reality, on average (MAE).")
    with card2:
        st.metric("Average error in percent", f"{final['MAPE %']:.2f}%", border=True)
        st.caption("The same error compared with the real electricity use (MAPE).")
    with card3:
        st.metric("Better than a simple guess", f"{1 - final['RMSE'] / simple_guess['RMSE']:.0%}", border=True)
        st.caption("Compared with guessing that the next hour is the same as this hour (RMSE).")

    st.subheader("Final scores")
    st.caption("Lower is better in every column. RMSE punishes big mistakes more than MAE. MSE is RMSE squared.")
    st.dataframe(test_scores.style.format("{:,.2f}"), width="stretch")

    for picture, title, text in [
        ("fig9_actual_vs_predicted.png", "Forecast against reality",
         "A normal week and the worst week of the test data. The closer the two lines are, the better."),
        ("fig7_experiments.png", "How the best model was chosen",
         "Four versions were tested. The one with the lowest error was then trained for longer."),
        ("fig6_errors_before_after.png", "When the model makes mistakes",
         "Darker means a bigger error. Adding the hour, day and month reduced the errors on workday mornings."),
        ("fig8_loss.png", "How the model learned",
         "Both lines fall together, so the model learned real patterns and did not just memorise the data."),
    ]:
        path = BASE / "results" / picture
        if path.exists():
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.caption(text)
                st.image(str(path), width="stretch")

    with st.expander("See the scores of all experiments"):
        st.caption("These scores use validation data. It was used to choose the best model, not for the final scores above.")
        st.dataframe(experiments.style.format("{:,.2f}", na_rep="-"), width="stretch")


# ---------- Tab 3: how it works ----------

with tab_how:
    st.subheader("From past use to forecast")
    steps = [
        ("1. Read", f"The model takes the last {WINDOW} hours of electricity use, with the hour, day and month."),
        ("2. Scale", "Large MW values are changed to a range of about 0 to 1, because neural networks learn better on small numbers."),
        ("3. Predict", "An LSTM network, which has memory for time patterns, predicts the next hour."),
        ("4. Repeat", f"Each forecast is used as input for the next hour, up to {MAX_HOURS} hours."),
    ]
    for column, (title, text) in zip(st.columns(4), steps):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(text)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Why it matters")
        st.write("Electricity is hard to store in large amounts, so companies must produce what people need at that moment. "
                 "A good forecast helps to avoid both shortages and waste.")
        st.subheader("Dataset")
        st.write("145,366 hourly values from the PJM East power grid in the USA, from 2002 to 2018, in megawatts (MW). "
                 "The model learned from the oldest 70%. The next 15% was used to choose the best model, "
                 "and the newest 15% to test it.")
        st.link_button("Open the dataset on Kaggle", "https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption",
                       icon=":material/open_in_new:")
    with right:
        st.subheader("Model")
        st.table(pd.DataFrame({
            "Input": f"{WINDOW} hours x {model.input_shape[-1]} values",
            "Hidden layer": f"LSTM, {model.layers[0].units} units",
            "Output": "1 neuron, the next hour",
            "Trainable weights": f"{model.count_params():,}",
            "Loss and optimizer": "MSE and Adam",
        }.items(), columns=["Part", "Value"]).set_index("Part"))
        st.subheader("Limits")
        st.write("- It does not know the weather or public holidays, so special days have bigger errors.\n"
                 "- It learned from one US power grid, so it does not fit other places.\n"
                 f"- After about 14 hours a simple guess is better, so forecasts stop at {MAX_HOURS} hours.")