"""STEP 3: Human vs Oracle. Run with:  streamlit run app.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from oracle_utils import (CLOSE_RACE, clean_table, describe_dataset, get_algorithms,
                          load_pmlb, race_one)

ALGOS = list(get_algorithms())
PLAIN = {
    "log_rows": "number of rows", "log_features": "number of columns",
    "log_rows_per_feature": "rows per column", "classes": "number of classes",
    "class_balance": "class balance", "biggest_class_share": "size of the biggest class",
    "yes_no_features": "share of yes/no columns", "few_value_features": "share of columns with few values",
    "skewness": "how lopsided the numbers are", "outliers": "share of extreme values",
    "feature_overlap": "how much columns repeat each other", "compressibility": "how hard it is to compress",
    "average_signal": "average usefulness of columns", "strongest_signal": "usefulness of the best column",
    "average_separation": "average gap between classes", "strongest_separation": "biggest gap between classes",
}


@st.cache_data
def load_table():
    return pd.read_csv("data/meta_dataset.csv")


@st.cache_resource
def train_oracle(hidden_family):
    """Learn from every past race, except the family of the dataset being tested."""
    table = load_table()
    table = table[table["family"] != hidden_family]
    return get_algorithms()["Logistic Regression"].fit(table[list(PLAIN)].to_numpy(), table["winner"])


def race_chart(scores, winner=None):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    values = [100 * scores.get(a, 0) for a in ALGOS]
    bars = ax.barh(ALGOS, values, height=0.65, color=["#16a34a" if a == winner else "#2563eb" for a in ALGOS])
    ax.bar_label(bars, [f"{v:.1f}" if v else "waiting" for v in values], padding=4)
    ax.set(xlim=(0, 110), xlabel="Balanced accuracy (%)")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


st.set_page_config(page_title="The Algorithm Oracle", page_icon="🔮")
st.title("🔮 The Algorithm Oracle")
st.write("Which algorithm will win on this dataset? You guess, the Oracle guesses, then all seven race.")

# ---------- 1. Choose data ----------
st.header("1. Choose a dataset")
table = load_table()
source = st.radio("Where is the data from?", ["Pick an example", "Upload my own CSV"], horizontal=True)
try:
    if source == "Pick an example":
        names = table["dataset"].tolist()
        name = st.selectbox("Example dataset", names, index=names.index("titanic"))
        hidden = table.set_index("dataset").loc[name, "family"]
        st.caption("The Oracle never sees this dataset, or close copies of it, while learning.")
        X, y = load_pmlb(name)
    else:
        file = st.file_uploader("CSV file", type="csv")
        if file is None:
            st.stop()
        data = pd.read_csv(file)
        name, hidden = file.name, None
        st.dataframe(data.head())
        target = st.selectbox("Which column should be predicted?", data.columns, index=len(data.columns) - 1)
        if pd.api.types.is_numeric_dtype(data[target]) and data[target].nunique() > 30:
            st.error("This column has too many different numbers. Pick a column with categories, like yes/no.")
            st.stop()
        X, y = clean_table(data, target)
except ValueError as problem:
    st.error(f"This dataset cannot be used: {problem}.")
    st.stop()
except OSError:
    st.error("Could not download this dataset. Check your internet, or upload a CSV.")
    st.stop()
st.write(f"**{len(y)}** rows, **{X.shape[1]}** useful columns, **{len(np.unique(y))}** classes")

# ---------- 2. Guesses ----------
st.header("2. Make your guess")
human = st.selectbox("Human's pick", ALGOS, index=None, placeholder="Choose an algorithm")
if human is None or not st.button("Ask the Oracle and start the race", type="primary"):
    st.stop()

oracle = train_oracle(hidden)
facts = pd.DataFrame([describe_dataset(X, y)])[list(PLAIN)]
chance = pd.Series(oracle.predict_proba(facts.to_numpy())[0], oracle.classes_).sort_values(ascending=False)
pick = chance.index[0]
left, right = st.columns(2)
left.metric("Human says", human)
right.metric("Oracle says", pick, f"{chance.iloc[0]:.0%} confident", delta_color="off")
if chance.iloc[0] < 0.4:
    st.info(f"The Oracle is unsure. Its second choice is {chance.index[1]} ({chance.iloc[1]:.0%}).")
model = oracle[-1]
push = model.coef_[list(oracle.classes_).index(pick)] * oracle[0].transform(facts.to_numpy())[0]
reasons = [PLAIN[facts.columns[i]] for i in np.argsort(push)[::-1][:3]]
st.write(f"What pushed it towards {pick}: " + ", ".join(reasons) + ".")

# ---------- 3. The race ----------
st.header("3. The race")
board, scores = st.empty(), {}
for algo in ALGOS:
    with st.spinner(f"{algo} is running..."):
        scores[algo] = race_one(algo, X, y)
    fig = race_chart(scores)
    board.pyplot(fig)
    plt.close(fig)
final = pd.Series(scores).sort_values(ascending=False)
winner = final.index[0]
board.pyplot(race_chart(scores, winner))

st.subheader(f"🏆 {winner} wins with {100 * final.iloc[0]:.1f}%")
if final.iloc[0] - final.iloc[1] < CLOSE_RACE:
    st.warning(f"Too close to call: {final.index[1]} is less than 1 point behind.")
lost = {who: 100 * (final.iloc[0] - scores[a]) for who, a in (("Human", human), ("Oracle", pick))}
for who, points in lost.items():
    st.write(f"**{who}** lost {points:.1f} points compared with the winner.")
if abs(lost["Human"] - lost["Oracle"]) < 0.05:
    st.success("It's a draw!")
else:
    st.success(f"{min(lost, key=lost.get)} beats {max(lost, key=lost.get)}!")
