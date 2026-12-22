"""
Student Performance Analytics on OULAD - Streamlit GUI (CS 307 project, bonus)

Run:
    pip install -r requirements.txt
    python -m streamlit run app.py

Keep `oulad_processed.csv` (created by the last cells of the notebook) in the same folder as this file.
The app follows the notebook: early-warning risk model (day 28), exploration and statistics.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Student Performance Analytics (OULAD)", page_icon="🎓", layout="wide")
sns.set_theme(style="whitegrid")

DATA_FILE = Path(__file__).with_name("oulad_processed.csv")

# The model leaves out gender and disability on purpose (support should depend on behaviour and need).
FEATURES = ["log_clicks_pre", "log_clicks_d0_27", "log_active_days_d0_27", "studied_credits",
            "num_of_prev_attempts", "imd_num", "edu_num", "age_num", "date_registration"]
LABELS = {"log_clicks_pre": "Clicks before the course starts", "log_clicks_d0_27": "Clicks in days 0-27",
          "log_active_days_d0_27": "Active days in days 0-27", "studied_credits": "Registered credits",
          "num_of_prev_attempts": "Previous attempts", "imd_num": "Deprivation index (0 = most deprived)",
          "edu_num": "Prior education", "age_num": "Age band", "date_registration": "Registration day"}
EDU = {"No formal qualification": 0, "Lower than A Level": 1, "A Level or equivalent": 2,
       "Higher education qualification": 3, "Postgraduate qualification": 4}
AGE = {"Under 35": 0, "35 to 55": 1, "Over 55": 2}
REQUIRED = {"final_result", "passed", "completed", "highest_education", "edu_num", "age_band", "age_num", "imd_num",
            "studied_credits", "num_of_prev_attempts", "date_registration", "date_unregistration", "clicks_pre",
            "clicks_d0_27", "active_days_d0_27", "total_clicks", "active_days", "mean_score", "disability",
            "code_module"}
ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_data(source):
    return pd.read_csv(source)


def clean(raw):
    """Prepare the processed notebook file; returns the frame and the number of rows dropped."""
    df = raw.copy()
    num = ["passed", "edu_num", "age_num", "imd_num", "studied_credits", "num_of_prev_attempts", "date_registration",
           "clicks_pre", "clicks_d0_27", "active_days_d0_27", "total_clicks", "active_days"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    df = df.dropna(subset=num).reset_index(drop=True)
    for c in ["clicks_pre", "clicks_d0_27", "active_days_d0_27", "active_days", "total_clicks"]:
        df["log_" + c] = np.log1p(df[c])
    df["days_group"] = pd.cut(df["active_days"], [-1, 0, 20, 50, 100, 1000],
                              labels=["0", "1-20", "21-50", "51-100", "over 100"])
    df["early_group"] = pd.cut(df["clicks_d0_27"], [-1, 0, 49, 99, 199, 399, 1e9],
                               labels=["0", "1-49", "50-99", "100-199", "200-399", "400+"])
    df["credits_group"] = pd.cut(df["studied_credits"], [0, 60, 90, 120, 1000],
                                 labels=["60 or less", "61-90", "91-120", "over 120"])
    return df, n0 - len(df)


def early_cohort(df):
    """Students still registered on day 28 (the only ones an early warning on day 28 can act on)."""
    return df[df["date_unregistration"].isna() | (df["date_unregistration"] >= 28)].copy()


@st.cache_resource
def train_model(ec):
    not_pass = 1 - ec["passed"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    prob = cross_val_predict(clf, ec[FEATURES], not_pass, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             method="predict_proba")[:, 1]
    auc = roc_auc_score(not_pass, prob)
    band = pd.cut(prob, [0, 0.3, 0.6, 1], labels=["Low", "Medium", "High"], include_lowest=True)
    bands = pd.DataFrame({"band": band, "not_pass": not_pass.values}).groupby("band", observed=True)["not_pass"] \
        .agg(share="size", observed="mean")
    bands["share"] = bands["share"] / bands["share"].sum()
    clf.fit(ec[FEATURES], not_pass)
    return {"clf": clf, "auc": auc, "bands": bands}


def risk_level(p):
    return "Low" if p < 0.30 else ("Medium" if p < 0.60 else "High")


def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp


@st.cache_data
def run_tests(df):
    rows = []

    def add(name, stat, p, effect):
        rows.append({"Test": name, "Statistic": stat, "p-value": f"{p:.2e}", "Effect size": effect,
                     "Significant (0.05)": "Yes" if p < 0.05 else "No"})

    for col, label in [("log_total_clicks", "total clicks (log)"), ("log_clicks_d0_27", "clicks in days 0-27 (log)")]:
        a, b = df.loc[df.passed == 1, col], df.loc[df.passed == 0, col]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        add(f"Welch t-test: {label}, pass vs not pass", f"t={t:.1f}", p, f"d={cohen_d(a, b):.2f}")

    sc = df.dropna(subset=["mean_score"])
    a, b = sc.loc[sc.disability == "Y", "mean_score"], sc.loc[sc.disability == "N", "mean_score"]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    add("Welch t-test: mean score by disability", f"t={t:.1f}", p, f"d={cohen_d(a, b):.2f}")

    for col, label in [("highest_education", "highest education"), ("disability", "disability")]:
        ct = pd.crosstab(df[col], df["passed"])
        chi2, p, _, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        add(f"Chi-square: {label} vs pass", f"chi2={chi2:.1f}", p, f"V={v:.2f}")

    r, p = stats.pearsonr(sc["log_active_days"], sc["mean_score"])
    add("Pearson: log active days vs mean score", f"r={r:.2f}", p, f"r={r:.2f}")
    return pd.DataFrame(rows)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- load
st.title("🎓 Student Performance Analytics (OULAD)")
st.caption("CS 307 - Data Analysis and Algorithms | Early-warning risk, data exploration and statistics on the "
           "Open University Learning Analytics Dataset")

if DATA_FILE.exists():
    raw = load_data(str(DATA_FILE))
else:
    st.warning("`oulad_processed.csv` was not found next to app.py. Run the notebook first (its last cells create it) "
               "or upload the file here.")
    uploaded = st.file_uploader("Upload oulad_processed.csv", type=["csv"])
    if uploaded is None:
        st.stop()
    raw = load_data(uploaded)

missing_cols = REQUIRED - set(raw.columns)
if missing_cols:
    st.error(f"The file is missing required columns: {sorted(missing_cols)}. Re-run the notebook to recreate it.")
    st.stop()

df, dropped = clean(raw)
if dropped:
    st.warning(f"{dropped} row(s) were ignored because a required value is missing or not a number.")
ec = early_cohort(df)
if len(ec) < 200:
    st.error("Too few usable rows to train the model. Check the data file.")
    st.stop()
with st.spinner("Training the risk model (first run only)..."):
    model = train_model(ec)

tab_predict, tab_explore, tab_stats, tab_about = st.tabs(["🎯 Early warning", "📊 Explore", "🧪 Statistics", "ℹ️ About"])

# ----------------------------------------------------------------------------- predict
with tab_predict:
    st.subheader("Risk of not passing, using only what is known on day 28")
    st.caption("Enter what the student did in the first 4 weeks of the module. The model gives the chance that the "
               "student will not pass (fail or withdraw).")
    left, right = st.columns([1, 1])

    with left:
        clicks28 = st.slider("Clicks on the VLE in days 0-27", 0, 1500, int(ec["clicks_d0_27"].median()), 10)
        days28 = st.slider("Different days active in days 0-27", 0, 28, int(ec["active_days_d0_27"].median()))
        pre = st.slider("Clicks before the course started", 0, 500, int(ec["clicks_pre"].median()), 5)
        credits = st.select_slider("Registered credits (workload)", options=[30, 60, 90, 120, 150, 180, 240, 300],
                                   value=60)
        prev = st.select_slider("Previous attempts at this module", options=[0, 1, 2, 3, 4, 5], value=0)
        edu_label = st.selectbox("Highest education", list(EDU), index=2)
        age_label = st.radio("Age band", list(AGE), index=0, horizontal=True, key="pred_age")
        c1, c2 = st.columns([3, 1])
        with c2:
            imd_unknown = st.checkbox("Unknown", key="imd_unknown")
        with c1:
            imd = st.slider("Deprivation index (0 = most deprived, 9 = least)", 0, 9, int(round(ec["imd_num"].median())),
                            disabled=imd_unknown)
        reg_day = st.slider("Registration day (negative = days before the module started)", -300, 30,
                            int(ec["date_registration"].median()), key="pred_reg")
        st.caption("Ticking 'Unknown' uses the dataset median, as in the notebook.")

    row = pd.DataFrame([{
        "log_clicks_pre": np.log1p(pre), "log_clicks_d0_27": np.log1p(clicks28),
        "log_active_days_d0_27": np.log1p(days28), "studied_credits": credits, "num_of_prev_attempts": prev,
        "imd_num": ec["imd_num"].median() if imd_unknown else imd, "edu_num": EDU[edu_label],
        "age_num": AGE[age_label], "date_registration": reg_day}])[FEATURES]

    p_np = float(model["clf"].predict_proba(row)[0, 1])
    level = risk_level(p_np)
    observed = float(model["bands"].loc[level, "observed"]) if level in model["bands"].index else float("nan")

    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Chance of not passing", f"{p_np * 100:.0f}%")
        m2.metric("Risk level", level)
        m3.metric("Observed in this band", f"{observed * 100:.0f}%")

        if level == "Low":
            st.success("Low risk. No special follow-up is needed based on the first 4 weeks.")
        elif level == "Medium":
            st.warning("Medium risk. A reminder or a short check-in from the tutor is recommended.")
        else:
            st.error("High risk. Contact this student now: most students with this profile do not pass.")

        flags = []
        if clicks28 < 100:
            flags.append("fewer than 100 clicks in days 0-27")
        if days28 <= 5:
            flags.append("active on 5 days or fewer in days 0-27")
        if pre == 0:
            flags.append("no visit before the course started")
        if prev > 0:
            flags.append("repeating the module")
        st.markdown("**Screening rules triggered:** " + ("; ".join(flags) + "." if flags else "none."))

        scaler, lr = model["clf"][0], model["clf"][-1]
        z = (row.values[0] - scaler.mean_) / scaler.scale_
        contrib = pd.Series(lr.coef_[0] * z, index=[LABELS[f] for f in FEATURES]).sort_values()
        st.markdown("**What pushes the risk up or down?**")
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(contrib.index, contrib.values, color=["#31a354" if v < 0 else "#de2d26" for v in contrib.values])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Contribution to the risk of not passing (green lowers it, red raises it)")
        plt.tight_layout()
        show(fig)

    st.caption(f"Risk model cross-validated AUC = {model['auc']:.2f}: it ranks students well enough to prioritise "
               "follow-up, but it is not certain. Use it together with the tutor's judgement.")

# ----------------------------------------------------------------------------- explore
with tab_explore:
    st.subheader("Explore the data")
    f1, f2, f3 = st.columns(3)
    with f1:
        mods = st.multiselect("Module", sorted(df["code_module"].unique()), default=sorted(df["code_module"].unique()))
    with f2:
        edus = st.multiselect("Highest education", sorted(df["highest_education"].unique()),
                              default=sorted(df["highest_education"].unique()))
    with f3:
        ages = st.multiselect("Age band", sorted(df["age_band"].unique()), default=sorted(df["age_band"].unique()))

    view = df[df["code_module"].isin(mods) & df["highest_education"].isin(edus) & df["age_band"].isin(ages)]
    if view.empty:
        st.info("No students match these filters.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Enrolments", f"{len(view):,}")
        k2.metric("Pass rate", f"{view['passed'].mean() * 100:.1f}%")
        k3.metric("Withdrawn", f"{(view['final_result'] == 'Withdrawn').mean() * 100:.1f}%")
        k4.metric("Median active days", f"{view['active_days'].median():.0f}")

        c1, c2 = st.columns(2)
        with c1:
            cnt = view["final_result"].value_counts().reindex(ORDER).fillna(0)
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.bar(cnt.index, cnt.values, color=["#08519c", "#6baed6", "#fd8d3c", "#d94801"])
            ax.set_title("Final result")
            show(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            for val, name, col in [(1, "Passed", "#08519c"), (0, "Not passed", "#d94801")]:
                x = view.loc[(view["passed"] == val) & (view["total_clicks"] > 0), "log_total_clicks"]
                if len(x) > 1:
                    sns.kdeplot(x, ax=ax, fill=True, color=col, label=name)
            ax.set_xlabel("log(1 + total clicks)")
            ax.legend()
            ax.set_title("Engagement of students who pass or not")
            show(fig)

        c3, c4 = st.columns(2)
        with c3:
            rate = view.groupby("early_group", observed=True)["passed"].mean()
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.bar(rate.index.astype(str), rate.values, color="#3182bd")
            ax.set_ylim(0, 1.05)
            ax.set_xlabel("Clicks in the first 28 days")
            ax.set_title("P(pass | early clicks)")
            show(fig)
        with c4:
            rate = view.groupby("days_group", observed=True)["passed"].mean()
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.bar(rate.index.astype(str), rate.values, color="#e6550d")
            ax.set_ylim(0, 1.05)
            ax.set_xlabel("Active days in the whole module")
            ax.set_title("P(pass | active days)")
            show(fig)

        st.dataframe(view.head(200))
        st.download_button("Download filtered data (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="filtered_students.csv", mime="text/csv")

# ----------------------------------------------------------------------------- statistics
with tab_stats:
    st.subheader("Hypothesis tests")
    st.caption("Computed live on the data. With this many students almost every p-value is tiny, so look at the effect "
               "size to see whether a difference is large enough to matter.")
    st.dataframe(run_tests(df))

    st.subheader("Probability of passing")
    c1, c2, c3 = st.columns(3)
    for col, group, title in [(c1, "days_group", "P(pass | active days)"), (c2, "early_group", "P(pass | early clicks)"),
                              (c3, "credits_group", "P(pass | registered credits)")]:
        with col:
            st.markdown(f"**{title}**")
            st.dataframe(df.groupby(group, observed=True)["passed"].agg(P_pass="mean", students="count").round(3))

# ----------------------------------------------------------------------------- about
with tab_about:
    st.subheader("About this app")
    st.markdown(
        "- **Data:** the Open University Learning Analytics Dataset (real data from The Open University, UK): one row "
        "per student enrolled in a module presentation.\n"
        "- **Target:** *not passing* = Fail or Withdrawn (a pass is Pass or Distinction).\n"
        "- **Early-warning model:** logistic regression using only information available by day 28, for students "
        "still registered on day 28. It deliberately leaves out gender and disability.\n"
        "- **Risk levels:** Low (< 30%), Medium (30-60%), High (>= 60%).\n"
        "- **Limitations:** associations, not causes; the thresholds were chosen on this data; study time is measured "
        "by VLE activity, not hours."
    )
    a, b = st.columns(2)
    a.metric("Risk model AUC (5-fold CV)", f"{model['auc']:.2f}")
    b.metric("Students in the day-28 cohort", f"{len(ec):,}")
    st.markdown("**Observed not-pass rate in each risk band (cross-validated)**")
    st.dataframe(model["bands"].rename(columns={"share": "share of students", "observed": "observed not-pass rate"}).round(3))
