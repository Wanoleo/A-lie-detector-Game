import os
import time
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix
import streamlit as st

# ──────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────
QUESTIONS_FILE        = "questions.txt"
CSV_FILE              = "big_lie_detector_dataset.csv"
QUESTIONS_PER_SESSION = 20
MIN_ROWS_TO_TRAIN     = 20   # one full session fills this

TRAP_QUESTIONS = {
    "Have you ever told even a small lie in your life?":                 "yes",
    "Have you ever felt nervous before answering a difficult question?":  "yes",
    "Have you ever made a mistake you were embarrassed about?":          "yes",
    "Have you ever wanted to avoid an uncomfortable conversation?":      "yes",
}

STAGE_IDLE     = "idle"
STAGE_QUESTION = "question"
STAGE_DONE     = "done"

REQUIRED_COLS = ["category", "answer", "response_time", "was_honest"]

# ══════════════════════════════════════════════════════════════════════
# 1. LOAD QUESTIONS
# ══════════════════════════════════════════════════════════════════════
@st.cache_data
def load_questions(path: str) -> list:
    questions = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "|" not in line:
                    continue
                parts = line.split("|", 1)
                if len(parts) == 2:
                    cat, q = parts[0].strip(), parts[1].strip()
                    if cat and q:
                        questions.append((cat, q))
    except FileNotFoundError:
        st.error(f"Questions file '{path}' not found.")
    return questions

# ══════════════════════════════════════════════════════════════════════
# 2. CSV HELPERS
# ══════════════════════════════════════════════════════════════════════
def load_csv() -> pd.DataFrame:
    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
        # Ensure clean column names by stripping whitespace just in case
        df.columns = df.columns.str.strip()
        if all(c in df.columns for c in REQUIRED_COLS):
            return df[REQUIRED_COLS].dropna()
    return pd.DataFrame(columns=REQUIRED_COLS)

def append_session_to_csv(rows: list) -> None:
    new_df = pd.DataFrame(rows, columns=REQUIRED_COLS)
    if os.path.exists(CSV_FILE):
        existing = pd.read_csv(CSV_FILE)
        existing.columns = existing.columns.str.strip()
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined.to_csv(CSV_FILE, index=False)
    else:
        new_df.to_csv(CSV_FILE, index=False)

# ══════════════════════════════════════════════════════════════════════
# 3. AUTO-LABEL (no self-report — derived from signals)
# ══════════════════════════════════════════════════════════════════════
def score_session(session_data: list, trap_hits: list) -> list:
    times = [r["response_time"] for r in session_data]
    mean_t = np.mean(times)
    std_t = max(np.std(times), 0.01)
    
    scored = []
    for i, row in enumerate(session_data):
        z = (row["response_time"] - mean_t) / std_t
        # Flag if response is unusually slow OR if trap question was failed
        suspicious = (z > 1.2) or trap_hits[i]
        
        row_copy = dict(row)
        row_copy["was_honest"] = 0 if suspicious else 1
        scored.append(row_copy)
    return scored

# ══════════════════════════════════════════════════════════════════════
# 4. ML MODELS
# ══════════════════════════════════════════════════════════════════════
def train_models(df: pd.DataFrame):
    if len(df) < MIN_ROWS_TO_TRAIN or df["was_honest"].nunique() < 2:
        return None
    
    le = LabelEncoder()
    df = df.copy()
    
    # Ensure clean column names
    df["category_enc"] = le.fit_transform(df["category"])
    df["answer_enc"] = df["answer"].apply(
        lambda x: 1 if str(x).strip().lower() == "yes" else 0
    )

    X = df[["category_enc", "answer_enc", "response_time"]].values
    y = df["was_honest"].astype(int).values

    # Handle case where only one class exists despite nunique check (edge case)
    if len(np.unique(y)) < 2:
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Logistic Regression
    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train_s, y_train)
    lr_acc = lr.score(X_test_s, y_test)

    # MLP Neural Network
    nn = MLPClassifier(
        hidden_layer_sizes=(32, 16, 8),
        activation="relu",
        solver="adam",
        max_iter=400,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    )
    nn.fit(X_train_s, y_train)
    nn_acc = nn.score(X_test_s, y_test)
    y_pred = nn.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)

    return lr, nn, le, scaler, lr_acc, nn_acc, cm

# ══════════════════════════════════════════════════════════════════════
# 5. VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════
def make_visualizations(df: pd.DataFrame) -> list:
    sns.set_theme(style="darkgrid", palette="deep")
    plt.rcParams.update({
        "figure.facecolor": "#0f1117",
        "axes.facecolor": "#1a1d27",
        "text.color": "#e0e0e0",
        "axes.labelcolor": "#e0e0e0",
        "xtick.color": "#aaaaaa",
        "ytick.color": "#aaaaaa",
        "axes.titlecolor": "#ffffff",
        "grid.color": "#2a2d3a",
    })
    
    figs = []
    
    # Fig 1: Response-time histogram
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    h = df[df["was_honest"] == 1]["response_time"]
    l = df[df["was_honest"] == 0]["response_time"]
    
    if not h.empty:
        ax1.hist(h, bins=20, alpha=0.75, color="#00d4aa", label="Honest")
        ax1.axvline(h.median(), color="#00ffcc", linestyle="--", linewidth=1.5,
                    label=f"Honest median {h.median():.2f}s")
    if not l.empty:
        ax1.hist(l, bins=20, alpha=0.75, color="#ff4b6e", label="Deceptive")
        ax1.axvline(l.median(), color="#ff2255", linestyle="--", linewidth=1.5,
                    label=f"Deceptive median {l.median():.2f}s")
                    
    ax1.set_title("Response Time Distribution", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Response Time (s)")
    ax1.set_ylabel("Frequency")
    ax1.legend(fontsize=8)
    fig1.tight_layout()
    figs.append(fig1)

    # Fig 2: Boxplot by category
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    df2 = df.copy()
    df2["Label"] = df2["was_honest"].map({1: "Honest", 0: "Deceptive"})
    
    order = df2.groupby("category")["response_time"].median().sort_values().index.tolist()
    
    sns.boxplot(data=df2, x="category", y="response_time", hue="Label",
                order=order,
                palette={"Honest": "#00d4aa", "Deceptive": "#ff4b6e"},
                ax=ax2, width=0.6)
    ax2.set_title("Response Time by Category", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Category")
    ax2.set_ylabel("Response Time (s)")
    ax2.legend(title="Detection", fontsize=8)
    fig2.tight_layout()
    figs.append(fig2)

    # Fig 3: Honesty rate per category
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    hr = (df.groupby("category")["was_honest"]
          .mean().reset_index()
          .rename(columns={"was_honest": "honesty_rate"})
          .sort_values("honesty_rate"))
          
    colors3 = ["#ff4b6e" if r < 0.5 else "#00d4aa" for r in hr["honesty_rate"]]
    ax3.barh(hr["category"], hr["honesty_rate"], color=colors3)
    ax3.axvline(0.5, color="#888888", linestyle="--", linewidth=1.2, label="50% threshold")
    ax3.set_title("Honesty Rate per Category", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Proportion of Honest Answers")
    ax3.set_xlim(0, 1)
    ax3.legend(fontsize=8)
    fig3.tight_layout()
    figs.append(fig3)

    # Fig 4: Avg response time heatmap
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    df4 = df.copy() 
    df4["Label"] = df4["was_honest"].map({1: "Honest", 0: "Deceptive"})
    pivot = (df4.groupby(["category", "Label"])["response_time"]
             .mean().unstack(fill_value=0))
             
    # Ensure both columns exist for heatmap
    if "Honest" not in pivot.columns: pivot["Honest"] = 0
    if "Deceptive" not in pivot.columns: pivot["Deceptive"] = 0
            
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="plasma",
                linewidths=0.5, cbar_kws={"label": "Avg Response Time (s)"}, ax=ax4)
    ax4.set_title("Avg Response Time Heatmap\n(Category × Verdict)",
                  fontsize=12, fontweight="bold")
    fig4.tight_layout()
    figs.append(fig4)

    # Fig 5: Count per category
    fig5, ax5 = plt.subplots(figsize=(7, 4))
    df5 = df.copy()
    df5["Label"] = df5["was_honest"].map({1: "Honest", 0: "Deceptive"})
    sns.countplot(data=df5, x="category", hue="Label",
                  palette={"Honest": "#00d4aa", "Deceptive": "#ff4b6e"}, ax=ax5)
    ax5.set_title("Honest vs Deceptive Count per Category",
                  fontsize=12, fontweight="bold")
    ax5.set_xlabel("Category")
    ax5.set_ylabel("Count")
    ax5.legend(title="Detection", fontsize=8)
    fig5.tight_layout()
    figs.append(fig5)

    # Fig 6: Rolling deception rate
    fig6, ax6 = plt.subplots(figsize=(7, 4))
    df6 = df.copy().reset_index(drop=True)
    df6["lie"] = 1 - df6["was_honest"]
    rolling = df6["lie"].rolling(window=10, min_periods=3).mean()
    
    ax6.plot(rolling.index, rolling.values, color="#ff4b6e", linewidth=2,
             label="Deception rate (rolling 10)")
    ax6.axhline(0.5, color="#888888", linestyle="--", linewidth=1)
    ax6.fill_between(rolling.index, rolling.values, 0.5,
                     where=(rolling.values > 0.5),
                     color="#ff4b6e", alpha=0.25, label="Above suspicion threshold")
    ax6.fill_between(rolling.index, rolling.values, 0.5,
                     where=(rolling.values <= 0.5),
                     color="#00d4aa", alpha=0.15)
    ax6.set_title("Deception Rate Over Time (All Sessions)",
                  fontsize=12, fontweight="bold")
    ax6.set_xlabel("Answer Index (cumulative)")
    ax6.set_ylabel("Rolling Deception Rate")
    ax6.set_ylim(0, 1)
    ax6.legend(fontsize=8)
    fig6.tight_layout()
    figs.append(fig6)

    return figs

# ══════════════════════════════════════════════════════════════════════
# 6. SESSION STATE
# ══════════════════════════════════════════════════════════════════════
def init_state() -> None:
    defaults = {
        "stage": STAGE_IDLE,
        "questions": [],
        "index": 0,
        "session_data": [],
        "trap_flags": [],
        "start_time": None,
        "results": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════
# 7. CALLBACKS
# ══════════════════════════════════════════════════════════════════════
def cb_start_game() -> None:
    all_qs = load_questions(QUESTIONS_FILE)
    if not all_qs:
        st.error("No questions loaded. Check questions.txt")
        return
        
    trap_qs = [("trap", q) for q in random.sample(list(TRAP_QUESTIONS.keys()), 2)]
    
    # Ensure we don't sample more than available
    pool_size = min(QUESTIONS_PER_SESSION - 2, len(all_qs))
    pool = random.sample(all_qs, pool_size)
    
    # Construct session: some normal, traps in middle, rest normal
    chosen = pool[:10] + trap_qs + pool[10:] 
    random.shuffle(chosen)
    
    st.session_state.update({
        "stage": STAGE_QUESTION,
        "questions": chosen,
        "index": 0,
        "session_data": [],
        "trap_flags": [],
        "start_time": time.perf_counter(),
        "results": None,
    })

def cb_answer(answer: str) -> None:
    if st.session_state["stage"] != STAGE_QUESTION:
        return
    if st.session_state["index"] >= len(st.session_state["questions"]):
        return
    # Guard against invalid state or rapid clicks
    if st.session_state["stage"] != STAGE_QUESTION:
        return
        
    idx = st.session_state["index"]
    questions_list = st.session_state["questions"]
    
    # CRITICAL FIX: Double check bounds before accessing list
    if idx >= len(questions_list):
        st.session_state["stage"] = STAGE_DONE
        return

    resp_time = round(time.perf_counter() - st.session_state["start_time"], 3)
    cat, q = questions_list[idx]
    
    trap_expected = TRAP_QUESTIONS.get(q)
    trap_violated = (trap_expected is not None and
                     answer.lower() != trap_expected.lower())
                     
    st.session_state["session_data"].append({
        "category": "personal" if cat == "trap" else cat,
        "answer": answer,
        "response_time": resp_time,
        "was_honest": None,
        "question": q,
    })
    st.session_state["trap_flags"].append(trap_violated)
    
    # Move to next question
    st.session_state["index"] += 1

    if st.session_state["index"] < len(st.session_state["questions"]):
        # Reset timer for next question
        st.session_state["start_time"] = time.perf_counter()
    else:
        st.session_state["stage"] = STAGE_DONE
        _finish_session()

def _finish_session() -> None:
    scored = score_session(
        st.session_state["session_data"],
        st.session_state["trap_flags"]
    )
    
    rows_to_save = [{k: v for k, v in r.items() if k in REQUIRED_COLS}
                    for r in scored]
    append_session_to_csv(rows_to_save)
    
    full_df = load_csv()
    result = train_models(full_df)
    
    n_deceptive = sum(1 for r in scored if r["was_honest"] == 0)
    n_total = len(scored)
    deception_pct = n_deceptive / n_total if n_total else 0

    if result is None:
        st.session_state["results"] = {
            "enough_data": False,
            "total_rows": len(full_df),
            "deception_pct": deception_pct,
            "n_deceptive": n_deceptive,
            "n_total": n_total,
            "session_scored": scored,
        }
        return

    lr, nn, le, scaler, lr_acc, nn_acc, cm = result

    # Per-answer suspicion via predict_proba
    predictions = []
    for row in scored:
        try:
            cat_enc = le.transform([row["category"]])[0]
        except ValueError:
            cat_enc = 0
        ans_enc = 1 if row["answer"].lower() == "yes" else 0
        sample = scaler.transform([[cat_enc, ans_enc, row["response_time"]]])
        
        # predict_proba returns [prob_class_0, prob_class_1]
        # Assuming class 0 is 'deceptive' based on typical sklearn labeling of 0/1
        # But let's be safe: usually 0 is first class found. 
        # In our data, 0=deceptive, 1=honest.
        prob_deceptive = float(nn.predict_proba(sample)[0][0])
        
        # Suspicion is directly the probability of being deceptive
        predictions.append(prob_deceptive)

    avg_suspicion = float(np.mean(predictions)) if predictions else 0.0

    st.session_state["results"] = {
        "enough_data": True,
        "avg_suspicion": avg_suspicion,
        "predictions": predictions,
        "lr_acc": lr_acc,
        "nn_acc": nn_acc,
        "cm": cm,
        "total_rows": len(full_df),
        "honest_rows": int(full_df["was_honest"].sum()),
        "lie_rows": int((full_df["was_honest"] == 0).sum()),
        "deception_pct": deception_pct,
        "n_deceptive": n_deceptive,
        "n_total": n_total,
        "session_scored": scored,
        "figs": make_visualizations(full_df),
    }

# ══════════════════════════════════════════════════════════════════════
# 8. PAGE LAYOUT
# ══════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="AI Lie Detector", page_icon="🕵️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Exo 2', sans-serif; }
h1, h2, h3 { font-family: 'Exo 2', sans-serif !important; font-weight: 800 !important; }

.stButton > button {
    font-family: 'Exo 2', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 4px !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(0,212,170,0.3);
}
.category-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72em;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    background: rgba(0,212,170,0.15);
    color: #00d4aa;
    border: 1px solid rgba(0,212,170,0.4);
    margin-bottom: 10px;
}
.question-text {
    font-size: 1.35em;
    font-weight: 600;
    line-height: 1.4;
    margin: 16px 0 24px 0;
    padding: 18px 22px;
    border-left: 4px solid #00d4aa;
    background: rgba(0,212,170,0.05);
    border-radius: 0 8px 8px 0;
}
.score-line {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.82em;
    color: #aaa;
    padding: 3px 0;
}
.suspicion-bar-wrap {
    background: #1a1d27;
    border-radius: 6px;
    height: 12px;
    overflow: hidden;
    margin: 8px 0 4px 0;
}
</style>
""", unsafe_allow_html=True)

init_state()

# Header
st.markdown("# 🕵️ AI Lie Detector")
st.markdown(
    "Answer **Yes** or **No** to each question. "
    "The AI measures your **response time**, **answer patterns**, and **trap question reactions** — "
    "then decides whether you've been deceptive. No self-reporting. No confessions required."
)
st.divider()

left_col, right_col = st.columns([1, 1], gap="large")

# ══════════════════════════════════════════════════════════════════════
# LEFT — Game
# ══════════════════════════════════════════════════════════════════════
with left_col:
    st.subheader("🎮 Game")
    stage = st.session_state["stage"]
    total = len(st.session_state["questions"])
    
    if stage == STAGE_IDLE:
        st.info("Press **Start** to begin. Answer quickly and naturally — hesitation is data.")
        st.button("▶ Start Game", type="primary",
                  on_click=cb_start_game, use_container_width=True)

    elif stage == STAGE_QUESTION:
        idx = st.session_state["index"]
        # SAFETY CHECK: Only render if index is valid
        if idx < total:
            cat, q = st.session_state["questions"][idx]
            cat_disp = "sensitive" if cat == "trap" else cat

            st.progress(idx / total, text=f"Question {idx + 1} / {total}")
            st.markdown(f'<span class="category-badge">{cat_disp}</span>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="question-text">{q}</div>',
                        unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            c1.button("✅ YES", type="primary", use_container_width=True,
                      on_click=cb_answer, args=("yes",))
            c2.button("❌ NO", type="secondary", use_container_width=True,
                      on_click=cb_answer, args=("no",))
            st.caption("⏱ Response time is measured from when this question appeared.")
        else:
            # Fallback if index somehow exceeds total during render
            st.session_state["stage"] = STAGE_DONE
            st.rerun()

    elif stage == STAGE_DONE:
        st.success(f"✅ Session complete — **{total} questions** analysed.")
        st.button("▶ Start New Game", type="primary",
                  on_click=cb_start_game, use_container_width=True)

        res = st.session_state["results"]
        if res:
            st.markdown("---")
            st.markdown("**📋 Answer Log (this session)**")
            scored = res.get("session_scored", [])
            preds = res.get("predictions", [None] * len(scored))
            
            for i, (row, prob) in enumerate(zip(scored, preds)):
                flag = "🔴" if row["was_honest"] == 0 else "🟢"
                cat = row["category"].upper()
                ans = row["answer"].upper()
                rt = row["response_time"]
                ptext = f" suspicion {prob:.2f}" if prob is not None else ""
                
                st.markdown(
                    f'<div class="score-line">{flag} Q{i+1} [{cat}] '
                    f'→ {ans} &nbsp; {rt:.2f}s{ptext}</div>',
                    unsafe_allow_html=True,
                )

# ══════════════════════════════════════════════════════════════════════
# RIGHT — Results
# ══════════════════════════════════════════════════════════════════════
with right_col:
    st.subheader("📊 Results")
    res = st.session_state["results"]
    
    if res is None:
        st.info("Complete a session to see your deception analysis here.")

    elif not res["enough_data"]:
        st.warning(
            f"⚠️ **Not enough data to train the ML models yet.**\n\n"
            f"`big_lie_detector_dataset.csv` currently has **{res['total_rows']} rows**. "
            f"Every answer you give is automatically saved to that file. "
            f"Once **{MIN_ROWS_TO_TRAIN} rows** with both honest and deceptive signals "
            f"are collected, both models will train and all 6 charts will appear.\n\n"
            f"**Play more sessions — each game adds {QUESTIONS_PER_SESSION} rows!**"
        )
        st.markdown("---")
        st.markdown("**Session Summary (heuristic scoring)**")
        n_d = res["n_deceptive"]
        n_t = res["n_total"]
        st.metric("Answers Flagged as Deceptive", f"{n_d} / {n_t}")
        st.metric("Deception Rate", f"{res['deception_pct']*100:.1f}%")

    else:
        avg_susp = res["avg_suspicion"]

        if avg_susp > 0.60:
            st.error(
                f"⚠️ **HIGH DECEPTION DETECTED**\n\n"
                f"Neural network suspicion score: **{avg_susp:.3f}**\n\n"
                f"{res['n_deceptive']} / {res['n_total']} answers flagged as deceptive."
            )
        elif avg_susp > 0.45:
            st.warning(
                f"🟡 **MODERATE SUSPICION**\n\n"
                f"Neural network suspicion score: **{avg_susp:.3f}**\n\n"
                f"{res['n_deceptive']} / {res['n_total']} answers flagged."
            )
        else:
            st.success(
                f"✅ **LIKELY HONEST**\n\n"
                f"Neural network suspicion score: **{avg_susp:.3f}**\n\n"
                f"Only {res['n_deceptive']} / {res['n_total']} answers flagged."
            )

        # Suspicion level bar
        bar_color = ("#ff4b6e" if avg_susp > 0.6
                     else "#f0a500" if avg_susp > 0.45
                     else "#00d4aa")
        bar_w = int(avg_susp * 100)
        st.markdown(f"""
         <div style="margin:12px 0 4px 0; font-size:0.8em; color:#aaa;">
            Suspicion level: {bar_w}%
         </div>
         <div class="suspicion-bar-wrap">
             <div style="width:{bar_w}%; height:100%; background:{bar_color};
                        border-radius:6px;"></div>
         </div>
         """, unsafe_allow_html=True)

        # Metric row
        m1, m2, m3 = st.columns(3)
        m1.metric("LR Accuracy", f"{res['lr_acc']*100:.1f}%")
        m2.metric("NN Accuracy", f"{res['nn_acc']*100:.1f}%")
        m3.metric("Dataset Rows", res["total_rows"])

        st.caption(
            f"Dataset: **{res['total_rows']}** total | "
            f"**{res['honest_rows']}** honest | "
            f"**{res['lie_rows']}** flagged deceptive"
        )

        # Confusion matrix
        cm = res["cm"]
        st.markdown("**Neural Network Confusion Matrix**")
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Honest", "Actual Deceptive"],
            columns=["Predicted Honest", "Predicted Deceptive"],
        )
        st.dataframe(cm_df, use_container_width=True)

        # Per-answer suspicion mini bar chart
        if res.get("predictions"):
            preds = res["predictions"]
            fig_p, ax_p = plt.subplots(figsize=(6, 2.5))
            fig_p.patch.set_facecolor("#0f1117")
            ax_p.set_facecolor("#1a1d27")
            colors_p = ["#ff4b6e" if p > 0.5 else "#00d4aa" for p in preds]
            ax_p.bar(range(1, len(preds)+1), preds, color=colors_p)
            ax_p.axhline(0.5, color="#ffffff", linestyle="--", linewidth=1, alpha=0.5)
            ax_p.set_xlim(0.5, len(preds)+0.5)
            ax_p.set_ylim(0, 1)
            ax_p.set_xlabel("Question #", color="#aaaaaa", fontsize=9)
            ax_p.set_ylabel("Suspicion", color="#aaaaaa", fontsize=9)
            ax_p.tick_params(colors="#aaaaaa", labelsize=8)
            for spine in ax_p.spines.values():
                spine.set_edgecolor("#2a2d3a")
            st.markdown("**Per-Answer Suspicion Scores**")
            fig_p.tight_layout()
            st.pyplot(fig_p)

# ══════════════════════════════════════════════════════════════════════
# FULL-WIDTH CHARTS
# ══════════════════════════════════════════════════════════════════════
res = st.session_state["results"]
if res and res.get("enough_data") and res.get("figs"):
    st.divider()
    st.subheader("📈 Behavioural Analytics (cumulative — all sessions)")
    st.caption(
        "Generated from every recorded answer across all sessions. "
        "Models re-train on the full dataset after every game."
    )
    figs = res["figs"]
    col_a, col_b = st.columns(2)
    col_a.pyplot(figs[0])
    col_b.pyplot(figs[1])

    col_c, col_d = st.columns(2)
    col_c.pyplot(figs[2])
    col_d.pyplot(figs[3])

    col_e, col_f = st.columns(2)
    col_e.pyplot(figs[4])
    col_f.pyplot(figs[5])