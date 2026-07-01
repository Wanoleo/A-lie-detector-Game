# 🕵️ AI Lie Detector — Semester Project

A Streamlit-based lie detection system that uses **behavioural signals** — no self-reporting.

---

## How Deception is Detected (No Self-Reporting)

| Signal | How it works |
|--------|-------------|
| **Response time** | Deceptive answers statistically take longer. Z-score flags outliers. |
| **Trap questions** | 2 questions per session have near-universal true answers (e.g. "Have you ever told a lie?"). Answering `NO` is a strong deception signal. |
| **Category sensitivity** | Response times are benchmarked per category. Unusual slowness in sensitive topics raises suspicion. |
| **Answer distribution** | Patterns across 20 questions are fed to the models as features. |

---

## Project Structure

```
lie_detector/
├── lie_detector_app.py          # Main Streamlit application
├── questions.txt                # 50 questions across 5 categories
├── big_lie_detector_dataset.csv # Pre-built dataset (300 rows, grows each session)
└── README.md
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install streamlit pandas numpy scikit-learn tensorflow matplotlib seaborn

# 2. Run
streamlit run lie_detector_app.py
```

---

## Libraries Used

| Library | Purpose |
|---------|---------|
| `streamlit` | Web UI and session state management |
| `pandas` | CSV data loading, manipulation |
| `numpy` | Numerical operations, z-score computation |
| `scikit-learn` | Logistic Regression, LabelEncoder, StandardScaler, confusion matrix |
| `tensorflow / keras` | Neural Network (3-layer with Dropout) |
| `matplotlib` | Custom dark-themed charts |
| `seaborn` | Boxplots, heatmaps, countplots |

---

## ML Models

### Features (3)
1. `category_enc` — label-encoded question category  
2. `answer_enc` — YES=1, NO=0  
3. `response_time` — seconds taken to answer  

### Label
`was_honest` — derived automatically from:
- Response time z-score (slow = suspicious)
- Trap question violations (wrong answer to near-universal questions)

### Models
- **Logistic Regression** (scikit-learn, `max_iter=500`)
- **Neural Network** (TensorFlow Keras: 32→16→8→1 with Dropout)

Both re-train on the full cumulative CSV after every session.

---

## Visualisations (6 Charts)

1. Response time histogram — Honest vs Deceptive  
2. Boxplot — Response time by category × verdict  
3. Honesty rate per category (horizontal bar)  
4. Avg response time heatmap (category × verdict)  
5. Honest vs Deceptive count per category  
6. Rolling deception rate over all sessions (line chart)

Charts use a dark theme (matplotlib rcParams) and update after every session.

---

## Data Flow

```
User plays → answers YES/NO to 20 questions
         ↓
Response times recorded per question
         ↓
Trap questions checked (2 embedded per session)
         ↓
was_honest labels derived automatically
         ↓
Rows appended to big_lie_detector_dataset.csv
         ↓
Full CSV loaded → models retrained
         ↓
Per-answer suspicion scores predicted
         ↓
Session verdict + 6 charts displayed
```
