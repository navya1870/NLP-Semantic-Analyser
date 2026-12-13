import joblib
import pandas as pd
import streamlit as st


model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

emotion_labels = {
    0: "sadness",
    1: "anger",
    2: "love",
    3: "surprise",
    4: "fear",
    5: "joy",
}

emotion_emoji = {
    "sadness": "😢",
    "anger": "😡",
    "love": "❤️",
    "surprise": "😲",
    "fear": "😨",
    "joy": "😊",
}

st.set_page_config(page_title="EmotionSense AI", page_icon="〰️", layout="wide")

# The app styles pair with the native dark theme in .streamlit/config.toml.
st.markdown("""
<style>
.stApp {
    --page: #101914;
    --card: #17241d;
    --field: #111c16;
    --ink: #f3f9ee;
    --result-ink: #17281b;
    --muted: #b3c7ba;
    --line: #344c3d;
    --button: #28614a;
    --focus: #c8e99f;
    --accent: #d9efae;
    --hero-start: #245c46;
    --hero-end: #193529;
    --hero-copy: #e0f3df;
    --button-hover: #1f513c;
    --icon-bg: #294737;
    --track: #374f3c;
    --bar: #7caa8c;
    background: var(--page);
    color: var(--ink);
    color-scheme: dark;
}

[data-testid="stHeader"] { background: transparent; }

[data-testid="stMainBlockContainer"] {
    max-width: 1216px;
    padding: 3.2rem 2.75rem 2rem;
}

.brand-mark {
    display: grid;
    place-items: center;
    width: 37px;
    height: 37px;
    border-radius: 10px;
    margin-bottom: .9rem;
    background: var(--accent);
    color: var(--result-ink);
    font-size: 21px;
    line-height: 1;
}

.hero {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 30%;
    align-items: stretch;
    min-height: 235px;
    margin: .15rem 0 .6rem;
    overflow: hidden;
    border-radius: 22px;
    background: linear-gradient(116deg, var(--hero-start), var(--hero-end));
    color: var(--ink);
}
.hero-copy { align-self: center; padding: 1.9rem 2.15rem 2.05rem; }
.hero h1 {
    color: white;
    font: normal clamp(2.65rem, 5.6vw, 5rem)/1 Georgia, serif;
    letter-spacing: -.065em;
    margin: 0 0 .9rem;
    padding: 0;
}
.hero h1 span { color: var(--accent); }
.hero p { color: var(--hero-copy); margin: 0; font-size: .96rem; }
.waveform {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 3.1%;
    background: repeating-linear-gradient(
        90deg, transparent 0 31px, #ffffff19 31px 32px
    );
    border-left: 1px solid #ffffff35;
}
.waveform span {
    width: 2.2%;
    height: var(--height);
    border-radius: 20px;
    background: var(--accent);
}

.st-key-compose, .st-key-readout {
    padding: 1.3rem 1.45rem 1.4rem;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 19px;
    box-shadow: 0 3px 0 #00000025;
}
.st-key-compose { min-height: 270px; }

.panel-title, .stApp h2.panel-title {
    margin: 0;
    padding: 0;
    color: var(--ink);
    font-size: 1.15rem;
    font-weight: 720;
    letter-spacing: -.025em;
}
.st-key-compose [data-testid="stTextArea"] [data-baseweb="textarea"] {
    background: var(--field);
    border: 1px solid var(--line);
    border-radius: 12px;
}
.st-key-compose [data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {
    outline: 2px solid var(--focus);
    outline-offset: 1px;
}
.st-key-compose textarea {
    background: var(--field);
    color: var(--ink);
    font-size: .97rem;
    line-height: 1.55;
}
.st-key-compose textarea::placeholder { color: var(--muted); opacity: 1; }
.st-key-compose [data-testid="stButton"] button {
    width: 100%;
    min-height: 47px;
    border: 1px solid transparent;
    border-radius: 11px;
    background: var(--button);
    color: white;
    font-weight: 700;
}
.st-key-compose [data-testid="stButton"] button:hover { background: var(--button-hover); color: white; }
.st-key-compose [data-testid="stButton"] button:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 3px;
}

.empty-result {
    min-height: 197px;
    border: 1px dashed var(--line);
    border-radius: 12px;
    display: grid;
    align-content: center;
    justify-items: center;
    text-align: center;
    padding: 1rem;
    color: var(--muted);
}
.empty-result p { margin: 0; font-size: .9rem; }
.empty-result .empty-icon {
    display: grid;
    place-items: center;
    width: 39px;
    height: 39px;
    margin-bottom: .6rem;
    border-radius: 50%;
    background: var(--icon-bg);
    color: var(--focus);
    font-size: 1.3rem;
}
.prediction {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: .65rem 1rem;
    background: var(--accent);
    padding: .7rem .95rem;
    border-radius: 11px;
    color: var(--result-ink);
}
.prediction-label, .score-caption {
    display: block;
    color: var(--result-ink);
    font-size: .73rem;
}
.prediction-name, .score-value {
    display: block;
    font: normal 1.75rem/1.12 Georgia, serif;
    letter-spacing: -.035em;
}
.score { text-align: right; }
.distribution-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: .3rem .8rem;
    margin-bottom: .45rem;
    color: var(--ink);
    font-size: .85rem;
}
.distribution-head span { color: var(--muted); font-size: .73rem; }

.probability-row {
    display: grid;
    grid-template-columns: 65px minmax(0, 1fr) 55px;
    align-items: center;
    gap: .6rem;
    min-height: 23px;
    color: var(--ink);
    font-size: .78rem;
}
.probability-track {
    display: block;
    height: 6px;
    overflow: hidden;
    border-radius: 99px;
    background: var(--track);
}
.probability-fill {
    display: block;
    height: 100%;
    width: var(--probability);
    border-radius: inherit;
    background: var(--bar);
}
.probability-row:first-child .probability-fill { background: var(--focus); }
.probability-value { text-align: right; font-variant-numeric: tabular-nums; }
.st-key-readout [data-testid="stExpander"] details,
.st-key-readout [data-testid="stExpander"] summary {
    border-color: var(--line);
    background: var(--card);
    color: var(--ink);
}
.app-footer {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: .4rem 1rem;
    padding-top: .9rem;
    margin-top: .55rem;
    border-top: 1px solid var(--line);
    color: var(--muted);
    font-size: .76rem;
}

@media (max-width: 720px) {
    [data-testid="stMainBlockContainer"] { padding: 3.1rem 1rem 1.5rem; }
    .hero { grid-template-columns: minmax(0, 1fr) 25%; min-height: 195px; }
    .hero-copy { padding: 1.35rem 1rem; }
    .hero h1 { font-size: clamp(2rem, 7.2vw, 3rem); letter-spacing: -.055em; }
    .hero p { font-size: .86rem; }
    .st-key-compose, .st-key-readout { padding: 1rem; }
    [data-testid="stHorizontalBlock"]:has(.st-key-compose) { flex-direction: column; }
    [data-testid="stHorizontalBlock"]:has(.st-key-compose) > [data-testid="stColumn"] {
        width: 100%;
        flex: 1 1 auto;
    }
}
</style>
""", unsafe_allow_html=True)

wave_heights = (8, 14, 25, 42, 24, 31, 56, 75, 52, 35, 49, 67, 39, 24, 13)
wave_bars = "".join(
    f'<span style="--height: {height}%"></span>' for height in wave_heights
)
st.markdown(f"""
<div class="hero">
    <div class="hero-copy">
        <span class="brand-mark" aria-hidden="true">∿</span>
        <h1>EmotionSense <span>AI</span></h1>
        <p>Enter a sentence to see which emotion your text expresses.</p>
    </div>
    <div class="waveform" aria-hidden="true">{wave_bars}</div>
</div>
""", unsafe_allow_html=True)

input_column, result_column = st.columns([1, 1], gap="medium")

with input_column, st.container(key="compose"):
    st.markdown('<h2 class="panel-title">Your text</h2>', unsafe_allow_html=True)
    user_text = st.text_area(
        "Your text",
        placeholder="Type or paste a sentence here…",
        height=145,
        label_visibility="collapsed",
    )
    analyze = st.button("Analyze emotion  →")
    if analyze and not user_text.strip():
        st.warning("Please enter some text first.")

with result_column, st.container(key="readout"):
    st.markdown('<h2 class="panel-title">Emotion analysis</h2>', unsafe_allow_html=True)
    if analyze and user_text.strip():
        # Same input, vectorizer, model, and class mapping as the original app.
        text_vector = vectorizer.transform([user_text])
        prediction = model.predict(text_vector)[0]
        emotion = emotion_labels[int(prediction)]
        emoji = emotion_emoji.get(emotion, "💬")

        confidence_html = ""
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(text_vector)[0]
            probability_df = pd.DataFrame({
                "Emotion": [emotion_labels[int(label)] for label in model.classes_],
                "Probability": probabilities * 100,
            }).sort_values(by="Probability", ascending=False)
            confidence = max(probabilities) * 100
            confidence_html = (
                '<div class="score"><span class="score-caption">Model confidence</span>'
                f'<strong class="score-value">{confidence:.2f}%</strong></div>'
            )

        st.markdown(f"""
        <div class="prediction">
            <div>
                <span class="prediction-label">Predicted emotion</span>
                <strong class="prediction-name">{emoji} {emotion.capitalize()}</strong>
            </div>
            {confidence_html}
        </div>
        """, unsafe_allow_html=True)

        if hasattr(model, "predict_proba"):
            rows = []
            for label, percent in probability_df.itertuples(index=False, name=None):
                rows.append(
                    '<div class="probability-row">'
                    f'<span>{label.capitalize()}</span>'
                    '<span class="probability-track" aria-hidden="true">'
                    f'<span class="probability-fill" style="--probability: {percent:.6f}%"></span>'
                    '</span>'
                    f'<span class="probability-value">{percent:.2f}%</span>'
                    '</div>'
                )
            st.markdown(
                '<div class="distribution-head"><strong>Emotion probabilities</strong>'
                f'<span>{len(probabilities)} classes</span></div>'
                f'<div>{"".join(rows)}</div>',
                unsafe_allow_html=True,
            )

            with st.expander("Detailed analysis"):
                display_df = probability_df.copy()
                display_df["Probability"] = (
                    display_df["Probability"].round(2).astype(str) + "%"
                )
                st.dataframe(display_df, hide_index=True)

    else:
        st.markdown("""
        <div class="empty-result">
            <span class="empty-icon" aria-hidden="true">∿</span>
            <p>Analyze a sentence to see its emotion<br>and probability breakdown here.</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<footer class="app-footer">
    <span>EmotionSense AI · Navya Jain</span>
    <span>Bag of Words · Logistic Regression</span>
</footer>
""", unsafe_allow_html=True)
