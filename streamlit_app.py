import streamlit as st
import json
import html

import numpy as np

# OpenAI
import openai
from transformers import GPT2TokenizerFast

# environment variables
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from dotenv import load_dotenv
load_dotenv()

from feedback import feedback_prompt, soap_prompt

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# Patient model: speed matters for spoken replies. Override with OPENAI_MODEL in .env
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
# Feedback/SOAP model: defaults to the same model. Override with FEEDBACK_MODEL in .env
FEEDBACK_MODEL = os.getenv("FEEDBACK_MODEL", MODEL)
MAX_MEMORY_TOKENS = 12000  # case scripts can be up to ~8k tokens

with open('cases.json') as f:
    CASES = json.load(f)

SHORT = {"Medical Foundation 1": "MF1", "Medical Foundation 2": "MF2", "Medical Foundation 3": "MF3",
         "Medical Foundation 4": "MF4", "Integration Foundation": "IF", "Transition to Clerkship": "TTC",
         "Other practice cases": "Other"}
FOUNDATION_ORDER = ["Medical Foundation 1", "Medical Foundation 2", "Medical Foundation 3",
                    "Medical Foundation 4", "Integration Foundation", "Transition to Clerkship",
                    "Other practice cases"]

# McMaster brand colours
MAROON = "#7A003C"
GOLD = "#FDBF57"
GREY = "#5E6A71"


# ------------------------------------------------------------------ helpers
@st.cache_resource
def get_tokenizer():
    return GPT2TokenizerFast.from_pretrained("gpt2")


@st.cache_resource
def get_whisper():
    import whisper
    return whisper.load_model("base")


def n_tokens(text):
    return len(get_tokenizer()(text)['input_ids'])


def case_of(key):
    return CASES[key][0]


def meta(key):
    """Display metadata for a case, with sensible defaults for older cases without metadata."""
    c = case_of(key)
    return {
        "code": c.get("code", ""),
        "foundation": c.get("foundation", "Other practice cases"),
        "title": c.get("title", key.title()),
        "patient": c.get("patient", ""),
        "setting": c.get("setting", ""),
        "door_note": c.get("door_note", ""),
        "has_exam": c.get("has_exam", False),
        "serious_illness": c.get("serious_illness", False),
    }


def label(key):
    m = meta(key)
    parts = [p for p in [m["code"], m["patient"]] if p]
    return f"{' · '.join(parts)} — {m['title']}" if parts else m["title"]


def system_prompt(key):
    c = case_of(key)
    instructions = ("Instructions: You are a patient talking to a medical student. Use the provided context to answer. "
                    "Do not give too much away unless asked. You may use creativity in your answers.\n\n"
                    f"Context:{c['case_info']}")
    images = c.get('images', [])
    if images:
        instructions += ("\nPlease write the image files in parentheses if you would like to use them in your questions. "
                         "If you've already used an image, no need to include it in parentheses.\n\nImages:\n")
        for img, desc in zip(images, c.get('img_descriptions', [])):
            instructions += f"{img}: {desc}\n"
    return instructions


def transcript_text():
    return "\n".join(f"{'Student' if r == 'user' else 'Patient'}: {t}" for r, t in st.session_state.transcript)


def stream_to_page(prompt, model, effort="low"):
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort=effort,
        stream=True,
    )
    out = st.empty()
    text = ""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            text += chunk.choices[0].delta.content
            out.markdown(text)
    return text


# ------------------------------------------------------------------ patient (voice)
class Patient:
    def __init__(self, key):
        import speech_recognition as sr
        self.sr = sr
        self.key = key
        if not st.session_state.memory:
            st.session_state.memory = [{"role": "system", "content": system_prompt(key)}]
        self.r = sr.Recognizer()

    def load_audio(self, file, rate=16000):
        import ffmpeg
        out, _ = (
            ffmpeg.input('pipe:', threads=0)
            .output("-", format="s16le", acodec="pcm_s16le", ac=1, ar=rate)
            .run(cmd="ffmpeg", capture_stdout=True, capture_stderr=True, input=file)
        )
        return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

    def transcribe(self, audio):
        try:
            return get_whisper().transcribe(self.load_audio(audio.get_wav_data()), language='en', fp16=False)['text'].strip()
        except Exception:
            return None

    def respond(self, text):
        mem = st.session_state.memory
        mem.append({"role": "user", "content": text})
        # Trim the oldest turns if needed, but never the system message (the case script).
        while sum(n_tokens(m["content"]) for m in mem) > MAX_MEMORY_TOKENS and len(mem) > 2:
            mem.pop(1)
        reply = client.chat.completions.create(
            model=MODEL,
            messages=mem,
            reasoning_effort="none",  # no reasoning step: fastest replies
        ).choices[0].message.content
        mem.append({"role": "assistant", "content": reply})
        return reply

    def speak(self, text):
        import io
        import gtts
        from pydub import AudioSegment
        from pydub.playback import play
        audio = io.BytesIO()
        gtts.gTTS(text=text, lang='en', tld='ca').write_to_fp(audio)
        audio.seek(0)
        play(AudioSegment.from_file(audio, format="mp3"))

    def run(self):
        with self.sr.Microphone() as source:
            self.r.adjust_for_ambient_noise(source, duration=1)
            source.pause_threshold = 1  # seconds of silence that end a turn
            while st.session_state.stage == "encounter":
                audio = self.r.listen(source)
                text = self.transcribe(audio)
                if not text:
                    continue
                st.session_state.transcript.append(("user", text))
                with st.chat_message("user", avatar="🩺"):
                    st.write(text)
                reply = self.respond(text)
                st.session_state.transcript.append(("assistant", reply))
                with st.chat_message("assistant", avatar="🧑"):
                    st.write(reply)
                self.speak(reply)


# ------------------------------------------------------------------ layout pieces
CSS = f"""
<style>
  .block-container {{ padding-top: 3.2rem; max-width: 1050px; }}
  .mac-banner {{ background: {MAROON}; color: #fff; padding: 1.1rem 1.5rem 1rem; border-bottom: 5px solid {GOLD};
                 border-radius: 6px; margin-bottom: 1.2rem; }}
  .mac-banner .eyebrow {{ font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; color: {GOLD}; font-weight: 600; }}
  .mac-banner h1 {{ color: #fff; font-size: 1.85rem; margin: .15rem 0 .1rem; padding: 0; font-weight: 700; }}
  .mac-banner .sub {{ font-size: .95rem; opacity: .9; }}
  .case-card {{ border: 1px solid #e3d9de; border-left: 6px solid {MAROON}; border-radius: 6px; padding: 1rem 1.2rem; background: #fff; }}
  .case-card .code {{ color: {MAROON}; font-weight: 700; font-size: .85rem; letter-spacing: .04em; }}
  .case-card h3 {{ margin: .1rem 0 .3rem; padding: 0; }}
  .case-card .setting {{ color: {GREY}; font-size: .9rem; margin-bottom: .6rem; }}
  .case-card .door {{ background: #faf6f8; border-radius: 4px; padding: .7rem .9rem; margin: .5rem 0 .7rem; }}
  .badge {{ display: inline-block; font-size: .75rem; font-weight: 600; padding: .15rem .55rem; border-radius: 999px;
            margin-right: .35rem; background: #f3e6ec; color: {MAROON}; }}
  .badge.gold {{ background: #fff3d9; color: #7a5200; }}
  .mac-footer {{ color: {GREY}; font-size: .78rem; margin-top: 2.5rem; border-top: 1px solid #eee; padding-top: .6rem; }}
</style>
"""


def banner():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f"""<div class="mac-banner">
              <div class="eyebrow">McMaster University · Michael G. DeGroote School of Medicine</div>
              <h1>Virtual Standardized Patient</h1>
              <div class="sub">Undergraduate MD Program · Clinical Skills practice</div>
            </div>""",
        unsafe_allow_html=True,
    )


def footer():
    st.markdown(
        f"""<div class="mac-footer">Cases adapted from the McMaster Clinical Skills Case Catalogue for Standardized
        Patients (2026-2027). Feedback draws on the Kalamazoo Essential Elements, the Calgary-Cambridge Guide and the
        Serious Illness Conversation Guide. AI-generated practice only; not an assessment. Model: {html.escape(MODEL)}.
        Built on <a href="https://github.com/tig3r66/osce-gpt">OSCE-GPT</a> by Eddie Guo.</div>""",
        unsafe_allow_html=True,
    )


def case_card(key):
    m = meta(key)
    badges = ['<span class="badge">History</span>']
    if m["has_exam"]:
        badges.append('<span class="badge">Physical exam</span>')
    if m["serious_illness"]:
        badges.append('<span class="badge gold">Serious illness conversation</span>')
    setting = f'{html.escape(m["patient"])} · {html.escape(m["setting"])}' if m["setting"] else html.escape(m["patient"])
    door = html.escape(m["door_note"]) if m["door_note"] else "Take a focused history."
    st.markdown(
        f"""<div class="case-card">
              <div class="code">{html.escape(m['code'])} · {html.escape(m['foundation'])}</div>
              <h3>{html.escape(m['title'])}</h3>
              <div class="setting">{setting}</div>
              <div class="door"><b>Door note</b><br>{door}</div>
              {''.join(badges)}
            </div>""",
        unsafe_allow_html=True,
    )


def task_line(key):
    m = meta(key)
    task = "Take a focused history."
    if m["has_exam"]:
        task = "Take a focused history, then say aloud each exam you perform; the patient will tell you the findings."
    if m["serious_illness"]:
        task += " Later in the encounter you may need to share serious news."
    return task


# ------------------------------------------------------------------ screens
def screen_select():
    st.subheader("Choose a case")
    keys = list(CASES.keys())
    foundations = [f for f in FOUNDATION_ORDER if any(meta(k)["foundation"] == f for k in keys)]

    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        foundation = st.segmented_control(
            "Foundation", ["All"] + foundations, default="All",
            format_func=lambda f: SHORT.get(f, f), help="MF = Medical Foundation, IF = Integration Foundation, "
            "TTC = Transition to Clerkship") or "All"
    with c2:
        query = st.text_input("Search", placeholder="Complaint, patient name or CS number")

    def matches(k):
        m = meta(k)
        if foundation != "All" and m["foundation"] != foundation:
            return False
        if query:
            hay = " ".join([m["code"], m["patient"], m["title"], m["door_note"], m["foundation"]]).lower()
            return all(w in hay for w in query.lower().split())
        return True

    shown = [k for k in keys if matches(k)]
    shown.sort(key=lambda k: (FOUNDATION_ORDER.index(meta(k)["foundation"]), meta(k)["code"] or "zz", k))
    if not shown:
        st.info("No cases match. Try another search or Foundation.")
        return

    key = st.selectbox(f"{len(shown)} case{'s' if len(shown) != 1 else ''}", shown, format_func=label)
    case_card(key)
    st.write("")
    st.caption(f"**Your task:** {task_line(key)} Speak naturally; pause for about a second when you finish speaking. "
               "Use headphones so the patient's voice isn't picked up by the microphone.")
    if st.button("Start encounter", type="primary"):
        st.session_state.case_key = key
        st.session_state.stage = "encounter"
        st.session_state.memory = []
        st.session_state.transcript = []
        st.rerun()


def end_encounter():
    st.session_state.stage = "debrief"


def screen_encounter():
    key = st.session_state.case_key
    m = meta(key)
    top = st.columns([4, 1])
    with top[0]:
        st.markdown(f"**{html.escape(label(key))}**")
        st.caption(m["door_note"] or task_line(key))
    with top[1]:
        st.button("End encounter", type="primary", on_click=end_encounter, use_container_width=True)
    st.info("Listening. You may begin speaking now.", icon="🎙️")
    for role, text in st.session_state.transcript:
        with st.chat_message(role, avatar="🩺" if role == "user" else "🧑"):
            st.write(text)
    Patient(key).run()


def screen_debrief():
    key = st.session_state.case_key
    case = case_of(key)
    st.subheader("Debrief")
    st.markdown(f"**{html.escape(label(key))}**")

    if not st.session_state.transcript:
        st.warning("No conversation was recorded for this encounter.")
    else:
        with st.expander(f"Transcript ({len(st.session_state.transcript)} turns)"):
            for role, text in st.session_state.transcript:
                with st.chat_message(role, avatar="🩺" if role == "user" else "🧑"):
                    st.write(text)

        st.markdown("##### Reflect first")
        st.caption("Before reading feedback, take a minute: what went well, and what would you do differently? (Optional)")
        reflection = st.text_area("Self-reflection", key="reflection", label_visibility="collapsed", height=110)

        tab_fb, tab_soap = st.tabs(["Feedback", "SOAP note"])
        with tab_fb:
            if st.button("Get feedback", type="primary"):
                st.session_state.feedback = stream_to_page(
                    feedback_prompt(case, transcript_text(), reflection), FEEDBACK_MODEL)
            elif st.session_state.get("feedback"):
                st.markdown(st.session_state.feedback)
        with tab_soap:
            if st.button("Write SOAP note"):
                st.session_state.soap = stream_to_page(soap_prompt(case, transcript_text()), FEEDBACK_MODEL)
            elif st.session_state.get("soap"):
                st.markdown(st.session_state.soap)

    st.write("")
    if st.button("Practise another case"):
        for k in ["case_key", "memory", "transcript", "feedback", "soap", "reflection"]:
            st.session_state.pop(k, None)
        st.session_state.stage = "select"
        st.rerun()


def main():
    st.set_page_config(page_title="McMaster Virtual SP", page_icon="🩺", layout="centered")
    for k, v in {"stage": "select", "memory": [], "transcript": []}.items():
        st.session_state.setdefault(k, v)
    banner()
    {"select": screen_select, "encounter": screen_encounter, "debrief": screen_debrief}[st.session_state.stage]()
    footer()


if __name__ == '__main__':
    main()
