import streamlit as st
import json
import html

import hashlib
import io

# OpenAI
import openai

# environment variables
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from dotenv import load_dotenv
load_dotenv()

from feedback import feedback_prompt, soap_prompt



def secret(name, default=None):
    """Read a setting from the environment / .env, or from Streamlit secrets when deployed."""
    if os.getenv(name):
        return os.getenv(name)
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


client = openai.OpenAI(api_key=secret("OPENAI_API_KEY"))
# Patient model: speed matters for spoken replies. Override with OPENAI_MODEL in .env
MODEL = secret("OPENAI_MODEL", "gpt-6-luna")
# Feedback/SOAP model: defaults to the same model. Override with FEEDBACK_MODEL in .env
FEEDBACK_MODEL = secret("FEEDBACK_MODEL", MODEL)
# Speech models (run on OpenAI's servers, so audio works from any browser)
STT_MODEL = secret("STT_MODEL", "gpt-4o-mini-transcribe")
TTS_MODEL = secret("TTS_MODEL", "gpt-4o-mini-tts")
ACCESS_CODE = secret("ACCESS_CODE")  # optional: students must enter this code to use the app
# Google sign-in (MedPortal): used when an [auth] section is set in Streamlit secrets.
ALLOWED_DOMAINS = [d.strip().lower().lstrip("@") for d in str(secret("ALLOWED_EMAIL_DOMAINS", "medportal.ca")).split(",") if d.strip()]
ALLOWED_EMAILS = [e.strip().lower() for e in str(secret("ALLOWED_EMAILS", "")).split(",") if e.strip()]


def google_auth_configured():
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def email_allowed(email):
    email = (email or "").lower()
    return email in ALLOWED_EMAILS or any(email.endswith("@" + d) for d in ALLOWED_DOMAINS)


def sign_in_gate():
    """Return True if the user may use the app; otherwise draw the sign-in screen and return False."""
    if google_auth_configured():
        if not st.user.get("is_logged_in", False):
            st.markdown("Sign in with your **MedPortal** Google account (@medportal.ca) to continue.")
            st.button("Sign in with MedPortal", type="primary", on_click=st.login, args=("google",))
            return False
        if not email_allowed(st.user.get("email")):
            st.error(f"{st.user.get('email')} isn't a MedPortal account. Please sign in with your @medportal.ca account.")
            st.button("Sign out", on_click=st.logout)
            return False
    if ACCESS_CODE and not st.session_state.get("authorised"):
        code = st.text_input("Access code", type="password", help="Ask your clinical skills preceptor for the code.")
        if code:
            if code.strip() == str(ACCESS_CODE).strip():
                st.session_state.authorised = True
                st.rerun()
            st.error("That code isn't right.")
        return False
    return True
MAX_MEMORY_TOKENS = 12000  # case scripts can be up to ~8k tokens

with open('cases.json') as f:
    CASES = json.load(f)

SHORT = {"Medical Foundation 1": "MF1", "Medical Foundation 2": "MF2", "Medical Foundation 3": "MF3",
         "Medical Foundation 4": "MF4", "Integration Foundation": "IF", "Transition to Clerkship": "TTC",
         "Other practice cases": "Other"}
FOUNDATION_ORDER = ["Medical Foundation 1", "Medical Foundation 2", "Medical Foundation 3",
                    "Medical Foundation 4", "Integration Foundation", "Transition to Clerkship",
                    "Other practice cases"]

def voice_for(key):
    """Pick a text-to-speech voice that fits the patient's stated gender."""
    info = case_of(key)["case_info"][:600]
    if "she/her" in info:
        return "coral"
    if "he/him" in info:
        return "ash"
    return "alloy"


# McMaster brand colours
MAROON = "#7A003C"
GOLD = "#FDBF57"
GREY = "#5E6A71"


# ------------------------------------------------------------------ helpers
def n_tokens(text):
    return len(text) // 4  # rough estimate; only used to keep memory under the limit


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


# ------------------------------------------------------------------ patient (browser audio)
def patient_reply(text):
    mem = st.session_state.memory
    if not mem:
        mem.append({"role": "system", "content": system_prompt(st.session_state.case_key)})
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


def transcribe(audio_bytes):
    f = io.BytesIO(audio_bytes)
    f.name = "speech.wav"
    return client.audio.transcriptions.create(model=STT_MODEL, file=f).text.strip()


def speak(text):
    try:
        with client.audio.speech.with_streaming_response.create(
            model=TTS_MODEL, voice=st.session_state.get("voice", "alloy"), input=text,
            instructions="You are a patient talking with a medical student. Speak naturally and conversationally, "
                         "with emotion that fits what you are saying.",
            response_format="mp3",
        ) as r:
            return r.read()
    except Exception:
        return None  # text is still shown if speech fails


def student_turn(text):
    st.session_state.transcript.append(("user", text))
    reply = patient_reply(text)
    st.session_state.transcript.append(("assistant", reply))
    st.session_state.last_audio = speak(reply) if st.session_state.get("voice_on", True) else None


# ------------------------------------------------------------------ layout pieces
CSS = f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
  html, body, .stApp, .stMarkdown, p, li, label, h1, h2, h3, h4, h5, h6, input, textarea, button {{
      font-family: 'Poppins', 'Helvetica Neue', Arial, sans-serif !important; }}
  .block-container {{ padding-top: 2.4rem; max-width: 1050px; }}

  /* Banner: Heritage Maroon band, Heritage Gold accent (McMaster brand, 2024) */
  .mac-banner {{ position: relative; display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
                 background: {MAROON}; color: #fff; padding: 1.35rem 1.75rem 1.35rem 2rem; margin-bottom: 1.6rem;
                 border-radius: 2px; overflow: hidden; }}
  .mac-banner::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px; background: {GOLD}; }}
  .mac-banner::after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
                        border-radius: 50%; border: 28px solid rgba(253,191,87,.10); }}
  .mac-banner .brand {{ position: relative; z-index: 1; }}
  .mac-banner .eyebrow {{ font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: {GOLD}; font-weight: 600; }}
  .mac-banner h1 {{ color: #fff; font-size: 1.75rem; line-height: 1.2; margin: .3rem 0 .2rem; padding: 0; font-weight: 600; letter-spacing: -.01em; }}
  .mac-banner .sub {{ font-size: .9rem; color: rgba(255,255,255,.82); font-weight: 400; }}
  .mac-account {{ position: relative; z-index: 1; display: flex; flex-direction: column; align-items: flex-start;
                  gap: .4rem; text-align: left; padding-left: 1.25rem; border-left: 1px solid rgba(255,255,255,.22); }}
  .mac-account .who {{ font-size: .72rem; color: rgba(255,255,255,.7); line-height: 1.3; }}
  .mac-account .who b {{ display: block; color: #fff; font-weight: 500; font-size: .8rem; }}
  .mac-account a.signout {{ font-size: .76rem; font-weight: 500; color: #fff !important; text-decoration: none !important;
                            border: 1px solid rgba(255,255,255,.45); border-radius: 999px; padding: .2rem .8rem; }}
  .mac-account a.signout:hover {{ background: rgba(255,255,255,.12); border-color: {GOLD}; }}
  @media (max-width: 640px) {{ .mac-banner {{ flex-direction: column; align-items: flex-start; }}
                               .mac-account {{ border-left: 0; padding-left: 0; }} }}

  .case-card {{ border: 1px solid #e6dde2; border-left: 6px solid {MAROON}; border-radius: 2px; padding: 1rem 1.2rem; background: #fff; }}
  .case-card .code {{ color: {MAROON}; font-weight: 600; font-size: .8rem; letter-spacing: .06em; }}
  .case-card h3 {{ margin: .1rem 0 .3rem; padding: 0; font-weight: 600; }}
  .case-card .setting {{ color: {GREY}; font-size: .9rem; margin-bottom: .6rem; }}
  .case-card .door {{ background: #faf6f8; border-radius: 2px; padding: .7rem .9rem; margin: .5rem 0 .7rem; }}
  .badge {{ display: inline-block; font-size: .72rem; font-weight: 600; padding: .15rem .6rem; border-radius: 999px;
            margin-right: .35rem; background: #f3e6ec; color: {MAROON}; }}
  .badge.gold {{ background: #fff3d9; color: #6b4700; }}
  /* Hide the hosting toolbar (Share, star, edit, GitHub/fork icons) */
  [data-testid="stToolbar"], [data-testid="stToolbarActions"], [data-testid="stHeaderActionElements"],
  .stAppDeployButton, #MainMenu, header [data-testid="stDecoration"] {{ display: none !important; visibility: hidden !important; }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  .mac-footer {{ color: {GREY}; font-size: .76rem; margin-top: 2.5rem; border-top: 1px solid #eee; padding-top: .6rem; }}
</style>
"""


def banner(email=None):
    st.markdown(CSS, unsafe_allow_html=True)
    account = ""
    if email:
        account = (f'<div class="mac-account"><div class="who">Signed in as<b>{html.escape(email)}</b></div>'
                   '<a class="signout" href="/auth/logout" target="_top">Sign out</a></div>')
    st.markdown(
        f"""<div class="mac-banner">
              <div class="brand">
                <div class="eyebrow">McMaster University · Michael G. DeGroote School of Medicine</div>
                <h1>Virtual Standardized Patient</h1>
                <div class="sub">Undergraduate MD Program · Clinical Skills practice</div>
              </div>{account}
            </div>""",
        unsafe_allow_html=True,
    )


def footer():
    st.markdown(
        """<div class="mac-footer">Cases adapted from the McMaster Clinical Skills Case Catalogue for Standardized
        Patients (2026-2027). Feedback draws on the Kalamazoo Essential Elements, the Calgary-Cambridge Guide and the
        Serious Illness Conversation Guide. AI-generated practice only; not an assessment.</div>""",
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
    st.caption(f"**Your task:** {task_line(key)} Record each question with the microphone (or type it); "
               "the patient answers aloud. Allow microphone access when your browser asks.")
    if st.button("Start encounter", type="primary"):
        st.session_state.case_key = key
        st.session_state.stage = "encounter"
        st.session_state.memory = []
        st.session_state.transcript = []
        st.session_state.last_digest = None
        st.session_state.voice = voice_for(key)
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

    for role, text in st.session_state.transcript:
        with st.chat_message(role, avatar="🩺" if role == "user" else "🧑"):
            st.write(text)
    if st.session_state.get("last_audio"):
        st.audio(st.session_state.last_audio, format="audio/mp3", autoplay=True)
        st.session_state.last_audio = None  # play once

    st.toggle("Patient speaks aloud", key="voice_on", value=st.session_state.get("voice_on", True))
    n = len(st.session_state.transcript)
    audio = st.audio_input("Press the microphone, speak, then press stop", key=f"mic_{n}")
    typed = st.chat_input("…or type your question")
    if audio is not None:
        data = audio.getvalue()
        digest = hashlib.sha1(data).hexdigest()
        if digest != st.session_state.get("last_digest"):
            st.session_state.last_digest = digest
            with st.spinner("Patient is thinking…"):
                text = transcribe(data)
                if text:
                    student_turn(text)
            st.rerun()
    elif typed:
        with st.spinner("Patient is thinking…"):
            student_turn(typed)
        st.rerun()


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
        for k in ["case_key", "memory", "transcript", "feedback", "soap", "reflection", "last_digest", "last_audio"]:
            st.session_state.pop(k, None)
        st.session_state.stage = "select"
        st.rerun()


def main():
    st.set_page_config(page_title="McMaster Virtual SP", page_icon="🩺", layout="centered")
    for k, v in {"stage": "select", "memory": [], "transcript": []}.items():
        st.session_state.setdefault(k, v)
    signed_in = google_auth_configured() and st.user.get("is_logged_in", False)
    banner(st.user.get("email") if signed_in else None)
    if not sign_in_gate():
        footer()
        return
    {"select": screen_select, "encounter": screen_encounter, "debrief": screen_debrief}[st.session_state.stage]()
    footer()


if __name__ == '__main__':
    main()
