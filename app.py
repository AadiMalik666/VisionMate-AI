"""VisionMate AI dashboard. Start with:  streamlit run app.py"""
from __future__ import annotations

import html

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from visionmate.config import OUTPUT_DIR, Settings
from visionmate.currency import CURRENCY_NAMES
from visionmate.engine import LiveSession, VisionMate
from visionmate.phone.connect import PhoneServer, new_service, qr_png
from visionmate.phone.feed import PhoneFeed
from visionmate.spatial import colourise
from visionmate.speech import Speaker, synthesise

st.set_page_config(page_title="VisionMate AI", page_icon="👁️", layout="wide")
st.html("""<style>
.stButton button {min-height: 3.6rem; font-size: 1.15rem; font-weight: 600;}
.vm-answer {font-size: 1.6rem; line-height: 1.45; padding: 1rem 1.25rem; border-radius: .6rem;
            border: 2px solid currentColor;}
</style>""")
LAPTOP, PHONE, PHOTO, BROWSER = "Laptop camera", "Phone camera", "Photo file", "Browser camera"


# ---- shared, created once ------------------------------------------------
@st.cache_resource(show_spinner="Starting VisionMate ...")
def get_mate() -> VisionMate:
    mate = VisionMate(Settings())
    _ = mate.vocabulary  # loads YOLO now, so the first answer is quick
    mate.preload("depth", "captioner", "recognizer", "ocr", "currency", "vqa")
    return mate


@st.cache_resource
def get_speaker() -> Speaker:
    return Speaker()


@st.cache_resource
def live_holder() -> dict:
    """One camera is used at a time, for all browser tabs."""
    return {"session": None, "server": None, "service": None, "feed": PhoneFeed()}


mate, speaker, holder = get_mate(), get_speaker(), live_holder()
feed: PhoneFeed = holder["feed"]
state = st.session_state
state.setdefault("answer", "")
state.setdefault("question", "")


def stop_live() -> None:
    if holder["session"]:
        holder["session"].close()
        holder["session"] = None


def start_phone() -> PhoneServer:
    """The page for the phone runs inside the dashboard and shares its AI models."""
    server = holder["server"]
    if server and not server.usable:  # for example after changing to another Wi-Fi
        server.close()
        server = holder["server"] = None
    if server is None:
        holder["service"] = holder["service"] or new_service(mate, feed)
        server = PhoneServer(holder["service"])
        server.start()
        holder["server"] = server
    return server


def respond(text: str, question: str = "") -> None:
    state.answer, state.question = text, question
    state.pop("audio", None)
    if not text:
        speaker.stop()
    elif in_browser:
        state.audio = synthesise(text, speaker.rate)
    else:
        speaker.say(text, interrupt=True)


# ---- sidebar --------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    in_browser = st.radio(
        "Sound and microphone", ["This computer", "This browser"],
        help="Choose 'This browser' when you open the page from another device.",
    ) == "This browser"
    announce = st.toggle("Announce changes automatically", True,
                         help="Speaks when objects appear, move or come close. For the laptop camera; "
                              "the phone has its own Announce button.")
    speaker.rate = st.slider("Speaking speed (words per minute)", 100, 300, speaker.rate, 5)
    mate.settings.confidence = st.slider("Minimum detection confidence", 0.1, 0.9,
                                         mate.settings.confidence, 0.05)
    mate.settings.use_openimages = st.toggle("Detect doors and stairs", True,
                                             help="Runs a second YOLO model.")
    chosen = st.multiselect("Banknotes I use", list(CURRENCY_NAMES), ["PKR", "INR"],
                            format_func=CURRENCY_NAMES.get)
    mate.settings.currencies = tuple(chosen or ["PKR", "INR"])
    show_depth = st.toggle("Show depth map", False)
    camera_index = st.number_input("Laptop camera number", 0, 5, 0)
    st.caption("Assistive prototype. It can miss objects and misjudge distance. It does not "
               "replace a white cane, a guide dog or mobility training.")

st.title("VisionMate AI")
st.caption("Camera → Understand → Describe → Speak")
assistant_tab, history_tab, evaluation_tab = st.tabs(["Assistant", "History", "Evaluation"])


def table(detections) -> None:
    if not detections:
        st.info("No objects recognised.")
        return
    st.dataframe(pd.DataFrame([{
        "Object": d.label, "Confidence": f"{d.confidence:.0%}", "Position": d.position,
        "Closeness": d.proximity,
        "Approx. distance": f"{d.distance_m:g} m" if d.distance_m else "unknown",
    } for d in detections]), hide_index=True, width="stretch")


def show(result) -> None:
    left, right = st.columns([3, 2])
    left.image(cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB), width="stretch",
               caption="Red = close, orange = near, green = far")
    if show_depth and result.depth is not None:
        left.image(cv2.cvtColor(colourise(result.depth), cv2.COLOR_BGR2RGB), width="stretch",
                   caption="MiDaS relative depth: bright = near, dark = far")
    with right:
        st.subheader("Detected objects")
        table(result.detections)


@st.fragment(run_every=0.5)
def live_view() -> None:
    live = holder["session"]
    if live is None:
        return
    if live.error or not live.running:
        st.error(live.error or "The camera stopped.")
        return
    if live.latest is None:
        st.info("Starting the camera ...")
        return
    show(live.latest)
    st.caption(f"{live.fps:.1f} pictures analysed per second")
    if live.last_spoken:
        st.markdown(f"**Last announcement:** {live.last_spoken}")
    if speaker.last_error:
        st.warning(f"Speech problem: {speaker.last_error}")


@st.fragment(run_every=0.5)
def phone_view(server: PhoneServer, was_connected: bool) -> None:
    if feed.running != was_connected:
        st.rerun()  # the buttons above change too
    if not feed.running:
        code, steps = st.columns([1, 2])
        code.image(qr_png(server.link), width="stretch", caption="Scan with the phone's camera")
        steps.subheader("Connect your phone")
        steps.markdown(
            "1. Connect phone and laptop to the same Wi-Fi, or the laptop to the phone's hotspot.\n"
            f"2. Scan the code, or open **{server.url}** and enter **{server.code}**.\n"
            "3. The phone warns the first time, because the page comes from your laptop. "
            "Android: **Advanced > Proceed**. iPhone: **Show Details > visit this website**.\n"
            "4. Tap **Start** and allow the camera. The picture then appears here.")
        steps.caption("Was the phone connected before? Open its VisionMate page again, or reload it.")
        return
    if feed.latest is None:
        st.info("The phone is connected. Waiting for the first picture ...")
        return
    if feed.age > 4:
        st.warning(f"This picture is {feed.age:.0f} seconds old. The phone is answering a question, "
                   "or its screen is off.")
    show(feed.latest)
    st.caption(f"Phone camera, {feed.fps:.1f} pictures analysed per second. "
               "The phone speaks its own announcements.")
    if feed.last_spoken:
        st.markdown(f"**Last announcement:** {feed.last_spoken}")
    if feed.last_answer:
        question, answer = feed.last_answer
        st.markdown(f"**Last answer on the phone:** {f'{question} ' if question else ''}{answer}")


def newest_frame() -> np.ndarray | None:
    if source == PHONE:
        return feed.wait_for_frame()
    if source == LAPTOP:
        return holder["session"].camera.wait_for_frame()
    return state.get("frame")


# ---- assistant ------------------------------------------------------------
with assistant_tab:
    source = st.radio("Camera", [LAPTOP, PHONE, PHOTO, BROWSER], horizontal=True)
    phone_server = None
    feed.active = source == PHONE
    if source != LAPTOP:
        stop_live()
    if source == LAPTOP:
        if holder["session"] is None:
            if st.button("Start camera", type="primary", width="stretch"):
                try:
                    holder["session"] = LiveSession(mate, speaker, int(camera_index), announce)
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))
        elif st.button("Stop camera", width="stretch"):
            stop_live()
            st.rerun()
        if holder["session"]:
            holder["session"].announce = announce and not in_browser
    elif source == PHONE:
        try:
            phone_server = start_phone()
        except (RuntimeError, OSError) as exc:
            st.error(str(exc))
            st.button("Try again", type="primary")
    else:
        picture = (st.file_uploader("Choose a photo", ["jpg", "jpeg", "png", "webp", "bmp"])
                   if source == PHOTO else st.camera_input("Take a picture"))
        state.frame = None
        if picture is not None:
            state.frame = cv2.imdecode(np.frombuffer(picture.getvalue(), np.uint8),
                                       cv2.IMREAD_COLOR)
            if state.frame is None:
                st.error("This file could not be opened as a picture.")

    live = feed if source == PHONE else holder["session"]
    connected = phone_server is not None and feed.running
    ready = (connected if source == PHONE else
             live is not None and live.running if source == LAPTOP else
             state.get("frame") is not None)

    def run(action, question: str = "") -> None:
        """Do one task on the newest frame while live announcements stay quiet."""
        if live:
            live.pause()
        try:
            frame = newest_frame()
            with st.spinner("Looking ... (the first use of a feature takes longer)"):
                respond(action(frame), question)
        except Exception as exc:
            respond(f"Sorry, that did not work. {exc}", question)
        finally:
            if live:
                live.resume()

    a, b, c, d = st.columns(4)
    if a.button("Describe scene", disabled=not ready, width="stretch", type="primary"):
        run(lambda f: mate.describe_scene(f).description)
    if b.button("Read text", disabled=not ready, width="stretch"):
        run(mate.read_text)
    if c.button("Which note?", disabled=not ready, width="stretch"):
        run(mate.identify_currency)
    if d.button("Stop speaking", width="stretch"):
        respond("")

    answer_area = st.container()  # filled at the end, shown right under the buttons
    st.subheader("Ask AI")
    if in_browser:
        recording = st.audio_input("Record your question", disabled=not ready)
        if recording is not None and state.get("last_recording") != recording.file_id:
            state.last_recording = recording.file_id
            heard = mate.transcribe(recording.getvalue())
            if heard:
                run(lambda f: mate.ask(f, heard), heard)
            else:
                respond("I did not hear a question. Please try again.")
    elif st.button("Ask by voice", disabled=not ready, width="stretch"):
        from visionmate.listener import record_phrase

        if live:
            live.pause()
        try:
            mate._get("recognizer")
            speaker.say("Listening.", interrupt=True)
            speaker.wait(5)
            with st.spinner("Listening ... speak now"):
                audio = record_phrase()
            heard = mate.transcribe(audio) if audio is not None else ""
        except Exception as exc:
            heard = ""
            st.error(f"Microphone problem: {exc}")
        finally:
            if live:
                live.resume()
        if heard:
            run(lambda f: mate.ask(f, heard), heard)
        else:
            respond("I did not hear a question. Please try again.")

    with st.form("ask", clear_on_submit=True, border=False):
        typed = st.text_input("Or type a question", placeholder="What is in front of me?")
        if st.form_submit_button("Ask", disabled=not ready) and typed.strip():
            run(lambda f: mate.ask(f, typed), typed)

    if state.answer:
        with answer_area:
            if state.question:
                st.markdown(f"**You asked:** {state.question}")
            st.html(f'<div class="vm-answer" role="status" aria-live="polite">'
                    f'{html.escape(state.answer)}</div>')
            if state.get("audio"):
                st.audio(state.audio, format="audio/wav", autoplay=True)

    if phone_server:
        phone_view(phone_server, connected)
    elif holder["session"]:
        live_view()
    elif source in (PHOTO, BROWSER) and state.get("frame") is not None:
        show(mate.analyse(state.frame))

# ---- history --------------------------------------------------------------
with history_tab:
    st.caption("Only text is saved, on this computer. No pictures or recordings are kept.")
    rows = mate.history.recent()
    if rows:
        frame_rows = pd.DataFrame(rows)
        st.dataframe(frame_rows, hide_index=True, width="stretch")
        st.download_button("Download as CSV", frame_rows.to_csv(index=False), "history.csv")
        if st.button("Delete history"):
            mate.history.clear()
            st.rerun()
    else:
        st.info("Nothing yet. Descriptions and answers will appear here.")

# ---- evaluation -----------------------------------------------------------
with evaluation_tab:
    report = OUTPUT_DIR / "evaluation.md"
    if report.exists():
        st.markdown(report.read_text(encoding="utf-8"))
    else:
        st.info("Run `python scripts/evaluate.py` to measure the system.")
