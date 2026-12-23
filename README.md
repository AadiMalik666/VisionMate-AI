# VisionMate AI

An assistant for visually impaired people. A camera sees the surroundings, AI models
understand them, and the computer describes them aloud.

**Camera → Understand → Describe → Speak**

> This is a university prototype, not a safety device. It can miss objects, judge distance
> wrongly and describe things incorrectly. It does not replace a white cane, a guide dog or
> mobility training.

## Start

Everything is already installed in this folder.

| Double-click | What it is |
|---|---|
| `Start Dashboard.bat` | Dashboard in the browser, best for showing the project. Choose the laptop camera or the phone camera |
| `Start Voice Assistant.bat` | Mode without looking at the screen: say "Vision Mate, what is in front of me?" |
| `Start Phone App.bat` | Phone only, without a picture on the laptop |

The first start takes about 30 seconds. After that everything works without internet.

On another computer: install [uv](https://docs.astral.sh/uv/), copy this folder without
`.venv` and `models\huggingface`, and run `setup.bat` (about 4 GB of downloads).

## Use it on an iPhone or Android phone

The phone opens a web page from your laptop, so there is nothing to install on it. The laptop
does the AI work and must stay on.

1. Connect phone and laptop to the same Wi-Fi. Without Wi-Fi, connect the laptop to the phone's hotspot.
2. Double-click `Start Dashboard.bat` and choose **Phone camera** at the top. If Windows asks about network access for Python, choose **Allow**.
3. Scan the code shown there with the phone's camera.
4. The first time, the phone warns that the connection is not private, because the page comes from
   your laptop. Android: **Advanced > Proceed**. iPhone: **Show Details > visit this website**.
5. Tap **Start** and allow the camera. Allow the microphone at the first question.

The phone's picture, the boxes and the answers then also appear on the laptop. Choose **Laptop camera**
to change back; the phone says that it is paused. One phone can be connected at a time.
`Start Phone App.bat` is the version without the dashboard.

| Problem | Solution |
|---|---|
| The page does not open | Same Wi-Fi? Some university and guest networks block connections between devices; use the phone's hotspot. |
| It still does not open | Windows Security > Firewall & network protection > Allow an app through firewall: allow Python 3.12 for the network you use (Private or Public). |
| The iPhone refuses the page or the camera | Follow "Only if the iPhone refuses" on the page that `Start Phone App.bat` opens. Close it again before you use the dashboard. |
| No sound on the iPhone | Turn up the volume and turn off silent mode. |
| Two voices at once | More > "Speak through VoiceOver or TalkBack". |

The page needs a secret code (it is inside the QR code), so other people in the same network
cannot use it. Do not run `Start Phone App.bat` together with the dashboard: the
dashboard then says that the phone app is already running.

## What it can do

| Feature | Example answer | How |
|---|---|---|
| Objects and people | "There is a person on your left." | YOLO11n (COCO) |
| Doors and stairs | "There is a door on your right." | YOLOv8m (Open Images) |
| Scene description | "It looks like a woman in a kitchen." | BLIP |
| Position | left, in front, right | our code |
| Closeness | "Careful, a chair appears close ahead." | object size + MiDaS depth |
| Reading text | "The text says: Room 204." | EasyOCR |
| Banknotes | "This appears to be a 500 Pakistani rupee note." | MobileNetV2 + our own classifier |
| Questions | "How many people are there?" | our question parser, or BLIP VQA |
| Listening | | Whisper |
| Speaking | | pyttsx3 (offline) |

**Voice assistant keys:** Space ask · D describe · R read text · M money · S stop speaking ·
A announcements on/off · H help · Q quit. Click the camera window first, then press the key.

**Questions to try:** What is in front of me? · What is on my left? · Where is the door? ·
Is there a chair? · How far is the table? · How many people are there? · Read the text ·
How much money is this? · Describe the scene · What color is the bottle?

## Files

```
app.py                    dashboard (Streamlit)
assistant.py              keyboard and voice mode
phone.py                  starts the phone version
visionmate/
  camera.py               webcam, always the newest frame
  detector.py             two YOLO models and joining their results
  spatial.py              left/center/right, distance, MiDaS depth
  captioner.py            BLIP captions and visual questions
  ocr.py                  text reading
  currency.py             banknotes
  scene.py                scene understanding engine: predictions -> sentences
  questions.py            understanding questions
  engine.py               joins everything; live loop; decides when to speak
  speech.py, voice_process.py   text-to-speech
  listener.py             speech-to-text
  history.py              text history (SQLite); no pictures are saved
  phone/                  phone version: page.html, server.py, feed.py (picture for the
                          dashboard), connect.py (start, QR code), certificates.py
scripts/                  download models, train banknotes, evaluate
tests/                    automatic tests of the reasoning code
docs/                     project report; Word files: preparation guide, user test, form
outputs/evaluation.md     measured results (also in the dashboard)
```

## For developers

```powershell
.venv\Scripts\python.exe -m pytest                             # tests
.venv\Scripts\python.exe scripts\train_currency.py             # train the banknote classifier
.venv\Scripts\python.exe scripts\evaluate_banknote_photos.py   # test it on real photos
.venv\Scripts\python.exe scripts\evaluate_doors.py             # test doors and stairs
.venv\Scripts\python.exe scripts\evaluate.py                   # measure everything, about 5 minutes
```

**Better recognition of your own banknotes:** put 20 or more photos per note in folders such
as `data\my_notes\PKR_500` and `data\my_notes\PKR_1000`, then run the training script.
This is recommended for Pakistani notes, which could not be tested with real photos.

## Problems

| Problem | Solution |
|---|---|
| Camera does not open | Close Zoom, Teams or the Camera app. Check Windows Settings > Privacy & security > Camera |
| Wrong camera | Change "Camera number" in the sidebar |
| Voice question is not heard | Check the microphone in Windows Settings > System > Sound |
| It talks too much | Turn off "Announce changes automatically", or press A |
| It reports things that are not there | Raise "Minimum detection confidence" |

## Sources and licences

YOLO: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) ·
[BLIP](https://github.com/salesforce/BLIP) · [MiDaS](https://github.com/isl-org/MiDaS) ·
[EasyOCR](https://github.com/JaidedAI/EasyOCR) ·
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) ·
[BankNote-Net](https://github.com/microsoft/banknote-net) (CDLA-Permissive-2.0) ·
[Indian Currency Dataset](https://data.mendeley.com/datasets/48ympv8jjf/2) (CC BY 4.0) ·
[COCO](https://cocodataset.org)

The AGPL licence of Ultralytics is fine for coursework. A closed commercial product would
need a different licence from them.

## Team

Built by Abdul Ahad Razaq as an Artificial Intelligence lab project at Bahria University, Islamabad.
