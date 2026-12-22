# VisionMate AI: A Talking Camera Assistant for Blind People

Semester project report, Artificial Intelligence Lab, December 2026
Bahria University, Department of Computer Science

| Submitted by | Enrollment No. |
|---|---|
| Abdul Ahad Razaq | 01-134242-154 |
| Abdul Wali | 01-134242-007 |
| Muhammad Zia Ullah | 01-134242-155 |
| Muhammad Sadiq Aslam | 01-134242-091 |

Submitted to: Abdul Rahman

**Domain:** Artificial Intelligence, Computer Vision, Deep Learning, Speech Processing

## 1. Introduction

Visually impaired people face daily difficulties in identifying objects, obstacles, people and
text, especially in unfamiliar places. VisionMate AI uses a camera and several AI models to
understand the surroundings and describes them aloud.

## 2. Problem statement

A white cane gives reliable physical feedback but cannot name an object, read a sign,
recognise a banknote or describe a room. Many people depend on others for this information.

## 3. Proposed solution

The system turns visual information into short spoken sentences. Several models each answer one
question, and our scene understanding engine joins the answers:

| Question | Model |
|---|---|
| Which objects are there, and where? | YOLO11n, trained on COCO (80 classes) |
| Are there doors or stairs? | YOLOv8m, trained on Open Images V7 |
| What is happening? | BLIP image captioning |
| What is near? | MiDaS v2.1 small, together with the size of known objects |
| What is written there? | EasyOCR |
| Which banknote is this? | MobileNetV2 (BankNote-Net) with a classifier we trained |
| What did the user ask? | Whisper (base.en) |
| Any other question about the picture | BLIP visual question answering |

## 4. Architecture

```
 Camera ──► newest frame ──┬─► YOLO x2 ──► objects + boxes ─┐
                           ├─► MiDaS ────► relative depth ──┼─► Spatial analysis
                           ├─► BLIP ─────► caption ─────────┤        │
                           ├─► EasyOCR ──► text             │        ▼
                           └─► CNN ──────► banknote         └─► Scene understanding engine
                                                                     │
 Microphone ──► Whisper ──► question parser ─────────────────────────┤
                                                                     ▼
                                      Speakers ◄── pyttsx3 ◄── one clear sentence
```

The live loop runs only YOLO and MiDaS, because they are fast. The slower models run when the
user asks for them.

**Three ways to use it.** The dashboard (`app.py`), an eyes-free mode with keys and voice
(`assistant.py`), and a phone version (`phone.py`). The dashboard can use the
laptop camera or show the picture of a connected phone. In the phone version an iPhone or Android
phone opens a web page from the laptop over Wi-Fi. The phone is camera, microphone and speaker;
the laptop runs the models. The connection is encrypted and needs an access code.

## 5. Our own work

The large vision models are pretrained. These parts are ours:

**Scene understanding engine** (`scene.py`). Groups equal objects in the same direction, orders
them by closeness and importance (stairs, then people and vehicles, then doors and furniture),
puts a warning first and builds a grammatical sentence.

**Spatial analysis** (`spatial.py`). The picture is split into thirds for left, center and
right. For objects with a typical real height *H* that are fully visible, the distance is

> distance = H × f / h, with f = (picture width / 2) / tan(field of view / 2)

where *h* is the height in pixels. MiDaS depth is used when the size is unknown and to reject
distances that contradict it. If something fills the path that YOLO cannot name, the user hears
"an obstacle appears close ahead".

**Joining two detectors** (`detector.py`). COCO has no doors or stairs, so a second YOLO model
adds them. Duplicates are removed by Intersection over Union.

**Deciding when to speak** (`engine.py`). A scene must be seen in two pictures in a row, routine
sentences wait for changes, and warnings are spoken at once. Otherwise the system would never
stop talking.

**Banknote classifier** (`train_currency.py`). A neural network (256 inputs, 256 hidden
neurons, dropout 0.5). It was trained on 80% of 24,826 published banknote embeddings, 350 real
photos and 1,000 photos without banknotes. The other 20% of the embeddings were used for testing.

**Question parser** (`questions.py`). Questions about position, number, distance, text and
money are answered from detections, which can be checked. Only other questions go to BLIP.

## 6. Results

Measured on an Intel Core i7-8650U laptop with 16 GB memory and Intel UHD 620 graphics. The full
table is in `outputs/evaluation.md`.

| What | Test | Result |
|---|---|---|
| Object detection | 300 COCO val2017 photos | mAP@50 0.604, precision 0.63, recall 0.57 |
| Doors | 80 Open Images photos | 54% found, 2 false alarms in 300 other photos |
| Stairs | 33 Open Images photos | 58% found, 0 false alarms in 300 other photos |
| Text reading | 12 generated signs | character error rate 0% clean, 8.1% degraded |
| Voice commands | 10 synthetic recordings | 10 of 10 understood |
| Indian banknotes | 175 real photos | 86% correct, 11% no answer, 2% wrong |
| Pakistani banknotes | 227 published embeddings | 98.7%; not tested with real photos |
| Not a banknote | 300 photos | 0 false alarms |
| Live loop | webcam | about 3 pictures per second |
| Caption | median | about 3.4 seconds |
| Phone version | emulated phone on the laptop | about 2 pictures per second; not measured on a real phone |
| Text reading | median, COCO photos | about 10 seconds; 5 seconds on a clear sign |

### What the measurements changed

1. The first banknote classifier answered correctly on only 77 of 175 real photos (44%).
   Adding 350 separate real photos to the training raised this to 160 (91%).
2. That version claimed to see a banknote in 197 of 300 pictures that had none. A "no banknote"
   class reduced this to 0, while correct answers fell slightly to 151 (86%). For a blind user
   "I could not recognise a banknote" is much better than a confident wrong answer.
3. The small Open Images model found only 25 of 113 doors and stairs. The medium model with a
   lower threshold finds 62.
4. Running both YOLO models on the Intel graphics chip through OpenVINO made them about three
   times faster than PyTorch on the processor (251 instead of 766 milliseconds per picture).

## 7. Limitations and safety

- It is an assistive prototype. It does not replace a white cane, guide dog or mobility training,
  and does not guarantee safe walking.
- About 4 in 10 objects, and nearly half of the doors and stairs, are missed. The system
  therefore says "I cannot see a door", never "there is no door", and never "the path is clear".
- Distance from one camera is a rough estimate. It is wrong for partly hidden objects or objects
  of unusual size, and was not measured systematically.
- BLIP sometimes describes a scene wrongly, for example a man as a woman.
- A warning needs two pictures in a row, so it starts roughly one second after an obstacle
  appears (calculated from the loop time, not measured).
- Test signs and voices were computer-generated, so real use will be harder.
- No visually impaired people have tested the system yet. A detailed test plan and
  a form are prepared (`docs/VisionMate_User_Test_Detailed.docx`).

**Privacy:** all models run on the laptop, so pictures, recordings and questions never leave it.
The phone version sends them only from the phone to the laptop, encrypted, over the local network.
Pictures and recordings are not saved, only the spoken text, which the user can delete.

## 8. Future scope

Smart glasses, a phone app that runs the models on the phone itself, Urdu and Hindi speech, training on local doors, stairs and
Pakistani banknote photos, a depth camera for real distances, and tests with visually
impaired users.

## 9. Conclusion

VisionMate AI shows that detection, captioning, depth, text reading and speech can work together
on an ordinary laptop, offline, to turn what a camera sees into useful spoken information. The
evaluation also shows clearly where it is not yet reliable.

## 10. Demonstration plan (5 minutes)

Start the dashboard ten minutes early and use each button once, so that all models are loaded.

1. Live camera: walk in from the left and let it announce you. Come closer to hear a warning.
2. "Describe scene".
3. "Ask by voice": "How many people are there?", then "What is on my left?"
4. "Read text" with a large printed sign, for example ROOM 204.
5. "Which note?" with a banknote held flat, filling most of the picture.
6. Show the Evaluation tab and the limitations.

If the camera or microphone fails, choose "Photo file" and type the question.

## 11. Questions the instructor may ask

**Why two YOLO models?** COCO has no door or stairs class. Open Images has both.

**Difference between detection and captioning?** Detection returns separate objects with places
and confidence. Captioning writes one sentence about the whole scene but gives no positions.

**Why not only BLIP?** It cannot say where things are and sometimes invents details. YOLO gives
positions and confidence that can be checked.

**Did you train a model?** Yes, the banknote classifier. The large models are pretrained, because
training them needs huge datasets and graphics hardware.

**How is distance estimated with one camera?** From the typical real size of known objects
(pinhole camera model) and relative depth from MiDaS. It is only approximate.

**What does mAP@50 mean?** The average precision over all classes, where a detection counts as
correct if it overlaps the real object by at least 50%.

**Why is precision only 0.63?** It is the value at the threshold where precision and recall are
balanced, over all 80 classes, using the smallest and fastest model. In the app, the minimum
confidence can be raised for fewer wrong detections, at the cost of missing more.

**How is it different from a normal object detector?** It joins several models into one sentence,
decides what is important and when to speak, answers questions, and works without a screen.

**Machine learning or deep learning?** Deep learning models, joined by rule-based reasoning.

## References

1. Ultralytics YOLO, https://github.com/ultralytics/ultralytics
2. Li et al., *BLIP: Bootstrapping Language-Image Pre-training*, 2022, https://github.com/salesforce/BLIP
3. Ranftl et al., *Towards Robust Monocular Depth Estimation* (MiDaS), https://github.com/isl-org/MiDaS
4. Oviedo et al., *BankNote-Net: Open Dataset for Assistive Universal Currency Recognition*, 2022, https://arxiv.org/abs/2204.03738
5. Indian Currency Dataset, https://data.mendeley.com/datasets/48ympv8jjf/2
6. COCO, https://cocodataset.org
7. Open Images V7, https://storage.googleapis.com/openimages/web/index.html
8. EasyOCR, https://github.com/JaidedAI/EasyOCR
9. faster-whisper, https://github.com/SYSTRAN/faster-whisper
