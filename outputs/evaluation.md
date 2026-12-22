### Results measured on this computer, 2026-12-22

#### Object detection (YOLO11n)
300 random photos from COCO val2017, which the model was not trained on.

| Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|
| 0.63 | 0.566 | 0.604 | 0.431 |

AP@50 for useful objects: person 0.719, chair 0.354, dining table 0.408, bottle 0.34, couch 0.651, car 0.607, laptop 0.765, cup 0.54.

#### Text reading (EasyOCR)
12 computer-generated signs, so real photos may give worse results.

| Signs | Character error rate |
|---|---|
| Clean | 0.0% |
| Tilted, blurred, dark and noisy | 8.1% |

#### Voice commands (Whisper)
10 commands spoken by a synthetic voice in silence; real voices and noise will be harder.

Word error rate 0.0%. The right action was chosen for 10 of 10.

#### Doors and stairs (YOLOv8m, Open Images)
Labelled Open Images validation photos. The model size and threshold were chosen with the same photos, so the numbers are slightly optimistic.

| Object | Found | False alarms on other photos |
|---|---|---|
| door | 43 of 80 (54%) | 2 of 300 |
| stairs | 19 of 33 (58%) | 0 of 300 |

#### Banknotes, real photos
175 photos of Indian rupee notes that were not used for training. Some show the same physical note as training photos, so your own notes may do worse. No Pakistani rupee photos were available for this test.

| Correct | Wrong note | No answer | False alarms on pictures without a note |
|---|---|---|---|
| 151 (86%) | 4 | 20 | 0 of 300 |

#### Banknotes, published data (MobileNetV2 + our classifier)
Held-out 20% of the BankNote-Net data. These are embeddings of photos, and similar photos of one note may be in both parts, so expect less with your own camera.

| Currency | Accuracy | Test examples |
|---|---|---|
| Pakistani rupee | 98.7% | 227 |
| Indian rupee | 92.4% | 383 |
| All 17 currencies | 96.6% | 4967 |

#### Speed
Median time per picture. YOLO runs on the Intel graphics chip if there is one, everything else on the processor.

| Step | Milliseconds |
|---|---|
| depth | 126 |
| detection | 272 |
| caption | 3409 |
| ocr | 9797 |
| currency | 66 |
| visual question | 2614 |
| **live loop (detection and depth at the same time)** | **358** (about 2.8 per second) |
| voice command to text | 2457 |

#### Not measured
Caption quality and usability need human judges. Distance and obstacle warnings were not measured against a labelled dataset. docs/VisionMate_User_Test_Form_Editable.docx has a form for doing this with people.