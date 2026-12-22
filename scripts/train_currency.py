"""Train the banknote classifier.

1. Convert Microsoft's BankNote-Net encoder (MobileNetV2) from Keras to ONNX.
2. Train our own neural network on the 24,826 published banknote embeddings.
   plus 350 real photos of Indian rupee notes, so that it copes with ordinary photos,
   plus 1,000 everyday COCO photos as the class "NONE", so that it can say "no note",
   plus your own photos, if there are any in data/my_notes/PKR_500, data/my_notes/PKR_1000 ...
3. Measure it on 20% of the embeddings, which it never saw, and save it.

Needs the extra packages in requirements-train.txt.
"""
import json
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from visionmate.config import DATA_DIR, MODELS_DIR, OUTPUT_DIR, Settings  # noqa: E402

SEED = 7
NO_NOTE = "NONE_0"
MY_NOTES = DATA_DIR / "my_notes"


def build_encoder():
    """Rebuild the encoder's network and copy the published weights into it by name.

    The file comes from an older Keras whose saved model no longer loads directly.
    """
    import h5py
    import keras

    backbone = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), alpha=1.3, include_top=False, weights=None)
    dense = keras.layers.Dense(256, activation="relu", name="dense")
    model = keras.Sequential([keras.Input((224, 224, 3)), backbone,
                              keras.layers.GlobalAveragePooling2D(), dense])
    copied = 0
    with h5py.File(MODELS_DIR / "banknote_net_encoder.h5") as f:
        for part in f["model_weights"].values():
            arrays: dict[str, list] = {}
            for name in part.attrs["weight_names"]:
                name = name.decode() if isinstance(name, bytes) else name
                arrays.setdefault(name.split("/")[-2], []).append(part[name][()])
            for layer_name, values in arrays.items():
                layer = dense if layer_name == "dense" else backbone.get_layer(layer_name)
                layer.set_weights(values)
                copied += len(values)
    assert copied == len(model.weights), (copied, len(model.weights))
    return model


def convert_encoder(target: Path) -> None:
    import keras
    import onnxruntime as ort

    model = build_encoder()
    model.export(str(target), format="onnx", verbose=False,
                 input_signature=[keras.InputSpec(shape=(1, 224, 224, 3), dtype="float32")])
    x = np.random.default_rng(0).random((1, 224, 224, 3), np.float32)
    session = ort.InferenceSession(str(target))
    a = session.run(None, {session.get_inputs()[0].name: x})[0]
    b = keras.ops.convert_to_numpy(model(x, training=False))
    error = float(np.abs(a - b).max())
    print("encoder converted, largest difference to the original:", error)
    assert error < 1e-3


def everyday_photos(count: int = 1000) -> list[tuple[str, Path]]:
    """COCO photos that are not among the ones scripts/evaluate.py tests with."""
    import random
    import urllib.request
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    from evaluate import COCO, prepare_coco

    tested = {p.stem for p in prepare_coco(300).glob("*.jpg")}
    with zipfile.ZipFile(DATA_DIR / "coco2017labels.zip") as z:
        stems = sorted(Path(n).stem for n in z.namelist()
                       if "/labels/val2017/" in n and n.endswith(".txt"))
    chosen = random.Random(2).sample([s for s in stems if s not in tested], count)
    folder = COCO.parent / "coco_no_notes"
    folder.mkdir(exist_ok=True)

    def fetch(stem):
        target = folder / f"{stem}.jpg"
        if not target.exists():
            target.write_bytes(urllib.request.urlopen(
                f"http://images.cocodataset.org/val2017/{stem}.jpg", timeout=60).read())
        return NO_NOTE, target

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(fetch, chosen))


def photo_embeddings(settings: Settings, name: str, photos) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings of real photos, each also turned, darker, brighter and cropped."""
    cache = DATA_DIR / f"{name}_embeddings.npz"
    if not cache.exists():
        import cv2
        import onnxruntime as ort

        session = ort.InferenceSession(str(settings.banknote_encoder))
        input_name = session.get_inputs()[0].name
        x, y = [], []
        for label, path in photos():
            image = cv2.imread(str(path))
            if image is None:
                continue
            h, w = image.shape[:2]
            s = min(h, w)
            middle = image[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
            for v in (image, middle, cv2.rotate(image, cv2.ROTATE_180),
                      cv2.convertScaleAbs(image, alpha=0.6),
                      cv2.convertScaleAbs(image, alpha=1.3, beta=15)):
                rgb = cv2.cvtColor(cv2.resize(v, (224, 224), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                x.append(session.run(None, {input_name: rgb[None]})[0][0])
                y.append(label)
        np.savez_compressed(cache, x=np.array(x), y=np.array(y))
    with np.load(cache) as f:
        return f["x"], f["y"]


def split(labels: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """80/20, keeping the share of every note the same."""
    train, test = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        cut = max(1, round(len(idx) * 0.2))
        test += idx[:cut].tolist()
        train += idx[cut:].tolist()
    return np.array(train), np.array(test)


def main() -> None:
    settings = Settings()
    if not settings.banknote_encoder.exists():
        convert_encoder(settings.banknote_encoder)

    data = pd.read_feather(DATA_DIR / "banknote_net.feather")
    # Denomination looks like "500_1": value, then the side of the note.
    names = (data["Currency"].astype(str) + "_"
             + data["Denomination"].astype(str).str.split("_").str[0]).to_numpy()
    x = data.drop(columns=["Currency", "Denomination"]).to_numpy(np.float32)
    labels = np.unique(np.append(names, NO_NOTE))
    y = np.searchsorted(labels, names)
    print(f"{len(x)} examples, {x.shape[1]} features, {len(labels) - 1} notes")

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    train, test = split(y, rng)
    # Photo examples join the training part only; the test part stays as published.
    from evaluate_banknote_photos import download

    def rupees():
        return [(f"INR_{value}", path) for value, path in download("train")]

    def own():  # e.g. data/my_notes/PKR_500/photo1.jpg
        return [(p.parent.name, p) for p in sorted(MY_NOTES.glob("*/*"))
                if p.parent.name in labels]

    (DATA_DIR / "my_notes_embeddings.npz").unlink(missing_ok=True)  # may have new photos
    sources = [("inr_photo", rupees), ("no_note", everyday_photos)]
    if own():
        print("using", len(own()), "of your own photos")
        sources.append(("my_notes", own))
    for cache_name, photos in sources:
        px, pnames = photo_embeddings(settings, cache_name, photos)
        x = np.concatenate([x, px])
        y = np.concatenate([y, np.searchsorted(labels, pnames)])
    train = np.concatenate([train, np.arange(len(names), len(x))])
    mean, std = x[train].mean(0), x[train].std(0) + 1e-6
    xt = torch.tensor((x - mean) / std)
    yt = torch.tensor(y)

    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(0.5),
                        nn.Linear(256, len(labels)))
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for epoch in range(30):
        net.train()
        for batch in np.array_split(rng.permutation(train), len(train) // 128):
            optimiser.zero_grad()
            loss = loss_fn(net(xt[batch]), yt[batch])
            loss.backward()
            optimiser.step()
        if epoch % 10 == 9:
            print("epoch", epoch + 1, "loss", round(loss.item(), 3))

    net.eval()
    with torch.inference_mode():
        predicted = net(xt).argmax(1).numpy()

    unit = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    centroids = np.stack([unit[train][y[train] == c].mean(0) for c in range(len(labels))])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    own = (unit * centroids[y]).sum(1)
    min_similarity = np.array([np.percentile(own[train][y[train] == c], 2)
                               for c in range(len(labels))])

    correct = predicted[test] == y[test]
    report = {"test_examples": int(len(test)), "notes": int(len(labels)) - 1,
              "accuracy_all_currencies": round(float(correct.mean()), 4)}
    for cur in ("PKR", "INR", "USD", "EUR"):
        mask = np.char.startswith(names[test].astype(str), cur)
        report[f"accuracy_{cur}"] = round(float(correct[mask].mean()), 4)
        report[f"test_examples_{cur}"] = int(mask.sum())
        report[f"notes_{cur}"] = [l.split("_")[1] for l in labels if l.startswith(cur)]
    print(json.dumps(report, indent=2))
    (OUTPUT_DIR / "currency_evaluation.json").write_text(json.dumps(report, indent=2))

    state = {k: v.numpy() for k, v in net.state_dict().items()}
    np.savez_compressed(
        settings.banknote_head, labels=labels.astype(str), mean=mean, std=std,
        w1=state["0.weight"].T, b1=state["0.bias"], w2=state["3.weight"].T, b2=state["3.bias"],
        centroids=centroids, min_similarity=min_similarity, min_prob=0.75)
    print("saved", settings.banknote_head)


if __name__ == "__main__":
    main()
