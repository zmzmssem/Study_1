"""
Handwritten Digit Recognition  (v2 — improved)

Key improvements over v1:
  - Preprocessing now uses center-of-mass centering to match MNIST's format.
  - Training uses data augmentation (random rotations, shifts, scaling).
  - Deeper MLP with more capacity.
  - Canvas draws smooth Bezier-interpolated strokes instead of isolated dots.
  - Live 28x28 preview shows exactly what the model receives.
"""

import os
import tkinter as tk
from tkinter import PhotoImage

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFilter, ImageTk
import joblib
from scipy import ndimage as ndi
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


MODEL_PATH  = "digit_model_v2.pkl"
SCALER_PATH = "digit_scaler_v2.pkl"
CANVAS_SIZE = 280   # display canvas size in pixels
MODEL_SIZE  = 28    # MNIST image size
BRUSH_R     = 10    # brush radius on the display canvas


# ---------------------------------------------------------------------------
# Preprocessing  —  MNIST-style center-of-mass centering
# ---------------------------------------------------------------------------

def _place_center_of_mass(arr: np.ndarray) -> np.ndarray:
    """
    Fit the digit into a 20x20 box and paste it into a 28x28 canvas so that
    the center of mass lands at pixel (14, 14) — exactly how MNIST is built.
    """
    # Threshold to remove very faint noise
    arr = np.where(arr > 0.05, arr, 0.0)
    if arr.max() == 0:
        return arr

    # Tight bounding box
    rows = np.any(arr > 0, axis=1)
    cols = np.any(arr > 0, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    cropped = arr[r0:r1 + 1, c0:c1 + 1]

    # Scale into 20x20 preserving aspect ratio
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    pil = Image.fromarray((cropped * 255).astype(np.uint8))
    pil = pil.resize((new_w, new_h), Image.LANCZOS)
    scaled = np.array(pil, dtype=np.float32) / 255.0

    # Center of mass of the scaled digit
    cy, cx = ndi.center_of_mass(scaled)

    # Offset so center of mass ends up at (14, 14) in the 28x28 canvas
    canvas = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=np.float32)
    oy = int(round(14 - cy))
    ox = int(round(14 - cx))

    src_y0 = max(0, -oy);  dst_y0 = max(0, oy)
    src_x0 = max(0, -ox);  dst_x0 = max(0, ox)
    h_copy = min(new_h - src_y0, MODEL_SIZE - dst_y0)
    w_copy = min(new_w - src_x0, MODEL_SIZE - dst_x0)

    if h_copy > 0 and w_copy > 0:
        canvas[dst_y0:dst_y0 + h_copy, dst_x0:dst_x0 + w_copy] = \
            scaled[src_y0:src_y0 + h_copy, src_x0:src_x0 + w_copy]

    return canvas


def preprocess_canvas(pil_image: Image.Image):
    """Return a (784,) float32 vector ready to feed to the model, or None."""
    img = pil_image.convert("L")
    img = ImageOps.invert(img)          # white digit on black (MNIST convention)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

    arr = np.array(img, dtype=np.float32) / 255.0
    if arr.max() == 0:
        return None, None

    canvas = _place_center_of_mass(arr)
    return canvas.flatten(), canvas     # (flat features, 28x28 for preview)


# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------

def _augment_batch(X: np.ndarray) -> np.ndarray:
    """Apply a random geometric distortion to each 28x28 sample."""
    out = np.empty_like(X)
    for i, row in enumerate(X):
        img = row.reshape(MODEL_SIZE, MODEL_SIZE)
        choice = np.random.randint(3)
        if choice == 0:                                     # rotation
            angle = np.random.uniform(-18, 18)
            img = ndi.rotate(img, angle, reshape=False, mode="constant", cval=0)
        elif choice == 1:                                   # shift
            dy = np.random.randint(-3, 4)
            dx = np.random.randint(-3, 4)
            img = ndi.shift(img, [dy, dx], mode="constant", cval=0)
        else:                                               # zoom
            factor = np.random.uniform(0.85, 1.15)
            zoomed = ndi.zoom(img, factor, mode="constant", cval=0)
            # Crop or pad back to 28x28
            zh, zw = zoomed.shape
            tmp = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=np.float32)
            y0 = max(0, (zh - MODEL_SIZE) // 2)
            x0 = max(0, (zw - MODEL_SIZE) // 2)
            ty0 = max(0, (MODEL_SIZE - zh) // 2)
            tx0 = max(0, (MODEL_SIZE - zw) // 2)
            ch = min(zh - y0, MODEL_SIZE - ty0)
            cw = min(zw - x0, MODEL_SIZE - tx0)
            tmp[ty0:ty0 + ch, tx0:tx0 + cw] = zoomed[y0:y0 + ch, x0:x0 + cw]
            img = tmp
        out[i] = np.clip(img, 0, 255).flatten()
    return out


def augment_data(X: np.ndarray, y: np.ndarray, copies: int = 3):
    """Return original data plus `copies` augmented versions."""
    parts_X = [X]
    parts_y = [y]
    for k in range(copies):
        print(f"  Augmentation pass {k + 1}/{copies}...")
        parts_X.append(_augment_batch(X))
        parts_y.append(y)
    return np.vstack(parts_X), np.concatenate(parts_y)


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def load_or_train_model():
    """Load saved model, or download MNIST, augment, and train from scratch."""
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print("Loading saved model (v2)...")
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("Model loaded.")
        return model, scaler

    print("Downloading MNIST dataset...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    X_raw, y_raw = mnist.data.astype(np.float32), mnist.target.astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y_raw, test_size=0.15, random_state=42
    )

    print("Augmenting training data (3x rotations/shifts/zoom)...")
    X_train_aug, y_train_aug = augment_data(X_train_raw, y_train, copies=3)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_aug)
    X_test  = scaler.transform(X_test_raw)

    print(f"Training on {len(X_train):,} samples (original + augmented)...")
    model = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,             # L2 regularisation
        batch_size=256,
        max_iter=40,
        random_state=42,
        verbose=True,
        early_stopping=True,
        validation_fraction=0.08,
        n_iter_no_change=6,
        learning_rate_init=1e-3,
    )
    model.fit(X_train, y_train_aug)

    accuracy = model.score(X_test, y_test)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Model saved as v2.")
    return model, scaler


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class DigitRecognitionApp(tk.Tk):
    def __init__(self, model, scaler):
        super().__init__()
        self.model  = model
        self.scaler = scaler
        self.title("Handwritten Digit Recognition  v2")
        self.resizable(False, False)

        self._reset_buffer()
        self._build_ui()
        self._bind_events()

        self._last_x = None
        self._last_y = None

    # ---- Buffer helpers ---------------------------------------------------

    def _reset_buffer(self):
        self.pil_image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.pil_draw  = ImageDraw.Draw(self.pil_image)

    # ---- UI ---------------------------------------------------------------

    def _build_ui(self):
        tk.Label(
            self, text="Draw a digit (0–9)", font=("Segoe UI", 13)
        ).pack(pady=(10, 2))

        # Main area: canvas + side panel
        main = tk.Frame(self)
        main.pack(padx=12, pady=4)

        # Drawing canvas
        self.canvas = tk.Canvas(
            main, width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg="white", cursor="crosshair", bd=2, relief="sunken"
        )
        self.canvas.pack(side="left")

        # Side panel
        side = tk.Frame(main)
        side.pack(side="left", fill="y", padx=(10, 0))

        # 28x28 preview (what the model sees)
        tk.Label(side, text="Model input\n(28×28)", font=("Segoe UI", 9),
                 justify="center").pack(pady=(4, 2))
        self.preview_label = tk.Label(side, bd=1, relief="sunken", bg="black")
        self.preview_label.pack()
        self._update_preview(np.zeros((MODEL_SIZE, MODEL_SIZE)))

        # Probability bars
        self._build_prob_bars(side)

        # Prediction text
        self.result_var = tk.StringVar(value="—")
        tk.Label(
            self, textvariable=self.result_var,
            font=("Segoe UI", 26, "bold"), fg="#1a73e8"
        ).pack()

        self.conf_var = tk.StringVar(value="")
        tk.Label(self, textvariable=self.conf_var, font=("Segoe UI", 10)).pack()

        # Buttons
        btn = tk.Frame(self)
        btn.pack(pady=8)
        tk.Button(btn, text="Clear", width=9, font=("Segoe UI", 11),
                  command=self.clear_canvas).pack(side="left", padx=6)

    def _build_prob_bars(self, parent):
        frame = tk.LabelFrame(parent, text="Probabilities", font=("Segoe UI", 8))
        frame.pack(fill="x", pady=(8, 0))
        self.prob_bars = []
        for d in range(10):
            row = tk.Frame(frame)
            row.pack(fill="x", padx=4, pady=1)
            tk.Label(row, text=str(d), width=2, font=("Courier", 8)).pack(side="left")
            bg = tk.Frame(row, bg="#e0e0e0", height=9, width=120)
            bg.pack(side="left", padx=2)
            bg.pack_propagate(False)
            fill = tk.Frame(bg, bg="#1a73e8", height=9, width=0)
            fill.place(x=0, y=0, height=9, width=0)
            lbl = tk.Label(row, text="", width=5, font=("Courier", 8), anchor="w")
            lbl.pack(side="left")
            self.prob_bars.append((bg, fill, lbl))

    def _update_preview(self, arr28: np.ndarray):
        """Show the 28x28 float array as a zoomed preview image."""
        scale = 4
        img = Image.fromarray((arr28 * 255).astype(np.uint8), mode="L")
        img = img.resize((MODEL_SIZE * scale, MODEL_SIZE * scale), Image.NEAREST)
        # White on black → invert for display (black digit on white feels more natural)
        img = ImageOps.invert(img)
        self._preview_tk = ImageTk.PhotoImage(img)
        self.preview_label.config(image=self._preview_tk,
                                  width=MODEL_SIZE * scale,
                                  height=MODEL_SIZE * scale)

    # ---- Events -----------------------------------------------------------

    def _bind_events(self):
        self.canvas.bind("<ButtonPress-1>",   self._on_press)
        self.canvas.bind("<B1-Motion>",       self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    def _on_press(self, event):
        self._last_x = event.x
        self._last_y = event.y
        self._paint(event.x, event.y, event.x, event.y)

    def _on_drag(self, event):
        if self._last_x is not None:
            self._paint(self._last_x, self._last_y, event.x, event.y)
        self._last_x = event.x
        self._last_y = event.y

    def _on_release(self, event):
        self._last_x = None
        self._last_y = None
        self.predict()

    def _paint(self, x0, y0, x1, y1):
        """Draw a thick line segment on both the display canvas and PIL buffer."""
        r = BRUSH_R
        # Interpolate points along the segment for smooth strokes
        dist = max(1, int(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5))
        for t in range(dist + 1):
            frac = t / dist
            x = x0 + (x1 - x0) * frac
            y = y0 + (y1 - y0) * frac
            self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                    fill="black", outline="")
            self.pil_draw.ellipse([x - r, y - r, x + r, y + r], fill="black")

    # ---- Actions ----------------------------------------------------------

    def clear_canvas(self):
        self.canvas.delete("all")
        self._reset_buffer()
        self.result_var.set("—")
        self.conf_var.set("")
        self._update_preview(np.zeros((MODEL_SIZE, MODEL_SIZE)))
        for _, fill, lbl in self.prob_bars:
            fill.place(x=0, y=0, height=9, width=0)
            lbl.config(text="")

    def predict(self):
        features, arr28 = preprocess_canvas(self.pil_image)
        if features is None:
            return

        self._update_preview(arr28)

        scaled = self.scaler.transform(features.reshape(1, -1))
        proba  = self.model.predict_proba(scaled)[0]
        digit  = int(np.argmax(proba))
        conf   = proba[digit] * 100

        self.result_var.set(f"Prediction:  {digit}")
        self.conf_var.set(f"Confidence: {conf:.1f}%")

        for i, (bg, fill, lbl) in enumerate(self.prob_bars):
            w = int(proba[i] * 120)
            color = "#1a73e8" if i == digit else "#90caf9"
            fill.config(bg=color)
            fill.place(x=0, y=0, height=9, width=w)
            lbl.config(text=f"{proba[i]*100:4.1f}%")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Handwritten Digit Recognition  v2 ===")
    model, scaler = load_or_train_model()
    app = DigitRecognitionApp(model, scaler)
    app.mainloop()
