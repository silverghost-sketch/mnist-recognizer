import os
from datetime import datetime

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from streamlit_drawable_canvas import st_canvas


# =========================================================
# 1. КОНФИГУРАЦИЯ
# =========================================================
WEIGHTS_PATH = "improvedCNN.pth"
LOAD_MODE = "state_dict"
DEVICE = torch.device("cpu")
USE_MNIST_NORM = True
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

CORRECTIONS_DIR = "corrections"   # куда складываем исправления


# =========================================================
# 2. АРХИТЕКТУРА
# =========================================================
class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.flatten(x)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


# =========================================================
# 3. ЗАГРУЗКА МОДЕЛИ
# =========================================================
@st.cache_resource
def load_model():
    if LOAD_MODE == "state_dict":
        model = ImprovedCNN()
        state = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
    else:
        model = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.to(DEVICE)
    model.eval()
    return model


# =========================================================
# 4. ПРЕДОБРАБОТКА / ИНФЕРЕНС
# =========================================================
def preprocess_image(pil_image: Image.Image) -> np.ndarray | None:
    image = pil_image.convert("L")
    arr = np.array(image).astype(np.float32)

    if arr.mean() > 127:
        arr = 255.0 - arr

    coords = np.argwhere(arr > 30)
    if coords.size == 0:
        return None

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = arr[y0:y1, x0:x1]

    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = Image.fromarray(cropped.astype("uint8")).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )

    canvas_28 = Image.new("L", (28, 28), 0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas_28.paste(resized, (paste_x, paste_y))

    final_arr = np.array(canvas_28).astype(np.float32) / 255.0
    if USE_MNIST_NORM:
        final_arr = (final_arr - MNIST_MEAN) / MNIST_STD
    return final_arr


def predict(model, x_28: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(x_28).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    return probs


# =========================================================
# 5. СОХРАНЕНИЕ ИСПРАВЛЕНИЙ
# =========================================================
def save_correction(pred_data: dict, correct_label: int) -> str:
    """Сохраняет 28×28 и raw-картинку + запись в manifest.csv.

    Раскладка:
      corrections/<label>/<ts>_predX_confY_28.png    — то, что видит модель
      corrections/<label>/<ts>_predX_confY_raw.png   — исходник с холста
      corrections/manifest.csv                       — реестр
    """
    label_dir = os.path.join(CORRECTIONS_DIR, str(correct_label))
    os.makedirs(label_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = f"{timestamp}_pred{pred_data['digit']}_conf{int(pred_data['confidence'])}"

    path_28 = os.path.join(label_dir, base + "_28.png")
    Image.fromarray(pred_data["preview_img"]).save(path_28)

    path_raw = os.path.join(label_dir, base + "_raw.png")
    # image_to_predict может быть в RGB или L — приведём к L и сохраним
    pred_data["raw_image"].convert("L").save(path_raw)

    manifest_path = os.path.join(CORRECTIONS_DIR, "manifest.csv")
    write_header = not os.path.exists(manifest_path)
    with open(manifest_path, "a", encoding="utf-8") as f:
        if write_header:
            f.write("timestamp,correct_label,predicted,confidence,path_28,path_raw\n")
        f.write(
            f"{timestamp},{correct_label},{pred_data['digit']},"
            f"{pred_data['confidence']:.2f},{path_28},{path_raw}\n"
        )
    return path_28


# =========================================================
# 6. ИНИЦИАЛИЗАЦИЯ SESSION STATE
# =========================================================
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0
if "history" not in st.session_state:
    st.session_state.history = []
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "show_correction_input" not in st.session_state:
    st.session_state.show_correction_input = False
if "last_uploaded_bytes" not in st.session_state:
    st.session_state.last_uploaded_bytes = None


def clear_canvas():
    st.session_state.canvas_key += 1
    st.session_state.last_prediction = None
    st.session_state.show_correction_input = False


# =========================================================
# 7. UI
# =========================================================
st.set_page_config(page_title="MNIST Recognizer (PyTorch)", layout="centered")
st.title("🔢 Распознавание рукописных цифр — PyTorch")

# Показываем flash-сообщение (после st.rerun) и сразу забываем
_flash = st.session_state.pop("flash_message", None)
if _flash:
    st.success(_flash)

model = load_model()

mode = st.radio("Способ ввода:", ("✏️ Нарисовать", "📁 Загрузить изображение"))

image_to_predict: Image.Image | None = None

# --- Режим 1: рисование ---
if mode == "✏️ Нарисовать":
    st.subheader("Нарисуйте цифру ближе к центру")

    col1, col2 = st.columns(2)
    with col1:
        st.button("🧹 Очистить холст", on_click=clear_canvas, use_container_width=True)
    with col2:
        recognize_clicked = st.button("🔢 Распознать цифру", type="primary", use_container_width=True)

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"canvas_{st.session_state.canvas_key}",
    )

    if recognize_clicked:
        if canvas_result.image_data is not None:
            rgba = canvas_result.image_data.astype("uint8")
            # ИСПРАВЛЕНО: проверяем наличие СВЕТЛЫХ (белых) пикселей, а не тёмных
            if (rgba[:, :, :3] > 50).any():
                image_to_predict = Image.fromarray(rgba[:, :, :3], mode="RGB")
            else:
                st.info("Нарисуйте что-нибудь на холсте.")

# --- Режим 2: загрузка ---
else:
    uploaded = st.file_uploader(
        "Загрузите изображение (PNG/JPG)", type=["png", "jpg", "jpeg"]
    )
    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        # ИСПРАВЛЕНО: не пересчитываем на каждом rerun один и тот же файл
        if st.session_state.last_uploaded_bytes != file_bytes:
            st.session_state.last_uploaded_bytes = file_bytes
            image_to_predict = Image.open(uploaded).convert("RGB")
        st.image(Image.open(uploaded), caption="Загруженное изображение", width=200)


# =========================================================
# 8. ПРЕДСКАЗАНИЕ (только при новом вводе) -> session_state
# =========================================================
if image_to_predict is not None:
    x_28 = preprocess_image(image_to_predict)

    if x_28 is None:
        st.warning("Не удалось выделить цифру. Попробуйте нарисовать/загрузить чётче.")
    else:
        vis_arr = (x_28 * MNIST_STD + MNIST_MEAN) if USE_MNIST_NORM else x_28
        preview_img = (vis_arr * 255).clip(0, 255).astype("uint8")

        probs = predict(model, x_28)
        predicted = int(np.argmax(probs))
        confidence = float(probs[predicted]) * 100

        st.session_state.last_prediction = {
            "x_28": x_28,
            "preview_img": preview_img,
            "raw_image": image_to_predict,
            "digit": predicted,
            "confidence": confidence,
            "probs": probs,
        }
        st.session_state.show_correction_input = False
        st.session_state.history.insert(0, {
            "image": preview_img,
            "digit": predicted,
            "confidence": confidence,
        })


# =========================================================
# 9. ОТОБРАЖЕНИЕ + ОБРАТНАЯ СВЯЗЬ
# =========================================================
if st.session_state.last_prediction is not None:
    pred = st.session_state.last_prediction

    with st.expander("Как модель «видит» изображение (28×28)"):
        st.image(pred["preview_img"], width=100, caption="После предобработки")

    st.success(f"### Предсказанная цифра: **{pred['digit']}**")
    st.metric("Уверенность модели", f"{pred['confidence']:.1f}%")

    with st.expander("Вероятности по всем классам"):
        chart_data = {str(i): float(pred["probs"][i]) for i in range(10)}
        st.bar_chart(chart_data)

    st.divider()

    if not st.session_state.show_correction_input:
        if st.button("❌ Неверно", use_container_width=True):
            st.session_state.show_correction_input = True
            st.rerun()
    else:
        st.subheader("✏️ Исправление")
        st.caption(
            f"Модель предсказала **{pred['digit']}**. "
            "Укажите правильную цифру — изображение сохранится для дообучения."
        )

        with st.form("correction_form", clear_on_submit=False):
            correct_label = st.number_input(
                "Правильная цифра",
                min_value=0,
                max_value=9,
                step=1,
                value=int(pred["digit"]),
            )
            col1, col2 = st.columns(2)
            with col1:
                submitted = st.form_submit_button(
                    "💾 Сохранить", type="primary", use_container_width=True
                )
            with col2:
                cancelled = st.form_submit_button(
                    "Отмена", use_container_width=True
                )

            if submitted:
                if int(correct_label) == pred["digit"]:
                    st.warning(
                        "Выбранная цифра совпадает с предсказанием. "
                        "Если модель права, нажмите «Отмена»."
                    )
                else:
                    filepath = save_correction(pred, int(correct_label))
                    st.session_state.flash_message = f"✅ Сохранено: {filepath}"
                    st.session_state.last_prediction = None
                    st.session_state.show_correction_input = False
                    st.session_state.canvas_key += 1  # авто-очистка холста
                    st.rerun()

            if cancelled:
                st.session_state.show_correction_input = False
                st.rerun()