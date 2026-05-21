import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ⚠️ QUAN TRỌNG: Phải dùng preprocess_input của MobileNetV2
# preprocess_input scale pixel từ [0, 255] → [-1, 1]
# Phải GIỐNG HOÀN TOÀN với preprocessing lúc train
# (Lỗi cũ: train dùng preprocess_input nhưng app dùng samplewise_center → predict sai)

import numpy as np
from PIL import Image

# ─────────────────────────────────────────
# Config trang
# ─────────────────────────────────────────
st.set_page_config(
    page_title="ASL",
    page_icon="🤟",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.title("🤟 Nhận diện chữ bằng ngôn ngữ ký hiệu (ASL)")


# ─────────────────────────────────────────
# Load model — dùng @st.cache_resource để
# không load lại mỗi lần người dùng tương tác
# ─────────────────────────────────────────
@st.cache_resource
def load_model(model_path):
    model = keras.models.load_model(model_path)
    return model


# Thử load format mới (.keras) trước, fallback về .h5
try:
    model = load_model("asl_model_best.keras")  # model tốt nhất từ ModelCheckpoint
    st.sidebar.success("Loaded: asl_model_best.keras")
except Exception:
    try:
        model = load_model("asl_model.h5")
        st.sidebar.success("Loaded: asl_model.h5")
    except Exception as e:
        st.error(f"Không tìm thấy model: {e}")
        st.stop()

# ─────────────────────────────────────────
# Danh sách class — thứ tự phải khớp với
# class_indices lúc train (ImageDataGenerator
# sort theo alphabet tự động)
# ─────────────────────────────────────────
class_names = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "del",
    "nothing",
    "space",
    # ⚠️ ImageDataGenerator sort theo alphabet:
    # "del" < "nothing" < "space" theo ASCII
    # Kiểm tra lại bằng: print(train_generator.class_indices)
]

IMG_SIZE = 224  # Phải khớp với IMG_SIZE lúc train MobileNetV2


# ─────────────────────────────────────────
# Hàm tiền xử lý ảnh — PHẢI giống hệt lúc train
# ─────────────────────────────────────────
def preprocess_image(pil_img):
    """
    Chuẩn bị ảnh đầu vào cho model MobileNetV2.
    Pipeline: RGB → Resize → numpy array → preprocess_input (scale [-1,1]) → thêm batch dim
    """
    # Bước 1: Convert về RGB (ảnh PNG có thể có kênh alpha RGBA)
    img = pil_img.convert("RGB")

    # Bước 2: Resize về đúng kích thước model yêu cầu
    img = img.resize((IMG_SIZE, IMG_SIZE))

    # Bước 3: Chuyển sang numpy array — shape: (224, 224, 3)
    img_array = np.array(img, dtype=np.float32)

    # Bước 4: preprocess_input của MobileNetV2
    # Scale từ [0,255] → [-1, 1] (đây là cách MobileNetV2 được train)
    img_array = preprocess_input(img_array)

    # Bước 5: Thêm batch dimension — shape: (1, 224, 224, 3)
    # Model luôn nhận input dạng batch, dù chỉ có 1 ảnh
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# ─────────────────────────────────────────
# Giao diện
# ─────────────────────────────────────────
input_type = st.selectbox(
    "Chọn cách nhập ảnh:", ("Upload image", "Use camera"), index=0
)

img = None  # khởi tạo biến ảnh

if input_type == "Use camera":
    camera_input = st.camera_input("Chụp ảnh ký hiệu tay:")
    if camera_input is not None:
        img = Image.open(camera_input)
        st.image(img, caption="Ảnh từ camera", use_container_width=True)
    else:
        st.info("📷 Nhấn nút camera để chụp ảnh")

else:  # Upload image
    uploaded_file = st.file_uploader(
        "Upload ảnh ký hiệu tay (JPG, JPEG, PNG):", type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Ảnh đã upload", use_container_width=True)
    else:
        st.info("📤 Chọn một file ảnh để bắt đầu")

# ─────────────────────────────────────────
# Predict
# ─────────────────────────────────────────
if img is not None:
    if st.button("🔍 Nhận diện", type="primary"):
        with st.spinner("Đang phân tích..."):
            # Tiền xử lý ảnh
            img_input = preprocess_image(img)

            # Dự đoán — model.predict trả về array shape (1, 29)
            # mỗi giá trị là xác suất thuộc về class đó
            predictions = model.predict(img_input, verbose=0)

            # argmax: lấy index có xác suất cao nhất
            prediction_idx = np.argmax(predictions[0])
            predicted_label = class_names[prediction_idx]
            confidence = float(predictions[0][prediction_idx])

        # Hiển thị kết quả chính
        if confidence >= 0.7:
            st.success(
                f"✅ **Kết quả:** `{predicted_label}` — Độ tin cậy: **{confidence*100:.1f}%**"
            )
        elif confidence >= 0.4:
            st.warning(
                f"⚠️ **Kết quả:** `{predicted_label}` — Độ tin cậy: **{confidence*100:.1f}%** (không chắc lắm)"
            )
        else:
            st.error(
                f"❌ **Kết quả:** `{predicted_label}` — Độ tin cậy: **{confidence*100:.1f}%** (rất không chắc)"
            )

        # Top 3 dự đoán
        st.subheader("📊 Top 3 dự đoán:")
        top3_idx = np.argsort(predictions[0])[::-1][:3]
        for rank, idx in enumerate(top3_idx):
            label = class_names[idx]
            prob = float(predictions[0][idx])
            bar_color = "🥇" if rank == 0 else ("🥈" if rank == 1 else "🥉")
            st.write(f"{bar_color} `{label}` — {prob*100:.2f}%")
            st.progress(prob)
else:
    if input_type == "Upload image":
        st.warning("⚠️ Vui lòng upload ảnh trước khi nhận diện")
