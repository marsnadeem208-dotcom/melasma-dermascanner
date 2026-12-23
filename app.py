import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
import timm
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

st.set_page_config(page_title="Melasma Derma Scanner", layout="centered")
st.title("Melasma Derma Scanner (Prototype)")
st.write(
    "An educational computer-vision prototype trained to distinguish melasma from other "
    "hyperpigmentation and healthy skin, with Grad-CAM visual explainability."
)
st.warning("**Disclaimer:** Research and educational prototype only — not a medical diagnosis. Consult a certified dermatologist for clinical evaluation.")

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    checkpoint = torch.load("melasma_model.pth-3", map_location=device, weights_only=False)
    class_names = checkpoint["classes"]
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, class_names, device

model, CLASS_NAMES, DEVICE = load_model()
target_layers = [model.conv_head]

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

uploaded_file = st.file_uploader("Upload a close-up skin image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    rgb_pil = image.resize((224, 224))
    input_tensor = preprocess(rgb_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].numpy()

    # Generate Grad-CAM heatmap
    try:
        rgb_np = np.array(rgb_pil, dtype=np.float32) / 255.0
        cam_input = input_tensor.clone().detach().requires_grad_(True)
        with GradCAM(model=model, target_layers=target_layers) as cam:
            grayscale_cam = cam(input_tensor=cam_input)[0, :]
            heatmap_overlay = show_cam_on_image(rgb_np, grayscale_cam, use_rgb=True)
    except Exception:
        heatmap_overlay = rgb_pil

    col1, col2 = st.columns(2)
    with col1:
        st.image(rgb_pil, caption="Uploaded Image", use_container_width=True)
    with col2:
        st.image(heatmap_overlay, caption="Grad-CAM Attention Heatmap", use_container_width=True)

    st.subheader("Screening Probabilities")
    results = sorted(zip(CLASS_NAMES, probs), key=lambda x: x[1], reverse=True)
    for label, prob in results:
        st.write(f"**{label}:** {prob * 100:.1f}%")
        st.progress(float(prob))
