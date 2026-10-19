import gradio as gr
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# ================== Load Model ==================
print("Loading InsightFace model...")
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model loaded successfully!")

# Threshold from your evaluation (EER threshold)
THRESHOLD = 0.17

def get_embedding(img):
    if img is None:
        return None
    faces = app.get(img)
    if len(faces) == 0:
        return None
    # Take the best face
    face = max(faces, key=lambda x: x.det_score)
    return face.normed_embedding

def compare_faces(img1, img2):
    if img1 is None or img2 is None:
        return "Please upload both images.", 0.0

    emb1 = get_embedding(img1)
    emb2 = get_embedding(img2)

    if emb1 is None:
        return "No face detected in Image 1", 0.0
    if emb2 is None:
        return "No face detected in Image 2", 0.0

    # Cosine similarity
    similarity = np.dot(emb1, emb2)

    if similarity >= THRESHOLD:
        result = f"✅ Same Person\n\nSimilarity Score: {similarity:.4f}"
    else:
        result = f"❌ Different Persons\n\nSimilarity Score: {similarity:.4f}"

    return result, float(similarity)

# ================== Gradio Interface ==================
with gr.Blocks(title="Pakistani Face Recognition - TechFest") as demo:
    gr.Markdown("# 🇵🇰 Pakistani Face Recognition System")
    gr.Markdown("### TechFest Face Recognition Challenge | Nemo’s Deep Dive")
    gr.Markdown("Upload two face images to check if they belong to the same person.")

    with gr.Row():
        with gr.Column():
            img1 = gr.Image(type="numpy", label="Image 1")
        with gr.Column():
            img2 = gr.Image(type="numpy", label="Image 2")

    btn = gr.Button("Compare Faces", variant="primary")

    output_text = gr.Textbox(label="Result", lines=4)
    output_score = gr.Number(label="Similarity Score")

    btn.click(
        fn=compare_faces,
        inputs=[img1, img2],
        outputs=[output_text, output_score]
    )

    gr.Markdown("---")
    gr.Markdown("**Model:** InsightFace (buffalo_l)  \n**Threshold:** 0.17 (based on EER)  \n**Dataset:** Self-collected Pakistani Faces")

# Launch
demo.launch(share=True)
