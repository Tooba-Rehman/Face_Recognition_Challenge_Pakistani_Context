import gradio as gr
import numpy as np
import pickle
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# ================== Load Model ==================
print("Loading InsightFace model...")
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model loaded!")

# ================== Load Gallery ==================
with open("embeddings_identification/gallery_embeddings.pkl", "rb") as f:
    gallery_emb = pickle.load(f)

gallery_names = []
gallery_vectors = []

for person, embs in gallery_emb.items():
    avg_emb = np.mean(embs, axis=0)
    gallery_names.append(person)
    gallery_vectors.append(avg_emb)

gallery_vectors = np.array(gallery_vectors)
print(f"Gallery loaded with {len(gallery_names)} people")

# Threshold from previous evaluation
THRESHOLD = 0.25   # Slightly higher for better Unknown rejection

def get_embedding(img):
    if img is None:
        return None
    faces = app.get(img)
    if len(faces) == 0:
        return None
    face = max(faces, key=lambda x: x.det_score)
    return face.normed_embedding

def identify_face(image):
    if image is None:
        return "Please upload an image.", ""

    query_emb = get_embedding(image)
    if query_emb is None:
        return "❌ No face detected in the image.", ""

    # Calculate similarities with all gallery people
    similarities = cosine_similarity([query_emb], gallery_vectors)[0]
    
    # Get top 5
    top_indices = np.argsort(similarities)[::-1][:5]
    
    results = []
    for i, idx in enumerate(top_indices):
        name = gallery_names[idx]
        score = similarities[idx]
        results.append(f"{i+1}. {name}  →  {score:.4f}")

    best_name = gallery_names[top_indices[0]]
    best_score = similarities[top_indices[0]]

    # Proper Unknown handling
    if best_score >= THRESHOLD:
        main_result = f"✅ **Identified as: {best_name}**\n\nSimilarity Score: **{best_score:.4f}**"
    else:
        main_result = f"❌ **Unknown Person**\n\nNo confident match found in the database.\nClosest match: {best_name} ({best_score:.4f})"

    top5_text = "\n".join(results)
    return main_result, top5_text

# ================== Gradio Interface ==================
with gr.Blocks(title="Pakistani Face Recognition - Identification") as demo:
    gr.Markdown("# 🇵🇰 Pakistani Face Recognition System")
    gr.Markdown("### TechFest Face Recognition Challenge | 1:N Identification")
    gr.Markdown("Upload a face image. The system will search the database and return the matching person or mark it as Unknown.")

    with gr.Row():
        input_image = gr.Image(type="numpy", label="Query Image")

    btn = gr.Button("🔍 Identify Person", variant="primary", size="lg")

    output_main = gr.Markdown(label="Result")
    output_top5 = gr.Textbox(label="Top 5 Matches", lines=6)

    btn.click(
        fn=identify_face,
        inputs=input_image,
        outputs=[output_main, output_top5]
    )

    gr.Markdown("---")
    gr.Markdown(f"**Gallery Size:** {len(gallery_names)} people  \n**Model:** InsightFace (buffalo_l)  \n**Threshold:** {THRESHOLD}  \n**Dataset:** Self-collected Pakistani Faces")

demo.launch(share=True)
