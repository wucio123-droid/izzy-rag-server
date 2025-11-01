from flask import Flask, request, jsonify
import requests
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Twój dokument Google Docs (publiczny link export)
DOC_URL = "https://docs.google.com/document/d/11kCn9UhPpsyQ94oAhHcPbHlqIpF0NdrjU2snEiq2oHM/export?format=txt"

# Wczytanie dokumentu
print("Loading Chatting Guide...")
text = requests.get(DOC_URL).text
chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
embeddings = model.encode(chunks, convert_to_tensor=True)
print(f"Loaded {len(chunks)} chunks.")

@app.route("/query", methods=["POST"])
def query():
    data = request.get_json()
    q = data.get("query", "")
    q_emb = model.encode(q, convert_to_tensor=True)
    scores = util.cos_sim(q_emb, embeddings)[0]
    top_idxs = scores.argsort(descending=True)[:3]
    selected = [chunks[i] for i in top_idxs]
    return jsonify({"context": selected})

@app.route("/")
def home():
    return "Izzy RAG Server is running!"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000)
