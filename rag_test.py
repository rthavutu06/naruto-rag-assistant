
from pathlib import Path
from pypdf import PdfReader

# Find every PDF inside the documents folder
pdf_files = list(Path("documents").glob("*.pdf"))

for pdf_file in pdf_files:
    # Open the PDF
    reader = PdfReader(pdf_file)

    # Extract text from every page
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    # Display the results
    print("Document:", pdf_file.name)
    print("Pages:", len(reader.pages))
    print("Characters extracted:", len(text))
    print("Text preview:", text[:500])


# Split the extracted text into overlapping chunks
chunk_size = 1000
chunk_overlap = 200

chunks = []
step = chunk_size - chunk_overlap

for start in range(0, len(text), step):
    chunk = text[start:start + chunk_size]
    chunks.append(chunk)

print("\nTotal chunks created:", len(chunks))
print("\nFirst chunk preview:")
print(chunks[0][:300])


import ollama

# Convert our Naruto text chunks into embedding
# s
response = ollama.embed(
    model="nomic-embed-text",
    input=chunks
)

# Store the numerical vectors
embeddings = response["embeddings"]

print("\nEmbeddings created:", len(embeddings))
print("Numbers in each vector:", len(embeddings[0]))
print("First 5 numbers:", embeddings[0][:5])


import chromadb

# Create a database saved on our computer
client = chromadb.PersistentClient(path="./chroma_db")

# Create or open our Naruto collection
collection = client.get_or_create_collection(
    name="naruto_knowledge"
)

# Save text chunks and their embeddings
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings
)

print("\nChunks stored in ChromaDB:", collection.count())


# Ask a question about Naruto
question = "Who is Itachi Uchiha, and what abilities does he possess?"

# Convert the question into an embedding
question_embedding = ollama.embed(
    model="nomic-embed-text",
    input=question
)["embeddings"][0]

# Retrieve the 3 most similar text chunks
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

# Display the retrieved passages
print("\nQUESTION:", question)

for i, chunk in enumerate(results["documents"][0]):
    print(f"\n--- Retrieved Chunk {i + 1} ---")
    print(chunk[:700])



# Combine retrieved text into context for the LLM
context = "\n\n".join(results["documents"][0])

# Tell the model to answer only from our PDF
prompt = f"""
You are a Naruto knowledge assistant.

Answer the question using ONLY the context below.
Do not use outside knowledge or invent facts.

If the context does not contain the answer, say:
"I cannot find that information in the documents."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

# Ask our local Llama model to generate an answer
response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {"role": "user", "content": prompt}
    ],
    options={"temperature": 0}
)

print("\n=== AI ANSWER ===")
print(response["message"]["content"])
