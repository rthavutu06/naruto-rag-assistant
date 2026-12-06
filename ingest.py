
from pathlib import Path
from pypdf import PdfReader
import chromadb
import ollama

# ==========================================
# STEP 1: Configuration
# ==========================================

DOCUMENTS_FOLDER = Path("documents")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "anime_knowledge_v2"

EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 16


# ==========================================
# STEP 2: Find all PDF documents
# ==========================================

pdf_files = sorted(DOCUMENTS_FOLDER.glob("*.pdf"))

if not pdf_files:
    raise SystemExit(
        "No PDF files found inside the documents folder."
    )

print("PDFs found:", len(pdf_files))


# ==========================================
# STEP 3: Read PDFs and create text chunks
# ==========================================

chunks = []
metadatas = []
ids = []

for pdf_file in pdf_files:

    # Open the PDF
    reader = PdfReader(pdf_file)

    # Extract text from each page
    for page_number, page in enumerate(
        reader.pages, start=1
    ):

        text = page.extract_text() or ""

        # Skip pages without readable text
        if not text.strip():
            continue

        # Split page text into overlapping chunks
        step = CHUNK_SIZE - CHUNK_OVERLAP

        for start in range(0, len(text), step):

            chunk = text[start:start + CHUNK_SIZE]

            if not chunk.strip():
                continue

            # Store the chunk's text
            chunks.append(chunk)

            # Remember where the text came from
            metadatas.append({
                "source": pdf_file.name,
                "page": page_number
            })

            # Give every chunk a unique identifier
            ids.append(
                f"{pdf_file.name}_p{page_number}_s{start}"
            )


print("Total chunks:", len(chunks))


# ==========================================
# STEP 4: Connect to ChromaDB
# ==========================================

client = chromadb.PersistentClient(
    path=DB_PATH
)

# FIX: Check whether the collection exists
# before attempting to delete it.
existing_collections = [
    collection.name
    for collection in client.list_collections()
]

if COLLECTION_NAME in existing_collections:
    client.delete_collection(
        name=COLLECTION_NAME
    )

# Create a fresh collection
collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# STEP 5: Generate embeddings
# ==========================================

# Process chunks in small batches to reduce
# memory usage on your computer.
for start in range(0, len(chunks), BATCH_SIZE):

    end = start + BATCH_SIZE

    batch_chunks = chunks[start:end]
    batch_metadatas = metadatas[start:end]
    batch_ids = ids[start:end]

    # Convert text into numerical vectors
    response = ollama.embed(
        model=EMBED_MODEL,
        input=batch_chunks
    )

    embeddings = response["embeddings"]

    # ======================================
    # STEP 6: Store data in ChromaDB
    # ======================================

    collection.upsert(
        ids=batch_ids,
        documents=batch_chunks,
        embeddings=embeddings,
        metadatas=batch_metadatas
    )

    print(
        f"Stored {min(end, len(chunks))}/{len(chunks)} chunks"
    )


# ==========================================
# STEP 7: Verify the database
# ==========================================

print("\nIngestion completed successfully!")

print(
    "Chunks in database:",
    collection.count()
)

print(
    "Collection name:",
    COLLECTION_NAME
)
