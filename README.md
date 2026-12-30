# 📄 Multimodal Agentic PDF RAG Assistant

A high-performance, modular RAG (Retrieval-Augmented Generation) pipeline designed to transform static PDFs into interactive, visually-aware AI agents. This system goes beyond text by extracting tables and images, captioning visuals using **BLIP**, and using **LangGraph** to orchestrate an intelligent chatbot interface.

## 🚀 Key Features

* **Multithreaded Extraction:** Fast, parallel processing of text, tables (via `pdfplumber`), and images (via `PyMuPDF`).
* **Visual Intelligence:** Uses the **BLIP (Bootstrapping Language-Image Pre-training)** model to generate searchable text captions for PDF images.
* **Agentic Orchestration:** Built with **LangGraph** to manage state, retrieve context, and provide a unified chat experience.
* **Logic-Based Visual Retrieval:** Automatically maps retrieved text chunks to their original images by page number, providing visual context alongside AI answers.
* **Modular Architecture:** Clean separation between extraction, pipelining, graph logic, and the UI.
* **Local-Ready:** Optimized to run on local hardware (like RTX 3050/32GB RAM) using HuggingFace embeddings.

## 🏗️ Project Structure

The project is organized into four core modules:

1.  **`pdf_extractor.py`**: Handles multithreaded parsing of PDF assets (Images, Tables, Text).
2.  **`rag_pipeline.py`**: Manages BLIP image captioning, text chunking, and ChromaDB vector storage.
3.  **`graph.py`**: Defines the LangGraph state machine and retrieval/generation nodes.
4.  **`app.py`**: A polished Streamlit interface for uploading files and chatting with the agent.

## 🛠️ Requirements

- Windows with Python 3.10 or newer
- Microsoft Visual C++ Build Tools may be required for native Python dependencies
- OpenAI API key for chat answers
- NVIDIA GPU optional for faster PyTorch/BLIP processing

## 🚀 Run the Project on Windows

The easiest Windows setup uses the included batch scripts:

```bat
setup.bat
start.bat
```

`setup.bat` creates `.venv`, installs the `all` extras, creates `.env` from
`.env.example`, and optionally prompts for `OPENAI_API_KEY`.

`start.bat` creates or repairs the environment through `setup.bat`, validates
required imports, and launches `pdf-assistant ui`. Optional Streamlit arguments
can be passed through:

```bat
start.bat --server.port 8501 --server.headless true
```

### 1. Clone the repository

```bat
git clone https://github.com/Sanjeevspuranik/pdf_assistant.git
cd pdf_assistant
```

### 2. Create an isolated environment

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
```

### 3. Install the package

Install the complete local application:

```bat
python -m pip install -e ".[all]"
```

For a core-only installation, install selected extras as needed:

```bat
python -m pip install -e .
python -m pip install streamlit pymupdf pdfplumber torch transformers pillow chromadb
```

### 4. Configure environment variables

Copy the environment template:

```bat
copy .env.example .env
```

Set at least:

```dotenv
OPENAI_API_KEY=your-api-key-here
OPENAI_MODEL=gpt-4o-mini
```

Structured stage logs default to `INFO`. Set the level explicitly in `.env`
when needed:

```dotenv
PDF_ASSISTANT_LOG_LEVEL=INFO
```

Supported levels include `DEBUG`, `INFO`, `WARNING`, and `ERROR`. Logs contain
stage names, durations, counts, document IDs, tenant IDs, and error types, but
do not include PDF text or API key values.

Do not commit `.env` or put an API key in source code.

### 5. Start the application

Launch through the installed CLI:

```bat
pdf-assistant ui
```

The terminal prints the Streamlit URL, normally:

```text
http://localhost:8501
```

Press `Ctrl+C` to stop it.

## 💻 Use the Application

1. Upload a PDF from the sidebar.
2. Select **Process PDF**.
3. Wait for text, table, image, embedding, and vector indexing to complete.
4. Ask a question in the chat box.
5. Review page citations and related images.

The first run may take longer while Hugging Face and BLIP models are downloaded.

Repeated uploads are accelerated by disk caches under the ChromaDB directory:

- PDF text, table, and image extraction is reused by document SHA-256.
- BLIP captions are reused by image SHA-256 and caption-model name.
- Embedding vectors are reused by existing IDs and stable chunk manifests.
- BLIP model loading is skipped when every image has a cached caption.

## 📦 CLI Commands

Show package configuration:

```bat
pdf-assistant info
```

Launch Streamlit:

```bat
pdf-assistant ui
pdf-assistant serve
```

Forward Streamlit options:

```bat
pdf-assistant ui --server.port 8501 --server.headless true
```

Index one PDF:

```bat
pdf-assistant index manual.pdf
```

Ask one question:

```bat
pdf-assistant ask manual.pdf "What is the warranty period?"
```

Run the extraction baseline:

```bat
pdf-assistant evaluate
python benchmarks/baseline.py
```

The quality evaluation corpus is currently empty until PDF fixtures and expected
answers are added.

## 🐍 Python API

```python
from pdf_assistant import PDFAssistant

with PDFAssistant.open("manual.pdf") as assistant:
    answer = assistant.ask("What is the warranty period?")
    print(answer.text)

    for source in answer.sources:
        print(source.file_name, source.page)
```

Stream typed UI events:

```python
import asyncio

from pdf_assistant import PDFAssistant


async def main():
    with PDFAssistant.open("manual.pdf") as assistant:
        async for event in assistant.astream_events(
            "Repeat the warranty terms"
        ):
            print(event.event_type)


asyncio.run(main())
```

## 🧪 Development

Run tests:

```bat
python -m unittest discover -s tests -v
```

Run the isolated tox environment:

```bat
python -m pip install -e ".[dev]"
python -m tox -e fast
python -m tox -e py312
python -m tox -e lint
python -m tox -e build
```

Run all configured tox environments:

```bat
python -m tox
```

Run lint:

```bat
ruff check src tests benchmarks
```

Compile sources:

```bat
python -m compileall -q src tests benchmarks
```

Build distributions:

```bat
python -m pip install build
python -m build
```

## 🤖 Technology Stack

* **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph)
* **Framework:** [LangChain](https://github.com/langchain-ai/langchain)
* **Vector Store:** [ChromaDB](https://www.trychroma.com/)
* **Vision Model:** [Salesforce BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base)
* **Embeddings:** [HuggingFace (all-MiniLM-L6-v2)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
* **UI:** [Streamlit](https://streamlit.io/)

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.
