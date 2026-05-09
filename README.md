# 📄 PDF Chatbot

An AI-powered PDF chatbot that lets you upload any PDF and ask questions about it.

##  Tech Stack
- **LangChain** — orchestration framework
- **Groq (Llama3)** — free LLM for answer generation
- **ChromaDB** — local vector database
- **HuggingFace Embeddings** — sentence transformers
- **Streamlit** — chat interface

##  How to Run Locally

1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/pdf-chatbot.git
cd pdf-chatbot
```

2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Create a `.env` file and add your Groq API key

5. Run the app
```bash
streamlit run app.py
```

##  Features
- Upload any PDF
- Ask questions in natural language
- Get accurate answers with context from the PDF
- Completely free — no paid APIs needed