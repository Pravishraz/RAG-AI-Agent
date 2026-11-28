# BugSlayer AI — RAG Chatbot

A beginner-friendly Node.js chatbot that can answer general questions and answer questions using uploaded PDF, TXT, and DOCX documents.

## Requirements
- Node.js 20 or later
- A Gemini API key from Google AI Studio
- Internet connection

## Setup in VS Code (Windows)

1. Extract this ZIP file.
2. Open the `BugSlayer-RAG` folder in VS Code.
3. Open Terminal → New Terminal.
4. Install packages:

   ```powershell
   npm install
   ```

5. Create your environment file by copying `.env.example` and naming the copy `.env`.
   - In File Explorer, enable **View → Show → File name extensions**.
   - Make sure the filename is exactly `.env`, not `.env.txt`.
6. Open `.env` and replace the placeholder with your own key:

   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-3.8-flash
   EMBEDDING_MODEL=gemini-embedding-001
   PORT=3000
   ```

   Do not share your API key or upload `.env` publicly.

7. Start the server:

   ```powershell
   npm start
   ```

8. Open this address in your browser:

   `http://localhost:3000`

Do **not** open `index.html` using Live Server. The Express server serves the frontend and API together.

## How to use
1. Click **Choose documents**.
2. Select PDF, TXT, or DOCX files (up to 5 at a time, 12 MB each).
3. Click **Upload & index** and wait until indexing completes.
4. Ask questions in the chat. The answer will use the most relevant document chunks and show source filenames.
5. Remove a document using ×, or use **Clear all** to remove the knowledge base.

## How it works
- Extract text from uploaded documents.
- Split text into overlapping chunks.
- Create embeddings with `gemini-embedding-001`.
- Store vectors and text locally in `data/store.json`.
- Embed each question and rank chunks with cosine similarity.
- Send the retrieved context to Gemini Flash to generate an answer.

## Notes
- This is a local learning/demo project. The JSON vector store is suitable for a small knowledge base, not large production deployments.
- Scanned/image-only PDFs need OCR before their text can be indexed.
- The first upload can take time because each chunk needs an embedding request.
- API usage and rate limits depend on your Google AI Studio account.
- If your account does not have access to the default model, change `GEMINI_MODEL` to a Flash model available in your AI Studio account.
- If you see `429`, check API quota/rate limits. If you see `404`, verify the model name. If you see a missing-key error, verify `.env` is in the project root and restart the server.
