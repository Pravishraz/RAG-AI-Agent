
import express from "express";
import dotenv from "dotenv";
import multer from "multer";
import path from "path";
import fs from "fs/promises";
import { fileURLToPath } from "url";
import { createRequire } from "module";
import { GoogleGenAI } from "@google/genai";
import mammoth from "mammoth";
import chokidar from "chokidar";

// ========================================
// INITIAL CONFIGURATION
// ========================================

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DATA_DIR = path.join(__dirname, "data");
const UPLOAD_DIR = path.join(__dirname, "uploads");
const KNOWLEDGE_DIR = path.join(__dirname, "knowledge_base");
const STORE_FILE = path.join(DATA_DIR, "store.json");

await fs.mkdir(DATA_DIR, { recursive: true });
await fs.mkdir(UPLOAD_DIR, { recursive: true });
await fs.mkdir(KNOWLEDGE_DIR, { recursive: true });

const require = createRequire(import.meta.url);
const pdfParse = require("pdf-parse");

const app = express();
const PORT = Number(process.env.PORT || 3000);

const MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";

const FALLBACK_MODEL =
    process.env.GEMINI_FALLBACK_MODEL || "gemini-3.5-flash-lite";

const EMBEDDING_MODEL =
    process.env.EMBEDDING_MODEL || "gemini-embedding-001";

const API_KEY = process.env.GEMINI_API_KEY;
const ai = API_KEY ? new GoogleGenAI({ apiKey: API_KEY }) : null;

app.use(express.json({ limit: "1mb" }));
app.use(express.static(path.join(__dirname, "public")));

// ========================================
// GEMINI ERROR STATUS
// ========================================

function getGeminiStatus(error) {
    const candidates = [
        error?.status,
        error?.code,
        error?.response?.status,
        error?.cause?.status
    ];

    for (const value of candidates) {
        const parsed = Number(value);

        if (
            Number.isFinite(parsed) &&
            parsed >= 100 &&
            parsed <= 599
        ) {
            return parsed;
        }
    }

    const match = String(error?.message || "").match(
        /\b(429|500|502|503|504)\b/
    );

    return match ? Number(match[1]) : 0;
}

// ========================================
// GEMINI RETRY FUNCTION
// ========================================

async function retryGemini(apiCall, operation, maxRetries = 2) {
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
        try {
            console.log(
                `Gemini: ${operation} (attempt ${attempt + 1}/${maxRetries + 1})`
            );

            return await apiCall();

        } catch (error) {
            const status = getGeminiStatus(error);

            const temporaryError =
                [408, 429, 500, 502, 503, 504].includes(status) ||
                /UNAVAILABLE|overloaded|high demand|temporarily unavailable/i.test(
                    String(error?.message || "")
                );

            if (!temporaryError || attempt === maxRetries) {
                console.error(
                    `${operation} failed. HTTP status: ${status || "unknown"}`
                );

                throw error;
            }

            const delay = Math.min(
                2000 * (2 ** attempt) + Math.random() * 1000,
                15000
            );

            console.warn(
                `${operation}: Retrying in ${Math.round(delay)} ms.`
            );

            await new Promise(resolve => setTimeout(resolve, delay));
        }
    }
}

// ========================================
// MULTER UPLOAD SETTINGS
// ========================================

const upload = multer({
    dest: UPLOAD_DIR,

    limits: {
        fileSize: 12 * 1024 * 1024,
        files: 5
    },

    fileFilter: (_req, file, cb) => {
        const allowed = [".pdf", ".txt", ".docx"];

        cb(
            null,
            allowed.includes(
                path.extname(file.originalname).toLowerCase()
            )
        );
    }
});

// ========================================
// STORE FUNCTIONS
// ========================================

async function readStore() {
    try {
        return JSON.parse(
            await fs.readFile(STORE_FILE, "utf8")
        );
    } catch {
        return [];
    }
}

async function writeStore(items) {
    await fs.writeFile(
        STORE_FILE,
        JSON.stringify(items),
        "utf8"
    );
}

// ========================================
// SPLIT DOCUMENT INTO CHUNKS
// ========================================

function splitIntoChunks(text, size = 1000, overlap = 160) {
    const clean = text.replace(/\s+/g, " ").trim();

    const chunks = [];

    for (
        let start = 0;
        start < clean.length;
        start += size - overlap
    ) {
        const part = clean.slice(start, start + size).trim();

        if (part.length > 40) {
            chunks.push(part);
        }
    }

    return chunks;
}

// ========================================
// EMBEDDING FUNCTION
// ========================================

async function embed(text) {
    if (!ai) {
        throw new Error("Gemini API key is missing.");
    }

    const result = await retryGemini(
        () => ai.models.embedContent({
            model: EMBEDDING_MODEL,
            contents: text,

            config: {
                outputDimensionality: 768
            }
        }),

        "Creating embedding"
    );

    const vector = result.embeddings?.[0]?.values;

    if (!vector?.length) {
        throw new Error(
            "The embedding model returned no vector."
        );
    }

    return vector;
}

// ========================================
// COSINE SIMILARITY
// ========================================

function cosineSimilarity(a, b) {
    let dot = 0;
    let normA = 0;
    let normB = 0;

    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }

    return dot / (
        Math.sqrt(normA) * Math.sqrt(normB) || 1
    );
}

// ========================================
// EXTRACT TEXT FROM FILE
// ========================================

async function extractText(file) {
    const ext = path.extname(file.originalname).toLowerCase();

    if (ext === ".pdf") {
        const parsed = await pdfParse(
            await fs.readFile(file.path)
        );

        return parsed.text || "";
    }

    if (ext === ".docx") {
        const parsed = await mammoth.extractRawText({
            path: file.path
        });

        return parsed.value || "";
    }

    if (ext === ".txt") {
        return await fs.readFile(file.path, "utf8");
    }

    throw new Error("Unsupported file type.");
}

// ========================================
// INDEX DOCUMENT
// Shared by upload and folder automation
// ========================================

async function indexDocument(fileName, filePath) {
    if (!ai) {
        throw new Error("Gemini API key is missing.");
    }

    const text = await extractText({
        originalname: fileName,
        path: filePath
    });

    if (!text.trim()) {
        throw new Error(`${fileName} contains no readable text.`);
    }

    const chunks = splitIntoChunks(text);

    if (!chunks.length) {
        throw new Error(`${fileName} does not contain enough text.`);
    }

    const newItems = [];

    for (let i = 0; i < chunks.length; i++) {
        console.log(
            `Embedding ${fileName}: ${i + 1}/${chunks.length}`
        );

        const vector = await embed(chunks[i]);

        newItems.push({
            id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
            source: fileName,
            chunk: i + 1,
            text: chunks[i],
            vector
        });
    }

    // Replace previous chunks for this filename.
    const store = await readStore();

    const updatedStore = store.filter(
        item => item.source !== fileName
    );

    await writeStore([
        ...updatedStore,
        ...newItems
    ]);

    console.log(
        `Successfully indexed ${fileName} (${chunks.length} chunks).`
    );

    return chunks.length;
}

// ========================================
// AUTOMATIC KNOWLEDGE-BASE INDEXING
// ========================================

async function automaticallyIndexDocument(filePath) {
    const fileName = path.basename(filePath);

    const ext = path.extname(fileName).toLowerCase();

    if (![".pdf", ".txt", ".docx"].includes(ext)) {
        return;
    }

    if (!ai) {
        console.log("Gemini API key is missing.");
        return;
    }

    console.log("New or updated document detected:", fileName);

    try {
        await indexDocument(fileName, filePath);
    } catch (error) {
        console.error(
            "Automatic indexing failed:",
            fileName,
            error.message
        );
    }
}

// ========================================
// FILE INDEXING QUEUE
// ========================================

let indexingQueue = Promise.resolve();

function queueIndexing(task) {
    indexingQueue = indexingQueue
        .then(task)
        .catch(error => {
            console.error("Indexing queue error:", error);
        });

    return indexingQueue;
}

// ========================================
// SERVER HEALTH CHECK
// ========================================

app.get("/api/health", (_req, res) => {
    res.json({
        ok: true,
        configured: Boolean(ai),
        model: MODEL,
        embeddingModel: EMBEDDING_MODEL
    });
});

// ========================================
// GET INDEXED DOCUMENTS
// ========================================

app.get("/api/documents", async (_req, res) => {
    const store = await readStore();

    const docs = [
        ...new Set(store.map(item => item.source))
    ];

    res.json({
        documents: docs,
        chunks: store.length
    });
});

// ========================================
// UPLOAD AND INDEX DOCUMENTS
// Original frontend upload feature
// ========================================

app.post(
    "/api/upload",
    upload.array("documents", 5),
    async (req, res) => {

        if (!ai) {
            return res.status(500).json({
                error: "Gemini API key is missing. Add it to your .env file."
            });
        }

        const uploaded = req.files || [];

        if (!uploaded.length) {
            return res.status(400).json({
                error: "Choose at least one PDF, TXT, or DOCX file."
            });
        }

        const added = [];
        let stage = "Extracting document text";

        try {
            for (const file of uploaded) {
                console.log(`Processing: ${file.originalname}`);

                stage = `Indexing ${file.originalname}`;

                const chunks = await queueIndexing(
                    () => indexDocument(
                        file.originalname,
                        file.path
                    )
                );

                added.push({
                    name: file.originalname,
                    chunks
                });
            }

            const store = await readStore();

            res.json({
                message: "Documents processed and indexed successfully.",
                added,
                totalChunks: store.length
            });

        } catch (error) {
            console.error("Upload error at:", stage);
            console.error(error);

            res.status(500).json({
                error: error.message,
                failedAt: stage
            });

        } finally {
            await Promise.all(
                uploaded.map(file =>
                    fs.unlink(file.path).catch(() => {})
                )
            );
        }
    }
);

// ========================================
// DELETE ONE DOCUMENT FROM INDEX
// ========================================

app.delete("/api/documents/:name", async (req, res) => {
    const name = decodeURIComponent(req.params.name);

    await queueIndexing(async () => {
        const store = await readStore();

        const filtered = store.filter(
            item => item.source !== name
        );

        await writeStore(filtered);
    });

    res.json({
        message: `Removed indexed content for ${name}.`
    });
});

// ========================================
// DELETE ALL INDEXED DOCUMENTS
// ========================================

app.delete("/api/documents", async (_req, res) => {
    await queueIndexing(async () => {
        await writeStore([]);
    });

    res.json({
        message: "All indexed documents were removed."
    });
});

// ========================================
// CHAT API WITH RAG
// ========================================

app.post("/api/chat", async (req, res) => {

    if (!ai) {
        return res.status(500).json({
            error: "Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
        });
    }

    const question = String(
        req.body?.message || ""
    ).trim();

    if (!question) {
        return res.status(400).json({
            error: "Please enter a question."
        });
    }

    if (question.length > 4000) {
        return res.status(400).json({
            error: "Question is too long. Keep it under 4,000 characters."
        });
    }

    let stage = "Reading indexed documents";

    try {
        console.log("\nNew question:", question);

        const store = await readStore();

        let context = "";
        let sources = [];

        // STEP 1: QUESTION EMBEDDING

        if (store.length > 0) {
            stage = "Creating question embedding";

            console.log("STEP 1: Creating question embedding...");

            const queryVector = await embed(question);

            // STEP 2: RETRIEVE RELEVANT CHUNKS

            stage = "Searching documents";

            console.log("STEP 2: Searching documents...");

            const matches = store
                .map(item => ({
                    ...item,

                    score: cosineSimilarity(
                        queryVector,
                        item.vector
                    )
                }))
                .sort((a, b) => b.score - a.score)
                .slice(0, 5)
                .filter(item => item.score > 0.25);

            context = matches.map((item, i) =>
                `[Source ${i + 1}: ${item.source}, chunk ${item.chunk}]\n${item.text}`
            ).join("\n\n");

            sources = [
                ...new Set(matches.map(item => item.source))
            ];

            console.log(
                `Found ${matches.length} relevant chunks.`
            );
        }

        // STEP 3: CREATE PROMPT

        stage = "Preparing Gemini prompt";

        const prompt = context
            ? `You are BugSlayer AI, a helpful document-grounded assistant.

Answer the user's question using the retrieved context below.
If the context does not contain the answer, clearly say that the uploaded documents do not provide enough information.
Do not invent facts.
Cite sources in square brackets, using the source names provided.

RETRIEVED CONTEXT:
${context}

USER QUESTION:
${question}`

            : `You are BugSlayer AI, a friendly and helpful AI assistant.
Answer clearly and accurately.

USER QUESTION:
${question}`;

        // STEP 4: GENERATE ANSWER

        stage = "Generating answer from Gemini";

        console.log("STEP 3: Generating Gemini answer...");

        let response;

        try {
            response = await retryGemini(
                () => ai.models.generateContent({
                    model: MODEL,
                    contents: prompt,
                    config: {
                        temperature: 0.3
                    }
                }),

                `Generating chatbot answer with ${MODEL}`,
                2
            );

        } catch (primaryError) {
            const status = getGeminiStatus(primaryError);

            const isTemporary =
                [408, 429, 500, 502, 503, 504].includes(status) ||
                /UNAVAILABLE|overloaded|high demand|temporarily unavailable/i.test(
                    String(primaryError?.message || "")
                );

            if (
                !isTemporary ||
                !FALLBACK_MODEL ||
                FALLBACK_MODEL === MODEL
            ) {
                throw primaryError;
            }

            console.warn(
                `Primary model unavailable. Trying ${FALLBACK_MODEL}.`
            );

            response = await retryGemini(
                () => ai.models.generateContent({
                    model: FALLBACK_MODEL,
                    contents: prompt,
                    config: {
                        temperature: 0.3
                    }
                }),

                `Generating chatbot answer with fallback ${FALLBACK_MODEL}`,
                1
            );
        }

        const reply = response.text?.trim();

        if (!reply) {
            throw new Error(
                "Gemini returned an empty answer. Please try again."
            );
        }

        console.log("STEP 4: Answer generated successfully!");

        res.json({
            reply,
            sources,
            usedRag: Boolean(context)
        });

    } catch (error) {
        console.error("\nCHATBOT ERROR");
        console.error("Failed at:", stage);
        console.error("Error details:", error);

        const upstreamStatus = getGeminiStatus(error);

        const clientStatus =
            [429, 503, 504].includes(upstreamStatus)
                ? upstreamStatus
                : 500;

        res.status(clientStatus).json({
            error: error.message || "Gemini request failed.",
            failedAt: stage,
            upstreamStatus: upstreamStatus || null,
            retryable: [408, 429, 500, 502, 503, 504].includes(upstreamStatus)
        });
    }
});

// ========================================
// KNOWLEDGE-BASE FILE WATCHER
// ========================================

const watcher = chokidar.watch(KNOWLEDGE_DIR, {
    persistent: true,

    // Process existing files at startup too.
    ignoreInitial: false,

    awaitWriteFinish: {
        stabilityThreshold: 1500,
        pollInterval: 100
    }
});

watcher.on("add", filePath => {
    queueIndexing(
        () => automaticallyIndexDocument(filePath)
    );
});

watcher.on("change", filePath => {
    queueIndexing(
        () => automaticallyIndexDocument(filePath)
    );
});

watcher.on("unlink", filePath => {
    queueIndexing(async () => {
        const fileName = path.basename(filePath);

        const store = await readStore();

        const updatedStore = store.filter(
            item => item.source !== fileName
        );

        await writeStore(updatedStore);

        console.log(
            "Removed deleted knowledge-base document:",
            fileName
        );
    });
});

watcher.on("error", error => {
    console.error("File watcher error:", error);
});

watcher.on("ready", () => {
    console.log("Knowledge-base folder scanning completed.");
});

// ========================================
// START SERVER
// ========================================

app.listen(PORT, () => {
    console.log("----------------------------------");

    console.log(
        `BugSlayer AI running at http://localhost:${PORT}`
    );

    console.log(`Chat model: ${MODEL}`);
    console.log(`Embedding model: ${EMBEDDING_MODEL}`);

    console.log(
        `Knowledge base: ${KNOWLEDGE_DIR}`
    );

    console.log("----------------------------------");

    if (!API_KEY) {
        console.log("WARNING: Gemini API key is missing.");
    }
});
