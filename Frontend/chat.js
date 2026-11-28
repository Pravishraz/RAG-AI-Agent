const $ = (id) => document.getElementById(id);
const messages = $("messages");
const question = $("question");
const sendBtn = $("sendBtn");
const filesInput = $("files");
let busy = false;

function addMessage(text, role, sources = []) {
  const welcome = messages.querySelector(".welcome");
  if (welcome) welcome.remove();
  const row = document.createElement("div");
  row.className = `message ${role}`;
  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "✦";
    row.appendChild(avatar);
  }
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  if (sources.length) {
    const sourceLine = document.createElement("div");
    sourceLine.className = "sources";
    sourceLine.textContent = "Sources: " + sources.join(", ");
    bubble.appendChild(sourceLine);
  }
  row.appendChild(bubble);
  messages.appendChild(row);
  messages.scrollTop = messages.scrollHeight;
  return bubble;
}
function setBusy(value) {
  busy = value;
  sendBtn.disabled = value;
  sendBtn.textContent = value ? "…" : "➤";
}
async function refreshDocuments() {
  try {
    const response = await fetch("/api/documents");
    const data = await response.json();
    $("docList").replaceChildren();
    if (!data.documents.length) {
      const li = document.createElement("li");
      li.className = "muted"; li.textContent = "No documents indexed yet.";
      $("docList").appendChild(li);
    } else {
      data.documents.forEach(name => {
        const li = document.createElement("li");
        const label = document.createElement("span"); label.textContent = name;
        const remove = document.createElement("button"); remove.className = "remove"; remove.textContent = "×"; remove.title = "Remove document";
        remove.onclick = async () => {
          await fetch(`/api/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
          refreshDocuments();
        };
        li.append(label, remove); $("docList").appendChild(li);
      });
    }
    $("mode").textContent = data.documents.length
      ? `RAG enabled · ${data.documents.length} document(s) · ${data.chunks} chunks`
      : "General chat · upload docs to enable RAG";
  } catch { $("docList").textContent = "Could not load documents."; }
}
filesInput.addEventListener("change", () => {
  $("uploadBtn").disabled = !filesInput.files.length;
  $("uploadStatus").textContent = filesInput.files.length ? `${filesInput.files.length} file(s) selected.` : "No files selected.";
});
$("uploadBtn").addEventListener("click", async () => {
  if (!filesInput.files.length) return;
  const form = new FormData();
  [...filesInput.files].forEach(file => form.append("documents", file));
  $("uploadBtn").disabled = true;
  $("uploadStatus").textContent = "Reading files and creating embeddings… This can take a little time.";
  try {
    const response = await fetch("/api/upload", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Upload failed.");
    $("uploadStatus").textContent = `Indexed ${data.added.map(x => `${x.name} (${x.chunks} chunks)`).join(", ")}`;
    filesInput.value = "";
    await refreshDocuments();
  } catch (error) {
    $("uploadStatus").textContent = error.message;
  } finally { $("uploadBtn").disabled = !filesInput.files.length; }
});
$("clearDocs").addEventListener("click", async () => {
  if (!confirm("Remove all indexed documents?")) return;
  await fetch("/api/documents", { method: "DELETE" });
  await refreshDocuments();
});
$("newChat").addEventListener("click", () => {
  messages.innerHTML = `<div class="welcome"><div class="welcome-icon">✦</div><h2>Ask your knowledge base</h2><p>Upload documents on the left, then ask questions about them. You can also chat generally without uploading files.</p></div>`;
});
$("chatForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = question.value.trim();
  if (!message || busy) return;
  addMessage(message, "user");
  question.value = "";
  setBusy(true);
  const pending = addMessage("Searching your documents and preparing an answer…", "assistant");
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The server could not answer.");
    pending.textContent = data.reply;
    if (data.sources?.length) {
      const sourceLine = document.createElement("div");
      sourceLine.className = "sources";
      sourceLine.textContent = "Sources: " + data.sources.join(", ");
      pending.appendChild(sourceLine);
    }
  } catch (error) {
    pending.textContent = "Error: " + error.message;
  } finally { setBusy(false); messages.scrollTop = messages.scrollHeight; }
});
document.querySelectorAll(".suggestions button").forEach(button => {
  button.addEventListener("click", () => { question.value = button.textContent; question.focus(); });
});
refreshDocuments();
