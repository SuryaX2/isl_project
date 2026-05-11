// ── State ──────────────────────────────────────────────────────────────────
let ws = null;
let cameraOn = false;
let lastSentence = "";
let lastPartial = ""; // tracks last partial word sent to Gemini
let suggTimeout = null;
let flashTimeout = null;

// ── Camera toggle ──────────────────────────────────────────────────────────
async function toggleCamera() {
  const btn = document.getElementById("toggleBtn");
  const label = document.getElementById("toggleLabel");

  if (!cameraOn) {
    await fetch("/api/start");
    cameraOn = true;
    btn.classList.add("active");
    label.textContent = "Stop Camera";

    document.getElementById("camFeed").src = "/video_feed";
    document.getElementById("camFeed").style.display = "block";
    document.getElementById("camPlaceholder").style.display = "none";
    document.getElementById("videoStats").style.display = "flex";

    connectWS();
  } else {
    await fetch("/api/stop");
    cameraOn = false;
    btn.classList.remove("active");
    label.textContent = "Start Camera";

    document.getElementById("camFeed").src = "";
    document.getElementById("camFeed").style.display = "none";
    document.getElementById("camPlaceholder").style.display = "flex";
    document.getElementById("videoStats").style.display = "none";

    if (ws) {
      ws.close();
      ws = null;
    }
  }
}

// ── WebSocket ──────────────────────────────────────────────────────────────
function connectWS() {
  ws = new WebSocket(`ws://${location.host}/ws`);

  ws.onmessage = (e) => {
    const d = JSON.parse(e.data);
    updateUI(d);
  };

  ws.onclose = () => {
    if (cameraOn) setTimeout(connectWS, 500);
  };
}

// ── UI update from WS data ─────────────────────────────────────────────────
function updateUI(d) {
  const charBox = document.getElementById("predCharBox");
  charBox.textContent = d.pred_char || "—";
  charBox.style.color = d.confidence >= 70 ? "var(--accent)" : "var(--muted)";

  const fill = document.getElementById("confFill");
  fill.style.width = d.confidence + "%";
  fill.classList.toggle("low", d.confidence < 70);
  document.getElementById("confVal").textContent = d.confidence;
  document.getElementById("confText").textContent =
    `Confidence: ${d.confidence}%`;

  const stab = (d.stable_count / d.lock_frames) * 100;
  document.getElementById("stabilityFill").style.width =
    Math.min(stab, 100) + "%";
  document.getElementById("stabilityText").textContent =
    `Lock-in: ${d.stable_count}/${d.lock_frames}`;

  document.getElementById("hand0").classList.toggle("active", d.num_hands >= 1);
  document.getElementById("hand1").classList.toggle("active", d.num_hands >= 2);
  document.getElementById("handsLabel").textContent =
    `${d.num_hands} hand${d.num_hands !== 1 ? "s" : ""}`;

  document.getElementById("fpsVal").textContent = d.fps;

  if (d.sentence !== lastSentence) {
    const box = document.getElementById("resultBox");
    box.innerHTML = d.sentence + '<span class="cursor"></span>';
    lastSentence = d.sentence;

    const clean = d.sentence.trim();
    document.getElementById("charCountVal").textContent = clean.replace(
      /\s/g,
      "",
    ).length;
    document.getElementById("wordCountVal").textContent = clean
      ? clean.split(/\s+/).filter(Boolean).length
      : 0;

    // Only trigger autocomplete if the last partial WORD changed,
    // not on every sentence update. This prevents calling Gemini for
    // every letter (e.g. H → HE → HEL → HELL → HELLO = 5 calls vs 1).
    const newPartial = d.sentence.trim().split(/\s+/).pop() || "";
    if (newPartial !== lastPartial && newPartial.length >= 3) {
      lastPartial = newPartial;
      clearTimeout(suggTimeout);
      suggTimeout = setTimeout(() => fetchSuggestions(d.sentence), 2500);
    }
  }

  document.getElementById("spmVal").textContent = d.spm;
  if (d.flash) triggerFlash();
}

function triggerFlash() {
  const wrap = document.getElementById("videoWrap");
  wrap.classList.add("flash");
  clearTimeout(flashTimeout);
  flashTimeout = setTimeout(() => wrap.classList.remove("flash"), 500);
}

// ── Controls ───────────────────────────────────────────────────────────────
async function sendAction(action) {
  const res = await fetch("/api/action", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  const data = await res.json();
  const box = document.getElementById("resultBox");
  box.innerHTML = data.sentence + '<span class="cursor"></span>';
  lastSentence = data.sentence;
  document.getElementById("charCountVal").textContent = data.sentence.replace(
    /\s/g,
    "",
  ).length;
  document.getElementById("wordCountVal").textContent = data.sentence.trim()
    ? data.sentence.trim().split(/\s+/).filter(Boolean).length
    : 0;
  lastPartial = ""; // reset so next sign triggers fresh lookup
  clearTimeout(suggTimeout);
}

function copyResult() {
  const text = lastSentence;
  if (!text) return;
  navigator.clipboard.writeText(text).then(() => {
    const btn = event.currentTarget;
    btn.textContent = "✓ Copied!";
    setTimeout(() => (btn.textContent = "⎘ Copy"), 1500);
  });
}

function speakResult() {
  const text = lastSentence.trim();
  if (!text) return;
  const utt = new SpeechSynthesisUtterance(text);
  utt.rate = 0.95;
  utt.pitch = 1.0;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utt);
}

// ── Gemini Autocomplete ────────────────────────────────────────────────────
async function fetchSuggestions(sentence) {
  const box = document.getElementById("suggestions");
  const words = sentence.trim().split(/\s+/);
  const partial = words[words.length - 1] || "";
  if (!partial || partial.length < 3) {
    box.innerHTML =
      '<span class="sugg-loading">Type 3+ letters for AI...</span>';
    return;
  }

  box.innerHTML = '<span class="sugg-loading">Thinking...</span>';

  try {
    const res = await fetch("/api/autocomplete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ partial: sentence }),
    });
    const data = await res.json();

    if (data.error) {
      box.innerHTML = `<span class="sugg-loading" style="color:var(--red)">${data.error}</span>`;
      return;
    }

    if (data.message) {
      box.innerHTML = `<span class="sugg-loading">${data.message}</span>`;
      return;
    }

    if (data.suggestions && data.suggestions.length) {
      // Use data-word attribute instead of inline onclick arg
      // to safely handle words with apostrophes (it's, don't, etc.)
      box.innerHTML = data.suggestions
        .map(
          (w) =>
            `<button class="suggestion-chip" data-word="${w.replace(/"/g, "&quot;")}">${w}</button>`,
        )
        .join("");
      box.querySelectorAll(".suggestion-chip").forEach((btn) => {
        btn.addEventListener("click", () => applySuggestion(btn.dataset.word));
      });
    } else {
      box.innerHTML = '<span class="sugg-loading">No suggestions</span>';
    }
  } catch (e) {
    box.innerHTML = '<span class="sugg-loading">Network Error</span>';
  }
}

async function applySuggestion(word) {
  // Build new sentence: replace last partial word with full suggestion + space.
  // We call set_sentence DIRECTLY — no clear() first.
  // Previously calling clear() first caused a race: WS would push "" back
  // before set_sentence completed, resetting the display.
  const words = lastSentence.trim().split(/\s+/);
  words[words.length - 1] = word;
  const newSentence = words.join(" ") + " ";

  const res = await fetch("/api/set_sentence", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sentence: newSentence }),
  });
  const data = await res.json();

  const box = document.getElementById("resultBox");
  box.innerHTML = data.sentence + '<span class="cursor"></span>';
  lastSentence = data.sentence;
  lastPartial = ""; // reset so next word gets fresh suggestions

  const charClean = data.sentence.replace(/\s/g, "");
  document.getElementById("charCountVal").textContent = charClean.length;
  document.getElementById("wordCountVal").textContent = data.sentence.trim()
    ? data.sentence.trim().split(/\s+/).filter(Boolean).length
    : 0;

  document.getElementById("suggestions").innerHTML =
    '<span class="sugg-loading">Word applied ✓</span>';
  setTimeout(() => {
    document.getElementById("suggestions").innerHTML =
      '<span class="sugg-loading">Sign to trigger autocomplete...</span>';
  }, 1500);
}

// ── Keyboard shortcuts ─────────────────────────────────────────────────────
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "Backspace") sendAction("backspace");
  else if (e.key === " ") {
    e.preventDefault();
    sendAction("space");
  } else if (e.key.toLowerCase() === "c" && !e.ctrlKey) sendAction("clear");
  else if (e.key === "Enter") speakResult();
});
