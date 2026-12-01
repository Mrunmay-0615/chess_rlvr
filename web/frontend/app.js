// Crisp Staunton-style inline SVG chess pieces (no blurry fonts or broken Unicode alignment)
function pieceSVG(code) {
  const isW = code === code.toUpperCase();
  const fill = isW ? "#ffffff" : "#1c1c1c";
  const stroke = isW ? "#1c1c1c" : "#000000";
  const detail = isW ? "#1c1c1c" : "#e5e5e5";
  const type = code.toLowerCase();

  const shapes = {
    p: `<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="${fill}" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round"/>`,
    r: `<g fill="${fill}" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/>
          <path d="M34 14l-3 3H14l-3-3"/>
          <path d="M31 17v12.5H14V17"/>
          <path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/>
          <path d="M11 14h23" fill="none" stroke="${detail}" stroke-width="1.2"/>
        </g>`,
    n: `<g fill="${fill}" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/>
          <path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/>
          <circle cx="15" cy="15.5" r="1.1" fill="${detail}" stroke="none"/>
        </g>`,
    b: `<g fill="${fill}" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/>
          <path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/>
          <circle cx="22.5" cy="8" r="2.5"/>
          <path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none" stroke="${detail}" stroke-width="1.4"/>
        </g>`,
    q: `<g fill="${fill}" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="6" cy="12" r="2.2"/><circle cx="14" cy="9" r="2.2"/><circle cx="22.5" cy="8" r="2.2"/><circle cx="31" cy="9" r="2.2"/><circle cx="39" cy="12" r="2.2"/>
          <path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/>
          <path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/>
          <path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none" stroke="${detail}" stroke-width="1.2"/>
        </g>`,
    k: `<g fill="${fill}" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M22.5 11.63V6M20 8h5" fill="none"/>
          <path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/>
          <path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/>
          <path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none" stroke="${detail}" stroke-width="1.2"/>
        </g>`,
  };
  return `<svg viewBox="0 0 45 45" class="piece-svg">${shapes[type]}</svg>`;
}

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const PIECE_VALUES = { p: 1, n: 3, b: 3, r: 5, q: 9 };
const START_COUNTS = { P: 8, N: 2, B: 2, R: 2, Q: 1, p: 8, n: 2, b: 2, r: 2, q: 1 };
const CAPTURE_GLYPHS = { q: "♛", r: "♜", b: "♝", n: "♞", p: "♟", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙" };

const state = {
  mode: "play",
  userColor: "w",
  fen: START_FEN,
  fenHistory: [START_FEN],
  sanHistory: [],
  legalMoves: [],
  inCheck: false,
  selectedSq: null,
  lastMove: null,
  lastTopMoveUci: null,
  flipped: false,
  aiRunning: false,
  aiTimer: null,
  busy: false,
  soundOn: true,
  agents: [],
  drag: null, // { fromSq, piece, startX, startY, active }
};

const boardEl = document.getElementById("chessboard");
const arrowsSvg = document.getElementById("board-arrows");
const dragGhost = document.getElementById("drag-ghost");
const statusPill = document.getElementById("status-pill");
const moveHistoryEl = document.getElementById("move-history");

// Subtle Web Audio synthesizer for move/capture/check sounds
let audioCtx = null;
function playSound(type) {
  if (!state.soundOn) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    const now = audioCtx.currentTime;
    if (type === "capture") {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(220, now);
      osc.frequency.exponentialRampToValueAtTime(90, now + 0.09);
      gain.gain.setValueAtTime(0.18, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.1);
    } else if (type === "check") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(320, now + 0.14);
      gain.gain.setValueAtTime(0.16, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.15);
    } else {
      osc.type = "sine";
      osc.frequency.setValueAtTime(300, now);
      osc.frequency.exponentialRampToValueAtTime(140, now + 0.06);
      gain.gain.setValueAtTime(0.12, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
    }
    osc.start(now);
    osc.stop(now + 0.16);
  } catch (_) {}
}

async function api(path, body = null, timeoutMs = 10000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const opts = body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal: controller.signal,
        }
      : { method: "GET", signal: controller.signal };
    const res = await fetch(path, opts);
    if (!res.ok) throw new Error(await res.text());
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

function parseFenBoard(fen) {
  const rows = fen.split(" ")[0].split("/");
  const grid = {};
  const files = "abcdefgh";
  for (let r = 0; r < 8; r++) {
    let f = 0;
    for (const ch of rows[r]) {
      if (ch >= "1" && ch <= "8") f += parseInt(ch, 10);
      else { grid[files[f] + (8 - r)] = ch; f++; }
    }
  }
  return grid;
}

function updatePlayerBars() {
  const grid = parseFenBoard(state.fen);
  const counts = {};
  for (const p of Object.values(grid)) counts[p] = (counts[p] || 0) + 1;

  // Pieces captured by White (missing Black pieces) and by Black (missing White pieces)
  const capByWhite = [];
  const capByBlack = [];
  let whiteMat = 0, blackMat = 0;

  for (const t of ["q", "r", "b", "n", "p"]) {
    const missingB = (START_COUNTS[t] || 0) - (counts[t] || 0);
    for (let i = 0; i < missingB; i++) capByWhite.push(CAPTURE_GLYPHS[t]);
    const missingW = (START_COUNTS[t.toUpperCase()] || 0) - (counts[t.toUpperCase()] || 0);
    for (let i = 0; i < missingW; i++) capByBlack.push(CAPTURE_GLYPHS[t.toUpperCase()]);
    whiteMat += (counts[t.toUpperCase()] || 0) * PIECE_VALUES[t];
    blackMat += (counts[t] || 0) * PIECE_VALUES[t];
  }

  const diff = whiteMat - blackMat;
  const whiteStr = capByWhite.join("") + (diff > 0 ? ` +${diff}` : "");
  const blackStr = capByBlack.join("") + (diff < 0 ? ` +${-diff}` : "");

  const topIsWhite = state.flipped;
  document.getElementById("top-captured").textContent = topIsWhite ? whiteStr : blackStr;
  document.getElementById("bottom-captured").textContent = topIsWhite ? blackStr : whiteStr;

  if (state.mode === "play") {
    const agentName = document.getElementById("play-agent").value || "Agent";
    const userIsBottom = (state.userColor === "w" && !state.flipped) || (state.userColor === "b" && state.flipped);
    document.getElementById("bottom-name").textContent = userIsBottom ? "You" : agentName;
    document.getElementById("bottom-avatar").textContent = userIsBottom ? "👤" : "🤖";
    document.getElementById("top-name").textContent = userIsBottom ? agentName : "You";
    document.getElementById("top-avatar").textContent = userIsBottom ? "🤖" : "👤";
  } else {
    const wAgent = document.getElementById("white-agent").value || "White";
    const bAgent = document.getElementById("black-agent").value || "Black";
    document.getElementById("bottom-name").textContent = state.flipped ? `${bAgent} (Black)` : `${wAgent} (White)`;
    document.getElementById("top-name").textContent = state.flipped ? `${wAgent} (White)` : `${bAgent} (Black)`;
    document.getElementById("bottom-avatar").textContent = "🤖";
    document.getElementById("top-avatar").textContent = "🤖";
  }
}

function sqToCenter(sq) {
  const fIdx = sq.charCodeAt(0) - 97;
  const rIdx = parseInt(sq[1], 10) - 1;
  const col = state.flipped ? 7 - fIdx : fIdx;
  const row = state.flipped ? rIdx : 7 - rIdx;
  return { x: col * 100 + 50, y: row * 100 + 50 };
}

function renderArrows() {
  arrowsSvg.innerHTML = "";
  if (!document.getElementById("toggle-arrows").checked || !state.lastTopMoveUci) return;
  const from = state.lastTopMoveUci.slice(0, 2);
  const to = state.lastTopMoveUci.slice(2, 4);
  const a = sqToCenter(from);
  const b = sqToCenter(to);
  const dx = b.x - a.x, dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len < 1) return;
  const ux = dx / len, uy = dy / len;
  const endX = b.x - ux * 22, endY = b.y - uy * 22;

  arrowsSvg.innerHTML = `
    <defs>
      <marker id="arrowhead" markerWidth="4" markerHeight="4" refX="2.5" refY="2" orient="auto">
        <polygon points="0 0, 4 2, 0 4" fill="rgba(56, 147, 232, 0.8)" />
      </marker>
    </defs>
    <line x1="${a.x}" y1="${a.y}" x2="${endX}" y2="${endY}"
          stroke="rgba(56, 147, 232, 0.72)" stroke-width="14" stroke-linecap="round"
          marker-end="url(#arrowhead)" />
  `;
}

function updateSelectionUI() {
  const grid = parseFenBoard(state.fen);
  const activeFrom = state.drag?.fromSq || state.selectedSq;
  const legalTargets = new Set();
  if (activeFrom) {
    for (const m of state.legalMoves) {
      if (m.from === activeFrom) legalTargets.add(m.to);
    }
  }

  boardEl.querySelectorAll(".square").forEach((div) => {
    const sq = div.dataset.sq;
    div.classList.toggle("selected", activeFrom === sq);
    div.classList.toggle("legal-dot", legalTargets.has(sq) && !grid[sq]);
    div.classList.toggle("legal-capture", legalTargets.has(sq) && !!grid[sq]);
    const svg = div.querySelector(".piece-svg");
    if (svg) {
      svg.classList.toggle("dragging-src", !!(state.drag?.active && state.drag.fromSq === sq));
    }
  });
}

function renderBoard() {
  boardEl.innerHTML = "";
  const grid = parseFenBoard(state.fen);
  const turn = state.fen.split(" ")[1];
  const files = state.flipped ? ["h","g","f","e","d","c","b","a"] : ["a","b","c","d","e","f","g","h"];
  const ranks = state.flipped ? [1,2,3,4,5,6,7,8] : [8,7,6,5,4,3,2,1];

  for (let ri = 0; ri < 8; ri++) {
    for (let fi = 0; fi < 8; fi++) {
      const r = ranks[ri];
      const f = files[fi];
      const sq = f + r;
      const isLight = (f.charCodeAt(0) + r) % 2 === 1;

      const div = document.createElement("div");
      div.className = `square ${isLight ? "light" : "dark"}`;
      div.dataset.sq = sq;

      if (state.lastMove && (state.lastMove.from === sq || state.lastMove.to === sq)) {
        div.classList.add("last-move");
      }
      if (state.inCheck && grid[sq] === (turn === "w" ? "K" : "k")) {
        div.classList.add("in-check");
      }

      if (fi === 0) {
        const cr = document.createElement("span");
        cr.className = "coord coord-rank";
        cr.textContent = r;
        div.appendChild(cr);
      }
      if (ri === 7) {
        const cf = document.createElement("span");
        cf.className = "coord coord-file";
        cf.textContent = f;
        div.appendChild(cf);
      }

      if (grid[sq]) {
        div.insertAdjacentHTML("beforeend", pieceSVG(grid[sq]));
      }

      boardEl.appendChild(div);
    }
  }

  updateSelectionUI();
  renderArrows();
  updatePlayerBars();
}

function canHumanInteract() {
  if (state.mode !== "play" || state.busy) return false;
  return state.fen.split(" ")[1] === state.userColor;
}

function squareFromPoint(clientX, clientY) {
  const rect = boardEl.getBoundingClientRect();
  if (
    clientX < rect.left || clientX > rect.right ||
    clientY < rect.top || clientY > rect.bottom
  ) {
    return null;
  }
  const col = Math.min(7, Math.max(0, Math.floor(((clientX - rect.left) / rect.width) * 8)));
  const row = Math.min(7, Math.max(0, Math.floor(((clientY - rect.top) / rect.height) * 8)));
  const files = state.flipped ? ["h","g","f","e","d","c","b","a"] : ["a","b","c","d","e","f","g","h"];
  const ranks = state.flipped ? [1,2,3,4,5,6,7,8] : [8,7,6,5,4,3,2,1];
  return files[col] + ranks[row];
}

boardEl.addEventListener("pointerdown", (e) => {
  if (!canHumanInteract() || e.button !== 0) return;
  const sq = squareFromPoint(e.clientX, e.clientY);
  if (!sq) return;

  // If clicking a legal destination of the currently selected square, execute move
  if (state.selectedSq) {
    const candidates = state.legalMoves.filter((m) => m.from === state.selectedSq && m.to === sq);
    if (candidates.length > 0) {
      const from = state.selectedSq;
      state.selectedSq = null;
      state.drag = null;
      updateSelectionUI();
      attemptMove(from, sq, candidates);
      return;
    }
  }

  const grid = parseFenBoard(state.fen);
  const piece = grid[sq];
  const hasMoves = state.legalMoves.some((m) => m.from === sq);
  if (piece && hasMoves) {
    e.preventDefault();
    state.selectedSq = sq;
    state.drag = { fromSq: sq, piece, startX: e.clientX, startY: e.clientY, active: false };
    updateSelectionUI();
  } else {
    state.selectedSq = null;
    updateSelectionUI();
  }
});

window.addEventListener("pointermove", (e) => {
  if (!state.drag) return;
  const dist = Math.hypot(e.clientX - state.drag.startX, e.clientY - state.drag.startY);
  if (!state.drag.active && dist > 4) {
    state.drag.active = true;
    dragGhost.innerHTML = pieceSVG(state.drag.piece);
    dragGhost.classList.remove("hidden");
    updateSelectionUI();
  }
  if (state.drag.active) {
    dragGhost.style.left = `${e.clientX}px`;
    dragGhost.style.top = `${e.clientY}px`;
    const hoverSq = squareFromPoint(e.clientX, e.clientY);
    boardEl.querySelectorAll(".square.drag-over").forEach((el) => el.classList.remove("drag-over"));
    if (hoverSq) {
      const el = boardEl.querySelector(`.square[data-sq="${hoverSq}"]`);
      if (el) el.classList.add("drag-over");
    }
  }
});

function clearDragState() {
  if (!state.drag) return;
  state.drag = null;
  dragGhost.classList.add("hidden");
  boardEl.querySelectorAll(".square.drag-over").forEach((el) => el.classList.remove("drag-over"));
  updateSelectionUI();
}

window.addEventListener("pointercancel", clearDragState);
window.addEventListener("blur", clearDragState);
boardEl.addEventListener("dragstart", (e) => e.preventDefault());

window.addEventListener("pointerup", (e) => {
  if (!state.drag) return;
  const drag = state.drag;
  state.drag = null;
  dragGhost.classList.add("hidden");
  boardEl.querySelectorAll(".square.drag-over").forEach((el) => el.classList.remove("drag-over"));

  if (drag.active) {
    const toSq = squareFromPoint(e.clientX, e.clientY);
    if (toSq && toSq !== drag.fromSq) {
      const candidates = state.legalMoves.filter((m) => m.from === drag.fromSq && m.to === toSq);
      if (candidates.length > 0) {
        state.selectedSq = null;
        updateSelectionUI();
        attemptMove(drag.fromSq, toSq, candidates);
        return;
      }
    }
    state.selectedSq = null;
    updateSelectionUI();
  }
});

function attemptMove(fromSq, toSq, candidates) {
  if (candidates.length > 1 && candidates.some((m) => m.promotion)) {
    showPromotionPicker(candidates);
  } else {
    playHumanMove(candidates[0].uci);
  }
}

function showPromotionPicker(candidates) {
  const modal = document.getElementById("promo-modal");
  const wrap = document.getElementById("promo-choices");
  wrap.innerHTML = "";
  const isW = state.userColor === "w";
  for (const p of ["q", "r", "b", "n"]) {
    const move = candidates.find((m) => m.promotion === p);
    if (!move) continue;
    const btn = document.createElement("button");
    btn.className = "promo-btn";
    btn.innerHTML = pieceSVG(isW ? p.toUpperCase() : p);
    btn.addEventListener("click", () => {
      modal.classList.add("hidden");
      playHumanMove(move.uci);
    });
    wrap.appendChild(btn);
  }
  modal.classList.remove("hidden");
}

function renderMoveHistory() {
  let html = "";
  for (let i = 0; i < state.sanHistory.length; i += 2) {
    const num = Math.floor(i / 2) + 1;
    const w = state.sanHistory[i] || "";
    const b = state.sanHistory[i + 1] || "";
    const wLatest = i === state.sanHistory.length - 1 ? "latest" : "";
    const bLatest = i + 1 === state.sanHistory.length - 1 ? "latest" : "";
    html += `
      <div class="move-row">
        <span class="move-num">${num}.</span>
        <span class="move-ply ${wLatest}">${w}</span>
        <span class="move-ply ${bLatest}">${b}</span>
      </div>`;
  }
  moveHistoryEl.innerHTML = html || '<p class="muted" style="padding:8px">No moves yet — drag or click a piece to start.</p>';
  moveHistoryEl.scrollTop = moveHistoryEl.scrollHeight;
  document.getElementById("ply-count").textContent = `${state.sanHistory.length} plies`;
}

function updateInspector(data) {
  if (!data.top_moves) return;
  document.getElementById("insp-agent").textContent = data.agent || "—";
  document.getElementById("insp-entropy").textContent = data.entropy != null ? data.entropy.toFixed(2) : "—";
  document.getElementById("insp-value").textContent = data.value != null ? data.value.toFixed(2) : "N/A";
  document.getElementById("latency-badge").textContent = `${data.latency_ms} ms`;

  if (data.value != null) {
    const prevTurn = data.turn === "w" ? "b" : "w";
    const whiteVal = prevTurn === "w" ? data.value : -data.value;
    const pct = Math.max(5, Math.min(95, ((whiteVal + 1) / 2) * 100));
    document.getElementById("eval-bar-white").style.height = `${pct}%`;
    document.getElementById("eval-score").textContent = `${whiteVal >= 0 ? "+" : ""}${whiteVal.toFixed(1)}`;
  }

  state.lastTopMoveUci = data.top_moves[0]?.uci || null;

  const list = document.getElementById("top-moves-list");
  list.innerHTML = "";
  for (const tm of data.top_moves) {
    const pct = Math.round(tm.prob * 100);
    const row = document.createElement("div");
    row.className = "move-bar-row";
    row.innerHTML = `
      <span class="move-bar-san">${tm.san}</span>
      <div class="move-bar-track"><div class="move-bar-fill" style="width:${Math.max(2, pct)}%"></div></div>
      <span class="move-bar-pct">${pct}%</span>
    `;
    list.appendChild(row);
  }
}

function updateStatus(data) {
  state.inCheck = !!data.in_check;
  if (data.game_over) {
    statusPill.textContent = `Game Over · ${data.result} (${data.termination || "Draw"})`;
    stopAiMatch();
  } else {
    const turnStr = data.turn === "w" ? "White" : "Black";
    statusPill.textContent = `${turnStr} to move${data.in_check ? " · Check!" : ""}`;
  }
}

async function syncLegalMoves() {
  const data = await api("/api/legal_moves", { fen: state.fen });
  state.legalMoves = data.legal_moves;
  updateStatus(data);
  renderBoard();
}

async function playHumanMove(uci) {
  state.busy = true;
  const prevFen = state.fen;
  const prevLastMove = state.lastMove;
  try {
    const data = await api("/api/apply_move", { fen: state.fen, uci });
    state.fen = data.fen;
    state.fenHistory.push(data.fen);
    state.sanHistory.push(data.played_san);
    state.legalMoves = data.legal_moves;
    state.lastMove = { from: uci.slice(0, 2), to: uci.slice(2, 4) };
    state.lastTopMoveUci = null;
    updateStatus(data);
    playSound(data.in_check ? "check" : data.played_san.includes("x") ? "capture" : "move");
    renderBoard();
    renderMoveHistory();

    if (!data.game_over) {
      document.getElementById("top-turn-dot").classList.remove("hidden");
      const agent = document.getElementById("play-agent").value;
      const temp = parseFloat(document.getElementById("play-temp").value);
      try {
        await triggerAgentMove(agent, temp);
      } catch (firstErr) {
        console.warn("Agent move failed, retrying once...", firstErr);
        await triggerAgentMove(agent, temp);
      }
    }
  } catch (err) {
    console.error("Move error:", err);
    // Roll back so the board is never stuck on the opponent's turn
    if (state.fen !== prevFen) {
      state.fenHistory.pop();
      state.sanHistory.pop();
      state.fen = prevFen;
      state.lastMove = prevLastMove;
      renderMoveHistory();
      await syncLegalMoves().catch(() => {});
    }
    statusPill.textContent = `Move timed out — please try again`;
  } finally {
    document.getElementById("top-turn-dot").classList.add("hidden");
    state.busy = false;
  }
}

async function triggerAgentMove(agentName, temperature = 0.2) {
  const mctsEl = document.getElementById("play-mcts");
  const mcts_sims = mctsEl ? parseInt(mctsEl.value, 10) || 0 : 0;
  const data = await api("/api/move", { fen: state.fen, agent: agentName, temperature, top_k: 5, mcts_sims });
  if (!data.played_uci) return data;
  state.fen = data.fen;
  state.fenHistory.push(data.fen);
  state.sanHistory.push(data.played_san);
  state.legalMoves = data.legal_moves;
  state.lastMove = { from: data.played_uci.slice(0, 2), to: data.played_uci.slice(2, 4) };
  updateStatus(data);
  updateInspector(data);
  playSound(data.in_check ? "check" : data.played_san.includes("x") ? "capture" : "move");
  renderBoard();
  renderMoveHistory();
  return data;
}

async function stepAiArena() {
  const turn = state.fen.split(" ")[1];
  const agent = turn === "w"
    ? document.getElementById("white-agent").value
    : document.getElementById("black-agent").value;
  return triggerAgentMove(agent, 0.2);
}

function startAiMatch() {
  if (state.aiRunning) return;
  state.aiRunning = true;
  const loop = async () => {
    if (!state.aiRunning) return;
    const data = await stepAiArena();
    if (data && !data.game_over && state.aiRunning) {
      const delay = parseInt(document.getElementById("arena-speed").value, 10);
      state.aiTimer = setTimeout(loop, delay);
    } else {
      state.aiRunning = false;
    }
  };
  loop();
}

function stopAiMatch() {
  state.aiRunning = false;
  if (state.aiTimer) clearTimeout(state.aiTimer);
}

async function resetGame() {
  stopAiMatch();
  state.busy = false;
  document.getElementById("top-turn-dot").classList.add("hidden");
  state.fen = START_FEN;
  state.fenHistory = [START_FEN];
  state.sanHistory = [];
  state.selectedSq = null;
  state.lastMove = null;
  state.lastTopMoveUci = null;
  state.inCheck = false;
  renderMoveHistory();
  try {
    await syncLegalMoves();

    if (state.mode === "play" && state.userColor === "b") {
      state.flipped = true;
      renderBoard();
      await triggerAgentMove(
        document.getElementById("play-agent").value,
        parseFloat(document.getElementById("play-temp").value)
      );
    } else if (state.mode === "play") {
      state.flipped = false;
      renderBoard();
    }
  } catch (err) {
    console.error("Reset error:", err);
    statusPill.textContent = `Error: ${err.message || "Server unreachable"}`;
  }
}

function drawLineChart(canvasId, seriesMap, yKey, yLabel) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const colors = { PPO: "#f59e0b", GRPO: "#38bdf8", DAPO: "#84cc16", SFT: "#a78bfa" };
  const pad = { l: 46, r: 16, t: 22, b: 30 };

  let maxX = 1, minY = Infinity, maxY = -Infinity;
  const entries = Object.entries(seriesMap).filter(([, rows]) => Array.isArray(rows) && rows.length > 0);
  if (entries.length === 0) {
    ctx.fillStyle = "#9b9890";
    ctx.font = "13px sans-serif";
    ctx.fillText(`No ${yLabel} metrics found yet in checkpoints/`, 24, H / 2);
    return;
  }

  for (const [, rows] of entries) {
    for (const r of rows) {
      if (r[yKey] == null) continue;
      maxX = Math.max(maxX, r.step ?? r.epoch ?? 1);
      minY = Math.min(minY, r[yKey]);
      maxY = Math.max(maxY, r[yKey]);
    }
  }
  if (!isFinite(minY)) return;
  if (maxY - minY < 1e-6) { maxY += 1; minY -= 1; }

  ctx.strokeStyle = "#363430";
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  let legendX = pad.l + 8;
  for (const [name, rows] of entries) {
    const pts = rows.filter((r) => r[yKey] != null);
    if (pts.length === 0) continue;
    ctx.strokeStyle = colors[name] || "#e2e8f0";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    pts.forEach((r, idx) => {
      const x = pad.l + ((r.step ?? r.epoch ?? idx) / maxX) * (W - pad.l - pad.r);
      const y = H - pad.b - ((r[yKey] - minY) / (maxY - minY)) * (H - pad.t - pad.b);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = colors[name] || "#e2e8f0";
    ctx.font = "12px sans-serif";
    ctx.fillText(name, legendX, pad.t + 10);
    legendX += 58;
  }
}

async function loadDashboard() {
  const data = await api("/api/leaderboard");
  const wrap = document.getElementById("leaderboard-table-wrap");
  const lb = data.arena && data.arena.leaderboard;
  if (lb && lb.length > 0) {
    let rows = lb.map((r, i) => `
      <tr>
        <td>#${i + 1}</td>
        <td><strong>${r.agent}</strong></td>
        <td>${r.elo}</td>
        <td>${r.wins}-${r.draws}-${r.losses}</td>
        <td>${r.score_pct}%</td>
      </tr>
    `).join("");
    wrap.innerHTML = `
      <table>
        <thead><tr><th>Rank</th><th>Agent</th><th>ELO</th><th>W-D-L</th><th>Score %</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }
  drawLineChart("chart-solve", data.training_curves || {}, "eval_solve_rate", "Puzzle Solve Rate");
  drawLineChart("chart-entropy", data.training_curves || {}, "entropy", "Policy Entropy");
}

async function init() {
  const modelsData = await api("/api/models");
  state.agents = modelsData.agents;
  const selects = ["play-agent", "white-agent", "black-agent"].map((id) => document.getElementById(id));
  for (const sel of selects) {
    sel.innerHTML = "";
    for (const a of state.agents) {
      const opt = document.createElement("option");
      opt.value = a.name;
      opt.textContent = `${a.name} (${(a.params / 1e6).toFixed(1)}M)`;
      sel.appendChild(opt);
    }
  }
  if (state.agents.length > 1) document.getElementById("black-agent").selectedIndex = 1;

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.tab;
      stopAiMatch();

      const isDash = state.mode === "dashboard";
      document.getElementById("board-section").classList.toggle("hidden", isDash);
      document.getElementById("dashboard-section").classList.toggle("hidden", !isDash);
      document.getElementById("play-controls").classList.toggle("hidden", state.mode !== "play");
      document.getElementById("arena-controls").classList.toggle("hidden", state.mode !== "arena");
      if (isDash) loadDashboard();
      else updatePlayerBars();
    });
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.userColor = btn.dataset.color;
      resetGame();
    });
  });

  document.getElementById("board-theme").addEventListener("change", (e) => {
    boardEl.className = `chessboard theme-${e.target.value}`;
  });
  document.getElementById("btn-sound").addEventListener("click", (e) => {
    state.soundOn = !state.soundOn;
    e.target.textContent = state.soundOn ? "🔊" : "🔇";
  });
  document.getElementById("toggle-arrows").addEventListener("change", renderArrows);
  document.getElementById("play-agent").addEventListener("change", updatePlayerBars);
  document.getElementById("white-agent").addEventListener("change", updatePlayerBars);
  document.getElementById("black-agent").addEventListener("change", updatePlayerBars);

  document.getElementById("play-temp").addEventListener("input", (e) => {
    document.getElementById("play-temp-val").textContent = parseFloat(e.target.value).toFixed(2);
  });
  document.getElementById("arena-speed").addEventListener("input", (e) => {
    document.getElementById("arena-speed-val").textContent = `${e.target.value} ms`;
  });

  document.getElementById("btn-new").addEventListener("click", () => resetGame());
  document.getElementById("btn-flip").addEventListener("click", () => {
    state.flipped = !state.flipped;
    renderBoard();
  });
  document.getElementById("btn-undo").addEventListener("click", async () => {
    stopAiMatch();
    const popCount = state.mode === "play" && state.fenHistory.length >= 3 ? 2 : 1;
    if (state.fenHistory.length > popCount) {
      for (let i = 0; i < popCount; i++) {
        state.fenHistory.pop();
        state.sanHistory.pop();
      }
      state.fen = state.fenHistory[state.fenHistory.length - 1];
      state.lastMove = null;
      state.lastTopMoveUci = null;
      renderMoveHistory();
      await syncLegalMoves();
    }
  });
  document.getElementById("btn-ai-start").addEventListener("click", startAiMatch);
  document.getElementById("btn-ai-pause").addEventListener("click", stopAiMatch);
  document.getElementById("btn-ai-step").addEventListener("click", stepAiArena);

  await syncLegalMoves();
  renderMoveHistory();
}

init();
