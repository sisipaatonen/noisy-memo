const dot = document.getElementById("dot");
const statusEl = document.getElementById("status");
const heardEl = document.getElementById("heard");
const memoEl = document.getElementById("memo");
const emptyEl = document.getElementById("empty");
const clearBtn = document.getElementById("clear");

let ws = null;
let reconnectDelay = 500;

function setConnected(on) {
  dot.classList.toggle("on", on);
  if (!on) statusEl.textContent = "disconnected — reconnecting…";
}

function nearBottom() {
  return memoEl.scrollHeight - memoEl.scrollTop - memoEl.clientHeight < 80;
}

function addMemo(item) {
  if (emptyEl) emptyEl.remove();
  const stick = nearBottom();
  const card = document.createElement("div");
  card.className = "card";
  const text = document.createElement("div");
  text.className = "text";
  text.textContent = item.text;
  const meta = document.createElement("div");
  meta.className = "meta";
  const src = document.createElement("span");
  src.className = "src";
  src.textContent = item.source;
  if (item.file) src.title = item.file;
  const score = document.createElement("span");
  score.className = "score";
  score.textContent = item.score;
  meta.append(src, score);
  card.append(text, meta);
  memoEl.append(card);
  if (stick) memoEl.scrollTop = memoEl.scrollHeight;
}

function addAssist(item) {
  if (emptyEl) emptyEl.remove();
  const stick = nearBottom();
  const card = document.createElement("div");
  card.className = "card assist";
  const tag = document.createElement("div");
  tag.className = "tag";
  tag.textContent = "💡 Assist";
  const text = document.createElement("div");
  text.className = "text";
  text.textContent = item.text;
  card.append(tag, text);
  memoEl.append(card);
  if (stick) memoEl.scrollTop = memoEl.scrollHeight;
}

function handle(item) {
  if (item.type === "memo") addMemo(item);
  else if (item.type === "assist") addAssist(item);
  else if (item.type === "status") statusEl.textContent = item.text;
  else if (item.type === "transcript") heardEl.textContent = "heard: " + item.text;
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { setConnected(true); reconnectDelay = 500; statusEl.textContent = "connected"; };
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => {
    setConnected(false);
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 5000);
  };
  ws.onerror = () => ws.close();
}

clearBtn.onclick = () => {
  memoEl.querySelectorAll(".card").forEach((c) => c.remove());
  if (ws && ws.readyState === WebSocket.OPEN) ws.send("clear");
};

connect();
