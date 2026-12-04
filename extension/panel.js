// The side panel: the same chat as the API's own page (src/ragapp/chat.html), as an extension page.
// Differences: the invite code and the study year (and the academic year it was given in) are kept in the extension's
// storage and sent with each request (the API's cookie is not sent from an extension page), and the server address is
// a setting (default: the API on this computer, over https). Another server needs its own code: it answers 401 and
// the code is asked again.
const DEFAULT_API = "https://localhost:8443";
// The only plain-http addresses allowed: the API on this computer (docker compose's 127.0.0.1:8000), where the code
// never leaves the computer. Any other server must be https: the invite code goes with every request.
const LOCAL_HTTP = ["http://localhost:8000", "http://127.0.0.1:8000"];
const $ = (id) => document.getElementById(id);
let settings = { code: "", year: "", givenIn: "", api: DEFAULT_API };  // givenIn: the academic year of `year`
let history = [];  // earlier turns, sent with each question so follow-ups can be understood; gone on "New chat"

const SUGGESTIONS = [
  ["Which week are we in?", "the calendar"],
  ["What is due this week?", "deadlines"],
  ["When does the next block start?", "the calendar"],
  ["Is using ChatGPT allowed for assignments?", "rules"],
];

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;  // text, never HTML: answers can contain anything
  return node;
}

function show() {
  $("ask-code").hidden = Boolean(settings.code);
  if (!settings.code) {
    for (const id of ["ask-year", "ask", "new", "where", "empty"]) $(id).hidden = true;
    $("code").focus();
    return;
  }
  const asking = !settings.year;
  $("ask-year").hidden = !asking;
  $("ask").hidden = asking;
  $("new").hidden = asking;
  $("where").hidden = asking;
  if (!asking && !$("where").textContent) $("where").textContent = settings.year.replace("Year", "Year ");
  $("empty").hidden = asking || $("log").querySelector(".turn-q") !== null;
  if (!asking) $("question").focus();
}

// The academic year now ("2026-27"), from the API's calendar. Saved with the study year and sent with each question,
// so the API can say (409) when a new academic year has started and the year must be asked again, as the web page does.
// "" when the API cannot be reached: the year then counts as this academic year's.
async function academicYear(api = settings.api) {
  try {
    return (await (await fetch(`${api}/profile`, { headers: { "X-Invite-Code": settings.code } })).json()).academic_year || "";
  } catch {
    return "";
  }
}

// The code is checked once (POST /invite-code) and then kept, and sent as X-Invite-Code with every request.
function codeError(message) {
  $("code-error").hidden = !message;
  $("code-error").textContent = message ? `Error: ${message}` : "";
  $("code").focus();
}

async function sendCode(event) {
  event.preventDefault();
  const code = $("code").value.trim();
  if (!code) return codeError("Enter your invite code.");
  let response;
  try {
    response = await fetch(`${settings.api}/invite-code`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }),
    });
  } catch {
    return codeError(`Your code could not be checked. Is the API running at ${settings.api}?`);
  }
  if (!response.ok) {
    const detail = await response.json().then((body) => body.detail, () => null);
    return codeError(typeof detail === "string" ? detail
      : `Your code could not be checked (the server answered ${response.status}). Please try again.`);
  }
  $("code").value = "";
  codeError("");
  await saveSettings({ code });
}

// Sign out in this browser (a shared computer): the invite code is removed from the extension's storage, the chat is
// cleared and the code is asked again. The code itself stays valid, to sign in again. (No confirm dialog: the button is
// inside the settings, which already takes a deliberate click.)
async function signOut() {
  $("settings").hidden = true;
  newChat();
  await saveSettings({ code: "" });
}

async function saveYear(year) {
  await saveSettings({ year, givenIn: await academicYear() });
}

async function saveSettings(changes) {
  settings = { ...settings, ...changes };
  await chrome.storage.local.set(settings);
  $("where").textContent = "";
  show();
}

// The answer as DOM nodes: [n] becomes a link to source n, [Calendar] a small tag, **x** bold. Everything else is text.
function renderAnswer(target, text, sources) {
  target.replaceChildren();
  for (const part of text.split(/(\[\d+\]|\[Calendar\]|\*\*[^*\n]+\*\*)/)) {
    if (!part) continue;
    const cite = part.match(/^\[(\d+)\]$/);
    const source = cite && sources[Number(cite[1]) - 1];
    if (source) {
      const link = el(/^https?:\/\//.test(source.source) ? "a" : "span", "cite", cite[1]);
      if (link.tagName === "A") { link.href = source.source; link.target = "_blank"; link.rel = "noopener"; }
      link.title = source.title;
      target.append(link);
    } else if (part === "[Calendar]") {
      target.append(el("span", "cite calendar", "calendar"));
    } else if (/^\*\*.+\*\*$/.test(part)) {
      target.append(el("strong", "", part.slice(2, -2)));
    } else {
      target.append(document.createTextNode(part));
    }
  }
}

// The model is told to reply exactly "I don't know" when the passages do not answer the question.
const isDontKnow = (text) => /^\s*i don['’]t know\.?\s*$/i.test(text);

// One card per page: two passages from the same page (parts that are not next to each other) share a card, "1, 2".
function renderSources(target, sources, text) {
  if (!sources.length) return;
  const cited = new Set([...text.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])));
  const pages = new Map();
  for (const s of sources) {
    if (!pages.has(s.doc_id)) pages.set(s.doc_id, { ...s, numbers: [] });
    pages.get(s.doc_id).numbers.push(s.number);
  }
  const box = el("div", "sources");
  box.append(el("div", "sources-label", isDontKnow(text) ? "Pages searched" : "Sources"));
  const cards = el("div", "cards");
  for (const s of pages.values()) {
    const used = s.numbers.some((n) => cited.has(n));
    const card = el(/^https?:\/\//.test(s.source) ? "a" : "div", "card" + (used ? "" : " unused"));
    if (card.tagName === "A") { card.href = s.source; card.target = "_blank"; card.rel = "noopener"; }
    const info = el("span");
    info.append(el("span", "title", s.title));
    const path = s.doc_id.split("/").slice(0, -1).join(" › ");
    if (path) info.append(el("span", "where", path));
    card.append(el("span", "num", s.numbers.join(", ")), info);
    cards.append(card);
  }
  box.append(cards);
  target.append(box);
}

function status(target, label) {
  const dots = el("span", "dots");
  dots.append(el("span"), el("span"), el("span"));
  const line = el("div", "status");
  line.append(dots, document.createTextNode(label));
  target.replaceChildren(line);
}

function addTurn(q) {
  $("empty").hidden = true;
  $("log").append(el("div", "turn-q", q));
  const turn = el("div", "turn-a");
  const body = el("div", "body");
  turn.append(el("div", "mark", "S"), body);
  $("log").append(turn);
  return body;
}

const scrollDown = () => window.scrollTo({ top: document.body.scrollHeight });

async function ask(question) {
  const q = question.trim();
  if (!q) return;
  $("question").value = "";
  const body = addTurn(q);
  status(body, "Searching the course pages");
  scrollDown();
  $("send").disabled = true;
  try {
    const response = await fetch(`${settings.api}/ask/stream`, {
      method: "POST", headers: { "Content-Type": "application/json", "X-Invite-Code": settings.code },
      body: JSON.stringify({
        q, history: history.slice(-3), year: settings.year, year_given_in: settings.givenIn || undefined,
      }),
    });
    if (response.status === 401) {  // the code was revoked, or this server does not know it: ask for it
      body.replaceChildren(el("div", "text", (await response.json()).detail));
      $("question").value = q;
      await saveSettings({ code: "" });
      return;
    }
    if (response.status === 409) {  // the year was given in an earlier academic year: ask it again
      body.replaceChildren(el("div", "text", "First tell me your study year, then ask again."));
      $("question").value = q;
      $("ask-title").textContent = "A new academic year has started. Which study year are you in now?";
      await saveSettings({ year: "", givenIn: "" });
      return;
    }
    if (response.status === 429 || response.status === 503) {  // a question limit, or busy: the server says when
      body.replaceChildren(el("div", "text", (await response.json()).detail));  // not red: nothing is broken
      $("question").value = q;  // the question stays in the box, to send again without typing it
      return;
    }
    if (!response.ok) throw new Error(`the server answered ${response.status}`);
    // One JSON object per line: sources, then pieces of the answer as they are written, then done.
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    const text = el("div", "text");
    let buffer = "", answer = "", sources = [], finished = false;
    for (let read = await reader.read(); !read.done; read = await reader.read()) {
      buffer += read.value;
      const lines = buffer.split("\n");
      buffer = lines.pop();  // a line not yet complete waits for the next read
      for (const line of lines.filter(Boolean)) {
        const event = JSON.parse(line);
        if (event.type === "sources") { sources = event.sources; status(body, "Writing the answer"); }
        if (event.type === "token") {
          if (!answer) body.replaceChildren(text);
          renderAnswer(text, (answer += event.text), sources);
          scrollDown();
        }
        if (event.type === "error") throw new Error(event.message);
        if (event.type === "done") {
          finished = true;
          body.replaceChildren(text);
          if (isDontKnow(event.answer)) {  // say what it means and what to do next, not just three words
            text.textContent = "I don't know. The course pages I searched don't answer this. Try other words, or ask your lecturer.";
          } else {
            renderAnswer(text, event.answer, sources);
          }
          renderSources(body, sources, event.answer);
          history.push({ question: q, answer: event.answer });
          $("where").textContent = event.student.label;
          scrollDown();
        }
      }
    }
    // the stream ended without "done" or "error" (the connection dropped, a proxy cut it): say so, never stay silent
    if (!finished) throw new Error("the connection ended before the answer was finished");
  } catch (error) {
    const hint = error instanceof TypeError ? ` Is the API running at ${settings.api}?` : "";
    body.replaceChildren(el("div", "text error", `Something went wrong: ${error.message}.${hint}`));
  } finally {
    $("send").disabled = false;
    $("question").focus();
  }
}

function newChat() {
  history = [];
  $("log").querySelectorAll(".turn-q, .turn-a").forEach((node) => node.remove());
  $("empty").hidden = false;
  $("question").focus();
}

function apiError(message) {
  $("set-api-error").hidden = !message;
  $("set-api-error").textContent = message ? `Error: ${message}` : "";
  if (message) $("set-api").focus();
}

async function saveFromForm() {
  const api = $("set-api").value.trim().replace(/\/+$/, "") || DEFAULT_API;
  let url;
  try {
    url = new URL(api);
  } catch {
    return apiError("Enter a server address, like https://study.example.com.");
  }
  const origin = url.origin;
  if (url.protocol !== "https:" && !LOCAL_HTTP.includes(origin)) {
    return apiError("Enter a server address that starts with https://. Your invite code is sent with every request.");
  }
  apiError("");
  // Another server needs permission to call it (asked once, for that address only); this computer is allowed already.
  if (![DEFAULT_API, ...LOCAL_HTTP].includes(origin)) {
    const granted = await chrome.permissions.request({ origins: [`${origin}/*`] });
    if (!granted) return;
  }
  await saveSettings({ year: $("set-year").value, givenIn: await academicYear(api), api });
  $("settings").hidden = true;
}

for (const [question, topic] of SUGGESTIONS) {
  const chip = el("button", "chip", question);
  chip.type = "button";
  chip.append(el("small", "", topic));
  chip.addEventListener("click", () => ask(question));
  $("chips").append(chip);
}
document.querySelectorAll(".year").forEach((b) => b.addEventListener("click", () => saveYear(b.dataset.year)));
$("new").addEventListener("click", newChat);
$("gear").addEventListener("click", () => {
  $("set-year").value = settings.year || "Year2";
  $("set-api").value = settings.api;
  apiError("");
  $("settings").hidden = !$("settings").hidden;
});
$("save").addEventListener("click", saveFromForm);
$("sign-out").addEventListener("click", signOut);
$("code-form").addEventListener("submit", sendCode);
$("ask").addEventListener("submit", (event) => { event.preventDefault(); ask($("question").value); });

chrome.storage.local.get({ code: "", year: "", givenIn: "", api: DEFAULT_API }).then(async (saved) => {
  settings = saved;
  await chrome.storage.local.remove("client");  // the id older versions kept: the invite code replaced it
  if (settings.code && settings.year && !settings.givenIn) {  // saved before the academic year was kept: count it as this one's
    settings.givenIn = await academicYear();
    await chrome.storage.local.set({ givenIn: settings.givenIn });
  }
  show();
});
