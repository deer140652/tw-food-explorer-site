// 網頁介面：載入資料與模型、處理搜尋／瀏覽／冰箱推薦／詳細頁。
import { Engine } from "./engine.js";
import { loadClip } from "./clip.js";
import { INGREDIENT_GROUPS } from "./ingredient_groups.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

let engine;
let encoderPromise;
let uploadedFile = null;
let currentId = null;
let currentRecipe = null;

// ---------------- 每日熱量需求 ----------------
// 衛福部「包裝食品營養標示應遵行事項」附表一，4 歲以上每日參考值；使用者改了熱量需求就等比例調整
const DV_BASE = { kcal: 2000, protein_g: 60, fat_g: 60, carb_g: 300 };
const DAILY_PRESETS = [1200, 1500, 1800, 2000, 2200, 2500, 2700];
let dailyKcal = 2000;
try { const v = +localStorage.getItem("dailyKcal"); if (v >= 800 && v <= 5000) dailyKcal = v; } catch { /* 無法存取就用預設值 */ }
const dv = (k) => DV_BASE[k] * (dailyKcal / DV_BASE.kcal);
// 瀏覽器儲存：讀不到或存不了時就只在這次使用有效
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* 忽略 */ } },
};
let bodyW = (() => { const v = +store.get("bodyWeight", 60); return v >= 25 && v <= 250 ? v : 60; })();

// 運動換算：國健署運動消耗熱量表（60 公斤運動 30 分鐘消耗的大卡）換算成「大卡／公斤／小時」
// 例：快走 30 分鐘 165 大卡 → 165 × 2 ÷ 60 = 5.5
const EXERCISE = [
  { id: "brisk", icon: "🚶", name: "快走", note: "6 km/h", rate: 5.5 },
  { id: "walk", icon: "🚶‍♀️", name: "慢走", note: "4 km/h", rate: 3.5 },
  { id: "jog", icon: "🏃", name: "慢跑", note: "8 km/h", rate: 8.2 },
  { id: "bike", icon: "🚲", name: "騎腳踏車", note: "10 km/h", rate: 4.0 },
  { id: "fastbike", icon: "🚴", name: "快騎腳踏車", note: "20 km/h", rate: 8.4 },
  { id: "swim", icon: "🏊", name: "游泳", note: "慢速", rate: 6.3 },
  { id: "rope", icon: "🤸", name: "跳繩", note: "慢速", rate: 8.4 },
  { id: "aerobic", icon: "💃", name: "有氧舞蹈", note: "", rate: 6.8 },
  { id: "yoga", icon: "🧘", name: "瑜珈", note: "", rate: 3.0 },
  { id: "badminton", icon: "🏸", name: "羽毛球", note: "", rate: 5.1 },
  { id: "tennis", icon: "🎾", name: "網球", note: "", rate: 6.6 },
  { id: "pingpong", icon: "🏓", name: "桌球", note: "", rate: 4.2 },
  { id: "skate", icon: "⛸️", name: "溜直排輪", note: "", rate: 5.1 },
  { id: "boxing", icon: "🥊", name: "拳擊", note: "", rate: 11.4 },
];
// 沒選的時候優先顯示的幾項（最常見、強度由低到高）
const EX_COMMON = ["brisk", "jog", "bike", "swim", "walk"];
const exMin = (kcal, rate) => Math.round((kcal / (rate * bodyW)) * 60);
let favEx = EXERCISE.some((e) => e.id === store.get("favExercise", "brisk")) ? store.get("favExercise", "brisk") : "brisk";
const fav = () => EXERCISE.find((e) => e.id === favEx);
// 常做的運動排第一，其餘依常見程度
const exOrdered = () => [fav(), ...EX_COMMON.filter((id) => id !== favEx).map((id) => EXERCISE.find((e) => e.id === id))];
const exFmt = (m) => (m >= 90 ? `${Math.floor(m / 60)} 小時 ${m % 60} 分` : `${m} 分鐘`);
const pctOf = (k, v) => Math.round((100 * v) / dv(k));

// ---------------- 載入 ----------------
async function loadData() {
  const [site, buf] = await Promise.all([
    fetch("data/site.json").then((r) => r.json()),
    fetch("data/embeddings.bin").then((r) => r.arrayBuffer()),
  ]);
  engine = new Engine(site, buf);
  $("#stat-recipes").textContent = engine.N;
  $("#stat-cats").textContent = engine.site.categories.length;
}

function setModelStatus(text, state, pct) {
  $("#model-text").textContent = text;
  const box = $("#model-status");
  box.classList.toggle("ready", state === "ready");
  box.classList.toggle("error", state === "error");
  if (pct != null) $("#model-bar").style.width = `${pct}%`;
}

function loadEncoder() {
  if (window.__TEST_ENCODER__) {   // 自動測試用
    setModelStatus("搜尋模型已就緒（測試模式）", "ready");
    return Promise.resolve(window.__TEST_ENCODER__);
  }
  if (engine.site.model.backend === "fake") {   // 用假編碼器匯出的測試資料
    setModelStatus("測試資料：搜尋功能停用（瀏覽與冰箱推薦可用）。請用真的模型重建後再匯出。", "error");
    return Promise.reject(new Error("fake index"));
  }
  const files = {};
  return (async () => {
    setModelStatus("下載搜尋模型中…（第一次約需數分鐘，之後會快取在瀏覽器）", "loading", 0);
    const T = await import(TRANSFORMERS_URL);
    T.env.allowLocalModels = false;
    const m = engine.site.model;
    const clip = await loadClip(T, m.id, {
      dtype: m.dtype, maxLength: m.maxLength,
      onProgress: (p) => {
        if (p.status === "progress" && p.total) {
          files[p.file] = [p.loaded, p.total];
          const [l, t] = Object.values(files).reduce(([a, b], [x, y]) => [a + x, b + y], [0, 0]);
          setModelStatus(`下載搜尋模型中… ${(l / 1e6).toFixed(0)} / ${(t / 1e6).toFixed(0)} MB`, "loading", (100 * l) / t);
        }
      },
    });
    setModelStatus("搜尋模型已就緒", "ready", 100);
    return {
      encodeText: (t) => clip.encodeText(t),
      encodeImage: async (file) => clip.encodeImage(await T.RawImage.fromBlob(file)),
    };
  })().catch((e) => {
    console.error(e);
    setModelStatus("搜尋模型載入失敗，請重新整理頁面（瀏覽與冰箱推薦仍可使用）", "error");
    throw e;
  });
}

// ---------------- 卡片 ----------------
function cover(r, img) {
  const p = img || r.images[0];
  return p ? `<div class="ph" style="background-image:url('${esc(p)}')"></div>` : `<div class="ph">🍽️</div>`;
}

function card(res, { rank, sub } = {}) {
  const r = res.recipe;
  const kcal = Math.round(r.nutrition.per_serving.kcal);
  const btn = document.createElement("button");
  btn.className = "card";
  btn.innerHTML = `${cover(r, res.image)}<div class="meta"><div class="name">${rank ? `<span class="rank">${rank}.</span>` : ""}${esc(r.name)}</div>
    <div class="sub">${esc(sub ?? `${r.category}｜${kcal} kcal/人`)}</div></div>`;
  btn.addEventListener("click", () => openDetail(res));
  return btn;
}

function fill(el, items) {
  el.replaceChildren(...items);
}

// ---------------- 詳細頁 ----------------
const PART_LABEL = {
  "text→image": "文字 vs 料理照片", "text→text": "文字 vs 料理描述", ingredient: "食材命中",
  "image→image": "上傳照片 vs 料理照片", "image→text": "上傳照片 vs 料理描述",
};
// 分數分量：條的長度 = 這道菜在全部料理中的名次（第 1 名最長），旁邊附原始數值
function partsBars(res) {
  const ranks = res.ranks || {};
  const rows = Object.entries(res.parts || {}).filter(([, v]) => v != null).map(([k, v]) => {
    const rk = ranks[k];
    const pct = rk ? Math.max(4, (100 * (engine.N - rk + 1)) / engine.N) : 0;
    return `<div class="pbar"><span class="pl">${esc(PART_LABEL[k] || k)}</span>
      <span class="pt"><i style="width:${pct.toFixed(0)}%"></i></span>
      <span class="pv">${k === "ingredient" ? `${Math.round(v * 100)}%` : `cos ${v.toFixed(3)}`}${rk ? `・第 ${rk} 名` : ""}</span></div>`;
  });
  return rows.length ? `<div class="parts"><div class="parts-h">各項分數（條越長＝在 ${engine.N} 道料理中排名越前面）</div>${rows.join("")}</div>` : "";
}

let detailTab = "recipe";
let nutMode = "serving";   // "serving" 每人份｜"total" 整份

function macroBar(v, small = false) {
  // 三大營養素的熱量佔比：蛋白質、碳水 4 kcal/g，脂肪 9 kcal/g
  const ek = { p: v.protein_g * 4, f: v.fat_g * 9, c: v.carb_g * 4 };
  const es = ek.p + ek.f + ek.c || 1;
  const pc = (x) => Math.round((100 * x) / es);
  return `<div class="macro${small ? " sm" : ""}" role="img" aria-label="熱量來源：蛋白質 ${pc(ek.p)}%、脂肪 ${pc(ek.f)}%、碳水化合物 ${pc(ek.c)}%">
      <i class="mp" style="width:${(100 * ek.p) / es}%"></i><i class="mf" style="width:${(100 * ek.f) / es}%"></i><i class="mc" style="width:${(100 * ek.c) / es}%"></i></div>
    <div class="macro-legend"><span><i class="mp"></i>蛋白質 ${pc(ek.p)}%</span><span><i class="mf"></i>脂肪 ${pc(ek.f)}%</span><span><i class="mc"></i>碳水 ${pc(ek.c)}%</span></div>`;
}

// 左欄的熱量摘要：每人份熱量、三大營養素比例、常做運動的換算
function renderPill(r) {
  const ps = r.nutrition.per_serving, f = fav();
  $("#d-pill").innerHTML = `<div class="kp-top"><b>${Math.round(ps.kcal)}</b><span>kcal／份</span>
      <em>每日 ${pctOf("kcal", ps.kcal)}%</em></div>
    ${macroBar(ps, true)}
    <div class="kp-ex">≈ ${f.icon} ${f.name} ${exFmt(exMin(ps.kcal, f.rate))}</div>`;
}

// 「營養與運動」分頁
function renderNutri(r) {
  renderPill(r);
  const n = r.nutrition;
  const total = nutMode === "total";
  const v = total ? n.total : n.per_serving;
  const miss = n.missing.length ? `<p class="warn">⚠ 以下食材沒有營養資料，未計入：${esc(n.missing.join("、"))}</p>` : "";
  const tile = (label, k, val, digits, unit) => {
    const pc = pctOf(k, val);
    return `<div class="tile"><span>${label}</span><b>${digits ? val.toFixed(digits) : Math.round(val)}</b><small>${unit}</small>
      <div class="dv"><span class="dvbar"><i style="width:${Math.min(100, pc)}%"></i></span>每日 ${pc}%</div></div>`;
  };
  const who = total ? `整份（${r.servings} 人份）` : "一份";
  $("#d-nutri").innerHTML = `<div class="basis">
      <span>計算基準：每日 <b>${dailyKcal} kcal</b>・體重 <b>${bodyW} kg</b> <button type="button" class="link" data-open-daily>調整</button></span>
      <span class="seg" role="group" aria-label="營養顯示方式">
        <button type="button" data-nut="serving" class="${total ? "" : "on"}">每人份</button>
        <button type="button" data-nut="total" class="${total ? "on" : ""}">全份 ${r.servings} 人份</button></span></div>
    <div class="tiles four">${tile("熱量", "kcal", v.kcal, 0, "kcal")}${tile("蛋白質", "protein_g", v.protein_g, 1, "g")}${tile("脂肪", "fat_g", v.fat_g, 1, "g")}${tile("碳水化合物", "carb_g", v.carb_g, 1, "g")}</div>
    <div class="nut-macro"><div class="burn-h">三大營養素的熱量佔比</div>${macroBar(v)}</div>
    <p class="h-note">${total ? `每人份：${Math.round(n.per_serving.kcal)} kcal` : `整份合計：${Math.round(n.total.kcal)} kcal、蛋白質 ${n.total.protein_g.toFixed(1)} g、脂肪 ${n.total.fat_g.toFixed(1)} g、碳水 ${n.total.carb_g.toFixed(1)} g`}
      （各數值分別四捨五入；營養資料覆蓋率 ${Math.round(n.coverage * 100)}%）</p>${miss}
    <div class="burn"><div class="burn-h">🔥 吃${who}要運動多久才消耗得掉？</div>
      <div class="burn-row">${exOrdered().slice(0, 3).map((e, i) => `<div class="burn-card${i ? "" : " fav"}"><span class="bi">${e.icon}</span>
        <span class="bn">${e.name}${e.note ? `<small>${e.note}</small>` : ""}</span><b>${exMin(v.kcal, e.rate)}</b><small>分鐘</small></div>`).join("")}</div>
      <p class="h-note">參考國健署運動消耗熱量表；常做的運動可以在「調整」中更換。</p></div>`;
  $("#d-nutri").querySelectorAll("[data-open-daily]").forEach((b) => (b.onclick = openDaily));
  $("#d-nutri").querySelectorAll("[data-nut]").forEach((b) => (b.onclick = () => { nutMode = b.dataset.nut; renderNutri(r); }));
}

function showDetailTab(name) {
  detailTab = name;
  document.querySelectorAll("#detail [data-dtab]").forEach((b) => {
    const on = b.dataset.dtab === name;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", String(on));
  });
  document.querySelectorAll("#detail [data-dpanel]").forEach((p) => (p.hidden = p.dataset.dpanel !== name));
  if (name === "similar") renderSimilar();
  $("#d-body").scrollTop = 0;
}
// 「外觀相似」分頁：第一次打開時才計算
let simFor = null;
function renderSimilar() {
  if (!currentRecipe || simFor === currentRecipe.id) return;
  simFor = currentRecipe.id;
  const sims = engine.similarTo(currentId, 6);
  $("#d-sim-note").textContent = `依照片外觀，和「${currentRecipe.name}」最像的 ${sims.length} 道料理：`;
  fill($("#d-sim"), sims.map((s) => card(s, { sub: s.reasons[0] })));
}
document.querySelectorAll("#detail [data-dtab]").forEach((b) => (b.onclick = () => showDetailTab(b.dataset.dtab)));

function openDetail(res) {
  const r = res.recipe;
  currentId = r.id;
  currentRecipe = r;
  nutMode = "serving";
  const imgs = r.images.length ? r.images : [];
  const main = $("#d-main");
  main.src = imgs[0] || "";
  main.alt = r.name;
  main.hidden = !imgs.length;
  fill($("#d-thumbs"), imgs.map((p, k) => {
    const t = document.createElement("img");
    t.src = p; t.alt = `${r.name} 照片 ${k + 1}`;
    if (!k) t.className = "on";
    t.onclick = () => { main.src = p; $("#d-thumbs").querySelectorAll("img").forEach((x) => x.classList.toggle("on", x === t)); };
    return t;
  }));
  simFor = null;
  syncAddBtn();

  $("#d-title").innerHTML = `${esc(r.name)}<span class="en">${esc(r.name_en || "")}</span>`;
  $("#d-badges").innerHTML = `<span>${esc(r.category)}</span>${r.region ? `<span>${esc(r.region)}</span>` : ""}
    <span>${r.servings} 人份</span><span>約 ${r.time_min ?? "?"} 分鐘</span>`;
  $("#d-desc").textContent = r.description;

  const why = res.reasons?.length ? `<div class="why"><b>為什麼推薦這道菜</b><ul>${res.reasons.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
    ${partsBars(res)}</div>` : "";
  const ings = r.ingredients.map((i) => `<div><span>${esc(i.display || i.name)}</span><span>${i.g ? Math.round(i.g) + " g" : "適量"}</span></div>`).join("");
  const steps = r.steps.map((s) => `<li>${esc(s)}</li>`).join("");
  $("#d-recipe").innerHTML = `${why}
    <h3>食材及份量 <span class="h-note">${r.servings} 人份總量</span></h3><div class="ing-table">${ings}</div>
    <h3>製作步驟</h3><ol class="steps">${steps}</ol>`;

  const wiki = r.wiki ? `<div class="about-card"><h3>維基百科簡介</h3><p>${esc(r.wiki.extract)}</p></div>`
    : `<div class="about-card"><p class="muted">這道菜沒有維基百科簡介。</p></div>`;
  const src = [];
  if (r.wiki) src.push(`簡介：<a href="${esc(r.wiki.url)}" target="_blank" rel="noopener">維基百科「${esc(r.wiki.title)}」</a>，${esc(r.wiki.license)}`);
  if (r.credits?.length) src.push(`照片：${r.credits.map((c) =>
    `${c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.author)}</a>` : esc(c.author)}，${esc(c.license)}`).join("；")}`);
  src.push("營養數值：主要取自衛生福利部食品藥物管理署「食品營養成分資料集」（政府資料開放授權條款－第1版），少數取自 USDA FoodData Central（CC0），為估算值。");
  src.push("運動換算：參考國民健康署運動消耗熱量表，實際消耗量因強度與個人而異。");
  $("#d-about").innerHTML = `${wiki}<div class="about-src"><h3>資料來源與授權</h3><ul>${src.map((x) => `<li>${x}</li>`).join("")}</ul></div>`;

  renderNutri(r);
  showDetailTab("recipe");
  const dlg = $("#detail");
  if (!dlg.open) dlg.showModal();
  dlg.scrollTop = 0;
}

$("#close-detail").onclick = () => $("#detail").close();
$("#detail").addEventListener("click", (e) => { if (e.target.id === "detail") e.target.close(); });

// ---------------- 分頁 ----------------
function showTab(name) {
  document.querySelectorAll(".tabs [data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  // 手機上分頁列會橫向捲動：把目前的分頁捲到看得見的位置（只捲分頁列，不捲整頁）
  const on = document.querySelector(`.tabs [data-tab="${name}"]`), list = document.querySelector(".tab-list");
  if (on && list) list.scrollTo({ left: on.offsetLeft - list.offsetLeft - 16, behavior: "smooth" });
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
}
document.querySelectorAll(".tabs [data-tab]").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));

$("#hero-form").onsubmit = (e) => {
  e.preventDefault();
  const q = $("#hero-q").value.trim();
  if (!q) { showTab("search"); $("#q").focus(); return; }
  $("#q").value = q;
  showTab("search");
  runSearch();
  $(".tabs").scrollIntoView({ behavior: "smooth", block: "start" });
};
// 使用說明卡片：點了直接示範對應功能
const GUIDE_ACTS = {
  text: () => { $("#q").value = "外皮酥脆、裡面有蚵仔和雞蛋的台灣小吃"; runSearch(); },
  photo: () => { $("#q").value = ""; searchAfterUpload = true; $("#file").click(); },
  hybrid: () => { $("#q").value = "熱量不要太高"; searchAfterUpload = true; $("#file").click(); },
  cond: () => { $("#q").value = "兩個人吃、含有海鮮、30 分鐘內的料理"; runSearch(); },
  browse: () => showTab("browse"),
  fridge: () => { showTab("fridge"); $("#fridge-q").focus(); },
  wheel: () => showTab("wheel"),
};
document.querySelectorAll("#search-guide [data-act]").forEach((b) => (b.onclick = () => GUIDE_ACTS[b.dataset.act]()));
// 搜尋後說明會收起來，按「使用說明」可以再打開／收起
$("#show-guide").onclick = () => {
  const g = $("#search-guide");
  g.hidden = !g.hidden;
  $("#show-guide").textContent = g.hidden ? "❓ 使用說明" : "✕ 收起使用說明";
};

$("#hero-photo").onclick = () => { showTab("search"); searchAfterUpload = true; $("#file").click(); };

// ---------------- 搜尋 ----------------
const EXAMPLES = [
  "外皮酥脆、裡面有蚵仔和雞蛋的台灣小吃",
  "台灣傳統小吃，使用雞肉、米及醬油製作的料理",
  "我想找一道適合兩個人吃、含有海鮮，而且製作時間不超過 30 分鐘的台灣料理",
  "冬天想喝熱湯，有薑和鴨肉",
  "不要海鮮的麵",
];
fill($("#examples"), EXAMPLES.map((q) => {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = q;
  b.onclick = () => { $("#q").value = q; syncAdvanced(); runSearch(); };
  return b;
}));

$("#alpha").oninput = (e) => ($("#alpha-out").value = e.target.value);
$("#topk").oninput = (e) => ($("#topk-out").value = e.target.value);

// 文字與照片都有時，自動展開進階設定，讓使用者看到權重 α
function syncAdvanced() {
  if ($("#q").value.trim() && uploadedFile) $("#advanced").open = true;
}
$("#q").addEventListener("input", syncAdvanced);

function setUpload(file) {
  uploadedFile = file;
  const pv = $("#preview");
  if (file) { pv.src = URL.createObjectURL(file); }
  pv.hidden = !file;
  $("#drop-text").hidden = !!file;
  $("#clear-img").hidden = !file;
  syncAdvanced();
}
const drop = $("#drop");
drop.onclick = (e) => { if (e.target.id !== "clear-img") $("#file").click(); };
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#file").click(); } };
// 從說明卡片或頁首「用照片搜尋」選的照片，選好就直接搜尋
let searchAfterUpload = false;
$("#file").onchange = (e) => {
  const f = e.target.files[0] || null;
  setUpload(f);
  if (searchAfterUpload && f) runSearch();
  searchAfterUpload = false;
};
$("#clear-img").onclick = (e) => { e.stopPropagation(); $("#file").value = ""; setUpload(null); };
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f?.type.startsWith("image/")) setUpload(f); };

let lastSearch = null;
async function runSearch() {
  const text = $("#q").value.trim();
  if (!text && !uploadedFile) { $("#search-info").textContent = "請輸入文字或上傳照片。"; return; }
  const btn = $("#search-btn");
  btn.disabled = true;
  $("#search-info").textContent = "搜尋中…";
  try {
    const enc = await encoderPromise;
    const qText = text ? await enc.encodeText(engine.clipText(text)) : null;   // 否定句拿掉再給 CLIP
    const qImage = uploadedFile ? await enc.encodeImage(uploadedFile) : null;
    const args = { text: text || null, qText, qImage, alpha: +$("#alpha").value, topK: +$("#topk").value, useFilters: $("#filters").checked };
    const { results, info } = engine.search(args);
    lastSearch = args;
    const head = [];
    if (info.conditions.length) head.push(`<div class="cond"><b>解析到的條件</b>${info.conditions.map(condChip).join("")}</div>`);
    if (info.note) head.push(`<div class="note">⚠ ${esc(info.note)}</div>`);
    head.push(`<div class="muted">找到 ${results.length} 道料理，點選卡片查看食譜與推薦理由。${text ? ` <button type="button" class="link" id="to-compare">🔬 跟純 CLIP 比一比 →</button>` : ""}</div>`);
    $("#search-info").innerHTML = head.join("");
    $("#search-guide").hidden = true;
    $("#show-guide").hidden = false;
    $("#show-guide").textContent = "❓ 使用說明";
    fill($("#search-results"), results.map((r, i) => card(r, { rank: i + 1 })));
    if ($("#to-compare")) $("#to-compare").onclick = () => { $("#cmp-q").value = text; showTab("compare"); runCompare(); };
    $("#whynot").hidden = false;
    $("#whynot-out").innerHTML = "";
  } catch (e) {
    $("#search-info").textContent = "搜尋模型尚未就緒，請稍候或重新整理頁面。";
  } finally {
    btn.disabled = false;
  }
}
// 條件標籤：硬性條件（橘）、排除（紅）、加分（綠）
function condChip(t) {
  const kind = t.startsWith("不含") || t.startsWith("不要") ? "ex" : t.startsWith("偏好") ? "soft" : "hard";
  const label = t.replace(/^偏好(食材|分類|特色|地區)（加分）：/, (m, w) => `加分${w}：`);
  const short = kind === "ex" && label.length > 40 ? label.slice(0, 40) + "…" : label;
  return `<span class="cond-chip ${kind}" title="${esc(t)}">${esc(short)}</span>`;
}
$("#search-form").onsubmit = (e) => { e.preventDefault(); runSearch(); };
$("#q").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); runSearch(); } };

// ---------------- 瀏覽（首頁） ----------------
let currentCat = "全部";
function renderBrowse() {
  const sort = $("#sort").value;
  const key = {
    id: (r) => r.id, name: (r) => r.name,
    kcal: (r) => r.nutrition.per_serving.kcal, time: (r) => r.time_min ?? 9999,
  }[sort];
  const kw = $("#name-filter").value.trim();
  const list = engine.recipes.filter((r) => (currentCat === "全部" || r.category === currentCat)
      && (!kw || r.name.includes(kw) || (r.name_en || "").toLowerCase().includes(kw.toLowerCase())))
    .slice().sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0));
  $("#browse-info").textContent = list.length ? `共 ${list.length} 道` : "找不到符合的料理";
  // 副標題跟著排序方式變：依時間排序就顯示時間
  const sub = (r) => sort === "time" ? `${r.category}｜約 ${r.time_min ?? "?"} 分鐘`
    : `${r.category}｜${Math.round(r.nutrition.per_serving.kcal)} kcal/人`;
  fill($("#browse-results"), list.map((r) => card({ recipe: r, reasons: [], parts: {} }, { sub: sub(r) })));
}
function renderCats() {
  const count = (c) => (c === "全部" ? engine.recipes.length : engine.recipes.filter((r) => r.category === c).length);
  fill($("#cats"), ["全部", ...engine.site.categories].map((c) => {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `${esc(c)} <span class="n">${count(c)}</span>`;
    b.className = c === currentCat ? "active" : "";
    b.onclick = () => { currentCat = c; renderCats(); renderBrowse(); };
    return b;
  }));
}
$("#sort").onchange = renderBrowse;
$("#name-filter").addEventListener("input", renderBrowse);

// ---------------- 冰箱 ----------------
let fridgeItems = store.get("fridge", []);
const FRIDGE_COMBOS = [["雞蛋", "番茄", "青蔥"], ["蚵仔", "雞蛋", "地瓜粉"], ["豬絞肉", "香菇", "紅蔥頭"], ["高麗菜", "蝦米"]];
let fridgeAll = [];        // [{name, n}]，依出現在幾道食譜排序
let fridgeKeys = [];       // 自動完成用：[{key, name}]（食材名與別名）
let sugIdx = -1;

function canon(x) {
  const s = x.trim();
  if (!s) return "";
  if (fridgeAll.some((d) => d.name === s)) return s;
  return engine.lex.canonical(s) || s;
}
function setFridge(items) {
  fridgeItems = [...new Set(items.map(canon).filter(Boolean))];
  store.set("fridge", fridgeItems);
  renderFridge();
}
const addFridge = (x) => setFridge([...fridgeItems, ...String(x).split(/[,，、;；\s]+/)]);
const removeFridge = (x) => setFridge(fridgeItems.filter((y) => y !== x));
const toggleFridge = (x) => (fridgeItems.includes(x) ? removeFridge(x) : addFridge(x));

function pickChip(name) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = name;
  b.dataset.ing = name;
  b.setAttribute("aria-pressed", "false");
  b.onclick = () => toggleFridge(name);
  return b;
}
function buildFridgePicker() {
  fridgeAll = engine.fridgeIngredients();
  const known = new Set(fridgeAll.map((d) => d.name));
  fridgeKeys = [...fridgeAll.map((d) => ({ key: d.name, name: d.name })),
    ...Object.entries(engine.lex.alias).filter(([k, v]) => known.has(v) && k !== v).map(([k, v]) => ({ key: k, name: v }))];
  fill($("#fridge-common"), fridgeAll.slice(0, 24).map((d) => pickChip(d.name)));
  const placed = new Set();
  const groups = Object.entries(INGREDIENT_GROUPS).map(([g, list]) => {
    const names = list.filter((x) => known.has(x));
    names.forEach((x) => placed.add(x));
    return [g, names];
  });
  const rest = fridgeAll.map((d) => d.name).filter((x) => !placed.has(x));
  if (rest.length) groups.push(["其他", rest]);
  fill($("#fridge-groups"), groups.filter(([, n]) => n.length).map(([g, names]) => {
    const d = document.createElement("details");
    d.className = "pick-group";
    d.innerHTML = `<summary>${esc(g)} <span class="n">${names.length}</span></summary>`;
    const box = document.createElement("div");
    box.className = "pick-chips";
    box.append(...names.map(pickChip));
    d.append(box);
    return d;
  }));
}
function renderFridge() {
  const known = new Set(fridgeAll.map((d) => d.name));
  fill($("#fridge-tags"), fridgeItems.map((x) => {
    const s = document.createElement("span");
    s.className = "tag" + (known.has(x) ? "" : " unknown");
    if (!known.has(x)) s.title = "食譜裡沒有用到這個食材";
    s.innerHTML = `${esc(x)}<button type="button" aria-label="移除 ${esc(x)}">×</button>`;
    s.querySelector("button").onclick = () => { removeFridge(x); $("#fridge-q").focus(); };
    return s;
  }));
  document.querySelectorAll("#tab-fridge [data-ing]").forEach((b) => {
    const on = fridgeItems.includes(b.dataset.ing);
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", String(on));
  });
  $("#fridge-count").textContent = fridgeItems.length ? `已選 ${fridgeItems.length} 樣` : "";
  $("#fridge-clear").hidden = !fridgeItems.length;
  $(".fridge-tools").hidden = !fridgeItems.length;

  if (!fridgeItems.length) {
    $("#fridge-info").textContent = "";
    fill($("#fridge-results"), []);
    $("#fridge-onemore").innerHTML = `<div class="fridge-empty"><div class="fe-icon">🧊</div>
      <h3>還沒有選食材</h3><p class="muted">在左邊點選或輸入冰箱裡的食材，這裡會馬上列出能做的料理、還缺什麼，以及「再買一樣就能做」的菜。</p>
      <p class="fe-try">不知道從哪開始？試試這些組合：</p>
      <div class="fe-combos">${FRIDGE_COMBOS.map((c) => `<button type="button" class="secondary" data-combo="${esc(c.join("、"))}">${esc(c.join(" ＋ "))}</button>`).join("")}</div></div>`;
    $("#fridge-onemore").querySelectorAll("[data-combo]").forEach((b) => (b.onclick = () => addFridge(b.dataset.combo)));
    return;
  }
  const recs = engine.fridge(fridgeItems);
  const more = engine.fridgeOneMore(fridgeItems);
  $("#fridge-onemore").innerHTML = more.length ? `<div class="onemore"><b>🛒 再買一樣就能做</b>${more.map((m) =>
    `<button type="button" class="om" data-add="${esc(m.ingredient)}"><span class="om-ing">＋ ${esc(m.ingredient)}</span>
      <span class="om-dish">就能做 ${esc(m.recipes.slice(0, 3).map((r) => r.name).join("、"))}${m.recipes.length > 3 ? ` 等 ${m.recipes.length} 道` : ""}</span></button>`).join("")}</div>` : "";
  $("#fridge-onemore").querySelectorAll("[data-add]").forEach((b) => (b.onclick = () => addFridge(b.dataset.add)));
  if (!recs.length) {
    $("#fridge-info").textContent = "找不到用得上這些食材的料理，試著多選幾樣。";
    fill($("#fridge-results"), []);
    return;
  }
  const full = recs.filter((d) => !d.missing.length).length;
  $("#fridge-info").textContent = `${full ? `有 ${full} 道食材全部齊全！` : ""}依食材符合度排序，點選料理查看完整食譜。基本調味料（${[...engine.lex.pantry].join("、")}）視為家中常備，不列入缺少。`;
  fill($("#fridge-results"), recs.map((d) => card(
    { recipe: d.recipe, parts: {}, reasons: [`食材符合度 ${Math.round(d.coverage * 100)}%`, `已有：${d.have.join("、") || "—"}`, `還缺：${d.missing.join("、") || "全部都有！"}`] },
    { sub: fridgeSub(d) })));
}
function fridgeSub(d) {
  const m = d.missing;
  const lack = !m.length ? "食材全部都有！" : m.length <= 2 ? `缺：${m.join("、")}` : `缺：${m.slice(0, 2).join("、")} 等 ${m.length} 樣`;
  return `已有：${d.have.join("、")}｜${lack}`;
}

// 自動完成：輸入「牡」會出現「蚵仔（牡蠣）」
function suggestions(q) {
  if (!q) return [];
  const seen = new Set(), out = [];
  const hits = fridgeKeys.filter((k) => k.key.includes(q))
    .sort((a, b) => (b.key.startsWith(q) - a.key.startsWith(q)) || a.key.length - b.key.length);
  for (const k of hits) {
    if (seen.has(k.name) || fridgeItems.includes(k.name)) continue;
    seen.add(k.name);
    out.push(k);
    if (out.length >= 8) break;
  }
  return out;
}
function renderSuggest() {
  const q = $("#fridge-q").value.trim();
  const list = suggestions(q);
  const ul = $("#fridge-suggest");
  sugIdx = Math.min(sugIdx, list.length - 1);
  ul.hidden = !list.length;
  $("#fridge-q").setAttribute("aria-expanded", String(!!list.length));
  fill(ul, list.map((k, i) => {
    const li = document.createElement("li");
    li.setAttribute("role", "option");
    li.id = `sug-${i}`;
    li.className = i === sugIdx ? "active" : "";
    li.innerHTML = k.key === k.name ? esc(k.name) : `${esc(k.name)}<span class="alias">（${esc(k.key)}）</span>`;
    li.onmousedown = (e) => { e.preventDefault(); pickSuggest(k.name); };
    return li;
  }));
  if (sugIdx >= 0) $("#fridge-q").setAttribute("aria-activedescendant", `sug-${sugIdx}`);
  else $("#fridge-q").removeAttribute("aria-activedescendant");
  return list;
}
function pickSuggest(name) {
  addFridge(name);
  $("#fridge-q").value = "";
  sugIdx = -1;
  renderSuggest();
  $("#fridge-q").focus();
}
$("#fridge-q").addEventListener("input", () => { sugIdx = -1; renderSuggest(); });
$("#fridge-q").addEventListener("keydown", (e) => {
  const list = suggestions($("#fridge-q").value.trim());
  if (e.key === "ArrowDown" && list.length) { e.preventDefault(); sugIdx = (sugIdx + 1) % list.length; renderSuggest(); }
  else if (e.key === "ArrowUp" && list.length) { e.preventDefault(); sugIdx = (sugIdx - 1 + list.length) % list.length; renderSuggest(); }
  else if (e.key === "Enter") {
    e.preventDefault();
    const v = $("#fridge-q").value.trim();
    if (sugIdx >= 0 && list[sugIdx]) pickSuggest(list[sugIdx].name);
    else if (v) { addFridge(v); $("#fridge-q").value = ""; renderSuggest(); }
  } else if (e.key === "Escape") { sugIdx = -1; $("#fridge-suggest").hidden = true; }
  else if (e.key === "Backspace" && !$("#fridge-q").value && fridgeItems.length) removeFridge(fridgeItems.at(-1));
});
$("#fridge-q").addEventListener("blur", () => setTimeout(() => { $("#fridge-suggest").hidden = true; }, 100));
$("#fridge-box").onclick = (e) => { if (e.target.id === "fridge-box" || e.target.id === "fridge-tags") $("#fridge-q").focus(); };
$("#fridge-clear").onclick = () => setFridge([]);

// ---------------- 菜名選單（打字篩選＋點 ▾ 看全部） ----------------
// 瀏覽器內建的 datalist 打字後只會列出「開頭相符」的選項，也不能展開全部，所以自己做一個
function attachDishPicker(input, onPick) {
  const box = input.closest(".combo");
  const ul = box.querySelector(".suggest");
  let idx = -1, items = [], all = false;
  const match = (q) => {
    if (!q) return engine.recipes.slice().sort((a, b) => a.name.localeCompare(b.name, "zh-Hant"));
    const low = q.toLowerCase();
    return engine.recipes.filter((r) => r.name.includes(q) || (r.name_en || "").toLowerCase().includes(low))
      .sort((a, b) => (b.name.startsWith(q) - a.name.startsWith(q)) || a.name.length - b.name.length);
  };
  const close = () => { ul.hidden = true; input.setAttribute("aria-expanded", "false"); idx = -1; all = false; };
  const open = (showAll = all) => {
    all = showAll;
    items = match(all ? "" : input.value.trim());
    idx = Math.min(idx, items.length - 1);
    ul.hidden = !items.length;
    input.setAttribute("aria-expanded", String(!!items.length));
    fill(ul, items.map((r, i) => {
      const li = document.createElement("li");
      li.setAttribute("role", "option");
      li.className = i === idx ? "active" : "";
      li.innerHTML = `${esc(r.name)}<span class="alias">${esc(r.category)}</span>`;
      li.onmousedown = (e) => { e.preventDefault(); choose(r); };
      return li;
    }));
    if (idx >= 0) ul.children[idx]?.scrollIntoView({ block: "nearest" });
  };
  const choose = (r) => { input.value = r.name; close(); onPick(r); };
  input.addEventListener("input", () => { idx = -1; open(false); });
  // 只有使用者點欄位時才展開；視窗打開時游標自動跳進來不算（不然一打開就看到下拉選單）
  input.addEventListener("click", () => { if (ul.hidden) open(false); });
  input.addEventListener("blur", () => setTimeout(close, 120));
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); if (ul.hidden) open(); idx = (idx + 1) % Math.max(items.length, 1); open(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); idx = (idx - 1 + items.length) % Math.max(items.length, 1); open(); }
    else if (e.key === "Enter") { e.preventDefault(); if (!ul.hidden && idx >= 0 && items[idx]) choose(items[idx]); else { close(); onPick(null); } }
    else if (e.key === "Escape" && !ul.hidden) { e.preventDefault(); e.stopPropagation(); close(); }   // 先收選單，不要連視窗一起關
  });
  box.querySelector(".combo-toggle").onmousedown = (e) => {
    e.preventDefault();
    if (!ul.hidden && all) { close(); return; }   // 已經列出全部 → 再按一次收起
    idx = -1;
    open(true);   // 不管打了什麼字，都列出全部菜名
    if (document.activeElement !== input) input.focus();
  };
}

// ---------------- 為什麼沒有這道菜 ----------------
function findRecipe(name) {
  const q = name.trim();
  if (!q) return null;
  return engine.recipes.find((r) => r.name === q) || engine.recipes.find((r) => r.name.includes(q) || q.includes(r.name)) || null;
}
const PART_SHORT = { "text→image": "文字 vs 料理照片", "text→text": "文字 vs 料理描述", ingredient: "食材命中",
  "image→image": "上傳照片 vs 料理照片", "image→text": "上傳照片 vs 料理描述" };
$("#whynot-btn").onclick = () => {
  const out = $("#whynot-out");
  const name = $("#whynot-q").value.trim();
  if (!lastSearch) { out.innerHTML = `<p class="warn">請先搜尋一次。</p>`; return; }
  const r = findRecipe(name);
  if (!r) { out.innerHTML = `<p class="warn">資料庫裡沒有「${esc(name)}」這道菜。可以從輸入框的選單挑選菜名。</p>`; return; }
  const d = engine.diagnose(lastSearch, r.id);
  let html;
  if (d.failed.length) {
    html = `<p><b>「${esc(r.name)}」被搜尋條件排除了：</b></p><ul>${d.failed.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>
      <p class="h-note">想看到它的話，可以改掉查詢裡的這個條件，或在進階設定取消勾選「套用條件篩選」。</p>`;
  } else if (d.shown) {
    html = `<p>「${esc(r.name)}」就在結果裡，排第 <b>${d.rank}</b> 名。</p>`;
  } else {
    const weak = d.compRanks.filter((c) => c.key !== "ingredient").sort((a, b) => b.rank - a.rank)[0];
    const parts = d.compRanks.map((c) => `<li>${esc(PART_SHORT[c.key] || c.key)}：第 ${c.rank} 名（${c.key === "ingredient" ? `${Math.round(c.value * 100)}%` : `cos ${c.value.toFixed(3)}`}）</li>`).join("");
    html = `<p>「${esc(r.name)}」${d.hasConditions ? `符合所有條件，但總分在 ${d.pool} 道符合條件的料理中排第 <b>${d.rank}</b> 名` : `在 ${d.pool} 道料理中總分排第 <b>${d.rank}</b> 名`}，目前只顯示前 ${d.topK} 名。</p>
      <p class="h-note">各項分數在 ${engine.N} 道料理中的名次：</p><ul>${parts}</ul>
      ${weak ? `<p>主要是「${esc(PART_SHORT[weak.key] || weak.key)}」的相似度不夠高，所以被${esc(d.cutoff.slice(0, 3).join("、"))}等料理排到前面。</p>` : ""}
      ${d.rank <= 15 ? `<button type="button" class="secondary" id="whynot-more">把顯示筆數調到 ${d.rank} 筆</button>` : ""}`;
  }
  out.innerHTML = `<div class="whynot-box">${html}</div>`;
  const more = $("#whynot-more");
  if (more) more.onclick = () => { $("#topk").value = d.rank; $("#topk-out").value = d.rank; runSearch(); };
};

// ---------------- 搜尋對照（純 CLIP vs 完整系統） ----------------
const CMP_EXAMPLES = ["不要油炸的小吃", "200大卡以內的料理", "不吃牛肉也不吃羊肉的火鍋", "客家料理", "勾芡的濃湯", "15 分鐘內就能完成的料理"];
fill($("#cmp-examples"), CMP_EXAMPLES.map((q) => {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = q;
  b.onclick = () => { $("#cmp-q").value = q; runCompare(); };
  return b;
}));
function cmpRow(res, rank, bad) {
  const r = res.recipe;
  const b = document.createElement("button");
  b.type = "button";
  b.className = "cmp-row" + (bad.length ? " bad" : "");
  const img = res.image || r.images[0];
  b.innerHTML = `<span class="cmp-rank">${rank}</span>${img ? `<img src="${esc(img)}" alt="">` : `<span class="cmp-noimg">🍽️</span>`}
    <span class="cmp-meta"><span class="cmp-name">${esc(r.name)}</span>
      <span class="cmp-sub">${esc(r.category)}｜${Math.round(r.nutrition.per_serving.kcal)} kcal/人${r.time_min ? `｜${r.time_min} 分鐘` : ""}</span>
      ${bad.length ? `<span class="cmp-bad">✗ ${esc(bad[0])}</span>` : ""}</span>`;
  b.onclick = () => openDetail(res);
  return b;
}
async function runCompare() {
  const text = $("#cmp-q").value.trim();
  if (!text) { $("#cmp-info").textContent = "請輸入查詢。"; return; }
  $("#cmp-btn").disabled = true;
  $("#cmp-info").textContent = "比較中…";
  try {
    const enc = await encoderPromise;
    const [qRaw, qClean] = await Promise.all([enc.encodeText(text), enc.encodeText(engine.clipText(text))]);
    const pure = engine.search({ text, qText: qRaw, pureClip: true, topK: 6 });
    const full = engine.search({ text, qText: qClean, topK: 6 });
    const badPure = pure.results.map((r) => engine.violations(r.recipe.id, text));
    const nBad = badPure.filter((b) => b.length).length;
    $("#cmp-info").innerHTML = (full.info.conditions.length ? `<div class="cond"><b>完整系統解析到的條件</b>${full.info.conditions.map(condChip).join("")}</div>` : "")
      + (full.info.note ? `<div class="note">⚠ ${esc(full.info.note)}</div>` : "")
      + `<div class="muted">${nBad ? `只用 CLIP 的前 6 名中，有 <b>${nBad}</b> 道違反查詢條件。` : "兩邊都沒有違反條件的結果，差別在排序。"}</div>`;
    fill($("#cmp-pure"), pure.results.map((r, i) => cmpRow(r, i + 1, badPure[i])));
    fill($("#cmp-full"), full.results.map((r, i) => cmpRow(r, i + 1, [])));
  } catch (e) {
    $("#cmp-info").textContent = "搜尋模型尚未就緒，請稍候或重新整理頁面。";
  } finally {
    $("#cmp-btn").disabled = false;
  }
}
$("#cmp-form").onsubmit = (e) => { e.preventDefault(); runCompare(); };

// ---------------- 熱量計算機 ----------------
// 清單裡每一項是 { id, qty }；資料庫沒有的自訂食物是 { id: "c:名稱", name, kcal, qty }
const isCustomId = (id) => id.startsWith("c:");
const customId = (name) => "c:" + name;
let tray = store.get("tray", []).filter((x) => x && typeof x.id === "string" && x.qty > 0
  && (!isCustomId(x.id) || (typeof x.name === "string" && x.kcal > 0)));
const trayRecipe = (id) => engine.recipes[engine.idToIdx[id]];
function trayInfo(x) {
  if (isCustomId(x.id)) return { name: x.name, kcal: x.kcal, custom: true };
  const r = trayRecipe(x.id);
  if (!r) return null;
  const n = r.nutrition.per_serving;
  return { name: r.name, kcal: n.kcal, protein_g: n.protein_g, fat_g: n.fat_g, carb_g: n.carb_g, custom: false };
}
function saveTray() { tray = tray.filter((x) => trayInfo(x)); store.set("tray", tray); renderTray(); syncAddBtn(); syncWheelAdd(); }
function addToTray(id) {
  const x = tray.find((t) => t.id === id);
  if (x) x.qty = Math.min(9, x.qty + 1); else tray.push({ id, qty: 1 });
  saveTray();
}
// 自訂食物：同名的再加一次就多一份，並以最新輸入的熱量為準
function addCustomToTray(name, kcal) {
  const id = customId(name);
  const x = tray.find((t) => t.id === id);
  if (x) { x.kcal = kcal; x.qty = Math.min(9, x.qty + 1); } else tray.push({ id, name, kcal, qty: 1 });
  saveTray();
}
function setTrayQty(id, qty) {
  tray = qty > 0 ? (tray.some((t) => t.id === id) ? tray.map((t) => (t.id === id ? { ...t, qty } : t)) : [...tray, { id, qty }])
    : tray.filter((t) => t.id !== id);
  saveTray();
}
// 「自己輸入熱量」的小表單：計算機視窗和轉盤結果共用
function customKcalForm(box, name, onAdd, suggest, onSuggest) {
  const prev = tray.find((t) => t.id === customId(name))?.kcal || "";
  box.hidden = false;
  box.innerHTML = `<p>「<b>${esc(name)}</b>」不在資料庫裡，請自己輸入一份大約多少熱量：</p>
    ${suggest ? `<p class="h-note">還是要找資料庫裡的 <button type="button" class="link" data-sug>${esc(suggest.name)}</button>？</p>` : ""}
    <div class="row ck-row"><input type="number" min="1" max="5000" step="1" inputmode="numeric" value="${prev}" placeholder="例如 650" aria-label="一份的熱量（kcal）">
      <span>kcal／份</span><button type="button" class="primary" data-ok>加入計算機</button><button type="button" class="link" data-x>取消</button></div>
    <p class="h-note">可以參考包裝上的營養標示，或店家公布的營養資訊。</p>`;
  const inp = box.querySelector("input");
  const ok = () => {
    const k = Math.round(+inp.value);
    if (!(k >= 1 && k <= 5000)) { inp.setCustomValidity("請輸入 1–5000 之間的數字"); inp.reportValidity(); return; }
    box.hidden = true; box.innerHTML = "";
    onAdd(k);
  };
  inp.addEventListener("input", () => inp.setCustomValidity(""));
  inp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); ok(); } });   // 不要讓 Enter 送出整個視窗
  box.querySelector("[data-ok]").onclick = ok;
  box.querySelector("[data-x]").onclick = () => { box.hidden = true; box.innerHTML = ""; };
  const sug = box.querySelector("[data-sug]");
  if (sug) sug.onclick = () => { box.hidden = true; box.innerHTML = ""; onSuggest(suggest); };
  inp.focus();
}
// 左欄主按鈕：還沒加入 →「＋ 加入計算機」；已加入 →「－ 2 份 ＋」
function syncAddBtn() {
  if (!currentRecipe) return;
  const id = currentRecipe.id;
  const x = tray.find((t) => t.id === id);
  const box = $("#d-add-box");
  if (!x) {
    box.innerHTML = `<button type="button" class="primary add-btn">🧮 ＋ 加入熱量計算機</button>`;
    box.querySelector("button").onclick = () => addToTray(id);
    return;
  }
  box.innerHTML = `<div class="stepper" role="group" aria-label="計算機裡的份數">
      <button type="button" data-q="-1" aria-label="少一份">－</button>
      <span class="st-mid"><small>已加入計算機</small><b>${x.qty} 份</b></span>
      <button type="button" data-q="1" aria-label="多一份"${x.qty >= 9 ? " disabled" : ""}>＋</button></div>
    <button type="button" class="link st-open">查看計算機 →</button>`;
  box.querySelectorAll("[data-q]").forEach((b) => (b.onclick = () => setTrayQty(id, Math.min(9, x.qty + +b.dataset.q))));
  box.querySelector(".st-open").onclick = () => { renderTray(); $("#tray-dlg").showModal(); };
}
function renderTray() {
  if (!engine) return;
  const items = tray.map((x) => ({ ...x, info: trayInfo(x) })).filter((x) => x.info);
  const db = items.filter((x) => !x.info.custom);
  const sum = (k) => db.reduce((a, x) => a + x.info[k] * x.qty, 0);
  const kcal = items.reduce((a, x) => a + x.info.kcal * x.qty, 0);
  const hasCustom = items.length > db.length;
  $("#tray-btn").hidden = !items.length;
  $("#tray-count").textContent = items.reduce((a, x) => a + x.qty, 0);
  $("#tray-kcal").textContent = Math.round(kcal);
  fill($("#tray-list"), items.map((x) => {
    const row = document.createElement("div");
    row.className = "tray-row" + (x.info.custom ? " custom" : "");
    row.innerHTML = `<span class="tray-name"><span>${esc(x.info.name)}${x.info.custom ? `<span class="badge-custom">自訂</span>` : ""}</span><small>${Math.round(x.info.kcal)} kcal／份</small></span>
      <span class="qty"><button type="button" aria-label="少一份">−</button><b>${x.qty}</b><button type="button" aria-label="多一份">＋</button></span>
      <span class="tray-sub">${Math.round(x.info.kcal * x.qty)} kcal</span>
      <button type="button" class="link tray-del" aria-label="移除 ${esc(x.info.name)}">×</button>`;
    const [minus, plus] = row.querySelectorAll(".qty button");
    minus.onclick = () => { const t = tray.find((t) => t.id === x.id); t.qty -= 1; tray = tray.filter((t) => t.qty > 0); saveTray(); };
    plus.onclick = () => addToTray(x.id);
    plus.disabled = x.qty >= 9;
    row.querySelector(".tray-del").onclick = () => { tray = tray.filter((t) => t.id !== x.id); saveTray(); };
    return row;
  }));
  if (!items.length) {
    $("#tray-sum").innerHTML = `<p class="muted">還沒有加入任何料理。可以在食譜頁按「🧮 加入熱量計算機」，或在上方輸入菜名；資料庫沒有的食物也能自己輸入熱量。</p>`;
    return;
  }
  const pc = Math.round((100 * kcal) / dailyKcal);
  const over = kcal > dailyKcal;
  const macro = db.length
    ? `蛋白質 ${sum("protein_g").toFixed(0)} g・脂肪 ${sum("fat_g").toFixed(0)} g・碳水 ${sum("carb_g").toFixed(0)} g${hasCustom ? "（不含自訂項目）" : ""}`
    : "自訂項目沒有蛋白質、脂肪、碳水的資料";
  $("#tray-sum").innerHTML = `<div class="tray-total"><span>合計</span><b>${Math.round(kcal)}</b> kcal
      <span class="h-note">${macro}</span></div>
    <div class="tray-bar${over ? " over" : ""}"><i style="width:${Math.min(100, pc)}%"></i></div>
    <p class="${over ? "warn" : "muted"}">佔每日 ${dailyKcal} kcal 的 <b>${pc}%</b>${over ? `，已超過一天所需 ${Math.round(kcal - dailyKcal)} kcal` : `，今天還剩約 ${Math.round(dailyKcal - kcal)} kcal`}
      <button type="button" class="link" data-open-daily>調整</button></p>
    <h3>要運動多久才消耗得掉？</h3>
    <div class="ex-grid">${exOrdered().slice(0, 4).map((e, i) => `<div class="ex${i ? "" : " fav"}"><span class="bi">${e.icon}</span><span>${e.name}${e.note ? `<small>${e.note}</small>` : ""}</span><b>${exMin(kcal, e.rate)}</b><small>分鐘</small></div>`).join("")}</div>
    <p class="credits">以體重 ${bodyW} 公斤計算（可在「調整」中修改）。運動消耗熱量參考國民健康署運動熱量消耗表，實際消耗量因人而異。${hasCustom ? "自訂項目的熱量是自己輸入的。" : ""}</p>`;
  $("#tray-sum").querySelector("[data-open-daily]").onclick = openDaily;
}
const exactRecipe = (name) => engine.recipes.find((r) => r.name === name.trim()) || null;
$("#tray-btn").onclick = () => { renderTray(); $("#tray-dlg").showModal(); };
$("#tray-clear").onclick = () => { tray = []; saveTray(); };
$("#tray-add-btn").onclick = () => {
  const q = $("#tray-add-q");
  const v = q.value.trim().slice(0, 20);
  if (!v) { q.focus(); return; }
  const r = exactRecipe(v);
  if (r) { addToTray(r.id); q.value = ""; $("#tray-custom").hidden = true; return; }
  // 資料庫沒有這個名字 → 自己輸入熱量；如果有名字相近的菜，也給一個改選它的捷徑
  customKcalForm($("#tray-custom"), v, (k) => { addCustomToTray(v, k); q.value = ""; }, findRecipe(v),
    (s) => { addToTray(s.id); q.value = ""; });
};
$("#tray-dlg").addEventListener("close", () => { $("#tray-custom").hidden = true; $("#tray-custom").innerHTML = ""; });

// ---------------- 每日熱量設定 ----------------
// 每日熱量的來源：preset（點選的數字）或 estimate（依身高體重估算）
let dailySource = store.get("dailySource", DAILY_PRESETS.includes(dailyKcal) ? "preset" : "estimate");
function setDaily(v, source = "preset") {
  dailyKcal = Math.round(v);
  dailySource = source;
  try { localStorage.setItem("dailyKcal", String(dailyKcal)); } catch { /* 存不了就只在這次有效 */ }
  store.set("dailySource", source);
  $("#daily-val").textContent = dailyKcal;
  if (source === "preset") $("#c-out").textContent = "";   // 改用點選的數字，就清掉上次估算的說明
  renderDailyPresets();
  if ($("#detail").open && currentRecipe) renderNutri(currentRecipe);
  if (wheelWinner) showWheelResult(wheelWinner);
  renderTray();
}
function renderDailyPresets() {
  const how = dailySource === "estimate" ? "依身高、體重估算" : dailyKcal === 2000 ? "預設值" : "自己選的";
  $("#daily-now").innerHTML = `目前使用 <b>${dailyKcal} kcal</b><span>・${how}</span>`;
  // 估算出來的數字不在選項裡時，多一顆「估算」選項並標成目前選取
  const opts = DAILY_PRESETS.includes(dailyKcal) ? DAILY_PRESETS : [...DAILY_PRESETS, dailyKcal].sort((a, b) => a - b);
  fill($("#daily-presets"), opts.map((v) => {
    const b = document.createElement("button");
    b.type = "button";
    const custom = !DAILY_PRESETS.includes(v);
    b.textContent = custom ? `${v}（估算）` : v === 2000 ? `${v}（預設）` : String(v);
    b.className = (v === dailyKcal ? "active" : "") + (custom ? " custom" : "");
    b.setAttribute("aria-pressed", String(v === dailyKcal));
    b.onclick = () => setDaily(v, custom ? "estimate" : "preset");
    return b;
  }));
}
function setWeight(v) {
  if (!(v >= 25 && v <= 250)) return;
  bodyW = Math.round(v);
  store.set("bodyWeight", bodyW);
  $("#body-w").value = bodyW;
  if ($("#detail").open && currentRecipe) renderNutri(currentRecipe);
  renderTray();
}
$("#body-w").addEventListener("change", (e) => setWeight(+e.target.value));
function renderExPresets() {
  fill($("#ex-presets"), EXERCISE.map((e) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `${e.icon} ${e.name}${e.note ? `（${e.note}）` : ""}`;
    b.className = e.id === favEx ? "active" : "";
    b.onclick = () => {
      favEx = e.id;
      store.set("favExercise", favEx);
      renderExPresets();
      if ($("#detail").open && currentRecipe) renderNutri(currentRecipe);
      renderTray();
    };
    return b;
  }));
}
function openDaily() {
  $("#body-w").value = bodyW;
  renderExPresets();
  renderDailyPresets();
  $("#c-out").textContent = "";
  const ci = store.get("calcInputs", null);   // 上次估算時填的資料
  if (ci) { $("#c-sex").value = ci.sex; $("#c-age").value = ci.age; $("#c-h").value = ci.h; $("#c-w").value = ci.w; $("#c-act").value = ci.act; }
  $("#daily-dlg").showModal();
}
$("#settings-btn").onclick = openDaily;
// Mifflin-St Jeor 基礎代謝率 × 活動係數，四捨五入到最接近的 50 大卡
$("#c-go").onclick = () => {
  const age = +$("#c-age").value, h = +$("#c-h").value, w = +$("#c-w").value, act = +$("#c-act").value;
  if (!(age >= 10 && age <= 100 && h >= 100 && h <= 230 && w >= 25 && w <= 250)) {
    $("#c-out").textContent = "請確認年齡（10–100）、身高（100–230 cm）、體重（25–250 kg）。";
    return;
  }
  const bmr = 10 * w + 6.25 * h - 5 * age + ($("#c-sex").value === "m" ? 5 : -161);
  const est = Math.round((bmr * act) / 50) * 50;
  setWeight(w);
  setDaily(est, "estimate");
  store.set("calcInputs", { sex: $("#c-sex").value, age, h, w, act: $("#c-act").value });
  $("#c-out").innerHTML = `✓ 已套用 <b>${est} kcal</b>：基礎代謝約 ${Math.round(bmr)} kcal × 活動係數 ${act} ≈ ${Math.round(bmr * act)} kcal，四捨五入到最接近的 50 大卡。體重也一併設為 ${w} 公斤。`;
};

// ---------------- 今天吃啥（轉盤） ----------------
// 轉盤上的菜數（2–16 道），記在瀏覽器裡
let wheelN = (() => { const v = +store.get("wheelN", 8); return v >= 2 && v <= 16 ? v : 8; })();
const WHEEL_COLORS = ["#ffd8a8", "#ffc9c9", "#d3f9d8", "#d0ebff", "#fff3bf", "#e5dbff", "#ffe8cc", "#c5f6fa"];
let wheelCat = "全部";
let wheelSlices = [];
let wheelRot = 0;
let wheelWinner = null;
let wheelSpinning = false;
// 兩種模式：random 依條件隨機抽菜；mine 是自己挑的選項（資料庫的菜 { id } 或自訂文字 { name }）
const WHEEL_MAX = 16;
let wheelMode = store.get("wheelMode", "random") === "mine" ? "mine" : "random";
let myWheel = store.get("myWheel", []).filter((x) => x && (typeof x.id === "string" || (typeof x.name === "string" && x.name)));
const entryKey = (e) => e.id || customId(e.name);
// 轉盤上的一格：{ name, r }，自訂選項的 r 是 null
function toSlice(e) {
  if (e.id) { const r = trayRecipe(e.id); return r ? { name: r.name, r } : null; }
  return { name: e.name, r: null };
}

function isSpicy(r) {
  return (r.tags || []).includes("辣") || r.ingredients.some((i) => engine.lex.spicyIngredients.includes(i.name));
}
function wheelPool() {
  const max = +$("#wheel-kcal").value;
  return engine.recipes.filter((r) => (wheelCat === "全部" || r.category === wheelCat)
    && (!max || r.nutrition.per_serving.kcal <= max)
    && !($("#wheel-nospicy").checked && isSpicy(r)));
}
function shuffle(a) {
  const b = a.slice();
  for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; }
  return b;
}
function renderWheelCats() {
  fill($("#wheel-cats"), ["全部", ...engine.site.categories].map((c) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = c;
    b.className = c === wheelCat ? "active" : "";
    b.onclick = () => { wheelCat = c; renderWheelCats(); newWheel(); };
    return b;
  }));
}
// 角度從正上方順時針算；第 i 格的中心在 (i + 0.5) × 每格角度
function polar(r, deg) {
  const a = (deg * Math.PI) / 180;
  return [r * Math.sin(a), -r * Math.cos(a)];
}
function newWheel() {
  wheelWinner = null;
  $("#wheel-result").innerHTML = "";
  if (wheelMode === "mine") {
    wheelSlices = myWheel.map(toSlice).filter(Boolean);
    $("#wheel-spin").disabled = wheelSlices.length < 2;
  } else {
    const pool = wheelPool();
    wheelSlices = shuffle(pool).slice(0, wheelN).map((r) => ({ name: r.name, r }));   // 符合條件的不夠多時，就全部放上去
    $("#wheel-pool").textContent = pool.length
      ? `符合條件的料理有 ${pool.length} 道，${pool.length > wheelN ? `轉盤上隨機放 ${wheelN} 道` : pool.length < wheelN ? `比設定的 ${wheelN} 道少，全部放上轉盤` : "全部放上轉盤"}。`
      : "沒有符合條件的料理，換個條件試試。";
    $("#wheel-spin").disabled = !wheelSlices.length;
    $("#wheel-save").disabled = !wheelSlices.length;
  }
  drawWheel();
}
function drawWheel() {
  const n = wheelSlices.length;
  const svg = $("#wheel");
  if (!n) {
    svg.innerHTML = `<circle r="95" fill="#efe8df"/>` + (wheelMode === "mine" ? `<text font-size="9" text-anchor="middle" fill="#8a7a6a">先在左邊加入選項</text>` : "");
    return;
  }
  const seg = 360 / n;
  svg.innerHTML = wheelSlices.map((sl, i) => {
    const L = WHEEL_COLORS.length;
    // 最後一格和第一格相鄰，同色時換一個顏色
    const color = WHEEL_COLORS[i === n - 1 && n > 1 && i % L === 0 ? 1 : i % L];
    const name = sl.name.length > 6 ? sl.name.slice(0, 5) + "…" : sl.name;
    const fs = (n <= 8 ? (name.length <= 4 ? 10 : 8) : n <= 12 ? (name.length <= 4 ? 8.5 : 7.5) : 7) * (n === 1 ? 1.4 : 1);
    const c = (i + 0.5) * seg;
    const shape = n === 1 ? `<circle r="95" fill="${color}"/>` : (() => {
      const [x0, y0] = polar(95, i * seg), [x1, y1] = polar(95, (i + 1) * seg);
      return `<path d="M0 0 L${x0.toFixed(2)} ${y0.toFixed(2)} A95 95 0 ${seg > 180 ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)} Z" fill="${color}" stroke="#fff" stroke-width="1.5"/>`;
    })();
    return `${shape}<text transform="${c > 180 ? `rotate(${(c + 90).toFixed(2)}) translate(-60 0)` : `rotate(${(c - 90).toFixed(2)}) translate(60 0)`}" font-size="${fs}" text-anchor="middle" dominant-baseline="central">${esc(name)}</text>`;
  }).join("") + `<circle r="95" fill="none" stroke="#d9480f" stroke-width="3"/>`;
}
function showWheelResult(sl) {
  const r = sl.r;
  if (!r) {
    // 自訂選項：沒有食譜，改成「用這個名字搜尋」和「自己輸入熱量加入」
    $("#wheel-result").innerHTML = `<div class="wheel-card custom">
        <div class="wheel-icon" aria-hidden="true">✏️</div>
        <div><div class="wheel-pick">今天就吃 <b>${esc(sl.name)}</b>！</div>
          <div class="muted">自訂選項，沒有食譜資料</div>
          <div class="wheel-actions"><button type="button" class="primary" id="wheel-find">🔍 用這個名字搜尋</button>
            <button type="button" class="secondary" id="wheel-again">再轉一次</button>
            <span id="wheel-add"></span></div>
          <div id="wheel-custom" class="custom-kcal" hidden></div></div></div>`;
    $("#wheel-find").onclick = () => { $("#q").value = sl.name; syncAdvanced(); showTab("search"); runSearch(); };
  } else {
    const kcal = Math.round(r.nutrition.per_serving.kcal);
    const img = r.images[0];
    $("#wheel-result").innerHTML = `<div class="wheel-card">
        ${img ? `<img src="${esc(img)}" alt="${esc(r.name)}">` : ""}
        <div><div class="wheel-pick">今天就吃 <b>${esc(r.name)}</b>！</div>
          <div class="muted">${esc(r.category)}｜約 ${r.time_min ?? "?"} 分鐘｜每人份 ${kcal} kcal，佔每日 ${pctOf("kcal", r.nutrition.per_serving.kcal)}%</div>
          <div class="wheel-actions"><button type="button" class="primary" id="wheel-open">看食譜</button>
            <button type="button" class="secondary" id="wheel-again">再轉一次</button>
            <span id="wheel-add"></span></div></div></div>`;
    $("#wheel-open").onclick = () => openDetail({ recipe: r, reasons: [], parts: {} });
  }
  syncWheelAdd();
  $("#wheel-again").onclick = spinWheel;
}
// 轉盤結果的「加入計算機」：跟計算機同步，在計算機刪掉後這裡也會變回「加入」
function syncWheelAdd() {
  const box = document.querySelector("#wheel-add");
  if (!box || !wheelWinner) return;
  const sl = wheelWinner;
  const id = sl.r ? sl.r.id : customId(sl.name);
  const x = tray.find((t) => t.id === id);
  if (!x) {
    if (sl.r) {
      box.innerHTML = `<button type="button" class="secondary">🧮 加入計算機</button>`;
      box.querySelector("button").onclick = () => addToTray(id);
    } else {
      box.innerHTML = `<button type="button" class="secondary">🧮 自己輸入熱量加入</button>`;
      box.querySelector("button").onclick = () => customKcalForm($("#wheel-custom"), sl.name, (k) => addCustomToTray(sl.name, k));
    }
    return;
  }
  box.innerHTML = `<span class="mini-step" role="group" aria-label="計算機裡的份數">
      <button type="button" data-q="-1" aria-label="少一份">－</button><b>已加入 ${x.qty} 份</b>
      <button type="button" data-q="1" aria-label="多一份"${x.qty >= 9 ? " disabled" : ""}>＋</button></span>`;
  box.querySelectorAll("[data-q]").forEach((b) => (b.onclick = () => setTrayQty(id, Math.min(9, x.qty + +b.dataset.q))));
}

// ---------------- 我的轉盤 ----------------
function saveMyWheel() { store.set("myWheel", myWheel); renderMyWheel(); if (wheelMode === "mine" && !wheelSpinning) newWheel(); }
function renderMyWheel() {
  fill($("#wheel-mine-tags"), myWheel.map((e) => {
    const sl = toSlice(e);
    const t = document.createElement("span");
    t.className = "tag" + (sl && !sl.r ? " custom" : "");
    t.innerHTML = `${esc(sl ? sl.name : e.id)}${sl && !sl.r ? `<small>自訂</small>` : ""}<button type="button" aria-label="移除 ${esc(sl ? sl.name : "")}">×</button>`;
    t.querySelector("button").onclick = () => { myWheel = myWheel.filter((x) => entryKey(x) !== entryKey(e)); saveMyWheel(); };
    return t;
  }));
  const n = myWheel.length;
  $("#wheel-mine-info").textContent = !n ? "還沒有選項。" : `目前 ${n} / ${WHEEL_MAX} 個選項${n < 2 ? "，至少要 2 個才能轉" : n >= WHEEL_MAX ? "，已經滿了" : ""}。`;
  $("#wheel-q").disabled = $("#wheel-add-btn").disabled = n >= WHEEL_MAX;
  $("#wheel-mine-clear").hidden = !n;
}
function addWheelEntry(text) {
  const v = text.trim().slice(0, 20);
  const q = $("#wheel-q");
  if (!v) { q.focus(); return; }
  if (myWheel.length >= WHEEL_MAX) return;
  const r = exactRecipe(v);
  const e = r ? { id: r.id } : { name: v };
  if (myWheel.some((x) => entryKey(x) === entryKey(e) || toSlice(x)?.name === v)) {
    q.setCustomValidity(`「${v}」已經在轉盤上了`); q.reportValidity(); return;
  }
  myWheel.push(e);
  q.value = "";
  saveMyWheel();
  q.focus();
}
function setWheelMode(m) {
  wheelMode = m;
  store.set("wheelMode", m);
  document.querySelectorAll(".wheel-mode [data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  $("#wheel-rand").hidden = m !== "random";
  $("#wheel-mine").hidden = m !== "mine";
  newWheel();
}
document.querySelectorAll(".wheel-mode [data-mode]").forEach((b) => (b.onclick = () => { if (!wheelSpinning) setWheelMode(b.dataset.mode); }));
$("#wheel-add-btn").onclick = () => addWheelEntry($("#wheel-q").value);
$("#wheel-q").addEventListener("input", () => $("#wheel-q").setCustomValidity(""));
$("#wheel-mine-clear").onclick = () => { myWheel = []; saveMyWheel(); };
// 先隨機抽一批，再存成自己的轉盤慢慢刪改
$("#wheel-save").onclick = () => {
  if (!wheelSlices.length) return;
  if (myWheel.length && !confirm(`「我的轉盤」已經有 ${myWheel.length} 個選項，要換成目前這 ${wheelSlices.length} 道菜嗎？`)) return;
  myWheel = wheelSlices.map((sl) => ({ id: sl.r.id }));
  store.set("myWheel", myWheel);
  renderMyWheel();
  setWheelMode("mine");
};

function spinWheel() {
  if (wheelSpinning || !wheelSlices.length) return;
  const n = wheelSlices.length, seg = 360 / n;
  const i = Math.floor(Math.random() * n);
  const jitter = (Math.random() - 0.5) * seg * 0.7;
  const target = (360 - ((i + 0.5) * seg + jitter)) % 360;
  wheelRot = Math.ceil(wheelRot / 360) * 360 + 360 * 6 + target;   // 至少轉 6 圈，停在第 i 格
  wheelSpinning = true;
  wheelWinner = null;
  $("#wheel-result").innerHTML = "";
  $("#wheel-spin").disabled = true;
  const svg = $("#wheel");
  const done = () => {
    svg.removeEventListener("transitionend", done);
    clearTimeout(timer);
    wheelSpinning = false;
    $("#wheel-spin").disabled = false;
    wheelWinner = wheelSlices[i];
    showWheelResult(wheelWinner);
  };
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const timer = setTimeout(done, reduce ? 500 : 4500);   // 萬一 transitionend 沒觸發
  svg.addEventListener("transitionend", done);
  svg.style.transform = `rotate(${wheelRot}deg)`;
}
$("#wheel-spin").onclick = spinWheel;
$("#wheel-shuffle").onclick = newWheel;
$("#wheel-kcal").onchange = newWheel;
$("#wheel-nospicy").onchange = newWheel;
$("#wheel-n").value = wheelN;
$("#wheel-n-out").value = wheelN;
$("#wheel-n").oninput = (e) => { $("#wheel-n-out").value = e.target.value; };
$("#wheel-n").onchange = (e) => { wheelN = +e.target.value; store.set("wheelN", wheelN); newWheel(); };


// ---------------- 啟動 ----------------
(async () => {
  try {
    await loadData();
  } catch (e) {
    console.error(e);
    document.querySelector("main").innerHTML = "<p class='warn'>資料載入失敗。若是直接用檔案開啟 index.html，請改用網址（GitHub Pages 或本機伺服器）。</p>";
    return;
  }
  renderCats();
  renderBrowse();
  $("#daily-val").textContent = dailyKcal;
  renderWheelCats();
  renderMyWheel();
  setWheelMode(wheelMode);
  attachDishPicker($("#whynot-q"), () => $("#whynot-btn").click());
  attachDishPicker($("#tray-add-q"), () => $("#tray-add-btn").click());
  attachDishPicker($("#wheel-q"), () => addWheelEntry($("#wheel-q").value));
  buildFridgePicker();
  fridgeItems = fridgeItems.filter(Boolean);
  renderFridge();
  renderTray();
  encoderPromise = loadEncoder();
  encoderPromise.catch(() => {});
})();
